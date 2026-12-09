"""Meaningful selection, scoring, intervention and paired aggregation checks."""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, donor_indices, preflight, read_json, read_rows, select, sha, valid_negative, write_json
from baseline_next.analyze import question_delta


class DiagnosticTests(unittest.TestCase):
    def test_frozen_sources_and_samples(self):
        preflight()
        for split in ("train", "validation"):
            rows = read_rows(ROOT / f"e3/data/{split}.jsonl")
            chosen = select(rows)
            self.assertEqual(len({r["id"] for r in chosen}), 64)
            self.assertEqual(select(rows, smoke=True), chosen[:2])
            self.assertEqual(chosen, select(rows))

    def test_negative_screen(self):
        for other in (" <<3 * 15 = 45>>", "<<15*3=45>>", "<<90/2=45>>", "[PAD]", "<<3*4=13>>"):
            self.assertFalse(valid_negative("<<3*15=45>>", other), other)
        self.assertTrue(valid_negative("<<3*15=45>>", "<<3*4=12>>"))
        self.assertFalse(valid_negative("<<3*15=45>><<45+2=47>>", "<<90/2=45>><<45+1=46>>"))
        d = donor_indices(1, [0, 1, 2, 3], "train", 0, 3)
        self.assertEqual(set(d), {0, 2, 3})
        self.assertEqual(d, donor_indices(1, [3, 2, 1, 0], "train", 0, 3))
        self.assertEqual(donor_indices(1, [1], "train", 4, 3), [])

    def test_pair_aggregation_uses_questions_not_donors(self):
        rows = [dict(normal=dict(answer_nll=2), answer_swaps=[dict(output=dict(answer_nll=3))] * 3),
                dict(normal=dict(answer_nll=2), answer_swaps=[dict(output=dict(answer_nll=1))])]
        s = question_delta(rows, "answer")
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["mean"], 0)
        self.assertEqual(s["own_over_swap_geometric_token_probability_ratio"], 1)
        self.assertIsNone(question_delta([], "answer")["mean"])

    def test_tiny_model_interventions_and_teacher_alignment(self):
        import torch
        import torch.nn.functional as F
        sys.path.insert(0, str(ROOT / "e3"))
        import common
        from diagnose import latent_vectors, teacher_score
        from e5.p0_diagnose import reasoner_intervention, decode_step
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.set_num_threads(2)
        torch.manual_seed(11)
        cfg = json.loads((ROOT / "e3/config.json").read_text())
        cfg.update(projection_dim=16, lora_r=2)
        original = common.TrainingArguments
        def cpu_args(**kw):
            return original(**dict(kw, bf16=False, use_cpu=True))
        def tiny(*args, **kwargs):
            return GPT2LMHeadModel(GPT2Config(vocab_size=50257, n_embd=16, n_layer=1, n_head=2, n_positions=1024))
        with patch.object(common, "TrainingArguments", cpu_args), patch("src.model.AutoModelForCausalLM.from_pretrained", tiny):
            model = common.build(cfg).eval()
        before = copy.deepcopy(model.state_dict())
        rows = read_rows(ROOT / "e3/data/train.jsonl")[:2]
        with torch.inference_mode():
            zs = [latent_vectors(model, r["question"], 4) for r in rows]
            normal = reasoner_intervention(model, rows[0], 4, 3)
            self.assertEqual(normal, reasoner_intervention(model, rows[0], 4, 3, zs[0]))
            swapped = reasoner_intervention(model, rows[0], 4, 3, zs[1])
            self.assertNotEqual(normal["answer_nll"], swapped["answer_nll"])
            out = common.generate(model, rows[0]["question"], 4, 3, explanations=True)
            self.assertEqual(normal["token_ids"], out["token_ids"])
            for slot, z in enumerate(zs[0]):
                self.assertEqual(decode_step(model, z, 3)["token_ids"], out["decoded_steps"][slot]["token_ids"])
            target = common.targets(rows[0], model.tokenizer, 4)[0]
            result = teacher_score(model, zs[0][0], target)
            # Independent sequential teacher forcing validates target offset and EOS inclusion.
            x = zs[0][0]
            embed = model.get_embd(model.codi, model.model_name)
            losses = []
            for token in target:
                label = torch.tensor([token])
                logits = model.decoder(inputs_embeds=x).logits[:, -1].float()
                losses.append(float(F.cross_entropy(logits, label)))
                x = torch.cat([x, embed(label.view(1, 1))], dim=1)
            self.assertAlmostEqual(result["nll_sum"], sum(losses), places=4)
            self.assertEqual(result["n_tokens"], len(target))
        for n, t in model.state_dict().items():
            self.assertTrue(torch.equal(t, before[n]))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

        # Exercise the complete runner/report pipeline with synthetic tiny weights.
        # CUDA-only operations are mocked; this is NOT evidence about B1 quality.
        from baseline_next.diagnose import run
        from types import SimpleNamespace
        cfg.update(answer_max_tokens=3, decode_max_tokens=3)
        frozen = copy.deepcopy(read_json(ROOT / "baseline_next/frozen_b1.json"))
        frozen["training_contract"]["config"] = cfg
        chosen = {s: select(read_rows(ROOT / f"e3/data/{s}.jsonl"), True) for s in ("train", "validation")}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ckpt = path / "tiny.pt"
            torch.save(dict(updates=750, config=cfg, contract=frozen["training_contract"], model=model.state_dict()), ckpt)
            frozen["checkpoint_sha256"] = sha(ckpt)
            archive = path / "archive"
            archive.mkdir()
            write_json(archive / "config.json", dict(checkpoint_sha256=sha(ckpt), precision="BF16 weights and autocast"))
            predictions, decoded = [], []
            for row in chosen["validation"]:
                out = common.generate(model, row["question"], 4, 3, explanations=True)
                answer = reasoner_intervention(model, row, 4, 3)
                predictions.append(dict(id=row["id"], question=row["question"], token_ids=out["token_ids"], correct=answer["correct"]))
                decoded.append(dict(id=row["id"], decoded_steps=out["decoded_steps"]))
            for i in range(198):
                predictions.append(dict(id=f"unused-fixture-{i}"))
                decoded.append(dict(id=f"unused-fixture-{i}"))
            for filename, records in (("validation.predictions.jsonl", predictions), ("validation.decoded.jsonl", decoded)):
                (archive / filename).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")
            output = path / "diagnostic"
            output.mkdir()
            with patch("baseline_tuning.train.check_runtime", return_value=dict(device="CPU-test")), \
                 patch("baseline_next.diagnose.preflight", return_value=frozen), \
                 patch.object(common, "build", return_value=model), \
                 patch.object(model, "to", return_value=model), \
                 patch.object(torch, "autocast", side_effect=lambda *a, **kw: nullcontext()), \
                 patch.object(torch.cuda, "synchronize"):
                run(SimpleNamespace(checkpoint=ckpt, b1_validation=archive, output=output, smoke=True))
            summary = read_json(output / "summary.json")
            self.assertTrue(summary["checks"]["archived_b1_validation_parity"])
            self.assertEqual(summary["train"]["n"], 2)
            self.assertEqual(summary["validation"]["n"], 2)
            self.assertTrue((output / "REPORT.md").is_file())
            # The CPU analyzer must reject modified raw exports.
            from baseline_next.analyze import analyze
            with (output / "interventions.jsonl").open("a", encoding="utf8") as f:
                f.write("{}\n")
            with self.assertRaises(ValueError):
                analyze(output)


if __name__ == "__main__":
    unittest.main()
