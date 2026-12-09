"""B1-only read-only latent swaps. No optimizer, backward pass or test-set access."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import (ROOT, donor_indices, extract, preflight, read_rows,
                                    require, select, sha, valid_negative, write_json)
from baseline_next.analyze import analyze


def run(args):
    import torch
    sys.path.insert(0, str(ROOT / "e3"))
    from baseline_tuning.train import check_runtime
    from common import build, generate, targets
    from diagnose import append, latent_vectors, teacher_score
    from e5.p0_diagnose import decode_step, reasoner_intervention
    from e4.analyze import compare

    runtime = check_runtime()
    frozen = preflight()
    require(sha(args.checkpoint) == frozen["checkpoint_sha256"], "Not the frozen B1 checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    require(state["updates"] == 750, "B1 must have exactly 750 updates")
    cfg = state["config"]
    require(cfg == frozen["training_contract"]["config"], "B1 config mismatch")
    for key in ("variant", "initialization_sha256", "data_files_sha256", "order_sha256", "source_sha256"):
        require(state["contract"][key] == frozen["training_contract"][key], f"B1 provenance mismatch: {key}")
    selected = {s: select(read_rows(ROOT / f"e3/data/{s}.jsonl"), args.smoke) for s in ("train", "validation")}
    # Require the existing formal B1 validation export; verify parity on selected IDs.
    validation_cfg = json.loads((args.b1_validation / "config.json").read_text(encoding="utf8"))
    require(validation_cfg["checkpoint_sha256"] == frozen["checkpoint_sha256"]
            and validation_cfg["precision"] == "BF16 weights and autocast", "Wrong validation reference")
    archive = {r["id"]: r for r in read_rows(args.b1_validation / "validation.predictions.jsonl")}
    decoded_archive = {r["id"]: r for r in read_rows(args.b1_validation / "validation.decoded.jsonl")}
    require(len(archive) == len(decoded_archive) == 200, "Incomplete B1 validation archive")
    count = 1 if args.smoke else 3
    sources = ["baseline_next/diagnostic_lock.json", "baseline_next/frozen_b1.json"]
    write_json(args.output / "config.json", dict(checkpoint_sha256=frozen["checkpoint_sha256"],
        updates=750, config=cfg, runtime=runtime, precision="BF16 weights and autocast",
        seed=11, smoke=args.smoke, donors_requested=count, batch_size=1, greedy=True,
        sample_ids={s: [r["id"] for r in rows] for s, rows in selected.items()},
        source_sha256={p: sha(ROOT / p) for p in sources},
        validation_reference_sha256={p: sha(args.b1_validation / p) for p in
            ("config.json", "validation.predictions.jsonl", "validation.decoded.jsonl")},
        answer_intervention="Replace consumed z0..z3 with one donor's corresponding vectors; keep recipient question KV; z4 readout-only",
        explanation_intervention="Replace one active-slot decoder input with donor's same-slot vector; donor need not be the answer donor",
        donor_policy="Within same fixed split; distinct donor IDs; different numeric answer for reasoner; active valid non-equivalent unequal-result equations for decoder",
        scope="Diagnostic only; no test split, no training or parameter updates"))
    write_json(args.output / "samples.json", selected)
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build(cfg)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    versions = {n: p._version for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    k = cfg["latent_steps"]
    tok = model.tokenizer

    def answer(row, donor=None):
        result = reasoner_intervention(model, row, k, cfg["answer_max_tokens"], donor)
        require(math.isfinite(result["answer_nll"]), "Nonfinite answer score")
        result["capped"] = result["token_ids"][-1] != tok.eos_token_id
        return result

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for split, rows in selected.items():
            vectors = [latent_vectors(model, r["question"], k) for r in rows]
            slot_targets = [targets(r, tok, k) for r in rows]
            texts = [[None if t == [tok.pad_token_id] else tok.decode(t[:-1] if t[-1] == tok.eos_token_id else t)
                      for t in ts] for ts in slot_targets]
            free = [[decode_step(model, z, cfg["decode_max_tokens"]) for z in zs] for zs in vectors]
            for i, row in enumerate(rows):
                require(extract(str(row["answer"])) is not None, "Gold answer parse failure")
                normal = answer(row)
                identity = answer(row, vectors[i])
                require(normal == identity, "Self-swap must be bitwise identical")
                upstream = generate(model, row["question"], k, cfg["answer_max_tokens"], explanations=True)
                require(normal["token_ids"] == upstream["token_ids"], "Normal generation differs from frozen evaluator")
                for slot in range(k + 1):
                    require(free[i][slot]["token_ids"] == upstream["decoded_steps"][slot]["token_ids"], "Decoder differs from frozen evaluator")
                if split == "validation":
                    previous = archive[row["id"]]
                    require(previous["question"] == row["question"]
                            and normal["token_ids"] == previous["token_ids"]
                            and normal["correct"] == previous["correct"], "B1 archived answer parity failed")
                    require([f["token_ids"] for f in free[i]] ==
                            [f["token_ids"] for f in decoded_archive[row["id"]]["decoded_steps"]], "B1 archived explanation parity failed")
                eligible = [j for j, r in enumerate(rows) if extract(str(r["answer"])) != extract(str(row["answer"]))]
                answer_eligible_count = len(eligible)
                answer_donors = donor_indices(i, eligible, split, "answer", count)
                answer_swaps = [dict(donor_id=rows[j]["id"], donor_gold=rows[j]["answer"], output=answer(row, vectors[j])) for j in answer_donors]
                slots = []
                for slot, target in enumerate(slot_targets[i]):
                    text = texts[i][slot]
                    if text is None:
                        continue
                    eligible = [j for j in range(len(rows)) if texts[j][slot] is not None and valid_negative(text, texts[j][slot])]
                    donors = donor_indices(i, eligible, split, slot, count)
                    ns = teacher_score(model, vectors[i][slot], target)
                    swaps = [dict(donor_id=rows[j]["id"], donor_target=texts[j][slot],
                                  score=teacher_score(model, vectors[j][slot], target), free=free[j][slot],
                                  match=compare(free[j][slot]["text"], text)) for j in donors]
                    slots.append(dict(slot=slot, consumed_by_reasoner=slot < k, target=text, target_token_ids=target,
                        eligible_donors=len([j for j in eligible if j != i]),
                        normal_score=ns, normal_free=free[i][slot], normal_match=compare(free[i][slot]["text"], text), swaps=swaps))
                append(args.output / "interventions.jsonl", dict(split=split, id=row["id"], gold=row["answer"], normal=normal,
                    answer_eligible_donors=answer_eligible_count,
                    answer_swaps=answer_swaps, slots=slots))
                print(f"{split} {i+1}/{len(rows)}: own_correct={normal['correct']}; answer_donors={len(answer_swaps)}; active_slots={len(slots)}", flush=True)
    require(all(p._version == versions[n] and p.grad is None for n, p in model.named_parameters()), "Parameters changed")
    torch.cuda.synchronize()
    write_json(args.output / "complete.json", dict(status="complete", checks=dict(no_parameter_updates=True,
        self_swap_identity=True, upstream_answer_and_explanation_parity=True, archived_b1_validation_parity=True),
        files={p: sha(args.output / p) for p in ("config.json", "samples.json", "interventions.jsonl")}))
    analyze(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "baseline_tuning_runs/b1/last.pt")
    p.add_argument("--b1-validation", type=Path, default=ROOT / "baseline_tuning_runs/b1_validation")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    require(not args.output.exists(), "Use a NEW output directory; preserve failed runs")
    args.output.mkdir(parents=True)
    start, status = time.perf_counter(), "failed"
    try:
        run(args)
        status = "complete"
        print("COMPLETE", args.output, flush=True)
    finally:
        write_json(args.output / "session.json", dict(status=status, seconds=time.perf_counter() - start,
            gpu_count=1, scope="Diagnostic wall time including loading and I/O; not inference latency benchmark"))


if __name__ == "__main__":
    main()
