"""Fixed seed-11 train/validation question-only reference and latent generation."""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, RATES, read_rows, require, sha, write_json
from baseline_tuning.evaluate import load_formal


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=RATES, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Use a fresh probe directory")
    start = time.perf_counter()
    state = load_formal(args.checkpoint, args.variant)
    import torch
    sys.path.insert(0, str(ROOT / "e3"))
    from common import build, generate
    from e5.p3_reference_probe import reference_generate
    from e1.metrics import extract
    model = build(state["config"])
    model.load_state_dict(state["model"], strict=True)
    del state
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True)
    selected = {}
    for split in ("train", "validation"):
        rows = read_rows(ROOT / f"e3/data/{split}.jsonl")
        indices = sorted(random.Random(11).sample(range(len(rows)), 32))
        selected[split] = [rows[i] for i in indices]
    write_json(args.output / "config.json", dict(variant=args.variant, checkpoint_sha256=sha(args.checkpoint),
        seed=11, n_per_split=32, ids={k:[r["id"] for r in v] for k,v in selected.items()},
        precision="BF16 weights and autocast", greedy=True, batch_size=1,
        reference_max_tokens=512, answer_max_tokens=64, latent_steps=4,
        sources={n:sha(ROOT / n) for n in ("baseline_tuning/probe.py", "e5/p3_reference_probe.py", "e3/common.py", "e1/metrics.py")},
        note="Same seed/IDs as P0; precision matches BF16 reference probe, not FP32 P0. Unequal budgets; no speed comparison."))
    totals = {}
    status = "failed"
    try:
        for split, rows in selected.items():
            items = []
            with (args.output / f"{split}.pairs.jsonl").open("w", encoding="utf8") as stream:
                for row in rows:
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        ref = reference_generate(model, row["question"], 512)
                        latent = generate(model, row["question"], 4, 64)
                    gold = extract(str(row["answer"]))
                    rp = extract(ref["raw_output"]) if re.search(r"The answer is\s*:|####", ref["raw_output"], re.I) else None
                    lp = extract(latent["raw_output"])
                    item = dict(id=row["id"], question=row["question"], gold=gold, reference=ref, latent=latent,
                        reference_prediction=rp, latent_prediction=lp, reference_correct=rp == gold, latent_correct=lp == gold)
                    stream.write(json.dumps(item) + "\n")
                    stream.flush()
                    items.append(item)
                    print(split, row["id"], item["reference_correct"], item["latent_correct"], flush=True)
            totals[split] = dict(n=32, reference_correct=sum(x["reference_correct"] for x in items),
                latent_correct=sum(x["latent_correct"] for x in items),
                reference_capped=sum(x["reference"]["stop_reason"] == "length" for x in items),
                latent_capped=sum(x["latent"]["stop_reason"] == "length" for x in items),
                reference_parse_failures=sum(x["reference_prediction"] is None for x in items),
                latent_parse_failures=sum(x["latent_prediction"] is None for x in items))
        write_json(args.output / "summary.json", totals)
        status = "complete"
        print(json.dumps(totals), flush=True)
    finally:
        write_json(args.output / "session.json", dict(seconds=time.perf_counter() - start, gpu_count=1, status=status))


if __name__ == "__main__":
    main()
