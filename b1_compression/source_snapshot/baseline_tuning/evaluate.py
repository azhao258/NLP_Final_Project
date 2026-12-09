"""Final-only validation, delegating exactly to the frozen E3 BF16 evaluator."""
import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, RATES, preflight, read_json, require, sha, validate_state, write_json


def load_formal(path, variant):
    import torch
    from baseline_tuning.train import check_runtime, SOURCE_FILES
    check_runtime()
    protocol = preflight(variant)
    state = torch.load(path, map_location="cpu", weights_only=False)
    c = state["contract"]
    for key, value in protocol.items():
        require(c[key] == value, f"Evaluation provenance mismatch: {key}")
    require(c["source_sha256"] == {n: sha(ROOT / n) for n in SOURCE_FILES}, "Training source differs")
    validate_state(state, c, formal=True)
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=RATES, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Use a fresh evaluation directory")
    start = time.perf_counter()
    state = load_formal(args.checkpoint, args.variant)
    contract = state["contract"]
    del state
    import gc
    gc.collect()
    sys.path.insert(0, str(ROOT / "e3"))
    from e3 import evaluate
    sys.argv = ["e3/evaluate.py", "--checkpoint", str(args.checkpoint), "--output", str(args.output),
                "--split", "validation", "--limit", "200", "--explain"]
    status = "failed"
    try:
        evaluate.main()
        status = "complete"
        write_json(args.output / "complete.json", dict(variant=args.variant, training_contract=contract,
            checkpoint_sha256=sha(args.checkpoint), files={p.name: sha(p) for p in args.output.iterdir() if p.is_file()}))
    finally:
        if args.output.exists():
            write_json(args.output / "session.json", dict(seconds=time.perf_counter() - start,
                       gpu_count=1, status=status, scope="Validation, loading and checkpoint I/O"))


if __name__ == "__main__":
    main()
