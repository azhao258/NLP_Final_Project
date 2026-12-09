"""Audit 50 -> 60 update pilot and saved optimizer; no GPU forward pass."""
import argparse
import json
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, preflight, read_json, read_rows, require, sha, lr_scale, validate_state, write_json


def audit(directory):
    c = read_json(directory / "contract.json")
    protocol = preflight(c["variant"])
    for k, v in protocol.items():
        require(c[k] == v, f"Contract differs: {k}")
    for n, expected in c["source_sha256"].items():
        require(sha(ROOT / n) == expected, f"Source differs: {n}")
    require(c["pilot_updates"] == c["updates"] == 60 and c["full_budget_updates"] == 750, "Not a 60-step pilot")
    rows = read_rows(directory / "train_log.jsonl")
    require([r["update"] for r in rows] == list(range(1, 61)), "Pilot log must contain updates 1..60")
    for i, r in enumerate(rows):
        require(r["lr"] == c["config"]["learning_rate"] * lr_scale(i), f"Wrong LR at {i + 1}")
        require(all(math.isfinite(x) for x in [r["grad_norm"], *r["losses"].values()]), "Nonfinite loss/gradient")
        require(math.isclose(r["losses"]["loss"], sum(r["losses"][n] for n in
                ("ce_loss", "distill_loss", "ref_ce_loss", "explain_loss")), rel_tol=1e-5, abs_tol=1e-5), "Loss path changed")
    sessions = read_rows(directory / "sessions.jsonl")
    require(any(s["start_update"] == 0 and s["completed_updates"] == 50 and s["status"] == "paused" for s in sessions),
            "Missing deliberate update-50 save")
    require(any(s["start_update"] == 50 and s["completed_updates"] == 60 and s["status"] == "complete" for s in sessions),
            "Missing real 50 -> 60 resume")
    for pair in ("0_50", "50_60"):
        delta = read_json(directory / f"parameter_changes_{pair}.json")
        require(all(math.isfinite(x) and x > 0 for x in delta.values()), "No module parameter change")
    import torch
    state = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    validate_state(state, c)
    require(state["updates"] == 60, "Saved checkpoint is not update 60")
    require(all(bool(torch.isfinite(t).all()) for t in state["model"].values() if t.is_floating_point()), "Nonfinite weights")
    for item in state["optimizer"]["state"].values():
        require(all(bool(torch.isfinite(v).all()) for v in item.values() if torch.is_tensor(v)), "Nonfinite optimizer")
        require(float(item["step"]) == 60, "Incorrect optimizer update count")
    require(set(state["rng"]) == {"python", "numpy", "torch", "cuda"}, "Missing RNG state")
    return dict(status="PASS", variant=c["variant"], updates=60, scheduler_budget=750,
                actual_resume="50 -> 60", checkpoint_sha256=sha(directory / "last.pt"),
                gradient_max=max(r["grad_norm"] for r in rows),
                note="Technical pilot only. Review loss trajectory; does not establish final stability or accuracy.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run)
    write_json(args.run / "pilot_check.json", result)
    print(json.dumps(result, indent=2))
