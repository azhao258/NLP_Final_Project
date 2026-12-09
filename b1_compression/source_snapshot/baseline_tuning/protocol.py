"""CPU preflight: fixed configuration, data, code, assets, initialization and order."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATES = {"b1": 3e-4, "b2": 1e-3}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf8").splitlines()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def order_for(cfg):
    order = []
    for epoch in range(3):
        indices = list(range(2000))
        random.Random(cfg["seed"] + epoch).shuffle(indices)
        order.extend(indices[i:i + 8] for i in range(0, 2000, 8))
    return order


def configuration(variant, baseline, proposed=None):
    require(variant in RATES, "Only B1/B2 are authorized")
    expected = dict(baseline, learning_rate=RATES[variant])
    if proposed is not None:
        require(proposed == expected, "Only the specified learning rate may change")
    return expected


def lr_scale(step):
    # Identical to v1 LambdaLR, including its (step + 1) warmup convention.
    return (step + 1) / 38 if step < 38 else max(0.0, (750 - step) / (750 - 38))


def preflight(variant, init=None, require_weights=True):
    lock = read_json(ROOT / "baseline_tuning/lock.json")
    for name, expected in lock["protected_files"].items():
        require(sha(ROOT / name) == expected, f"Protected file changed: {name}")
    frozen = read_json(ROOT / "e3/frozen_v1.json")
    baseline = read_json(ROOT / "e3/config.json")
    require(baseline == frozen["training_contract"]["config"], "Not frozen v1 configuration")
    cfg = configuration(variant, baseline, read_json(ROOT / f"baseline_tuning/{variant}.json"))
    for name, expected in frozen["training_contract"]["source_sha256"].items():
        require(sha(ROOT / name) == expected, f"Frozen source changed: {name}")
    require(sha(ROOT / "assets/manifest.json") == frozen["training_contract"]["assets_manifest_sha256"],
            "Assets manifest changed")
    for entry in read_json(ROOT / "assets/manifest.json"):
        name = entry["file"].replace("\\", "/")
        if name.startswith("assets/gpt2/"):
            require(sha(ROOT / name) == entry["sha256"], f"GPT-2 asset changed: {name}")
    manifest = read_json(ROOT / "e3/data/manifest.json")
    data, split_ids = {}, {}
    for split, n in (("train", 2000), ("validation", 200)):
        path = ROOT / f"e3/data/{split}.jsonl"
        rows = read_rows(path)
        data[split] = sha(path)
        require(data[split] == lock["data_files_sha256"][split] == manifest["splits"][split]["sha256"],
                f"Changed {split} data bytes")
        split_ids[split] = [r["id"] for r in rows]
        require(len(rows) == n and len(set(split_ids[split])) == n and
                split_ids[split] == manifest["splits"][split]["ids"], f"Changed {split} IDs")
        if split == "train":
            require([r["source_index"] for r in rows] == list(range(2000)), "Not first 2000 rows")
    require(not set(split_ids["train"]) & set(split_ids["validation"]), "Split IDs overlap")
    order_hash = hashlib.sha256(json.dumps(order_for(cfg)).encode()).hexdigest()
    require(order_hash == lock["order_sha256"], "Sample order changed")
    init = Path(init) if init else ROOT / "e3_runs/shared_init.pt"
    require(init.is_file() or not require_weights, "Restore original shared_init.pt; never recreate it")
    if init.is_file():
        require(sha(init) == frozen["initialization_sha256"], "Initialization SHA256 mismatch")
    return dict(variant=variant, config=cfg, initialization_sha256=frozen["initialization_sha256"],
                data_files_sha256=data, order_sha256=order_hash, full_budget_updates=750,
                historical_manifest_sha256=frozen["training_contract"]["data_sha256"],
                current_manifest_sha256=sha(ROOT / "e3/data/manifest.json"),
                historical_manifest_mismatch=frozen["training_contract"]["data_sha256"] != sha(ROOT / "e3/data/manifest.json"),
                note="Historical manifest discrepancy preserved; frozen train/validation bytes verified.")


def validate_state(state, contract, formal=False):
    require(state["contract"] == contract, "Resume contract differs")
    require(state["config"] == contract["config"], "Checkpoint config differs")
    require(state["init_sha256"] == contract["initialization_sha256"], "Initialization differs")
    require(type(state["updates"]) is int and 0 <= state["updates"] <= contract["updates"], "Invalid update position")
    require(state["scheduler"]["last_epoch"] == state["updates"], "Scheduler position differs")
    require(len(state["optimizer"]["param_groups"]) == 1, "Optimizer must have one group")
    group = state["optimizer"]["param_groups"][0]
    require(group["weight_decay"] == .01 and group["betas"] == (.9, .999) and group["eps"] == 1e-8,
            "Optimizer settings differ")
    require(group["lr"] == contract["config"]["learning_rate"] * lr_scale(state["updates"]), "Scheduler LR differs")
    if formal:
        require(contract["pilot_updates"] == 0 and contract["updates"] == state["updates"] == 750,
                "Only final 750-update formal checkpoints may be evaluated")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=RATES, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = preflight(args.variant, args.init)
    if args.output:
        require(not args.output.exists(), "Output already exists")
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
