"""CPU-only, deterministic selection and conservative diagnostic donor matching."""
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from e1.metrics import extract
from e4.analyze import compare, equation


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def select(rows, smoke=False):
    indices = sorted(random.Random(11).sample(range(len(rows)), 64))
    return [rows[i] for i in (indices[:2] if smoke else indices)]


def donor_indices(i, eligible, split, slot, count):
    pool = sorted(j for j in eligible if j != i)
    rng = random.Random(f"b1-swap-v1:11:{split}:{i}:{slot}")
    rng.shuffle(pool)
    return pool[:count]


def valid_negative(recipient, donor):
    """Conservative screen, not a complete mathematical equivalence solver.

    Reject malformed/invalid references, known compatible equations, and any
    equal result (even with different operands). This over-excludes deliberately.
    For bundled steps, reject overlapping intermediate results as well.
    """
    a, b = equation(recipient), equation(donor)
    if not all(x["parsed"] and x["arithmetic_valid"] for x in (a, b)):
        return False
    c = compare(recipient, donor)
    if c["strict_match"] or c["conservative_equivalent"]:
        return False
    def results(x):
        v = x["rhs"]["value"]
        return set(v if isinstance(v, list) else [v])
    return not results(a).intersection(results(b))


def preflight():
    frozen = read_json(ROOT / "baseline_next/frozen_b1.json")
    require(frozen["active"] == "b1", "B1 must remain the selected control")
    c = frozen["training_contract"]
    require(c["updates"] == 750 and c["config"]["latent_steps"] == 4
            and c["config"]["learning_rate"] == 3e-4, "Unexpected B1 configuration")
    for split, digest in c["data_files_sha256"].items():
        require(sha(ROOT / f"e3/data/{split}.jsonl") == digest, f"Changed {split} data")
    for name, digest in c["source_sha256"].items():
        require(sha(ROOT / name) == digest, f"Changed historical source: {name}")
    lock = read_json(ROOT / "baseline_next/diagnostic_lock.json")
    for name, digest in lock["files"].items():
        require(sha(ROOT / name) == digest, f"Changed diagnostic dependency: {name}")
    rows = {s: select(read_rows(ROOT / f"e3/data/{s}.jsonl")) for s in ("train", "validation")}
    require({s: [r["id"] for r in v] for s, v in rows.items()} == lock["sample_ids"], "Sample IDs differ")
    return frozen


if __name__ == "__main__":
    preflight()
    print("PASS: B1 source/data lock and fixed train64/validation64 IDs; no checkpoint loaded")
