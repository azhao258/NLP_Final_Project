"""Audit recorded GPU time, deduplicating backups; never claim missing time is zero."""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, require, write_json


def audit():
    names = {"sessions.jsonl", "session.json", "train_log.jsonl"}
    files = {}
    directories = [ROOT / "e3_runs", ROOT / "e1_results", ROOT / "baseline_tuning_runs"] + list(ROOT.glob("server_backup*"))
    for directory in directories:
        for path in directory.rglob("*"):
            if path.is_file() and path.name in names:
                files[str(path.relative_to(ROOT)).replace("\\", "/")] = path.read_bytes()
    # Read small timing/log members only; never extract/deserialize archived weights.
    for archive in (ROOT / "server_backup_part3").glob("*.tar"):
        with tarfile.open(archive) as tf:
            for member in tf:
                if member.isfile() and Path(member.name).name in names and member.size < 20_000_000:
                    files[f"{archive.name}::{member.name}"] = tf.extractfile(member).read()
    records, seen, covered_logs, session_dirs = [], {}, set(), set()
    for path, data in files.items():
        if Path(path).name not in ("sessions.jsonl", "session.json"):
            continue
        parent = path.rsplit("/", 1)[0]
        session_dirs.add(parent)
        if parent + "/train_log.jsonl" in files:
            covered_logs.add(hashlib.sha256(files[parent + "/train_log.jsonl"]).hexdigest())
        rows = [json.loads(s) for s in data.decode("utf8").splitlines()] if path.endswith(".jsonl") else [json.loads(data)]
        for row in rows:
            seconds = row.get("seconds", row.get("evaluation_seconds"))
            if seconds is None:
                continue
            digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            if digest in seen:
                records[seen[digest]]["duplicate_copies"].append(path)
                continue
            seen[digest] = len(records)
            records.append(dict(source=path, seconds=seconds, gpu_count=row.get("gpu_count",1),
                                kind="recorded_session", duplicate_copies=[]))
    log_seen = set()
    for path, data in files.items():
        digest = hashlib.sha256(data).hexdigest()
        if not path.endswith("/train_log.jsonl") or path.rsplit("/",1)[0] in session_dirs or digest in covered_logs or digest in log_seen:
            continue
        rows = [json.loads(s) for s in data.decode("utf8").splitlines()]
        elapsed = [r.get("elapsed_seconds",0) for r in rows]
        if max(elapsed, default=0) > 0:
            records.append(dict(source=path, seconds=max(elapsed), gpu_count=1, kind="log_lower_bound", duplicate_copies=[]))
            log_seen.add(digest)
    total = sum(r["seconds"] * r["gpu_count"] for r in records)
    return dict(recorded_lower_bound_gpu_hours=total / 3600, records=records,
        complete_project_total_known=False, remaining_gpu_hours=None,
        missing=["Unrecorded model loading and GPU diagnostics/evaluations", "Interrupted attempts and omitted logs",
                 "Any experiments outside these backups; reconcile with platform records"],
        rule="Project total must stay below 50 GPU hours. The recorded lower bound does not certify remaining budget.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Output already exists")
    result = audit()
    write_json(args.output, result)
    print(json.dumps({k:v for k,v in result.items() if k != "records"}, indent=2))
