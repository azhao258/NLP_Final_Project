"""Build code-only diagnostic upload and dependency lock from this checkout."""
from pathlib import Path
import sys
import tarfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, read_rows, select, sha, write_json


if __name__ == "__main__":
    dependencies = ["e3/common.py", "e3/diagnose.py", "e5/p0_diagnose.py", "e4/analyze.py", "e2/summarize_baselines.py",
                    "e1/metrics.py", "SIM-CoT/CODI/src/model.py", "baseline_tuning/train.py", "baseline_tuning/protocol.py",
                    "baseline_tuning/lock.json", "e3/train.py", "baseline_next/frozen_b1.json"]
    dependencies += [p.relative_to(ROOT).as_posix() for p in (ROOT / "baseline_next").glob("*.py")]
    write_json(ROOT / "baseline_next/diagnostic_lock.json", dict(schema_version=1,
        files={p: sha(ROOT / p) for p in sorted(set(dependencies))},
        sample_ids={s: [r["id"] for r in select(read_rows(ROOT / f"e3/data/{s}.jsonl"))] for s in ("train", "validation")}))
    files = sorted(p for p in (ROOT / "baseline_next").iterdir() if p.is_file() and p.suffix in (".py", ".json", ".md", ".sh"))
    archive = ROOT / "baseline_next_diagnostic_upload.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=p.relative_to(ROOT).as_posix())
    digest = sha(archive)
    archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(digest, archive)
