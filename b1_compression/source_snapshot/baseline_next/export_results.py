"""Export completed smoke/full diagnostics plus failure timing, never weights."""
from pathlib import Path
import sys
import tarfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, read_json, require, sha
from baseline_next.analyze import analyze


if __name__ == "__main__":
    root = ROOT / "baseline_next_runs"
    run = root / "b1_swap64"
    require(read_json(run / "session.json")["status"] == "complete", "Full diagnostic is not complete")
    analyze(run)
    archive = ROOT / "baseline_next_diagnostic_results.tar.gz"
    files = list(root.rglob("*.json")) + list(root.rglob("*.jsonl")) + list(root.rglob("*.md"))
    files += [p for p in (ROOT / "baseline_next").iterdir() if p.is_file() and p.suffix in (".py", ".json", ".md", ".sh")]
    with tarfile.open(archive, "w:gz") as tar:
        for p in sorted(set(files)):
            tar.add(p, arcname=p.relative_to(ROOT).as_posix())
    digest = sha(archive)
    archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(digest, archive)
    print("No weights included. Keep shared_init and B1 checkpoint on the server.")
