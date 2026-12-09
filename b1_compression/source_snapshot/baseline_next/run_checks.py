"""Save local CPU-check evidence; this is not a B1 GPU diagnostic result."""
import io
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, sha, write_json
from baseline_next import test_diagnostic


if __name__ == "__main__":
    import torch, transformers, peft
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_diagnostic))
    write_json(ROOT / "baseline_next/cpu_checks.json", dict(status="PASS" if result.wasSuccessful() else "FAIL",
        tests_run=result.testsRun, torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
        source_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in (ROOT / "baseline_next").glob("*.py")},
        log=stream.getvalue(), limitation="CPU tiny model only; actual frozen B1 checkpoint requires server smoke/full diagnostic."))
    print(stream.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)
