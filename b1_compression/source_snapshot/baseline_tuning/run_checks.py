"""Run CPU tests and save a self-contained validation record."""
import argparse
import io
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, require, sha, write_json


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(not args.output.exists(), "Use a new check-report filename")
    from baseline_tuning import test_cpu
    import torch, transformers, peft
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_cpu))
    report = dict(status="PASS" if result.wasSuccessful() else "FAIL", tests_run=result.testsRun,
        torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
        device="CPU", sources={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in (ROOT/'baseline_tuning').glob('*.py')},
        log=stream.getvalue(), limitation="Tiny CPU model only; actual A6000/BF16 save-resume pilot remains required.")
    write_json(args.output, report)
    print(stream.getvalue())
    raise SystemExit(0 if result.wasSuccessful() else 1)
