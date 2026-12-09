"""Record checks available without installing GPU/model dependencies."""
import ast
import io
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, sha, write_json
from latent_exit.test_cpu import ExitTests

if __name__=='__main__':
    for p in (ROOT/'latent_exit').glob('*.py'): ast.parse(p.read_text(encoding='utf8'))
    suite=unittest.TestSuite(ExitTests(n) for n in ('test_selection_and_paired_churn','test_report_roundtrip_and_tamper_rejection'))
    stream=io.StringIO(); result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    write_json(ROOT/'latent_exit/local_checks.json',dict(
        pure_python_checks='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        model_check='BLOCKED locally: peft missing; dependency download network restricted. Required by server launcher.',
        b1_gpu_diagnostic='NOT RUN; B1 checkpoint remains on server',log=stream.getvalue(),
        sources={p.name:sha(p) for p in (ROOT/'latent_exit').glob('*.py')}))
    print(stream.getvalue()); raise SystemExit(0 if result.wasSuccessful() else 1)
