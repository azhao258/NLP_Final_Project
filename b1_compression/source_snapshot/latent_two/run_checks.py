"""Blocking source/asset/init/provenance checks before the authorized training run."""
import importlib.util
import io
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import ROOT, preflight, read_json, require, sha, write_json
from latent_two.test_protocol import ProtocolTests


def main():
    local='--local' in sys.argv
    preflight()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests)
    if not local:
        from baseline_tuning.train import check_runtime
        check_runtime()
        frozen=read_json(ROOT/'baseline_next/frozen_b1.json')
        require(sha(ROOT/'baseline_tuning_runs/b1/last.pt')==frozen['checkpoint_sha256'],'Restore exact B1 for matched evaluation')
        for name,digest in read_json(ROOT/'latent_two/lock.json')['early_exit_sha256'].items():
            require(sha(ROOT/'latent_exit_runs/validation200'/name)==digest, f'Wrong early-exit reference: {name}')
        from latent_two.test_model import ModelTests
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(ModelTests))
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    payload=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        scope='Local protocol checks' if local else 'Server protocol and tiny-model checks',
        model_checks='NOT RUN locally; required by server launcher' if local else 'PASS' if result.wasSuccessful() else 'FAIL',
        gpu_training='NOT STARTED by this checker',log=stream.getvalue())
    output=ROOT/'latent_two/local_checks.json' if local else ROOT/'latent_two_runs/preflight_checks.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,payload)
    print(stream.getvalue())
    require(result.wasSuccessful(),'Checks failed; training must not start')
    print('PASS',payload['scope'])


if __name__=='__main__': main()
