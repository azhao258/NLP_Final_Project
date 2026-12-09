"""Reuse B1's locked data, order, optimizer and original initialization."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import (ROOT, read_json, read_rows, require, sha,
    write_json, order_for, lr_scale, validate_state, preflight as b1_preflight)


def configuration(b1, proposed=None):
    require(b1['latent_steps'] == 4, 'Expected four-step B1')
    expected = dict(b1, latent_steps=2)
    if proposed is not None:
        require(proposed == expected, 'Only latent_steps may differ from B1')
    return expected


def source_hashes():
    return read_json(ROOT/'latent_two/lock.json')['files']


def preflight(init=None, require_weights=True):
    base = b1_preflight('b1', init, require_weights=require_weights)
    frozen = read_json(ROOT/'baseline_next/frozen_b1.json')
    require(frozen['active'] == 'b1', 'B1 must remain the control')
    historical = frozen['training_contract']
    for key in ('config', 'initialization_sha256', 'data_files_sha256', 'order_sha256'):
        require(base[key] == historical[key], f'B1 mismatch: {key}')
    require(historical['updates'] == 750, 'Wrong B1 budget')
    for name, digest in source_hashes().items():
        require(sha(ROOT/name) == digest, f'Locked source changed: {name}')
    cfg = configuration(base['config'], read_json(ROOT/'latent_two/two.json'))
    return dict(base, variant='two', config=cfg,
        b1_checkpoint_sha256=frozen['checkpoint_sha256'],
        intervention='latent_steps 4 -> 2; unchanged upstream forward and loss factors',
        supervision='Upstream K+1 slots: 5 -> 3; excess equations merge into last slot; effective-slot averaging unchanged',
        selection='One fixed candidate; final update 750 only; no validation-driven early stopping; no test evaluation')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--init', type=Path)
    p.add_argument('--no-weights', action='store_true', help='Static audit only; never used to start training')
    args = p.parse_args()
    result = preflight(args.init, require_weights=not args.no_weights)
    print('PASS two-step preflight:', result['initialization_sha256'], result['order_sha256'])


if __name__ == '__main__':
    main()
