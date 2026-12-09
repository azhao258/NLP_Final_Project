"""CPU audit of the downloaded B1/B2 metadata and probe outputs; no weight loading."""
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import ROOT, read_json, read_rows, write_json, sha, require, order_for, lr_scale, configuration
from e1.metrics import extract


def main():
    backup = ROOT / 'server_backup_baseline_tuning_20261124/baseline_tuning_runs'
    output = ROOT / 'baseline_tuning/final_analysis'
    summary = read_json(output / 'summary.json')
    remote = read_json(backup / 'comparison/summary.json')
    for key in ('models', 'ranking', 'pairing', 'training'):
        require(summary[key] == remote[key], f'Local/server comparison differs: {key}')
    lock = read_json(ROOT / 'baseline_tuning/lock.json')
    for source, digest in lock['protected_files'].items():
        require(sha(ROOT / source) == digest, f'Protected file changed: {source}')
    result = dict(status='PASS', weights_rehashed_locally=False, variants={})
    for variant in ('b1', 'b2'):
        cfg = configuration(variant, read_json(ROOT / 'e3/config.json'))
        formal = backup / variant
        pilot = backup / (variant + '_pilot')
        logs = {}
        for folder, count in ((formal, 750), (pilot, 60)):
            contract = read_json(folder / 'contract.json')
            require(contract['config'] == read_json(folder / 'config.json') == cfg, 'Configuration differs')
            require(contract['updates'] == count and contract['full_budget_updates'] == 750, 'Budget differs')
            for key in ('initialization_sha256', 'order_sha256', 'data_files_sha256'):
                require(contract[key] == lock[key], f'Contract differs: {key}')
            for source, digest in contract['source_sha256'].items():
                require(sha(ROOT / source) == digest, f'Source changed: {source}')
            require(read_json(folder / 'sample_order.json') == order_for(cfg), 'Sample order differs')
            require(read_json(folder / 'initialization.json')['sha256'] == lock['initialization_sha256'], 'Initialization differs')
            rows = read_rows(folder / 'train_log.jsonl')
            require([r['update'] for r in rows] == list(range(1, count + 1)), 'Missing/duplicate updates')
            for i, row in enumerate(rows):
                require(row['lr'] == cfg['learning_rate'] * lr_scale(i), 'LR differs')
                require(all(math.isfinite(x) for x in [row['grad_norm'], *row['losses'].values()]), 'Nonfinite value')
                losses = row['losses']
                require(abs(losses['loss'] - sum(v for k, v in losses.items() if k != 'loss')) < 2e-5, 'Loss sum differs')
            logs[count] = rows
            attempts = read_rows(folder / 'attempts.jsonl')
            starts = [a for a in attempts if a['event'] == 'start']
            sessions = read_rows(folder / 'sessions.jsonl')
            require([a['session_id'] for a in starts] == [s['session_id'] for s in sessions], 'Unaccounted attempts')
            expected = [(0, 750, 'complete')] if count == 750 else [(0, 50, 'paused'), (50, 60, 'complete')]
            require([(s['start_update'], s['completed_updates'], s['status']) for s in sessions] == expected, 'Resume coverage differs')
            require([a['resume'] for a in starts] == ([False] if count == 750 else [False, True]), 'Unexpected resume')
        require(read_json(pilot / 'pilot_check.json')['status'] == 'PASS', 'Pilot failed')
        require(read_json(formal / 'optimizer_groups.json') == read_json(pilot / 'optimizer_groups.json'), 'Optimizer groups differ')
        groups = read_json(formal / 'optimizer_groups.json')
        require(len(groups) == 1 and groups[0]['weight_decay'] == 0.01 and groups[0]['betas'] == [0.9, 0.999]
                and groups[0]['eps'] == 1e-8, 'Optimizer policy differs')
        for interval in ('0_50', '50_60'):
            changes = read_json(pilot / f'parameter_changes_{interval}.json')
            require(set(changes) == {'codi.', 'prj.', 'decoder.'} and all(math.isfinite(x) and x > 0 for x in changes.values()), 'Parameter group did not change')
        differences = [i + 1 for i, (a, b) in enumerate(zip(logs[60], logs[750]))
                       if any(a[k] != b[k] for k in ('losses', 'lr', 'grad_norm'))]
        probe = backup / (variant + '_probe')
        pcfg = read_json(probe / 'config.json')
        ecfg = read_json(backup / (variant + '_validation/config.json'))
        require(pcfg['checkpoint_sha256'] == ecfg['checkpoint_sha256'], 'Probe checkpoint differs')
        for source, digest in pcfg['sources'].items():
            require(sha(ROOT / source) == digest, f'Probe source changed: {source}')
        eval_rows = {r['id']: r for r in read_rows(backup / (variant + '_validation/validation.predictions.jsonl'))}
        totals = {}
        validation_differences = []
        for split in ('train', 'validation'):
            data = read_rows(ROOT / f'e3/data/{split}.jsonl')
            selected = [data[i] for i in sorted(random.Random(11).sample(range(len(data)), 32))]
            items = read_rows(probe / f'{split}.pairs.jsonl')
            require([x['id'] for x in items] == pcfg['ids'][split] == [x['id'] for x in selected], 'Probe sample differs')
            for row, gold in zip(items, selected):
                require(row['question'] == gold['question'] and row['gold'] == extract(str(gold['answer'])), 'Probe gold differs')
                for mode in ('reference', 'latent'):
                    raw = row[mode]['raw_output']
                    pred = extract(raw) if mode == 'latent' or re.search(r'The answer is\s*:|####', raw, re.I) else None
                    require(row[mode + '_prediction'] == pred and row[mode + '_correct'] == (pred == row['gold']), 'Probe score differs')
                if split == 'validation' and row['latent']['raw_output'] != eval_rows[row['id']]['raw_output']:
                    validation_differences.append(row['id'])
            totals[split] = dict(n=len(items))
            for mode in ('reference', 'latent'):
                totals[split].update({mode + '_correct': sum(x[mode + '_correct'] for x in items),
                                     mode + '_capped': sum(x[mode]['stop_reason'] == 'length' for x in items),
                                     mode + '_parse_failures': sum(x[mode + '_prediction'] is None for x in items)})
        require(totals == read_json(probe / 'summary.json'), 'Probe summary differs')
        result['variants'][variant] = dict(pilot_formal_first60_differing_updates=differences,
            pilot_formal_first60_max_abs_loss_difference=max(abs(a['losses']['loss'] - b['losses']['loss']) for a,b in zip(logs[60],logs[750])),
            pilot_formal_first60_max_abs_grad_norm_difference=max(abs(a['grad_norm'] - b['grad_norm']) for a,b in zip(logs[60],logs[750])),
            probe_validation_raw_output_differences=validation_differences, probe=totals,
            reported_checkpoint_sha256=ecfg['checkpoint_sha256'])
    budget = read_json(output / 'gpu_time_audit.json')
    result['this_round_gpu_hours'] = sum(r['seconds'] * r['gpu_count'] for r in budget['records']
        if r['source'].startswith('server_backup_baseline_tuning_20261124/')) / 3600
    result['project_recorded_lower_bound_gpu_hours'] = budget['recorded_lower_bound_gpu_hours']
    pair = summary['pairing']['v1_to_b1']
    a, b = len(pair['gained']), len(pair['lost'])
    result['v1_b1_exploratory_exact_mcnemar_p'] = min(1, 2 * sum(math.comb(a+b, i) for i in range(min(a,b)+1)) / 2**(a+b))
    write_json(output / 'completion_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
