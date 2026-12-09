"""Recompute paired early-exit diagnostics from hash-checked raw exports."""
import argparse
import csv
import math
import statistics as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import read_json, read_rows, require, sha, write_json


def summarize(rows):
    require(bool(rows) and len({r['id'] for r in rows}) == len(rows), 'Empty or duplicate rows')
    result = {}
    base = {r['id'] for r in rows if r['outputs']['4']['correct']}
    for k in ('4', '3', '2'):
        correct = {r['id'] for r in rows if r['outputs'][k]['correct']}
        times = [st.median(r['outputs'][k]['seconds']) for r in rows]
        deltas = [r['outputs'][k]['answer_nll'] - r['outputs']['4']['answer_nll'] for r in rows]
        ratios = [st.median(r['outputs']['4']['seconds']) / st.median(r['outputs'][k]['seconds']) for r in rows]
        result[k] = dict(n=len(rows), correct=len(correct), em=len(correct)/len(rows),
            retained_ids=sorted(base & correct), lost_ids=sorted(base-correct), gained_ids=sorted(correct-base),
            retention=len(base & correct)/len(base) if base else None,
            mean_answer_nll=st.mean(r['outputs'][k]['answer_nll'] for r in rows),
            mean_nll_delta_vs4=st.mean(deltas), median_nll_delta_vs4=st.median(deltas),
            nll_worse=sum(d > 0 for d in deltas), nll_better=sum(d < 0 for d in deltas),
            mean_seconds=st.mean(times), median_seconds=st.median(times),
            p95_seconds=sorted(times)[max(0, math.ceil(.95*len(times))-1)],
            median_paired_speedup=st.median(ratios),
            mean_answer_tokens=st.mean(r['outputs'][k]['answer_tokens'] for r in rows),
            parse_failures=sum(r['outputs'][k]['prediction'] is None for r in rows),
            capped=sum(r['outputs'][k]['stop_reason']=='length' for r in rows))
    return result


def analyze(path):
    complete = read_json(path/'complete.json')
    for name, digest in complete['files'].items():
        require(sha(path/name)==digest, f'Raw export changed: {name}')
    rows = read_rows(path/'predictions.jsonl')
    cfg = read_json(path/'config.json')
    require([r['id'] for r in rows] == cfg['sample_ids'], 'Missing/reordered samples')
    require(len(rows)==(6 if cfg['smoke'] else 200), 'Incomplete run')
    for r in rows:
        require(set(r['outputs'])=={'4','3','2'}, 'Missing arm')
        for o in r['outputs'].values():
            require(len(o['seconds'])==3 and all(t>0 for t in o['seconds']), 'Missing timings')
    summary = summarize(rows)
    write_json(path/'summary.json', summary)
    flat = []
    for r in rows:
        b = r['outputs']['4']
        for k, o in r['outputs'].items():
            flat.append(dict(id=r['id'], gold=r['answer'], steps=k, prediction=o['prediction'],
                correct=o['correct'], retained=b['correct'] and o['correct'],
                lost=b['correct'] and not o['correct'], gained=not b['correct'] and o['correct'],
                answer_nll=o['answer_nll'], nll_delta_vs4=o['answer_nll']-b['answer_nll'],
                median_seconds=st.median(o['seconds']), answer_tokens=o['answer_tokens']))
    with (path/'paired.csv').open('w', newline='', encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines=['# B1 inference-only early exit', '',
        'SMOKE ONLY; not scientific results.' if cfg['smoke'] else 'Same frozen B1 checkpoint; fixed validation200; no parameter updates.', '',
        '| Steps | Correct | Retained / B1 correct | Lost | Gained | NLL delta vs4 | Mean ms | Paired speedup |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,o in summary.items():
        lines.append(f"| {k} | {o['correct']}/{o['n']} | {len(o['retained_ids'])}/{summary['4']['correct']} | {len(o['lost_ids'])} | {len(o['gained_ids'])} | {o['mean_nll_delta_vs4']:.6f} | {1000*o['mean_seconds']:.2f} | {o['median_paired_speedup']:.3f}x |")
    lines += ['', 'Latency: per-question median of 3 repeats, then mean across questions. GPU-synchronized prefill + latent + greedy answer; excludes loading, tokenization, decoding, NLL and explanations.',
        'NLL: teacher-forced numeric answer suffix including EOS, after the fixed answer prefix; positive delta is worse. This is auxiliary evidence, not free-generation accuracy.',
        'Inspect paired.csv and retained/lost/gained IDs in summary.json. Equal totals can hide different solved questions.',
        'Exploratory reused validation set; low baseline accuracy and one checkpoint. No equivalence/non-inferiority claim, no automatic training decision. Early-exit failure does not rule out matched shorter-budget training.', '']
    (path/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    print('\n'.join(lines),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    analyze(p.parse_args().run)
