"""CPU recomputation of the three-arm validation comparison."""
import argparse
import csv
import math
import statistics as st
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import read_json, read_rows, require, sha, write_json
from e1.metrics import extract

ARMS = ('b1_4', 'b1_2', 'two_2')


def summarize(rows):
    require(bool(rows) and len({r['id'] for r in rows}) == len(rows), 'Empty or duplicate rows')
    correct = {a: {r['id'] for r in rows if r['outputs'][a]['correct']} for a in ARMS}
    base = correct['b1_4']
    result = {}
    for a in ARMS:
        times = [st.median(r['outputs'][a]['seconds']) for r in rows]
        result[a] = dict(n=len(rows), correct=len(correct[a]), em=len(correct[a])/len(rows),
            retained_ids=sorted(base & correct[a]), lost_ids=sorted(base-correct[a]),
            gained_ids=sorted(correct[a]-base), mean_seconds=st.mean(times),
            median_paired_speedup=st.median(st.median(r['outputs']['b1_4']['seconds']) /
                st.median(r['outputs'][a]['seconds']) for r in rows),
            mean_answer_tokens=st.mean(r['outputs'][a]['answer_tokens'] for r in rows),
            parse_failures=sum(r['outputs'][a]['prediction'] is None for r in rows),
            capped=sum(r['outputs'][a]['stop_reason']=='length' for r in rows))
    return dict(arms=result, trained_vs_early_exit=dict(
        retained_ids=sorted(correct['two_2'] & correct['b1_2']),
        lost_ids=sorted(correct['b1_2']-correct['two_2']),
        gained_ids=sorted(correct['two_2']-correct['b1_2'])),
        interpretation='Descriptive reused-validation comparison only; no statistical equivalence or automatic baseline replacement.')


def analyze(path):
    complete = read_json(path/'complete.json')
    require(complete['status']=='complete', 'Incomplete evaluation')
    for name, digest in complete['files'].items():
        require(sha(path/name)==digest, f'Raw file changed: {name}')
    cfg = read_json(path/'config.json')
    rows = read_rows(path/'predictions.jsonl')
    require(len(rows)==200 and [r['id'] for r in rows]==cfg['sample_ids'], 'Wrong validation rows')
    for r in rows:
        require(set(r['outputs'])==set(ARMS), 'Missing arm')
        gold = extract(str(r['answer']))
        require(gold is not None, 'Invalid gold')
        for o in r['outputs'].values():
            require(len(o['seconds'])==3 and all(math.isfinite(t) and t>0 for t in o['seconds']), 'Invalid timings')
            require(extract(o['raw_output'])==o['prediction'] and o['correct']==(o['prediction']==gold), 'Scoring mismatch')
    result = summarize(rows)
    require(result['arms']['b1_4']['correct']==12 and result['arms']['b1_2']['correct']==6, 'B1 parity failed')
    write_json(path/'summary.json', result)
    flat=[]
    for r in rows:
        for a in ARMS:
            o=r['outputs'][a]
            flat.append(dict(id=r['id'], gold=r['answer'], arm=a, prediction=o['prediction'],
                correct=o['correct'], median_seconds=st.median(o['seconds']), answer_tokens=o['answer_tokens']))
    with (path/'paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    lines=['# Matched two-step training vs frozen B1', '',
        'One candidate, original shared_init, 2,000 training questions, 750 updates. Final checkpoint only.', '',
        '| Arm | Correct | Retained /12 | Lost | Gained | Mean ms | Paired speedup |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,o in result['arms'].items():
        lines.append(f"| {a} | {o['correct']}/200 | {len(o['retained_ids'])}/12 | {len(o['lost_ids'])} | {len(o['gained_ids'])} | {o['mean_seconds']*1000:.2f} | {o['median_paired_speedup']:.3f}x |")
    lines += ['', 'b1_4: B1 trained at four steps; b1_2: same B1 with early exit; two_2: trained and evaluated at two steps.',
        'Timing: three interleaved repetitions per question, CUDA synchronized prefill + latent + greedy answer. Mean of per-question medians; paired speedup is the median of per-question ratios. Loading, tokenization, text decoding and analysis excluded.',
        'Generation length can affect latency; retain answer lengths and raw repeats.',
        'Upstream supervision changes automatically with K: K+1 slots (5 -> 3), excess equations merged into last slot. Loss factors and effective-slot averaging are unchanged.',
        'Improvement over early exit alone does not establish accuracy comparable to B1. Even equal totals do not prove equivalence. Single seed and reused validation; no test-set access or automatic baseline replacement.', '']
    (path/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    print('\n'.join(lines))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',type=Path,required=True)
    analyze(p.parse_args().run)
