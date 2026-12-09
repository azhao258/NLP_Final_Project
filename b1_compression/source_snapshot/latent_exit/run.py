"""B1 4/3/2-step inference only. No optimizer, training, or test-set evaluation."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline_next.protocol import ROOT, preflight, read_json, read_rows, require, sha, write_json, extract
from latent_exit.analyze import analyze


def run(args):
    import torch
    sys.path.insert(0,str(ROOT/'e3'))
    from common import build, generate
    from e5.p0_diagnose import reasoner_intervention
    from baseline_tuning.train import check_runtime
    runtime=check_runtime()
    frozen=preflight()
    for name,digest in read_json(ROOT/'latent_exit/lock.json')['files'].items():
        require(sha(ROOT/name)==digest, f'Changed source: {name}')
    require(sha(args.checkpoint)==frozen['checkpoint_sha256'],'Wrong B1 checkpoint')
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    cfg=state['config']
    require(state['updates']==750 and cfg==frozen['training_contract']['config'],'B1 configuration mismatch')
    for key in ('variant','initialization_sha256','data_files_sha256','order_sha256','source_sha256'):
        require(state['contract'][key]==frozen['training_contract'][key],f'Provenance mismatch: {key}')
    archive_cfg=read_json(args.b1_validation/'config.json')
    require(archive_cfg['checkpoint_sha256']==frozen['checkpoint_sha256'] and
            archive_cfg['precision']=='BF16 weights and autocast' and archive_cfg['config']==cfg,'Wrong archive')
    all_rows=read_rows(ROOT/'e3/data/validation.jsonl')
    old=read_rows(args.b1_validation/'validation.predictions.jsonl')
    archive={r['id']:r for r in old}
    require(len(all_rows)==len(old)==len(archive)==200,'Incomplete validation set')
    require(set(archive)=={r['id'] for r in all_rows},'Archive IDs mismatch')
    for r in all_rows:
        a=archive[r['id']]
        require(a['question']==r['question'] and extract(str(a['answer']))==extract(str(r['answer'])), 'Archive content mismatch')
        require(a['correct']==(extract(a['raw_output'])==extract(str(r['answer']))),'Archive correctness mismatch')
    require(sum(r['correct'] for r in old)==12,'B1 archive must have 12/200 correct')
    rows=all_rows[:6] if args.smoke else all_rows
    write_json(args.output/'config.json',dict(checkpoint_sha256=frozen['checkpoint_sha256'],
        config=cfg,runtime=runtime,smoke=args.smoke,sample_ids=[r['id'] for r in rows],
        precision='BF16 weights and autocast',greedy=True,batch_size=1,steps=[4,3,2],
        repeats=3,warmups_per_arm=5,order='cycle all six permutations by question and repeat',
        source_lock=read_json(ROOT/'latent_exit/lock.json'),
        archive_sha256={n:sha(args.b1_validation/n) for n in ('config.json','validation.predictions.jsonl')},
        scope='Inference only; validation only; no training or automatic training launch'))
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=build(cfg)
    model.load_state_dict(state['model'],strict=True)
    del state
    model.to(device='cuda',dtype=torch.bfloat16).eval()
    for p in model.parameters(): p.requires_grad_(False)
    versions={n:p._version for n,p in model.named_parameters()}
    orders=list(itertools.permutations((4,3,2)))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for k in (4,3,2):
            for _ in range(5): generate(model,rows[0]['question'],k,cfg['answer_max_tokens'])
        with (args.output/'predictions.jsonl').open('w',encoding='utf8') as stream:
            for i,row in enumerate(rows):
                outputs={}; run_orders=[]
                for repeat in range(3):
                    order=orders[(i+repeat)%6]; run_orders.append(order)
                    for k in order:
                        o=generate(model,row['question'],k,cfg['answer_max_tokens'],timed=True)
                        elapsed=o.pop('latency_seconds')
                        require(math.isfinite(elapsed) and elapsed>0,'Invalid timing')
                        if str(k) in outputs:
                            require(o['token_ids']==outputs[str(k)]['token_ids'],'Nondeterministic generation')
                            outputs[str(k)]['seconds'].append(elapsed)
                        else:
                            prediction=extract(o['raw_output']); gold=extract(str(row['answer']))
                            require(gold is not None,'Gold parse failed')
                            outputs[str(k)]=dict(o,prediction=prediction,correct=prediction==gold,seconds=[elapsed])
                require(outputs['4']['token_ids']==archive[row['id']]['token_ids'] and
                        outputs['4']['correct']==archive[row['id']]['correct'],f"4-step archive parity failed: {row['id']}")
                # NLL and its auxiliary generation are outside measured regions.
                for k in (4,3,2):
                    score=reasoner_intervention(model,row,k,cfg['answer_max_tokens'])
                    require(score['token_ids']==outputs[str(k)]['token_ids'],'Scoring/generation parity failed')
                    require(math.isfinite(score['answer_nll']),'Nonfinite NLL')
                    outputs[str(k)]['answer_nll']=score['answer_nll']
                stream.write(json.dumps(dict(id=row['id'],question=row['question'],answer=row['answer'],
                    orders=run_orders,outputs=outputs),ensure_ascii=False,allow_nan=False)+'\n'); stream.flush()
                print(f"{i+1}/{len(rows)}: "+' '.join(f"k{k}={int(outputs[str(k)]['correct'])}" for k in (4,3,2)),flush=True)
    require(all(p._version==versions[n] and p.grad is None for n,p in model.named_parameters()),'Parameters changed')
    write_json(args.output/'complete.json',dict(status='complete',no_parameter_updates=True,
        archived_4step_parity=True,files={n:sha(args.output/n) for n in ('config.json','predictions.jsonl')}))
    analyze(args.output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'baseline_tuning_runs/b1/last.pt')
    p.add_argument('--b1-validation',type=Path,default=ROOT/'baseline_tuning_runs/b1_validation')
    p.add_argument('--output',type=Path,required=True); p.add_argument('--smoke',action='store_true')
    args=p.parse_args(); require(not args.output.exists(),'Use a fresh output directory')
    args.output.mkdir(parents=True); start=time.perf_counter(); status='failed'
    try:
        run(args); status='complete'; print('COMPLETE',args.output,flush=True)
    finally:
        write_json(args.output/'session.json',dict(status=status,seconds=time.perf_counter()-start,
            gpu_count=1,scope='Whole diagnostic including load/I/O/NLL; not inference latency'))
