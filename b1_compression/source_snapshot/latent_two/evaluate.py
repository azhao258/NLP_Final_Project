"""Re-time B1 four/two steps alongside the final trained two-step candidate."""
import argparse
import itertools
import math
import sys
import time
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import (ROOT, preflight, read_json, read_rows, require, sha,
    write_json, source_hashes, validate_state)
from latent_two.analyze import ARMS, analyze
from e1.metrics import extract


def run(args):
    import torch
    from baseline_tuning.train import check_runtime, build
    from common import generate
    runtime=check_runtime()
    protocol=preflight()
    frozen=read_json(ROOT/'baseline_next/frozen_b1.json')
    require(sha(args.b1)==frozen['checkpoint_sha256'],'Wrong B1 checkpoint')
    # The archived early-exit outputs must match the already verified experiment.
    exit_cfg=read_json(args.early_exit/'config.json')
    exit_done=read_json(args.early_exit/'complete.json')
    for n,h in read_json(ROOT/'latent_two/lock.json')['early_exit_sha256'].items():
        require(sha(args.early_exit/n)==h,f'Wrong frozen early-exit reference: {n}')
    for n,h in exit_done['files'].items(): require(sha(args.early_exit/n)==h, f'Changed early-exit export: {n}')
    require(exit_cfg['checkpoint_sha256']==frozen['checkpoint_sha256'] and not exit_cfg['smoke'], 'Wrong early-exit run')
    rows=read_rows(ROOT/'e3/data/validation.jsonl')
    archived=read_rows(args.early_exit/'predictions.jsonl')
    require([r['id'] for r in rows]==[r['id'] for r in archived], 'Early-exit IDs differ')
    for row,old in zip(rows,archived):
        require(row['question']==old['question'] and extract(str(row['answer']))==extract(str(old['answer'])), 'Early-exit data differ')
    torch.manual_seed(11)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    models={}
    for name,path in (('b1',args.b1),('two',args.checkpoint)):
        state=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        if name=='two':
            for key,value in protocol.items(): require(state['contract'][key]==value, f'Candidate provenance differs: {key}')
            require(state['contract']['source_sha256']==source_hashes(),'Candidate source differs')
            require(state['contract']['runtime']==runtime,'Use the same runtime/GPU as training')
            validate_state(state,state['contract'],formal=True)
        else:
            require(state['config']==frozen['training_contract']['config'] and state['updates']==750,'Wrong B1 configuration')
        model=build(state['config'])
        model.load_state_dict(state['model'],strict=True)
        model.to(device='cuda',dtype=torch.bfloat16).eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        models[name]=model
        del state
    arms={'b1_4':(models['b1'],4),'b1_2':(models['b1'],2),'two_2':(models['two'],2)}
    versions={name:{n:p._version for n,p in m.named_parameters()} for name,m in models.items()}
    args.output.mkdir(parents=True)
    write_json(args.output/'config.json',dict(checkpoints_sha256={'b1':sha(args.b1),'two':sha(args.checkpoint)},
        config=protocol['config'], training_updates=750, runtime=runtime, sample_ids=[r['id'] for r in rows],
        precision='BF16 weights and autocast', greedy=True, batch_size=1, repeats=3, warmups_per_arm=5,
        source_sha256=source_hashes(),early_exit_predictions_sha256=sha(args.early_exit/'predictions.jsonl'),
        scope='Reused validation only; no test; final 750-update checkpoint only'))
    permutations=list(itertools.permutations(ARMS))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for model,k in arms.values():
            for _ in range(5): generate(model,rows[0]['question'],k,64)
        with (args.output/'predictions.jsonl').open('w',encoding='utf8') as stream:
            for i,(row,old) in enumerate(zip(rows,archived)):
                outputs={}; orders=[]
                for repeat in range(3):
                    order=permutations[(i+repeat)%6]; orders.append(order)
                    for a in order:
                        model,k=arms[a]
                        out=generate(model,row['question'],k,64,timed=True)
                        elapsed=out.pop('latency_seconds')
                        require(math.isfinite(elapsed) and elapsed>0,'Invalid time')
                        if a in outputs:
                            require(out['token_ids']==outputs[a]['token_ids'],'Nondeterministic generation')
                            outputs[a]['seconds'].append(elapsed)
                        else:
                            prediction=extract(out['raw_output'])
                            outputs[a]=dict(out,prediction=prediction,correct=prediction==extract(str(row['answer'])),seconds=[elapsed])
                for a,k in (('b1_4','4'),('b1_2','2')):
                    require(outputs[a]['token_ids']==old['outputs'][k]['token_ids'] and
                            outputs[a]['correct']==old['outputs'][k]['correct'],f'B1 parity failed: {row["id"]}, {a}')
                stream.write(json.dumps(dict(id=row['id'],question=row['question'],answer=row['answer'],
                    orders=orders,outputs=outputs),ensure_ascii=False)+'\n'); stream.flush()
                print(f'{i+1}/200: '+ ' '.join(f'{a}={int(outputs[a]["correct"])}' for a in ARMS),flush=True)
    for name,m in models.items():
        require(all(p._version==versions[name][n] and p.grad is None for n,p in m.named_parameters()),'Evaluation changed parameters')
    write_json(args.output/'complete.json',dict(status='complete', b1_parity_rows=200,
        no_parameter_updates=True, files={n:sha(args.output/n) for n in ('config.json','predictions.jsonl')}))
    analyze(args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'latent_two_runs/two/last.pt')
    p.add_argument('--b1',type=Path,default=ROOT/'baseline_tuning_runs/b1/last.pt')
    p.add_argument('--early-exit',type=Path,default=ROOT/'latent_exit_runs/validation200')
    p.add_argument('--output',type=Path,default=ROOT/'latent_two_runs/validation200')
    args=p.parse_args()
    require(not args.output.exists(),'Use a new evaluation directory; partial results are preserved')
    start=time.perf_counter(); status='failed'
    try:
        run(args); status='complete'
    finally:
        if args.output.exists(): write_json(args.output/'session.json',dict(status=status,seconds=time.perf_counter()-start,gpu_count=1))


if __name__=='__main__': main()
