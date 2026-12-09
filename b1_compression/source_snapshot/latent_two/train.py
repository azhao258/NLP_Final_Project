"""Train two steps from shared_init with B1's exact update function and schedule."""
import argparse
import subprocess
import sys
import time
import uuid
import json
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latent_two.protocol import (ROOT, preflight, read_json, read_rows, require,
    write_json, order_for, lr_scale, validate_state, source_hashes)
from baseline_tuning.train import (make_optimizer, update, reconcile_log, append,
    check_runtime, build, save, rng_state, restore_rng, validate, set_seed, torch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'latent_two_runs/two')
    p.add_argument('--init', type=Path, default=ROOT/'e3_runs/shared_init.pt')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--pause-at', type=int, choices=(2, 50), help='Save an exact optimizer boundary; resume the same 750-update run')
    args = p.parse_args()
    runtime = check_runtime()
    protocol = preflight(args.init)
    cfg = protocol['config']
    contract = dict(protocol, pilot_updates=0, updates=750,
        run_directory=str(args.output.resolve()),
        optimizer_policy='v1 single group; all trainable wd=0.01',
        source_sha256=source_hashes(), runtime=runtime)
    checkpoint = args.output/'last.pt'
    if args.resume:
        require(checkpoint.is_file() and read_json(args.output/'contract.json') == contract,
                'Resume needs the same run, contract and checkpoint')
    else:
        require(not args.output.exists(), 'Use a new output directory; never overwrite an existing run')
        args.output.mkdir(parents=True)
        write_json(args.output/'contract.json', contract)
        write_json(args.output/'config.json', cfg)
        write_json(args.output/'sample_order.json', order_for(cfg))
    session_id = uuid.uuid4().hex
    wall_start = time.perf_counter()
    append(args.output/'attempts.jsonl', dict(session_id=session_id, event='start', resume=args.resume,
        utc=datetime.now(timezone.utc).isoformat(), gpu_count=1))
    done = start_update = 0
    status = 'failed'
    loop_start = None
    try:
        set_seed(cfg['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = build(cfg)
        # Steps are control flow, not parameter shapes: load original four-step initialization strictly.
        initial = torch.load(args.init, map_location='cpu', weights_only=False)
        require(initial['config'] == read_json(ROOT/'e3/config.json'), 'Initial config differs from original v1')
        require(initial['source_sha256'] == read_json(ROOT/'e3/frozen_v1.json')['training_contract']['source_sha256'],
                'Initial source provenance differs')
        model.load_state_dict(initial['model'], strict=True)
        initial_rng = initial['rng']
        del initial
        write_json(args.output/'initialization.json', dict(sha256=protocol['initialization_sha256'],
            path=str(args.init), base='openai-community/gpt2', released_checkpoint_used=False,
            trained_b1_used=False))
        model.cuda().train()
        require(all(p.dtype == torch.float32 for p in model.parameters()), 'FP32 master weights required')
        require(model.num_latent == 2, 'Training must actually use two latent iterations')
        optimizer, group_report = make_optimizer(model, cfg)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        write_json(args.output/'optimizer_groups.json', group_report)
        restore_rng(initial_rng)
        if args.resume:
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            validate_state(state, contract)
            require(state['updates'] < 750, 'Run already complete')
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            done = state['updates']
            restore_rng(state['rng'])
            del state
            reconcile_log(args.output/'train_log.jsonl', done)
        start_update = done
        endpoint = args.pause_at or 750
        require(done < endpoint, 'Pause point already reached')
        write_json(args.output/'parameters.json', dict(total=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            groups={key: sum(p.numel() for n,p in model.named_parameters() if p.requires_grad and n.startswith(key))
                    for key in ('codi.', 'prj.', 'decoder.')}))
        (args.output/f'environment_{session_id}.txt').write_text(
            subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf8')
        rows = read_rows(ROOT/'e3/data/train.jsonl')
        val = read_rows(ROOT/'e3/data/validation.jsonl')
        order = order_for(cfg)
        torch.cuda.reset_peak_memory_stats()
        loop_start = time.perf_counter()
        for step in range(done, endpoint):
            record = update(model, rows, order[step], step, optimizer, scheduler)
            done = step + 1
            record.update(elapsed_seconds=time.perf_counter()-loop_start, session_id=session_id)
            if done % 250 == 0:
                record['validation'] = validate(model, val, cfg)
            append(args.output/'train_log.jsonl', record)
            print(json.dumps(record), flush=True)
            if done % 50 == 0 or done == endpoint:
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'Nonfinite saved parameter')
                save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng_state(), updates=done, config=cfg,
                    contract=contract, init_sha256=protocol['initialization_sha256']))
        torch.cuda.synchronize()
        status = 'complete' if done == 750 else 'paused'
        if status == 'complete':
            write_json(args.output/'complete.json', dict(status=status, updates=done,
                config=cfg, initialization_sha256=protocol['initialization_sha256']))
    finally:
        append(args.output/'sessions.jsonl', dict(session_id=session_id, start_update=start_update,
            completed_updates=done, seconds=time.perf_counter()-wall_start, gpu_count=1, status=status,
            loop_seconds=None if loop_start is None else time.perf_counter()-loop_start,
            note='Includes load/save and caught failures; SIGKILL needs external accounting.'))
        append(args.output/'attempts.jsonl', dict(session_id=session_id, event='end', status=status,
            utc=datetime.now(timezone.utc).isoformat()))
    print(status.upper(), checkpoint, flush=True)


if __name__ == '__main__':
    main()
