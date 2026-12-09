"""B1/B2 only: unchanged official forward and v1 optimization, exact boundary resume."""
import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_tuning.protocol import (ROOT, RATES, preflight, read_json, read_rows, require,
                                      sha, write_json, order_for, lr_scale, validate_state)
sys.path.insert(0, str(ROOT / "e3"))
import torch
from transformers import set_seed
from common import build, tensor_batch
from e3.train import rng_state, restore_rng, save, validate

SOURCE_FILES = ("baseline_tuning/train.py", "baseline_tuning/protocol.py", "baseline_tuning/lock.json",
                "e3/common.py", "e3/train.py", "SIM-CoT/CODI/src/model.py", "e1/metrics.py")
LOSS_NAMES = ("loss", "ce_loss", "distill_loss", "ref_ce_loss", "explain_loss")


def make_optimizer(model, cfg):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([p for _, p in named], lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    return opt, [dict(names=[n for n, _ in named], weight_decay=cfg["weight_decay"], betas=[.9, .999], eps=1e-8)]


def update(model, rows, indices, step, optimizer, scheduler, device="cuda"):
    """The v1 forward/backward path; CPU autocast disabled for structural tests."""
    optimizer.zero_grad(set_to_none=True)
    losses = {}
    for index in indices:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            result = model(**tensor_batch(rows[index], model, device), step=step, step_ratio=step / 750)
            loss = result["loss"]
        for name in LOSS_NAMES:
            require(bool(torch.isfinite(result[name]).all()), f"Nonfinite {name} at {step + 1}, {rows[index]['id']}")
            losses[name] = losses.get(name, 0.0) + float(result[name].detach()) / len(indices)
        (loss / len(indices)).backward()
        del result, loss
    parameters = [p for p in model.parameters() if p.requires_grad]
    grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    return dict(update=step + 1, epoch=step // 250 + 1, losses=losses, lr=lr, grad_norm=float(grad))


def reconcile_log(path, done):
    """Keep committed rows; preserve crash tail (including a partial JSON line) separately."""
    require(path.is_file(), "Resume log missing")
    raw = path.read_text(encoding="utf8").splitlines(keepends=True)
    require(len(raw) >= done, "Checkpoint is ahead of available log")
    kept = [json.loads(line) for line in raw[:done]]
    require([r["update"] for r in kept] == list(range(1, done + 1)), "Committed log has gaps/duplicates")
    if len(raw) > done:
        path.with_name(f"uncommitted_log_{uuid.uuid4().hex}.jsonl").write_text("".join(raw[done:]), encoding="utf8")
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(raw[:done]), encoding="utf8")
        temporary.replace(path)


def append(path, record):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record) + "\n")


def check_runtime():
    import transformers
    import peft
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A BF16 CUDA GPU is required")
    require(torch.cuda.device_count() == 1, "Set CUDA_VISIBLE_DEVICES to a single GPU")
    require(torch.__version__.split("+")[0] == "2.7.1" and transformers.__version__ == "4.52.4"
            and peft.__version__ == "0.15.2", "Use torch 2.7.1 / transformers 4.52.4 / peft 0.15.2")
    return dict(torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=RATES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path, default=ROOT / "e3_runs/shared_init.pt")
    p.add_argument("--pilot-updates", type=int, choices=(0, 60), default=0)
    p.add_argument("--pause-at", type=int, choices=(50,), help="Pilot-only intentional save/exit for resume check")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    require(args.pause_at is None or args.pilot_updates == 60, "Pause is only for the pilot")
    runtime = check_runtime()
    protocol = preflight(args.variant, args.init)
    cfg = protocol["config"]
    stop = args.pilot_updates or 750
    contract = dict(protocol, pilot_updates=args.pilot_updates, updates=stop,
                    run_directory=str(args.output.resolve()), optimizer_policy="v1 single group; all trainable wd=0.01",
                    source_sha256={name: sha(ROOT / name) for name in SOURCE_FILES}, runtime=runtime)
    checkpoint = args.output / "last.pt"
    if args.resume:
        require(checkpoint.is_file() and read_json(args.output / "contract.json") == contract,
                "Resume requires the same run, contract and saved checkpoint")
    else:
        require(not args.output.exists(), "Use a new output directory; existing runs are never overwritten")
        args.output.mkdir(parents=True)
        write_json(args.output / "contract.json", contract)
        write_json(args.output / "config.json", cfg)
        write_json(args.output / "sample_order.json", order_for(cfg))
    session_id = uuid.uuid4().hex
    wall_start = time.perf_counter()
    append(args.output / "attempts.jsonl", dict(session_id=session_id, event="start", resume=args.resume,
           utc=datetime.now(timezone.utc).isoformat(), gpu_count=1))
    done = start_update = 0
    status = "failed"
    loop_start = None
    try:
        set_seed(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = build(cfg)
        initial = torch.load(args.init, map_location="cpu", weights_only=False)
        require(initial["config"] == read_json(ROOT / "e3/config.json"), "Initial config differs from v1")
        require(initial["source_sha256"] == read_json(ROOT / "e3/frozen_v1.json")["training_contract"]["source_sha256"],
                "Initial source provenance differs")
        model.load_state_dict(initial["model"], strict=True)
        initial_rng = initial["rng"]
        del initial
        write_json(args.output / "initialization.json", dict(sha256=protocol["initialization_sha256"],
            path=str(args.init), base="openai-community/gpt2", released_checkpoint_used=False))
        model.cuda().train()
        require(all(p.dtype == torch.float32 for p in model.parameters()), "FP32 master weights required")
        optimizer, group_report = make_optimizer(model, cfg)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        write_json(args.output / "optimizer_groups.json", group_report)
        restore_rng(initial_rng)
        if args.resume:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            validate_state(state, contract)
            model.load_state_dict(state["model"], strict=True)
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            done = state["updates"]
            require(done < stop, "Run already complete")
            restore_rng(state["rng"])
            del state
            reconcile_log(args.output / "train_log.jsonl", done)
        start_update = done
        endpoint = args.pause_at or stop
        require(done < endpoint, "Pause point has already been reached")
        parameters = [p for p in model.parameters() if p.requires_grad]
        write_json(args.output / "parameters.json", dict(total=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in parameters),
            groups={key: sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith(key))
                    for key in ("codi.", "prj.", "decoder.")}))
        (args.output / f"environment_{session_id}.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf8")
        rows = read_rows(ROOT / "e3/data/train.jsonl")
        val = read_rows(ROOT / "e3/data/validation.jsonl")
        order = order_for(cfg)
        # Deterministic per-group probes do not consume RNG or change the loss.
        probes = {}
        for key in ("codi.", "prj.", "decoder."):
            probes[key] = [(n, p, p.detach().clone()) for n, p in model.named_parameters()
                           if p.requires_grad and n.startswith(key)] if args.pilot_updates else []
        torch.cuda.reset_peak_memory_stats()
        loop_start = time.perf_counter()
        for step in range(done, endpoint):
            record = update(model, rows, order[step], step, optimizer, scheduler)
            done = step + 1
            record.update(elapsed_seconds=time.perf_counter() - loop_start, session_id=session_id)
            if done % 250 == 0 and not args.pilot_updates:
                record["validation"] = validate(model, val, cfg)
            append(args.output / "train_log.jsonl", record)
            print(json.dumps(record), flush=True)
            if done % 50 == 0 or done == endpoint:
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Nonfinite saved parameter")
                save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), rng=rng_state(), updates=done, config=cfg,
                    contract=contract, init_sha256=protocol["initialization_sha256"]))
        if args.pilot_updates:
            delta = {key: max(float((p.detach() - old).abs().max()) for _, p, old in items)
                     for key, items in probes.items()}
            require(all(math.isfinite(x) and x > 0 for x in delta.values()), "A trainable module did not update")
            write_json(args.output / f"parameter_changes_{start_update}_{done}.json", delta)
        torch.cuda.synchronize()
        status = "complete" if done == stop else "paused"
    finally:
        seconds = time.perf_counter() - wall_start
        append(args.output / "sessions.jsonl", dict(session_id=session_id, start_update=start_update,
            completed_updates=done, seconds=seconds, gpu_count=1, status=status,
            loop_seconds=None if loop_start is None else time.perf_counter() - loop_start,
            note="Whole attempt after preflight, including load/save and caught failures; SIGKILL needs external accounting."))
        append(args.output / "attempts.jsonl", dict(session_id=session_id, event="end", status=status,
               utc=datetime.now(timezone.utc).isoformat()))
    print(status.upper(), checkpoint, flush=True)


if __name__ == "__main__":
    main()
