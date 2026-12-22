"""Run one guarded byte-LM profile in this process. See docs/MLX_SCALE.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import mlx.core as mx
import numpy as np

from examples.decoder_mlx import Decoder, PROFILES, dimensions
from examples.scale_runtime import Guard, estimate, memory, restore, save


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), default=str, allow_nan=False), flush=True)


class Data:
    def __init__(self, args):
        self.batch, self.context, self.seed = args.batch, args.context, args.seed
        raw = (Path(__file__).resolve().parents[1]/"data/tinyshakespeare.txt").read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        self.data = np.frombuffer(raw, np.uint8)
        self.split = 9*len(raw)//10
        self.offsets = np.arange(self.context+1)
        count = args.val_batches*self.batch
        if count*self.context+1 > len(raw)-self.split:
            raise ValueError("validation exceeds the held-out partition")
        offsets = np.linspace(self.split, len(raw)-self.context-1, count, dtype=np.int64)
        self.valid = [self.windows(x) for x in np.split(offsets, args.val_batches)]

    def windows(self, starts):
        return mx.array(self.data[starts[:, None]+self.offsets], mx.int32)

    def train(self, step):
        starts = np.random.default_rng([self.seed, step]).integers(
            0, self.split-self.context, self.batch)
        return self.windows(starts)


def movement(model, before, usage):
    after = model.fingerprints()
    moved = {k: before[k] != v for k, v in after.items()}
    required = [k for k in before if not k.endswith(".down")]
    if model.routers:
        k = model.routers[0]
        routed = [k+f"e{i}.down" for i, count in enumerate(usage[k]) if count]
        if not routed or not any(moved[name] for name in routed):
            raise RuntimeError("no routed expert changed")
        if any(moved[name] for name in before if name.endswith(".down") and name not in routed):
            raise RuntimeError("idle expert changed")
    if not all(moved[k] for k in required):
        raise RuntimeError(f"missing updates: {moved}")
    return moved


def run(a):
    spec = dimensions(a.arch, a.profile)
    tokens = a.batch*a.context
    plan = estimate(spec, tokens, a.context, a.group)
    if a.plan:
        emit("plan", arch=a.arch, profile=a.profile, tokens=tokens, context=a.context, **spec, **plan)
        return
    if a.cpu and a.profile != "tiny":
        raise ValueError("CPU is limited to --profile tiny")
    if a.cpu:
        mx.set_default_device(mx.cpu)
    emit("device", mlx=mx.__version__, os=platform.platform(), hardware=mx.device_info(),
         **spec, **plan)
    guard = Guard(a.cpu, 0 if a.device else plan["need_MiB"])
    emit("memory_guard", **guard.report)
    if a.device:
        return
    data = Data(a)
    cfg = dict(profile=a.profile, arch=a.arch, backend="packed" if a.cpu else "metal",
               seed=a.seed, batch=a.batch, context=a.context, lr=a.lr, adam_lr=a.adam_lr,
               corpus_sha256=data.digest)
    emit("config", **cfg, steps=a.steps, warmup=a.warmup, group=a.group,
         val_batches=a.val_batches, tokens_per_step=tokens, train_bytes=data.split,
         heldout_bytes=len(data.data)-data.split, resume=a.resume)
    started = time.perf_counter()
    mx.reset_peak_memory()

    def built(n):
        report = n == 1 or n % 4 == 0 or n == spec["depth"]
        stats = guard.check(report)
        if report:
            emit("init", blocks=n, **memory(), **stats)

    model = Decoder(cfg, built)
    if a.resume:
        restore(model, a.resume, guard)
    start_step = model.step
    init_peak = memory()["peak_MiB"]
    mx.clear_cache()
    baseline = model.validate(data.valid)
    initial = model.fingerprints()
    emit("ready", step=start_step, init_peak_MiB=init_peak, heldout_ce=baseline,
         state_bytes=sum(l.persistent_bytes() for l in model.layers.values()),
         startup_seconds=round(time.perf_counter()-started, 3), **memory(), **guard.check())
    mx.reset_peak_memory()
    usage = {k: np.zeros(4, dtype=np.int64) for k in model.routers}
    train_seconds = loss_sum = 0.
    tick = time.perf_counter()
    for i in range(1, a.steps+1):
        # Warmup updates count towards the requested total and checkpoint step.
        start = time.perf_counter()
        ce = model.train_batch(data.train(model.step), a.group)
        mx.synchronize()
        elapsed = time.perf_counter()-start
        for k, counts in model.routes.items():
            usage[k] += counts
        if i > a.warmup:
            train_seconds += elapsed
            loss_sum += ce
        log = i == 1 or i == a.warmup or i % a.log_every == 0 or i == a.steps
        validate = i == a.steps or (a.eval_every and model.step % a.eval_every == 0)
        write = a.save_dir and (i == a.steps or (a.save_every and model.step % a.save_every == 0))
        inspect = log or validate or write or i % 5 == 0
        stats = guard.check(inspect)
        if log or validate or write:
            measured = max(i-a.warmup, 0)
            model.check_finite()
            report = dict(step=model.step, run_steps=i, measured_steps=measured, train_ce=ce,
                          train_ce_mean=loss_sum/measured if measured else None,
                          tokens_per_second=tokens*measured/train_seconds if measured else None,
                          step_seconds=elapsed, train_seconds=train_seconds,
                          wall_seconds=time.perf_counter()-tick, **memory(), **stats)
            if usage:
                report["expert_tokens"] = {k: v.tolist() for k, v in usage.items()}
                report["experts_used"] = sum(int((v > 0).sum()) for v in usage.values())
            if validate:
                report["heldout_ce"] = model.validate(data.valid)
                report["heldout_delta"] = report["heldout_ce"]-baseline
            if i == a.steps:
                report["moved"] = movement(model, initial, usage)
                for k, counts in usage.items():
                    if counts.sum() != tokens*i:
                        raise RuntimeError(f"routing mismatch {k}")
            if write:
                report["checkpoint"] = str(save(model, a.save_dir, guard))
            report.update(memory())
            guard.check(False)
            emit("complete" if i == a.steps else "progress", **report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true", help="packed tiny only")
    p.add_argument("--device", action="store_true", help="report device and guard only")
    p.add_argument("--plan", action="store_true", help="estimate only, no model allocation")
    p.add_argument("--arch", choices=PROFILES, default="dense")
    p.add_argument("--profile", choices=PROFILES["dense"], default="tiny")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--steps", type=int, default=8, help="additional steps including warmup")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--group", type=int, default=1, help="decoder blocks per backward barrier")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--lr", type=float, default=.00015)
    p.add_argument("--adam-lr", type=float, default=.0006)
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-dir", type=Path)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    if (not 0 <= a.warmup < a.steps or min(a.batch, a.context, a.log_every, a.val_batches) < 1
            or not 1 <= a.group <= 4 or a.context > 1024 or a.context*a.batch > 2048
            or min(a.eval_every, a.save_every) < 0 or not 0 <= a.seed < 2**63
            or any(not math.isfinite(v) or v <= 0 for v in (a.lr, a.adam_lr))
            or (a.save_every and not a.save_dir)):
        p.error("invalid run configuration, check warmup, dimensions, seed, frequencies and rates")
    try:
        run(a)
    except MemoryError as e:
        emit("guard_stop", reason=str(e), **memory())
        raise SystemExit(3)


if __name__ == "__main__":
    main()
