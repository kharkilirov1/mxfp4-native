"""End-to-end comparison on byte LM. Run from repository root with MLX 0.33.

python -m examples.speed_mlx --check --cpu --steps 8
python -m examples.speed_mlx --check --profile tiny --steps 12
python -m examples.speed_mlx --profile 1b --steps 12 --groups 1 2
python -m examples.speed_mlx --arch moe --profile 1b --run grouped --steps 100 --save-dir ckpt

Default comparison runs the original scale_mlx baseline then each candidate
in its own process. --run selects one arm and supports checkpointing. The
grouped path uses segmented BF16 dW. Fused eliminates dW for expert banks
(or all projections on Dense). Paired keeps the original MoE routing.
"""
import argparse
import hashlib
import platform
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

from examples.decoder_mlx import PROFILES, dimensions
from examples.fast_decoder import FastDecoder
from examples.scale_mlx import Data, movement, emit
from examples.scale_runtime import Guard, estimate, memory, restore, save, host_stats


ROOT = Path(__file__).resolve().parents[1]


PRECISION = "bf16 hidden and dW / fp32 Adam and loss"


def check_contract(a, arch, group, digest, config, device, guard):
    """Compare the same byte corpus, model, optimizer and run schedule."""
    expected = dict(profile=a.profile, arch=arch, backend="packed" if a.cpu else "metal",
                    batch=a.batch, context=a.context, group=group, seed=a.seed, lr=a.lr,
                    adam_lr=a.adam_lr, val_batches=a.val_batches, steps=a.steps, warmup=a.warmup,
                    resume=None, corpus_sha256=digest)
    mismatches = [k for k, value in expected.items() if k not in config or config[k] != value]
    if mismatches:
        raise RuntimeError(f"comparison settings differ: {mismatches}")
    spec = dimensions(arch, a.profile)
    need = estimate(spec, a.context*a.batch, a.context, group)["need_MiB"]
    if device["need_MiB"] != need or any(device[k] != v for k,v in spec.items()):
        raise RuntimeError("inconsistent size or memory estimate")
    if not a.cpu and (guard.get("cpu") or guard["limit_MiB"] < need):
        raise MemoryError(f"group {group} needs {need} MiB")


def worker(a):
    if a.cpu:
        mx.set_default_device(mx.cpu)
    spec = dimensions(a.arch, a.profile)
    tokens = a.context * a.batch
    plan = estimate(spec, tokens, a.context, a.groups[0])
    emit("device", mlx=mx.__version__, hardware=mx.device_info(), os=platform.platform(),
         precision=PRECISION, **spec, **plan)
    guard = Guard(a.cpu, plan["need_MiB"])
    emit("memory_guard", **guard.report)
    data = Data(a)
    if a.expect_sha256 and a.expect_sha256 != data.digest:
        raise ValueError(f"corpus SHA-256 mismatch: {data.digest}")
    cfg = dict(profile=a.profile, arch=a.arch, backend="packed" if a.cpu else "metal",
               seed=a.seed, batch=a.batch, context=a.context, lr=a.lr, adam_lr=a.adam_lr,
               corpus_sha256=data.digest)
    emit("config", **cfg, method=a.run, steps=a.steps, warmup=a.warmup, group=a.groups[0],
         compiled_adam=not a.eager, val_batches=a.val_batches, resume=a.resume,
         train_bytes=data.split, heldout_bytes=len(data.data)-data.split, tokens_per_step=tokens)
    started = time.perf_counter()
    mx.reset_peak_memory()

    def built(n):
        stats = guard.check(n == 1 or n % 4 == 0 or n == spec["depth"])
        if stats:
            emit("init", blocks=n, **stats, **memory())

    model = FastDecoder(cfg, built)
    if a.resume:
        restore(model, a.resume, guard)
    model.prepare(a.run, not a.eager)
    init_seconds = time.perf_counter()-started
    guard.check()
    initial_peak = memory()["peak_MiB"]
    mx.clear_cache()
    initial = model.validate(data.valid)
    before = model.fingerprints()
    emit("ready", step=model.step, heldout_ce=initial, init_peak_MiB=initial_peak,
         init_seconds=init_seconds, startup_seconds=time.perf_counter()-started,
         **guard.check(), **memory())
    mx.reset_peak_memory()
    tick = time.perf_counter()
    usage = {k: np.zeros(4, np.int64) for k in model.routers}
    elapsed = total = 0.
    for i in range(1, a.steps+1):
        start = time.perf_counter()
        ce = model.train_batch(data.train(model.step), a.groups[0])
        mx.synchronize()
        dt = time.perf_counter()-start
        for k, counts in model.routes.items():
            usage[k] += counts
        if i > a.warmup:
            elapsed += dt
            total += ce
        final = i == a.steps
        log = i in (1, a.warmup) or i % a.log_every == 0
        validate = final or (model.step % a.eval_every == 0)
        write = a.save_dir and (final or (a.save_every and model.step % a.save_every == 0))
        stats = guard.check(bool(log or validate or write or i % 5 == 0))
        if not (log or validate or write):
            continue
        model.check_finite()
        measured = max(0, i-a.warmup)
        out = dict(step=model.step, run_steps=i, measured_steps=measured, train_ce=ce,
                   train_ce_mean=total/measured if measured else None,
                   tokens_per_second=measured*tokens/elapsed if measured else None,
                   train_seconds=elapsed, wall_seconds=time.perf_counter()-tick, step_seconds=dt,
                   expert_tokens={k:v.tolist() for k,v in usage.items()}, **stats)
        if validate:
            out["heldout_ce"] = model.validate(data.valid)
            out["heldout_delta"] = out["heldout_ce"]-initial
        if final:
            out["moved"] = movement(model, before, usage)
            if any(v.sum() != i*tokens for v in usage.values()):
                raise ValueError("incomplete expert routing")
        if write:
            out["checkpoint"] = str(save(model, a.save_dir, guard))
        guard.check(False)
        emit("complete" if final else "progress", **out, **memory())


def child(a, arch, method, group, digest):
    baseline = method == "baseline"
    cmd = [sys.executable, "-u", "-m", "examples.scale_mlx" if baseline else "examples.speed_mlx"]
    for key in ("profile", "steps", "warmup", "batch", "context", "lr", "adam_lr",
                "log_every", "eval_every", "seed", "val_batches"):
        cmd += ["--"+key.replace("_","-"), str(getattr(a, key))]
    cmd += ["--arch", arch, "--group" if baseline else "--groups", str(group)]
    if a.cpu:
        cmd.append("--cpu")
    if not baseline:
        cmd += ["--run", method, "--expect-sha256", digest]
        if a.eager:
            cmd.append("--eager")
    emit("start", command=cmd)
    start = end = config = device = guard = None
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                event = json.loads(line)
                if event["event"] == "device":
                    device = event
                elif event["event"] == "memory_guard":
                    guard = event
                elif event["event"] == "config":
                    config = event
                    check_contract(a, arch, group, digest, config, device, guard)
                elif event["event"] == "ready":
                    start = event
                elif event["event"] == "complete":
                    end = event
        except BaseException:
            p.terminate()
            raise
    if (p.returncode or not config or not start or not end or end["step"] != a.steps
            or end["measured_steps"] != a.steps-a.warmup):
        raise SystemExit(p.returncode or 1)
    return dict(method=method, group=group, initial=start["heldout_ce"],
                precision=PRECISION, device=device["hardware"].get("device_name", device["hardware"]),
                mlx=device["mlx"], startup_seconds=start["startup_seconds"], corpus_sha256=digest,
                need_MiB=device["need_MiB"], limit_MiB=guard.get("limit_MiB"),
                init_peak_MiB=start["init_peak_MiB"], ce=end["heldout_ce"],
                peak_MiB=end["peak_MiB"], tokens_s=end["tokens_per_second"])


def compare(a):
    first = None if a.cpu else host_stats()["swapouts"]
    digest = hashlib.sha256((ROOT/"data/tinyshakespeare.txt").read_bytes()).hexdigest()
    if a.expect_sha256 and a.expect_sha256 != digest:
        raise ValueError(f"corpus SHA-256 mismatch: {digest}")
    results = {}
    bad = False
    for arch in (("dense", "moe") if a.arch == "both" else [a.arch]):
        runs = [("baseline", 1)]
        for g in a.groups:
            runs += [(m, g) for m in a.methods if not (arch == "dense" and m == "paired")]
        viable = []
        for method, group in runs:
            if not a.cpu:
                stats = host_stats()
                if stats["swapouts"] > first or stats["available_MiB"] < 640:
                    raise MemoryError(stats)
            r = child(a, arch, method, group, digest)
            if method == "baseline":
                ref = r.copy()
            if any(r[k] != ref[k] for k in ("device","mlx","precision","corpus_sha256")):
                raise RuntimeError("incompatible comparison environment")
            gap = r["ce"] - ref["ce"]
            ok = (abs(r["initial"]-ref["initial"]) < .02 and gap <= .15 and
                  r["peak_MiB"] <= ref["peak_MiB"]*1.10 + 8)
            r.update(speedup=r["tokens_s"]/ref["tokens_s"], ce_gap=gap,
                     extra_peak_MiB=r["peak_MiB"]-ref["peak_MiB"], within_limits=ok)
            emit("comparison", arch=arch, **r)
            if ok:
                viable.append(r)
            else:
                bad = True
        results[arch] = max(viable, key=lambda r: r["tokens_s"])
    emit("best_measured", results=results)
    if bad:
        raise SystemExit("At least one candidate failed the CE or peak-memory comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu", action="store_true", help="tiny arithmetic oracle only")
    p.add_argument("--check", action="store_true", help="run regression tests first")
    p.add_argument("--arch", choices=["both", "dense", "moe"], default="both")
    p.add_argument("--profile", choices=PROFILES["dense"], default="tiny")
    modes = ("paired", "grouped", "fused")
    p.add_argument("--methods", choices=modes, nargs="+", default=["grouped", "fused"])
    p.add_argument("--run", choices=modes)
    p.add_argument("--eager", action="store_true", help="disable Adam compilation")
    p.add_argument("--groups", type=int, choices=(1,2,3,4), nargs="+", default=[1])
    for name, default in (("steps",8), ("warmup",2), ("batch",1), ("context",128), ("seed",7),
                          ("log-every",10), ("eval-every",50), ("val-batches",4), ("save-every",0)):
        p.add_argument("--"+name, type=int, default=default)
    p.add_argument("--lr", type=float, default=.00015)
    p.add_argument("--adam-lr", type=float, default=.0006)
    p.add_argument("--expect-sha256", help="require this exact byte corpus hash")
    p.add_argument("--resume", type=Path)
    p.add_argument("--save-dir", type=Path)
    a = p.parse_args()
    if a.cpu and a.profile != "tiny":
        p.error("CPU limited to tiny")
    if not a.cpu and not mx.metal.is_available():
        p.error("requires Metal or --cpu")
    if (not 0 <= a.warmup < a.steps or not 0 <= a.seed < 2**63 or a.context > 1024
            or min(a.batch,a.context,a.log_every,a.eval_every,a.val_batches) < 1
            or a.batch*a.context > 2048 or a.save_every < 0 or (a.save_every and not a.save_dir)
            or any(not math.isfinite(v) or v <= 0 for v in (a.lr,a.adam_lr))
            or len(set(a.groups)) != len(a.groups) or len(set(a.methods)) != len(a.methods)):
        p.error("invalid dimensions, frequencies, rates, seed, groups or methods")
    if a.run and (a.arch == "both" or len(a.groups) != 1):
        p.error("--run requires one --arch and group")
    if not a.run and (a.resume or a.save_dir):
        p.error("checkpointing requires --run")
    if a.check:
        tests = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 "tests_mlx/test_fast_decoder.py", "tests_mlx/test_scale.py"]
        if a.cpu:
            tests.extend(["-k", "not metal_fast"])
        subprocess.run(tests, cwd=ROOT, check=True)
    try:
        worker(a) if a.run else compare(a)
    except MemoryError as e:
        emit("guard_stop", reason=str(e), **memory())
        raise SystemExit(3)


if __name__ == "__main__":
    main()
