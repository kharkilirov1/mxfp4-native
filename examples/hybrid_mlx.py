"""Isolated MoE hybrid. Shared projections keep the original Compact update.

python -m examples.hybrid_mlx --cpu --check --direct 1
python -m examples.hybrid_mlx --check --profile tiny
python -m examples.hybrid_mlx --profile 1b --steps 24 --warmup 4 --log-every 4
python -m examples.hybrid_mlx --profile 1b --steps 24 --warmup 4 --log-every 4 --direct 13

Use --compare for an original and fused reference before the selected hybrid.
--direct selects zero-based odd decoder blocks known to be skewed. Only these
blocks perform one host read of current dispatch counts per forward. They keep
original separate weights. All others always use fused GPU panels. There is
no controller state or checkpoint conversion. Keep the list fixed for replay.
"""
import argparse
import hashlib
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from examples.decoder_mlx import PROFILES, dimensions
from examples.fast_decoder import FastDecoder, Projection, adam, kernels
from examples.scale_mlx import Data, movement, emit
from examples.scale_runtime import Guard, estimate, memory, restore, save, host_stats
from examples.speed_mlx import ROOT, PRECISION, child


class HybridDecoder(FastDecoder):
    def prepare(self, direct=(), compile_adam=True):
        if hasattr(self, "panels") or self.cfg["arch"] != "moe":
            raise ValueError("prepare a fresh MoE decoder after loading weights")
        self.direct = {f"b{i}." for i in direct}
        if not self.direct.issubset(self.routers) or len(direct) != len(self.direct):
            raise ValueError("direct banks must be unique odd decoder block indices")
        self.mode = "hybrid"
        self.gpu = self.cfg["backend"] == "metal"
        self.optim = mx.compile(adam) if compile_adam else adam
        self.rate = mx.array(self.cfg["adam_lr"], mx.float32)
        self.panels = {}
        self.single_steps = {k: 0 for k in self.direct}
        # No wrapping of shared projections or direct experts. The same
        # MX6Linear instances own every buffer and are used in checkpoint I/O.
        for k in self.routers:
            if k in self.direct:
                continue
            for op in ("up","down"):
                layers = [self.layers[f"{k}e{i}.{op}"] for i in range(4)]
                l = layers[0]
                hp = mx.array([l.rms_beta, 1.-l.rms_beta, l.rms_eps, l.lr], mx.float32)
                self.panels[k+op] = Projection(layers, hp, self.gpu, True)
        mx.eval(self.rate, [l.state_dict() for l in self.layers.values()])

    def _moe(self, k, x, router, ff):
        if k not in self.direct:
            return super()._moe(k, x, router, ff)
        flat = x.reshape(-1, self.d)
        probs = mx.softmax(flat.astype(mx.float32) @ router.T, axis=1)
        ids = mx.argmax(mx.stop_gradient(probs), axis=1)
        counts = mx.sum(ids[:, None] == mx.arange(4)[None, :], axis=0).astype(mx.uint32)
        sizes = np.asarray(counts).astype(np.int64)
        if sizes.sum() != flat.shape[0]:
            raise RuntimeError("lost direct tokens")
        self.routes[k] = counts if self.panels else sizes
        live = np.flatnonzero(sizes)
        if len(live) == 1:
            # No argsort, gather, padded rows, or update of an inactive expert.
            y = ff(k+f"e{live[0]}.", flat)
            if self.layers[k+"e0.up"].training:
                self.single_steps[k] += 1
        else:
            order, inv, _, _ = kernels.route(ids, self.gpu)
            parts, start = [], 0
            for i in live:
                end = start + int(sizes[i])
                parts.append(ff(k+f"e{i}.", flat[order[start:end]]))
                start = end
            y = mx.concatenate(parts, axis=0)[inv]
        gate = mx.take_along_axis(probs, ids[:, None], axis=1)
        aux = 4. * mx.sum(mx.mean(probs,axis=0) * counts.astype(mx.float32)) / flat.shape[0]
        return (y*gate.astype(x.dtype)).reshape(x.shape), aux


def worker(a):
    if a.cpu:
        mx.set_default_device(mx.cpu)
    spec = dimensions(a.arch, a.profile)
    tokens = a.context * a.batch
    plan = estimate(spec, tokens, a.context, a.group)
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
    emit("config", **cfg, method="hybrid", direct=a.direct, steps=a.steps, warmup=a.warmup, group=a.group,
         compiled_adam=not a.eager, val_batches=a.val_batches, resume=a.resume,
         train_bytes=data.split, heldout_bytes=len(data.data)-data.split, tokens_per_step=tokens)
    started = time.perf_counter()
    mx.reset_peak_memory()

    def built(n):
        stats = guard.check(n == 1 or n % 4 == 0 or n == spec["depth"])
        if stats:
            emit("init", blocks=n, **stats, **memory())

    model = HybridDecoder(cfg, built)
    if a.resume:
        restore(model, a.resume, guard)
    model.prepare(a.direct, not a.eager)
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
        ce = model.train_batch(data.train(model.step), a.group)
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
                   single_expert_steps=model.single_steps.copy(), expert_tokens={k:v.tolist() for k,v in usage.items()}, **stats)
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
        out.update(memory())
        emit("complete" if final else "progress", **out)
    return dict(tokens_s=out["tokens_per_second"], peak_MiB=out["peak_MiB"],
                ce=out["heldout_ce"], initial=initial, corpus_sha256=data.digest,
                method="hybrid", group=a.group, direct=a.direct, device=mx.device_info(),
                precision=PRECISION, startup_and_run_s=time.perf_counter()-started)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--check",action="store_true")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--compare",action="store_true")
    p.add_argument("--direct",nargs="+",type=int,default=[])
    p.add_argument("--profile",choices=PROFILES["moe"],default="tiny")
    p.add_argument("--group",type=int,choices=[1,2,3,4],default=1)
    p.add_argument("--expect-sha256")
    p.add_argument("--resume",type=Path)
    p.add_argument("--save-dir",type=Path)
    for name,default in (("steps",8),("warmup",2),("batch",1),("context",128),("seed",7),
                         ("log-every",10),("eval-every",50),("val-batches",4),("save-every",0)):
        p.add_argument("--"+name, type=int, default=default)
    a = p.parse_args()
    a.arch, a.lr, a.adam_lr = "moe", .00015, .0006
    if (not 0 <= a.warmup < a.steps or not 0 <= a.seed < 2**63 or a.context > 1024
            or min(a.batch,a.context,a.log_every,a.eval_every,a.val_batches) < 1
            or a.batch*a.context > 2048 or a.save_every < 0 or (a.save_every and not a.save_dir)
            or (a.resume and a.compare) or len(a.direct) != len(set(a.direct))
            or not set(a.direct).issubset(range(1, dimensions("moe",a.profile)["depth"],2))):
        p.error("invalid settings. Direct indices must identify MoE blocks")
    if (a.cpu and a.profile != "tiny") or (not a.cpu and not mx.metal.is_available()):
        p.error("requires Apple Metal or --cpu with --profile tiny")
    if a.check:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "tests_mlx/test_hybrid_mlx.py"]
        if a.cpu:
            cmd.extend(["-k", "not metal_hybrid"])
        subprocess.run(cmd, cwd=ROOT, check=True)
    digest = hashlib.sha256((ROOT/"data/tinyshakespeare.txt").read_bytes()).hexdigest()
    if a.expect_sha256 and digest != a.expect_sha256:
        raise ValueError(f"unexpected corpus {digest}")
    a.expect_sha256 = digest
    try:
        refs = []
        if a.compare:
            baseline = None if a.cpu else host_stats()["swapouts"]
            for method in ("baseline","fused"):
                refs.append(child(a, a.arch, method, a.group, digest))
                if not a.cpu and host_stats()["swapouts"] > baseline:
                    raise MemoryError("swap activity between trials")
        result = worker(a)
        if refs:
            comparisons = {r["method"]:dict(speedup=result["tokens_s"]/r["tokens_s"],
                            ce_gap=result["ce"]-r["ce"],
                            extra_peak_MiB=result["peak_MiB"]-r["peak_MiB"]) for r in refs}
            ok = (all(abs(result["initial"]-r["initial"]) < .02 for r in refs)
                  and result["ce"] <= refs[0]["ce"]+.15
                  and result["peak_MiB"] <= refs[0]["peak_MiB"]*1.1+8)
            emit("hybrid_comparison", candidate=result, references=refs, vs=comparisons, within_limits=ok)
            if not ok:
                raise SystemExit("hybrid comparison failed")
    except MemoryError as exc:
        emit("guard_stop",reason=str(exc), **memory())
        raise SystemExit(3)


if __name__ == "__main__":
    main()
