"""One MoE bank in isolation. Synthetic balanced/skewed routing, no model training claim.

python -m examples.bench_moe_mlx --cpu --profile tiny --steps 4
python -m examples.bench_moe_mlx --profile 1b --steps 20 --warmup 4

Explicit barriers bound each timed operation. Full bank measures the unchanged
top-1 router, both projections, activation, dX, dW, routing gradient, balance
and packed update. Full decoder timings come from examples.speed_mlx.
"""
import argparse
import gc
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from examples.decoder_mlx import PROFILES, dimensions
from examples.fast_decoder import FastDecoder, Projection, product
from examples.scale_mlx import emit
from examples.scale_runtime import Guard, estimate, MiB
from mx6_mlx import MX6Linear, train_metal as tm


class Bank(FastDecoder):
    def __init__(self, d, gpu, method):
        self.d = d
        self.layers, self.panels, self.routes = {}, {}, {}
        self.mode = "paired" if method == "baseline" else method
        self.gpu = gpu
        hp = mx.array([.9,.1,1e-4,.00015])
        for i in range(4):
            for op, cols, rows in (("up", d, 4*d), ("down", 4*d, d)):
                name = f"b1.e{i}.{op}"
                layer = MX6Linear(cols, rows, compact_state=True, integrator=3,
                    lr=.00015, rms_eps=1e-4, sr_seed=8+len(self.layers),
                    backend="metal" if gpu else "packed")
                mx.eval(layer.state_dict(), layer.tap)
                self.layers[name] = layer
        if method != "baseline":
            for op in ("up","down"):
                layers = [self.layers[f"b1.e{i}.{op}"] for i in range(4)]
                self.panels["b1."+op] = Projection(layers, hp, gpu, method == "fused")
        self.taps = {k:l.tap for k,l in self.layers.items()}

    def evaluate(self, data, w, taps, upstream):
        def ff(key, a):
            z = self.layers[key+"up"](a, taps[key+"up"])
            return self.layers[key+"down"](nn.gelu(z), taps[key+"down"])
        self._controls = taps
        try:
            y, balance = self._moe("b1.",data,w,ff)
            return mx.sum(y.astype(mx.float32)*upstream) + .01*balance
        finally:
            self._controls = None


def timed(fn, a, guard):
    for _ in range(a.warmup):
        mx.eval(fn())
    mx.synchronize()
    guard.check()
    mx.reset_peak_memory()
    resident = mx.get_active_memory()
    start = time.perf_counter()
    for _ in range(a.steps):
        mx.eval(fn())
    mx.synchronize()
    ms = (time.perf_counter()-start)*1e3/a.steps
    guard.check()
    return dict(ms=ms, active_before_MiB=resident/MiB,
                peak_over_active_MiB=(mx.get_peak_memory()-resident)/MiB)


def bench(a, guard, width, method, skew):
    mx.random.seed(7)
    n, d = a.tokens, width
    bank = Bank(d, not a.cpu, method)
    # Choose router inputs deterministically while retaining the gradient path.
    ids = mx.arange(n,dtype=mx.uint32) % (1 if skew else 4)
    x = mx.random.normal((n,d))
    x[:, :4] = mx.eye(4)[ids]
    x = x.astype(mx.bfloat16)
    w = mx.eye(d)[:4]
    upstream = mx.random.normal((n,d)) * .0001
    dy = mx.random.normal((n,4*d)).astype(mx.bfloat16)
    mx.eval(x,w,upstream,dy,ids)
    target = np.bincount(np.asarray(ids),minlength=4)
    reference = method == "baseline"

    def route():
        if not reference:
            return tm.route(ids, not a.cpu)
        counts = mx.sum(ids[:,None] == mx.arange(4)[None,:],axis=0)
        sizes = np.asarray(counts).astype(np.int64)
        order = mx.argsort(ids)
        return order, mx.argsort(order), ids[order], mx.array(np.cumsum([0,*sizes]),mx.uint32)

    order, inv, sorted_ids, offsets = route()
    sx, sy = x[order], dy[order]
    mx.eval(sx,sy,sorted_ids,offsets,inv)

    def product_only(transpose):
        z = sx if transpose else sy
        if not reference:
            return product(z, bank.panels["b1.up"].cached, sorted_ids, transpose)
        parts, start = [], 0
        for i,count in enumerate(target.tolist()):
            if count:
                l = bank.layers[f"b1.e{i}.up"]
                parts.append(mx.quantized_matmul(z[start:start+count], mx.view(l._codes_packed,mx.uint32),
                    l.scale, transpose=transpose, group_size=32,bits=4,mode="mxfp4"))
                start += count
        return mx.concatenate(parts,axis=0)

    def dw():
        if not reference:
            return tm.segmented_dw(sy,sx,offsets)
        parts, start = [], 0
        for count in target.tolist():
            if count:
                parts.append(sy[start:start+count].T @ sx[start:start+count])
                start += count
        return parts

    grad = mx.value_and_grad(bank.evaluate, argnums=(0,1,2))

    def step():
        loss, (dx, dr, _) = grad(x,w,bank.taps,upstream)
        return loss, dx, dr, [l.state_dict() for l in bank.layers.values()]

    measurements = {}
    for key, fn in (("route",route), ("up_forward",lambda:product_only(True)),
                    ("up_dx",lambda:product_only(False)), ("up_dw",dw), ("full_bank",step)):
        if key == "up_dw" and method == "fused":
            continue
        measurements[key] = timed(fn,a,guard)
    loss, dx, dr, state = step()
    mx.eval(loss, dx, dr, state)
    if not (mx.isfinite(loss) and mx.all(mx.isfinite(dx)) and mx.all(mx.isfinite(dr))
            and mx.linalg.norm(dr) > 0):
        raise FloatingPointError("invalid bank gradient")
    actual = np.asarray(bank.routes["b1."])
    if not np.array_equal(actual,target):
        raise ValueError((actual,target))
    # Logical dW output bytes per projection. Baseline dWs can be transient
    # in sequence. The measured peak above includes temporary MLX allocations.
    e = int(np.count_nonzero(target)) if reference else 4
    return dict(method=method, counts=target.tolist(), forward_count_reads=int(reference),
                argsorts_per_bank=2 if reference else 0, selected_tokens=n,
                dW_output_MiB=0 if method == "fused" and not a.cpu else e*d*4*d*2/MiB,
                bank_state_MiB=sum(l.persistent_bytes() for l in bank.layers.values())/MiB,
                measurements=measurements)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--profile",choices=PROFILES["moe"],default="tiny")
    p.add_argument("--tokens",type=int,default=128)
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--warmup",type=int,default=2)
    a = p.parse_args()
    if not 4 <= a.tokens <= 1024 or not 1 <= a.steps <= 100 or not 1 <= a.warmup <= 20:
        p.error("expected 4..1024 tokens, 1..100 timed steps, 1..20 warmups")
    if a.cpu:
        if a.profile != "tiny":
            p.error("--cpu limited to tiny")
        mx.set_default_device(mx.cpu)
    spec = dimensions("moe",a.profile)
    guard = Guard(a.cpu,estimate(spec,a.tokens,a.tokens,1)["need_MiB"])
    emit("config",mlx=mx.__version__,device=mx.device_info(),guard=guard.report,
         width=spec["width"],**vars(a))
    for skew in (False,True):
        for method in ("baseline","grouped","fused"):
            if a.cpu and method == "fused":
                continue
            gc.collect()
            mx.clear_cache()
            guard.check()
            r = bench(a,guard,spec["width"],method,skew)
            if method == "baseline":
                ref = r["measurements"]["full_bank"]["ms"]
            emit("bank",**r,speedup=ref/r["measurements"]["full_bank"]["ms"])


if __name__ == "__main__":
    main()
