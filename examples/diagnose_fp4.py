"""CPU-only ablation of rounding axes. Use small-memory dense GEMMs after QDQ.

This is a quality probe, never a throughput benchmark. Keep the true MLX
initialization, SR keys and updates. PyTorch CPU GEMM sums exact E2M1 inputs
in FP32 instead of emulating the order of Metal block reductions.
"""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

from examples.bench_mlx import LAYERS
from mx6_mlx.fp4_metal import HADAMARD_MASK


def bf(x):
    return x.bfloat16().float()


def q(x):
    z = x.contiguous().view(-1, 32)
    m, e = torch.frexp(z.abs().amax(1, keepdim=True).clamp_min(1e-30))
    s = torch.ldexp(torch.ones_like(m), e - 3 + (m > .75).int())
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    edges = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
    return (z.sign() * levels[torch.bucketize(z.abs() / s, edges)] * s).view_as(x)


def h32(x):
    signs = torch.tensor([1. - 2. * ((HADAMARD_MASK >> i) & 1) for i in range(32)])
    v = x.contiguous().view(-1, 32) * signs
    for span in (1, 2, 4, 8, 16):
        a, b = v.view(-1, 2, span).unbind(1)
        v = torch.stack((a + b, a - b), dim=1)
    return v.view_as(x) * (32 ** -.5)


def probe(args, mode):
    mx.random.seed(args.seed)
    cls, kw = LAYERS[args.layer]
    dims = [args.width] * 3 + [256]
    net = [cls(i, o, backend="packed", lr=.001, sr_seed=args.seed+j+1, **kw)
           for j, (i, o) in enumerate(zip(dims, dims[1:]))]
    features = bf(torch.tensor(np.asarray(mx.random.normal((256, args.width//4)))))
    data = (Path("data") / "tinyshakespeare.txt").read_bytes()
    split = int(.9 * len(data))
    starts = np.random.default_rng(args.seed).integers(0, split - args.tokens - 4, args.steps)

    def batch(start):
        win = torch.tensor(list(data[start:start+args.tokens+4])).unfold(0, 5, 1)
        return features[win[:, :4]].flatten(1), win[:, 4]

    def forward(a, quant):
        cache = []
        for j, w in enumerate(weights):
            z = bf((q(a) if quant else a) @ w.T)
            cache.append((a, z))
            a = bf(F.gelu(z)) if j < 2 else z
        return a, cache

    def read():
        return [torch.tensor(np.asarray(l.weight())) for l in net]

    weights = read()
    val, labels = batch(split)
    for step, start in enumerate(starts, 1):
        x, y = batch(start)
        logits, cache = forward(x, mode != "base")
        dy = logits.softmax(1)
        dy[torch.arange(args.tokens), y] -= 1
        dy = bf(dy / args.tokens)
        for j in (2, 1, 0):
            a, _ = cache[j]
            if mode == "strict" and step in (1, 30, 50, args.steps):
                full = dy.T @ a
                qr = q(dy)
                qc = q(dy.T)
                def err(approx, exact):
                    return float((approx - exact).norm() / exact.norm())
                print("errors", step, j, "row_zeros/col_zeros/dx/dw/dw_only_dy/dw_only_x",
                      *(round(float(e), 4) for e in ((qr==0).float().mean(), (qc==0).float().mean(),
                      err(qr @ q(weights[j].T).T, dy @ weights[j]),
                      err(qc @ q(a.T).T, full), err(qc @ a, full), err(dy.T @ q(a.T).T, full))), flush=True)
            low_dw = mode in ("strict", "hadamard", "low_dw") or (mode == "head_safe" and j < 2)
            low_dx = mode in ("strict", "low_dx") or (mode == "head_safe" and j < 2)
            dw = (q(dy.T) if low_dw else dy.T) @ (q(a.T).T if low_dw else a)
            net[j].apply_update_(mx.array(bf(dw).numpy()))
            if j:
                if mode == "hadamard":
                    g, w = q(h32(dy)), q(h32(weights[j].T)).T
                else:
                    g = q(dy) if low_dx or mode == "dx_dy" else dy
                    w = q(weights[j].T).T if low_dx or mode == "dx_w" else weights[j]
                dx = bf(g @ w)
                dy = bf(torch.ops.aten.gelu_backward(dx, cache[j-1][1]))
        weights = read()
        if step in (1, 10, 20, 30, 40, 50, args.steps):
            ce = [round(float(F.cross_entropy(forward(val, use_q)[0], labels)), 5)
                  for use_q in (False, True)]
            print(args.layer, mode, step, "common/FP4 validation", *ce, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layer", choices=LAYERS, default="compact")
    p.add_argument("--modes", nargs="+", choices=["base", "strict", "mixed", "hadamard", "low_dx", "low_dw", "dx_dy", "dx_w", "head_safe"],
                   default=["base", "strict", "mixed"])
    p.add_argument("--steps", type=int, default=55)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--tokens", type=int, default=1024)
    args = p.parse_args()
    if args.tokens % 32 or args.width % 32:
        p.error("the diagnostic requires full blocks")
    mx.set_default_device(mx.cpu)
    torch.set_num_threads(6)
    for mode in args.modes:
        probe(args, mode)
