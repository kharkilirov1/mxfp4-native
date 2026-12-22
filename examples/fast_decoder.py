"""Optional grouped execution for the unchanged examples.decoder_mlx model."""
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from examples.decoder_mlx import Decoder
from mx6_mlx import train_metal as kernels


_FIELDS = ("_codes_packed", "scale", "_acc_packed", "v_rms", "sr_key")


def panel_for(layers, hp):
    # Build once after initialization/restore. The original MX6 layers hold
    # views so checkpoint files, taps and movement diagnostics remain standard.
    def array(name):
        if len(layers) == 1:
            return getattr(layers[0], name)[None]
        return mx.stack([getattr(l, name) for l in layers])
    return (*map(array, _FIELDS), hp)


def bind(layers, panel):
    for name, values in zip(_FIELDS, panel):
        # Integer indexing is a gather on MLX 0.33 and copies the matrix.
        # A split on axis zero followed by reshape retains the panel storage.
        pieces = mx.split(values, len(layers), axis=0) if len(layers) > 1 else (values,)
        for l, view in zip(layers, pieces):
            setattr(l, name, view.reshape(values.shape[1:]))


def product(a, panel, ids, transpose):
    codes, scales = panel[:2]
    words = mx.view(codes, mx.uint32)
    if ids is None:
        return mx.quantized_matmul(a, words.reshape(words.shape[1:]),
                                   scales.reshape(scales.shape[1:]), transpose=transpose,
                                   group_size=32, bits=4, mode="mxfp4")
    # MLX requires absent lhs_indices for its right-sorted Metal path.
    return mx.gather_qmm(a[:, None, :], words, scales, rhs_indices=ids,
                         transpose=transpose, group_size=32, bits=4, mode="mxfp4",
                         sorted_indices=True)[:, 0, :]


def cpu_step(layers, old, offsets, dy, x):
    # CPU arithmetic oracle for the grouped graph only. Never called on Metal.
    grads = (kernels.segmented_dw(dy, x, offsets) if len(layers) > 1
             else (dy.T @ x)[None])
    for i, l in enumerate(layers):
        l.apply_update_(grads[i])
    new = panel_for(layers, old[-1])
    active = offsets[1:] > offsets[:-1]
    out = [mx.where(active.reshape(-1, *([1]*(b.ndim-1))), b, a)
           for a, b in zip(old[:-1], new[:-1])]
    return (*out, old[-1])


class Projection:
    """Single or four-way projection, one custom backward per bank."""
    def __init__(self, layers, hp, gpu, fused):
        self.members = layers
        self.gpu = gpu
        self.fused = fused
        self.single = len(layers) == 1
        self.hp = hp
        self.cached = None
        if not self.single:
            self.cached = panel_for(layers, hp)
            mx.eval(self.cached)
            bind(layers, self.cached)

    def __getattr__(self, key):
        return getattr(self.members[0], key)

    def __call__(self, x, tap, ids=None, offsets=None):
        originals = self.members
        if originals[0]._pending:
            raise RuntimeError("duplicate forward on grouped projection")
        old = self.cached if not self.single else panel_for(originals, self.hp)
        a = x.reshape(-1, x.shape[-1])
        shape = (*x.shape[:-1], self.out_features)
        if not self.training:
            return product(a, old, ids, True).reshape(shape)
        if offsets is None:
            offsets = mx.array([0, a.shape[0]], mx.uint32)

        @mx.custom_function
        def linear(v, t):
            return product(v, old, ids, True)

        @linear.vjp
        def backward(primals, dy, _):
            v, t = primals
            dy = dy.astype(v.dtype)
            dx = product(dy, old, ids, False)
            for l in originals:
                l._pending = False
            if self.gpu:
                panel = kernels.update(old, offsets, dy, v, self.fused)
            else:
                panel = cpu_step(originals, old, offsets, dy, v)
            if not self.single:
                self.cached = panel
            bind(originals, panel)
            return dx, mx.zeros_like(t)

        y = linear(a, tap)
        for l in originals:
            l._pending = True
        return y.reshape(shape)


def adam(p, m, v, g, b1, b2, rate):
    m = .9*m + .1*g
    v = .999*v + .001*g*g
    return p - rate*(m/b1)/(mx.sqrt(v/b2) + 1e-8), m, v


class FastDecoder(Decoder):
    """Only for fixed Compact scale profiles. Call prepare once after restore."""
    def prepare(self, mode="grouped", compile_adam=True):
        if mode not in ("grouped", "fused", "paired"):
            raise ValueError("expected grouped, fused or paired")
        if hasattr(self, "panels"):
            raise ValueError("prepare only once, after loading a checkpoint")
        self.gpu = self.cfg["backend"] == "metal"
        self.optim = mx.compile(adam) if compile_adam else adam
        self.rate = mx.array(self.cfg["adam_lr"], mx.float32)
        self.mode, self.panels = mode, {}
        first = self.layers["b0.qkv"]
        hp = mx.array([first.rms_beta, 1.-first.rms_beta, first.rms_eps, first.lr], mx.float32)
        for l in self.layers.values():
            if (l.lr_mode != "abs" or l.cautious or l.integrator_decay or not l.compact_state
                    or l.integrator != 3 or l.second_moment != "row" or "sr_key" not in l
                    or (l.rms_beta, l.rms_eps, l.lr) != (first.rms_beta, first.rms_eps, first.lr)):
                raise ValueError("requires uniform Compact scale settings")
        for k, l in self.layers.items():
            if ".e" not in k:
                self.layers[k] = Projection([l], hp, self.gpu,
                                             mode == "fused" and not self.routers)
        if mode != "paired":
            for key in self.routers:
                for op in ("up", "down"):
                    layers = [self.layers[f"{key}e{i}.{op}"] for i in range(4)]
                    self.panels[key+op] = Projection(layers, hp, self.gpu, mode == "fused")
        mx.eval(self.rate, hp, [l.state_dict() for l in self.layers.values()])

    def forward(self, p, taps, tokens):
        self._controls = taps
        try:
            return super().forward(p, taps, tokens)
        finally:
            self._controls = None

    def _moe(self, k, x, router, ff):
        if self.mode == "paired":
            return super()._moe(k, x, router, ff)
        flat = x.reshape(-1, self.d)
        probs = mx.softmax(flat.astype(mx.float32) @ router.T, axis=-1)
        ids = mx.argmax(mx.stop_gradient(probs), axis=1)
        order, inv, sorted_ids, offsets = kernels.route(ids, self.gpu)
        counts = offsets[1:] - offsets[:-1]
        self.routes[k] = counts

        def projected(op, a):
            # A single differentiable tap suffices to force this custom VJP.
            return self.panels[k+op](a, self._controls[k+"e0."+op], sorted_ids, offsets)

        y = projected("down", nn.gelu(projected("up", flat[order])))
        gate = mx.take_along_axis(probs, ids[:, None], axis=1)
        balance = 4. * mx.sum(mx.mean(probs, axis=0) * counts.astype(mx.float32)) / flat.shape[0]
        return (y[inv] * gate.astype(x.dtype)).reshape(x.shape), balance

    def train_batch(self, batch, group=1):
        (loss, ce), (dp, _) = self.grad(self.p, self.taps, batch)
        if any(l._pending for l in self.layers.values()):
            raise RuntimeError("missed a backward projection")
        # Keep exactly the same bound on concurrently queued blocks as the
        # guard. One wait per group, overlapping the last group with Adam.
        for end in range(self.n, 0, -group):
            names = [k for block in self.blocks[max(0, end-group):end] for k in block]
            state = [(l._codes_packed, l._acc_packed, l.v_rms, l.sr_key)
                     for l in (self.layers[k] for k in names)]
            if end > group:
                mx.eval(state)
            else:
                mx.async_eval(state)
        self.step += 1
        b1 = mx.array(1 - .9**self.step, mx.float32)
        b2 = mx.array(1 - .999**self.step, mx.float32)
        for k, g in dp.items():
            self.p[k], self.m[k], self.v[k] = self.optim(
                self.p[k], self.m[k], self.v[k], g, b1, b2, self.rate)
        counts = mx.stack(list(self.routes.values())) if self.panels else []
        mx.eval(loss, ce, self.p, self.m, self.v, counts, state)
        if self.panels:
            # One small read for all banks after the compulsory end-of-step wait.
            sizes = np.asarray(counts).astype(np.int64)
            if not np.all(sizes.sum(axis=1) == batch.shape[0]*(batch.shape[1]-1)):
                raise RuntimeError("lost tokens in grouped routing")
            self.routes = dict(zip(self.routers, sizes))
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"non-finite training loss at {self.step}")
        return float(ce)
