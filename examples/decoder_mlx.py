"""Byte decoder for the scale experiment. Persistent MX6 state, FP32 Adam auxiliaries."""
from hashlib import sha256
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mx6_mlx import MX6Linear


# (width, depth). Every second FFN in MoE is a bank of four independent FFNs.
PROFILES = {
    "dense": {"tiny": (64, 2), "540m": (1536, 19), "1b": (2048, 20),
              "1.5b": (2048, 30), "2b": (2048, 40), "3b": (2560, 38)},
    "moe": {"tiny": (64, 2), "540m": (1024, 22), "1b": (1536, 18),
            "1.5b": (1536, 26), "2b": (2048, 20), "3b": (2048, 30)},
}


def dimensions(arch, profile):
    d, n = PROFILES[arch][profile]
    banks = n // 2 if arch == "moe" else 0
    aux = (512 + 2*n + 1 + banks*4) * d
    active = n * 12*d*d + aux
    total = active + banks * 3 * 8*d*d
    return dict(width=d, depth=n, heads=d//64, experts_per_bank=4 if banks else 0,
                banks=banks, total_params=total, active_per_token=active, adam_params=aux)


def norm(x, w):
    return mx.fast.rms_norm(x, w.astype(x.dtype), 1e-5)


def causal_attention(q, k, v):
    """Equal-length decoder self-attention with fixed head dimension 64."""
    t = q.shape[-2]
    if t == 1:
        # The sole probability is one. dQ and dK vanish, dV is the upstream.
        return v
    if t <= 8:
        # MLX v0.33.0 mlx/backend/metal/scaled_dot_product_attention.cpp
        # L1933-1955: the vector dispatch cannot produce logsumexp for VJP.
        pos = mx.arange(t)
        scores = (q.astype(mx.float32) * .125) @ k.astype(mx.float32).swapaxes(-2, -1)
        causal = pos[:, None] >= pos[None, :]
        probs = mx.softmax(mx.where(causal, scores, -mx.inf), axis=-1)
        return (probs @ v.astype(mx.float32)).astype(v.dtype)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=.125, mask="causal")


class Decoder:
    def __init__(self, config, on_block=None):
        self.cfg = config
        spec = dimensions(config["arch"], config["profile"])
        self.spec = spec
        self.d, self.n, self.h = d, n, h = spec["width"], spec["depth"], spec["heads"]
        self.rescale = n ** -.5
        self.layers, self.blocks, self.routers = {}, [], []
        self.step = 0
        mx.random.seed(config["seed"])
        self.p = dict(embed=.1 * mx.random.normal((256, d)), final=mx.ones((d,)),
                      head=mx.random.normal((256, d)) * (0.5 / math.sqrt(d)))

        def add(name, i, o):
            l = MX6Linear(i, o, backend=config["backend"], compact_state=True,
                          integrator=3, lr=config["lr"], rms_eps=1e-4,
                          sr_seed=config["seed"] + 1 + len(self.layers))
            # Force and release each random FP32 initializer and its quantizer here.
            mx.eval(l.state_dict(), l.tap)
            self.layers[name] = l
            block.append(name)

        for j in range(n):
            block = []
            k = f"b{j}."
            self.p[k+"att"] = mx.ones((d,))
            self.p[k+"ff"] = mx.ones((d,))
            add(k+"qkv", d, 3*d)
            add(k+"o", d, d)
            if j % 2 and spec["banks"]:
                self.p[k+"router"] = mx.random.normal((4, d)) * (.35 / math.sqrt(d))
                self.routers.append(k)
                names = [k+f"e{i}." for i in range(4)]
            else:
                names = [k]
            for key in names:
                add(key+"up", d, 4*d)
                add(key+"down", 4*d, d)
            self.blocks.append(block)
            if on_block is not None:
                on_block(j + 1)
        self.m = {k: mx.zeros_like(a) for k, a in self.p.items()}
        self.v = {k: mx.zeros_like(a) for k, a in self.p.items()}
        self.taps = {k: l.tap for k, l in self.layers.items()}
        mx.eval(self.p, self.m, self.v)
        count = sum(a.size for a in self.p.values()) + sum(
            l.in_features * l.out_features for l in self.layers.values())
        if count != spec["total_params"]:
            raise RuntimeError("parameter count mismatch")
        self.grad = mx.value_and_grad(self.objective, argnums=(0, 1))

    def _moe(self, k, x, router, ff):
        flat = x.reshape(-1, self.d)
        probs = mx.softmax(flat.astype(mx.float32) @ router.T, axis=-1)
        ids = mx.argmax(mx.stop_gradient(probs), axis=1)
        counts = mx.sum(ids[:, None] == mx.arange(4)[None, :], axis=0)
        # One small device sync per bank. Dispatch each used expert exactly once.
        sizes = np.asarray(counts).astype(np.int64)
        if sizes.sum() != flat.shape[0]:
            raise RuntimeError("lost tokens in routing")
        self.routes[k] = sizes
        order = mx.argsort(ids)
        pieces, start = [], 0
        for i, count in enumerate(sizes.tolist()):
            if count:
                part = flat[order[start:start+count]]
                pieces.append(ff(k+f"e{i}.", part))
                start += count
        y = mx.concatenate(pieces, axis=0)[mx.argsort(order)]
        gate = mx.take_along_axis(probs, ids[:, None], axis=1)
        balance = 4. * mx.sum(mx.mean(probs, axis=0) * counts.astype(mx.float32)) / flat.shape[0]
        return (y * gate.astype(x.dtype)).reshape(x.shape), balance

    def forward(self, p, taps, tokens):
        def linear(key, x):
            return self.layers[key](x, taps[key])

        def ff(key, x):
            return linear(key+"down", nn.gelu(linear(key+"up", x)))

        def rotate(q):
            return mx.fast.rope(q, 64, traditional=False, base=10000., scale=1., offset=0)

        self.routes = {}
        b, t = tokens.shape
        x = p["embed"][tokens].astype(mx.bfloat16)
        aux = mx.array(0., mx.float32)
        for j in range(self.n):
            k = f"b{j}."
            z = linear(k+"qkv", norm(x, p[k+"att"]))
            q, key, val = [a.reshape(b, t, self.h, 64).transpose(0, 2, 1, 3)
                           for a in mx.split(z, 3, axis=-1)]
            z = causal_attention(rotate(q), rotate(key), val)
            x = x + self.rescale * linear(k+"o", z.transpose(0, 2, 1, 3).reshape(x.shape))
            z = norm(x, p[k+"ff"])
            if k+"router" in p:
                z, balance = self._moe(k, z, p[k+"router"], ff)
                aux = aux + balance / len(self.routers)
            else:
                z = ff(k, z)
            x = x + self.rescale * z
        return norm(x.astype(mx.float32), p["final"]) @ p["head"].T, aux

    def objective(self, p, taps, batch):
        logits, aux = self.forward(p, taps, batch[:, :-1])
        ce = nn.losses.cross_entropy(logits, batch[:, 1:], reduction="mean")
        return ce + .01 * aux, ce

    def train_batch(self, batch, group):
        (loss, ce), (dp, _) = self.grad(self.p, self.taps, batch)
        # Drain the backward graph from the head to the embedding. Independent
        # dW buffers are released between groups. Never queue a second step.
        for end in range(self.n, 0, -group):
            names = [key for block in self.blocks[max(0, end-group):end] for key in block]
            mx.eval([self.layers[key].state_dict() for key in names])
        self.step += 1
        t = self.step
        for k, g in dp.items():
            self.m[k] = m = .9*self.m[k] + .1*g
            self.v[k] = v = .999*self.v[k] + .001*g*g
            self.p[k] = self.p[k] - self.cfg["adam_lr"] * (m / (1 - .9**t)) / (
                mx.sqrt(v / (1 - .999**t)) + 1e-8)
        mx.eval(loss, ce, self.p, self.m, self.v)
        if not math.isfinite(float(loss)):
            raise FloatingPointError(f"non-finite training loss at {t}")
        return float(ce)

    def validate(self, batches):
        for l in self.layers.values():
            l.eval()
        try:
            values = [float(self.objective(self.p, self.taps, b)[1]) for b in batches]
            ce = sum(values) / len(values)
            if not math.isfinite(ce):
                raise FloatingPointError("non-finite held-out loss")
            return ce
        finally:
            for l in self.layers.values():
                l.train()

    def check_finite(self):
        arrays = [*self.p.values(), *self.m.values(), *self.v.values(),
                  *(l.v_rms for l in self.layers.values())]
        if not bool(mx.all(mx.stack([mx.all(mx.isfinite(a)) for a in arrays]))):
            raise FloatingPointError("non-finite parameters, Adam or RMS")

    def fingerprints(self):
        # Digest the whole visible code and remainder for selected projections.
        def digest(*arrays):
            h = sha256()
            for a in arrays:
                h.update(np.ascontiguousarray(a))
            return h.digest()
        watch = ["b0.qkv", f"b{self.n-1}.o"]
        if self.routers:
            watch += [self.routers[0]+f"e{i}.down" for i in range(4)]
        result = {k: digest(self.layers[k]._codes_packed, self.layers[k]._acc_packed) for k in watch}
        for k in ["embed", "head", "final", *(r+"router" for r in self.routers)]:
            result[k] = digest(self.p[k])
        return result
