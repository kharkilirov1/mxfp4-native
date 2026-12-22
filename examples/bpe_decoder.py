"""Checkpointed causal decoder and tied, vocabulary-sharded MX6 head."""
from hashlib import sha256
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from examples.decoder_mlx import norm, causal_attention
from examples.fast_decoder import Projection, adam
from examples.prepare_bpe import VOCAB
from mx6_mlx import MX6Linear, pack, train_metal

SHARD = 4096
LR, ADAM_LR, BALANCE = .00015, .0006, .01


# The initialized uniform MX6 table has nominal std 1/sqrt(3*d).
# Preserve the byte decoder's input and head scales independently.
HEAD_GAIN = .5 * math.sqrt(3.)


def embed_gain(width):
    return .1 * math.sqrt(3.*width)


def dimensions(arch, profile):
    d, n = {"tiny": (64, 2), "1b": {"dense": (2048, 19), "moe": (1536, 17)}[arch]}[profile]
    banks = n//2 if arch == "moe" else 0
    aux = (2*n + 1 + 4*banks)*d
    active = 12*n*d*d + VOCAB*d + aux
    return dict(arch=arch, profile=profile, width=d, depth=n, heads=d//64, ffn=4*d,
                banks=banks, experts_per_bank=4 if banks else 0, vocab=VOCAB,
                total_params=active + 24*banks*d*d, active_per_token=active, adam_params=aux)


def local_ids(ids, start, rows):
    # ids are signed so that subtraction cannot underflow.
    local = ids.astype(mx.int32) - start
    return mx.clip(local, 0, rows-1), (local >= 0) & (local < rows)


def lookup(table, ids):
    """Gather only the requested rows, then decode the visible MXFP4 plane."""
    rows, d = table[0].out_features, table[0].in_features
    codes, scales = 0, 0
    for i, layer in enumerate(table):
        idx, use = local_ids(ids, i*rows, rows)
        codes = mx.where(use[:, None], layer._codes_packed[idx], codes)
        scales = mx.where(use[:, None], layer.scale[idx], scales)
    return pack.dequantize(pack.unpack_nibbles(codes, (ids.size, d)), scales)


def qmm(x, layer, transpose):
    return mx.quantized_matmul(x, mx.view(layer._codes_packed, mx.uint32), layer.scale,
                               transpose=transpose, group_size=32, bits=4, mode="mxfp4")


def output_ce(x, targets, table, training):
    """Global log partition in FP32. Keep only BF16 logits, replaced by dZ."""
    rows = table[0].out_features
    shards = []
    correct = mx.zeros((x.shape[0],), mx.float32)
    lse = None
    for i, layer in enumerate(table):
        logits = qmm(x, layer, True)
        idx, use = local_ids(targets, i*rows, rows)
        actual = mx.take_along_axis(logits, idx[:, None], axis=1)[:, 0]
        correct = mx.where(use, actual.astype(mx.float32), correct)
        part = mx.logsumexp(logits.astype(mx.float32), axis=1)
        lse = part if lse is None else mx.logaddexp(lse, part)
        mx.eval(lse, correct)
        if training:
            shards.append(logits)
    ce = mx.mean(lse - correct)
    if not training:
        return ce, None, []
    dx = mx.zeros(x.shape, mx.float32)
    for i, layer in enumerate(table):
        p = mx.exp(shards[i].astype(mx.float32) - lse[:, None])
        hit = targets[:, None] == (i*rows + mx.arange(rows))[None, :]
        dz = ((p - hit.astype(mx.float32)) / x.shape[0]).astype(x.dtype)
        dx = dx + qmm(dz, layer, False).astype(mx.float32)
        mx.eval(dx, dz)
        shards[i] = dz
    return ce, dx, shards


def tied_gradient(x, dz, ids, de, start):
    # Repeated input IDs accumulate. Scatter into the output gradient once.
    idx, use = local_ids(ids, start, dz.shape[1])
    dw = (dz.T @ x).astype(mx.float32)
    return dw.at[idx].add(mx.where(use[:, None], de.astype(mx.float32), 0.))


class Block:
    def __init__(self, spec, index, add, gpu):
        self.d = d = spec["width"]
        self.scale = spec["depth"]**-.5
        self.bank = bool(index % 2 and spec["banks"])
        self.gpu = gpu
        self.p = dict(att=mx.ones((d,)), ff=mx.ones((d,)))
        self.linears, self.members = {}, {}
        hp = mx.array([.9, .1, 1e-4, LR], mx.float32)
        if self.bank:
            self.p["router"] = mx.random.normal((4, d)) * (.35 / math.sqrt(d))
        for op, a, b in (("qkv", d, 3*d), ("o", d, d), ("up", d, 4*d), ("down", 4*d, d)):
            experts = self.bank and op in ("up", "down")
            layers = [add(a, b) for _ in range(4 if experts else 1)]
            self.linears[op] = Projection(layers, hp, gpu, experts)
            self.members.update({f"e{i}.{op}" if experts else op: l for i, l in enumerate(layers)})
        self.taps = {k: l.tap for k, l in self.linears.items()}
        self.m = {k: mx.zeros_like(a) for k, a in self.p.items()}
        self.v = {k: mx.zeros_like(a) for k, a in self.p.items()}
        mx.eval(self.p, self.m, self.v, self.state())

    def state(self):
        return [l.state_dict() for l in self.members.values()]

    def train(self, mode):
        for l in self.members.values():
            l.train(mode)

    def forward(self, x, p, taps, dispatch=None):
        def project(k, z, *args):
            return self.linears[k](z, taps[k], *args)

        def rotate(q):
            return mx.fast.rope(q, 64, traditional=False, base=10000., scale=1., offset=0)

        t, d = x.shape
        z = project("qkv", norm(x, p["att"]))
        q, k, v = [a.reshape(1, t, d//64, 64).transpose(0, 2, 1, 3)
                   for a in mx.split(z, 3, axis=-1)]
        z = causal_attention(rotate(q), rotate(k), v)
        x = x + self.scale * project("o", z.transpose(0, 2, 1, 3).reshape(t, d))
        z = norm(x, p["ff"])
        aux = mx.array(0., mx.float32)
        if self.bank:
            probs = mx.softmax(z.astype(mx.float32) @ p["router"].T, axis=-1)
            if dispatch is None:
                ids = mx.argmax(mx.stop_gradient(probs), axis=1)
                dispatch = (ids, *train_metal.route(ids, self.gpu))
            ids, order, inv, sorted_ids, offsets = dispatch
            counts = (offsets[1:] - offsets[:-1]).astype(mx.float32)
            gate = mx.take_along_axis(probs, ids[:, None], axis=1)
            u = project("up", z[order], sorted_ids, offsets)
            z = project("down", nn.gelu(u), sorted_ids, offsets)[inv] * gate.astype(z.dtype)
            aux = 4. * mx.sum(mx.mean(probs, axis=0) * counts) / t
        else:
            z = project("down", nn.gelu(project("up", z)))
        return x + self.scale * z, aux, dispatch

    def backward(self, x, dispatch, dy, coeff):
        # Only this block is live. Its pre-update panel drives both recomputed
        # products and dX. Differentiating each tap invokes its update once.
        self.train(True)
        def replay(a, *args):
            p = dict(zip(self.p, args))
            taps = dict(zip(self.taps, args[len(p):]))
            out, aux, _ = self.forward(a, p, taps, dispatch)
            return [out, aux] if self.bank else [out]
        _, grads = mx.vjp(replay, [x, *self.p.values(), *self.taps.values()],
                          [dy, coeff] if self.bank else [dy])
        if any(l._pending for l in self.members.values()):
            raise RuntimeError("projection missed backward")
        return grads[0], dict(zip(self.p, grads[1:]))


class LanguageModel:
    def __init__(self, spec, seed, guard):
        self.gain = embed_gain(spec['width'])
        self.spec, self.guard, self.step = spec, guard, 0
        self.gpu = gpu = not guard.cpu
        self.optim = mx.compile(adam) if gpu else adam
        d = spec["width"]
        mx.random.seed(seed)
        self.layers = []

        def add(a, b):
            l = MX6Linear(a, b, backend="metal" if gpu else "packed", compact_state=True,
                          integrator=3, lr=LR, rms_eps=1e-4, sr_seed=seed+len(self.layers)+1)
            mx.eval(l.state_dict(), l.tap)
            self.layers.append(l)
            guard.check(False)
            return l

        self.table = [add(d, SHARD) for _ in range(VOCAB//SHARD)]
        self.blocks = []
        for i in range(spec["depth"]):
            self.blocks.append(Block(spec, i, add, gpu))
            guard.check()
        self.final, self.m, self.v = mx.ones((d,)), mx.zeros((d,)), mx.zeros((d,))
        self.rate = mx.array(ADAM_LR, mx.float32)
        self.coeff = mx.array(BALANCE / max(spec["banks"], 1), mx.float32)
        mx.eval(self.final, self.m, self.v, self.rate, self.coeff)
        aux = d + sum(w.size for b in self.blocks for w in b.p.values())
        count = aux + sum(l.in_features*l.out_features for l in self.layers)
        if count != spec["total_params"] or aux != spec["adam_params"]:
            raise RuntimeError("parameter count mismatch")
        self.state_bytes = sum(l.persistent_bytes() for l in self.layers) + 12*aux
        self.usage = np.zeros((spec["banks"], 4), dtype=np.int64)

    def batch(self, seq, training):
        ids, targets = seq[:-1], seq[1:]
        x = (self.gain * lookup(self.table, ids)).astype(mx.bfloat16)
        mx.eval(x)
        saved, counts, balances = [], [], []
        for block in self.blocks:
            block.train(False)
            y, balance, dispatch = block.forward(x, block.p, block.taps)
            if training:
                saved.append((x, dispatch))
            if dispatch is not None:
                counts.append(dispatch[-1][1:] - dispatch[-1][:-1])
                balances.append(balance)
            mx.eval(y, balance)
            x = y
            self.guard.check(False)
        h = (HEAD_GAIN * norm(x.astype(mx.float32), self.final)).astype(mx.bfloat16)
        ce, dh, shards = output_ce(h, targets, self.table, training)
        value = float(ce)
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite cross entropy")
        if counts:
            sizes = np.asarray(mx.stack(counts)).astype(np.int64)
            if not np.all(sizes.sum(axis=1) == ids.size) or np.any(sizes > ids.size):
                raise RuntimeError("lost tokens in routing")
            if not math.isfinite(float(mx.sum(mx.stack(balances)))):
                raise FloatingPointError("nonfinite balance")
            if training:
                self.usage += sizes
        if not training:
            return value
        self.step += 1
        b1 = mx.array(1 - .9**self.step, mx.float32)
        b2 = mx.array(1 - .999**self.step, mx.float32)
        _, (dy, df) = mx.vjp(norm, [x.astype(mx.float32), self.final], [HEAD_GAIN * dh])
        dy = dy.astype(mx.bfloat16)
        self.final, self.m, self.v = self.optim(self.final, self.m, self.v, df, b1, b2, self.rate)
        mx.eval(dy, self.final, self.m, self.v)
        for block in reversed(self.blocks):
            a, dispatch = saved.pop()
            dy, grads = block.backward(a, dispatch, dy, self.coeff)
            for key, g in grads.items():
                block.p[key], block.m[key], block.v[key] = self.optim(
                    block.p[key], block.m[key], block.v[key], g, b1, b2, self.rate)
            mx.eval(dy, block.state(), block.p, block.m, block.v)
            self.guard.check(False)
        de = dy.astype(mx.float32) * self.gain
        for i, layer in enumerate(self.table):
            layer.apply_update_(tied_gradient(h, shards[i], ids, de, i*SHARD))
            mx.eval(layer.state_dict())
            shards[i] = None
            self.guard.check(False)
        return value

    def check_finite(self):
        arrays = [self.final, self.m, self.v, *(l.v_rms for l in self.layers)]
        for b in self.blocks:
            arrays.extend([*b.p.values(), *b.m.values(), *b.v.values()])
        if not bool(mx.all(mx.stack([mx.all(mx.isfinite(a)) for a in arrays]))):
            raise FloatingPointError("nonfinite Adam or RMS state")

    def fingerprints(self):
        def digest(*arrays):
            h = sha256()
            for a in arrays:
                h.update(np.ascontiguousarray(a))
            return h.hexdigest()
        # Watch visible values separately from their stochastic remainders.
        watch = {"first": self.blocks[0].members["qkv"], "last": self.blocks[-1].members["o"]}
        fp = {"final": digest(self.final), "norm": digest(self.blocks[0].p["att"]),
              "table": digest(*(l._codes_packed for l in self.table)),
              "table.acc": digest(*(l._acc_packed for l in self.table))}
        for j, block in enumerate(b for b in self.blocks if b.bank):
            fp[f"router{j}"] = digest(block.p["router"])
            for i in range(4):
                watch[f"bank{j}.e{i}"] = block.members[f"e{i}.down"]
        for k, layer in watch.items():
            fp[k] = digest(layer._codes_packed)
            fp[k+".acc"] = digest(layer._acc_packed)
        return fp
