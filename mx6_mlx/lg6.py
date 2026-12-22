"""LG6 exact update, plain EMA n=1. Independent of MX6's signed remainder."""
import math

import mlx.core as mx
from .state import TrainingLayer, check_config

from . import pack, packed, update


def grid_value(idx):
    d = idx.astype(mx.float32) - 28
    a = mx.abs(d)
    return mx.sign(d) * mx.where(a < 16, a / 8, mx.where(a < 24, a / 4 - 2, a / 2 - 8))


def coordinate(w):
    a = mx.abs(w)
    return 28 + mx.sign(w) * mx.where(a < 2, a * 8, mx.where(a < 4, a * 4 + 8, a * 2 + 16))


def deploy(idx):
    d = idx.astype(mx.int32) - 28
    mag = (mx.abs(d) + 2) // 4
    return (mag | mx.where((d < 0) & (mag != 0), 8, 0)).astype(mx.uint8)


class LG6Linear(TrainingLayer):
    """57 grid points, E4M3/16, FP32 tensor scale and packed INT4 EMA/32."""

    def __init__(self, in_features, out_features, lr=0.01, mu=0.9, rms_beta=0.9,
                 rms_eps=1e-3, weight_decay=0., headroom=2., backend="reference", sr_seed=None):
        super().__init__()
        packed.check_backend(backend)
        check_config(in_features, out_features, lr, rms_beta, rms_eps, headroom)
        blocks = pack.check_shape(in_features, out_features)
        if not 0 < mu < 1 or weight_decay < 0 or not math.isfinite(weight_decay):
            raise ValueError("requires 0 < mu < 1 and nonnegative weight decay")
        self.in_features, self.out_features = in_features, out_features
        self.headroom = headroom
        self.backend, self.lr, self.mu = backend, lr, mu
        self.rms_beta, self.rms_eps, self.weight_decay = rms_beta, rms_eps, weight_decay
        self.v_rms = mx.full((out_features, 1), rms_eps, mx.float32)
        self.momentum = mx.full((out_features, in_features // 2), 0x88, mx.uint8)
        self.mscale = mx.ones((out_features, blocks), mx.bfloat16)
        bound = in_features ** -0.5
        self._fit(mx.random.uniform(-bound, bound, (out_features, in_features)))

        self._register(sr_seed)

    def __getattr__(self, name):
        if name == "idx":
            # Public array access permits a subsequent idx[:] assignment.
            # Never reuse a cached deployment after exposing a mutable handle.
            self._idx_exposed = True
        return super().__getattr__(name)

    def __setitem__(self, name, value):
        super().__setitem__(name, value)
        if name == "idx":
            # MLX parents restore their children through dict assignments.
            self._deployed = None
            self._idx_exposed = False

    def _fit(self, w):
        w = w.astype(mx.float32)
        amax = mx.max(mx.abs(w.reshape(self.out_features, -1, 16)), axis=-1)
        target = 6. / self.headroom
        self.tscale = mx.maximum(mx.max(amax), 1e-30) / (target * 448)
        self.scale = mx.to_fp8(mx.clip(amax / (target * self.tscale), 2**-9, 448.))
        u = coordinate(w / self._scales())
        self.idx = mx.clip(mx.where(u >= 28, mx.floor(u + .5), mx.ceil(u - .5)), 0, 56).astype(mx.uint8)
        self._refresh()

    @classmethod
    def from_dense(cls, w, **kwargs):
        layer = cls(w.shape[1], w.shape[0], **kwargs)
        layer._fit(w)
        return layer

    def _scales(self):
        return mx.repeat(mx.from_fp8(self.scale, mx.float32) * self.tscale, 16, axis=1)

    def _refresh(self):
        if self.backend != "reference":
            self._deployed = pack.pack_nibbles(deploy(self["idx"]))

    def state_dict(self):
        return self._with_rng({k: self[k] for k in
                               ("idx", "scale", "tscale", "v_rms", "momentum", "mscale")})

    def load_state_dict(self, state):
        self._load(state)
        self._refresh()

    def persistent_bytes(self):
        return sum(t.nbytes for t in self.state_dict().values()) + (
            self._deployed.nbytes if self._deployed is not None else 0)

    def weight(self):
        return pack.value_floats(deploy(self["idx"])) * self._scales()

    def __call__(self, x, token=None):
        if self.backend == "reference":
            return packed.linear(self, x, token, None, None, dense=self.weight())
        if self._deployed is None or self._idx_exposed:
            self._refresh()
        return packed.linear(self, x, token, self._deployed, self.scale, self.tscale)

    def _metal_step(self, grad, factors=None):
        from .metal import step
        self.idx, self.momentum, self.mscale, self._deployed, self.v_rms = step(self, grad, "lg6", factors=factors)

    def apply_update_(self, grad):
        self._check_grad(grad)
        if not 0 < self.mu < 1 or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("invalid momentum or decay")
        if self.backend.startswith("metal"):
            return self._metal_step(grad)

        key, noise_key = self._random_keys(2)
        q = pack.unpack_nibbles(self.momentum, grad.shape).astype(mx.float32) - 8
        ema = q * mx.repeat(self.mscale.astype(mx.float32), 32, axis=1) * self.mu
        ema = ema + grad.astype(mx.float32) * (1. - self.mu)
        # Normalize the unrounded direction. INT4 is for the NEXT step.
        self.v_rms, g = update.rms_update(ema, self.v_rms, self.rms_beta, self.rms_eps)
        w = grid_value(self["idx"])
        delta = -self.lr * (g + self.weight_decay * w) / self._scales()
        delta = mx.where(mx.isnan(delta), 0., mx.clip(delta, -16., 16.))
        u = mx.clip(coordinate(w + delta), 0., 56.)
        self.idx = update.stochastic_round_int(u, key).astype(mx.uint8)

        blocks = ema.reshape(self.out_features, -1, 32)
        peak = mx.max(mx.abs(blocks), axis=-1)
        self.mscale = mx.where(peak > 0, peak / 7 * 1.0078125, 1.).astype(mx.bfloat16)
        z = blocks / self.mscale.astype(mx.float32)[..., None]
        r = mx.random.uniform(shape=grad.shape, key=noise_key).reshape(z.shape)
        q = mx.clip(mx.floor(z + r), -7, 7).reshape(grad.shape) + 8
        self.momentum = pack.pack_nibbles(q.astype(mx.uint8))
        self._refresh()
