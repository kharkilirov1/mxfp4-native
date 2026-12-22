"""A bias-free linear layer whose weights train in MXFP4 with no optimizer state.

MLX port of mx6/layer.py (MX6Linear and MX6BlockLinear). Forward uses the E2M1
values only (strict readout); the 2-bit residual is invisible to the forward pass
and exists only to carry quantization error between steps. The update runs inside
a custom VJP, so no gradient buffer or optimizer is kept.

State lives in public frozen MLX buffers. The trainable tap triggers the VJP.

Training step pattern (the token trick mirrors the torch.autograd.Function one;
the token MUST be threaded through the call so the custom VJP sits on the path
from the differentiated argument to the loss):

    def loss_fn(token):
        return mx.mean(mx.square(layer(x, token) - target))
    loss, grads = mx.value_and_grad(loss_fn)(layer._token)
    mx.eval(loss, grads, layer.state_dict())   # include all lazy update outputs
"""
from __future__ import annotations

import mlx.core as mx
from .state import TrainingLayer, check_config, check_array

from . import pack, update, packed


class MX6Linear(TrainingLayer):
    """MXFP4 values + 2-bit residual, one E8M0 scale per 32 input features."""

    _aliases = {**TrainingLayer._aliases, "_codes_packed": "codes_packed",
                "_acc_packed": "acc_packed", "_codes_dense": "codes_dense",
                "_acc_dense": "acc_dense"}

    def __setattr__(self, name, value):
        # Existing diagnostics may attach a full residual plane even when
        # feedback is disabled. It must never enter the forward product.
        if name == "kappa" and "kappa" in vars(self).get("_schema", {}) and not self.feedback:
            if isinstance(value, mx.array) and value.shape in ((0,), (self.out_features, self.in_features)):
                check_array(name, value, value.shape, mx.uint8)
                self._schema[name] = (value.shape, mx.uint8)
        super().__setattr__(name, value)

    def __init__(self, in_features: int, out_features: int, lr: float = 0.01,
                 rms_beta: float = 0.9, rms_eps: float = 1e-3, residual_mode: str = "rel",
                 feedback: bool = False, rounding: str = "sr", integrator: int = 0,
                 second_moment: str = "row", cautious: bool = False,
                 integrator_decay: float = 0.0, scale_headroom: float = 6.0,
                 scale_mode: str = "headroom", lr_mode: str = "abs",
                 compact_state: bool = False, backend: str = 'reference', sr_seed=None):
        super().__init__()
        check_config(in_features, out_features, lr, rms_beta, rms_eps, scale_headroom)
        blocks = pack.check_shape(in_features, out_features)
        self.in_features, self.out_features = in_features, out_features
        self.lr, self.rms_beta, self.rms_eps = lr, rms_beta, rms_eps
        self.residual_mode = residual_mode
        self.feedback = feedback
        self.rounding = rounding
        if type(integrator) is not int or not 0 <= integrator <= 255:
            raise ValueError("integrator must fit the signed accumulator")
        if not 0 <= integrator_decay <= 1 or lr_mode not in ("abs", "scale"):
            raise ValueError("invalid integrator decay or lr_mode")
        if scale_mode not in ("headroom", "mse", "auto") or residual_mode not in ("abs", "rel"):
            raise ValueError("invalid scale or residual mode")
        self.integrator = integrator
        self.second_moment = second_moment
        self.cautious = cautious
        self.integrator_decay = integrator_decay
        self.scale_headroom = scale_headroom
        self.scale_mode = scale_mode
        self.lr_mode = lr_mode
        self.compact_state = bool(compact_state)
        if self.compact_state and self.integrator not in (0, 3):
            raise ValueError("compact_state supports integrator=0 (stateless) and integrator=3 "
                             "(signed 2-bit remainder); the code must fit in 4 bits")
        if self.compact_state and self.feedback:
            raise ValueError("compact_state does not support the separate 2-bit error-feedback plane")
        packed.check_backend(backend)
        self.backend = backend
        if backend != "reference" and not (
                self.compact_state and self.integrator == 3 and second_moment == "row"
                and lr_mode in ("abs", "scale")):
            raise ValueError("packed MX6 requires compact_state=True, integrator=3, row RMS and abs/scale lr")
        bound = 1.0 / in_features ** 0.5
        init = mx.random.uniform(-bound, bound, (out_features, in_features))
        codes, scale = pack.quantize(init, headroom=scale_headroom, mode=scale_mode)
        if self.compact_state:
            if codes.size % 4:
                raise ValueError("compact_state requires parameter count divisible by 4")
            self._codes_packed = pack.pack_nibbles(codes)
            if self.integrator > 1:
                self._acc_packed = pack.pack_2bit_signed(
                    mx.zeros((out_features, in_features), dtype=mx.int8))
            else:
                self._acc_packed = mx.zeros((0,), dtype=mx.uint8)
        else:
            self._codes_dense = codes
            if self.integrator > 1:
                self._acc_dense = mx.zeros((out_features, in_features), dtype=mx.int8)
            else:
                self._acc_dense = mx.zeros((0,), dtype=mx.int8)
        self.kappa = mx.zeros((out_features, in_features) if feedback else (0,), dtype=mx.uint8)
        self.scale = scale
        if self.second_moment == "block":
            self.v_block = mx.full((out_features, blocks), 127, dtype=mx.uint8)
        elif self.second_moment == "col":
            self.v_row = mx.full((out_features, 1), 102, dtype=mx.uint8)
            self.v_col = mx.full((1, in_features), 102, dtype=mx.uint8)
        elif self.second_moment == "layer":
            self.v_layer = mx.full((1,), 102, dtype=mx.uint8)
        elif self.second_moment == "row":
            self.v_rms = mx.full((out_features, 1), rms_eps, dtype=mx.float32)
        else:
            raise ValueError(f"unknown second_moment {self.second_moment!r}")
        self._register(sr_seed)

    @property
    def codes(self) -> mx.array:
        if self.compact_state:
            return pack.unpack_nibbles(self._codes_packed, (self.out_features, self.in_features))
        return self._codes_dense

    @property
    def acc(self) -> mx.array:
        if self.compact_state:
            if self._acc_packed.size == 0:
                return mx.zeros((0,), dtype=mx.int8)
            return pack.unpack_2bit_signed(self._acc_packed, (self.out_features, self.in_features))
        return self._acc_dense

    def _store_codes(self, codes: mx.array) -> None:
        if self.compact_state:
            self._codes_packed = pack.pack_nibbles(codes)
        else:
            self._codes_dense = codes

    def _store_acc(self, acc: mx.array) -> None:
        if self.compact_state:
            if self._acc_packed.size == 0:
                return  # stateless integrator: no accumulator plane to write
            self._acc_packed = pack.pack_2bit_signed(acc)
        else:
            self._acc_dense = acc

    def weight(self) -> mx.array:
        """The visible weight (float); the residual is deliberately not included."""
        return pack.dequantize(self.codes, self.scale)

    def latent_weight(self) -> mx.array:
        """Visible weight plus the hidden optimizer pressure, for analysis only."""
        s = mx.repeat(pack.scale_floats(self.scale), pack.BLOCK, axis=1)
        d = update.delta(self.codes, self.residual_mode) * s
        if self.integrator > 1:
            C = (self.integrator + 1) // 2
            return self.weight() + self.acc.astype(mx.float32) * d / C
        if not self.kappa.size:
            return self.weight()
        kappa = update.KAPPA[self.kappa.astype(mx.int32)]
        return self.weight() + kappa * d

    @classmethod
    def from_dense(cls, weight: mx.array, **kwargs) -> "MX6Linear":
        layer = cls(weight.shape[1], weight.shape[0], **kwargs)
        codes, scale = pack.quantize(
            weight.astype(mx.float32),
            headroom=kwargs.get("scale_headroom", 6.0),
            mode=kwargs.get("scale_mode", "headroom"))
        layer._store_codes(codes)
        layer.scale = scale
        layer.kappa = mx.zeros_like(layer.kappa)
        return layer

    def _buffers(self) -> dict[str, mx.array]:
        if self.compact_state:
            state = {"_codes_packed": self._codes_packed, "_acc_packed": self._acc_packed}
        else:
            state = {"_codes_dense": self._codes_dense, "_acc_dense": self._acc_dense}
        state["kappa"] = self.kappa
        state["scale"] = self.scale
        if self.second_moment == "row":
            state["v_rms"] = self.v_rms
        elif self.second_moment == "block":
            state["v_block"] = self.v_block
        elif self.second_moment == "col":
            state["v_row"], state["v_col"] = self.v_row, self.v_col
        elif self.second_moment == "layer":
            state["v_layer"] = self.v_layer
        return state

    def state_dict(self) -> dict[str, mx.array]:
        return self._with_rng(self._buffers())

    def load_state_dict(self, state: dict[str, mx.array]) -> None:
        self._load(state)

    def persistent_bytes(self) -> int:
        """Persistent tensor bytes, not an idealized bits/parameter estimate."""
        return sum(t.size * t.dtype.size for t in self.state_dict().values() if t.size)

    def pack_state(self) -> mx.array:
        if self.integrator == 3:
            residual = (self.acc.astype(mx.int16) + 1).astype(mx.uint8)
            return pack.pack(self.codes, residual, self.scale)
        if self.kappa.size:
            return pack.pack(self.codes, self.kappa, self.scale)
        if self.integrator <= 1:
            return pack.pack(self.codes, mx.zeros_like(self.codes), self.scale)
        raise NotImplementedError("packed checkpoint format is defined for residual mode and 3-state integrator")

    def load_state(self, blob: mx.array) -> None:
        check_array("blob", blob, (self.out_features * self.in_features // 32 * 25,), mx.uint8)
        if self._pending:
            raise RuntimeError("cannot load a checkpoint during forward")
        codes, residual, scale = pack.unpack(blob, self.out_features, self.in_features)
        if self.integrator == 3 and bool(mx.any(residual > 2)):
            raise ValueError("invalid integrator residual")
        self._store_codes(codes)
        if self.integrator == 3:
            self._store_acc((residual.astype(mx.int16) - 1).astype(mx.int8))
        elif self.kappa.size:
            self.kappa = residual if self.feedback else mx.zeros_like(residual)
        self.scale = scale

    def __call__(self, x: mx.array, token: mx.array | None = None) -> mx.array:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dim {self.in_features}, got {x.shape[-1]}")
        if self.backend != "reference":
            return packed.linear(self, x, token, self._codes_packed, self.scale)
        return packed.linear(self, x, token, None, None, dense=self.weight())

    def _metal_step(self, grad, factors=None):
        from .metal import step
        self._codes_packed, self._acc_packed, self.v_rms = step(self, grad, "compact", factors=factors)

    def apply_update_(self, grad_w: mx.array) -> None:
        """Counter update. Called from the custom VJP; no optimizer involved."""
        self._check_grad(grad_w)
        if self.backend.startswith("metal"):
            return self._metal_step(grad_w)
        key, = self._random_keys()
        grad_w = grad_w.astype(mx.float32)
        if self.second_moment == "layer":
            self.v_layer, grad_hat = update.rms_update_layer(
                grad_w, self.v_layer, self.rms_beta, self.rms_eps)
        elif self.second_moment == "col":
            self.v_row, self.v_col, grad_hat = update.rms_update_col(
                grad_w, self.v_row, self.v_col, self.rms_beta, self.rms_eps)
        elif self.second_moment == "block":
            self.v_block, grad_hat = update.rms_update_block(
                grad_w, self.v_block, self.rms_beta, self.rms_eps,
                codec=update.encode_fp8, decoder=update.decode_fp8)
        else:
            self.v_rms, grad_hat = update.rms_update(
                grad_w, self.v_rms, self.rms_beta, self.rms_eps)
        if self.integrator > 1:
            codes, acc, scale = update.step_with_integrator(
                self.codes, self.acc, self.scale, grad_hat, self.lr, self.integrator,
                key=key, cautious=self.cautious, decay=self.integrator_decay,
                headroom=self.scale_headroom, scale_mode=self.scale_mode,
                lr_mode=self.lr_mode)
            self._store_codes(codes)
            self._store_acc(acc)
            self.scale = scale
            return
        kappa_in = self.kappa if self.kappa.size else mx.zeros_like(self.codes)
        codes, kappa, scale = update.step(
            self.codes, kappa_in, self.scale, grad_hat, self.lr, self.residual_mode,
            key=key, rounding=self.rounding, feedback=self.feedback)
        self._store_codes(codes)
        if self.kappa.size:
            self.kappa = kappa if self.feedback else mx.zeros_like(kappa)
        self.scale = scale


# ── block-shared accumulator layer (see docs/BLOCK_ACCUMULATOR.md) ─────────────

class MX6BlockLinear(TrainingLayer):
    """MXFP4 values + 11-bit block-shared accumulator. 4.50 bits/param total.

    The scale byte is split into 5-bit exponent + 3-bit acc-high. A separate
    acc-low byte (1 per 32-param block) completes the 11-bit unsigned block
    accumulator. The forward pass sees only the 5-bit exponent (standard MXFP4);
    the accumulator is invisible to inference.
    """

    _aliases = {**TrainingLayer._aliases, "_codes": "block_codes",
                "_scale_byte": "block_scale", "_acc_low": "block_low"}

    def __init__(self, in_features: int, out_features: int, lr: float = 0.01,
                 rms_beta: float = 0.9, rms_eps: float = 1e-3,
                 C_block: int = 32, scale_headroom: float = 6.0,
                 backend: str = 'reference', sr_seed=None):
        super().__init__()
        check_config(in_features, out_features, lr, rms_beta, rms_eps, scale_headroom)
        packed.check_backend(backend)
        self.backend = backend
        if type(C_block) is not int or not 1 <= C_block <= 2048:
            raise ValueError("C_block must fit the 11-bit block accumulator")
        blocks = pack.check_shape(in_features, out_features)
        self.in_features, self.out_features = in_features, out_features
        self.lr, self.rms_beta, self.rms_eps = lr, rms_beta, rms_eps
        self.C_block = C_block
        self.scale_headroom = scale_headroom

        bound = 1.0 / in_features ** 0.5
        init = mx.random.uniform(-bound, bound, (out_features, in_features))
        codes, scale_byte = pack.quantize_split(init, headroom=scale_headroom)
        self._codes = codes if backend == 'reference' else pack.pack_nibbles(codes)
        self._scale_byte = scale_byte          # 5-bit exp | 3-bit acc-high
        self._acc_low = mx.zeros((out_features, blocks), dtype=mx.uint8)
        self.v_rms = mx.full((out_features, 1), rms_eps, dtype=mx.float32)
        self._register(sr_seed)

    @property
    def codes(self) -> mx.array:
        if self.backend != "reference":
            return pack.unpack_nibbles(self._codes, (self.out_features, self.in_features))
        return self._codes

    @property
    def scale_byte(self) -> mx.array:
        return self._scale_byte

    @property
    def acc_low(self) -> mx.array:
        return self._acc_low

    def weight(self) -> mx.array:
        """Visible weight (float); accumulator is invisible to forward."""
        return pack.dequantize_split(self.codes, self._scale_byte)

    def latent_weight(self) -> mx.array:
        """Visible weight + pending block pressure, for analysis only."""
        w = self.weight()
        s = mx.repeat(pack.scale_floats_split(self._scale_byte), pack.BLOCK, axis=1)
        d = update.delta(self.codes, "rel") * s
        acc_high = pack.acc_high_get(self._scale_byte)
        acc = pack.block_acc_combine(acc_high, self._acc_low)
        pressure = acc.astype(mx.float32) / self.C_block
        return w + mx.repeat(pressure, pack.BLOCK, axis=1) * d / pack.BLOCK

    @classmethod
    def from_dense(cls, weight: mx.array, **kwargs) -> "MX6BlockLinear":
        layer = cls(weight.shape[1], weight.shape[0], **kwargs)
        codes, scale_byte = pack.quantize_split(
            weight.astype(mx.float32),
            headroom=kwargs.get("scale_headroom", 6.0))
        layer._codes = codes if layer.backend == 'reference' else pack.pack_nibbles(codes)
        layer._scale_byte = scale_byte
        layer._acc_low = mx.zeros_like(layer._acc_low)
        return layer

    def state_dict(self) -> dict[str, mx.array]:
        return self._with_rng({"_codes": self._codes, "_scale_byte": self._scale_byte,
                "_acc_low": self._acc_low, "v_rms": self.v_rms})

    def load_state_dict(self, state: dict[str, mx.array]) -> None:
        state = dict(state)
        if "_codes" in state:
            codes = state["_codes"]
            if not isinstance(codes, mx.array) or codes.dtype != mx.uint8:
                raise ValueError("block codes must be uint8")
            dense = (self.out_features, self.in_features)
            if codes.shape == dense and self.backend != "reference":
                state["_codes"] = pack.pack_nibbles(codes)
            elif codes.shape == (self.out_features, self.in_features // 2) and self.backend == "reference":
                state["_codes"] = pack.unpack_nibbles(codes, dense)
        self._load(state)

    def persistent_bytes(self) -> int:
        """Resident state bytes, including the chosen code representation."""
        return sum(v.nbytes for v in self.state_dict().values())

    def bits_per_param(self) -> float:
        return self.persistent_bytes() * 8.0 / (self.out_features * self.in_features)

    def __call__(self, x: mx.array, token: mx.array | None = None) -> mx.array:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dim {self.in_features}, got {x.shape[-1]}")
        if self.backend != "reference":
            scales = (self._scale_byte >> 3) + (127 - pack.SCALE_BIAS)
            return packed.linear(self, x, token, self._codes, scales.astype(mx.uint8))
        return packed.linear(self, x, token, None, None, dense=self.weight())

    def _metal_step(self, grad, factors=None):
        from .metal import step
        self._codes, self._scale_byte, self._acc_low, self.v_rms = step(self, grad, "block", factors=factors)

    def apply_update_(self, grad_w: mx.array) -> None:
        """Block-accumulator update, called from the custom VJP."""
        self._check_grad(grad_w)
        if type(self.C_block) is not int or not 1 <= self.C_block <= 2048:
            raise ValueError("invalid C_block")
        if self.backend.startswith("metal"):
            return self._metal_step(grad_w)
        self.v_rms, grad_hat = update.rms_update(
            grad_w.astype(mx.float32), self.v_rms, self.rms_beta, self.rms_eps)
        new_codes, new_scale, new_acc_low = update.step_with_block_integrator(
            self.codes, self._scale_byte, self._acc_low,
            grad_hat, self.lr, C_block=self.C_block,
            headroom=self.scale_headroom, key=self._random_keys()[0])
        self._codes = new_codes if self.backend == 'reference' else pack.pack_nibbles(new_codes)
        self._scale_byte = new_scale
        self._acc_low = new_acc_low
