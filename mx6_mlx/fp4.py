"""Opt-in E2M1 x E2M1 training with an explicit approximate VJP.

metal_fp4 uses programmable integer ALUs. fp4_cpu is a small, portable
oracle that expands codes to integers for tests, never a Metal fallback.
"""
import mlx.core as mx

from . import fp4_metal, pack
from .layer import MX6Linear, MX6BlockLinear
from .lg6 import LG6Linear


class Oracle:
    @staticmethod
    def encode(src, *, transpose=False, scales=None, tensor_scale=None, hadamard=False):
        if scales is not None:
            codes = pack.unpack_nibbles(src, (src.shape[0], src.shape[1] * 2))
            if tensor_scale is None:
                src = pack.dequantize(codes, scales).T
            else:
                scale = mx.from_fp8(scales, mx.float32) * tensor_scale
                src = (pack.value_floats(codes) * mx.repeat(scale, 16, axis=1)).T
        elif transpose:
            src = src.T
        src = src.astype(mx.float32)
        if src.shape[1] % 32:
            src = mx.pad(src, [(0, 0), (0, -src.shape[1] % 32)])
        if hadamard:
            signs = mx.array([1. - 2. * ((fp4_metal.HADAMARD_MASK >> i) & 1) for i in range(32)])
            v = src.reshape(-1, 32) * signs
            for span in (1, 2, 4, 8, 16):
                pair = v.reshape(-1, 2, span)
                a, b = pair[:, 0], pair[:, 1]
                v = mx.stack([a + b, a - b], axis=1)
            src = v.reshape(src.shape) * (32 ** -.5)
        codes, scales = pack.quantize(src)
        return pack.pack_nibbles(codes), scales

    @staticmethod
    def dot(a, b, dtype, tensor_scale=None, *, tile=2):
        group = 32 if tensor_scale is None else 16

        def integers(t):
            val, _ = t
            codes = pack.unpack_nibbles(val, (val.shape[0], val.shape[1] * 2))
            return (2 * pack.value_floats(codes)).astype(mx.int16).reshape(val.shape[0], -1, group)

        x, y = integers(a), integers(b)
        sa = pack.scale_floats(a[1])
        if group == 16:
            sa = mx.repeat(sa, 2, axis=1)
            sb = mx.from_fp8(b[1], mx.float32) * tensor_scale
        else:
            sb = pack.scale_floats(b[1])
        out = mx.zeros((x.shape[0], y.shape[0]), mx.float32)
        for i in range(x.shape[1]):
            partial = mx.sum(x[:, None, i, :] * y[None, :, i, :], axis=-1)
            # Divide the left scale before multiplying, so 2^66 * 2^62
            # does not overflow before the exact /4 correction.
            factor = (sa[:, i, None] * .25) * sb[None, :, i]
            out = out + mx.where(partial == 0, 0., partial.astype(mx.float32) * factor)
        return out.astype(dtype)


def resolve_ops(backend):
    """Choose a compute provider independently of the layer's state format."""
    if backend == "fp4_cpu":
        return Oracle
    if backend != "metal_fp4":
        raise ValueError(f"Unsupported FP4 compute backend {backend!r}. Choose metal_fp4 or fp4_cpu.")
    if not mx.metal.is_available() or not callable(getattr(mx.fast, "metal_kernel", None)):
        raise RuntimeError("metal_fp4 requires MLX with Metal custom kernels. "
                           "Select fp4_cpu explicitly for arithmetic checks.")
    if mx.default_device() != mx.gpu:
        raise RuntimeError("metal_fp4 requires mx.set_default_device(mx.gpu)")
    return fp4_metal


class _FP4:
    def __init__(self, *args, backend="metal_fp4", backward="strict", tile=2, **kwargs):
        if backward not in ("strict", "mixed", "hadamard") or tile not in (2, 4):
            raise ValueError("expected backward=strict/mixed/hadamard and tile=2/4")
        ops = resolve_ops(backend)
        if isinstance(self, MX6Linear):
            kwargs.setdefault("compact_state", True)
            kwargs.setdefault("integrator", 3)
        # Reuse the validated checkpoint and update implementations only.
        super().__init__(*args, backend="metal" if ops is fp4_metal else "packed", **kwargs)
        self.backend = backend
        self.backward_mode, self.tile = backward, tile

    def common_readout(self, x):
        """Evaluate this exact checkpoint with the baseline weight-only QMM."""
        if self.training:
            raise RuntimeError("common_readout requires eval mode")
        return super().__call__(x)

    def _readout(self):
        if isinstance(self, MX6Linear):
            return self._codes_packed, self.scale, None
        if isinstance(self, MX6BlockLinear):
            return self._codes, ((self._scale_byte >> 3) + 112).astype(mx.uint8), None
        if self._deployed is None or self._idx_exposed:
            self._refresh()
        return self._deployed, self.scale, self.tscale

    def __call__(self, x, token=None):
        if not x.ndim or x.shape[-1] != self.in_features or not x.size:
            raise ValueError("invalid input shape")
        if x.dtype not in (mx.float32, mx.bfloat16):
            raise ValueError("FP4 accepts floating-point or BF16 activation boundaries")
        if self.training and self._pending:
            raise RuntimeError("exactly one forward per backward is required")
        ops = resolve_ops(self.backend)
        shape = (*x.shape[:-1], self.out_features)
        flat = x.reshape(-1, self.in_features)
        packed, scales, ts = self._readout()
        weights = (packed.reshape(packed.shape), scales.reshape(scales.shape))
        ts = ts.reshape(()) if ts is not None else None

        def product(a):
            return ops.dot(ops.encode(a), weights, a.dtype, ts, tile=self.tile)

        if not self.training:
            return product(flat).reshape(shape)
        before = self._snapshot()

        @mx.custom_function
        def forward(a, t):
            return product(a)

        @forward.vjp
        def backward(primals, dy, output):
            self._pending = False
            self._restore_snapshot(before)
            a, t = primals
            if self.backward_mode == "mixed":
                # Same old-weight QMM and GEMM as the baseline backward.
                # Keep small CE gradients and avoid requantizing W.T.
                gy = dy.astype(a.dtype)
                qin = gy if ts is None else (gy.astype(mx.float32) * ts).astype(a.dtype)
                dx = mx.quantized_matmul(
                    qin, mx.view(weights[0], mx.uint32), weights[1], transpose=False,
                    group_size=32 if ts is None else 16, bits=4,
                    mode="mxfp4" if ts is None else "nvfp4")
                dw = gy.T @ a
            else:
                # dX = Q(dY) @ Q(W.T).T. Read the OLD deployed weight with its
                # original scales and reblock along output channels in registers.
                # Optional paired rotation before rounding spreads dY outliers.
                h = self.backward_mode == "hadamard"
                wt = ops.encode(weights[0], scales=weights[1], tensor_scale=ts, hadamard=h)
                dx = ops.dot(ops.encode(dy, hadamard=h), wt, a.dtype, tile=self.tile)
                # dW uses independent token-axis quantizers on original X and dY.
                # Do not transpose previously rounded row codes or their scales.
                left = ops.encode(dy, transpose=True)
                right = ops.encode(a, transpose=True)
                dw = ops.dot(left, right, a.dtype, tile=self.tile)
            self.apply_update_(dw)
            return dx, mx.zeros_like(t)

        out = forward(flat, self.tap if token is None else token)
        self._pending = True
        return out.reshape(shape)


class FP4Compact(_FP4, MX6Linear):
    """Signed two-bit remainder and MXFP4 weights."""


class FP4Block(_FP4, MX6BlockLinear):
    """Block accumulator and MXFP4 weights."""


class FP4LG6(_FP4, LG6Linear):
    """LG6 with an NVFP4 deployment and INT4 momentum."""


LAYERS = {"compact": FP4Compact, "block": FP4Block, "lg6": FP4LG6}
