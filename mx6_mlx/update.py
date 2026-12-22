"""The update: stochastic rounding on the E2M1 ladder + 2-bit error feedback.

MLX port of mx6/update.py. Framework-free maths (docs/UPDATE.md): tensors in,
tensors out.

    u        = s * value(v) + kappa * delta(v) - lr * grad_hat
    s'       = E8M0 block scale of u
    v'       = SR_e2m1(u / s')
    kappa'   = Q2((u - s' * value(v')) / (delta(v') * s'))

`kappa` is the only thing standing in for a momentum buffer.

Randomness: functions take an optional MLX PRNG ``key`` instead of a
torch.Generator; ``None`` uses the global ``mx.random`` state.
"""
from __future__ import annotations

import mlx.core as mx

from . import pack

#: The four residual coefficients, normalised to the local gap. Two codes are the same
#: zero on purpose: the duplicated zero gives a dead zone (+-0.25 gap) that stops the
#: residual dithering the weight at convergence.
KAPPA = mx.array([0.0, 0.0, -0.5, 0.5])

#: Gap between consecutive E2M1 magnitudes, in units of the block scale.
_GAPS = (pack.LEVELS[1:] - pack.LEVELS[:-1])  # 0.5 0.5 0.5 0.5 1 1 2


def _min_gap_per_magnitude() -> mx.array:
    """Smallest adjacent gap for each of the 8 magnitudes (the conservative step)."""
    out = []
    for i in range(8):
        adjacent = []
        if i > 0:
            adjacent.append(float(_GAPS[i - 1]))
        if i < 7:
            adjacent.append(float(_GAPS[i]))
        out.append(min(adjacent))
    return mx.array(out)


MIN_GAP = _min_gap_per_magnitude()  # [0.5, 0.5, 0.5, 0.5, 1, 1, 1, 2]


def delta(codes: mx.array, mode: str = "rel") -> mx.array:
    """The step that a residual coefficient multiplies, in units of the block scale.

    ``rel`` (default) uses the local gap; ``abs`` uses one scale step everywhere.
    """
    if mode == "abs":
        return mx.ones(codes.shape, dtype=mx.float32)
    if mode != "rel":
        raise ValueError(f"unknown residual mode {mode!r}")
    return MIN_GAP[(codes & 0x07).astype(mx.int32)]


def stochastic_round_ladder(x: mx.array, key: mx.array | None = None) -> mx.array:
    """Unbiased rounding of real values (in level units) onto the E2M1 magnitudes.

    The probability of picking the upper neighbour is the relative distance on the
    *non-uniform* ladder, so the result is unbiased in value, not in index.
    """
    sign = mx.sign(x)
    a = mx.minimum(mx.abs(x), pack.MAX_LEVEL)
    upper = mx.clip(pack._bucketize(a, pack.LEVELS), 1, 7)
    low = pack.LEVELS[upper - 1]
    high = pack.LEVELS[upper]
    p = mx.clip((a - low) / (high - low), 0.0, 1.0)
    uniform = mx.random.uniform(shape=a.shape, key=key)
    magnitude = mx.where(uniform < p, high, low)
    return mx.where(a == 0, mx.zeros_like(magnitude), sign * magnitude)


def deterministic_round_ladder(x: mx.array) -> mx.array:
    """Nearest E2M1 magnitude (used for the RNE + feedback ablation)."""
    sign = mx.sign(x)
    a = mx.minimum(mx.abs(x), pack.MAX_LEVEL)
    return sign * pack.LEVELS[pack._bucketize(a, pack.MIDPOINTS)]


def quantize_residual(error: mx.array, delta_units: mx.array) -> mx.array:
    """Nearest of the four kappa coefficients for a normalised error; returns 0..3."""
    normalised = error / (delta_units * 1.0)
    distance = mx.abs(normalised[..., None] - KAPPA)
    return mx.argmin(distance, axis=-1).astype(mx.uint8)


def step(values: mx.array, kappa: mx.array, scale: mx.array,
         grad_hat: mx.array, lr: float, mode: str = "rel",
         key: mx.array | None = None, rounding: str = "sr",
         feedback: bool = True, headroom: float = 6.0,
         scale_mode: str = "headroom") -> tuple[mx.array, mx.array, mx.array]:
    """One counter update. Returns (codes, kappa, scale); inputs are not modified."""
    s = mx.repeat(pack.scale_floats(scale), pack.BLOCK, axis=1)
    d = delta(values, mode) * s

    visible = pack.value_floats(values) * s
    residual = KAPPA[kappa.astype(mx.int32)] * d
    proposed = visible + residual - lr * grad_hat

    new_scale = (pack.scale_bytes_mse(proposed, headroom=headroom, reference=scale)
                 if scale_mode == "mse"
                 else pack.scale_bytes(proposed, reference=scale, headroom=headroom))
    s_new = mx.repeat(pack.scale_floats(new_scale), pack.BLOCK, axis=1)

    if rounding == "sr":
        rounded = stochastic_round_ladder(proposed / s_new, key)
    else:
        rounded = deterministic_round_ladder(proposed / s_new)
    rounded = rounded * s_new
    new_values = pack.value_codes(rounded / s_new)

    error = proposed - rounded
    new_kappa = (quantize_residual(error / s_new, delta(new_values, mode))
                 if feedback else mx.zeros_like(values))
    return new_values, new_kappa, new_scale


def rms_update(grad: mx.array, v_row: mx.array, beta: float, eps: float
               ) -> tuple[mx.array, mx.array]:
    """Per-row second moment and the normalised gradient (the only extra state)."""
    g_sq = mx.mean(mx.square(grad), axis=1, keepdims=True)
    v_new = v_row * beta + (1.0 - beta) * g_sq
    return v_new, grad / mx.maximum(mx.sqrt(v_new), eps)


def signed_index(codes: mx.array) -> mx.array:
    """E2M1 code <-> signed ladder index in [-7, 7] (index +-1 is one ladder step)."""
    magnitude = (codes & 0x07).astype(mx.int16)
    return mx.where(codes >= 8, -magnitude, magnitude)


def code_from_index(index: mx.array) -> mx.array:
    index = mx.clip(index.astype(mx.int16), -7, 7)
    codes = mx.abs(index).astype(mx.uint8) | mx.where(index < 0, 8, 0).astype(mx.uint8)
    return mx.where(index == 0, mx.zeros_like(codes), codes)


def stochastic_round_int(x: mx.array, key: mx.array | None = None) -> mx.array:
    floor = mx.floor(x)
    return floor + (mx.random.uniform(shape=x.shape, key=key) < (x - floor)).astype(x.dtype)


def step_with_integrator(values: mx.array, acc: mx.array, scale: mx.array,
                         grad_hat: mx.array, lr: float, states: int,
                         key: mx.array | None = None, cautious: bool = False,
                         decay: float = 0.0, headroom: float = 6.0,
                         scale_mode: str = "headroom", lr_mode: str = "abs"
                         ) -> tuple[mx.array, mx.array, mx.array]:
    """Signed accumulator: integrate gradient ticks, carry into the value at +-C.

    acc holds integers in [-(C-1), C-1] with C = (states + 1) // 2, i.e. the visible
    weight only moves when the accumulated pressure crosses a full ladder step.
    """
    C = (states + 1) // 2
    s = mx.repeat(pack.scale_floats(scale), pack.BLOCK, axis=1)
    d = delta(values, "rel") * s
    step = -lr * grad_hat
    if lr_mode == "scale":
        step = step * s          # step measured in fractions of the block scale
    ticks = step / d * C
    if decay > 0.0:
        acc = mx.trunc(acc.astype(mx.float32) * decay)
    if cautious:
        opposed = (acc != 0) & (mx.sign(ticks) != mx.sign(acc.astype(mx.float32)))
        ticks = mx.where(opposed, mx.zeros_like(ticks), ticks)
    cc = stochastic_round_int(acc.astype(mx.float32) + ticks, key)
    # More than 14 rungs always hits a rail. Bound before narrowing
    # so tiny or zero-initialized blocks cannot reverse the update.
    cc = mx.clip(cc, -16 * C, 16 * C)
    carry = mx.trunc(cc / C)
    index = signed_index(values)
    moved = index + carry.astype(mx.int16)
    new_index = mx.clip(moved, -7, 7)
    blocked = moved != new_index
    new_acc = cc - carry * C
    new_values = code_from_index(new_index)
    # scale is frozen: headroom is an initialisation choice, not an invariant
    new_scale = scale
    new_acc = mx.where(blocked, mx.sign(cc) * (C - 1), new_acc)
    new_acc = mx.clip(new_acc, -(C - 1), C - 1)
    return new_values, new_acc.astype(mx.int8), new_scale


def encode_pow2(x: mx.array) -> mx.array:
    """Nearest power-of-two exponent as an E8M0-style byte (1 byte per value)."""
    mantissa, exponent = pack._frexp(mx.maximum(x, 1e-30))
    exponent = exponent - (mantissa < 0.7071067811865476).astype(exponent.dtype)
    return mx.clip(exponent + 127, 0, 254).astype(mx.uint8)


def decode_pow2(byte: mx.array) -> mx.array:
    return pack._exp2(byte.astype(mx.float32) - 127.0)


def rms_update_block(grad: mx.array, v_block: mx.array, beta: float, eps: float,
                     codec=None, decoder=None) -> tuple[mx.array, mx.array]:
    """Second moment per 32-element block, stored as one E8M0 byte (0.25 bit/param)."""
    out_features, in_features = grad.shape
    blocks = grad.reshape(out_features, in_features // pack.BLOCK, pack.BLOCK)
    g_sq = mx.mean(mx.square(blocks), axis=-1)
    codec = codec or encode_pow2
    decoder = decoder or decode_pow2
    v = decoder(v_block)
    v_new = beta * v + (1.0 - beta) * g_sq
    new_bytes = codec(v_new)
    denom = mx.maximum(
        mx.repeat(mx.sqrt(decoder(new_bytes)), pack.BLOCK, axis=1), eps)
    return new_bytes, grad / denom


def encode_fp8(x: mx.array) -> mx.array:
    """1 byte per value: 4-bit exponent (bias 8) + 4-bit mantissa, ~3% relative error."""
    mantissa, exponent = pack._frexp(mx.maximum(x, 1e-30))
    mantissa = mantissa * 2.0            # [1, 2)
    exp = mx.clip(exponent - 1 + 8, 0, 15)
    mant = mx.clip(mx.round((mantissa - 1.0) * 16.0), 0, 15)
    return ((exp << 4) | mant.astype(mx.int32)).astype(mx.uint8)


def decode_fp8(byte: mx.array) -> mx.array:
    exp = (byte.astype(mx.int32) >> 4) - 8
    mant = (byte.astype(mx.int32) & 0x0F).astype(mx.float32) / 16.0 + 1.0
    return mant * pack._exp2(exp.astype(mx.float32))


def rms_update_col(grad: mx.array, r_bytes: mx.array, c_bytes: mx.array,
                   beta: float, eps: float, codec=None, decoder=None
                   ) -> tuple[mx.array, mx.array, mx.array]:
    """Adafactor-style rank-1 second moment: v_ij ~ R_i * C_j / mean(R), fp8 each."""
    codec = codec or encode_fp8
    decoder = decoder or decode_fp8
    g_sq = mx.square(grad)
    r_old, c_old = decoder(r_bytes), decoder(c_bytes)
    r_new = beta * r_old + (1.0 - beta) * mx.mean(g_sq, axis=1, keepdims=True)
    c_new = beta * c_old + (1.0 - beta) * mx.mean(g_sq, axis=0, keepdims=True)
    v = r_new * c_new / mx.maximum(mx.mean(r_new), 1e-30)
    denom = mx.maximum(mx.sqrt(v), eps)
    return codec(r_new), codec(c_new), grad / denom


def rms_update_layer(grad: mx.array, v_byte: mx.array, beta: float, eps: float
                     ) -> tuple[mx.array, mx.array]:
    """One second moment for the whole layer, stored as a single fp8 byte."""
    g_sq = mx.mean(mx.square(grad))
    v_old = mx.reshape(decode_fp8(v_byte), ())
    v_new = beta * v_old + (1.0 - beta) * g_sq
    new_byte = encode_fp8(mx.reshape(v_new, (1,)))
    denom = mx.maximum(mx.sqrt(decode_fp8(new_byte)), eps)
    return new_byte, grad / denom


# ── block-shared accumulator (see docs/BLOCK_ACCUMULATOR.md) ──────────────────

def step_with_block_integrator(
    codes: mx.array,
    scale_byte: mx.array,
    acc_low: mx.array,
    grad_hat: mx.array,
    lr: float,
    C_block: int = 32,
    headroom: float = 6.0,
    key: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Block-shared accumulator update: 11-bit momentum at 4.50 bits/param.

    The block accumulator (3 bits stolen from the scale byte + 8 bits in a
    separate byte) integrates the average gradient *magnitude*. When it
    crosses ``C_block`` every weight in the block steps one rung on the E2M1
    ladder, each in the direction of its own gradient sign.
    """
    out_features, in_features = codes.shape
    blocks = in_features // pack.BLOCK

    s = mx.repeat(pack.scale_floats_split(scale_byte), pack.BLOCK, axis=1)
    acc_high = pack.acc_high_get(scale_byte)
    acc = pack.block_acc_combine(acc_high, acc_low)          # [out, blocks], int32

    d = delta(codes, "rel") * s                               # local ladder gap
    ticks = (-lr * grad_hat) / d * C_block                   # signed, per-weight

    ticks_blocks = ticks.reshape(out_features, blocks, pack.BLOCK)
    avg_abs_tick = mx.mean(mx.abs(ticks_blocks), axis=-1)    # [out, blocks]
    sr = stochastic_round_int(avg_abs_tick, key)
    # Preserve the low remainder even beyond int32. Only the number
    # of rungs can saturate, never the shared accumulator.
    limit = 16 * C_block
    sr = mx.where(sr >= limit, limit + mx.remainder(sr, C_block), sr)
    acc = acc + sr.astype(mx.int32)

    carry_count = acc // C_block                              # how many steps
    acc = acc - carry_count * C_block                         # remainder
    carry_count = carry_count.astype(mx.int16)

    carry_per_weight = mx.repeat(carry_count, pack.BLOCK, axis=1)
    direction = mx.sign(ticks).astype(mx.int16)              # -1, 0, +1
    steps = carry_per_weight * direction                     # signed steps per weight

    index = signed_index(codes)                               # [-7, 7]
    new_index = mx.clip(index + steps, -7, 7)
    new_codes = code_from_index(new_index)

    acc = mx.clip(acc, 0, (1 << 11) - 1)                     # 11-bit unsigned
    new_acc_high, new_acc_low = pack.block_acc_split(acc)
    new_scale_byte = pack.acc_high_set(scale_byte, new_acc_high)

    # scale is frozen (headroom is an init choice, not an invariant — PHASE2 R5)
    return new_codes, new_scale_byte, new_acc_low
