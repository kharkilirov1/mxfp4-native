"""Bit layout for `mx6_mlx`: E2M1 values + 2-bit residual + one E8M0 scale per 32.

MLX port of mx6/pack.py. Normative description lives in docs/FORMAT.md.
One block of 32 parameters is 25 bytes:

    bytes  0..15  32 value nibbles   (element 2i low nibble of byte i, element 2i+1 high)
    bytes 16..23  32 residual codes  (element i in bits 2*(i%4) of byte 16 + i//4)
    byte  24      E8M0 block scale   (value = 2 ** (byte - 127))

A block never straddles a row: `in_features` must be a multiple of 32.
"""
from __future__ import annotations

import mlx.core as mx

BLOCK = 32
BYTES_PER_BLOCK = 25
VALUE_BYTES = 16
RESIDUAL_BYTES = 8
MAX_LEVEL = 6.0

#: E2M1 magnitudes, indexed by the 3-bit magnitude field of the code.
LEVELS = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
#: Midpoints between consecutive magnitudes; the rounding boundaries.
MIDPOINTS = (LEVELS[1:] + LEVELS[:-1]) / 2  # 0.25 .75 1.25 1.75 2.5 3.5 5.0


def _frexp(x: mx.array) -> tuple[mx.array, mx.array]:
    """Exact frexp for non-negative float32 via bit manipulation.

    MLX (<= 0.33) has no mx.frexp. x = m * 2**e with m in [0.5, 1): the exponent
    field minus 126 is e, and rewriting the field to 126 gives m. Subnormal
    inputs are not supported; callers clamp to >= 1e-30 first.
    """
    x = x.astype(mx.float32)
    bits = mx.view(x, mx.uint32)
    exponent = ((bits >> 23) & 0xFF).astype(mx.int32) - 126
    m_bits = (bits & 0x807FFFFF) | (126 << 23)
    mantissa = mx.view(m_bits.astype(mx.uint32), mx.float32)
    zero = x == 0
    return mx.where(zero, 0.0, mantissa), mx.where(zero, 0, exponent)


def _exp2(e: mx.array) -> mx.array:
    """Exact 2**e for integer-valued float32 e in [-127, 127].

    MLX (<= 0.33) has no mx.exp2, and pow/exp2 rounding on Metal could silently
    shift a block scale. Assembling the float32 exponent field is exact; the
    single subnormal case e = -127 is handled by an exact 0.5 factor.
    """
    ei = e.astype(mx.int32)
    ec = mx.clip(ei, -126, 127)
    normal = mx.view(((ec + 127) << 23).astype(mx.uint32), mx.float32)
    return mx.where(ei < -126, normal * 0.5, normal)


def _bucketize(a: mx.array, boundaries: mx.array) -> mx.array:
    """torch.bucketize(right=False): index of the first boundary >= a.

    Ties land on the lower bucket, matching the PyTorch reference exactly.
    """
    return mx.sum(a[..., None] > boundaries, axis=-1).astype(mx.int32)


def check_shape(in_features: int, out_features: int) -> int:
    if in_features % BLOCK:
        raise ValueError(f"in_features must be a multiple of {BLOCK}, got {in_features}")
    return in_features // BLOCK


def value_codes(w: mx.array) -> mx.array:
    """Round a float tensor to E2M1 codes (uint8 0..15, sign in bit 3)."""
    a = mx.minimum(mx.abs(w), MAX_LEVEL)
    mag = _bucketize(a, MIDPOINTS)  # 0..7
    neg = (w < 0).astype(mx.int16)
    codes = (mag.astype(mx.int16) | (neg << 3)).astype(mx.uint8)
    return mx.where(mag == 0, mx.zeros_like(codes), codes)  # never encode -0


def value_floats(codes: mx.array) -> mx.array:
    """Decode E2M1 codes to their magnitudes with sign (in units of the block scale)."""
    mag = LEVELS[(codes & 0x07).astype(mx.int32)]
    return mx.where(codes >= 8, -mag, mag)


def ceil_log2(x: mx.array) -> mx.array:
    """Smallest integer e with 2**e >= x, computed exactly (no libm `log2` rounding).

    `frexp` splits x = m * 2**e with m in [0.5, 1), so x is a power of two exactly
    when m == 0.5. An off-by-one here silently doubles a block scale.
    """
    mantissa, exponent = _frexp(x)
    return exponent - (mantissa == 0.5).astype(exponent.dtype)


def scale_bytes(w: mx.array, reference: mx.array | None = None,
                headroom: float = 6.0) -> mx.array:
    """E8M0 scale per 32-element block: largest power of two keeping amax/s <= 6.

    With `reference` (the layer's current scale bytes) the scale is sticky: it is kept
    whenever the block already fits, i.e. `3*s <= amax <= 6*s`.
    """
    out_features, in_features = w.shape
    blocks = w.reshape(out_features, in_features // BLOCK, BLOCK)
    amax = mx.maximum(mx.max(mx.abs(blocks), axis=-1), 1e-30)
    exponent = ceil_log2(amax / headroom)
    candidate = mx.clip(exponent + 127, 0, 254).astype(mx.uint8)  # 255 is NaN in E8M0
    if reference is None:
        return candidate
    s_ref = scale_floats(reference)
    # move at most one octave per step, so a moving distribution cannot ratchet the scale
    ref16 = reference.astype(mx.int16)
    candidate = mx.clip(candidate.astype(mx.int16), ref16 - 1, ref16 + 1).astype(mx.uint8)
    keep = (amax <= headroom * s_ref) & (amax >= 0.5 * headroom * s_ref)
    return mx.where(keep, reference, candidate)


def scale_floats(scale: mx.array) -> mx.array:
    """E8M0 bytes -> float scales, broadcastable over the 32 elements of a block."""
    return _exp2(scale.astype(mx.float32) - 127.0)


def quantize(w: mx.array, headroom: float = 6.0,
             mode: str = "headroom") -> tuple[mx.array, mx.array]:
    """Full MXFP4 quantisation: (codes, scale) for the visible weight."""
    if mode == "mse":
        s = scale_bytes_mse(w, headroom=headroom)
    elif mode == "auto":
        s = scale_bytes_auto(w)
    else:
        s = scale_bytes(w, headroom=headroom)
    s_expanded = mx.repeat(scale_floats(s), BLOCK, axis=1)
    codes = value_codes(w / s_expanded)
    return codes, s


def dequantize(codes: mx.array, scale: mx.array) -> mx.array:
    """(codes, scale bytes) -> float weight."""
    return value_floats(codes) * mx.repeat(scale_floats(scale), BLOCK, axis=1)


def pack(codes: mx.array, residual: mx.array, scale: mx.array) -> mx.array:
    """Pack the three planes into the flat 25-bytes-per-block blob (uint8, 1-D)."""
    out_features, in_features = codes.shape
    blocks = in_features // BLOCK
    c = codes.reshape(out_features, blocks, BLOCK).astype(mx.int16)
    r = residual.reshape(out_features, blocks, BLOCK).astype(mx.int16)

    lo, hi = c[..., 0::2], c[..., 1::2]
    values = (lo | (hi << 4)).astype(mx.uint8)

    r0, r1, r2, r3 = r[..., 0::4], r[..., 1::4], r[..., 2::4], r[..., 3::4]
    residuals = (r0 | (r1 << 2) | (r2 << 4) | (r3 << 6)).astype(mx.uint8)

    blob = mx.concatenate([values, residuals, scale.reshape(out_features, blocks, 1)], axis=-1)
    return blob.reshape(-1)


def unpack(blob: mx.array, out_features: int, in_features: int
           ) -> tuple[mx.array, mx.array, mx.array]:
    """Inverse of `pack`."""
    blocks = in_features // BLOCK
    b = blob.reshape(out_features, blocks, BYTES_PER_BLOCK).astype(mx.int16)

    values = b[..., :VALUE_BYTES]
    lo = values & 0x0F
    hi = (values >> 4) & 0x0F
    codes = mx.stack([lo, hi], axis=-1).reshape(out_features, blocks, BLOCK).astype(mx.uint8)

    residuals = b[..., VALUE_BYTES:VALUE_BYTES + RESIDUAL_BYTES]
    parts = [(residuals >> shift) & 0x03 for shift in (0, 2, 4, 6)]
    residual = mx.stack(parts, axis=-1).reshape(out_features, blocks, BLOCK).astype(mx.uint8)

    scale = b[..., VALUE_BYTES + RESIDUAL_BYTES].astype(mx.uint8)
    return (codes.reshape(out_features, in_features),
            residual.reshape(out_features, in_features),
            scale.reshape(out_features, blocks))


def persistent_bytes(out_features: int, in_features: int) -> int:
    """Bytes of the training state for a bias-free layer, excluding the per-row RMS."""
    blocks = check_shape(in_features, out_features)
    return out_features * blocks * BYTES_PER_BLOCK


def deployed_bytes(out_features: int, in_features: int) -> int:
    """Bytes of the shipped artifact: the residual plane is dropped."""
    blocks = check_shape(in_features, out_features)
    return out_features * blocks * (VALUE_BYTES + 1)


def _reconstruct_levels(x: mx.array) -> mx.array:
    """Round values (in block-scale units) onto the E2M1 ladder and back."""
    a = mx.minimum(mx.abs(x), MAX_LEVEL)
    mag = LEVELS[_bucketize(a, MIDPOINTS)]
    return mx.where(x < 0, -mag, mag)


def scale_bytes_mse(w: mx.array, headroom: float = 2.0, reference: mx.array | None = None
                    ) -> mx.array:
    """Per-block scale that minimises reconstruction MSE over three adjacent octaves."""
    out_features, in_features = w.shape
    blocks = w.reshape(out_features, in_features // BLOCK, BLOCK)
    amax = mx.maximum(mx.max(mx.abs(blocks), axis=-1, keepdims=True), 1e-30)
    base = ceil_log2(amax / headroom)
    best_err = mx.full(base.shape, float("inf"))
    best_exp = base
    for delta in (-1, 0, 1):
        exponent = base + delta
        scale = _exp2(exponent.astype(mx.float32))
        approx = _reconstruct_levels(blocks / scale) * scale
        err = mx.sum(mx.square(blocks - approx), axis=-1, keepdims=True)
        better = err < best_err
        best_err = mx.where(better, err, best_err)
        best_exp = mx.where(better, exponent, best_exp)
    candidate = mx.clip(best_exp.squeeze(-1) + 127, 0, 254).astype(mx.uint8)
    if reference is None:
        return candidate
    s_ref = scale_floats(reference)
    ref16 = reference.astype(mx.int16)
    candidate = mx.clip(candidate.astype(mx.int16), ref16 - 1, ref16 + 1).astype(mx.uint8)
    # amax is keepdim-shaped [out, blocks, 1]; the reference path in mx6/pack.py
    # compares it against [out, blocks] and crashes — squeeze to fix that bug here
    amax2 = amax.squeeze(-1)
    keep = (amax2 <= headroom * s_ref) & (amax2 >= 0.5 * headroom * s_ref)
    return mx.where(keep, reference, candidate)


# ── block-accumulator: split scale byte (5-bit exp + 3-bit acc-high) ──────────
# See docs/BLOCK_ACCUMULATOR.md for the full design.

SCALE_BITS = 5
ACC_HIGH_BITS = 3
SCALE_BIAS = 15
ACC_HIGH_MASK = (1 << ACC_HIGH_BITS) - 1   # 0x07
SCALE_SHIFT = ACC_HIGH_BITS                 # 3

BLOCK_ACC_BYTES = 2  # scale+acc-high byte + acc-low byte per 32-param block


def scale_bytes_split(w: mx.array, headroom: float = 6.0,
                      reference: mx.array | None = None) -> mx.array:
    """Per-block scale packed into 5 bits with 3-bit acc-high zeroed.

    Bits [7:3] are the 5-bit exponent (bias ``SCALE_BIAS``), bits [2:0] are zero
    (reserved for acc-high). Sticky like ``scale_bytes``: kept while the block fits.
    """
    out_features, in_features = w.shape
    blocks = w.reshape(out_features, in_features // BLOCK, BLOCK)
    amax = mx.maximum(mx.max(mx.abs(blocks), axis=-1), 1e-30)
    exponent = ceil_log2(amax / headroom)
    exp5 = mx.clip(exponent + SCALE_BIAS, 0, (1 << SCALE_BITS) - 1)
    candidate = (exp5 << SCALE_SHIFT).astype(mx.uint8)
    if reference is None:
        return candidate
    ref_exp = reference >> SCALE_SHIFT
    ref_exp16 = ref_exp.astype(mx.int16)
    cand_exp = mx.clip(exp5.astype(mx.int16), ref_exp16 - 1, ref_exp16 + 1)
    candidate = (cand_exp << SCALE_SHIFT).astype(mx.uint8)
    s_ref = scale_floats_split(reference)
    keep = (amax <= headroom * s_ref) & (amax >= 0.5 * headroom * s_ref)
    return mx.where(keep, reference, candidate)


def scale_floats_split(scale_byte: mx.array) -> mx.array:
    """Extract the 5-bit exponent from a split scale byte and return float scales."""
    exp = (scale_byte >> SCALE_SHIFT).astype(mx.float32)
    return _exp2(exp - SCALE_BIAS)


def acc_high_get(scale_byte: mx.array) -> mx.array:
    """Extract the 3-bit acc-high field from a split scale byte."""
    return (scale_byte & ACC_HIGH_MASK).astype(mx.int32)


def acc_high_set(scale_byte: mx.array, acc_high: mx.array) -> mx.array:
    """Write the 3-bit acc-high field into a split scale byte (preserves exponent)."""
    exp = scale_byte & (0xFF ^ ACC_HIGH_MASK)
    return (exp | (acc_high.astype(mx.int32) & ACC_HIGH_MASK)).astype(mx.uint8)


def block_acc_combine(acc_high: mx.array, acc_low: mx.array) -> mx.array:
    """Combine 3-bit acc-high and 8-bit acc-low into an 11-bit unsigned accumulator."""
    return (acc_high.astype(mx.int32) << 8) | acc_low.astype(mx.int32)


def block_acc_split(acc: mx.array) -> tuple[mx.array, mx.array]:
    """Split an 11-bit unsigned accumulator into 3-bit acc-high and 8-bit acc-low."""
    acc = acc.astype(mx.int32)
    return ((acc >> 8) & ACC_HIGH_MASK).astype(mx.uint8), (acc & 0xFF).astype(mx.uint8)


def quantize_split(w: mx.array, headroom: float = 6.0
                   ) -> tuple[mx.array, mx.array]:
    """Full quantisation with split scale: (codes, scale_byte with acc-high=0)."""
    s = scale_bytes_split(w, headroom=headroom)
    s_expanded = mx.repeat(scale_floats_split(s), BLOCK, axis=1)
    codes = value_codes(w / s_expanded)
    return codes, s


def dequantize_split(codes: mx.array, scale_byte: mx.array) -> mx.array:
    """(codes, split scale bytes) -> float weight (acc-high bits ignored)."""
    return value_floats(codes) * mx.repeat(scale_floats_split(scale_byte), BLOCK, axis=1)


def persistent_bytes_block(out_features: int, in_features: int) -> int:
    """Bytes of training state for a block-acc layer (codes + 2 bytes/block)."""
    blocks = check_shape(in_features, out_features)
    return out_features * in_features // 2 + out_features * blocks * BLOCK_ACC_BYTES


def scale_bytes_auto(w: mx.array, reference: mx.array | None = None,
                     h_min: float = 1.5, h_max: float = 6.0, flush: float = 4.0
                     ) -> mx.array:
    """Per-block headroom derived from the block's own dynamic range.

    h grows with the block spread amax / (flush * q10), clamped to [h_min, h_max].
    Tight blocks get the full headroom; wide blocks get little.
    """
    out_features, in_features = w.shape
    blocks = w.reshape(out_features, in_features // BLOCK, BLOCK)
    abs_blocks = mx.abs(blocks)
    amax = mx.maximum(mx.max(abs_blocks, axis=-1), 1e-30)
    q10 = mx.maximum(mx.sort(abs_blocks, axis=-1)[..., max(0, BLOCK // 10)], 1e-12)
    spread = amax / (flush * q10)
    headroom = mx.clip(spread, h_min, h_max)
    exponent = ceil_log2(amax / headroom)
    return mx.clip(exponent + 127, 0, 254).astype(mx.uint8)


# ── nibble / 2-bit storage (compact_state) ────────────────────────────────────

def pack_nibbles(codes: mx.array) -> mx.array:
    """[out, in] uint8 codes in [0, 15] -> [out, in // 2] uint8 (low nibble first)."""
    out_f, in_f = codes.shape
    if in_f % 2:
        raise ValueError("nibble packing needs an even in_features")
    c = codes.reshape(out_f, in_f // 2, 2).astype(mx.int32)
    return ((c[..., 0] & 0x0F) | ((c[..., 1] & 0x0F) << 4)).astype(mx.uint8)


def unpack_nibbles(packed: mx.array, shape: tuple[int, int]) -> mx.array:
    out_f, in_f = shape
    p = packed.astype(mx.int32)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    return mx.stack((lo, hi), axis=-1).reshape(out_f, in_f).astype(mx.uint8)


def pack_2bit_signed(acc: mx.array) -> mx.array:
    """[out, in] int8 in [-2, 1] -> [out, in // 4] uint8, biased by +2."""
    out_f, in_f = acc.shape
    if in_f % 4:
        raise ValueError("2-bit packing needs in_features divisible by 4")
    a = mx.clip(acc.astype(mx.int32) + 2, 0, 3).reshape(out_f, in_f // 4, 4)
    return (a[..., 0] | (a[..., 1] << 2) | (a[..., 2] << 4) | (a[..., 3] << 6)).astype(mx.uint8)


def unpack_2bit_signed(packed: mx.array, shape: tuple[int, int]) -> mx.array:
    out_f, in_f = shape
    p = packed.astype(mx.int32)
    parts = [((p >> (2 * i)) & 0x03) - 2 for i in range(4)]
    return mx.stack(parts, axis=-1).reshape(out_f, in_f).astype(mx.int8)