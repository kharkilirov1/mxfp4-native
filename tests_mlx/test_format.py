"""Invariants of the bit layout (docs/FORMAT.md), MLX port of tests/test_format.py."""
from __future__ import annotations

import math

import mlx.core as mx
import pytest

from mx6_mlx import pack


def slow_quantize(w: mx.array) -> mx.array:
    """Element-by-element MXFP4 rounding, written without any of `pack`'s tricks."""
    out_features, in_features = w.shape
    rows = []
    for r in range(out_features):
        row = []
        for b in range(in_features // pack.BLOCK):
            block = w[r, b * pack.BLOCK:(b + 1) * pack.BLOCK]
            amax = max(float(mx.max(mx.abs(block))), 1e-30)
            mantissa, exponent = math.frexp(amax / pack.MAX_LEVEL)
            scale = 2.0 ** (exponent - 1 if mantissa == 0.5 else exponent)
            for value in block.tolist():
                magnitude = min(abs(value) / scale, pack.MAX_LEVEL)
                nearest = min(pack.LEVELS.tolist(), key=lambda level: abs(level - magnitude))
                row.append(math.copysign(nearest * scale, value))
        rows.append(row)
    return mx.array(rows, dtype=mx.float32)


@pytest.mark.parametrize("shape", [(16, 32), (8, 64), (5, 96)])
def test_roundtrip_matches_elementwise_reference(shape):
    mx.random.seed(0)
    w = mx.random.normal(shape) * 0.05
    codes, scale = pack.quantize(w)
    assert bool(mx.array_equal(pack.dequantize(codes, scale), slow_quantize(w)))


def test_pack_unpack_is_bit_exact():
    mx.random.seed(1)
    out_features, in_features = 12, 64
    codes = mx.random.randint(0, 16, (out_features, in_features), dtype=mx.uint8)
    residual = mx.random.randint(0, 4, (out_features, in_features), dtype=mx.uint8)
    scale = mx.random.randint(100, 140, (out_features, in_features // pack.BLOCK), dtype=mx.uint8)

    blob = pack.pack(codes, residual, scale)
    codes2, residual2, scale2 = pack.unpack(blob, out_features, in_features)

    assert bool(mx.array_equal(codes, codes2))
    assert bool(mx.array_equal(residual, residual2))
    assert bool(mx.array_equal(scale, scale2))


def test_size_accounting_matches_the_blob():
    out_features, in_features = 1536, 1536
    layer_bytes = pack.persistent_bytes(out_features, in_features)
    blob = mx.zeros((layer_bytes,), dtype=mx.uint8)
    codes, residual, scale = pack.unpack(blob, out_features, in_features)
    assert blob.size == out_features * (in_features // pack.BLOCK) * 25
    assert codes.shape == (out_features, in_features)
    assert scale.shape == (out_features, in_features // pack.BLOCK)
    # 6.25 bits per parameter
    assert abs(layer_bytes / (out_features * in_features) - 0.78125) < 1e-12
    assert abs(pack.deployed_bytes(out_features, in_features)
               / (out_features * in_features) - 0.53125) < 1e-12


def test_scale_is_recomputed_exactly_across_a_power_of_two():
    mx.random.seed(2)
    w = mx.random.normal((8, 64)) * 0.03
    codes, scale = pack.quantize(w)
    codes2, scale2 = pack.quantize(2.0 * w)
    assert bool(mx.array_equal(codes, codes2)), "value codes must not change"
    assert bool(mx.array_equal(scale2.astype(mx.int16), scale.astype(mx.int16) + 1)), \
        "scale byte must step by 1"
    assert bool(mx.allclose(pack.dequantize(codes2, scale2), 2.0 * pack.dequantize(codes, scale)))


def test_no_negative_zero_is_stored():
    w = mx.zeros((4, 32))
    codes, scale = pack.quantize(w)
    assert bool(mx.all(codes == 0))


def test_non_multiple_of_32_is_rejected():
    with pytest.raises(ValueError):
        pack.persistent_bytes(8, 48)