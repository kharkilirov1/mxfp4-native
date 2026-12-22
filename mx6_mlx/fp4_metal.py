"""Software FP4 x FP4 for Metal. No QMM and no dense weight scratch."""
from functools import lru_cache

import mlx.core as mx

from .state import check_array


_HEADER = r"""
// Exact 2*E2M1. Nibbles of the constant give 0,1,2,3,4,6,8,12.
inline short fp4_twice(uint c) {
    int mag = int((0xc8643210u >> ((c & 7u) * 4u)) & 15u);
    return short((c & 8u) ? -mag : mag);
}
inline float fp4_scale(uint b) {
    return as_type<float>(b == 0u ? 0x00400000u : b << 23);
}
// Fold the 1/4 correction into E8M0 before multiplying the scales.
// At extreme exponents an empty dot still contributes exactly zero.
inline float fp4_quarter(uint b) {
    return b > 2u ? fp4_scale(b - 2u) : fp4_scale(b) * .25f;
}
inline float4 fp4_term(short4 partial, float4 factor) {
    return select(float4(partial) * factor, float4(0.f), partial == short4(0));
}
inline float fp4_e4(uint b) {
    uint e = (b >> 3) & 15u;
    float m = float(b & 7u);
    return e ? (8.f + m) * 0.125f * fp4_scale(e + 120u) : m / 512.f;
}
"""

# The same signed orthogonal transform acts on both dX operands.
# All lanes participate, including zero-padded lanes in the last group.
HADAMARD_MASK = 0x6C8E9CF5
_HADAMARD = r"""
    if (((SIGN_BITS >> lane) & 1u) != 0u) v = -v;
    #pragma clang loop unroll(full)
    for (uint span = 1u; span < 32u; span <<= 1u) {
        float peer = simd_shuffle_xor(v, span);
        v = (lane & span) ? (peer - v) : (v + peer);
    }
    v *= 0.1767766952966369f; // 1/sqrt(32)
""".replace("SIGN_BITS", f"0x{HADAMARD_MASK:08x}u")


# One complete SIMD group writes 16 bytes and a scale, including K tails.
_PACK = r"""
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint lane = col & 31u;
    uint outpos = row * PAD + col;
    float v = 0.f;
    if (col < INNER) {
        READ_INPUT
    }
    ROTATE_INPUT
    float amax = max(simd_max(abs(v)), 1.e-30f);
    // For amax = 2^p * m, m in [1,2), ceil(log2(amax/6)) is
    // p-2 up to m=1.5 inclusive, else p-1. No division at the tie.
    uint raw = as_type<uint>(amax);
    uint sb = (raw >> 23) - 2u + uint((raw & 0x7fffffu) > 0x400000u);
    if (lane == 0u) outsc[outpos / 32u] = uchar(sb);
    float z = abs(v) * fp4_scale(254u - sb);
    uint mag = uint(z > .25f) + uint(z > .75f) + uint(z > 1.25f)
             + uint(z > 1.75f) + uint(z > 2.5f) + uint(z > 3.5f) + uint(z > 5.f);
    uint code = mag | ((v < 0.f && mag != 0u) ? 8u : 0u);
    uint packed_pair = code | (simd_shuffle_xor(code, 1) << 4);
    if ((lane & 1u) == 0u) outbytes[outpos / 2u] = uchar(packed_pair);
"""

# Each thread owns a 2x2 output tile. Each uint loads eight low-first codes.
# Four int16 sums reset at EVERY physical scale boundary (16 or 32).
_DOT = r"""
    uint m = thread_position_in_grid.y * 2u;
    uint n = thread_position_in_grid.x * 2u;
    uint m1 = min(m + 1u, uint(M - 1));
    uint n1 = min(n + 1u, uint(N - 1));
    float4 total = float4(0.f);
    for (uint k = 0; k < K; k += GROUP) {
        short4 partial = short4(0);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < GROUP; j += 8) {
            uint a0 = lhs[(m * K + k + j) / 8u];
            uint a1 = lhs[(m1 * K + k + j) / 8u];
            uint b0 = rhs[(n * K + k + j) / 8u];
            uint b1 = rhs[(n1 * K + k + j) / 8u];
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) {
                short x0 = fp4_twice(a0), x1 = fp4_twice(a1);
                short y0 = fp4_twice(b0), y1 = fp4_twice(b1);
                partial += short4(x0, x0, x1, x1) * short4(y0, y1, y0, y1);
                a0 >>= 4; a1 >>= 4; b0 >>= 4; b1 >>= 4;
            }
        }
        float l0 = fp4_quarter(lscale[(m * K + k) / 32u]);
        float l1 = fp4_quarter(lscale[(m1 * K + k) / 32u]);
        float r0 = READ_R0;
        float r1 = READ_R1;
        total += fp4_term(partial, float4(l0,l0,l1,l1) * float4(r0,r1,r0,r1));
    }
    result[m*N+n] = T(total.x);
    if (n+1u < N) result[m*N+n+1u] = T(total.y);
    if (m+1u < M) {
        result[(m+1u)*N+n] = T(total.z);
        if (n+1u < N) result[(m+1u)*N+n+1u] = T(total.w);
    }
"""


# Four columns per short4. Each decoded A or B nibble is used four times.
# Avoid a fully unrolled 32-wide loop to keep the live register set bounded.
_DOT4 = r"""
    uint m = thread_position_in_grid.y * 4u;
    uint n = thread_position_in_grid.x * 4u;
    uint m1 = min(m + 1u, uint(M - 1));
    uint m2 = min(m + 2u, uint(M - 1));
    uint m3 = min(m + 3u, uint(M - 1));
    uint n1 = min(n + 1u, uint(N - 1));
    uint n2 = min(n + 2u, uint(N - 1));
    uint n3 = min(n + 3u, uint(N - 1));
    float4 t0 = float4(0.f), t1 = float4(0.f), t2 = float4(0.f), t3 = float4(0.f);
    for (uint k = 0; k < K; k += GROUP) {
        short4 p0 = short4(0), p1 = short4(0), p2 = short4(0), p3 = short4(0);
        #pragma clang loop unroll(disable)
        for (uint j = 0; j < GROUP; j += 8) {
            uint a0 = lhs[(m * K + k + j) / 8u];
            uint a1 = lhs[(m1 * K + k + j) / 8u];
            uint a2 = lhs[(m2 * K + k + j) / 8u];
            uint a3 = lhs[(m3 * K + k + j) / 8u];
            uint b0 = rhs[(n * K + k + j) / 8u];
            uint b1 = rhs[(n1 * K + k + j) / 8u];
            uint b2 = rhs[(n2 * K + k + j) / 8u];
            uint b3 = rhs[(n3 * K + k + j) / 8u];
            #pragma clang loop unroll(full)
            for (uint q = 0; q < 8; ++q) {
                short4 b = short4(fp4_twice(b0), fp4_twice(b1), fp4_twice(b2), fp4_twice(b3));
                p0 += short4(fp4_twice(a0)) * b;
                p1 += short4(fp4_twice(a1)) * b;
                p2 += short4(fp4_twice(a2)) * b;
                p3 += short4(fp4_twice(a3)) * b;
                a0 >>= 4; a1 >>= 4; a2 >>= 4; a3 >>= 4;
                b0 >>= 4; b1 >>= 4; b2 >>= 4; b3 >>= 4;
            }
        }
        float4 r = float4(READ_R0, READ_R1, READ_R2, READ_R3);
        t0 += fp4_term(p0, r * fp4_quarter(lscale[(m * K + k) / 32u]));
        t1 += fp4_term(p1, r * fp4_quarter(lscale[(m1 * K + k) / 32u]));
        t2 += fp4_term(p2, r * fp4_quarter(lscale[(m2 * K + k) / 32u]));
        t3 += fp4_term(p3, r * fp4_quarter(lscale[(m3 * K + k) / 32u]));
    }
    WRITE_TILE
"""


@lru_cache(None)
def pack_kernel(mode, hadamard=False):
    inputs = ["src"]
    if mode == "rows":
        read = "v = float(src[row * INNER + col]);"
    elif mode == "cols":
        read = "v = float(src[col * ROWS + row]);"
    else:
        inputs.append("wscale")
        factor = "fp4_scale(wscale[pos / 32u])"
        if mode == "nv":
            inputs.append("tensor_s")
            factor = "(fp4_e4(wscale[pos / 16u]) * tensor_s[0])"
        read = """
        uint pos = col * ROWS + row;
        uint c = uint(src[pos / 2u]) >> (4u * (pos & 1u));
        v = float(fp4_twice(c)) * 0.5f * """ + factor + ";"
    name = "fp4x4_pack_" + mode + ("_h32" if hadamard else "")
    source = _PACK.replace("READ_INPUT", read).replace("ROTATE_INPUT", _HADAMARD if hadamard else "")
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=["outbytes", "outsc"],
        header=_HEADER, source=source, ensure_row_contiguous=True)


def encode(src, *, transpose=False, scales=None, tensor_scale=None, hadamard=False):
    inputs = [src]
    if src.ndim != 2 or not all(src.shape):
        raise ValueError("requires a nonempty matrix")
    rows, k = src.shape
    if scales is None:
        if src.dtype not in (mx.float32, mx.bfloat16, mx.float16):
            raise ValueError("expected floating-point activations")
        mode = "cols" if transpose else "rows"
        if transpose:
            rows, k = k, rows
    else:
        # Reblock W.T in registers, reading original row scales before rounding.
        rows, k = k * 2, rows
        nv = tensor_scale is not None
        check_array("weights", src, (k, rows // 2), mx.uint8)
        check_array("scales", scales, (k, rows // (16 if nv else 32)), mx.uint8)
        if rows % 32:
            raise ValueError("invalid packed width")
        mode = "nv" if nv else "mx"
        inputs.append(scales)
        if nv:
            check_array("tscale", tensor_scale, (), mx.float32)
            inputs.append(tensor_scale.reshape(1))
    pad = (k + 31) // 32 * 32
    if rows * pad >= 2**31:
        raise ValueError("packed matrix exceeds index range")
    return tuple(pack_kernel(mode, hadamard)(
        inputs=inputs, template=[("ROWS", rows), ("INNER", k), ("PAD", pad)],
        grid=(pad, rows, 1), threadgroup=(min(pad, 256), 1, 1),
        output_shapes=[(rows, pad // 2), (rows, pad // 32)],
        output_dtypes=[mx.uint8, mx.uint8], stream=mx.gpu))


@lru_cache(None)
def dot_kernel(nv, tile=2):
    inputs = ["lhs", "lscale", "rhs", "rscale"]
    factor = "fp4_scale(rscale[(ROW * K + k) / 32u])"
    if nv:
        inputs.append("tensor_s")
        factor = "(fp4_e4(rscale[(ROW * K + k) / 16u]) * tensor_s[0])"
    source = _DOT if tile == 2 else _DOT4
    for j in range(tile):
        source = source.replace(f"READ_R{j}", factor.replace("ROW", "n" if j == 0 else f"n{j}"))
    if tile == 4:
        writes = [f"if (m+{i}u < M && n+{j}u < N) result[(m+{i}u)*N+n+{j}u] = T(t{i}.{lane});"
                  for i in range(4) for j, lane in enumerate("xyzw")]
        source = source.replace("WRITE_TILE", "\n    ".join(writes))
    return mx.fast.metal_kernel(
        name=f"fp4x4_dot_t{tile}_" + ("nv" if nv else "mx"), input_names=inputs,
        output_names=["result"], source=source, header=_HEADER, ensure_row_contiguous=True)


def dot(a, b, dtype, tensor_scale=None, *, tile=2):
    if tile not in (2, 4):
        raise ValueError("FP4 tile must be 2 or 4")
    av, sa = a
    bv, sb = b
    nv = tensor_scale is not None
    group = 16 if nv else 32
    m, k = av.shape[0], av.shape[1] * 2
    n = bv.shape[0]
    if min(m, n, k) <= 0 or k % 32 or max(m*k, n*k, m*n) >= 2**31:
        raise ValueError("invalid FP4 matrix dimensions")
    for name, t, shape in (("A", av, (m, k//2)), ("B", bv, (n, k//2)),
                           ("sa", sa, (m, k//32)), ("sb", sb, (n, k//group))):
        check_array(name, t, shape, mx.uint8)
    inputs = [mx.view(av, mx.uint32), sa, mx.view(bv, mx.uint32), sb]
    if nv:
        check_array("tscale", tensor_scale, (), mx.float32)
        inputs.append(tensor_scale.reshape(1))
    return dot_kernel(nv, tile)(
        inputs=inputs, template=[("M", m), ("N", n), ("K", k), ("GROUP", group), ("T", dtype)],
        grid=((n + tile - 1)//tile, (m + tile - 1)//tile, 1), threadgroup=(8, 8, 1),
        output_shapes=[(m, n)], output_dtypes=[dtype], stream=mx.gpu)[0]
