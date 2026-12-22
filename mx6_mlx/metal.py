"""One threadgroup per row. One complete SIMD group per 32-column block."""
import math
from functools import lru_cache

from .state import check_array

import mlx.core as mx


_HEADER = r"""
// Threefry2x32-20. Match the contiguous MLX random.uniform counter
// ordering so a test can replay either stream with an explicit MLX key.
inline float mx6_random(uint k0, uint k1, uint pos, uint n) {
    uint split_at = (n + 1u) / 2u;
    uint counter = pos < split_at ? pos : pos - split_at;
    uint x = counter + k0;
    uint y = (counter + split_at < n ? counter + split_at : 0u) + k1;
    uint keys[3] = {k0, k1, k0 ^ k1 ^ 0x1bd11bdau};
    uint rot[8] = {13, 15, 26, 6, 17, 29, 16, 24};
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 20; ++r) {
        uint shift = rot[r & 7];
        x += y;
        y = ((y << shift) | (y >> (32u - shift))) ^ x;
        if ((r & 3u) == 3u) {
            uint j = (r + 1u) / 4u;
            x += keys[j % 3u];
            y += keys[(j + 1u) % 3u] + j;
        }
    }
    float u = float(pos < split_at ? x : y) * 0x1p-32f;
    return min(u, 0x1.fffffep-1f);
}
inline float mx6_gap(uint code) {
    // min(adjacent gaps), including 0.5 at the magnitude 2 boundary.
    uint mag = code & 7u;
    return mag <= 4u ? 0.5f : (mag <= 6u ? 1.f : 2.f);
}
inline uint mx6_code(int idx) {
    return uint(abs(idx)) | (idx < 0 ? 8u : 0u);
}
inline uint mx6_pair(uint v) {
    return v | (simd_shuffle_xor(v, 1) << 4);
}
inline float mx6_sr(float x, float u) {
    float f = floor(x);
    return f + float(u < x - f);
}
"""

_LG_HEADER = r"""
inline float lg6_ema(uint byteval, uint i, ushort sb, float gradval, float mu, float alpha) {
    int q = int((byteval >> ((i & 1u) * 4u)) & 15u) - 8;
    return float(q) * as_type<float>(uint(sb) << 16) * mu + gradval * alpha;
}
inline float lg6_value(int d) {
    float a = float(abs(d));
    float w = a < 16.f ? a / 8.f : (a < 24.f ? a / 4.f - 2.f : a / 2.f - 8.f);
    return d < 0 ? -w : w;
}
inline float lg6_coord(float w) {
    float a = abs(w);
    float u = a < 2.f ? a * 8.f : (a < 4.f ? a * 4.f + 8.f : a * 2.f + 16.f);
    return w < 0.f ? 28.f - u : 28.f + u;
}
"""

_RMS = r"""
uint tid = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint lane = tid & 31u;
uint base = row * COLS;
float total = 0.f;
for (uint i = base + tid; i < base + COLS; i += WIDTH) {
    float val = DIRECTION;
    total += val * val;
}
threadgroup float sums[32];
float sub = simd_sum(total);
if (lane == 0) sums[tid / 32] = sub;
threadgroup_barrier(mem_flags::mem_threadgroup);
float part = lane < WIDTH / 32 ? sums[lane] : 0.f;
float vr = prev[row] * hp[0] + (simd_sum(part) / float(COLS)) * hp[1];
if (tid == 0) rms_out[row] = vr;
float denom = max(sqrt(vr), hp[2]);
float lr = hp[3];
for (uint i = base + tid; i < base + COLS; i += WIDTH) {
    float g = DIRECTION;
    uint b = i / 32;
"""

_READ = r"""
    uint c = (uint(codes[i / 2]) >> (4 * (i & 1))) & 15u;
    int idx = int(c & 7u) * (c >= 8u ? -1 : 1);
    uint sb = scales[b];
"""

_COMPACT = _READ + r"""
    float s = as_type<float>(sb << 23);
    if (sb == 0) s = as_type<float>(0x00400000u);
    float change = -lr * (g / denom);
    if (hp[4] != 0.f) change *= s;
    float ticks = change / (mx6_gap(c) * s) * 2.f;
    int a = int((uint(acc[i / 4]) >> (2 * (i & 3))) & 3u) - 2;
    if (hp[5] > 0.f) a = int(float(a) * hp[5]);
    if (hp[6] != 0.f && ticks * float(a) < 0.f) ticks = 0.f;
    float cc = mx6_sr(float(a) + ticks, mx6_random(seeds[0], seeds[1], i, COUNT));
    int carry = int(clamp(cc / 2.f, -16.f, 16.f));
    int moved = idx + carry;
    int next = clamp(moved, -7, 7);
    int rem = moved == next ? int(cc) - carry * 2 : (cc < 0.f ? -1 : 1);
    uint p = uint(rem + 2);
    p |= simd_shuffle_xor(p, 1) << 2;
    p |= simd_shuffle_xor(p, 2) << 4;
    if ((lane & 3u) == 0) acc_out[i / 4] = uchar(p);
    uint pairval = mx6_pair(mx6_code(next));
    if ((lane & 1u) == 0) codes_out[i / 2] = uchar(pairval);
}
"""

_BLOCK = _READ + r"""
    float s = as_type<float>(((sb >> 3) + 112u) << 23);
    float ticks = (-lr * (g / denom)) / (mx6_gap(c) * s) * hp[4];
    int count = int((sb & 7u) * 256u + uint(low[b]));
    float sr = mx6_sr(simd_sum(abs(ticks)) / 32.f, mx6_random(seeds[0], seeds[1], b, COUNT));
    float limit = 16.f * hp[4];
    if (sr >= limit) sr = limit + fmod(sr, hp[4]);
    count += int(sr);
    int carry = count / int(hp[4]);
    int rem = count - carry * int(hp[4]);
    if (lane == 0) {
        scales_out[b] = uchar((sb & 248u) | uint(rem >> 8));
        low_out[b] = uchar(rem & 255);
    }
    int next = clamp(idx + int(sign(ticks)) * carry, -7, 7);
    uint pairval = mx6_pair(mx6_code(next));
    if ((lane & 1u) == 0) codes_out[i / 2] = uchar(pairval);
}
"""

_LG = r"""
    // RNE to BF16 via bits, including on machines without native bfloat.
    float peak = simd_max(abs(g));
    uint raw = as_type<uint>(peak > 0.f ? peak / 7.f * 1.0078125f : 1.f);
    uint bits = (raw + 0x7fffu + ((raw >> 16) & 1u)) >> 16;
    if (lane == 0) ms_out[b] = ushort(bits);
    float z = g / as_type<float>(bits << 16);
    uint q = uint(clamp(floor(z + mx6_random(seeds[2], seeds[3], i, COUNT)), -7.f, 7.f) + 8.f);
    uint mq = mx6_pair(q);
    if ((lane & 1u) == 0) mom_out[i / 2] = uchar(mq);

    uint sb = scales[i / 16] & 127u;
    uint e = sb >> 3;
    float m = float(sb & 7u);
    float s = (e == 0 ? m / 512.f : (8.f + m) / 8.f * as_type<float>((e + 120u) << 23)) * ts[0];
    float w = lg6_value(int(indices[i]) - 28);
    float delta = -lr * (g / denom + hp[6] * w) / s;
    delta = isnan(delta) ? 0.f : clamp(delta, -16.f, 16.f);
    // U(G[i]) == i exactly for m=4.
    float u = clamp(lg6_coord(w + delta), 0.f, 56.f);
    int next = int(mx6_sr(u, mx6_random(seeds[0], seeds[1], i, COUNT)));
    idx_out[i] = uchar(next);
    int rung = (abs(next - 28) + 2) / 4;
    uint deployed = mx6_pair(mx6_code(next < 28 ? -rung : rung));
    if ((lane & 1u) == 0) codes_out[i / 2] = uchar(deployed);
}
"""

_LAYOUT = {
    "compact": ("codes scales acc", "codes_out acc_out", _COMPACT),
    "block": ("codes scales low", "codes_out scales_out low_out", _BLOCK),
    "lg6": ("indices scales ts mom ms", "idx_out mom_out ms_out codes_out", _LG),
}


@lru_cache(None)
def kernel(kind, fused=False, cache=True):
    inputs, outputs, body = _LAYOUT[kind]
    direction = "float(grad[i])"
    header = _HEADER
    if kind == "lg6":
        header += _LG_HEADER
        direction = "lg6_ema(mom[i / 2], i, ms[i / 32], float(grad[i]), hp[4], hp[5])"
    source = _RMS
    arguments = "grad"
    if fused:
        arguments = "dy acts"
        source = source.replace("float val = DIRECTION;", """
            float dotval = 0.f;
            for (uint j = 0; j < TOKENS; ++j) {
                dotval += float(dy[j * ROWS + row]) * float(acts[j * COLS + (i - base)]);
            }
            float val = DIRECTION;
        """)
        direction = direction.replace("float(grad[i])", "float(DW(dotval))")
    if cache:
        # At most 16 floats/thread. Wider layers reread the GEMM result.
        source = source.replace("float total = 0.f;", """
            float saved[(COLS + WIDTH - 1) / WIDTH];
            uint slot = 0;
            float total = 0.f;
        """).replace("total += val * val;", "saved[slot++] = val; total += val * val;")
        source = source.replace("float lr = hp[3];", "float lr = hp[3]; slot = 0;")
        source = source.replace("float g = DIRECTION;", "float g = saved[slot++];")
    suffix = "_dot" if fused else ("_cache" if cache else "_stream")
    return mx.fast.metal_kernel(
        name="mx6_update_" + kind + suffix,
        input_names=(arguments + " prev hp seeds " + inputs).split(),
        output_names=(outputs + " rms_out").split(),
        header=header, source=source.replace("DIRECTION", direction) + body,
        ensure_row_contiguous=True)


def _seeds(kind):
    return mx.random.randint(0, 1 << 24, (4 if kind == "lg6" else 2,), dtype=mx.uint32)


def step(layer, grad, kind, *, factors=None):
    rows, cols = layer.out_features, layer.in_features
    if not (0 < cols and cols % 32 == 0 and rows > 0 and rows * cols < 2**31
            and math.isfinite(layer.lr) and layer.lr >= 0 and 0 <= layer.rms_beta < 1
            and math.isfinite(layer.rms_eps) and layer.rms_eps > 0):
        raise ValueError("invalid layer shape or update parameters")
    width = min(256, cols)
    beta = layer.rms_beta
    hp = [beta, 1. - beta, layer.rms_eps, layer.lr]
    blocks = (rows, cols // 32)
    pairs = (rows, cols // 2)
    count = rows * cols // (32 if kind == "block" else 1)
    template = [("COLS", cols), ("WIDTH", width), ("COUNT", count)]
    if factors is None:
        layer._check_grad(grad)
        operands = [grad]
    else:
        dy, x = factors
        n = x.shape[0]
        if not (1 <= n <= 64 and cols <= 4096 and x.shape == (n, cols)
                and dy.shape == (n, rows) and dy.dtype == x.dtype
                and x.dtype in (mx.float32, mx.bfloat16)):
            raise ValueError("invalid fused dW inputs")
        template.extend([("TOKENS", n), ("ROWS", rows), ("DW", x.dtype)])
        operands = [dy, x]
    # Validate the physical buffers even for calls outside the layer API.
    check_array("v_rms", layer.v_rms, (rows, 1), mx.float32)
    if kind == "compact":
        if not (layer.compact_state and layer.integrator == 3 and layer.second_moment == "row"
                and layer.lr_mode in ("abs", "scale") and 0 <= layer.integrator_decay <= 1):
            raise ValueError("invalid compact configuration")
        hp.extend([float(layer.lr_mode == "scale"), layer.integrator_decay, float(layer.cautious)])
        state = [layer._codes_packed, layer.scale, layer._acc_packed]
        shapes = [pairs, (rows, cols // 4)]
        types = [mx.uint8, mx.uint8]
        expected = [pairs, blocks, shapes[1]]
        expected_types = [mx.uint8] * 3
    elif kind == "block":
        if type(layer.C_block) is not int or not 1 <= layer.C_block <= 2048:
            raise ValueError("invalid C_block")
        hp.append(layer.C_block)
        state = [layer._codes, layer._scale_byte, layer._acc_low]
        shapes = [pairs, blocks, blocks]
        types = [mx.uint8] * 3
        expected, expected_types = shapes, types
    elif kind == "lg6":
        if not (0 < layer.mu < 1 and math.isfinite(layer.weight_decay) and layer.weight_decay >= 0):
            raise ValueError("invalid momentum or decay")
        hp.extend([layer.mu, 1. - layer.mu, layer.weight_decay])
        state = [layer["idx"], layer.scale, layer.tscale, layer.momentum, layer.mscale]
        shapes = [(rows, cols), pairs, blocks, pairs]
        types = [mx.uint8, mx.uint8, mx.uint16, mx.uint8]
        expected = [(rows, cols), (rows, cols // 16), (), pairs, blocks]
        expected_types = [mx.uint8, mx.uint8, mx.float32, mx.uint8, mx.bfloat16]
    else:
        raise ValueError("unknown update kind")
    for name, buf, shape, dtype in zip(_LAYOUT[kind][0].split(), state, expected, expected_types):
        check_array(name, buf, shape, dtype)
    if kind == "lg6":
        # MLX 0.33 generates a reference for rank 0, a pointer for rank 1.
        # Keep the checkpoint scalar and expose a one-element view for ts[0].
        state[2] = state[2].reshape(1)
        state[-1] = mx.view(state[-1], mx.uint16)
    if "sr_key" in layer:
        check_array("sr_key", layer.sr_key, (2,), mx.uint32)
        # Share one split operation with the portable path. Pass a flat
        # contiguous view of the remaining key(s), no concatenation.
        keys = mx.random.split(layer.sr_key, 3 if kind == "lg6" else 2)
        layer.sr_key = keys[0]
        seeds = keys[1:].reshape(-1)
    else:
        seeds = _seeds(kind)
    result = kernel(kind, factors is not None, cols <= 4096)(
        inputs=[*operands, layer.v_rms, mx.array(hp, mx.float32), seeds, *state],
        template=template, grid=(width, rows, 1), threadgroup=(width, 1, 1),
        output_shapes=[*shapes, (rows, 1)], output_dtypes=[*types, mx.float32],
        stream=mx.gpu)
    if kind == "lg6":
        return result[0], result[1], mx.view(result[2], mx.bfloat16), result[3], result[4]
    return result
