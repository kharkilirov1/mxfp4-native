"""Compact-only, opt-in Metal kernels for the decoder. No state-format changes."""
from functools import lru_cache
import mlx.core as mx

from . import metal
from .state import check_array


# One SIMD group does a stable four-bin counting sort. No capacity limit,
# padding or token drops. The inverse permutation is free at scatter time.
_ROUTE = r"""
    uint lane = thread_position_in_grid.x;
    uint prefix[4] = {0, 0, 0, 0};
    for (uint t = lane; t < TOKENS; t += 32u) prefix[ids[t]]++;
    uint cursor[4];
    uint base = 0;
    for (uint e = 0; e < 4u; ++e) {
        cursor[e] = base;
        if (lane == 0u) offsets[e] = base;
        base += simd_sum(prefix[e]);
    }
    if (lane == 0u) offsets[4] = base;
    for (uint b = 0; b < TOKENS; b += 32u) {
        uint t = b + lane;
        uint key = t < TOKENS ? ids[t] : 4u;
        for (uint e = 0; e < 4u; ++e) {
            uint hit = uint(key == e);
            uint pos = cursor[e] + simd_prefix_exclusive_sum(hit);
            cursor[e] += simd_sum(hit);
            if (hit) {
                order[pos] = t;
                inverse[t] = pos;
                sorted_ids[pos] = e;
            }
        }
    }
"""


@lru_cache(None)
def route_kernel():
    return mx.fast.metal_kernel(name="mx6_route4", input_names=["ids"],
        output_names=["order", "inverse", "sorted_ids", "offsets"], source=_ROUTE)


def route(ids, gpu):
    n = ids.size
    if ids.shape != (n,) or not 0 < n <= 2048 or ids.dtype != mx.uint32:
        raise ValueError("expected 1..2048 top-1 indices (uint32)")
    if gpu:
        return route_kernel()(inputs=[ids], template=[("TOKENS", n)], grid=(32, 1, 1),
            threadgroup=(32, 1, 1), output_shapes=[(n,), (n,), (n,), (5,)],
            output_dtypes=[mx.uint32]*4, stream=mx.gpu)
    order = mx.argsort(ids)
    counts = mx.sum(ids[:, None] == mx.arange(4)[None, :], axis=0).astype(mx.uint32)
    starts = mx.concatenate([mx.zeros((1,), mx.uint32), mx.cumsum(counts)])
    return order, mx.argsort(order), ids[order], starts


def segmented_dw(dy, x, offsets):
    # Intervals refer to the already sorted activations. No [E,T,D] copies.
    segments = mx.stack([offsets[:-1], offsets[1:]], axis=1)
    return mx.segmented_mm(dy.T, x, segments)


# Keep the normative Threefry rounds from metal.py. Two rows separated by
# ROWS/2 use the two words of exactly the same counter in the old stream.
def pair_header():
    begin = metal._HEADER.index("    uint keys[3]")
    end = metal._HEADER.index("    float u =")
    return """
inline float2 mx6_both(uint k0, uint k1, uint counter, uint split_at) {
    uint x = counter + k0;
    uint y = counter + split_at + k1;
""" + metal._HEADER[begin:end] + """
    return min(float2(float(x),float(y)) * 0x1p-32f, float2(0x1.fffffep-1f));
}
""" + metal._HEADER[metal._HEADER.index("inline float mx6_gap"):]


_PAIR = r"""
    uint tid = thread_position_in_grid.x;
    uint pair = thread_position_in_grid.y;
    uint expert = thread_position_in_grid.z;
    uint lane = tid & 31u;
    uint r = expert * ROWS + pair;
    uint split = (ROWS / 2u) * COLS;
    uint base = r * COLS;
    uint start = offsets[expert], stop = offsets[expert+1u];
    if (start == stop) {
        // No EMA decay and no accumulator drift for idle experts.
        for (uint i = tid; i < COLS/4; i += WIDTH) {
            uint p = base/4u + i;
            for (uint j = 0; j < 2; ++j, p += split/4u) {
                acc_out[p] = acc[p];
                codes_out[2u*p] = codes[2u*p];
                codes_out[2u*p+1u] = codes[2u*p+1u];
            }
        }
        if (tid == 0u) {
            rms_out[r] = prev[r];
            rms_out[r + ROWS/2] = prev[r + ROWS/2];
        }
        return;
    }
    D g0[(COLS+WIDTH-1)/WIDTH], g1[(COLS+WIDTH-1)/WIDTH];
    float2 total = float2(0.f);
    uint slot = 0;
    for (uint c = tid; c < COLS; c += WIDTH) {
        READ_GRAD
        g0[slot] = D(v.x);
        g1[slot] = D(v.y);
        float2 q = float2(float(g0[slot]), float(g1[slot]));
        total += q * q;
        ++slot;
    }
    threadgroup float2 sums[32];
    float2 sub = simd_sum(total);
    if (lane == 0u) sums[tid/32u] = sub;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 part = lane < WIDTH/32 ? sums[lane] : float2(0.f);
    float2 vr = float2(prev[r], prev[r+ROWS/2]) * hp[0] +
                (simd_sum(part) / float(COLS)) * hp[1];
    if (tid == 0u) { rms_out[r] = vr.x; rms_out[r+ROWS/2] = vr.y; }
    float2 denom = max(sqrt(vr), float2(hp[2]));
    slot = 0;
    for (uint c = tid; c < COLS; c += WIDTH) {
        float2 u = mx6_both(seeds[2u*expert], seeds[2u*expert+1u], pair*COLS+c, split);
        float2 direction = -hp[3] * (float2(float(g0[slot]), float(g1[slot])) / denom);
        ++slot;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            uint i = base + c + j*split;
            uint code = (uint(codes[i/2u]) >> (4u*(i&1u))) & 15u;
            int idx = int(code & 7u) * (code >= 8u ? -1 : 1);
            uint sb = uint(scales[i/32u]);
            float s = as_type<float>(sb == 0u ? 0x00400000u : sb << 23);
            float ticks = direction[j] / (mx6_gap(code) * s) * 2.f;
            int a = int((uint(acc[i/4u]) >> (2u*(i&3u))) & 3u) - 2;
            float cc = mx6_sr(float(a) + ticks, u[j]);
            int carry = int(clamp(cc / 2.f, -16.f, 16.f));
            int moved = idx + carry;
            int next = clamp(moved, -7, 7);
            int rem = moved == next ? int(cc) - carry*2 : (cc < 0.f ? -1 : 1);
            uint p = uint(rem + 2);
            p |= simd_shuffle_xor(p, 1) << 2;
            p |= simd_shuffle_xor(p, 2) << 4;
            if ((lane & 3u) == 0u) acc_out[i/4u] = uchar(p);
            uint outpair = mx6_pair(mx6_code(next));
            if ((lane & 1u) == 0u) codes_out[i/2u] = uchar(outpair);
        }
    }
"""
_GEMM = "float2 v = float2(float(grad[base+c]), float(grad[base+c+split]));"
_FUSED = r"""
    float2 v = float2(0.f);
    for (uint t = start; t < stop; ++t) {
        uint p = t*ROWS + pair;
        float2 z = float2(float(dy[p]), float(dy[p+ROWS/2u]));
        v += z * float(acts[t*COLS+c]);
    }
"""


@lru_cache(None)
def pair_kernel(fused):
    return mx.fast.metal_kernel(name="mx6_row_pair_" + ("dot" if fused else "gemm"),
        input_names=(["dy", "acts"] if fused else ["grad"]) +
            ["offsets", "prev", "hp", "seeds", "codes", "scales", "acc"],
        output_names=["codes_out", "acc_out", "rms_out"], header=pair_header(),
        source=_PAIR.replace("READ_GRAD", _FUSED if fused else _GEMM))


def update(panel, offsets, dy, x, fused):
    """One launch for a dense projection or four independently keyed experts."""
    codes, scales, acc, rms, keys, hp = panel
    experts, rows, halves = codes.shape
    cols = 2*halves
    n = x.shape[0]
    if (experts not in (1, 4) or not 0 < n <= 2048 or x.dtype not in (mx.float32, mx.bfloat16)
            or not 0 < cols <= 10240 or cols % 32 or not rows or rows % 16
            or experts*rows*cols >= 2**31):
        raise ValueError("invalid compact panel")
    check_array("acts", x, (n, cols), x.dtype)
    check_array("dy", dy, (n, rows), x.dtype)
    check_array("offsets", offsets, (experts+1,), mx.uint32)
    check_array("hp", hp, (4,), mx.float32)
    check_array("codes", codes, (experts, rows, cols//2), mx.uint8)
    check_array("scales", scales, (experts, rows, cols//32), mx.uint8)
    check_array("acc", acc, (experts, rows, cols//4), mx.uint8)
    check_array("rms", rms, (experts, rows, 1), mx.float32)
    check_array("keys", keys, (experts, 2), mx.uint32)
    if fused:
        args = [dy, x]
    else:
        args = [dy.T @ x if experts == 1 else segmented_dw(dy, x, offsets)]
    split = (mx.random.split(keys[0], 2)[None] if experts == 1 else
             mx.vmap(lambda key: mx.random.split(key, 2))(keys))
    next_keys = split[:, 0]
    if experts > 1:
        next_keys = mx.where((offsets[1:] > offsets[:-1])[:, None], next_keys, keys)
    # All supported
    # decoder widths are multiples of 32, including the last loop iteration.
    width = min(256, cols)
    out = pair_kernel(fused)(
        inputs=[*args, offsets, rms, hp, split[:, 1], codes, scales, acc],
        template=[("COLS", cols), ("ROWS", rows), ("WIDTH", width), ("D", x.dtype)],
        grid=(width, rows//2, experts), threadgroup=(width, 1, 1),
        output_shapes=[codes.shape, acc.shape, rms.shape],
        output_dtypes=[mx.uint8, mx.uint8, mx.float32], stream=mx.gpu)
    return out[0], scales, out[1], out[2], next_keys, hp
