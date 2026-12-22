"""Shared training graph. QMM reads the same immutable bytes in both directions."""
import mlx.core as mx


def check_backend(backend):
    if backend not in ("reference", "packed", "metal", "metal_fused"):
        raise ValueError("backend must be reference, packed, metal or metal_fused")
    if backend.startswith("metal") and not mx.metal.is_available():
        raise RuntimeError("backend='metal' requires Apple Metal")


def linear(layer, x, token, packed, scales, tensor_scale=None, dense=None):
    """The optional dense path is used only by the LG6 reference."""
    shape = x.shape
    if shape[-1] != layer.in_features:
        raise ValueError("wrong input width")
    dtype = mx.bfloat16 if x.dtype == mx.bfloat16 else mx.float32
    # Preserve the exact pre-update views even if a caller writes array slices.
    if scales is not None:
        scales = scales.reshape(scales.shape)
    if tensor_scale is not None:
        tensor_scale = tensor_scale.reshape(())
    if dense is not None:
        dense = dense.astype(dtype)
    else:
        words = mx.view(packed, mx.uint32)
        nv = tensor_scale is not None

    def product(a, transpose):
        a = a.astype(dtype)
        if dense is not None:
            return a @ (dense.T if transpose else dense)
        if nv:
            # Apply tensor scale before accumulation: an unscaled NVFP4
            # product can overflow even when the true dot product is finite.
            a = (a.astype(mx.float32) * tensor_scale).astype(dtype)
        return mx.quantized_matmul(a, words, scales,
                                transpose=transpose, group_size=16 if nv else 32,
                                bits=4, mode="nvfp4" if nv else "mxfp4")

    flat = x.reshape(-1, shape[-1])
    if not layer.training:
        return product(flat, True).reshape(*shape[:-1], layer.out_features)
    if layer._pending:
        raise RuntimeError("exactly one forward per backward is required")
    if token is None:
        token = layer.tap
    before = layer._snapshot()

    @mx.custom_function
    def forward(a, t):
        return product(a, True)

    @forward.vjp
    def backward(primals, dy, output):
        a, t = primals
        try:
            layer._pending = False
            layer._restore_snapshot(before)
            dx = product(dy, False).astype(a.dtype)
            # Keep BF16 dW in BF16 through the boundary into Metal.
            gy, acts = dy.astype(dtype), a.astype(dtype)
            if layer.backend == "metal_fused" and 0 < a.shape[0] <= 64 and a.shape[1] <= 4096:
                layer._metal_step(None, factors=(gy, acts))
            else:
                layer.apply_update_(gy.T @ acts)
            return dx, mx.zeros_like(t)
        finally:
            layer._pending = False

    out = forward(flat, token)
    layer._pending = True
    return out.reshape(*shape[:-1], layer.out_features)
