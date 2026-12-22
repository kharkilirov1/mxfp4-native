"""CPU or real Apple Metal regression for the short-query MLX 0.33 VJP."""
import mlx.core as mx
import numpy as np
import pytest

from examples.decoder_mlx import Decoder, causal_attention
from examples.fast_decoder import FastDecoder


@pytest.fixture(autouse=True)
def use_available_device():
    old = mx.default_device()
    mx.set_default_device(mx.gpu if mx.metal.is_available() else mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(old)


def host(x):
    return np.asarray(x.astype(mx.float32)).astype(np.float64)


@pytest.mark.parametrize("n", [1,2,3,4,5,6,7,8])
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16], ids=["fp32", "bf16"])
def test_short_forward_and_analytic_gradients(n, dtype):
    rng = np.random.default_rng(707+n)
    q, k, v, dy = [mx.array(rng.standard_normal((2, 3, n, 64)), dtype=dtype)
                   for _ in range(4)]
    (y,), grads = mx.vjp(causal_attention, [q,k,v], [dy])
    mx.eval(y, grads)
    q, k, v, dy = map(host, (q,k,v,dy))
    scores = q @ k.swapaxes(-1,-2) / np.sqrt(64.)
    scores = np.where(np.tri(n, dtype=bool), scores, -np.inf)
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    dp = dy @ v.swapaxes(-1,-2)
    ds = p * (dp - (p*dp).sum(axis=-1,keepdims=True))
    expected = (p @ v, ds @ k / 8., ds.swapaxes(-1,-2) @ q / 8., p.swapaxes(-1,-2) @ dy)
    for got, ref in zip([y,*grads], expected, strict=True):
        assert got.dtype == dtype
        np.testing.assert_allclose(host(got), ref, atol=1e-5,
                                   rtol=.004 if dtype == mx.bfloat16 else 1e-5)
    if n == 1:
        np.testing.assert_array_equal(host(y),v)
        np.testing.assert_array_equal(host(grads[2]),dy)


@pytest.mark.parametrize("n", [9,128])
def test_longer_queries_keep_native_sdpa(n, monkeypatch):
    fn = mx.fast.scaled_dot_product_attention
    seen = []
    def spy(*args, **kw):
        seen.append(kw)
        return fn(*args, **kw)
    monkeypatch.setattr(mx.fast,"scaled_dot_product_attention",spy)
    q,k,v,g = [mx.random.normal((1,2,n,64)).astype(mx.bfloat16) for _ in range(4)]
    (out,), grads = mx.vjp(causal_attention,[q,k,v],[g])
    assert seen == [dict(scale=.125, mask="causal")]
    assert len(grads)==3 and all(bool(mx.all(mx.isfinite(x))) for x in (out,*grads))


@pytest.mark.parametrize("n",[1,2,4,8,9])
@pytest.mark.parametrize("mode", ["baseline","grouped","fused"])
def test_actual_moe_training_step(n,mode):
    cfg = dict(profile="tiny",arch="moe",backend="metal" if mx.metal.is_available() else "packed",
               seed=7,lr=.00015,adam_lr=.0006)
    m = Decoder(cfg) if mode=="baseline" else FastDecoder(cfg)
    if mode != "baseline":
        m.prepare(mode)
    b = mx.array([[37,105] + list(range(1,n))])
    key = m.layers["b0.qkv"].sr_key
    router = m.p["b1.router"]
    assert np.isfinite(m.train_batch(b,1))
    assert not mx.array_equal(key,m.layers["b0.qkv"].sr_key)
    assert not mx.array_equal(router,m.p["b1.router"])
    assert sum(m.routes["b1."]) == n
    assert np.isfinite(m.validate([b]))
    m.check_finite()
