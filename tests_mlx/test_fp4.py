"""Independent NumPy checks and real Metal gates for the FP4 x FP4 path."""
import numpy as np
import mlx.core as mx
import pytest

from mx6_mlx import fp4_metal
from mx6_mlx.fp4 import LAYERS, Oracle
from mx6_mlx import pack

BACKENDS = ["fp4_cpu", pytest.param("metal_fp4", marks=pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal"))]
MAG = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], np.float32)


def quant(x):
    # Independent nearest (first minimum), exact power-of-two scale per 32.
    x = np.asarray(x.astype(mx.float32) if isinstance(x, mx.array) else x, dtype=np.float32)
    p = np.pad(x, ((0, 0), (0, -x.shape[1] % 32))).reshape(x.shape[0], -1, 32)
    peak = np.maximum(np.max(abs(p), axis=-1, keepdims=True), 1e-30)
    scale = np.exp2(np.ceil(np.log2(peak.astype(np.float64) / 6))).astype(np.float32)
    idx = np.argmin(abs(abs(p[..., None]) / scale[..., None] - MAG), axis=-1)
    return (np.sign(p) * MAG[idx] * scale).reshape(x.shape[0], -1)[:, :x.shape[1]]


def signed_h32(x):
    # Independent dense Sylvester matrix, with zero padding BEFORE rotation.
    h = np.ones((1, 1))
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    signs = np.array([(-1.) ** ((0x6C8E9CF5 >> i) & 1) for i in range(32)])
    p = np.pad(x, ((0, 0), (0, -x.shape[1] % 32)))
    return ((p.reshape(-1, 32) * signs) @ h / np.sqrt(32.)).reshape(p.shape)


def host(t):
    return np.asarray(t.astype(mx.float32))


def check(actual, expected, bf16=False):
    if bf16:
        expected = host(mx.array(expected).astype(mx.bfloat16))
    np.testing.assert_allclose(host(actual), expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_products_and_rails(backend):
    ops = Oracle if backend == "fp4_cpu" else fp4_metal
    # All 256 signed pairs, with both signed zeros and +/-4608 rails.
    codes = mx.repeat(mx.arange(16, dtype=mx.uint8)[:, None], 32, axis=1)
    w = pack.pack_nibbles(codes)
    s = mx.full((16, 1), 127, mx.uint8)
    out = ops.dot((w, s), (w, s), mx.float32)
    twice = np.r_[2 * MAG, -2 * MAG].astype(np.int16)
    expected = (np.outer(twice, twice) * 32) / 4
    assert np.array_equal(host(out), expected)
    assert np.max(np.abs(expected)) == 1152


@pytest.mark.parametrize("backend", BACKENDS)
def test_scale_ties_and_tails(backend):
    ops = Oracle if backend == "fp4_cpu" else fp4_metal
    x = np.zeros((5, 291), np.float32)
    x[0, :8] = [.25, -.75, 1.25, -1.75, 2.5, -3.5, 5., 6.]
    x[1, 0] = np.nextafter(np.float32(6), np.float32(7))
    x[2, 290] = -1e-23
    x[3, ::3] = 2**-12
    for a, transpose in [(x, False), (x.T.copy(), True)]:
        c, s = ops.encode(mx.array(a), transpose=transpose)
        decoded = pack.dequantize(pack.unpack_nibbles(c, (5, 320)), s)
        assert np.array_equal(host(decoded)[:, :291], quant(x))
        assert np.all(host(decoded)[:, 291:] == 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", list(LAYERS))
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("policy", ["strict", "hadamard"])
def test_three_products_and_update(backend, kind, dtype, policy, monkeypatch):
    mx.random.seed(18)
    cls = LAYERS[kind]
    layer = cls(96, 35, backend=backend, sr_seed=9, backward=policy,
                tile=4 if policy == "hadamard" else 2)
    ref = cls(96, 35, backend="fp4_cpu", sr_seed=0)
    ref.load_state_dict(layer.state_dict())
    w = host(ref.weight())
    x = mx.random.normal((3, 13, 96)).astype(dtype)
    dy = mx.random.normal((39, 35)).astype(dtype)
    xf = host(x).reshape(39, 96)
    yf = host(dy)
    expected_y = quant(xf) @ w.T
    g, wt = yf, w.T
    if policy == "hadamard":
        g, wt = signed_h32(g), signed_h32(wt)
        np.testing.assert_allclose(g @ wt.T, yf.astype(np.float64) @ w, atol=1e-12)
    expected_dx = quant(g) @ quant(wt).T
    expected_dw = quant(yf.T) @ quant(xf.T).T
    recorded = []
    update = cls.apply_update_
    def capture(self, grad):
        recorded.append(grad)
        return update(self, grad)
    monkeypatch.setattr(cls, "apply_update_", capture)
    monkeypatch.setattr(mx, "quantized_matmul", lambda *a, **k: pytest.fail("weight-only QMM"))
    monkeypatch.setattr(cls, "weight", lambda self: pytest.fail("dense readout"))
    if backend == "metal_fp4":
        monkeypatch.setattr(pack, "dequantize", lambda *a: pytest.fail("dense weight"))
    check(layer.eval()(x).reshape(39, 35), expected_y, dtype == mx.bfloat16)
    layer.train()
    loss, (dx, _) = mx.value_and_grad(
        lambda a, t: mx.sum(layer(a, t).reshape(39, 35).astype(mx.float32) * dy.astype(mx.float32)),
        argnums=(0, 1))(x, layer.tap)
    mx.eval(loss, dx, layer.parameters())
    assert mx.isfinite(loss) and not layer._pending
    check(dx.reshape(39, 96), expected_dx, dtype == mx.bfloat16)
    assert len(recorded) == 1 and recorded[0].dtype == dtype
    check(recorded[0], expected_dw, dtype == mx.bfloat16)
    update(ref, mx.array(expected_dw).astype(dtype))
    for key, val in ref.state_dict().items():
        if key == "v_rms":
            assert mx.allclose(layer.v_rms, val, atol=2e-6, rtol=2e-5)
        else:
            assert mx.array_equal(layer.state_dict()[key], val), key


def test_no_silent_fallback():
    if not mx.metal.is_available():
        with pytest.raises(RuntimeError):
            LAYERS["compact"](32, 4, backend="metal_fp4")


@pytest.mark.parametrize("kind", list(LAYERS))
def test_interop_and_no_implicit_provider(kind):
    from mlx.utils import tree_flatten
    from mx6_mlx import MX6Linear, MX6BlockLinear, LG6Linear
    original = {"compact": MX6Linear, "block": MX6BlockLinear, "lg6": LG6Linear}[kind]
    opts = {"integrator": 3, "compact_state": True} if kind == "compact" else {}
    old = original(64, 8, backend="packed", sr_seed=3, **opts)
    new = LAYERS[kind](64, 8, backend="fp4_cpu", sr_seed=4)
    new.load_weights(tree_flatten(old.parameters()))
    assert mx.array_equal(new.weight(), old.weight())
    new.apply_update_(mx.ones((8, 64)))
    old.load_state_dict(new.state_dict())
    assert mx.array_equal(new.weight(), old.weight())
    assert all(mx.array_equal(a, old.state_dict()[k]) for k, a in new.state_dict().items())
    with pytest.raises(ValueError, match="Unsupported FP4"):
        LAYERS[kind](64, 8, backend="unavailable")


@pytest.mark.parametrize("backend", BACKENDS)
def test_scale_product_no_premature_overflow(backend):
    ops = Oracle if backend == "fp4_cpu" else fp4_metal
    x = mx.array([[4., 0., .5] + [0.]*29]) * float(2**66)
    y = mx.array([[0., 4., .5] + [0.]*29]) * float(2**62)
    for tile in (2, 4):
        a, b = ops.encode(x), ops.encode(y)
        assert a[1].item() == 193 and b[1].item() == 189
        val = ops.dot(a, b, mx.float32, tile=tile)
        assert val.item() == float(2**126)


@pytest.mark.parametrize("kind", list(LAYERS))
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32], ids=["bf16", "fp32"])
def test_mixed_retains_small_dy(kind, backend, dtype, monkeypatch):
    mx.random.seed(22)
    cls = LAYERS[kind]
    strict = cls(64, 35, backend=backend, sr_seed=5)
    mixed = cls(64, 35, backend=backend, sr_seed=9, backward="mixed", tile=4)
    mixed.load_state_dict(strict.state_dict())
    x = mx.random.normal((19, 64)).astype(dtype)
    dy = mx.full((19, 35), 1./4096, dtype=dtype)
    dy[:, 0] = -1.
    assert mx.array_equal(strict.eval()(x), mixed.eval()(x))
    weight = mixed.weight().astype(dtype)
    assert mx.allclose(mixed.common_readout(x).astype(mx.float32), (x @ weight.T).astype(mx.float32),
                       rtol=.03 if dtype == mx.bfloat16 else 2e-5,
                       atol=.02 if dtype == mx.bfloat16 else 2e-5)
    captured = []
    actual = cls.apply_update_
    def capture(self, g):
        captured.append(g)
        actual(self, g)
    monkeypatch.setattr(cls, "apply_update_", capture)
    mixed.train()
    _, (dx, _) = mx.value_and_grad(lambda a,t: mx.sum(mixed(a,t)*dy),
                                   argnums=(0,1))(x, mixed.tap)
    assert len(captured) == 1 and captured[0].dtype == dtype
    assert mx.array_equal(captured[0], dy.T @ x)
    assert mx.any(captured[0][1:] != 0)
    assert mx.allclose(dx.astype(mx.float32), (dy @ weight).astype(mx.float32),
                       atol=.002 if dtype == mx.bfloat16 else 2e-5, rtol=.03 if dtype == mx.bfloat16 else 2e-5)


@pytest.mark.parametrize("nv", [False, True])
@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_metal_fp4_tiles_match_on_tails(nv):
    mx.random.seed(91)
    for m, n in ((1, 1), (3, 7), (17, 35), (32, 64)):
        a = fp4_metal.encode(mx.random.normal((m, 96)))
        if nv:
            v, s, ts = LAYERS["lg6"](96, n)._readout()
            b = (v, s)
        else:
            b = fp4_metal.encode(mx.random.normal((n, 96)))
            ts = None
        for dt in (mx.float32, mx.bfloat16):
            u = fp4_metal.dot(a, b, dt, ts, tile=2)
            v = fp4_metal.dot(a, b, dt, ts, tile=4)
            assert mx.array_equal(u, v)
