"""Packed/Metal vs dense MLX. Metal cases must run on an Apple GPU."""
import mlx.core as mx
import pytest

from mx6_mlx import LG6Linear, MX6BlockLinear, MX6Linear, pack
from mx6_mlx import metal
from mx6_mlx.lg6 import deploy

BACKENDS = ["packed", pytest.param("metal", marks=pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires Metal"))]
CASES = [(MX6Linear, dict(integrator=3, compact_state=True)),
         (MX6BlockLinear, dict(C_block=512)),
         (LG6Linear, dict(mu=.75, weight_decay=.03125))]


@pytest.fixture
def replay(monkeypatch):
    # Tests reseed before each update. Replay the same two default MLX
    # uniforms with explicit keys in the kernel, without storing matrices.
    def keys(kind):
        first, key = mx.random.split(mx.random.state[0])
        return mx.concatenate([key, mx.random.split(first)[1]]) if kind == "lg6" else key
    monkeypatch.setattr(metal, "_seeds", keys)


def compare(ref, layer):
    assert mx.allclose(layer.v_rms, ref.v_rms, rtol=2e-6, atol=1e-8)
    if isinstance(layer, LG6Linear):
        for key in ("idx", "mscale", "momentum", "scale", "tscale"):
            assert mx.array_equal(getattr(ref, key), getattr(layer, key)), key
        assert mx.array_equal(layer._deployed, pack.pack_nibbles(
            deploy(ref.idx)))
    else:
        assert mx.array_equal(layer.codes, ref.codes)
        if isinstance(layer, MX6Linear):
            assert mx.array_equal(layer.acc, ref.acc)
            assert mx.array_equal(layer.scale, ref.scale)
        else:
            assert mx.array_equal(layer.scale_byte, ref.scale_byte)
            assert mx.array_equal(layer.acc_low, ref.acc_low)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls,opts", CASES)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16], ids=["fp32", "bf16"])
def test_full_vjp(cls, opts, backend, monkeypatch, replay, dtype):
    mx.random.seed(42)
    ref = cls(96, 32, **opts)
    layer = cls(96, 32, backend=backend, **opts)
    layer.load_state_dict(ref.state_dict())
    x = mx.random.normal((2, 17, 96)).astype(dtype)
    dy = mx.random.normal((2, 17, 32)).astype(dtype)
    w = ref.weight().astype(dtype)
    y = x @ w.T
    layer.eval()
    monkeypatch.setattr(cls, "weight", lambda self: pytest.fail("dense read"))
    def close(a, b):
        assert a.dtype == b.dtype
        if dtype == mx.float32:
            assert mx.allclose(a, b, atol=2e-5, rtol=2e-5)
        else:
            af, bf = a.astype(mx.float32), b.astype(mx.float32)
            assert mx.linalg.norm(af - bf) < .015 * mx.linalg.norm(bf)

    close(layer(x), y)
    recorded = []
    original_update = cls.apply_update_

    def capture(self, dw):
        recorded.append(dw)
        original_update(self, dw)

    monkeypatch.setattr(cls, "apply_update_", capture)
    layer.train()
    mx.random.seed(15)
    loss, (dx, dt) = mx.value_and_grad(
        lambda a, t: mx.sum(layer(a, t).astype(mx.float32) * dy.astype(mx.float32)), argnums=(0, 1))(x, layer._token)
    mx.eval(loss, dx, dt, layer.state_dict())
    expected_loss = mx.sum(y.astype(mx.float32) * dy.astype(mx.float32))
    assert mx.allclose(loss, expected_loss, atol=.5 if dtype == mx.bfloat16 else 2e-4, rtol=2e-5)
    close(dx, dy @ w)
    expected_dw = dy.reshape(-1, 32).T @ x.reshape(-1, 96)
    assert len(recorded) == 1
    assert recorded[0].dtype == dtype
    assert mx.array_equal(recorded[0], expected_dw)
    assert mx.all(dt == 0)
    mx.random.seed(15)
    ref.apply_update_(expected_dw)
    compare(ref, layer)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls,opts", CASES + [
    (MX6Linear, dict(integrator=3, compact_state=True, cautious=True, lr_mode="scale")),
    (MX6Linear, dict(integrator=3, compact_state=True, integrator_decay=.5))])
def test_steps(cls, opts, backend, replay):
    mx.random.seed(2)
    ref = cls(288, 5, **opts)
    layer = cls(288, 5, backend=backend, **opts)
    layer.load_state_dict(ref.state_dict())
    for j, v in enumerate((0., 1., -1., .125, 0.)):
        grad = mx.full((5, 288), v)
        for model in (ref, layer):
            mx.random.seed(100 + j)
            model.lr = (.01, .015625, .03125, 1., 0.)[j]
            model.apply_update_(grad)
            mx.eval(model.state_dict())
        compare(ref, layer)
    ref.load_state_dict(layer.state_dict())
    assert mx.array_equal(ref.weight(), layer.weight())


def test_guard_and_kernel_construction():
    with pytest.raises(ValueError, match="integrator"):
        MX6Linear(32, 4, backend="packed")
    if not mx.metal.is_available():
        with pytest.raises(RuntimeError, match="Metal"):
            LG6Linear(32, 4, backend="metal")
    for kind in metal._LAYOUT:
        assert callable(metal.kernel(kind))
