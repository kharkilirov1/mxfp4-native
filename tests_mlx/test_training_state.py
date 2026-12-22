"""Regression gates for the public MLX module and training state."""
import mlx.core as mx
import mlx.nn as nn
import pytest

from mx6_mlx import MX6BlockLinear, MX6Linear, LG6Linear, metal

COMPACT = dict(integrator=3, compact_state=True)
CASES = [(MX6Linear, COMPACT), (MX6BlockLinear, {}), (LG6Linear, {})]
BACKENDS = ["reference", "packed", pytest.param("metal", marks=pytest.mark.skipif(
    not mx.metal.is_available(), reason="Metal unavailable"))]


def same(a, b):
    x, y = a.state_dict(), b.state_dict()
    assert x.keys() == y.keys()
    for k in x:
        assert mx.array_equal(x[k], y[k]), k


@pytest.mark.parametrize("cls,opts", CASES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_nested_resume(tmp_path, cls, opts, backend):
    mx.random.seed(7)
    def make(seed):
        return cls(64, 8, backend=backend, sr_seed=seed, **opts)
    l = make(3)
    assert set(l.trainable_parameters()) == {"tap"}
    x = mx.random.normal((7, 64))
    step = nn.value_and_grad(l, lambda m, a: mx.mean(m(a, m._token)**2))
    for _ in range(2):
        loss, g = step(l, x)
        mx.eval(loss, g, l.parameters())
        assert not l._pending and mx.all(g["tap"] == 0)
    parent = nn.Sequential(l)
    dest = nn.Sequential(make(111))
    path = str(tmp_path / "model.safetensors")
    parent.save_weights(path)
    dest.load_weights(path)
    custom = make(9)
    custom.load_state_dict(l.state_dict())
    same(l, dest.layers[0])
    assert mx.array_equal(parent.eval()(x), dest.eval()(x))
    parent.train()
    dest.train()
    # No global reseeding. Same saved random key => same next update.
    for obj in (parent, dest, custom.train()):
        fn = nn.value_and_grad(obj, lambda m, a: mx.mean(mx.square(m(a))))
        loss, grad = fn(obj, x)
        mx.eval(loss, grad, obj.parameters())
    same(l, dest.layers[0])
    same(l, custom)


@pytest.mark.parametrize("cls,opts", CASES)
def test_buffers_and_load(cls, opts):
    layer = cls(64, 8, backend="packed", **opts)
    state = layer.state_dict()
    for k, v in state.items():
        for bad in (mx.zeros((1, 1), v.dtype), v.astype(mx.int32)):
            with pytest.raises(ValueError):
                layer.load_state_dict({**state, k: bad})
    with pytest.raises(ValueError):
        layer.load_state_dict({"v_rms": layer.v_rms})
    other = nn.Sequential(layer)
    with pytest.raises(ValueError):
        other.load_weights([("layers.0.v_rms", mx.zeros((1, 1)))], strict=False)
    assert all(layer.state_dict()[k] is v for k, v in state.items())


def test_incompatible_storage():
    dst = MX6Linear(64, 8, backend="packed", **COMPACT)
    for kwargs in (dict(integrator=3), dict(compact_state=True)):
        with pytest.raises(ValueError):
            dst.load_state_dict(MX6Linear(64, 8, **kwargs).state_dict())
    with pytest.raises(ValueError):
        MX6BlockLinear(64, 8, C_block=0)


@pytest.mark.parametrize("cls,opts", CASES)
def test_vjp_snapshot(cls, opts):
    x = mx.random.normal((2, 64))
    l = cls(64, 8, backend="packed", sr_seed=1, **opts)
    ref = cls(64, 8, backend="packed", sr_seed=2, **opts)
    ref.load_state_dict(l.state_dict())
    def run(layer, mutate):
        def loss(a, t):
            y = layer(a, t)
            if mutate:
                if cls == MX6BlockLinear:
                    layer._scale_byte[:] = 0
                else:
                    layer.scale[:] = 1
                layer.v_rms[:] = 10.
            return y.sum()
        v, (dx, _) = mx.value_and_grad(loss, argnums=(0, 1))(x, layer._token)
        return v, dx
    v, dx = run(l, True)
    expected, expected_dx = run(ref, False)
    assert mx.array_equal(v, expected)
    assert mx.array_equal(dx, expected_dx)
    same(l, ref)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls,opts", CASES[:2])
def test_large_carry(cls, opts, backend):
    w = mx.zeros((1, 32))
    if cls == MX6Linear:
        w[0, 0] = 6 * 2**-20
    lr = .01953125 if cls == MX6Linear else .625
    l = cls.from_dense(w, backend=backend, lr=lr, rms_beta=0., **opts)
    l.apply_update_(mx.ones(w.shape))
    assert int(l.codes[0, 1]) == 15
    assert float(l.weight()[0, 1]) < 0


def test_lg6_large_inputs_and_reloaded_indices():
    l = LG6Linear.from_dense(mx.full((8, 64), .01), backend="packed").eval()
    x = mx.full((1, 64), 1e36)
    assert mx.allclose(l(x), x @ l.weight().T, rtol=1e-5)
    assert mx.all(mx.isfinite(l(x)))
    l.load_weights([("idx", mx.full((8, 64), 28, mx.uint8))], strict=False)
    assert mx.all(l(x) == 0)


@pytest.mark.parametrize("bad", ["momentum", "mscale", "scale", "idx", "tscale"])
def test_lg6_no_invalid_dispatch(monkeypatch, bad):
    l = LG6Linear(64, 8, backend="packed")
    monkeypatch.setattr(metal, "kernel", lambda *a: pytest.fail("unexpected launch"))
    dict.__setitem__(l, bad, mx.zeros((1, 1), l[bad].dtype))
    with pytest.raises(ValueError):
        metal.step(l, mx.ones((8, 64)), "lg6")


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal unavailable")
@pytest.mark.parametrize("cls,opts", CASES)
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_fused_dw(cls, opts, dtype):
    # Small integers make the GEMM exactly reproducible in both reductions.
    x = (mx.arange(8 * 96).reshape(8, 96) % 3 - 1).astype(dtype)
    a = cls(96, 7, backend="metal", sr_seed=2, **opts)
    b = cls(96, 7, backend="metal_fused", sr_seed=3, **opts)
    b.load_state_dict(a.state_dict())
    for layer in (a, b):
        loss, grad = mx.value_and_grad(lambda t: layer(x, t).sum())(layer.tap)
        mx.eval(loss, grad, layer.parameters())
    same(a, b)

def test_lg6_exposed_index_handle():
    l = LG6Linear(64, 8, backend="packed").eval()
    x = mx.ones((2, 64))
    idx = l.idx
    mx.eval(l(x))
    idx[:] = 28
    assert mx.all(l(x) == 0)


def test_benchmark_rejects_frozen_layer(monkeypatch):
    from types import SimpleNamespace
    from examples.bench_mlx import run

    args = SimpleNamespace(seed=7, width=32, depth=2, tokens=32, warmup=1, steps=2, lr=.001)
    monkeypatch.setattr(MX6Linear, "apply_update_", lambda self, grad: None)
    with pytest.raises(RuntimeError, match="did not update"):
        run(args, "compact", "packed", "fp32")


def test_torch_large_carry():
    torch = pytest.importorskip("torch")
    from mx6.layer import MX6Linear as Compact, MX6BlockLinear as Block

    for cls, opts, lr in ((Compact, COMPACT, .01953125), (Block, {}, .625)):
        w = torch.zeros((1, 32))
        if cls == Compact:
            w[0, 0] = 6 * 2**-20
        l = cls.from_dense(w, rms_beta=0., lr=lr, **opts)
        l.apply_update_(torch.ones_like(w))
        assert l.codes[0, 1].item() == 15


def test_rebinding_detected_and_guard_reset():
    l = MX6Linear(64, 8, backend="packed", **COMPACT)
    x = mx.ones((2, 64))

    def objective(t):
        out = l(x, t)
        l.scale = l.scale + 1
        return out.sum()

    with pytest.raises(RuntimeError, match="weights changed"):
        mx.value_and_grad(objective)(l._token)
    assert not l._pending


@pytest.mark.parametrize("fused", [False, True])
def test_lg6_metal_scale_abi(monkeypatch, fused):
    layer = LG6Linear(64, 8, backend="packed", sr_seed=7)
    scalar = layer.state_dict()["tscale"]
    assert scalar.shape == () and scalar.dtype == mx.float32
    launches = []

    def build(**spec):
        def launch(**kwargs):
            args = dict(zip(spec["input_names"], kwargs["inputs"], strict=True))
            ts = args["ts"]
            assert "ts[0]" in spec["source"]
            assert ts.shape == (1,) and ts.dtype == mx.float32
            assert mx.array_equal(ts[0], scalar)
            assert ("acts" in args) == fused
            launches.append(spec["name"])
            return [mx.zeros(shape, dtype) for shape, dtype in
                    zip(kwargs["output_shapes"], kwargs["output_dtypes"])]
        return launch

    # Exercise the real signature descriptor, bypassing only the JIT cache.
    monkeypatch.setattr(mx.fast, "metal_kernel", build)
    monkeypatch.setattr(metal, "kernel", metal.kernel.__wrapped__)
    factors = (mx.ones((4, 8)), mx.ones((4, 64))) if fused else None
    metal.step(layer, None if fused else mx.ones((8, 64)), "lg6", factors=factors)
    assert len(launches) == 1
    assert layer.state_dict()["tscale"] is scalar
    assert layer.tscale.shape == ()
