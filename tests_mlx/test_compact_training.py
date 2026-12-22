"""Check the public compact recipe without downloads or GPU deps (MLX port)."""
import mlx.core as mx

from mx6_mlx import MX6Linear


def test_compact_training_roundtrip():
    mx.random.seed(7)
    layer = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03)
    state = layer.state_dict()
    assert state["_codes_packed"].size == 4096
    assert state["_acc_packed"].size == 2048
    assert layer.persistent_bytes() == sum(
        t.size * t.dtype.size for t in state.values()) == 6656
    initial = layer.weight()
    mx.eval(initial)
    x = mx.random.normal((16, 128))
    target = mx.random.normal((16, 64))
    for _ in range(12):
        def loss_fn(token):
            return mx.mean(mx.square(layer(x, token) - target))
        loss, grads = mx.value_and_grad(loss_fn)(layer._token)
        mx.eval(loss, grads)
        assert bool(mx.isfinite(loss))
    assert not bool(mx.array_equal(initial, layer.weight()))
    restored = MX6Linear(128, 64, integrator=3, compact_state=True, lr=0.03)
    restored.load_state_dict(layer.state_dict())
    restored.eval()
    layer.eval()
    a, b = restored(x), layer(x)
    mx.eval(a, b)
    assert bool(mx.array_equal(a, b))