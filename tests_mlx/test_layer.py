"""Layer-level invariants, MLX port of tests/test_layer.py."""
from __future__ import annotations

import mlx.core as mx
import pytest

from mx6_mlx import MX6Linear, pack, update


def train_step(layer, x, target=None):
    """One forward + backward; the weight update runs inside mx.eval."""
    def loss_fn(token):
        out = layer(x, token)
        return mx.mean(mx.square(out - target)) if target is not None else mx.mean(mx.square(out))
    loss, grads = mx.value_and_grad(loss_fn)(layer._token)
    mx.eval(loss, grads)
    return float(loss)


def test_forward_ignores_the_residual_plane():
    mx.random.seed(0)
    dense = mx.random.normal((16, 64)) * 0.05
    layer = MX6Linear.from_dense(dense).eval()
    x = mx.random.normal((4, 64))

    before = layer(x)
    layer.kappa = mx.random.randint(0, 4, (16, 64), dtype=mx.uint8)
    after = layer(x)
    mx.eval(before, after)
    assert bool(mx.array_equal(before, after)), "the residual must never reach the forward pass"


def test_one_forward_per_backward():
    layer = MX6Linear(32, 8)
    x = mx.random.normal((4, 32))
    layer(x, layer._token)
    with pytest.raises(RuntimeError, match="one forward per backward"):
        layer(x, layer._token)


def test_eval_mode_allows_repeated_forwards():
    layer = MX6Linear(32, 8).eval()
    x = mx.random.normal((4, 32))
    layer(x)
    layer(x)  # no guard: evaluation is not a training step


def test_update_is_in_place_and_state_stays_packed():
    mx.random.seed(3)
    layer = MX6Linear.from_dense(mx.random.normal((16, 64)) * 0.05)
    before = layer.pack_state()
    mx.eval(before)
    train_step(layer, mx.random.normal((4, 64)))

    assert layer.codes.dtype == mx.uint8 and layer.kappa.dtype == mx.uint8
    assert layer.scale.dtype == mx.uint8
    assert layer.pack_state().size == before.size
    assert not bool(mx.array_equal(before, layer.pack_state())), "the counter must have moved"
    real = sum(t.size * t.dtype.size for t in layer.state_dict().values() if t.size)
    assert layer.persistent_bytes() == real
    assert layer.persistent_bytes() > pack.deployed_bytes(16, 64)
    feedback = MX6Linear.from_dense(mx.zeros((16, 64)), feedback=True)
    assert feedback.persistent_bytes() > layer.persistent_bytes()


def test_zero_gradient_does_not_move_the_codes():
    mx.random.seed(4)
    layer = MX6Linear.from_dense(mx.random.normal((8, 32)) * 0.05)
    codes = layer.codes
    layer.apply_update_(mx.zeros((8, 32)))
    assert bool(mx.array_equal(codes, layer.codes)), "a zero gradient must not flip a weight"


def test_stochastic_rounding_is_unbiased_on_the_ladder():
    key = mx.random.key(0)
    x = mx.full((20000,), 0.75)  # midway between 0.5 and 1.0
    rounded = update.stochastic_round_ladder(x, key)
    assert abs(float(mx.mean(rounded)) - 0.75) < 0.02


def test_residual_quantizer_has_a_dead_zone():
    zeros = mx.zeros((4, 32))
    deltas = mx.full((4, 32), 0.5)
    assert bool(mx.all(update.quantize_residual(zeros, deltas) == 0)), "zero error must map to zero kappa"
    assert bool(mx.all(update.quantize_residual(0.4 * deltas, deltas) == 3))
    assert bool(mx.all(update.quantize_residual(-0.4 * deltas, deltas) == 2))


def test_a_regression_actually_learns():
    mx.random.seed(6)
    x = mx.random.normal((128, 32))
    teacher = mx.random.normal((32, 32)) * 0.1
    target = x @ teacher.T

    layer = MX6Linear.from_dense(mx.zeros((32, 32)))
    layer.lr = 0.02
    losses = []
    for _ in range(150):
        losses.append(train_step(layer, x, target))

    assert losses[-1] < 0.5 * losses[0], f"no learning: {losses[0]:.4f} -> {losses[-1]:.4f}"