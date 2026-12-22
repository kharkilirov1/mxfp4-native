"""Compare against the original Memory Native torch formulas without CUDA."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from mx6 import lg_accum, lg_update_kernel
from mx6.latent_grid import LatentGridLinear
from mx6_mlx import LG6Linear
from mx6_mlx.lg6 import deploy, grid_value


def tensor(x):
    return torch.from_numpy(np.array(x, copy=True))


def test_original_h2_and_int4_ema(monkeypatch):
    torch.manual_seed(2)
    w = torch.randn(8, 96) * .04
    orig = LatentGridLinear.from_dense(w, k=6, headroom=2., backend="torch")
    layer = LG6Linear.from_dense(mx.array(w.numpy()), mu=.75, weight_decay=.01)
    assert torch.equal(orig.idx, tensor(layer.idx))
    assert torch.equal(orig._scale, tensor(layer.scale))
    assert torch.equal(orig._tscale, tensor(layer.tscale))
    all_idx = mx.arange(57).astype(mx.uint8)
    assert torch.equal(tensor(grid_value(all_idx)), orig.fmt.values)
    assert torch.equal(tensor(deploy(all_idx)), lg_update_kernel.nibble_code_cf(tensor(all_idx), 4))

    state = SimpleNamespace(kind="int4", mu=.75, nesterov=False)
    mom = torch.full((8, 48), 0x88, dtype=torch.uint8)
    ms = torch.ones((8, 3), dtype=torch.bfloat16)
    idx, v = orig.idx, orig.v_rms
    for j in range(4):
        grad = torch.randn_like(w) if j else torch.zeros_like(w)
        mx.random.seed(50 + j)
        u, noise = [tensor(mx.random.uniform(shape=w.shape)) for _ in range(2)]
        monkeypatch.setattr(torch, "rand_like", lambda a: noise.reshape(a.shape))
        direction = lg_accum.ema_step_(state, grad.clone(), mom, ms)
        idx, v, _ = lg_update_kernel.emulate_update(
            direction, idx, orig._scale, orig._tscale, v, u,
            lr=.01, beta=.9, eps=1e-3, weight_decay=.01, m=4)
        mx.random.seed(50 + j)
        layer.apply_update_(mx.array(grad.numpy()))
        assert torch.equal(tensor(layer.idx), idx)
        assert torch.equal(tensor(layer.momentum), mom)
        assert torch.equal(tensor(layer.mscale.astype(mx.float32)), ms.float())
        torch.testing.assert_close(tensor(layer.v_rms), v, rtol=1e-6, atol=1e-8)
