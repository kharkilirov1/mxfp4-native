"""Small hybrid regression checks including real Metal when present."""
import tempfile

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from examples.decoder_mlx import PROFILES, Decoder
from examples.hybrid_mlx import HybridDecoder
from examples.scale_runtime import Guard, save, restore, shard


@pytest.fixture(params=[pytest.param(False,id="cpu"),pytest.param(True,id="metal_hybrid",
    marks=pytest.mark.skipif(not mx.metal.is_available(),reason="Metal required"))])
def gpu(request):
    old = mx.default_device()
    mx.set_default_device(mx.gpu if request.param else mx.cpu)
    try:
        yield request.param
    finally:
        mx.set_default_device(old)


def cfg(gpu):
    return dict(arch="moe",profile="tiny",seed=7,lr=.00015,adam_lr=.0006,
                backend="metal" if gpu else "packed")


def bank_step(m, ids):
    m.routes = {}
    n = len(ids)
    x = mx.random.normal((n,64), key=mx.random.key(42))
    x[:,:4] = mx.eye(4)[mx.array(ids)]
    w = mx.eye(64)[:4]
    upstream = mx.random.normal((n,64),key=mx.random.key(13))*.002
    def loss(x, router, taps):
        def ff(k,z):
            a = m.layers[k+"up"](z,taps[k+"up"])
            return m.layers[k+"down"](nn.gelu(a),taps[k+"down"])
        m._controls = taps
        try:
            y,_ = m._moe("b1.",x,router,ff)
        finally:
            m._controls = None
        return (y.astype(mx.float32)*upstream).sum(),y
    (objective,y),(dx,dr,_) = mx.value_and_grad(loss, argnums=(0,1,2))(x.astype(mx.bfloat16),w,m.taps)
    mx.eval(objective,y,dx,dr,shard(m,1))
    assert mx.linalg.norm(dr)>0
    return y,dx,dr


@pytest.mark.parametrize("direct",[[],[1]])
def test_hot_balanced_hot(gpu,direct):
    m = HybridDecoder(cfg(gpu))
    m.prepare(direct)
    base = Decoder(cfg(gpu))
    assert len(m.panels) == (0 if direct else 2)
    scale_ids = {k:id(p.cached[1]) for k,p in m.panels.items()}
    for ids in ([1]*128,list(range(4))*32,[2]*128):
        before = shard(m,1)
        for k,layer in m.layers.items():
            base.layers[k].load_state_dict(layer.state_dict())
        out = bank_step(m,ids)
        ref = bank_step(base,ids)
        for a,b in zip(out,ref):
            assert mx.allclose(a.astype(mx.float32),b.astype(mx.float32),atol=.02,rtol=.03)
        np.testing.assert_array_equal(np.asarray(m.routes["b1."]),np.bincount(ids,minlength=4))
        assert {k:id(p.cached[1]) for k,p in m.panels.items()} == scale_ids or not gpu
        after = shard(m,1)
        for i in range(4):
            for op in ("up","down"):
                prefix=f"b1.e{i}.{op}."
                if i in ids:
                    assert not mx.array_equal(before[prefix+"sr_key"],after[prefix+"sr_key"])
                    assert not mx.array_equal(before[prefix+"v_rms"],after[prefix+"v_rms"])
                else:
                    assert all(mx.array_equal(v,after[k]) for k,v in before.items() if k.startswith(prefix))
    if direct:
        assert m.single_steps == {"b1.":2}


def same_state(a,b):
    assert a.step == b.step
    for j in range(-1,a.n):
        x,y=shard(a,j),shard(b,j)
        for k,v in x.items():
            assert mx.array_equal(v,y[k]),k


@pytest.mark.parametrize("direct",[[],[1]])
def test_mixed_banks_and_bidirectional_resume(gpu, direct, monkeypatch):
    # Two small independent banks exercise direct and fused in the same graph.
    monkeypatch.setitem(PROFILES["moe"], "tiny", (64,4))
    g = Guard(not gpu,64)
    config=cfg(gpu)
    b=mx.random.randint(0,256,(1,129),key=mx.random.key(43))
    with tempfile.TemporaryDirectory(dir=".") as root:
        base=Decoder(config)
        base.train_batch(b,1)
        path=save(base,root,g)
        fast=HybridDecoder(config)
        restore(fast,path,g)
        fast.prepare(direct)
        same_state(base,fast)
        assert type(base.layers["b0.qkv"]) is type(fast.layers["b0.qkv"])
        assert len(fast.panels)==(2 if direct else 4)
        loss=fast.train_batch(b,1)
        ref=base.train_batch(b,1)
        assert abs(loss-ref) < (.03 if gpu else 1e-6)
        assert all(c.sum()==128 for c in fast.routes.values())
        if not gpu:
            same_state(base,fast)
        path=save(fast,root,g)
        old=Decoder(config)
        restore(old,path,g)
        same_state(fast,old)
        clone=HybridDecoder(config)
        restore(clone,path,g)
        clone.prepare(direct)
        loss=fast.train_batch(b,1)
        assert abs(loss-clone.train_batch(b,1))<1e-5
        assert abs(old.train_batch(b,1)-loss)<(.03 if gpu else 1e-6)
        fast.check_finite()
        old.check_finite()
