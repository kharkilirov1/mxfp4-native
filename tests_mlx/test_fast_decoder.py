"""CPU reference and real Metal gates for the grouped training path."""
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from examples.decoder_mlx import Decoder
from examples.fast_decoder import FastDecoder, panel_for, product
from examples.scale_mlx import Data
from examples.scale_runtime import Guard, restore, save, shard
from mx6_mlx import MX6Linear, train_metal as tm

GPU = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
BACKENDS = [pytest.param(False, id="cpu"), pytest.param(True, marks=GPU, id="metal_fast")]


@pytest.fixture(params=BACKENDS)
def gpu(request):
    old = mx.default_device()
    mx.set_default_device(mx.gpu if request.param else mx.cpu)
    try:
        yield request.param
    finally:
        mx.set_default_device(old)


def setup(arch, gpu):
    return dict(profile="tiny", arch=arch, seed=7, backend="metal" if gpu else "packed",
                lr=.00015, adam_lr=.0006)


@pytest.mark.parametrize("n", [1, 7, 31, 32, 33, 128, 513, 2048])
def test_route_permutation_and_counts(gpu, n):
    ids = np.random.default_rng(n).integers(0, 4, size=n, dtype=np.uint32)
    ids[ids == 1] = 0
    order, inv, keys, offsets = tm.route(mx.array(ids), gpu)
    np.testing.assert_array_equal(np.asarray(order), np.argsort(ids, kind="stable"))
    np.testing.assert_array_equal(np.asarray(inv)[np.asarray(order)], np.arange(n))
    np.testing.assert_array_equal(np.asarray(keys), np.sort(ids))
    np.testing.assert_array_equal(np.diff(np.asarray(offsets)), np.bincount(ids, minlength=4))


@pytest.mark.parametrize("counts", [(128,0,0,0), (0,3,0,125), (32,32,32,32), (1,5,2,13)])
def test_both_gather_products_and_segments(gpu, counts):
    mx.random.seed(10)
    layers = [MX6Linear(64,128,integrator=3,compact_state=True,backend="packed",sr_seed=i)
              for i in range(4)]
    p = panel_for(layers, None)
    ids = mx.array(np.repeat(np.arange(4), counts), mx.uint32)
    _, _, ids, offsets = tm.route(ids, gpu)
    x = mx.random.normal((sum(counts),64)).astype(mx.bfloat16)
    dy = mx.random.normal((sum(counts),128)).astype(mx.bfloat16)
    y, dx = product(x,p,ids,True), product(dy,p,ids,False)
    dw = tm.segmented_dw(dy,x,offsets)
    start = 0
    for i, count in enumerate(counts):
        if count:
            s = slice(start,start+count)
            for actual, ref in ((y[s], x[s] @ layers[i].weight().astype(x.dtype).T),
                                (dx[s], dy[s] @ layers[i].weight().astype(x.dtype)),
                                (dw[i], dy[s].T @ x[s])):
                assert mx.allclose(actual.astype(mx.float32),ref.astype(mx.float32),atol=.025,rtol=.025)
        start += count


@GPU
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("width,counts", [(64,(5,0,0,7)),(256,(128,0,0,0)),(6144,(5,))])
def test_metal_fast_paired_step(width, counts, fused):
    mx.set_default_device(mx.gpu)
    mx.random.seed(3)
    layers = [MX6Linear(width,32,integrator=3,compact_state=True,backend="metal",
                         lr=.00015,rms_eps=1e-4,sr_seed=i+7) for i in range(len(counts))]
    offsets = mx.array(np.cumsum((0,*counts)),mx.uint32)
    # Dyadic inputs make each dW product and reduction exact even with FMA.
    x = (mx.random.randint(-1,2,(sum(counts),width))*.5).astype(mx.bfloat16)
    dy = (mx.random.randint(-1,2,(sum(counts),32))*.25).astype(mx.bfloat16)
    initial = panel_for(layers,mx.array([.9,.1,1e-4,.00015]))
    panel = tm.update(initial,offsets,dy,x,fused)
    mx.eval(panel)
    start = 0
    for l, count in zip(layers, counts):
        if count:
            s = slice(start,start+count)
            l.apply_update_(dy[s].T @ x[s])
        start += count
    expected = panel_for(layers,initial[-1])
    for j, (a,b) in enumerate(zip(panel,expected)):
        if j == 3:
            assert mx.allclose(a,b,rtol=2e-6,atol=1e-7)
        else:
            assert mx.array_equal(a,b), j


@pytest.mark.parametrize("arch", ["dense", "moe"])
def test_grouped_ce_router_and_resume(gpu, arch):
    cfg = setup(arch, gpu)
    samples = Data(SimpleNamespace(seed=7,context=64,batch=2,val_batches=2))
    base, new = Decoder(cfg), FastDecoder(cfg)
    new.prepare()
    assert abs(base.validate(samples.valid)-new.validate(samples.valid)) < .02
    for i in range(3):
        b = samples.train(i)
        loss, fast = base.train_batch(b,1), new.train_batch(b,1)
        assert abs(loss-fast) < (.03 if gpu else 1e-6)
        if not gpu:
            for j in range(-1,base.n):
                left, right = shard(base,j), shard(new,j)
                for k, a in left.items():
                    assert mx.array_equal(a,right[k]), k
    guard = Guard(not gpu, 64)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = save(new, tmp, guard)
        clone = FastDecoder(cfg)
        restore(clone,path,guard)
        clone.prepare()
        for j in range(-1,new.n):
            left, right = shard(new,j), shard(clone,j)
            assert all(mx.array_equal(a,right[k]) for k,a in left.items())
        x = samples.train(3)
        assert abs(clone.train_batch(x,2)-new.train_batch(x,1)) < 1e-5
        assert abs(clone.validate(samples.valid)-new.validate(samples.valid)) < 1e-5


def test_grouped_idle_and_main_router_grad(gpu):
    model = FastDecoder(setup("moe",gpu))
    model.prepare()
    before = shard(model,1)
    b = mx.array([[37, 105]])
    loss, (g, _) = mx.value_and_grad(lambda p,t:model.objective(p,t,b)[1],
                                   argnums=(0,1))(model.p, model.taps)
    assert mx.isfinite(loss) and mx.linalg.norm(g["b1.router"]) > 1e-7
    after = shard(model,1)
    counts = np.asarray(model.routes["b1."])
    assert counts.sum() == 1
    for i,count in enumerate(counts):
        for op in ("up","down"):
            prefix = f"b1.e{i}.{op}."
            if count:
                assert not mx.array_equal(after[prefix+"sr_key"], before[prefix+"sr_key"])
            else:
                for k, v in before.items():
                    if k.startswith(prefix):
                        assert mx.array_equal(after[k],v), k
