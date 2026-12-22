"""Portable correctness gates for the scale runner, independent of Metal capacity."""
from pathlib import Path
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from examples.decoder_mlx import Decoder, dimensions
from examples.scale_mlx import Data, movement
from examples import scale_runtime as rt


@pytest.fixture(autouse=True)
def cpu():
    original = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(original)


def config(arch):
    return dict(arch=arch, profile="tiny", backend="packed", lr=.0003, adam_lr=.001, seed=3)


def data():
    return Data(SimpleNamespace(seed=3, context=16, batch=2, val_batches=2))


def test_train_heldout_and_plans():
    samples = data()
    samples.data = np.arange(len(samples.data), dtype=np.int32)
    for i in range(10):
        b = np.asarray(samples.train(i))
        assert b.max() < samples.split and np.all(np.diff(b, axis=1) == 1)
        assert np.array_equal(b, np.asarray(samples.train(i)))
    assert samples.valid[0].shape == (2, 17)
    raw = (Path(__file__).resolve().parents[1]/"data/tinyshakespeare.txt").read_bytes()
    assert bytes(np.asarray(samples.valid[0][0], dtype=np.uint8)) == raw[samples.split:samples.split+17]
    assert dimensions("dense", "540m")["total_params"] == 538765824
    assert dimensions("dense", "1b")["total_params"] == 1007765504
    spec = dimensions("moe", "1b")
    assert spec["total_params"] == 1020114432 and spec["active_per_token"] == 510506496


@pytest.mark.parametrize("arch", ["dense", "moe"])
def test_causal_prefix_and_unique_layers(arch):
    m = Decoder(config(arch))
    assert len(set(map(id, m.layers.values()))) == len(m.layers)
    for l in m.layers.values():
        l.eval()
    b = data().train(0)[:, :-1]
    prefix = m.forward(m.p, m.taps, b[:, :9])[0]
    full = m.forward(m.p, m.taps, b)[0]
    np.testing.assert_allclose(np.asarray(prefix), np.asarray(full[:, :9]), atol=.015, rtol=.01)
    assert not any(l._pending for l in m.layers.values())


@pytest.mark.parametrize("arch", ["dense", "moe"])
def test_step_boundary_restart_all_state(arch):
    m = Decoder(config(arch))
    samples = data()
    guard = rt.Guard(True, 1)
    before = m.fingerprints()
    usage = {k: np.zeros(4, np.int64) for k in m.routers}
    for i in range(3):
        m.train_batch(samples.train(i), 1)
        for k, counts in m.routes.items():
            usage[k] += counts
    movement(m, before, usage)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = rt.save(m, tmp, guard)
        with pytest.raises(FileExistsError):
            rt.save(m, tmp, guard)
        restored = Decoder(config(arch))
        rt.restore(restored, path, guard)
        with pytest.raises(ValueError, match="configuration"):
            rt.restore(Decoder(dict(config(arch), seed=42)), path, guard)
        assert restored.step == m.step == 3
        x = samples.train(m.step)
        assert m.train_batch(x, 1) == restored.train_batch(x, 2)
        assert m.validate(samples.valid) == restored.validate(samples.valid)
        for i in range(-1, m.n):
            ref = rt.shard(m, i)
            actual = rt.shard(restored, i)
            assert ref.keys() == actual.keys()
            for k, a in ref.items():
                assert mx.array_equal(a, actual[k]), k
        assert set(Path(path).glob("*.safetensors"))


def test_single_token_moe_skips_idle_experts():
    m = Decoder(config("moe"))
    before = rt.shard(m, 1)
    router = m.p["b1.router"]
    m.train_batch(mx.array([[37, 105]]), 1)
    after = rt.shard(m, 1)
    counts = m.routes["b1."]
    assert counts.sum() == 1 and np.count_nonzero(counts) == 1
    assert not mx.array_equal(router, m.p["b1.router"])
    for i, count in enumerate(counts):
        for name in ("up", "down"):
            prefix = f"b1.e{i}.{name}."
            if count:
                for key in ("sr_key", "v_rms"):
                    assert not mx.array_equal(before[prefix+key], after[prefix+key])
            else:
                assert all(mx.array_equal(v, after[k]) for k, v in before.items()
                           if k.startswith(prefix))


def test_guard_uses_swap_and_gates_before_allocation(monkeypatch):
    vm = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 65536.
Pages inactive: 131072.
File-backed pages: 65536.
Swapouts: 12.
"""
    def read(cmd, **kwargs):
        if cmd[-1] == "hw.memsize":
            return str(10*1024**3)
        return vm if cmd[0].endswith("vm_stat") else "total = 1G used = 24.00M free = 1000M"
    monkeypatch.setattr(rt.subprocess, "check_output", read)
    assert rt.host_stats() == dict(available_MiB=2048, swap_MiB=24., swapouts=12)
    monkeypatch.setattr(rt.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(rt.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "set_default_device", lambda _: None)
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 0)
    monkeypatch.setattr(mx, "set_cache_limit", lambda _: None)
    monkeypatch.setattr(mx, "set_memory_limit", lambda _: None)
    with pytest.raises(MemoryError, match="preflight"):
        rt.Guard(False, 1300)
    g = rt.Guard(False, 1000)
    vm = vm.replace("Swapouts: 12.", "Swapouts: 13.")
    with pytest.raises(MemoryError, match="swap"):
        g.check()


def test_router_main_ce_gradient_and_dispatch_order():
    m = Decoder(config("moe"))
    # Differentiate only CE, excluding the load balancing term completely.
    b = data().train(3)
    ce, (dp, _) = mx.value_and_grad(
        lambda p, taps: m.objective(p, taps, b)[1], argnums=(0, 1))(m.p, m.taps)
    grad = dp["b1.router"]
    size = float(mx.linalg.norm(grad))
    print("router pure CE", float(ce), "gradient L2", size)
    assert np.isfinite(size) and size > 1e-7

    # Label each token by its position. Deliberately interleave uneven
    # assignments including an idle expert and verify the unsorted result.
    ids = np.array([3, 0, 2, 0, 0, 3, 2, 0])
    x = np.zeros((8, 64), dtype=np.float32)
    x[np.arange(8), ids] = 3.
    x[:, 10] = np.arange(8)
    calls = {}
    def expert(key, v):
        i = int(key.split(".")[1][1])
        calls[i] = np.asarray(v[:, 10]).tolist()
        return v + i
    y, _ = m._moe("b1.", mx.array(x).reshape(2, 4, 64), mx.eye(64)[:4], expert)
    assert np.array_equal(m.routes["b1."], [4, 0, 2, 2])
    assert set(calls) == {0, 2, 3}
    for i, indices in calls.items():
        assert sorted(indices) == np.nonzero(ids == i)[0].tolist()
    expected = (x + ids[:, None]) * np.exp(3.) / (np.exp(3.) + 3.)
    np.testing.assert_allclose(np.asarray(y).reshape(8, 64), expected, atol=1e-6)
