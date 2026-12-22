"""Guard against accidental full-bank copies and per-expert host reads."""
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from examples.fast_decoder import FastDecoder, _FIELDS
from examples.scale_mlx import Data


def test_panels_share_packed_storage_after_updates(monkeypatch):
    original_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = FastDecoder(dict(arch="moe", profile="tiny", backend="packed",
                                 lr=.00015, adam_lr=.0006, seed=7))
        model.prepare()
        samples = Data(SimpleNamespace(seed=7, context=128, batch=1, val_batches=1))
        for i in range(3):
            mx.eval([l.state_dict() for l in model.layers.values()])
            for proj in model.panels.values():
                for k, values in zip(_FIELDS, proj.cached):
                    for e, layer in enumerate(proj.members):
                        raw = np.asarray(getattr(layer, k))
                        expected = np.asarray(values)[e]
                        assert np.shares_memory(raw, expected), k
                        assert raw.ctypes.data == expected.ctypes.data
            batch = samples.train(i)
            # Only one host transfer for all routing counts after the step.
            reads = []
            old = np.asarray
            def traced(obj, *args, **kwargs):
                if isinstance(obj, mx.array):
                    reads.append(obj.shape)
                return old(obj, *args, **kwargs)
            with monkeypatch.context() as context:
                context.setattr(np, "asarray", traced)
                model.train_batch(batch, 1)
            assert reads == [(1,4)]
    finally:
        mx.set_default_device(original_device)


def test_comparison_contract_rejects_mismatch_or_underestimated_group():
    import pytest
    from examples.speed_mlx import check_contract, dimensions, estimate
    cfg = dict(profile="1b", arch="moe", backend="metal", batch=1, context=128,
               group=2, seed=7, lr=.00015, adam_lr=.0006, val_batches=4,
               steps=24, warmup=4, resume=None, corpus_sha256="abc")
    a = SimpleNamespace(**cfg, cpu=False)
    spec = dimensions(a.arch, a.profile)
    one = estimate(spec, 128, 128, 1)["need_MiB"]
    two = estimate(spec, 128, 128, 2)["need_MiB"]
    assert two > one
    def validate(config=cfg, need=two, limit=two):
        check_contract(a, a.arch, 2, "abc", config, dict(spec, need_MiB=need), dict(limit_MiB=limit))
    validate()
    for field in ("corpus_sha256", "seed", "context", "warmup", "lr", "group"):
        with pytest.raises(RuntimeError):
            validate(config=dict(cfg, **{field: "different"}))
    with pytest.raises(RuntimeError):
        validate(need=one)
    with pytest.raises(MemoryError):
        validate(limit=one)
