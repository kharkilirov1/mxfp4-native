"""CPU reference tests plus actual grouped/fused VJPs when run on Metal."""
from types import SimpleNamespace
import json
from hashlib import sha256

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn

from examples import bpe_decoder as b
from examples import bpe_mlx as cli
from examples.scale_runtime import Guard


@pytest.fixture(autouse=True)
def cpu_oracle():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(old)


def test_full_vocabulary_ce_and_repeated_embedding_gradient():
    # Use every class, including the two sides of a shard boundary.
    mx.random.seed(2)
    table = [b.MX6Linear(64, b.SHARD, compact_state=True, integrator=3, sr_seed=i)
             for i in range(8)]
    w = mx.concatenate([b.pack.dequantize(l.codes, l.scale) for l in table])
    ids = mx.array([0,4095,4096,32767,4096,15,0,4096,4095,12,999,999,999,900,800,500])
    targets = mx.roll(ids, -1)
    gain = b.embed_gain(64)

    def objective(w):
        x = gain*w[ids]
        h = b.HEAD_GAIN*x
        return nn.losses.cross_entropy(h @ w.T, targets, reduction="mean")

    ce_ref, dw_ref = mx.value_and_grad(objective)(w)
    h = b.HEAD_GAIN*(gain*b.lookup(table, ids))
    loss, dx, dz = b.output_ce(h, targets, table, True)
    de = dx * b.HEAD_GAIN * gain
    dw = mx.concatenate([b.tied_gradient(h, g, ids, de, i*b.SHARD) for i,g in enumerate(dz)])
    assert abs(float(loss-ce_ref)) < 2e-5
    assert float(mx.max(mx.abs(dw-dw_ref))) < 2e-5
    assert float(mx.max(mx.abs(b.lookup(table,ids)-w[ids]))) == 0
    assert float(b.output_ce(h,targets,table,False)[0]) == pytest.approx(float(loss),abs=2e-6)


@pytest.mark.parametrize("arch", ["dense", "moe"])
def test_replay_matches_monolithic_vjp(arch):
    # Same panels, same cotangent and pre-update weights. No checkpointing
    # or cached routes in the comparison graph.
    spec = b.dimensions(arch,"tiny")
    m = b.LanguageModel(spec, 7, Guard(True,0))
    other = b.LanguageModel(spec, 7, Guard(True,0))
    x = mx.random.normal((16,64)).astype(mx.bfloat16)
    dy = mx.random.normal(x.shape).astype(x.dtype)
    states = []
    z = x
    for block in m.blocks:
        block.train(False)
        y, _, route = block.forward(z, block.p, block.taps)
        mx.eval(y)
        states.append((z,route))
        z = y

    def whole(x, params, taps):
        aux = mx.array(0.,mx.float32)
        for block,p,t in zip(other.blocks, params, taps):
            x, balance, _ = block.forward(x,p,t)
            aux = aux + balance
        return mx.sum(x.astype(mx.float32)*dy.astype(mx.float32)) + other.coeff*aux

    _, (dx, dp, _) = mx.value_and_grad(whole, argnums=(0,1,2))(
        x, [a.p for a in other.blocks], [a.taps for a in other.blocks])
    for block, (z,route), expected in reversed(list(zip(m.blocks,states,dp))):
        dy, grads = block.backward(z,route,dy,m.coeff)
        for key in expected:
            assert bool(mx.allclose(grads[key],expected[key],atol=1e-5,rtol=1e-5))
    assert bool(mx.array_equal(dx,dy))
    for a,c in zip(m.blocks,other.blocks):
        for k,l in a.members.items():
            for name,arr in l.state_dict().items():
                assert bool(mx.array_equal(arr,c.members[k].state_dict()[name])), (k,name)


@pytest.mark.parametrize("arch", ["dense","moe"])
@pytest.mark.parametrize("gpu", [False,pytest.param(True, marks=pytest.mark.skipif(
    not mx.metal.is_available(),reason="requires Metal"))])
def test_actual_step(arch,gpu):
    old_device = mx.default_device()
    try:
        mx.set_default_device(mx.gpu if gpu else mx.cpu)
        spec = b.dimensions(arch,"tiny")
        guard = Guard(not gpu,cli.estimate(spec,32,512)["need_MiB"])
        m = b.LanguageModel(spec,7,guard)
        ids = mx.array([1,1,3,5,8192,24576,32767,3]*4 + [123])
        before = m.fingerprints()
        baseline = m.batch(ids,False)
        assert m.fingerprints()==before
        keys = [l.sr_key for l in m.layers]
        losses = [m.batch(ids,True) for _ in range(4)]
        m.check_finite()
        assert losses[0]==pytest.approx(baseline,abs=2e-5)
        assert m.batch(ids,False)<baseline
        changed = cli.movement(m,before)
        assert all(changed[k] for k in ("table","first","last"))
        for layer,key in zip(m.table,keys):
            for _ in range(4):
                key = mx.random.split(key,2)[0]
            assert bool(mx.array_equal(key,layer.sr_key))
        assert np.all(m.usage.sum(axis=1)==128)
    finally:
        mx.set_default_device(old_device)


def test_windows_and_plan():
    train = np.arange(60000,dtype="<u2")
    valid = np.arange(4096,dtype="<u2")
    seen = set()
    for t in (512,1024,2048):
        a = SimpleNamespace(seed=7, profile="tiny", context=t, tokens=32768, warmup=4)
        batches, hold, info = cli.windows(train,valid,a)
        all_targets = np.concatenate([np.asarray(seq)[1:] for seq in batches])
        assert len(np.unique(all_targets))==32768+4*t
        assert sum(len(seq)-1 for seq in hold)==2048
        seen.add(info["targets_sha256"])
        for arch in ["dense","moe"]:
            s = b.dimensions(arch,"1b")
            assert s["total_params"] == (1023490048 if arch=="dense" else 984715776)
            assert s["active_per_token"] == (1023490048 if arch=="dense" else 531730944)
            assert cli.estimate(s,t,512)["need_MiB"] >= cli.estimate(s,t,256)["need_MiB"]
    assert len(seen)==1
    with pytest.raises(ValueError):
        cli.windows(train[:8192],valid,a)


def test_input_integrity(tmp_path):
    # Mock the serialization contract separately from the arithmetic tests.
    tok = {"model":{"type":"BPE","vocab":{str(i):i for i in range(32768)},
                    "merges":[["a","b"]]*(32768-256)}, "pre_tokenizer":{"type":"ByteLevel"}}
    raw = json.dumps(tok).encode()
    (tmp_path/"tokenizer.json").write_bytes(raw)
    meta = dict(format="mx6-bpe-v1",dtype="<u2",vocab_size=32768,
                tokenizer_sha256=sha256(raw).hexdigest(),splits={})
    for k,val in (("train",0),("valid",1)):
        data = np.array([val,1,2,3],dtype="<u2").tobytes()
        (tmp_path/(k+".bin")).write_bytes(data)
        meta["splits"][k] = dict(tokens=4,bytes=4,text_sha256=k,sha256=sha256(data).hexdigest())
    (tmp_path/"manifest.json").write_text(json.dumps(meta))
    assert cli.read_corpus(tmp_path,False)[1].tolist()==[0,1,2,3]
    with pytest.raises(ValueError,match="larger"):
        cli.read_corpus(tmp_path,True)
    (tmp_path/"train.bin").write_bytes(b"changed!")
    with pytest.raises(ValueError,match="checksum"):
        cli.read_corpus(tmp_path,False)


def test_series_refuses_invalid_measurements():
    from examples.bpe_series import verify
    health = dict(available_MiB=3072,swapouts=0,swap_MiB=0)
    cfg = dict(event="config",arch="moe",profile="1b",context=512,batch=1,vocab=32768,seed=7,
               backend="metal",warmup=4,measured_tokens=32768,steps=68,heldout_tokens=2048,causal=True,
               manifest_sha256="m",targets_sha256="t",heldout_targets_sha256="v",first_target=8193,
               precision="bf16",lr=.00015,adam_lr=.0006,sdpa_vjp_block=512,tying="shared",
               remat="block",total_params=984715776,active_per_token=531730944)
    end = dict(event="complete",measured_tokens=32768,all_tokens=34816,step=68,measured_steps=64,
               train_seconds=64,warmup_seconds=4,wall_seconds=69,tokens_per_second=512,
               heldout_ce=10.1,train_ce_mean=10.2,process_peak_MiB=1400,init_peak_MiB=1200,
               train_peak_MiB=1400,expert_tokens=[[34816,0,0,0]]*8,final_host=health,**health)
    events = [dict(event="plan",need_MiB=1900),dict(event="device",hardware={},mlx="0.33.0"),
              dict(event="memory_guard",limit_MiB=3400,**health),cfg,
              dict(event="ready",heldout_ce=10.5,peak_MiB=1300,**health),end]
    def run(**overrides):
        return verify(events[:-1]+[{**end,**overrides}],"moe",512,32768,4,0)
    assert run()[1]["tokens_per_second"]==512
    for bad in (dict(expert_tokens=[]),dict(process_peak_MiB=3401),dict(measured_tokens=34816),
                dict(tokens_per_second=599),dict(heldout_ce=float("nan")),dict(swapouts=1)):
        with pytest.raises((ValueError,RuntimeError)):
            run(**bad)
