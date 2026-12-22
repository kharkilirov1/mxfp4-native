"""Selection and untrusted-input checks. No large model allocation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest
from examples import tune_mlx as t


def sample(rate=100,peak=1000,ce=3.,initial=5.):
    return dict(rate=rate,peak=peak,ce=ce,initial=initial)


def test_median_paired_dispersion_and_limits():
    rows=[dict(baseline=sample(),grouped=sample(r),hybrid=sample(97,840)) for r in (118,115,117)]
    assert t.choose(rows,"speed",None)["choice"]=="grouped"
    assert t.choose(rows,"memory",None)["choice"]=="hybrid"
    assert t.choose(rows,"speed",900)["choice"]=="hybrid"
    assert t.choose(rows,"speed",800)["choice"] is None
    rows[1]["grouped"]["ce"]=3.151
    assert t.choose(rows,"speed",None)["choice"]=="baseline"
    rows[1]["grouped"]=sample(120,1120)
    assert t.choose(rows,"speed",None)["choice"]=="baseline"
    rows[1]["grouped"]=sample(120,950,3.,5.03)
    assert t.choose(rows,"speed",None)["choice"]=="baseline"


@pytest.mark.parametrize("rates",[(110,82,120),(101,102,105),(300,85,95)])
def test_uncertain_or_minor_speedup_keeps_baseline(rates):
    rows=[dict(baseline=sample(),grouped=sample(r)) for r in rates]
    assert t.choose(rows,"speed",None)["choice"]=="baseline"
    with pytest.raises(ValueError):
        t.choose(rows[:1],"speed",None)
    rows[0]["grouped"]["rate"]=float("inf")
    with pytest.raises(ValueError):
        t.choose(rows,"speed",None)


def test_interleaved_runs_and_literal_command():
    w=SimpleNamespace(**dict(t.DEFAULT,arch="moe",direct=[1]),methods=["grouped","direct"],cpu=True,val_batches=4)
    assert t.order(w,0)==t.order(w,1)[::-1]
    assert t.order(w,2)!=t.order(w,0)
    cmd=t.command(w,"direct","abc")
    assert cmd[:4]==[sys.executable,"-u","-m","examples.hybrid_mlx"]
    assert cmd[-2:]==["--direct","1"]
    assert "--save-dir" not in cmd and "--resume" not in cmd
    with pytest.raises(KeyError):
        t.command(w,"; echo not-allowed","abc")


@pytest.mark.parametrize("patch",[
    dict(methods=["other"]),dict(batch=0),dict(profile="1b"),dict(group=5),dict(seed=True),
    dict(context=2048),dict(repeats=1),dict(methods=["hybrid"]),dict(direct=[1]),
    dict(methods=["baseline"]),dict(command="anything"),dict(warmup=24)])
def test_saved_workload_whitelist(patch):
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root=Path(tmp)
        cfg=dict(t.DEFAULT,methods=["grouped"])
        a=SimpleNamespace(**dict.fromkeys(cfg),cpu=True,reuse=root,retune=None)
        path=root/"workload.json"
        env={"test":"A"}
        path.write_text(json.dumps(dict(identity=env,config=dict(cfg,**patch))))
        with pytest.raises((ValueError,TypeError,AttributeError)):
            t.workload(a,env)
        with pytest.raises(ValueError,match="mismatch"):
            t.workload(a,{"test":"B"})


def test_real_tiny_tune_reuse_and_restart():
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root=Path(tmp).resolve()
        def run(name,*args,success=True):
            out=root/name
            cmd=[sys.executable,"-B","-m","examples.tune_mlx","--cpu","--out",str(out),*map(str,args)]
            done=subprocess.run(cmd,cwd=t.ROOT,capture_output=True,text=True)
            assert (done.returncode==0)==success,done.stderr
            return out
        first=run("a","--steps",4,"--warmup",1,"--context",16,"--train",6)
        assert len(list(first.glob("r*-*.jsonl")))==6
        old=first/"checkpoints/step-00000006"
        assert (old/"manifest.json").is_file()
        # The runner re-scores evidence, never following a serialized command.
        (first/"selection.json").write_text('{"choice":"invalid","command":["ignored"]}')
        second=run("b","--reuse",first,"--goal","memory","--train",6,"--resume",old)
        assert (second/"checkpoints/step-00000012/manifest.json").exists()
        assert json.loads((second/"selection.json").read_text())["choice"] in ("baseline","grouped")
        run("a","--reuse",first,success=False)
        run("bad","--reuse",first,"--batch",2,success=False)
        run("cap","--reuse",first,"--max-peak-mib","0.001","--train",6,success=False)
        assert not (root/"cap/training.jsonl").exists()
        log=first/"r1-baseline.jsonl"
        events=[json.loads(line) for line in log.read_text().splitlines()]
        events[2]["corpus_sha256"]="wrong"
        log.write_text("".join(json.dumps(e)+"\n" for e in events))
        run("mismatch","--reuse",first,success=False)
