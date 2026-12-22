"""Series 03 orchestration tests. No model, Metal device or large allocations."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

from examples import scale_sweep as s


OK = dict(available_MiB=4700, swap_MiB=0, swapouts=0)


@pytest.fixture
def output(monkeypatch):
    monkeypatch.setattr(s, "host_stats", lambda: OK)
    monkeypatch.setattr(s.shutil, "disk_usage", lambda _: SimpleNamespace(free=40*1024*s.MiB))
    with tempfile.TemporaryDirectory(dir=".") as d:
        path = Path(d).absolute()
        (path/"logs").mkdir()
        yield path


def simulate(monkeypatch, outcome):
    # Exercise actual subprocess pipes, file names, status codes and parsing.
    execute = s.execute

    def child(cmd, stem, rec, baseline):
        assert cmd[:4] == [sys.executable, "-u", "-m", "examples.scale_grid"]
        assert "--cpu" not in cmd
        opts = dict(zip(cmd[4::2], cmd[5::2]))
        steps, warmup = int(opts["--steps"]), int(opts["--warmup"])
        phase, arch, profile = rec["phase"], opts["--arch"], opts["--profile"]
        assert (steps, warmup) == ((500, 5) if phase == "long" else (8, 2))
        assert int(opts["--context"]) == 128 and int(opts["--batch"]) == 1
        assert int(opts["--log-every"]) == (10 if phase == "long" else 2)
        assert opts["--eval-every"] == "50"
        if phase == "long":
            assert opts["--save-every"] == "250"
            assert Path(opts["--save-dir"]).parent == stem.parent.parent/"checkpoints"
        status = outcome(arch, profile, phase)
        events = [dict(event="device", depth=2, banks=int(arch == "moe"), need_MiB=3000,
                       total_params=1200000000, active_per_token=600000000, state_est_MiB=975)]
        if status == "refused":
            info = dict(OK, limit_MiB=2800)
            events.append(dict(event="guard_stop", reason=f"preflight refused 3000 MiB with {info}"))
            code = 3
        else:
            events.extend([dict(event="memory_guard", limit_MiB=3900, **OK),
                           dict(event="config", arch=arch, profile=profile, backend="metal", batch=1,
                                context=128, group=1, seed=7, steps=steps, warmup=warmup, resume=None),
                           dict(event="ready", heldout_ce=5.4, **OK)])
            if status == "pressure":
                events.append(dict(event="guard_stop", reason="memory pressure or new swap activity"))
                code = 3
            else:
                for step in rec["checkpoint_steps"][:-1]:
                    events.append(dict(event="progress", step=step, checkpoint="fixture"))
                last = dict(event="complete", step=steps, measured_steps=steps-warmup, peak_MiB=1400,
                            tokens_per_second=100., heldout_ce=2.7, train_ce_mean=2.8,
                            moved=dict.fromkeys(["b0.qkv", "b1.o", "embed", "head", "final"], True),
                            expert_tokens={"b1.": [steps*32]*4}, **OK)
                if phase == "long":
                    last["checkpoint"] = "fixture"
                if status == "nan":
                    last["heldout_ce"] = float("nan")
                if status == "swap":
                    last["swapouts"] = 1
                if status != "truncated":
                    events.append(last)
                code = 4 if status == "exception" else 0
        text = "".join(json.dumps(event) + "\n" for event in events)
        program = "import sys; print('test child',file=sys.stderr); sys.stdout.write(sys.argv[1]);sys.exit(int(sys.argv[2]))"
        return execute([sys.executable, "-c", program, text, str(code)], stem, rec, baseline)

    monkeypatch.setattr(s, "execute", child)


def test_two_ladders_and_long_fallback(output, monkeypatch):
    def outcome(arch, profile, phase):
        if phase == "long":
            return "refused" if profile == "1.5b" else "passed"
        limit = "1.75b" if arch == "dense" else "1.5b"
        return "refused" if profile == limit else "passed"
    simulate(monkeypatch, outcome)
    assert s.sweep(output, ("dense", "moe"), 500) == 0
    logs = output/"logs"
    records = [json.loads(line) for line in (logs/"series.jsonl").read_text().splitlines()]
    assert [(r["arch"], r["profile"], r["phase"]) for r in records] == [
        ("dense", "1.25b", "probe"), ("dense", "1.5b", "probe"), ("dense", "1.75b", "probe"),
        ("moe", "1.25b", "probe"), ("moe", "1.5b", "probe"),
        ("dense", "1.5b", "long"), ("dense", "1.25b", "long"), ("moe", "1.25b", "long")]
    assert (logs/"dense_1.75b_probe.exitcode.txt").read_text().strip() == "3"
    assert (logs/"moe_1.25b_long.stderr.txt").read_text().strip() == "test child"
    assert json.loads((logs/"moe_1.25b_long.stdout.txt").read_text().splitlines()[-1])["step"] == 500
    assert json.loads((logs/"summary.json").read_text())["long_passed"] == {"dense": "1.25b", "moe": "1.25b"}
    assert not list(logs.rglob("*.safetensors"))


@pytest.mark.parametrize("bad", ["pressure", "exception", "nan", "swap", "truncated"])
def test_stop_entire_series_on_error(output, monkeypatch, bad):
    simulate(monkeypatch, lambda *args: bad)
    with pytest.raises((RuntimeError, ValueError)):
        s.sweep(output, ("dense", "moe"), 500)
    logs = output/"logs"
    assert len(list(logs.glob("*.stdout.txt"))) == 1
    assert json.loads((logs/"dense_1.25b_probe.profile.json").read_text())["status"] == "aborted"


def test_all_refused_no_long(output, monkeypatch):
    simulate(monkeypatch, lambda *args: "refused")
    assert s.sweep(output, ("dense", "moe"), 500) == 3
    assert not list((output/"logs").glob("*_long.*"))


def test_probe_only_and_disk(output, monkeypatch):
    simulate(monkeypatch, lambda *args: "passed")
    assert s.sweep(output, ("dense",), None) == 0
    assert len(list((output/"logs").glob("*.stdout.txt"))) == 7
    assert s.checkpoint_steps(500, 1000, 4000*s.MiB) == [250, 500]
    assert s.checkpoint_steps(500, 1000, 2300*s.MiB) == [500]
    assert s.checkpoint_steps(500, 1000, 1550*s.MiB) == []
    assert s.checkpoint_steps(250, 1000, 5000*s.MiB) == [250]
    with pytest.raises(FileExistsError):
        s.trial(output, "dense", "1.25b", 0)
