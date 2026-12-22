"""Tune one fixed byte-LM workload and optionally launch actual training.

python -m examples.tune_mlx --cpu --arch moe --steps 6 --warmup 2 --out tiny-trials
python -m examples.tune_mlx --arch moe --profile 1b --batch 1 --context 128 --out trials
python -m examples.tune_mlx --reuse trials --train 500 --save-every 250 --out run500
python -m examples.tune_mlx --reuse trials --goal memory --max-peak-mib 1150

Output directories must be new. --reuse re-scores raw tuner logs, ignoring any
previous decision. --retune repeats the saved workload from scratch. The peak
cap filters measured MLX training peaks, not total system memory. Every real
run still goes through the original allocation and system pressure guards.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import mlx.core as mx

from examples.scale_sweep import finite, health
from examples.speed_mlx import (ROOT, PRECISION, PROFILES, check_contract, dimensions,
                                emit, host_stats)


BASE = "baseline"
DEFAULT = dict(arch="dense", profile="tiny", batch=1, context=128, seed=7,
               steps=24, warmup=4, group=1, repeats=3, direct=[])
MODULES = {BASE: "examples.scale_mlx", "paired": "examples.speed_mlx",
           "grouped": "examples.speed_mlx", "fused": "examples.speed_mlx",
           "hybrid": "examples.hybrid_mlx", "direct": "examples.hybrid_mlx"}


def identity(cpu):
    # Invalidate timing evidence after a change to the workload or kernels.
    files = [ROOT/"examples"/(x+".py") for x in
             ("decoder_mlx", "scale_mlx", "scale_runtime", "speed_mlx", "fast_decoder", "hybrid_mlx", "tune_mlx")]
    files.extend(sorted((ROOT/"mx6_mlx").glob("*.py")))
    return dict(version=1, cpu=cpu, precision=PRECISION, hardware=mx.device_info(),
                mlx=mx.__version__, os=platform.platform(),
                corpus=sha256((ROOT/"data/tinyshakespeare.txt").read_bytes()).hexdigest(),
                source=sha256(b"".join(sha256(f.read_bytes()).digest() for f in files)).hexdigest())


def workload(a, env):
    old = a.reuse or a.retune
    if old:
        f = old/"workload.json"
        if not f.is_file() or f.is_symlink() or f.stat().st_size > 16384:
            raise ValueError("invalid workload size")
        raw = json.loads(f.read_text())
        if set(raw) != {"identity","config"} or raw["identity"] != env:
            raise ValueError("device, code, precision or corpus mismatch")
        cfg = raw["config"]
        if set(cfg) != {*DEFAULT, "methods"} or any(getattr(a,k) is not None for k in cfg):
            raise ValueError("stored workloads cannot be overridden")
    else:
        cfg = {k: v if getattr(a,k) is None else getattr(a,k) for k,v in DEFAULT.items()}
        modes = ["grouped"] if cfg["arch"] == "dense" else ["fused","grouped","hybrid"]
        cfg["methods"] = a.methods or (modes + (["direct"] if cfg["direct"] else []))
    w = SimpleNamespace(**cfg, cpu=a.cpu, lr=.00015, adam_lr=.0006, val_batches=4)
    if (w.arch not in PROFILES or w.profile not in PROFILES[w.arch]
            or (a.cpu and w.profile != "tiny")
            or any(type(cfg[k]) is not int for k in DEFAULT if type(DEFAULT[k]) is int)
            or not 1 <= w.group <= 4 or not 3 <= w.repeats <= 7 or not 0 <= w.seed < 2**63
            or not 1 <= w.context <= 1024 or not 1 <= w.batch*w.context <= 2048
            or not 1 <= w.warmup <= w.steps-3 or w.steps > 100):
        raise ValueError("invalid workload or CPU profile")
    allowed = {"grouped","fused"} if w.arch == "dense" else set(MODULES)-{BASE}
    if (type(w.methods) is not list or not w.methods or not set(w.methods) <= allowed
            or len(set(w.methods)) != len(w.methods) or type(w.direct) is not list
            or bool(w.direct) != ("direct" in w.methods) or len(set(w.direct)) != len(w.direct)
            or any(type(i) is not int or i not in range(1,dimensions(w.arch,w.profile)["depth"],2)
                   for i in w.direct)):
        raise ValueError("invalid methods or direct banks")
    return w, cfg


def order(w, trial):
    methods = [BASE,*w.methods]
    i = trial//2 % len(methods)
    rotated = methods[i:] + methods[:i]
    return rotated[::-1] if trial % 2 else rotated


def choose(rounds, goal, cap):
    """Compare matched runs. Penalize timing noise with median absolute deviation."""
    if len(rounds) < 3 or any(r.keys() != rounds[0].keys() for r in rounds):
        raise ValueError("need at least three complete matched repetitions")
    finite(rounds)
    stats = {}
    for method in rounds[0]:
        rows = [r[method] for r in rounds]
        pairs = [(r[method],r[BASE]) for r in rounds]
        ratios = [x["rate"]/b["rate"] for x,b in pairs]
        mid = median(ratios)
        mad = median(abs(x-mid) for x in ratios)
        peak = max(x["peak"] for x in rows)
        reasons = []
        if cap is not None and peak > cap:
            reasons.append("absolute training peak")
        for x,b in pairs:
            if (abs(x["initial"]-b["initial"]) >= .02 or x["ce"] > b["ce"]+.15):
                reasons.append("held-out CE")
            if x["peak"] > 1.10*b["peak"]+8:
                reasons.append("relative training peak")
        stats[method] = dict(median_tokens_s=median(x["rate"] for x in rows),
                             worst_peak_MiB=peak, median_ratio=mid, mad_ratio=mad,
                             wins=sum(r > 1 for r in ratios), rejected=sorted(set(reasons)))
    eligible = [k for k,v in stats.items() if not v["rejected"]]
    if not eligible:
        return dict(choice=None, reason="no candidate within limits", stats=stats)
    if goal == "memory":
        best = min(eligible,key=lambda k:(stats[k]["worst_peak_MiB"],-stats[k]["median_tokens_s"]))
        reason = "lowest worst observed training peak"
    else:
        best = max(eligible,key=lambda k:stats[k]["median_ratio"]-stats[k]["mad_ratio"])
        reason = "largest median paired ratio minus MAD"
        if BASE in eligible and best != BASE:
            v = stats[best]
            if v["wins"] <= len(rounds)//2 or v["median_ratio"]-v["mad_ratio"] < 1.03:
                best, reason = BASE, "no repeatable 3% advantage"
    return dict(choice=best, reason=reason, stats=stats)


def command(w, method, digest, train=None):
    # All executable names and flags come from this module. Cached logs
    # never supply a command, a path, or a checkpoint destination.
    module = MODULES[method]
    cmd = [sys.executable,"-u","-m",module]
    for key in ("profile","batch","context","steps","warmup","seed","val_batches"):
        cmd.extend(["--"+key.replace("_","-"),str(getattr(w,key))])
    if w.cpu:
        cmd.append("--cpu")
    if method not in ("hybrid","direct"):
        cmd += ["--arch",w.arch]
    if method != BASE:
        cmd += ["--expect-sha256",digest]
    if module == "examples.speed_mlx":
        cmd += ["--run",method,"--groups",str(w.group)]
    else:
        cmd += ["--group",str(w.group)]
    if method == "direct":
        cmd += ["--direct",*map(str,w.direct)]
    if train:
        if train.resume:
            cmd += ["--resume",str(train.resume.resolve())]
        if not train.no_save:
            cmd += ["--save-dir",str(train.out/"checkpoints"),"--save-every",str(train.save_every)]
        cmd += ["--eval-every","50","--log-every","10"]
    return cmd


def check_meta(events, w, method, env, resume):
    device, guard, cfg = events[:3]
    if (cfg.get("method",BASE) != ("hybrid" if method=="direct" else method)
            or cfg.get("direct",[]) != (w.direct if method=="direct" else [])
            or cfg["resume"] != (str(resume.resolve()) if resume else None)
            or device["hardware"] != env["hardware"] or device["mlx"] != env["mlx"]
            or device.get("precision",PRECISION) != PRECISION
            or (method != BASE and cfg["compiled_adam"] is not True)):
        raise ValueError("incompatible run metadata")
    check_contract(w,w.arch,w.group,env["corpus"],dict(cfg,resume=None),device,guard)


def metrics(events, w, method, env, resume=None):
    finite(events)
    kinds = [e["event"] for e in events]
    if (kinds[:3] != ["device","memory_guard","config"] or kinds[-1:] != ["complete"]
            or kinds.count("ready") != 1 or kinds.count("complete") != 1 or "guard_stop" in kinds):
        raise ValueError("incomplete comparison run")
    check_meta(events,w,method,env,resume)
    start, end = events[kinds.index("ready")], events[-1]
    device = events[0]
    if ((not resume and start["step"] != 0) or end["step"] != start["step"]+w.steps or end["measured_steps"] != w.steps-w.warmup
            or end["train_seconds"] <= 0 or not math.isclose(end["tokens_per_second"],
            w.batch*w.context*(w.steps-w.warmup)/end["train_seconds"],rel_tol=1e-7)
            or not all(end["moved"][k] for k in ("b0.qkv",f"b{device['depth']-1}.o","head","embed","final"))
            or min(end["peak_MiB"],end["heldout_ce"],start["heldout_ce"],end["train_ce_mean"]) < 0):
        raise ValueError("invalid training metrics")
    if w.arch == "moe":
        banks = end["expert_tokens"]
        if (len(banks) != device["banks"] or any(sum(v)!=w.steps*w.batch*w.context for v in banks.values())
                or not any(v for k,v in end["moved"].items() if k.endswith(".down"))):
            raise ValueError("invalid MoE activity")
    return dict(rate=end["tokens_per_second"], initial=start["heldout_ce"],
                ce=end["heldout_ce"], peak=end["peak_MiB"], init_peak=start["init_peak_MiB"])


def trial(a, w, method, env, label, train=False):
    log = a.out/(label+".jsonl")
    if a.reuse and not train:
        original = a.reuse/log.name
        if not original.is_file() or original.is_symlink() or original.stat().st_size > 4*1024*1024:
            raise ValueError("oversized trial log")
        log.write_bytes(original.read_bytes())
        events = [json.loads(line) for line in log.read_text().splitlines()]
    else:
        if not a.cpu:
            health(host_stats(), a.swapouts)
        cmd = command(w,method,env["corpus"],a if train else None)
        emit("launch",method=method,log=log,steps=w.steps)
        events = []
        with log.open("xb") as out, (a.out/(label+".stderr")).open("xb") as err:
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=err) as p:
                try:
                    for raw in p.stdout:
                        out.write(raw)
                        out.flush()
                        e = json.loads(raw)
                        finite(e)
                        if e["event"] == "config":
                            check_meta([*events,e],w,method,env,a.resume if train else None)
                        if "swap_MiB" in e:
                            health(e,a.swapouts)
                        if train:
                            print(raw.decode().strip(),flush=True)
                            if (a.max_peak_mib and e["event"] in ("progress","complete")
                                    and e["peak_MiB"] > a.max_peak_mib):
                                raise MemoryError("training peak exceeds requested limit")
                        if not train or e["event"] != "progress":
                            events.append(e)
                except BaseException:
                    p.terminate()
                    raise
            if p.returncode:
                raise RuntimeError(f"{label} exited {p.returncode}. Inspect {log} and stderr")
        if not a.cpu:
            health(host_stats(),a.swapouts)
    return metrics(events,w,method,env,a.resume if train else None)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu",action="store_true",help="tiny only, no Metal performance claims")
    p.add_argument("--out",type=Path)
    old=p.add_mutually_exclusive_group()
    old.add_argument("--reuse",type=Path,help="re-score raw tuner evidence from this directory")
    old.add_argument("--retune",type=Path,help="repeat the identical saved workload")
    p.add_argument("--arch",choices=PROFILES)
    p.add_argument("--profile",choices=PROFILES["moe"])
    p.add_argument("--methods",choices=sorted(set(MODULES)-{BASE}),nargs="+")
    p.add_argument("--direct",type=int,nargs="+",help="also evaluate fixed direct MoE banks")
    for key in ("batch","context","steps","warmup","group","seed","repeats"):
        p.add_argument("--"+key,type=int,help=f"probe {key} (default {DEFAULT[key]})")
    p.add_argument("--expect-sha256")
    p.add_argument("--goal",choices=("speed","memory"),default="speed")
    p.add_argument("--max-peak-mib",type=float)
    p.add_argument("--train",type=int,help="additional real updates after selection")
    p.add_argument("--train-warmup",type=int,default=5)
    p.add_argument("--resume",type=Path)
    p.add_argument("--save-every",type=int,default=0,help="default saves only the final checkpoint")
    p.add_argument("--no-save",action="store_true")
    a=p.parse_args()
    if (a.train is not None and not 0 <= a.train_warmup < a.train
            or a.save_every < 0 or (a.save_every and a.no_save)
            or ((a.resume or a.save_every or a.no_save) and not a.train)
            or (a.max_peak_mib is not None and not 0 < a.max_peak_mib < math.inf)):
        p.error("invalid training duration, checkpoint options or memory cap")
    if not a.cpu and not mx.metal.is_available():
        p.error("requires Apple Metal or explicit --cpu")
    if a.cpu:
        mx.set_default_device(mx.cpu)
    env = identity(a.cpu)
    if a.expect_sha256 and a.expect_sha256 != env["corpus"]:
        p.error("corpus digest mismatch")
    w,cfg=workload(a,env)
    a.swapouts = None if a.cpu else host_stats()["swapouts"]
    if a.out:
        a.out=a.out.resolve()
        a.out.mkdir(parents=True,exist_ok=False)
    else:
        a.out=Path(tempfile.mkdtemp(prefix="tune-",dir=Path.cwd()))
    (a.out/"workload.json").write_text(json.dumps(dict(identity=env,config=cfg),indent=2))
    emit("workload",out=a.out,config=cfg,identity=env)
    rounds=[]
    for i in range(w.repeats):
        row={}
        for method in order(w,i):
            result=trial(a,w,method,env,f"r{i+1}-{method}")
            emit("measurement",repeat=i+1,method=method,**result)
            row[method]=result
        rounds.append(row)
    decision=choose(rounds,a.goal,a.max_peak_mib)
    decision.update(goal=a.goal, max_peak_mib=a.max_peak_mib, rounds=rounds)
    (a.out/"selection.json").write_text(json.dumps(decision,indent=2))
    emit("selection",**decision)
    if not decision["choice"]:
        raise SystemExit(3)
    if a.train:
        train=SimpleNamespace(**dict(vars(w),steps=a.train,warmup=a.train_warmup))
        result=trial(a,train,decision["choice"],env,"training",True)
        emit("training_finished",method=decision["choice"],**result)


if __name__=="__main__":
    main()
