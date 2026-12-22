"""Run six fixed-budget Metal jobs in fresh processes with external host monitoring.

python -m examples.bpe_series --data wiki32 --out wiki-runs
python -m examples.bpe_series --data wiki32 --out probes --tokens 2048 --warmup 1

Run from the repository root. A stop, swap activity or invalid measurement ends
the series. The final summary contains only successful jobs. Use bpe_mlx to
repeat a single cell. Never pool results with different corpus or target hashes.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

from examples.scale_runtime import host_stats
from examples.scale_sweep import finite, health


def verify(events, arch, t, tokens, warmup, base):
    finite(events)
    kinds = [e["event"] for e in events]
    if (kinds[:5] != ["plan","device","memory_guard","config","ready"] or
            kinds[-1] != "complete" or any(k != "progress" for k in kinds[5:-1])):
        raise ValueError("incomplete BPE trial")
    plan, device, guard, cfg, ready = events[:5]
    end = events[-1]
    for e in [guard, ready, *events[5:], end["final_host"]]:
        health(e,base)
    expected = dict(arch=arch, profile="1b", context=t, batch=1, vocab=32768,
                    seed=7, backend="metal", warmup=warmup, measured_tokens=tokens,
                    steps=tokens//t+warmup, heldout_tokens=2048, causal=True)
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError("inconsistent run configuration")
    if (end["measured_tokens"] != tokens or end["all_tokens"] != tokens+warmup*t
            or end["step"] != expected["steps"] or end["measured_steps"] != tokens//t
            or end["train_seconds"] <= 0 or end["warmup_seconds"] <= 0
            or not math.isclose(tokens/end["train_seconds"], end["tokens_per_second"])
            or min(ready["heldout_ce"],end["heldout_ce"],end["train_ce_mean"]) < 0
            or max(end["process_peak_MiB"],ready["peak_MiB"],plan["need_MiB"]) > guard["limit_MiB"]):
        raise ValueError("invalid token budget, timing, CE or memory")
    counts = end["expert_tokens"]
    if len(counts) != (8 if arch=="moe" else 0) or any(
            len(c)!=4 or min(c)<0 or sum(c)!=end["all_tokens"] for c in counts):
        raise ValueError("incorrect expert accounting")
    identity = {k:cfg[k] for k in ("manifest_sha256","targets_sha256","heldout_targets_sha256",
                "first_target","seed","precision","lr","adam_lr","sdpa_vjp_block","tying","remat")}
    identity.update(device=device["hardware"], mlx=device["mlx"])
    return identity, dict(arch=arch, context=t, measured_tokens=tokens, warmup=warmup,
        tokens_per_second=end["tokens_per_second"], train_seconds=end["train_seconds"],
        wall_seconds=end["wall_seconds"], init_peak_MiB=end["init_peak_MiB"],
        train_peak_MiB=end["train_peak_MiB"], heldout_before=ready["heldout_ce"],
        heldout_after=end["heldout_ce"], total=cfg["total_params"], active=cfg["active_per_token"])


def launch(cmd, stem, base):
    health(host_stats(), base)
    path = stem.with_suffix(".jsonl")
    with path.open("xb") as out, stem.with_suffix(".stderr.txt").open("xb") as err:
        with subprocess.Popen(cmd,stdout=out,stderr=err) as proc:
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        health(host_stats(),base)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                stem.with_suffix(".exitcode.txt").write_text(str(proc.returncode)+"\n")
    health(host_stats(),base)
    if proc.returncode:
        raise RuntimeError(f"{path} stopped with exit {proc.returncode}. Inspect raw logs.")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data",type=Path,default=Path("wiki32"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tokens",type=int,default=32768)
    p.add_argument("--warmup",type=int,default=4)
    args = p.parse_args()
    if platform.system()!="Darwin" or platform.machine()!="arm64":
        p.error("requires arm64 macOS")
    if args.tokens%2048 or not 2048 <= args.tokens <= 1048576 or not 1<=args.warmup<=32:
        p.error("use a multiple of 2048 and 1..32 warmup steps")
    args.out.mkdir(parents=True)
    base = host_stats()["swapouts"]
    reference = None
    with (args.out/"summary.jsonl").open("x",encoding="utf-8") as log:
        for t in (512,1024,2048):
            for arch in ("dense","moe"):
                cmd = [sys.executable,"-u","-m","examples.bpe_mlx","--arch",arch,"--profile","1b",
                       "--data",str(args.data.resolve()),"--context",str(t),"--tokens",str(args.tokens),
                       "--warmup",str(args.warmup),"--seed","7"]
                stem = args.out/f"{arch}_{t}"
                print("Starting",stem,flush=True)
                events = launch(cmd,stem,base)
                identity, result = verify(events,arch,t,args.tokens,args.warmup,base)
                if reference is not None and identity != reference:
                    raise ValueError("target range, corpus, settings or device changed")
                reference = identity
                print(json.dumps(dict(command=cmd,**identity,**result)),file=log,flush=True)
                print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
