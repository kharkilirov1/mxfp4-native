"""Series 03 for the Apple VM. Run from the repository root after the 1b tests.

  python -u -m examples.scale_sweep
  python -u -m examples.scale_sweep --long --output series03
  python -u -m examples.scale_sweep --arch moe --long 100

The default probes Dense, then MoE, in separate scale_grid processes. Each
gets 8 steps including 2 warmups, B1 x 128, seed 7 and group 1. The first
memory-only preflight refusal ends that ladder. Runtime pressure, swap,
invalid metrics or any other error stops the series. No guard is relaxed.
--long starts fresh runs after both ladders, on the largest passing size
above 1b per architecture. Only a renewed preflight refusal allows stepping
down to a smaller passing size. A probe does not prove sustained capacity.

Share only OUTPUT/logs. Raw JSONL stdout, stderr, exit codes, profile records
and series.jsonl stay there. Checkpoints stay under OUTPUT/checkpoints, at
250 and the final step if disk permits, final only or none otherwise.
--output must not exist. Exit 0 means the requested runs completed, 3 means
no eligible size for at least one architecture, 1 means a safety/error stop.
"""
import argparse
import ast
import json
import math
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile

from examples.scale_runtime import host_stats, MiB


SIZES = ("1.25b", "1.5b", "1.75b", "2b", "2.25b", "2.5b", "3b")
ROOT = Path(__file__).resolve().parents[1]


def health(stats, baseline):
    if (stats["swap_MiB"] != 0 or stats["swapouts"] != baseline or
            stats["available_MiB"] < 640):
        raise RuntimeError(f"swap or memory pressure {stats}")


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite JSON metric")
    if isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            finite(item)


def checkpoint_steps(steps, state_mib, free_bytes):
    # Extra room for headers and rounding, plus 1 GiB for OS and logs.
    slots = (free_bytes // MiB - 1024) // math.ceil(1.05 * state_mib + 16)
    if slots < 1:
        return []
    return [250, steps] if steps > 250 and slots >= 2 else [steps]


def validate(events, code, record, baseline):
    kinds = [e["event"] for e in events]
    if code == 3 and kinds == ["device", "guard_stop"]:
        match = re.fullmatch(r"preflight refused (\d+) MiB with (\{.*\})", events[-1]["reason"])
        if match and int(match[1]) == events[0]["need_MiB"]:
            report = ast.literal_eval(match[2])
            health(report, baseline)
            if report["limit_MiB"] < int(match[1]):
                record["limit_MiB"] = report["limit_MiB"]
                return "preflight_refused"
    if (code or kinds[:3] != ["device", "memory_guard", "config"] or
            "guard_stop" in kinds or kinds.count("ready") != 1 or
            kinds.count("complete") != 1 or kinds[-1] != "complete"):
        raise RuntimeError(f"child exit {code}, events {kinds[-3:]}")
    device, guard, config = events[:3]
    end = events[-1]
    steps, warmup = record["steps"], record["warmup"]
    expected = dict(arch=record["arch"], profile=record["profile"], backend="metal",
                    batch=1, context=128, group=1, seed=7, steps=steps, warmup=warmup)
    if any(config[k] != v for k, v in expected.items()) or config["resume"] is not None:
        raise ValueError("wrong child configuration")
    if (end["step"] != steps or end["measured_steps"] != steps - warmup or
            end["tokens_per_second"] <= 0 or end["heldout_ce"] < 0 or
            end["train_ce_mean"] < 0 or end["peak_MiB"] > guard["limit_MiB"]):
        raise ValueError("incomplete or invalid result")
    keys = ["b0.qkv", f"b{device['depth']-1}.o", "embed", "head", "final"]
    if not all(end["moved"][k] for k in keys):
        raise ValueError("missing parameter movement")
    if record["arch"] == "moe":
        banks = end["expert_tokens"]
        if (not banks or len(banks) != device["banks"] or
                any(sum(counts) != 128*steps for counts in banks.values())):
            raise ValueError("incomplete expert routing")
    saved = [e["step"] for e in events if "checkpoint" in e]
    if saved != record["checkpoint_steps"]:
        raise ValueError(f"unexpected checkpoint steps {saved}")
    record.update(limit_MiB=guard["limit_MiB"], tokens_per_second=end["tokens_per_second"],
                  heldout_ce=end["heldout_ce"], peak_MiB=end["peak_MiB"])
    return "passed"


def execute(cmd, stem, record, baseline):
    events = []
    with (stem.parent/(stem.name+".stdout.txt")).open("xb") as out, (
            stem.parent/(stem.name+".stderr.txt")).open("xb") as err:
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=err) as child:
            try:
                for raw in child.stdout:
                    out.write(raw)
                    out.flush()
                    event = json.loads(raw)
                    finite(event)
                    if "swap_MiB" in event:
                        health(event, baseline)
                    kind = event["event"]
                    if kind == "device":
                        for k in ("total_params", "active_per_token", "state_est_MiB", "need_MiB"):
                            record[k] = event[k]
                    if kind in ("progress", "complete", "guard_stop"):
                        print(stem.name, raw.decode().strip(), flush=True)
                    events.append(event)
                child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                record["exitcode"] = child.returncode
                with (stem.parent/(stem.name+".exitcode.txt")).open("x") as f:
                    print(child.returncode, file=f)
    return validate(events, child.returncode, record, baseline)


def trial(root, arch, size, baseline, steps=None, state_mib=None):
    phase = "long" if steps else "probe"
    stem = root/"logs"/f"{arch}_{size}_{phase}"
    health(host_stats(), baseline)
    free = shutil.disk_usage(root).free
    if free < 512 * MiB:
        raise OSError("insufficient free disk for sweep logs")
    saves = checkpoint_steps(steps, state_mib, free) if steps else []
    warmup = 5 if steps else 2
    cmd = [sys.executable, "-u", "-m", "examples.scale_grid", "--arch", arch,
           "--profile", size, "--steps", str(steps or 8), "--warmup", str(warmup),
           "--context", "128", "--batch", "1", "--group", "1", "--seed", "7",
           "--eval-every", "50", "--log-every", "10" if steps else "2"]
    if saves:
        cmd.extend(["--save-dir", str(root/"checkpoints"/stem.name),
                    "--save-every", str(saves[0])])
    rec = dict(arch=arch, profile=size, phase=phase, steps=steps or 8, warmup=warmup,
               checkpoint_steps=saves, command=cmd, exitcode=None, status="aborted")
    print("Starting", stem.name, "checkpoint steps", saves, flush=True)
    try:
        result = execute(cmd, stem, rec, baseline)
        health(host_stats(), baseline)
        rec["status"] = result
        return rec
    except BaseException as exc:
        rec["error"] = str(exc)
        raise
    finally:
        with (root/"logs"/(stem.name+".profile.json")).open("x") as f:
            json.dump(rec, f, indent=2)
        with (root/"logs"/"series.jsonl").open("a") as f:
            print(json.dumps(rec), file=f)
        print(stem.name, rec["status"], "exit", rec["exitcode"], flush=True)


def sweep(root, arches, long_steps):
    first = host_stats()
    baseline = first["swapouts"]
    health(first, baseline)
    passed = {arch: [] for arch in arches}
    sustained = {}
    for arch in arches:
        for size in SIZES:
            rec = trial(root, arch, size, baseline)
            if rec["status"] == "preflight_refused":
                break
            passed[arch].append(rec)
    if long_steps:
        for arch in arches:
            for probe in reversed(passed[arch]):
                rec = trial(root, arch, probe["profile"], baseline, long_steps, probe["state_est_MiB"])
                if rec["status"] == "passed":
                    sustained[arch] = rec["profile"]
                    break
    summary = dict(probes={k: [r["profile"] for r in v] for k, v in passed.items()},
                   long_steps=long_steps, long_passed=sustained)
    with (root/"logs"/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary), flush=True)
    return 0 if all(passed.values()) and (not long_steps or len(sustained) == len(arches)) else 3


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, help="new directory (default unique series03-* in cwd)")
    p.add_argument("--arch", choices=("both", "dense", "moe"), default="both")
    p.add_argument("--long", nargs="?", type=int, const=500, metavar="STEPS",
                   help="also train the best passing size for 6 to 500 steps (default 500)")
    a = p.parse_args()
    if a.long is not None and not 6 <= a.long <= 500:
        p.error("--long requires 6 to 500 steps")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        p.error("requires native macOS arm64")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        if a.output:
            root = a.output.absolute()
            root.mkdir(parents=True, exist_ok=False)
        else:
            root = Path(tempfile.mkdtemp(prefix="series03-", dir=Path.cwd()))
        (root/"logs").mkdir()
        print("Series logs", root/"logs", flush=True)
        arches = ("dense", "moe") if a.arch == "both" else (a.arch,)
        return sweep(root, arches, a.long)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Series stopped: {exc!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
