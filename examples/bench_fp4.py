"""Compare both-operand software FP4 against weight-only MLX, full steps."""
import argparse
from functools import partial
import json
import math
import platform
from pathlib import Path
import subprocess
import sys

import mlx.core as mx

from examples.bench_mlx import run
from mx6_mlx.fp4 import LAYERS, resolve_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="small integer oracle, explicitly CPU only")
    parser.add_argument("--check", action="store_true", help="run arithmetic tests before timing")
    parser.add_argument("--layers", nargs="+", choices=list(LAYERS), default=list(LAYERS))
    parser.add_argument("--precision", choices=["fp32", "bf16", "both"], default="bf16")
    parser.add_argument("--backward", choices=["strict", "mixed", "hadamard"], nargs="+", default=["strict"])
    parser.add_argument("--tiles", type=int, choices=[2, 4], nargs="+", default=[2])
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--max-ce-gap", type=float, default=.35)
    args = parser.parse_args()
    if (min(args.width, args.tokens, args.depth, args.steps, args.warmup) <= 0
            or args.width % 32 or args.tokens > 100000 or args.seed < 0
            or not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.max_ce_gap)
                    and args.max_ce_gap >= 0)):
        parser.error("invalid sizes, seed, learning rate or CE tolerance")
    if args.cpu and args.tiles != [2]:
        parser.error("tile comparisons require Metal")
    baseline, candidate = ("packed", "fp4_cpu") if args.cpu else ("metal", "metal_fp4")
    if args.cpu:
        mx.set_default_device(mx.cpu)
    elif mx.metal.is_available():
        mx.set_default_device(mx.gpu)
    try:
        resolve_ops(candidate)
    except RuntimeError as e:
        parser.error(str(e))
    if args.check:
        cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
               "tests_mlx/test_fp4.py"]
        if args.cpu:
            cmd.extend(["-k", "not metal_fp4"])
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)
    print(json.dumps(dict(config=vars(args), mlx=mx.__version__, os=platform.platform(),
                          device=str(mx.default_device()), hardware=mx.device_info(),
                          compute=candidate, token_unit="byte"), default=str), flush=True)
    failed = []
    for kind in args.layers:
        for dt in (("fp32", "bf16") if args.precision == "both" else [args.precision]):
            ref = run(args, kind, baseline, dt)
            if args.cpu:
                ref["peak_MiB"] = None
            for policy in args.backward:
                for tile in args.tiles:
                    factory = partial(LAYERS[kind], backward=policy, tile=tile)
                    trial = run(args, kind, candidate, dt, factory=factory)
                    if args.cpu:
                        trial["peak_MiB"] = None
                    gap = trial["valid_ce_after"] - ref["valid_ce_after"]
                    common = trial["common_ce_after"] - ref["common_ce_after"]
                    init = abs(trial["common_ce_before"] - ref["common_ce_before"])
                    trial.update(backward=policy, tile=tile if not args.cpu else None,
                                 dw_dtype=dt, speedup_vs_baseline=trial["tokens_per_second"] / ref["tokens_per_second"],
                                 ce_gap=gap, common_ce_gap=common, initial_common_gap=init,
                                 quality_ok=init < .02 and max(gap, common) <= args.max_ce_gap)
                    print(json.dumps({"baseline": ref, "candidate": trial}), flush=True)
                    if not trial["quality_ok"]:
                        failed.append((kind, dt, policy, tile))
    if failed:
        raise SystemExit(f"FP4 initial parity or held-out CE check failed: {failed}")


if __name__ == "__main__":
    main()
