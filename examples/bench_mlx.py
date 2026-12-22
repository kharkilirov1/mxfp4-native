"""Full training step on Tiny Shakespeare. One byte is one token."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mx6_mlx import LG6Linear, MX6BlockLinear, MX6Linear

LAYERS = {
    "compact": (MX6Linear, dict(compact_state=True, integrator=3)),
    "block": (MX6BlockLinear, dict(C_block=32)),
    "lg6": (LG6Linear, dict(headroom=2., mu=.9)),
}


def fingerprints(layers):
    """Outside timing, retain digests only. RNG/tap changes cannot pass this gate."""
    def digest(t):
        if t.dtype == mx.bfloat16:
            t = mx.view(t, mx.uint16)
        return hashlib.sha256(np.ascontiguousarray(t)).digest()

    result = []
    for l in layers:
        fields = l.state_dict()
        keys = (("idx", "momentum", "mscale") if isinstance(l, LG6Linear) else
                ("_codes", "_acc_low", "_scale_byte") if isinstance(l, MX6BlockLinear)
                else ("_codes_packed", "_acc_packed"))
        result.append((digest(fields["v_rms"]), tuple(digest(fields[k]) for k in keys)))
    return result


def run(args, kind, backend, precision, *, factory=None):
    gc.collect()
    mx.clear_cache()
    mx.random.seed(args.seed)
    dt = mx.bfloat16 if precision == "bf16" else mx.float32
    cls, opts = LAYERS[kind]
    if factory is not None:
        cls = factory
    # Identical weights, four-byte context features and target order in each arm.
    widths = [args.width] * args.depth + [256]
    layers = [cls(i, o, backend=backend, lr=args.lr, sr_seed=args.seed + j + 1, **opts)
              for j, (i, o) in enumerate(zip(widths, widths[1:]))]
    features = mx.random.normal((256, args.width // 4)).astype(dt)
    corpus = (Path(__file__).resolve().parents[1] / "data/tinyshakespeare.txt").read_bytes()
    byte = np.frombuffer(corpus, dtype=np.uint8)
    windows = np.lib.stride_tricks.sliding_window_view(byte, 5)
    split = int(.9 * len(byte))
    rng = np.random.default_rng(args.seed)
    starts = rng.integers(0, split - args.tokens - 4, args.steps + args.warmup)
    batches = [mx.array(windows[i:i + args.tokens].copy(), mx.int32)
               for i in [*starts, split]]
    tokens = tuple(layer._token for layer in layers)

    def state():
        states = [l.state_dict() for l in layers]
        if kind == "lg6" and backend != "reference":
            states.extend(l._deployed for l in layers)
        return states

    def objective(a, tokens, targets):
        for j, layer in enumerate(layers):
            a = layer(a, tokens[j])
            if j < len(layers) - 1:
                a = nn.gelu(a)
        return nn.losses.cross_entropy(a.astype(mx.float32), targets, reduction="mean")

    def inputs(batch):
        return features[batch[:, :4]].reshape(args.tokens, args.width)

    def validation(common=False):
        for layer in layers:
            layer.eval()
        a, y = inputs(batches[-1]), batches[-1][:, 4]
        if common:
            for j, layer in enumerate(layers):
                a = layer.common_readout(a)
                if j < len(layers) - 1:
                    a = nn.gelu(a)
            loss = float(nn.losses.cross_entropy(a.astype(mx.float32), y, reduction="mean"))
        else:
            loss = float(objective(a, tokens, y))
        for layer in layers:
            layer.train()
        return loss

    train = mx.value_and_grad(objective, argnums=(0, 1))

    def step(batch):
        loss, (dx, _) = train(inputs(batch), tokens, batch[:, 4])
        # Force the first dX too, plus ALL lazy optimizer outputs.
        return loss, dx, state()

    mx.eval(features, batches, tokens, state())
    initial = validation()
    paired = all(hasattr(l, "common_readout") for l in layers)
    initial_common = validation(True) if paired else initial
    mx.random.seed(args.seed + 1)
    for batch in batches[:args.warmup]:
        mx.eval(*step(batch))
    before = fingerprints(layers)
    mx.synchronize()
    mx.reset_peak_memory()
    start = time.perf_counter()
    losses = []
    for batch in batches[args.warmup:-1]:
        result = step(batch)
        losses.append(result[0])
        mx.async_eval(*result)
    mx.eval(*result)
    mx.synchronize()
    seconds = time.perf_counter() - start
    peak = mx.get_peak_memory()
    after = fingerprints(layers)
    if any(old[0] == new[0] for old, new in zip(before, after)):
        raise RuntimeError(f"{kind}/{backend}: at least one row RMS buffer did not update")
    moved = sum(old[1] != new[1] for old, new in zip(before, after))
    if not moved:
        raise RuntimeError(f"{kind}/{backend}: no weight or accumulator movement; increase steps or lr")
    final = validation()
    final_common = validation(True) if paired else final
    mean = float(mx.mean(mx.stack(losses)))
    if not all(map(math.isfinite, [initial, mean, final, initial_common, final_common])):
        raise FloatingPointError((kind, backend, precision))
    return dict(layer=kind, backend=backend, dtype=precision, seconds=seconds,
                layers_moved=moved, depth=len(layers),
                tokens_per_second=args.tokens * args.steps / seconds,
                peak_MiB=peak / 2**20 if mx.metal.is_available() else None,
                valid_ce_before=initial, valid_ce_after=final, train_ce_mean=mean,
                common_ce_before=initial_common, common_ce_after=final_common,
                readout_ce_delta=final - final_common)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", nargs="+", choices=LAYERS, default=list(LAYERS))
    p.add_argument("--candidate", choices=["metal", "packed", "metal_fused", "all"], default="metal")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-ce-gap", type=float, default=.15)
    args = p.parse_args()
    if args.lr <= 0 or not math.isfinite(args.lr) or args.max_ce_gap < 0:
        p.error("positive finite lr and nonnegative tolerance required")
    if args.candidate != "packed":
        if not mx.metal.is_available():
            p.error("Metal unavailable. Use --candidate packed for a CPU smoke test.")
        mx.set_default_device(mx.gpu)
    if (args.width % 32 or min(args.width, args.tokens, args.steps, args.warmup, args.depth) < 1
            or args.tokens > 100000):
        p.error("positive sizes, width multiple of 32, tokens <= 100000 required")
    print(json.dumps(dict(config=vars(args), mlx=mx.__version__, os=platform.platform(),
                          device=str(mx.default_device()), hardware=mx.device_info()), default=str))
    candidates = ["packed"]
    if args.candidate != "packed":
        candidates.append("metal")
    if args.candidate in ("metal_fused", "all"):
        if args.tokens > 64 or args.width > 4096:
            p.error("metal_fused comparison requires tokens <= 64 and width <= 4096")
        candidates.append("metal_fused")
    failed = []
    for kind in args.layers:
        for precision in ("fp32", "bf16"):
            ref = run(args, kind, "reference", precision)
            print(json.dumps(ref), flush=True)
            if precision == "fp32":
                baseline = ref
            for candidate in candidates:
                fast = run(args, kind, candidate, precision)
                if candidate == "packed":
                    packed_rate = fast["tokens_per_second"]
                fast["speedup_vs_packed"] = fast["tokens_per_second"] / packed_rate
                fast["speedup_same_dtype"] = fast["tokens_per_second"] / ref["tokens_per_second"]
                fast["speedup_vs_fp32"] = fast["tokens_per_second"] / baseline["tokens_per_second"]
                fast["ce_gap_vs_fp32"] = fast["valid_ce_after"] - baseline["valid_ce_after"]
                fast["quality_ok"] = (abs(fast["valid_ce_before"] - ref["valid_ce_before"]) < .02
                                      and fast["ce_gap_vs_fp32"] <= args.max_ce_gap
                                      and fast["valid_ce_after"] <= ref["valid_ce_after"] + args.max_ce_gap)
                print(json.dumps(fast), flush=True)
                if not fast["quality_ok"]:
                    failed.append((kind, candidate, precision))
    if failed:
        raise SystemExit(f"CE check failed: {failed}")


if __name__ == "__main__":
    main()
