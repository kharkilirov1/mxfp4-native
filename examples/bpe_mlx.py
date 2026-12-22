"""Full-step BPE decoder benchmark. See docs/MLX_BPE.md."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

# Must be set before the first MLX SDPA VJP in this process.
os.environ.setdefault("MLX_SDPA_VJP_BLOCK", "512")

import mlx.core as mx
import numpy as np

from examples.bpe_decoder import (ADAM_LR, BALANCE, HEAD_GAIN, LR, SHARD, VOCAB,
                                  LanguageModel, dimensions, embed_gain)
from examples.prepare_bpe import digest
from examples.scale_mlx import emit
from examples.scale_runtime import Guard, MiB, memory


def estimate(s, t, sdpa):
    d, n, heads = s["width"], s["depth"], s["heads"]
    # Include the packed E8M0 scale, residual, per-row EMA, keys and padding.
    packed = s["total_params"] - s["adam_params"]
    state = packed*.80 + 12*s["adam_params"]
    # One materialized initializer, ragged bank stack, or one rematerialized
    # block. Old and new packed panels, dW and a contiguous copy are budgeted.
    initializer = max(4*d*d, SHARD*d)*56
    boundaries = n*t*d*2 + 32*t*s["banks"]
    logits = t*VOCAB*2
    replay = t*d*128 + (36 if s["banks"] else 12)*d*d*5
    attention = heads*min(t, sdpa)**2*8 + heads*t*64*24
    # Peak of shard-local softmax, dX or combined dW with FP32 scatter.
    head = SHARD*(24*t + 16*d) + t*d*32
    reserve = 512*MiB
    need = state + max(initializer, boundaries + logits + max(replay + attention, head)) + reserve
    return dict(need_MiB=int(np.ceil(need/MiB)), budget_MiB={k:round(v/MiB, 2) for k,v in
                dict(state=state, initializer=initializer, boundaries=boundaries,
                     logits_or_dz=logits, block=replay, sdpa=attention, head=head, reserve=reserve).items()})


def read_corpus(root, real):
    meta = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    tok = root/"tokenizer.json"
    if (meta["format"] != "mx6-bpe-v1" or meta["dtype"] != "<u2" or meta["vocab_size"] != VOCAB
            or digest(tok) != meta["tokenizer_sha256"]):
        raise ValueError("invalid BPE manifest or tokenizer checksum")
    tokenizer = json.loads(tok.read_text(encoding="utf-8"))
    model = tokenizer["model"]
    if (model["type"] != "BPE" or tokenizer["pre_tokenizer"]["type"] != "ByteLevel"
            or sorted(model["vocab"].values()) != list(range(VOCAB))
            or len(model["merges"]) != VOCAB - 256 or tokenizer.get("added_tokens")):
        raise ValueError("expected a 32768-piece byte-level BPE")
    arrays = []
    for split in ("train", "valid"):
        record = meta["splits"][split]
        path = root/(split+".bin")
        if path.stat().st_size != 2*record["tokens"] or digest(path) != record["sha256"]:
            raise ValueError(f"{split} token checksum or length mismatch")
        text = root/(split+".txt")
        if text.exists() and (text.stat().st_size != record["bytes"] or digest(text) != record["text_sha256"]):
            raise ValueError(f"{split} text checksum or length mismatch")
        ids = np.memmap(path, mode="r", dtype="<u2")
        if ids.max() >= VOCAB:
            raise ValueError("out-of-range token ID")
        arrays.append(ids)
    tr, va = [meta["splits"][s] for s in ("train", "valid")]
    if tr["sha256"] == va["sha256"] or tr["text_sha256"] == va["text_sha256"]:
        raise ValueError("identical train and validation splits")
    if real and tr["bytes"] < 10_000_000:
        raise ValueError("use a larger training corpus for 1b")
    return meta, *arrays


def windows(train, valid, a):
    t = a.context
    reserve = 2048*a.warmup
    required = reserve + a.tokens
    if len(train) <= required or len(valid) <= 2048 or (a.profile == "1b" and len(train) < 10*required):
        raise ValueError("insufficient distinct tokens for warmup, measurements and validation")
    start = int(np.random.default_rng(a.seed).integers(reserve, len(train)-a.tokens))
    targets = train[start+1:start+a.tokens+1]
    def chunks(seq, lo, end):
        return [mx.array(np.array(seq[i:i+t+1], dtype=np.int32)) for i in range(lo, end, t)]
    batches = chunks(train, start-t*a.warmup, start+a.tokens)
    heldout = chunks(valid, 0, 2048)
    mx.eval(batches, heldout)
    return batches, heldout, dict(first_target=start+1, targets_sha256=sha256(targets).hexdigest(),
                                  heldout_targets_sha256=sha256(valid[1:2049]).hexdigest())


def movement(model, initial):
    changed = {k:v != initial[k] for k,v in model.fingerprints().items()}
    for name in ("first", "last", "table"):
        if not (changed[name] or changed[name+".acc"]):
            raise RuntimeError(f"no MX6 update for {name}")
        if model.spec["profile"] == "1b" and model.step >= 4 and not changed[name]:
            raise RuntimeError(f"visible codes did not change for {name}")
    if not changed["norm"] or not changed["final"]:
        raise RuntimeError("missing RMSNorm updates")
    for j, counts in enumerate(model.usage):
        if not changed[f"router{j}"]:
            raise RuntimeError("missing router update")
        moved = []
        for i, count in enumerate(counts):
            k = f"bank{j}.e{i}"
            update = changed[k] or changed[k+".acc"]
            if update and not count:
                raise RuntimeError(f"idle expert changed in {k}")
            moved.append(update)
        if not any(moved):
            raise RuntimeError(f"no active expert updated in bank {j}")
    return changed


def run(a):
    if a.profile == "1b" and (a.cpu or a.context not in (512, 1024, 2048)):
        raise ValueError("1b requires Metal and context 512, 1024 or 2048")
    if (a.context < 1 or 2048 % a.context or a.tokens < a.context or a.tokens % a.context
            or not 1 <= a.warmup <= 32 or not 0 <= a.seed < 2**31 or a.log_every < 1
            or a.tokens > 1_048_576 or a.tokens//a.context > 4096):
        raise ValueError("use a divisor of 2048, a positive multiple of it and 1..32 warmup steps")
    sdpa = int(os.environ["MLX_SDPA_VJP_BLOCK"])
    if sdpa not in (256, 512, 1024) or any("MLX_SDPA_VJP_"+k in os.environ for k in ("BQ", "BK")):
        raise ValueError("use MLX_SDPA_VJP_BLOCK=256, 512 or 1024 without BQ/BK overrides")
    spec = dimensions(a.arch, a.profile)
    plan = estimate(spec, a.context, sdpa)
    emit("plan", **spec, **plan, context=a.context, sdpa_vjp_block=sdpa,
         measured_steps=a.tokens//a.context, measured_tokens=a.tokens, warmup=a.warmup)
    if a.plan:
        return
    if a.cpu:
        mx.set_default_device(mx.cpu)
    elif mx.__version__.split(".")[:2] != ["0", "33"]:
        raise RuntimeError("memory plan checked for MLX 0.33.x. Use mlx==0.33.0")
    emit("device", mlx=mx.__version__, os=platform.platform(), hardware=mx.device_info())
    meta, train, valid = read_corpus(a.data, a.profile=="1b")
    batches, heldout, positions = windows(train, valid, a)
    del train, valid
    guard = Guard(a.cpu, plan["need_MiB"])
    emit("memory_guard", **guard.report)
    if guard.report.get("swap_MiB", 0):
        raise MemoryError("pre-existing swap in use")
    emit("config", **spec, **positions, corpus=meta, manifest_sha256=digest(a.data/"manifest.json"),
         seed=a.seed, lr=LR, adam_lr=ADAM_LR, balance=BALANCE, batch=1, context=a.context,
         attention_shape=[1,spec["heads"],a.context,64], sdpa_vjp_block=sdpa, causal=True,
         precision="bf16 QMM, fp32 CE/RMS/Adam", backend="cpu-packed" if a.cpu else "metal",
         projections="grouped", experts="fused top1/4" if spec["banks"] else None,
         tying="MX6 shared", head_gain=HEAD_GAIN, embed_gain=embed_gain(spec["width"]),
         remat="block with saved dispatch", shard_rows=SHARD, warmup=a.warmup,
         measured_tokens=a.tokens, steps=len(batches), heldout_tokens=2048)
    def inspect():
        now = guard.check()
        if now.get("swap_MiB", 0):
            raise MemoryError(f"swap activity {now}")
        return now

    def evaluate():
        ce = sum(model.batch(seq, False) for seq in heldout)/len(heldout)
        mx.synchronize()
        inspect()
        return ce

    mx.reset_peak_memory()
    init = time.perf_counter()
    model = LanguageModel(spec, a.seed, guard)
    mx.synchronize()
    init_seconds = time.perf_counter()-init
    init_peak = memory()["peak_MiB"]
    mx.clear_cache()
    baseline = evaluate()
    initial = model.fingerprints()
    model.check_finite()
    emit("ready", heldout_ce=baseline, init_seconds=init_seconds, init_peak_MiB=init_peak,
         state_bytes=model.state_bytes, **memory(), **inspect())
    mx.reset_peak_memory()
    measured = ce_sum = warmup = 0.
    started = time.perf_counter()
    for i, seq in enumerate(batches, 1):
        tic = time.perf_counter()
        ce = model.batch(seq, True)
        mx.synchronize()
        elapsed = time.perf_counter() - tic
        stats = inspect()
        if i > a.warmup:
            measured += elapsed
            ce_sum += ce
        else:
            warmup += elapsed
        last = i == len(batches)
        if i in (1,a.warmup) or i % a.log_every == 0 or last:
            model.check_finite()
            n = max(i-a.warmup, 0)
            report = dict(step=i, measured_steps=n, measured_tokens=n*a.context, all_tokens=i*a.context,
                          step_seconds=elapsed, warmup_seconds=warmup, train_seconds=measured,
                          tokens_per_second=n*a.context/measured if n else None,
                          train_ce=ce, train_ce_mean=ce_sum/n if n else None,
                          wall_seconds=time.perf_counter()-started, expert_tokens=model.usage.tolist(),
                          **memory(), **stats)
            if last:
                if not np.all(model.usage.sum(axis=1)==i*a.context):
                    raise RuntimeError("expert token accounting mismatch")
                report["moved"] = movement(model, initial)
                report["train_peak_MiB"] = report["peak_MiB"]
                report["heldout_ce"] = evaluate()
                report["heldout_delta"] = report["heldout_ce"]-baseline
                report["init_peak_MiB"] = init_peak
                report["process_peak_MiB"] = max(init_peak, memory()["peak_MiB"])
                report["final_host"] = inspect()
            emit("complete" if last else "progress", **report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", choices=["dense","moe"], default="dense")
    p.add_argument("--profile", choices=["tiny","1b"], default="tiny")
    p.add_argument("--cpu", action="store_true", help="tiny only")
    p.add_argument("--data", type=Path, default=Path("wiki32"))
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--tokens", type=int, default=32768, help="measured targets excluding warmup")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--log-every", type=int, default=4)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    try:
        run(args)
    except MemoryError as exc:
        emit("guard_stop", reason=str(exc))
        raise SystemExit(3)
    except Exception as exc:
        emit("failed", reason=str(exc))
        raise


if __name__ == "__main__":
    main()
