# MX6 decoder training and memory probes

Use the same native arm64 Python environment as MLX_METAL.md (target MLX
0.33.0). Run from the project root. Each command starts a fresh process.
Only a completed measurement on that machine establishes a working size.
A plan, successful initialization or one optimizer step is insufficient.

## Stage 1

```sh
python -m examples.scale_mlx --device
python -m examples.scale_mlx --profile tiny
python -m examples.scale_mlx --arch moe --profile tiny
python -m examples.scale_mlx --profile 540m --steps 8 --log-every 2
python -m examples.scale_mlx --profile 1b --steps 8 --log-every 2
```

Read each result before advancing. Stop on `guard_stop`, new swap activity,
an exception, non-finite metrics, missing updates or declining available RAM.
Require a final `complete` event. Record the device, model size, measured
steps, peak, active and available MiB and held-out CE. Inspect a longer run
before claiming sustained training. Include the context, batch and architecture
with every reported limit. Check disk space before writing large checkpoints.

Default comparable shape is batch 1, context 128, 128 next-byte predictions
per step, seed 7. The first two of eight updates warm up Metal. JSON lines
report cumulative train-only tokens/s after warmup, including data selection,
router dispatch, backprop, updates and synchronization. Evaluation, diagnostics
and checkpoint I/O are outside that timer. wall_seconds includes earlier logging
and checkpoints, excluding startup and work after the current timestamp.
peak_MiB covers MLX allocation since the ready event, including warmup and
intermediate validation. init_peak_MiB is recorded separately. MLX counters
exclude some OS and driver memory. Host metrics apply to the entire VM.

## Parameter counts and probes

All profiles have head dimension 64, FFN width 4d, independent weights, and
256 byte classes. Dense and MoE profiles with the same label can have different
width and depth. The CLI prints exact total and per-token parameter counts,
including both 256xd tables by convention. Across a batch more than one expert
may run. Per-token counts include one selected expert per bank.

| Profile | Dense d x depth | Dense parameters | Estimated need MiB, 1 x 128 | Entry point |
|---|---|---:|---:|---|
| 540m | 1536 x 19 | 538,765,824 | 1648 | scale_mlx |
| 750m | 1536 x 27 | 765,282,816 | 2150 | scale_grid |
| 1b | 2048 x 20 | 1,007,765,504 | 2561 | scale_mlx |
| 1.25b | 2048 x 25 | 1,259,444,224 | 3076 | scale_grid |
| 1.5b | 2048 x 30 | 1,511,122,944 | 3590 | scale_mlx |
| 1.75b | 2048 x 35 | 1,762,801,664 | 4105 | scale_grid |
| 2b | 2048 x 40 | 2,014,480,384 | 4619 | scale_mlx |
| 2.25b | 2048 x 45 | 2,266,159,104 | 5134 | scale_grid |
| 2.5b | 2048 x 50 | 2,517,837,824 | 5648 | scale_grid |
| 3b | 2560 x 38 | 2,989,949,440 | 6363 | scale_mlx |

`scale_grid` also accepts all ordinary profiles and the same flags. Use
`--plan` to inspect any configuration without constructing a model. Plan mode
does not grant memory approval. Recheck `--device` after the previous process
exits. Leave additional margin if system load or earlier peak figures fluctuate.

```sh
python -m examples.scale_grid --profile 750m --plan
python -m examples.scale_grid --profile 750m --log-every 2
python -m examples.scale_grid --profile 1.25b --log-every 2
python -m examples.scale_mlx --profile 1.5b --log-every 2
python -m examples.scale_mlx --arch moe --profile 540m --log-every 2
python -m examples.scale_mlx --arch moe --profile 1b --log-every 2
```

For example, MoE 540m has 554,263,552 total and 277,439,488 active parameters
per token. MoE 1b has 1,020,114,432 total and 510,506,496 active. Compare
contexts with a fixed token count, then vary tokens per step. Use the same
successful size for all runs, reducing it if necessary. Longer context also
changes the prediction task and the validation windows.

```sh
python -m examples.scale_mlx --profile 540m --context 64  --batch 2 --steps 20
python -m examples.scale_mlx --profile 540m --context 128 --batch 1 --steps 20
python -m examples.scale_mlx --profile 540m --context 128 --batch 2 --steps 20
python -m examples.scale_mlx --profile 540m --context 256 --batch 1 --steps 20
```

## Sustained run and continuation

The split is contiguous 90/10 on the original Tiny Shakespeare bytes. Each
input uses T bytes and predicts the next T shifted by one. No window straddles
the split. Train starts are sampled from (seed, absolute step). Four fixed
held-out batches are spread over the suffix by default. Increase `--val-batches`
for a better estimate. CE is in nats per byte. This short corpus repeats on
long runs and cannot establish general LM quality.

After a stable short probe, estimate duration from measured step_seconds.
Use short chunks if the session has a timeout. The example below targets
500 cumulative updates in two runs. Reuse the same profile, shape, seed, rates
and backend, and resume from a completed directory. A new invocation's
`--steps` counts additional updates including its own timing warmup.

```sh
python -u -m examples.scale_mlx --profile 540m --steps 100 --warmup 5 --log-every 5 --eval-every 25 --save-dir ckpt540 --save-every 50 > run-001.jsonl
python -u -m examples.scale_mlx --profile 540m --steps 400 --warmup 5 --log-every 10 --eval-every 50 --save-dir ckpt540 --save-every 100 --resume ckpt540/step-00000100 > run-002.jsonl
python -u -m examples.scale_mlx --profile 540m --steps 500 --warmup 5 --save-dir ckpt540 --save-every 100 --resume ckpt540/step-00000500 > run-003.jsonl
```

Checkpoints contain every packed code, scale, remainder, RMS and per-projection
rounding key, plus the FP32 parameters, both Adam moments, step, configuration
and corpus SHA-256. No dropout is used. Shards are written by block to a
temporary directory and renamed on completion. Existing checkpoints are
never overwritten or pruned. Budget about 0.41 GiB per 540m Dense checkpoint
or 0.75 GiB per 1b checkpoint plus working space. CPU restart tests compare
all state arrays. GPU kernels may have different numerical reduction orders.

## Implementation and guard

* Each block has pre-RMSNorm, QKV and output projections, RoPE, causal SDPA,
  residuals scaled by 1/sqrt(depth), a second pre-RMSNorm and GELU FFN.
  Hidden projections use BF16 MLX QMM on Compact MXFP4 with integrator=3
  and the existing Metal optimizer. BF16 dW is temporary. Embedding, norms,
  router and independent output head have FP32 master parameters and Adam.
* Every second MoE block routes each token to exactly one of four FFNs.
  It multiplies by the selected softmax probability so CE trains the router.
  A separate 0.01 Switch-style balancing term averages across banks. Reported
  train and held-out CE exclude this term. One count read per bank synchronizes
  the device. Empty experts skip forward, backward, RNG and update. Sorting and
  inverse sorting restore token order. Counts are cumulative per run.
* Each initializer is materialized independently. MLX builds a lazy backward
  graph and evaluates updated packed states in reverse groups of `--group`
  decoder blocks (default 1). Activations still scale with depth. There is
  no persistent full-network dW list. Timing includes one complete synchronized
  step at a time. Increasing group can trade memory for fewer barriers.
* The host guard requires macOS vm_stat and sysctl. Budget is the minimum of
  70% physical RAM, 90% recommended working set and free plus reclaimable
  inactive pages minus 768 MiB. Reclaimable pages are capped at file-backed
  pages. The estimate includes initialization, two states, activation and
  attention scratch, one group's dW and a margin. The MLX cache is capped
  at 128 MiB. New swapouts, swap growth over 8 MiB, available memory below
  640 MiB or excessive peak cause a stop (exit 3). Monitor between steps
  and during initialization. This is a conservative estimate and periodic
  check. Concurrent host allocations or a transient peak can still exceed
  expectations. MLX's allocation guideline cannot guarantee zero swap.
* Check real early and late projection state movement, auxiliary updates and
  at least one routed first-bank expert on completion. A combined packed
  fingerprint can change through the signed remainder before a code moves.
  Training state finiteness is checked at logs, validation and checkpoints.

Portable tests and CPU tiny probes:

```sh
python -m pytest -q -s -p no:cacheprovider tests_mlx/test_scale.py
python -m examples.scale_mlx --cpu --steps 8
python -m examples.scale_mlx --cpu --arch moe --steps 8
```
