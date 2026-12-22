# Comparing the optional MX6 training paths

Run these entry points from the project root with MLX 0.33.0. The original
`examples.scale_mlx` and `examples.scale_grid` entry points remain unchanged.
The new code uses packed MXFP4 weights and BF16 matrix operands at the
activation and gradient boundaries, with FP32 optimizer statistics and Adam.
It uses programmable Metal kernels and MLX QMM. There is no hardware FP4
MMA claim. All speed claims require complete steps on the target device.

## Correctness first

```sh
python -m examples.speed_mlx --cpu --check --methods grouped --steps 8
python -m pytest -q tests_mlx/test_panel_storage.py
python -u -m examples.speed_mlx --check --profile tiny --steps 12 --methods paired grouped fused
```

The first two commands are portable tiny checks. The third requires Apple
Metal. The CPU worker follows the grouped graph and a portable per-expert
update oracle. It does not measure Metal throughput or the fused kernel.
The Mac tests compare both directions against decoded weights, test dW and
the paired update against the original optimizer with exactly representable
inputs, and exercise mixed, tail and idle expert assignments. They check
router gradient from CE alone, restoration and the next step. CPU storage
tests check panel aliasing and the one post-step read of dispatch counts.

## Equal-work full-step comparison

Run one architecture at a time. The corpus in the series 02 measurements
was 1,155,394 bytes including CRLF. Git may check out LF (1,115,394 bytes,
SHA-256 beginning 86c4e6aa9db7). They give different examples, split points,
routing and checkpoint metadata. Do not rewrite the data in place. Require
the original digest when comparing to series 02. For another corpus version
omit the flag and compare only to a newly measured same-corpus baseline.
The runner always checks the actual corpus hash and run configuration of
each subprocess, including the group-specific guard estimate.

```sh
H=a29d649defa42cc30feade39d794c74a4f54c23e7dac87b44ed9b9e3f20da95b
python -u -m examples.speed_mlx --expect-sha256 "$H" --arch dense --profile 1b --batch 1 --context 128 --groups 1 --steps 24 --warmup 4 --log-every 4 --methods grouped > dense24.jsonl 2> dense24.err
python -u -m examples.speed_mlx --expect-sha256 "$H" --arch moe --profile 1b --batch 1 --context 128 --groups 1 --steps 24 --warmup 4 --log-every 4 --methods paired grouped fused > moe24.jsonl 2> moe24.err
python -m examples.bench_moe_mlx --profile 1b --steps 20 --warmup 4
```

Each comparison runs the original baseline with group 1 in a fresh process.
Each selected method/group runs in another fresh process. Inspect the
`comparison` records, measured tokens/s, peak memory, startup time, loss,
`moved` and expert counts. `best_measured` includes the baseline among the
eligible choices. A candidate with initial CE difference >= 0.02, final CE
worse by more than 0.15 or peak above 110% of baseline plus 8 MiB is rejected.
These are short-run screening thresholds. They do not establish training
quality. Each subprocess additionally applies the independent scale guard
before allocation and at runtime. Guard failures end the comparison.
The peak counter includes warmup and intermediate validations. Initializer
peak and startup time are separate. Timed steps include data preparation,
forward, backward, all optimizer updates and device synchronization. Input
tokens are bytes. Logs, validation and checkpoint I/O are outside timing.

* `paired` uses the new paired update for the shared projections, with original
  routing and expert processing. On Dense it duplicates `grouped` and is omitted
  from sweeps. The compiled Adam update can be disabled with `--eager`.
* `grouped` adds sorted GPU top-1 dispatch and grouped dX/forward to MoE.
  One 32-lane SIMD group constructs a stable permutation, inverse, sorted
  expert IDs and five offsets. The router still computes its own differentiable
  probability and balancing loss. Each sorted token is processed once per
  projection. MLX gather_qmm receives only sorted RHS indices, permitting
  the right-sorted matrix path. There is one compact count-vector read for
  all banks after training, in place of one mid-forward read per bank.
  Standard dense projections use a BF16 GEMM. Expert dW uses segmented_mm
  on [start,end) intervals over the sorted inputs. A 1b MoE bank produces
  72 MiB of logical BF16 dW output per projection at d=1536, even when
  three segments are empty. Inactive expert state is copied unchanged.
* `fused` uses the same GPU grouping and evaluates the two row dots inside
  the update kernel for expert matrices. The temporary dW output is eliminated.
  The saved gradients are rounded at the same BF16 boundary before RMS.
  Dot accumulation order may differ from GEMM. The extra arithmetic can be
  slower, especially on skewed assignments. On Dense this option applies to
  all hidden matrices and is primarily useful as a tiny diagnostic.
* The paired update computes two separate row RMS reductions and reuses both
  words of one Threefry counter for rows R/2 apart. The counter sequence,
  stochastic rounding, scale, keys and signed remainder format are unchanged.
  Layer state is stored in contiguous banks and exposed as split views to
  ordinary checkpoint code. Initialization and restore precede bank creation.
  There is no per-step stack of four weight matrices or [4,tokens,width]
  expansion. Group barriers retain the configured upper bound on queued
  blocks. The last group can overlap Adam. No second training step is queued.

The isolated benchmark uses both [32,32,32,32] and [128,0,0,0] at 128 tokens.
It times dispatch, up projection, dX, materialized dW and full FFN bank
separately with explicit evaluation. The full-bank measurement includes
both projections, GELU, gate, loss direction, router gradient, dX and
optimizer. It excludes attention, embedding and application of Adam. The
forward read count refers to explicit host transfers in this implementation.
It is not a driver-level trace. Peak above active is measured by MLX. Logical
dW size counts bytes produced by the projection and need not equal peak.

## Bounded tuning and continuation

Only after a passing group 1 trial, try `--groups 1 2` with the same method,
shape and data. Groups are limited to 1 through 4. Try `--batch 2 --context 64`
against `--batch 1 --context 128` for the same number of tokens, then
`--batch 2 --context 128` if the guard permits. Context changes the task.
Do not compare the losses to another shape's baseline. The CLI does not
automatically enable a candidate in production.

For a sustained trial, use the best validated method and group. The following
example assumes grouped passed. For the series 02 split schedule, first run
100 updates and then another 400 with a fresh timing warmup. Use a new
checkpoint directory. Archive only logs unless weights are explicitly needed.

```sh
python -u -m examples.speed_mlx --expect-sha256 "$H" --arch moe --profile 1b --run grouped --groups 1 --steps 100 --warmup 5 --log-every 10 --eval-every 50 --save-dir ck-moe > moe100.jsonl
python -u -m examples.speed_mlx --expect-sha256 "$H" --arch moe --profile 1b --run grouped --groups 1 --steps 400 --warmup 5 --log-every 10 --eval-every 50 --resume ck-moe/step-00000100 --save-dir ck-moe --save-every 250 > moe400.jsonl
```

The ordinary scale runner and the optional runner can read the same model
checkpoints. Keep method and group fixed for reproducible comparisons.
Report combined measured tokens divided by combined train_seconds. Include
both startup times separately. If a short-run candidate loses on speed,
quality or memory, keep the existing baseline.
