# Per-workload MLX selection and training

Run from the repository root in the MLX 0.33 environment used for the scale
runner. Keep all decoder, speed and hybrid modules. No existing entry point
or method default changes. A trial trains all layers. Only `--train` starts
the requested final run and writes model checkpoints.

## First checks

```sh
python -m pytest -q tests_mlx/test_tune.py
python -m examples.tune_mlx --cpu --arch moe --steps 6 --warmup 2 --out smoke
python -m examples.tune_mlx --arch moe --profile tiny --steps 8 --warmup 2 --out metal-smoke
```

CPU mode is restricted to tiny and exercises the portable arithmetic oracle.
Its choice does not transfer to Metal. On a new Apple device, run the
Metal regression suites in MLX_SPEED.md and test_hybrid_mlx.py first.

## Fixed-shape measurement

```sh
H=a29d649defa42cc30feade39d794c74a4f54c23e7dac87b44ed9b9e3f20da95b
python -u -m examples.tune_mlx --expect-sha256 "$H" --arch dense --profile 1b --batch 1 --context 128 --steps 24 --warmup 4 --repeats 3 --out dense-b1
python -u -m examples.tune_mlx --expect-sha256 "$H" --arch moe --profile 1b --batch 1 --context 128 --steps 24 --warmup 4 --repeats 3 --out moe-b1
```

That hash pins the CRLF corpus of the original VM. If the checkout uses
different bytes, omit the pin for an independent calibration. The matched
trials always require the same bytes, profile, group, seed, batch, context,
learning rates, validation shape, precision and environment. New batch sizes,
context lengths, group sizes, model widths, depth or hardware require fresh
measurements. There is no automatic increase of batch, group or context.

Example of why this matters. In the supplied 24-step opt-02 measurements
on Apple Paravirtual GPU, the Dense grouped path measured 422 vs 368 bytes/s
at B1 and 489 vs 525 at B2. MoE fused measured 471 vs 319 at B1 and 525 vs
514 at B2. Those are single observations under changing VM load. They are
not used as a lookup table or as evidence for another run.

* Dense compares baseline and grouped. Here grouped uses the paired Compact
  update on ordinary GEMMs. Explicit `--methods grouped fused` also tests
  the register-resident dot variant, which may be slow on long reductions.
* MoE compares baseline, fused, grouped and hybrid. Hybrid uses the original
  update for shared matrices and fused expert banks. Grouped retains BF16
  segmented dW and can use more memory. `--methods fused hybrid` selects a
  smaller search while keeping baseline. `paired` is an optional diagnostic.
* Add `--direct 13` to the default MoE search to also test hybrid with block
  13 handled separately. With an explicit method list include `direct`.
  Use this only for observed skew. Each direct bank adds a host count read
  and keeps separate matrices. A single selected expert gets all current
  tokens without sorting. Mixed assignments still use the current router.
  No previous assignments govern a new step.

Each repeat uses fresh processes and the same initial seed. Orders reverse
in pairs, with a rotation between pairs. Three to seven repeats are allowed.
Times include complete synchronous training steps after warmup. Check the
individual rates and loss curves. Repeated timing with one seed does not
measure generalization across seeds. A short screen is not proof of long-run
stability or sustained speed. Only one sweep should load the device at a time.

For every matched repetition, initial held-out CE must differ by less than
0.02 and final CE must not exceed the matched baseline by more than 0.15.
The training peak must be at most 110% of baseline plus 8 MiB. These are
screening tolerances. The speed score is the median paired throughput ratio
minus its median absolute deviation. When baseline is feasible, a challenger
must win a strict majority and clear 1.03 on this score. Otherwise baseline
is kept. `--goal memory` minimizes the worst measured training peak among
eligible methods, breaking ties by median throughput. A cap can disqualify
baseline too. If no method is eligible, exit 3 and do not start training.

`--max-peak-mib` is an eligibility limit on measured MLX training peak.
All probes still run under the original scale guard and may exceed this
optional screening limit. The final training run stops on a reported excess.
This check is periodic and excludes initialization and non-MLX allocations.
It is not a hard OS memory quota. Current MLX estimates, memory limits,
host pressure and swap checks stay in force for every subprocess. An actual
runtime or guard failure stops the sweep. No other method is tried after
a system safety stop.

## Reuse evidence and run training

```sh
python -u -m examples.tune_mlx --reuse moe-b1 --goal memory --max-peak-mib 1150 --out moe-lowmem
python -u -m examples.tune_mlx --reuse moe-b1 --train 500 --save-every 250 --out run500
python -u -m examples.tune_mlx --reuse moe-b1 --train 500 --resume run500/checkpoints/step-00000500 --save-every 250 --out run1000
python -u -m examples.tune_mlx --retune moe-b1 --out moe-repeat
```

Alternatively add `--train 500` directly to a fresh tuning command. Training
starts from the fixed seed or an explicitly named compatible checkpoint,
never the last probe. Steps are additional updates including five timing
warmups by default. Use `--train-warmup` to change that count. A final
checkpoint is saved by default unless `--no-save` is supplied. Check disk
space before long runs. Keep the same evidence, goal and cap when resuming
to retain the same numerical path. A new scoring objective can change it.

Use a new output directory for each command. `workload.json` pins config,
device properties, OS, MLX, source and data. `rN-method.jsonl` files and
stderr hold the raw probes. `selection.json` records metrics, exclusions,
the decision and its reason. The actual training log is `training.jsonl`.
Only local tuner outputs of the same version are supported for reuse.
`--reuse` validates raw trials and recomputes the decision, ignoring any
old selection or command. `--retune` repeats the stored measurements from
scratch. Neither imports executable commands, checkpoint paths or training
lengths. Metadata and consistency checks cannot authenticate fabricated
measurements or distinguish two machines with identical reported specs.
Use fresh calibration on another physical machine or after load changes.
