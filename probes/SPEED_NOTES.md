# Training benchmark

Run `python probes/bench_train_step.py --help` for current flags.
Keep width, batch, sequence length, precision and warm-up fixed across runs.
Report eager and compiled results separately. Native FP4 instructions require
hardware support. A decoded matrix product can execute in higher precision.

Inspect the per-arm status before comparing timings. The combined step includes
backward updates and the optimizer for ordinary dense parameters. Phase timing
and profiler runs can introduce synchronization overhead. Use wall-clock step
throughput for comparisons and the profiler only for attribution.

See [evaluation protocol](../docs/EVALUATION.md).
