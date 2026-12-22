# MXFP4 training on Apple silicon

Run from the repository root with a native arm64 Python on an Apple silicon
Mac. The Mac runner refuses CPU fallback. It assumes MLX defaults to GPU.
Use an isolated environment, for example with Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "mlx==0.33.0" numpy pytest torch
python -m examples.verify_mlx_mac --quick
python -m examples.verify_mlx_mac --repeat 3
```

The runner prints the device and MLX version, runs the MLX suite and a compact
smoke test, then measures two workloads. The first compares reference, packed
and Metal on 1024 tokens. The second adds fused dW at 32 tokens. Quick mode
reduces width and steps. Check skipped tests. PyTorch is required for the
original parity checks. A CPU smoke run uses the following commands instead.

```sh
python -m pytest -q tests_mlx
python -m examples.bench_mlx --candidate packed --width 128 --tokens 128
```

## Training and restart

```python
import mlx.core as mx
import mlx.nn as nn
from mx6_mlx import MX6Linear, MX6BlockLinear, LG6Linear

def model():
    return nn.Sequential(
        MX6Linear(1024, 512, integrator=3, compact_state=True, backend="metal", sr_seed=5),
        nn.GELU(),
        LG6Linear(512, 256, headroom=2., mu=.9, backend="metal", sr_seed=6))

net = model()
x = mx.random.normal((128, 1024)).astype(mx.bfloat16)
loss_fn = lambda m, a: mx.mean(mx.square(m(a).astype(mx.float32)))
loss, grads = nn.value_and_grad(net, loss_fn)(net, x)
mx.eval(loss, grads, net.parameters())
net.save_weights("step.safetensors")
restored = model()
restored.load_weights("step.safetensors")
```

Each layer registers frozen public buffers and a trainable zero-gradient
`tap`. Explicit `mx.value_and_grad` with `layer(x, layer._token)` still works.
There is one training forward per backward. Call `eval()` for measurement and
`train()` to resume. The VJP captures pre-update array handles without
copying weight data or synchronizing the host. Avoid changing state during
a step. Attribute rebinding raises and indexed writes cannot change the
captured product or its update. Use assignment or load_state_dict to replace
LG indices. Treat arrays obtained through raw dictionaries as read-only.

For repeatable continuation use a distinct `sr_seed` for each layer. The key
adds eight bytes per layer. Both standard MLX and custom state dictionaries
include it. Default `sr_seed=None` preserves legacy global RNG semantics and
does not save a random stream. Recreate the same configuration, precision,
backend and schedule before loading. Save the data iterator and other RNGs
separately. The compact 25-byte block blob from `pack_state()` contains only
codes, residual and scale. It omits RMS and random state. Use full checkpoints
for training. Old standard MLX files missing private weights cannot restore
the lost data. Custom checkpoints retain their previous names and layouts.

## Compute and state

* `reference` is the default. It uses dense decoded weights for comparison.
* `packed` uses MLX quantized_matmul for forward and dX with the original
  packed rows and a portable MLX update.
* `metal` uses these same products, MLX GEMM for dW and a custom Metal
  update per layer. BF16 activations keep dW in BF16 until the kernel.
  RMS and updates use FP32. For widths through 4096 threads retain the
  direction between passes, avoiding a second dW or EMA read. Larger widths
  reread dW. Threefry2x32 rounding uses device keys and counters, including
  independent LG index and momentum streams.
* `metal_fused` additionally computes dW inside the update for at most
  64 flattened tokens and input widths through 4096. Each thread accumulates
  its dot products in FP32. No dense dW is allocated in that path. Larger
  shapes use the regular Metal GEMM path. This is an experimental option.
  Measure on the target machine before selecting it. Reduction order and
  BF16 rounding can change individual stochastic decisions.

Input widths are positive multiples of 32. Metal assumes 32-lane SIMD groups.
Use FP32 inputs or BF16 on compatible hardware. Only first-order eager
training is supported.

* Compact MX6 uses E2M1, E8M0 per 32 and signed two-bit remainders biased
  by 2 in memory. Accelerated modes require integrator=3, row RMS and
  frozen scales. Additional feedback or second moments use the reference.
* MX6BlockLinear shares an 11-bit accumulator across 32 weights. The scale
  byte holds five exponent bits and three high accumulator bits. Use
  C_block in 1..2048. The custom loader accepts dense and packed codes.
* LG6 uses the Memory Native lg6_fp4_h2 fine grid with 57 points (k=6,
  m=4), E4M3 per 16, one tensor scale and INT4 momentum with BF16 scales
  per 32. RMS uses the unrounded EMA. QMM scales its operand before the
  product to reduce intermediate overflow. The deployed nibble cache is
  rebuilt after load and costs 0.5 bytes/weight. This subset uses n=1,
  plain EMA, no Nesterov, sparse accumulation or scale refresh.

## Measurements

```sh
python -m examples.bench_mlx --candidate metal --width 1024 --tokens 1024 --steps 50
python -m examples.bench_mlx --candidate all --width 1024 --tokens 32 --steps 50
```

One token is one predicted byte of data/tinyshakespeare.txt given four
context bytes. This is a multilayer classifier with fixed random features.
The same seed sets initialization, batches and per-layer rounding streams.
Timing covers lookup, forward, GELU, cross-entropy, backward to the first
input and every update. Warmup and validation are excluded. Asynchronous
steps are synchronized at both timing boundaries. Peak MiB is the MLX
allocator peak including resident arrays, reported on Metal only.

Each JSON record reports throughput and held-out cross-entropy. Candidates
include ratios to the same-precision reference, FP32 reference and packed
baseline. Outside timing, the runner checks for finite losses, RMS changes
in each layer and changes in weight or accumulator state excluding RNG keys.
It allows an initial CE gap below 0.02 and at most 0.15 final regression
against both references. A very short run can legitimately fail the movement
gate if all counters round to zero. Increase steps in that case.

The torch comparison used Memory Native research/mxfp4-native-no-state at
77b0734. The project copy also bounds large carries before narrowing. See
tests_mlx/test_training_state.py and tests_mlx/test_lg6_parity.py. CPU tests
cannot establish Metal compilation, peak memory or throughput.
