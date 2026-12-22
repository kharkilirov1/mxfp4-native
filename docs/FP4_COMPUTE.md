# Both-operand FP4 training (experimental)

Run from the project root in the MLX environment used by MLX_METAL.md.
The first command is the Apple GPU gate. The second exercises the portable
oracle on CPU and excludes Metal tests. One token is a predicted byte.

```sh
python -m examples.bench_fp4 --check --precision both --width 128 --tokens 128 --steps 30
python -m examples.bench_fp4 --cpu --check --width 128 --tokens 128 --steps 30
```

For a full-step comparison on the target GPU, run the mixed policy first.
The second command reproduces the original strict backward for diagnosis.

```sh
python -m examples.bench_fp4 --check --width 1024 --tokens 1024 --steps 50 --warmup 5 --precision bf16 --seed 7 --backward mixed --tiles 2 4
python -m examples.bench_fp4 --width 1024 --tokens 1024 --steps 50 --warmup 5 --precision bf16 --seed 7 --backward strict --tiles 2 4
```

To test both packed inputs in all three products with a paired Hadamard
transform in dX, run the following against the same weight-only baseline.

```sh
python -m examples.bench_fp4 --check --width 1024 --tokens 1024 --steps 50 --warmup 5 --precision bf16 --seed 7 --backward hadamard --tiles 4
```

Each combination starts with the same Tiny Shakespeare bytes, model, LR,
per-layer rounding keys and 5 warmup updates. The baseline is weight-only
`metal`. Each JSON pair reports tokens/s (including first dX and optimizer),
peak MiB and layers_moved. Outside timing, evaluate the same held-out batch
twice on identical weights. `valid_ce_after` uses the native forward and
`common_ce_after` uses baseline weight-only QMM. Their difference
`readout_ce_delta` isolates the immediate impact of forward quantization.
Both CE gaps vs baseline must be <= 0.35, with initial common gap < 0.02.
Non-finite losses, unchanged RMS or no model state movement also fail.
With `--backward strict mixed`, a failed strict CE gate still gives a nonzero
exit after all pairs are reported. Strict showed large CE regressions on
Compact and LG6 at 1024. Check several seeds before adoption.
The benchmark predicts one byte from four context bytes.

For optional CPU diagnostics, install PyTorch alongside CPU MLX. From the
repository root run

```sh
python -m examples.diagnose_fp4 --layer compact --modes base strict mixed hadamard low_dx low_dw dx_dy dx_w head_safe
python -m examples.diagnose_fp4 --layer lg6 --modes base hadamard
```

This probe uses MLX initialization and updates, BF16 rounding, dense CPU
FP32 GEMMs after rounding to the FP4 grid, PyTorch GELU and softmax, and
55 updates including warmup. Reduction order and LG6 scaling can differ
from Metal. It skips unused input gradients. CPU results estimate sensitivity
only. `low_dx` and `low_dw` isolate each backward product, `dx_dy` and
`dx_w` round only the named dX operand, and `head_safe` keeps the output
layer backward at baseline precision. All except `base` use FP4 forward.
The separate `--cpu` benchmark compares packed vs fp4_cpu on small shapes.

## Using a layer

```python
import mlx.core as mx
import mlx.nn as nn
from mx6_mlx.fp4 import FP4Compact, FP4Block, FP4LG6

layer = FP4Compact(256, 128, backend="metal_fp4", backward="mixed", tile=4, sr_seed=7)
x = mx.random.normal((64, 256)).astype(mx.bfloat16)
loss, grads = nn.value_and_grad(
    layer, lambda model, data: mx.mean(mx.square(model(data).astype(mx.float32)))
)(layer, x)
mx.eval(loss, grads, layer.parameters())
```

Use the matching packed or metal layer configuration to exchange state
dictionaries or MLX weights. The provider adds no checkpoint fields. Match
dimensions, accumulator configuration and the presence of sr_seed. The
training trajectory changes when the activation or gradient quantizer changes.

## Arithmetic and precision

This is software FP4 via Metal integer arithmetic. It requires MLX custom
Metal kernels on the default GPU with 32-lane SIMD groups. There is no claim
of hardware FP4 MMA or speedup. The initial target is MLX 0.33.0 on Apple
silicon. The provider does not select a chip by name. Unsupported requests
raise an error. fp4_cpu is an explicit, memory-heavy small-matrix oracle.

* Activation and gradient rows use E2M1 nibbles, low first. A SIMD group
  chooses one E8M0 scale per 32 elements from the maximum magnitude divided
  by 6 and rounded up to a power of two. Midpoint ties go to the smaller
  magnitude. Short final groups are zero-padded.
* The 2x2 (default) and 4x4 tiles read eight nibbles per uint. A 4x4
  thread reuses each decoded input four times. Compare both on device
  because the larger tile uses more registers. Each nibble maps to
  twice its signed value in {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}. An int16
  partial sum is bounded by 32 × 12 × 12 = 4608. Block boundaries reset
  the integer sum. The left scale absorbs the 1/4 correction before
  multiplying scales to prevent premature overflow. Block totals sum in FP32. LG6 uses its E4M3/16 and tensor scale in forward.
* Forward computes Q(X) W^T. The custom backward is an approximate
  straight-through rule. With `backward="strict"` (default), dX uses Q(dY) and Q(W^T). The transpose packer
  reads the old packed weights with their original scales, then quantizes
  across output channels, with no dense weight tensor on Metal. dW uses
  Q(dY^T) and Q(X^T) directly from the original floating-point inputs along
  the token dimension. Reusing the previous scale axes would be incorrect.
* With `backward="hadamard"`, forward and dW follow strict. For dX,
  zero-pad each final block of 32 output channels and rotate both dY
  and W.T by the same orthogonal matrix R = D H / sqrt(32). D negates
  the lanes set in 0x6C8E9CF5 and H is a Sylvester Hadamard matrix.
  Before rounding, (dY R)(W.T R).T = dY W. Rotation spreads isolated
  spikes before rounding. In Metal, each packing kernel performs five
  FP32 shuffle/add stages in registers immediately before E2M1 encoding.
  The dot still consumes two packed FP4 operands. No extra kernel,
  dense weight buffer, stochastic key or checkpoint field is needed.
  Quantization remains approximate. Compare both CE gaps and throughput
  across seeds. Use the same policy when resuming a training run.
* With `backward="mixed"`, the same FP4 × FP4 forward feeds the baseline
  backward. dX uses unquantized dY and the original packed weights via
  QMM. dW uses dY.T @ X at boundary precision. This avoids rounding
  many small softmax gradients to zero next to a large target gradient.
* BF16 or FP32 labels refer to layer boundaries. The new backend writes
  dense dW once at the chosen boundary precision. It reuses the fused integer code, signed remainder
  or block accumulator updates and the LG6 INT4 EMA store. Row statistics,
  normalization, EMA arithmetic, scale calculations and fractional stochastic
  rounding stay FP32 to preserve small steps and dynamic range. Activations
  for the backward pass are still retained. No dense FP32 matrix of weights
  is produced in the Metal path. All operands must be finite.

## Extension point

mx6_mlx.fp4.resolve_ops selects an encode/dot provider independently of
the layer's state. fp4_metal.py implements packing, reblocking and dot.
The Oracle and NumPy tests specify the same scale axes and signed values.
A future hardware provider should probe device, OS and compiler capabilities
for the actual mixed-scale operation, expose an explicit selection, and pass
the same all-pairs, tails, gradient, checkpoint and full-step gates. A tensor
storage format alone does not establish support for an instruction.

Relevant sources include the [Apple GPU feature tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)
and [MLX 0.33.0 QQMM implementation](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/quantized.cpp#L2705-L2707).
