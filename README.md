# MXFP4 Native

Experimental PyTorch layers for training directly with block-scaled FP4 weights.
The reference layer updates packed weights during backward. It keeps no FP32
master copy or Adam moments for those weights. Its default training path still
uses row statistics and temporary floating-point tensors.

## Run locally

For the full suite use Python 3.13 and PyTorch 2.12.1 in a fresh environment. PyTorch 2.4.1 can run the compact example but has known CPU limitations in FP8 initialization and compiled autograd tests. From the repository root:

```sh
python -m pip install -e ".[dev]"
python -m examples.compact
python -m pytest -q tests/test_compact_training.py tests/test_format.py tests/test_layer.py
python -m pytest -q
```

The example uses synthetic data on CPU. It reports actual layer buffer bytes
and counts changed weights after 12 steps. It is a wiring check, not a quality
benchmark. CUDA, Triton and native FP4 tests require compatible hardware and
software. The reference implementation can run without native FP4 instructions.

## Choose a path

| Entry point | Purpose |
| --- | --- |
| [Compact example](examples/compact.py) | MX6Linear with packed E2M1 and a signed accumulator |
| [Storage layout](docs/FORMAT.md) | Persistent state versus peak allocation |
| [Layer implementation](mx6/layer.py) | Reference, block accumulator and packed variants |
| [Experiment protocol](docs/EVALUATION.md) | Fair comparison with AdamW |
| [Quality probe](probes/e1_quality.py) | Small language-model comparisons |
| [Training benchmark](probes/bench_train_step.py) | Step timing and memory diagnostics |

The reference recipe uses MXFP4. Experimental latent grids, NVFP4 kernels and
dense controls are separate comparisons. Some use momentum or an optimizer for
ordinary floating-point layers. Do not attribute their metrics to the compact recipe.

## Scope and evidence

No end-to-end 8-bit peak budget, 10x memory reduction, large-model convergence
or RL scaling result is established by this package. See [evaluation](docs/EVALUATION.md)
for the measurements needed to test those hypotheses.

The package was extracted from kharkilirov1/memory-native at 0ca5bf0,
under research/mxfp4-native-no-state/mxfp4-native. It runs independently.
Code license: [MIT](LICENSE). The Tiny Shakespeare sample comes from
[char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
