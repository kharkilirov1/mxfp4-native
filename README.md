# ![MXFP4 Native. PyTorch on CUDA and MLX on Metal](docs/visuals/cover.png)

**Train a layer with 4-bit weights. Keep small updates in two bits.** MXFP4 Native is an experimental implementation of this idea for NVIDIA GPUs and Apple silicon. The compact layer updates its packed weights during backward, without keeping an FP32 copy or Adam moments for them.

[Test your GPU](docs/HARDWARE.md) · [Measurements](#measurements) · [Weight format](#inside-a-block) · [Reproduce a run](docs/MAC_RESULTS.md) · [Cite](CITATION.cff)

## Try it on your hardware

From a [prepared checkout](docs/HARDWARE.md), run one command. The checks use synthetic inputs and need no dataset. Review the local `report.json` before sharing it. Failures and skips help us find gaps in hardware support.

| Platform | What runs | Command | Share |
| --- | --- | --- | --- |
| [NVIDIA](#pytorch-and-cuda) | Triton forward and input-gradient checks | `python -m examples.hardware_report nvidia` | [CUDA report](https://github.com/kharkilirov1/mxfp4-native/issues/new?template=nvidia.yml) |
| [Apple silicon](#mlx-and-metal) | Tiny Dense and MoE training steps on Metal | `python -m examples.hardware_report apple` | [Mac report](https://github.com/kharkilirov1/mxfp4-native/issues/new?template=apple.yml) |

**What we know so far.** The 1B results below come from short runs on a Mac VM. Metal uses BF16 arithmetic with packed weights. We make no hardware FP4 MMA claim. Matched 1B CUDA and BF16 + AdamW measurements and long-run convergence are still open.

## Measurements

On a virtual Mac, a **1.02B dense Transformer** averaged **527 tokens/s** at a context of 2,048 tokens. Peak MLX allocation during training was **1.82 GiB**. A similarly sized mixture of experts used less memory and ran slower at that length.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/visuals/mobile-night.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/visuals/mac-night.png">
  <source media="(max-width: 600px)" srcset="docs/visuals/mobile.png">
  <img src="docs/visuals/mac.png" width="100%" alt="At 512, 1,024 and 2,048 tokens, Dense peaked at 1.17, 1.39 and 1.82 GiB and averaged 436, 479 and 527 tokens/s. MoE peaked at 1.04, 1.22 and 1.58 GiB and averaged 448, 449 and 434 tokens/s.">
</picture>

These are short training runs from random initialization on **Apple Paravirtual GPU** with MLX 0.33.0. Each step includes forward, full 32K-vocabulary loss, backward and updates. The model uses BF16 activations and packed weights. We measured MLX allocations separately from system memory. Long-run convergence and comparable CUDA results remain open questions.

[All 12 runs](docs/MAC_RESULTS.md) · [Machine-readable data](docs/visuals/mac-bpe.json) · [WikiText-103 protocol](docs/MLX_BPE.md)

## PyTorch and CUDA

From the repository root, use a fresh environment. The compact example runs on CPU and reports how many weights changed over 12 steps. For the full reference suite use Python 3.13 and PyTorch 2.12.1.

```sh
python -m pip install -e ".[dev]"
python -m examples.compact
python -m pytest -q tests/test_compact_training.py tests/test_format.py tests/test_layer.py
```

Run `python -m pytest -q` for the full suite. PyTorch 2.4.1 has known CPU limitations in FP8 initialization and compiled autograd tests.

On a CUDA system with a compatible PyTorch build and Triton, check the packed kernels. The skip report identifies tests that need different hardware or software.

```sh
python -m pytest -q -rs tests/test_triton_kernel.py
```

[Layer code](mx6/layer.py) · [Triton kernels](mx6/triton_kernel.py) · [Training profiler](probes/bench_train_step.py) · [Quality probe](probes/e1_quality.py)

## MLX and Metal

Use a separate native arm64 Python 3.12 environment on an Apple silicon Mac. Run the compact example first. The last command checks the decoder and its gradients on a small model.

```sh
python -m pip install mlx==0.33.0 numpy pytest
python -m examples.compact_mlx --backend metal
python -m pytest -q -rs tests_mlx/test_bpe.py
```

[Metal kernels](mx6_mlx/train_metal.py) · [Training and checkpoints](docs/MLX_METAL.md) · [Decoder benchmarks](docs/MLX_SPEED.md) · [Device tuning](docs/MLX_TUNING.md)

## Inside a block

What happens when an update is too small to change a four-bit weight? Each weight has a signed two-bit accumulator. It can carry a correction into the next step. Only the weight and its shared scale contribute to the forward product.

![A group of 32 weights uses 16 bytes for E2M1 codes, 8 for signed accumulators and 1 for a shared E8M0 scale. Each row also has an FP32 RMS statistic.](docs/visuals/mx6.png)

Use `MX6Linear(..., compact_state=True, integrator=3)` for this layout. The 25 bytes cover one packed block. Row statistics, RNG state, activations, floating-point temporaries and other layers have additional costs. The Apple decoder uses Adam for norms and routers. Its Metal path uses mixed-precision arithmetic.

[Bit layout](docs/FORMAT.md) · [Update rule](docs/UPDATE.md) · [Alternative block accumulator](docs/BLOCK_ACCUMULATOR.md) · [FP4 experiments](docs/FP4_COMPUTE.md)

## Help reproduce the results

On a physical Mac with [prepared WikiText data](docs/MLX_BPE.md), add `--data wiki32 --out hardware-reports/dense-2048` to the Apple command above. This runs the guarded 1B Dense experiment at context 2,048 after the checks pass.

[Hardware reports](docs/HARDWARE.md#community-results) separate test coverage from full training measurements. The CUDA character-model profiler uses a different workload. For a matched BF16 + AdamW control, follow the [evaluation protocol](docs/EVALUATION.md).

---

[MIT license](LICENSE) · Extracted from `kharkilirov1/memory-native` at `0ca5bf0` under `research/mxfp4-native-no-state/mxfp4-native`. The bundled Tiny Shakespeare sample comes from [char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). The BPE experiment uses [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).
