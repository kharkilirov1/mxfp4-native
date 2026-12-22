[MXFP4 Native](../README.md) / Hardware reports

# Test your GPU

Can your GPU run the kernels correctly? The first check uses small generated inputs. It downloads no data and uploads nothing. Use a fresh environment in the repository root.

```sh
git clone --branch v0.1.0 https://github.com/kharkilirov1/mxfp4-native.git
cd mxfp4-native
```

## NVIDIA

Start with a working [CUDA build of PyTorch](https://pytorch.org/get-started/locally/) and matching Triton on Linux or WSL2. Keep the Triton version supplied by your PyTorch build.

```sh
python -m pip install numpy pytest
python -m examples.hardware_report nvidia
```

[Share your CUDA report](https://github.com/kharkilirov1/mxfp4-native/issues/new?template=nvidia.yml) from `hardware-reports/nvidia/report.json`. Please include the driver version from `nvidia-smi` if available. The JSON records the CUDA version used to build PyTorch.

The [Triton suite](../tests/test_triton_kernel.py) compares packed kernels against decoded weights for forward and input gradients, including irregular shapes, extreme scales and several arithmetic modes. It covers PackedNA and NVFP4 variants. These checks establish kernel coverage. They do not time the compact 1B decoder.

## Apple silicon

Use native arm64 Python 3.12 on macOS. The MLX path runs directly from the checkout and needs no PyTorch installation.

```sh
python -m pip install mlx==0.33.0 numpy pytest
python -m examples.hardware_report apple
```

[Share your Mac report](https://github.com/kharkilirov1/mxfp4-native/issues/new?template=apple.yml) from `hardware-reports/apple/report.json`. Mention physical Mac or VM, chip and unified memory. The [BPE suite](../tests_mlx/test_bpe.py) includes CPU reference checks and two small Metal training tests for Dense and MoE.

### Optional 1B run

After [preparing WikiText-103](MLX_BPE.md#prepare-the-data-once), run this from the checkout on a Mac with spare memory.

```sh
python -m examples.hardware_report apple --data wiki32 --out hardware-reports/dense-2048
```

Only after the checks pass, a fresh process trains Dense 1B for four warmup and sixteen timed updates (batch 1, context 2,048, seed 7). The [series monitor](../examples/bpe_series.py) checks host memory and verifies the completed run. Keep the guard enabled. A refusal is useful information. Report it separately from completed measurements.

The JSON includes tokens/s, MLX peak training allocation in MiB, held-out loss before and after, and target and manifest hashes. Compare against the [seed 7 row](MAC_RESULTS.md), which measured 527.8 tokens/s. The README headline averages two seeds. Check the corpus and target hashes before pooling runs.

## Reading a report

- Review only `report.json` for sharing. Keep raw log files local as they can contain local paths. The script omits usernames, serial numbers, environment variables and exception messages from the report.
- `tests.total` includes reference tests. `tests.gpu` counts only hardware cases. Absent counts mean zero. Passing CPU tests alone cannot earn a GPU pass.
- Exit 0 means all selected hardware cases passed. Exit 2 marks partial coverage or unavailable hardware. Exit 1 indicates a failed check, setup or benchmark. An import failure can occur before test collection. Include the first relevant error after redacting private information.
- Use a new directory with `--out` for each repeat. Run from an unmodified checkout so the recorded commit identifies the code you tested.

## Community results

| Evidence | Device | Workload | Source |
| --- | --- | --- | --- |
| Maintainer measurement | Apple Paravirtual GPU, 10 GiB VM | WikiText-103, Dense and MoE, 12 runs | [Log digests and results](MAC_RESULTS.md) |
| Community submissions | Physical Macs | Metal checks and optional Dense 1B | [Apple reports](https://github.com/kharkilirov1/mxfp4-native/issues?q=is%3Aissue+in%3Atitle+%22Apple%22) |
| Community submissions | NVIDIA GPUs | Triton correctness | [NVIDIA reports](https://github.com/kharkilirov1/mxfp4-native/issues?q=is%3Aissue+in%3Atitle+%22NVIDIA%22) |

The issue links include unverified submissions. For a new measured row, include the public issue, commit, hardware, software, exact workload, hashes, speed, memory metric and validation loss. Keep the [BF16 + AdamW comparison](EVALUATION.md) separate until there are runs at matched token budgets.
