[MXFP4 Native](../README.md) / [Reproduction guide](MLX_BPE.md)

# Training on a virtual Mac

A dense model with 1,023,490,048 parameters fit below 2 GiB of peak training allocation on the tested VM. At a context of 2,048 tokens, it averaged 526.9 tokens/s. The mixture of experts used 0.24 GiB less memory at that length and averaged 434.0 tokens/s.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="visuals/mobile-night.png">
  <source media="(prefers-color-scheme: dark)" srcset="visuals/mac-night.png">
  <source media="(max-width: 600px)" srcset="visuals/mobile.png">
  <img src="visuals/mac.png" width="100%" alt="Memory rises with context for both models. Dense throughput rises from 436 to 527 tokens/s. MoE falls from 448 to 434.">
</picture>

## What each point means

Each point uses two seeds, 7 and 17. The memory plot shows the higher of the two MLX training peaks, converted from MiB to GiB. Throughput is the arithmetic mean of the two rates. The individual results below show the spread. Two runs per setting do not establish a confidence interval.

| Model | Context | Seed | Peak GiB | Tokens/s | Initial CE | Final CE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 512 | 7 | 1.172 | 432.5 | 10.554 | 8.190 |
| Dense | 512 | 17 | 1.172 | 438.6 | 10.513 | 8.009 |
| Dense | 1,024 | 7 | 1.387 | 484.6 | 10.566 | 8.326 |
| Dense | 1,024 | 17 | 1.379 | 472.7 | 10.532 | 8.191 |
| Dense | 2,048 | 7 | 1.817 | 527.8 | 10.576 | 8.738 |
| Dense | 2,048 | 17 | 1.817 | 526.1 | 10.528 | 8.651 |
| MoE | 512 | 7 | 1.039 | 448.9 | 10.502 | 8.195 |
| MoE | 512 | 17 | 1.039 | 446.5 | 10.575 | 8.095 |
| MoE | 1,024 | 7 | 1.220 | 453.2 | 10.500 | 8.488 |
| MoE | 1,024 | 17 | 1.214 | 443.9 | 10.587 | 8.383 |
| MoE | 2,048 | 7 | 1.575 | 431.7 | 10.494 | 8.972 |
| MoE | 2,048 | 17 | 1.575 | 436.3 | 10.605 | 8.956 |

[Download the 12 measurements and log hashes](visuals/mac-bpe.json)

## What was timed

- **Device** — Apple Paravirtual GPU, 10 GiB VM, macOS 26.6.2 arm64 and MLX 0.33.0. The logs identify the virtual GPU. They do not establish bare-metal speed or a CUDA comparison.
- **Models** — Dense has 19 blocks of width 2,048. MoE has 17 blocks of width 1,536 with eight top-1 banks of four experts. It uses 531,730,944 active parameters per token out of 984,715,776. Both models update a shared embedding and output table.
- **Input** — WikiText-103, 32,768 byte-level BPE pieces, batch 1. Within a seed, all six jobs use the same 32,768 measured target positions. Training starts from random weights. A separate set of 2,048 validation targets supplies cross-entropy (CE, lower is better).
- **Timing** — four additional warmup updates, then 64, 32 or 16 timed steps as context doubles. Each step includes causal attention, the full vocabulary loss, rematerialization, backward, updates and device synchronization. Corpus preparation, validation and host monitoring between steps are excluded.
- **Memory** — peak MLX allocation during warmup and timed training. The measurement excludes initialization, OS memory, the separate allocator cache and data preparation. No swap use was reported.

The number of optimizer updates and the number of warmup tokens vary with context. These are short workload measurements. A change in validation loss over this interval cannot establish convergence or rank the architectures by final quality.

## Repeat a cell

Follow [data preparation](MLX_BPE.md#prepare-the-data-once) first. The measured training snapshot used 20,000,301 UTF-8 bytes, yielding 4,173,544 tokens with tokenizers 0.22.2 and PyArrow 26.0.1.

```sh
python -u -m examples.bpe_mlx --data wiki32 --profile 1b --arch dense \
  --context 2048 --tokens 32768 --warmup 4 --seed 7
```

Change `--arch` to `moe`, use contexts 512, 1024 and 2048, and repeat with `--seed 17` for the second set. Start each job in a fresh process and keep the memory guard enabled. Check the corpus and target fingerprints before comparing results.

| Input | SHA-256 |
| --- | --- |
| Manifest | `ca63d2ce0e959f73a049a0f7cb8aa36db81b762fcbce0f771b14f82cb00318cd` |
| Training token file | `c694dfb4c9147a2397a86abcffdb21433e2b8240ca051c4b97e1d77f0811162d` |

The [measurement file](visuals/mac-bpe.json) contains the SHA-256 of each original JSONL log and its measured target positions. It contains no model weights or article text.
