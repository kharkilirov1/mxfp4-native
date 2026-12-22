# WikiText-103 BPE training on Apple Silicon

Run from the project root. This experiment requires the existing MLX port,
including `examples/{decoder_mlx,fast_decoder,scale_mlx,scale_runtime,scale_sweep}.py`
and `mx6_mlx/`. It leaves the byte-LM profiles and checkpoints alone.
The series measures training from random initialization. It does not load
pretrained weights or write checkpoints.

## Prepare the data once

Use Python 3.12, arm64 macOS and MLX 0.33.0 for the Apple run. The preparation
machine needs only NumPy, tokenizers and either PyArrow for Parquet or datasets
for streaming. An existing corpus needs no tokenizer package at training time.

```sh
python -m pip install numpy tokenizers==0.22.2 pyarrow
python -m examples.prepare_bpe --train train-00000-of-00002.parquet \
  --valid validation-00000-of-00001.parquet --train-bytes 20000000 --out wiki32
```

Use the first training shard and the full validation shard from
[Salesforce/wikitext, wikitext-103-raw-v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).
Both Parquet digests must match the pair below for the manifest to identify this
revision. Check that source.dataset says Salesforce/wikitext. Other local files
are identified as local.

| Split | SHA-256 of original Parquet |
| --- | --- |
| train shard 0 | 74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212 |
| validation | 204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c |

Rows keep source order, with trailing CR/LF replaced by one LF per row.
The training snapshot ends at the first complete row at or above 20,000,000
UTF-8 bytes. Validation uses every row and test is never opened. Alternative
inputs are two local UTF-8 files via `--train train.txt --valid valid.txt`
or the pinned streaming dataset via `python -m examples.prepare_bpe --out wiki32`
with datasets installed. Local text preserves its existing line endings.
Prepare one corpus for all runs and retain its manifest. Different source
formats or library versions can produce different fingerprints.

The byte-level BPE learns exactly 32,768 pieces including all 256 byte symbols
using train only. Each line is encoded without an extra leading space or
special tokens. Decoding must recover the original snapshot. Copy
`manifest.json`, `tokenizer.json`, `train.bin` and `valid.bin` together.
The binary files contain little-endian uint16 token IDs. The text snapshots
can stay on the preparation machine. The loader verifies sizes and hashes
including any snapshots present before materializing the sampled windows.

## Run on the Mac

```sh
python -m pip install mlx==0.33.0 numpy pytest
python -m pytest -q tests_mlx/test_bpe.py
python -m examples.bpe_mlx --arch moe --profile tiny --data wiki32 --context 64 --tokens 384 --warmup 2
python -m examples.bpe_mlx --arch dense --profile 1b --context 2048 --plan
python -u -m examples.bpe_series --data wiki32 --out wiki-runs
```

The output directory must be new. Each cell has its own process, raw JSONL,
stderr and exit code. Watch `tail -f wiki-runs/dense_512.jsonl`. Successful
cells populate `summary.jsonl`. External monitoring samples the host every
two seconds. A refusal, pressure, swap activity, invalid result or inconsistent
corpus, targets or hardware stops the series. A short capacity probe is
`python -u -m examples.bpe_series --data wiki32 --out probes --tokens 2048 --warmup 1`.
A single isolated retry is, for example,

```sh
python -u -m examples.bpe_mlx --data wiki32 --profile 1b --arch moe \
  --context 2048 --tokens 32768 --warmup 4 --seed 7 > moe_2048.jsonl 2> moe_2048.stderr.txt
```

The tiny CPU smoke test uses the same vocabulary and adds `--cpu` to the tiny
command. CPU cannot start either large model. A passing CPU oracle does not
establish Apple performance. The Metal tests run only when Metal is available.

## Workload and interpretation

All shapes use B=1, seed 7, causal attention at the full requested length, RoPE,
64-dimensional heads, RMSNorm and GELU FFNs of width 4d. Each layer has unique
weights. Dense uses d=2048 and 19 blocks. MoE uses d=1536 and 17 blocks,
replacing the FFN in each odd-numbered block (zero based) with four experts.
Each token uses one expert, weighted by its router probability. An auxiliary
loss with coefficient 0.01 averages the existing load-balancing objective over
eight banks. The logged CE excludes this penalty.

| Model | Total parameters | Active per token | Estimated need MiB at 512 / 1024 / 2048 |
| --- | ---: | ---: | --- |
| Dense | 1,023,490,048 | 1,023,490,048 | 2190 / 2190 / 2486 |
| MoE | 984,715,776 | 531,730,944 | 1890 / 2061 / 2404 |

Active counts include the entire tied table because every token scores all
classes. For depth n and b banks, active = 12nd² + (32768 + 2n + 1 + 4b)d.
Total adds 24bd² for unchosen experts. The count excludes optimizer state.
Different widths, active parameter counts and routing loads affect throughput.

The original grouped Compact Metal projections use packed MXFP4 QMM,
BF16 activations and dW, stochastic rounding, integrator 3 and FP32 row RMS.
Expert banks use sorted gather QMM and fused per-expert dW plus update.
Inactive experts retain their state and key. Each training forward saves
BF16 block inputs and the exact top-1 dispatch. The backward rematerializes
one block at a time against its pre-update weights, reuses that dispatch
and differentiates the selected probabilities. Only the backward advances
keys. Router and norm parameters receive FP32 Adam updates at 0.0006.
MX6 uses 0.00015 with RMS floor 0.0001.

Input/output share eight trainable MX6 shards of 4096 rows. Lookup decodes
only requested rows. With nominal initial std 1/sqrt(3d), multiplying input
vectors by 0.1 sqrt(3d) and final normalized activations by 0.5 sqrt(3)
recovers the intended input and output scales. Both gains also enter the VJP.
The FP32 log partition combines all eight shard log-sum-exp values per token.
The target appears once. BF16 logits are replaced shard by shard with BF16
softmax gradients after FP32 normalization. The hidden gradient sums all
eight pre-update QMM contributions in FP32. The output dW and repeated
input-row gradients are added together in FP32 before one update per shard.
The arithmetic is mixed precision. The full 32,768-class loss uses no
negative sampling. The numerical test checks the shard algorithm with
FP32 inputs against a differentiable full matrix.

## Timing and memory

The default measured span has 32,768 contiguous next-token targets,
giving 64, 32 or 16 measured updates. Adjacent sequences share one boundary
token as input. Targets do not repeat by position. Four additional warmup
updates immediately precede that span, so their token counts differ by
context. Each held-out evaluation uses the first 2048 validation targets
with the corresponding context boundaries. Compare target and manifest
hashes across runs. Changes in context alter the number of optimizer
updates, warmup budget and attention history. These short runs measure
training speed and check for early numerical failures, not convergence.

`tokens_per_second` uses explicitly synchronized complete updates, excluding
warmup, preparation, host probes between steps, progress reporting and
held-out evaluation. `wall_seconds` spans training including warmup and
inter-step monitoring. Startup and final evaluation are separate. Expert
counts include warmup. Logs distinguish visible packed changes from changes
in the two-bit remainder. Tests cover repeat IDs, analytical loss and
gradient agreement, rematerialized versus single-graph VJP, inactive and
active updates, finite state, corpus rejection and report validation.

The plan charges 0.80 byte per MX6 weight including metadata allowance,
12 bytes per Adam parameter, one initializer at 56 bytes per element,
checkpoint boundaries and dispatch, one BF16 vocabulary plane, and the
larger of block replay with SDPA or shard-local head work. Replay budgets
128 bytes per token-channel plus 5 bytes per parameter of the largest
block for outputs, dW and copies. The plan adds 512 MiB reserve. The
[MLX 0.33.0 SDPA VJP](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/scaled_dot_product_attention.cpp)
uses score tiles. The launcher defaults MLX_SDPA_VJP_BLOCK to 512 before
importing MLX. Setting it to 256 in a fresh process lowers score scratch
without shortening attention. Keep it identical across compared cells.

These are estimates, not measured peaks or OS quotas. The runtime reuses
the host guard and limits cache to 128 MiB. Preflight uses the minimum
of 70% of physical memory, 90% of the recommended working set and available
memory minus 768 MiB. Guard exit 3 means stop and check logs. Do not disable
the guard or treat an uncompleted configuration as measured.
