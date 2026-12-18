# Compact MXFP4 storage

Use MX6Linear with compact_state=True, integrator=3 and feedback=False.
Each row is split into groups of 32 weights. Each group stores 32 E2M1
codes and one E8M0 scale. Two codes share a byte. A separate two-bit field
per weight accumulates signed updates and does not enter the forward product.

| Component | Bits per weight |
| --- | ---: |
| E2M1 codes | 4 |
| E8M0 scale per 32 | 0.25 |
| Packed accumulator | 2 |
| FP32 RMS per row of width D | 32 / D |

For the default row statistic the sum is 6.25 + 32/D. At D=128, 64 rows
contain 8192 weights and use 6656 bytes. Deployment codes and scales alone
use 4352 bytes. Check persistent_bytes() against the actual buffers.

The scale update uses a retention band (3s to 6s in the standard headroom
setting). See [update experiments](UPDATE.md) for the effect of requantization.
The decoded matrix, activations, backward temporaries, workspace and allocator
overhead are outside the persistent total. An optimizer for any dense layers
adds further memory. See [peak measurements](EVALUATION.md).

## Invariants

A block never crosses a row. The input width must be divisible by 32.
In the 25-byte block representation, bytes 0 through 15 store pairs of
E2M1 values (even index in the low nibble). Bytes 16 through 23 store
four two-bit fields each, least significant first. Byte 24 encodes scale
as 2 raised to the power of (byte minus 127). The training layer keeps
separate buffers and adds row statistics. Only decoded values and scale
participate in the forward product. See [layout tests](../tests/test_format.py).

The [block accumulator](BLOCK_ACCUMULATOR.md) is a different experiment
with a restricted exponent range. Its internal packing is not interchangeable
with an ordinary MXFP4 byte stream.
