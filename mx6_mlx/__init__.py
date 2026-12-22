"""mx6_mlx — MLX port of the mx6 compact MXFP4 training recipe (Apple silicon)."""

from .lg6 import LG6Linear
from .layer import MX6Linear, MX6BlockLinear
from .pack import (BLOCK, deployed_bytes, dequantize, persistent_bytes, quantize,
                   quantize_split, dequantize_split, scale_bytes_split,
                   scale_floats_split, persistent_bytes_block)

__all__ = [
    "MX6Linear", "MX6BlockLinear", "LG6Linear",
    "BLOCK", "quantize", "dequantize", "persistent_bytes", "deployed_bytes",
    "quantize_split", "dequantize_split", "scale_bytes_split",
    "scale_floats_split", "persistent_bytes_block",
]