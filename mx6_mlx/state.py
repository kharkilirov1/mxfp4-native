"""Shared MLX registration, checkpoint validation and stochastic streams."""
import math

import mlx.core as mx
from mlx import nn


def check_config(cols, rows, lr, beta, eps, headroom):
    if any(type(n) is not int or n <= 0 for n in (rows, cols)) or cols % 32:
        raise ValueError("positive dimensions and in_features multiple of 32 required")
    if rows * cols >= 2**31:
        raise ValueError("layer exceeds the kernel index range")
    if not (math.isfinite(lr) and lr >= 0 and 0 <= beta < 1 and
            math.isfinite(eps) and eps > 0 and math.isfinite(headroom) and headroom > 0):
        raise ValueError("invalid lr, RMS parameters or headroom")


def check_array(name, value, shape, dtype):
    if not isinstance(value, mx.array) or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"expected {name} with shape {shape} and dtype {dtype}")


class TrainingLayer(nn.Module):
    # The legacy state_dict format is independent of MLX parameter names.
    _aliases = {"_token": "tap"}

    def __getattr__(self, name):
        return super().__getattr__(self._aliases.get(name, name))

    def __setattr__(self, name, value):
        key = self._aliases.get(name, name)
        if key != "tap" and key in vars(self).get("_schema", {}) and self._pending:
            self._changed = True
        super().__setattr__(key, value)

    def __setitem__(self, name, value):
        # Parent Module.update/load_weights writes directly through child[key].
        spec = vars(self).get("_schema", {}).get(name)
        if spec is not None:
            check_array(name, value, *spec)
        super().__setitem__(name, value)

    def _register(self, sr_seed):
        self.tap = mx.zeros((1,), mx.float32)
        self._pending = False
        if sr_seed is not None:
            if type(sr_seed) is not int or not 0 <= sr_seed < 2**64:
                raise ValueError("sr_seed must be a uint64")
            self.sr_key = mx.random.key(sr_seed)
        fields = self.parameters()
        object.__setattr__(self, "_schema", {k: (v.shape, v.dtype) for k, v in fields.items()})
        self.freeze(keys=[k for k in fields if k != "tap"], recurse=False)

    def _random_keys(self, count=1):
        if "sr_key" not in self:
            return (None,) * count
        keys = mx.random.split(self.sr_key, count + 1)
        self.sr_key = keys[0]
        return tuple(keys[i + 1] for i in range(count))

    def _with_rng(self, state):
        if "sr_key" in self:
            state["sr_key"] = self.sr_key
        return state

    def _load(self, state):
        expected = self.state_dict()
        if self._pending:
            raise RuntimeError("cannot load a checkpoint between forward and backward")
        if state.keys() != expected.keys():
            raise ValueError(f"incompatible checkpoint fields: {state.keys() ^ expected.keys()}")
        # Check the whole mapping before replacing any array.
        for name, value in state.items():
            check_array(name, value, *self._schema[self._aliases.get(name, name)])
        for name, value in state.items():
            setattr(self, name, value.reshape(value.shape))

    def _check_grad(self, grad):
        if grad.shape != (self.out_features, self.in_features) or grad.dtype not in (
                mx.float32, mx.bfloat16, mx.float16):
            raise ValueError("invalid gradient shape or dtype")
        if not (math.isfinite(self.lr) and self.lr >= 0 and 0 <= self.rms_beta < 1
                and math.isfinite(self.rms_eps) and self.rms_eps > 0):
            raise ValueError("invalid update parameters")

    def _snapshot(self):
        # reshape to the same shape makes a new MLX handle, sharing the data.
        # A subsequent array[:] assignment rebinds only the original handle.
        self._changed = False
        return {k: self[k].reshape(shape)
                for k, (shape, _) in self._schema.items() if k != "tap"}

    def _restore_snapshot(self, before):
        if self._changed:
            raise RuntimeError("weights changed between forward and backward")
        for k, view in before.items():
            dict.__setitem__(self, k, view)
