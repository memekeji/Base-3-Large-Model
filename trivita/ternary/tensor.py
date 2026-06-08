import torch
import torch.nn as nn
from typing import Optional

class TernaryTensor:
    """Balanced ternary tensor: values in {-1, 0, +1}, stored as int8 + float32 scale."""
    def __init__(self, data_or_shape, scale=1.0):
        if isinstance(data_or_shape, torch.Tensor):
            self._data, self.scale = _float_to_ternary(data_or_shape)
        else:
            shape = (data_or_shape,) if isinstance(data_or_shape, int) else data_or_shape
            self._data = torch.zeros(shape, dtype=torch.int8)
            self.scale = scale

    @property
    def data(self): return self._data
    @property
    def shape(self): return self._data.shape
    @property
    def dtype(self): return self._data.dtype

    def to_float(self):
        return self._data.float() * self.scale

    def __repr__(self):
        return f"TernaryTensor(shape={list(self._data.shape)}, scale={self.scale:.4f})"


def _float_to_ternary(tensor: torch.Tensor) -> tuple:
    s = tensor.abs().mean().item()
    if s < 1e-8: s = 0.01
    q = (tensor / s).round().clamp(-1, 1)
    return q.to(torch.int8), s
