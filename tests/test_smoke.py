"""Smoke test verifying package and core CPU dependencies."""

from __future__ import annotations

import numpy as np
import torch

import kernelfuzz


def test_smoke_imports_and_cpu_tensor() -> None:
    assert kernelfuzz.__version__ == "0.1.0"
    tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    arr = tensor.numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (3,)
    assert float(arr.sum()) == 6.0
