"""Zero-false-positive verification across 10 real, clean PyTorch ops and all contracts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from kernelfuzz import DimSpec, FuzzConfig, KernelSpec, TensorSpec, assert_kernel_contracts

_DTYPES_3 = (torch.float32, torch.float16, torch.bfloat16)


def _op_softmax(x: torch.Tensor) -> torch.Tensor:
    return F.softmax(x, dim=-1)


def _op_layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],))


def _op_rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],))


def _op_add(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        return torch.add(x, y)
    return torch.add(x, y, out=out)


def _op_relu_inplace(x: torch.Tensor) -> torch.Tensor:
    return F.relu_(x)


CLEAN_PYTORCH_OPS: tuple[tuple[str, Callable[..., Any], KernelSpec], ...] = (
    (
        "F.silu",
        F.silu,
        KernelSpec(
            name="F.silu",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),),
            dim_specs={"M": DimSpec("M", 0, 33, allow_zero=True), "N": DimSpec("N", 1, 65)},
            max_extreme_magnitude=100.0,
        ),
    ),
    (
        "F.gelu",
        F.gelu,
        KernelSpec(
            name="F.gelu",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),),
            dim_specs={"M": DimSpec("M", 0, 33, allow_zero=True), "N": DimSpec("N", 1, 65)},
            max_extreme_magnitude=100.0,
        ),
    ),
    (
        "F.softmax",
        _op_softmax,
        KernelSpec(
            name="F.softmax",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 65)},
            max_extreme_magnitude=50.0,
        ),
    ),
    (
        "F.layer_norm",
        _op_layer_norm,
        KernelSpec(
            name="F.layer_norm",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 2, 65)},
            max_extreme_magnitude=200.0,
        ),
    ),
    (
        "F.rms_norm",
        _op_rms_norm,
        KernelSpec(
            name="F.rms_norm",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 2, 65)},
            max_extreme_magnitude=200.0,
        ),
    ),
    (
        "torch.matmul",
        torch.matmul,
        KernelSpec(
            name="torch.matmul",
            inputs=(
                TensorSpec("a", ("B", "M", "K"), dtypes=_DTYPES_3),
                TensorSpec("b", ("B", "K", "N"), dtypes=_DTYPES_3),
            ),
            dim_specs={
                "B": DimSpec("B", 1, 5),
                "M": DimSpec("M", 1, 17),
                "K": DimSpec("K", 1, 17),
                "N": DimSpec("N", 1, 17),
            },
            max_extreme_magnitude=20.0,
        ),
    ),
    (
        "F.linear",
        F.linear,
        KernelSpec(
            name="F.linear",
            inputs=(
                TensorSpec("x", ("M", "K"), dtypes=_DTYPES_3),
                TensorSpec("w", ("N", "K"), dtypes=_DTYPES_3),
            ),
            dim_specs={
                "M": DimSpec("M", 1, 17),
                "K": DimSpec("K", 1, 17),
                "N": DimSpec("N", 1, 17),
            },
            max_extreme_magnitude=20.0,
        ),
    ),
    (
        "F.scaled_dot_product_attention",
        F.scaled_dot_product_attention,
        KernelSpec(
            name="F.scaled_dot_product_attention",
            inputs=(
                TensorSpec("q", ("B", "H", "T", "D"), dtypes=_DTYPES_3),
                TensorSpec("k", ("B", "H", "T", "D"), dtypes=_DTYPES_3),
                TensorSpec("v", ("B", "H", "T", "D"), dtypes=_DTYPES_3),
            ),
            dim_specs={
                "B": DimSpec("B", 1, 3),
                "H": DimSpec("H", 1, 5),
                "T": DimSpec("T", 1, 17),
                "D": DimSpec("D", 4, 32, multiple_of=4),
            },
            max_extreme_magnitude=10.0,
        ),
    ),
    (
        "torch.add_with_out",
        _op_add,
        KernelSpec(
            name="torch.add_with_out",
            inputs=(
                TensorSpec("x", ("M", "N"), dtypes=_DTYPES_3),
                TensorSpec("y", ("M", "N"), dtypes=_DTYPES_3),
            ),
            dim_specs={"M": DimSpec("M", 0, 33, allow_zero=True), "N": DimSpec("N", 1, 33)},
            supports_out=True,
            max_extreme_magnitude=100.0,
        ),
    ),
    (
        "F.relu_inplace",
        _op_relu_inplace,
        KernelSpec(
            name="F.relu_inplace",
            inputs=(
                TensorSpec(
                    "x",
                    ("M", "N"),
                    dtypes=_DTYPES_3,
                    mutates=True,
                    allow_broadcast=False,
                ),
            ),
            dim_specs={"M": DimSpec("M", 0, 33, allow_zero=True), "N": DimSpec("N", 1, 33)},
            inplace=True,
            max_extreme_magnitude=100.0,
        ),
    ),
)


@pytest.mark.parametrize(
    "op_name,fn,spec", CLEAN_PYTORCH_OPS, ids=[o[0] for o in CLEAN_PYTORCH_OPS]
)
def test_clean_pytorch_ops_zero_false_positives(
    op_name: str,
    fn: Callable[..., Any],
    spec: KernelSpec,
) -> None:
    cfg = FuzzConfig(trials=35, seed=100, device="cpu", shrink=True)
    report = assert_kernel_contracts(fn, spec, config=cfg)
    assert report.passed, f"Unexpected false positive on clean op {op_name}"
    assert report.trials_run == 35
