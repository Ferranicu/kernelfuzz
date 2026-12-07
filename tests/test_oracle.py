"""Unit tests for the differential comparison oracle."""

from __future__ import annotations

import torch

from kernelfuzz.oracle import compare_outputs, compare_tensors
from kernelfuzz.spec import FailureKind


def test_compare_tensors_exact_and_within_tol() -> None:
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    b = a + 1e-6
    res = compare_tensors(a, b)
    assert res.passed
    assert res.max_abs_err < 1e-5


def test_compare_tensors_detects_nan_and_inf_mask_mismatch() -> None:
    expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    actual_nan = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float32)
    res_nan = compare_tensors(actual_nan, expected)
    assert not res_nan.passed
    assert res_nan.failure_kind == FailureKind.NAN_INF_MISMATCH
    assert res_nan.nan_mismatch_count == 1

    actual_posinf = torch.tensor([1.0, float("inf"), 3.0], dtype=torch.float32)
    expected_neginf = torch.tensor([1.0, float("-inf"), 3.0], dtype=torch.float32)
    res_inf = compare_tensors(actual_posinf, expected_neginf)
    assert not res_inf.passed
    assert res_inf.failure_kind == FailureKind.NAN_INF_MISMATCH
    assert res_inf.inf_mismatch_count == 1


def test_compare_tensors_allows_matching_nonfinite_masks() -> None:
    a = torch.tensor([1.0, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    b = torch.tensor([1.0, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
    res = compare_tensors(a, b)
    assert res.passed


def test_compare_outputs_tuple_and_shape_mismatch() -> None:
    x = torch.randn(3, 4)
    y = torch.randn(2, 5)
    assert compare_outputs((x, y), (x.clone(), y.clone())).passed

    bad = compare_outputs((x, y), (x.clone(), torch.randn(2, 6)))
    assert not bad.passed
    assert bad.failure_kind == FailureKind.OUTPUT_MISMATCH
