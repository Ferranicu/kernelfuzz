"""Unit tests for the differential comparison oracle."""

from __future__ import annotations

import torch

from kernelfuzz import ContractKind, DimSpec, FuzzConfig, KernelSpec, TensorSpec, fuzz_kernel
from kernelfuzz.oracle import compare_outputs, compare_tensors, precision_tolerances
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


def test_scale_tol_allows_bf16_large_reduction_cancellation_but_catches_bugs() -> None:
    # Mimics chunk_gla BF16 accumulation to ~1072.0 (where 1 BF16 ULP == 8.0) with
    # cancellation near zero producing an 8.0 absolute difference (~0.75% of peak).
    ref = torch.tensor([1072.0, -1072.0, 0.0, 256.0], dtype=torch.bfloat16)
    actual_ok = torch.tensor([1072.0, -1064.0, 8.0, 256.0], dtype=torch.bfloat16)

    rtol, atol, scale_tol = precision_tolerances([torch.bfloat16], is_extreme=False)
    assert compare_tensors(actual_ok, ref, rtol=rtol, atol=atol, scale_tol=scale_tol).passed

    # Catastrophic collapse to zero MUST still fail even with extreme-sweep tolerances.
    ext_rtol, ext_atol, ext_scale = precision_tolerances([torch.bfloat16], is_extreme=True)
    collapsed = torch.zeros_like(ref)
    res_collapse = compare_tensors(
        collapsed, ref, rtol=ext_rtol, atol=ext_atol, scale_tol=ext_scale
    )
    assert not res_collapse.passed

    # NaN divergence MUST always fail regardless of scale_tol.
    actual_nan = actual_ok.clone()
    actual_nan[2] = float("nan")
    res_nan = compare_tensors(actual_nan, ref, rtol=ext_rtol, atol=ext_atol, scale_tol=ext_scale)
    assert not res_nan.passed
    assert res_nan.failure_kind == FailureKind.NAN_INF_MISMATCH


def test_precision_stability_bf16_reduction_zero_false_positives_and_mutant_killed() -> None:
    # Clean BF16 matrix/linear-attention style reduction over [-10, 10] accumulating to ~1000+.
    def clean_bf16_reduction(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-2, -1))
        return torch.matmul(scores, v)

    spec = KernelSpec(
        name="clean_bf16_reduction",
        inputs=(
            TensorSpec("q", ("B", "T", "D"), dtypes=(torch.bfloat16,)),
            TensorSpec("k", ("B", "T", "D"), dtypes=(torch.bfloat16,)),
            TensorSpec("v", ("B", "T", "D"), dtypes=(torch.bfloat16,)),
        ),
        dim_specs={
            "B": DimSpec("B", 1, 2),
            "T": DimSpec("T", 16, 32),
            "D": DimSpec("D", 16, 32),
        },
        max_extreme_magnitude=10.0,
    )
    rep = fuzz_kernel(
        clean_bf16_reduction,
        spec,
        config=FuzzConfig(
            trials=15,
            seed=0,
            contracts=(ContractKind.PRECISION_STABILITY,),
        ),
    )
    assert rep.passed, f"False positive on clean BF16 reduction: {rep.failures}"

    # Seeded FP16 overflow accumulator mutant must remain 100% killed.
    from tests.mutants.cpu_mutants import mutant_fp16_overflow_accumulator

    mut_spec = KernelSpec(
        name="mutant_fp16_overflow_accumulator",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float16,)),),
        dim_specs={"M": DimSpec("M", 1, 17), "N": DimSpec("N", 2, 17)},
    )
    mut_rep = fuzz_kernel(
        mutant_fp16_overflow_accumulator,
        mut_spec,
        config=FuzzConfig(
            trials=10,
            seed=42,
            contracts=(ContractKind.PRECISION_STABILITY,),
        ),
    )
    assert not mut_rep.passed
    assert mut_rep.shrunk_failure is not None
    assert mut_rep.shrunk_failure.kind == FailureKind.PRECISION_DIVERGENCE
