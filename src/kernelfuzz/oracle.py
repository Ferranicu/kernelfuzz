"""Differential output comparison oracle with strict NaN/Inf mask checks.

Never uses blanket ``equal_nan=True`` or over-loose tolerances. Instead:
1. Verifies output structure (single tensor vs tuple/list), shapes, and dtypes.
2. Checks exact mask equality for ``NaN``, ``+Inf``, and ``-Inf``.
3. Compares all mutually finite positions using dtype-aware ``rtol``/``atol``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from kernelfuzz.spec import FailureKind

DEFAULT_TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    torch.float64: (1e-6, 1e-7),
    torch.float32: (1e-4, 1e-5),
    torch.float16: (1.5e-2, 1.5e-2),
    torch.bfloat16: (3e-2, 3e-2),
}


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of comparing actual vs expected kernel outputs."""

    passed: bool
    failure_kind: FailureKind | None = None
    message: str = ""
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    nan_mismatch_count: int = 0
    inf_mismatch_count: int = 0


def flatten_outputs(output: Any) -> tuple[torch.Tensor, ...]:
    """Normalize a single tensor or nested tuple/list of tensors to a flat tuple.

    Optional ``None`` slots inside a returned tuple/list (common in Flash Linear
    Attention kernels returning ``(output, final_state=None)``) are skipped so
    the callable can be fuzzed directly without a lambda wrapper.
    """
    if isinstance(output, torch.Tensor):
        return (output,)
    if isinstance(output, (tuple, list)):
        flat: list[torch.Tensor] = []
        for item in output:
            if item is None:
                continue
            flat.extend(flatten_outputs(item))
        if flat:
            return tuple(flat)
        raise TypeError("Unsupported kernel output: empty or all-None sequence")
    raise TypeError(f"Unsupported kernel output type: {type(output).__name__}")


def _default_tol(dtype: torch.dtype) -> tuple[float, float]:
    if not dtype.is_floating_point:
        return (0.0, 0.0)
    return DEFAULT_TOLERANCES.get(dtype, (1e-4, 1e-5))


def precision_tolerances(
    dtypes: Sequence[torch.dtype],
    *,
    rtol: float | None = None,
    atol: float | None = None,
    is_extreme: bool = False,
) -> tuple[float, float, float]:
    """Return calibrated ``(rtol, atol, scale_tol)`` for low-precision vs fp32 checks.

    ``scale_tol`` scales ``atol`` by the output's finite dynamic range
    (``effective_atol = max(atol, scale_tol * max_abs_ref)``) so normal BF16/FP16
    cancellation near zero on large-magnitude reductions does not trigger false
    positives, while strict NaN/Inf mask checks and catastrophic divergence (e.g.
    fp16 overflow collapsing outputs to 0) are always caught.

    Extreme magnitude sweeps (``EXTREME_LARGE`` / ``DYNAMIC_RANGE``) focus on
    finiteness parity and catastrophic collapse rather than tight elementwise fp32
    equality.
    """
    has_bf16 = any(dt == torch.bfloat16 for dt in dtypes)
    if is_extreme:
        def_rtol = 0.25
        def_atol = 0.25
        scale_tol = 0.20
    else:
        def_rtol = 6e-2 if has_bf16 else 3e-2
        def_atol = 6e-2 if has_bf16 else 3e-2
        scale_tol = 5e-2 if has_bf16 else 2e-2
    return (
        def_rtol if rtol is None else rtol,
        def_atol if atol is None else atol,
        scale_tol,
    )


def compare_tensors(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    scale_tol: float = 0.0,
    mismatch_kind: FailureKind = FailureKind.OUTPUT_MISMATCH,
    label: str = "output",
) -> ComparisonResult:
    """Compare two tensors with exact NaN/Inf mask checks and dtype-aware tolerances."""
    if actual.is_cuda:
        torch.cuda.synchronize(actual.device)
    if expected.is_cuda:
        torch.cuda.synchronize(expected.device)

    if actual.shape != expected.shape:
        return ComparisonResult(
            passed=False,
            failure_kind=mismatch_kind,
            message=(
                f"{label}: shape mismatch "
                f"(actual={tuple(actual.shape)}, expected={tuple(expected.shape)})"
            ),
        )
    if actual.dtype != expected.dtype:
        return ComparisonResult(
            passed=False,
            failure_kind=mismatch_kind,
            message=f"{label}: dtype mismatch (actual={actual.dtype}, expected={expected.dtype})",
        )
    if actual.numel() == 0:
        return ComparisonResult(passed=True)

    a = actual.detach().contiguous()
    e = expected.detach().contiguous()

    if not a.dtype.is_floating_point:
        if torch.equal(a, e):
            return ComparisonResult(passed=True)
        diff = (a.to(torch.int64) - e.to(torch.int64)).abs()
        max_abs = float(diff.max().item())
        return ComparisonResult(
            passed=False,
            failure_kind=mismatch_kind,
            message=f"{label}: exact mismatch for {a.dtype} (max_abs_err={max_abs})",
            max_abs_err=max_abs,
        )

    # Floating-point comparison: check exact NaN, +Inf, and -Inf masks first.
    a_nan = torch.isnan(a)
    e_nan = torch.isnan(e)
    nan_diff = a_nan ^ e_nan
    nan_mismatch = int(nan_diff.sum().item())

    a_posinf = torch.isposinf(a)
    e_posinf = torch.isposinf(e)
    a_neginf = torch.isneginf(a)
    e_neginf = torch.isneginf(e)
    inf_diff = (a_posinf ^ e_posinf) | (a_neginf ^ e_neginf)
    inf_mismatch = int(inf_diff.sum().item())

    if nan_mismatch > 0 or inf_mismatch > 0:
        return ComparisonResult(
            passed=False,
            failure_kind=FailureKind.NAN_INF_MISMATCH,
            message=(
                f"{label}: non-finite mask mismatch "
                f"(nan_mismatch={nan_mismatch}, inf_mismatch={inf_mismatch}, "
                f"actual_nans={int(a_nan.sum().item())}, expected_nans={int(e_nan.sum().item())}, "
                f"actual_infs={int((a_posinf | a_neginf).sum().item())}, "
                f"expected_infs={int((e_posinf | e_neginf).sum().item())})"
            ),
            nan_mismatch_count=nan_mismatch,
            inf_mismatch_count=inf_mismatch,
        )

    finite_mask = torch.isfinite(a) & torch.isfinite(e)
    if not bool(finite_mask.any().item()):
        return ComparisonResult(passed=True)

    a_f = a[finite_mask].to(torch.float64)
    e_f = e[finite_mask].to(torch.float64)

    default_rtol, default_atol = _default_tol(a.dtype)
    eff_rtol = default_rtol if rtol is None else rtol
    eff_atol = default_atol if atol is None else atol
    if scale_tol > 0.0:
        max_abs_ref = float(e_f.abs().max().item())
        eff_atol = max(eff_atol, scale_tol * max_abs_ref)

    abs_err = (a_f - e_f).abs()
    denom = e_f.abs().clamp(min=1e-12)
    rel_err = abs_err / denom

    within_tol = abs_err <= (eff_atol + eff_rtol * e_f.abs())
    max_abs = float(abs_err.max().item())
    max_rel = float(rel_err.max().item())

    if bool(within_tol.all().item()):
        return ComparisonResult(passed=True, max_abs_err=max_abs, max_rel_err=max_rel)

    bad_count = int((~within_tol).sum().item())
    scale_info = f", scale_tol={scale_tol}" if scale_tol > 0.0 else ""
    return ComparisonResult(
        passed=False,
        failure_kind=mismatch_kind,
        message=(
            f"{label}: {bad_count}/{int(finite_mask.sum().item())} elements exceed tolerance "
            f"(dtype={a.dtype}, max_abs_err={max_abs:.6g}, max_rel_err={max_rel:.6g}, "
            f"rtol={eff_rtol}, atol={eff_atol:.6g}{scale_info})"
        ),
        max_abs_err=max_abs,
        max_rel_err=max_rel,
    )


def compare_outputs(
    actual: Any,
    expected: Any,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    scale_tol: float = 0.0,
    mismatch_kind: FailureKind = FailureKind.OUTPUT_MISMATCH,
) -> ComparisonResult:
    """Compare single-tensor or multi-tensor kernel outputs."""
    try:
        actual_ts = flatten_outputs(actual)
        expected_ts = flatten_outputs(expected)
    except TypeError as exc:
        return ComparisonResult(
            passed=False,
            failure_kind=mismatch_kind,
            message=str(exc),
        )

    if len(actual_ts) != len(expected_ts):
        return ComparisonResult(
            passed=False,
            failure_kind=mismatch_kind,
            message=f"Output count mismatch: actual={len(actual_ts)}, expected={len(expected_ts)}",
        )

    worst_abs = 0.0
    worst_rel = 0.0
    for idx, (a, e) in enumerate(zip(actual_ts, expected_ts, strict=True)):
        res = compare_tensors(
            a,
            e,
            rtol=rtol,
            atol=atol,
            scale_tol=scale_tol,
            mismatch_kind=mismatch_kind,
            label=f"output[{idx}]",
        )
        if not res.passed:
            return res
        worst_abs = max(worst_abs, res.max_abs_err)
        worst_rel = max(worst_rel, res.max_rel_err)

    return ComparisonResult(passed=True, max_abs_err=worst_abs, max_rel_err=worst_rel)
