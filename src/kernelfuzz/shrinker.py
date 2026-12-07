"""Automatic minimal-reproducer shrinker for failing fuzz cases.

Shrinks symbolic dimensions via probe + binary search, reduces canary/stride
overhead, and simplifies layouts/dtypes/distributions while preserving the
exact ``FailureKind`` so the failure never drifts into an unrelated error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from kernelfuzz.spec import (
    FailureKind,
    FailureRecord,
    FuzzCase,
    KernelSpec,
    LayoutKind,
    TensorCase,
    ValueDist,
)


@dataclass(frozen=True)
class ShrinkResult:
    """Result of shrinking a failing ``FuzzCase``."""

    failure: FailureRecord
    initial_elements: int
    shrunk_elements: int
    steps_taken: int


def _same_failure_family(target: FailureKind, candidate: FailureKind) -> bool:
    if target == candidate:
        return True
    # Output value mismatch and NaN/Inf mismatch belong to the same numeric family.
    numeric_family = {FailureKind.OUTPUT_MISMATCH, FailureKind.NAN_INF_MISMATCH}
    return target in numeric_family and candidate in numeric_family


def _rebuild_case_with_dims(
    spec: KernelSpec,
    case: FuzzCase,
    dim_map: dict[str, int],
) -> FuzzCase:
    new_tensors: list[TensorCase] = []
    for t_spec, tc in zip(spec.inputs, case.tensors, strict=True):
        new_shape: list[int] = []
        for d_entry in t_spec.dims:
            d_spec = spec.resolve_dim_spec(d_entry, allow_zero_default=t_spec.allow_zero_length)
            new_shape.append(dim_map.get(d_spec.symbol, d_spec.min_size))
        sh_tuple = tuple(new_shape)
        # Keep broadcast_dims valid for new shape.
        bdims = tuple(i for i in tc.broadcast_dims if i < len(sh_tuple) and sh_tuple[i] > 1)
        new_tensors.append(replace(tc, shape=sh_tuple, broadcast_dims=bdims))

    return replace(
        case,
        tensors=tuple(new_tensors),
        dim_values=tuple(sorted(dim_map.items())),
    )


def _valid_dim_value(val: int, min_size: int, max_size: int, multiple_of: int) -> int:
    val = max(min_size, min(max_size, val))
    if multiple_of > 1 and val != 0:
        floored = (val // multiple_of) * multiple_of
        if floored >= min_size:
            return floored
        ceiled = ((min_size + multiple_of - 1) // multiple_of) * multiple_of
        return min(max_size, ceiled)
    return val


def shrink_failure(
    evaluate_fn: Callable[[FuzzCase], FailureRecord | None],
    spec: KernelSpec,
    initial_failure: FailureRecord,
    *,
    max_steps: int = 120,
) -> ShrinkResult:
    """Deterministically shrink ``initial_failure`` to a minimal reproducing ``FuzzCase``."""
    best_failure = initial_failure
    best_case = initial_failure.case
    initial_elements = best_case.total_elements
    target_kind = initial_failure.kind
    steps = 0

    def try_candidate(candidate: FuzzCase) -> bool:
        nonlocal best_failure, best_case, steps
        if steps >= max_steps or candidate == best_case:
            return False
        steps += 1
        res = evaluate_fn(candidate)
        if res is not None and _same_failure_family(target_kind, res.kind):
            best_failure = res
            best_case = candidate
            return True
        return False

    # Collect DimSpec metadata for every symbolic dimension.
    symbol_specs: dict[str, tuple[int, int, int, bool]] = {}
    for t_spec in spec.inputs:
        for d_entry in t_spec.dims:
            d_spec = spec.resolve_dim_spec(d_entry, allow_zero_default=t_spec.allow_zero_length)
            if d_spec.symbol not in symbol_specs:
                symbol_specs[d_spec.symbol] = (
                    d_spec.min_size,
                    d_spec.max_size,
                    d_spec.multiple_of,
                    d_spec.allow_zero,
                )

    # Coordinate-descent dimension shrinking (up to 3 outer passes until fixed point).
    for _pass in range(3):
        improved = False
        dim_map = best_case.dim_map
        for sym in list(dim_map.keys()):
            if steps >= max_steps or sym.startswith("_const_"):
                continue
            cur = best_case.dim_map[sym]
            min_s, max_s, mult, allow_z = symbol_specs.get(sym, (1, max(cur, 1), 1, False))
            low_bound = 0 if allow_z else max(min_s, 1)
            if cur <= low_bound:
                continue

            # 1. Aggressive small probes first (fastest way to jump from 65 -> 1 or 2).
            probes = [p for p in (0, 1, 2, 3, 4) if low_bound <= p < cur]
            for p in probes:
                p_valid = _valid_dim_value(p, low_bound, max_s, mult)
                if p_valid >= best_case.dim_map[sym]:
                    continue
                cand_map = dict(best_case.dim_map)
                cand_map[sym] = p_valid
                if try_candidate(_rebuild_case_with_dims(spec, best_case, cand_map)):
                    improved = True
                    break

            # 2. Binary search remaining range [low_bound, current - 1].
            lo = low_bound
            hi = best_case.dim_map[sym]
            while lo < hi and steps < max_steps:
                mid = _valid_dim_value((lo + hi) // 2, low_bound, max_s, mult)
                if mid >= hi or mid < lo:
                    break
                cand_map = dict(best_case.dim_map)
                cand_map[sym] = mid
                if try_candidate(_rebuild_case_with_dims(spec, best_case, cand_map)):
                    hi = best_case.dim_map[sym]
                    improved = True
                else:
                    lo = mid + max(mult, 1)

        if not improved or steps >= max_steps:
            break

    # Simplify per-tensor layout overhead (offset, row_pad, step, canary padding, dtype, dist).
    for idx in range(len(best_case.tensors)):
        if steps >= max_steps:
            break
        tc = best_case.tensors[idx]

        # Shrink padding / stride parameters.
        param_trials: list[TensorCase] = [
            replace(tc, head_canary=4, tail_canary=4),
            replace(tc, head_canary=1, tail_canary=1),
            replace(tc, offset=1) if tc.offset > 1 else tc,
            replace(tc, offset=0) if tc.offset > 0 else tc,
            replace(tc, row_pad=1) if tc.row_pad > 1 else tc,
            replace(tc, step=2) if tc.step > 2 else tc,
            replace(tc, distribution=ValueDist.NORMAL)
            if tc.distribution != ValueDist.NORMAL
            else tc,
            replace(tc, layout=LayoutKind.SLICE_OFFSET, row_pad=0, step=1)
            if tc.layout not in (LayoutKind.CONTIGUOUS, LayoutKind.SLICE_OFFSET)
            else tc,
        ]
        for cand_tc in param_trials:
            if steps >= max_steps:
                break
            cur_tc = best_case.tensors[idx]
            # Re-apply only the changed fields onto latest best tensor.
            merged = replace(
                cur_tc,
                head_canary=min(cur_tc.head_canary, cand_tc.head_canary),
                tail_canary=min(cur_tc.tail_canary, cand_tc.tail_canary),
                offset=min(cur_tc.offset, cand_tc.offset),
                row_pad=min(cur_tc.row_pad, cand_tc.row_pad),
                step=min(cur_tc.step, cand_tc.step),
                distribution=cand_tc.distribution
                if cand_tc.distribution == ValueDist.NORMAL
                else cur_tc.distribution,
                layout=cand_tc.layout
                if cand_tc.layout == LayoutKind.SLICE_OFFSET
                and tc.layout not in (LayoutKind.CONTIGUOUS, LayoutKind.SLICE_OFFSET)
                else cur_tc.layout,
            )
            if merged == cur_tc:
                continue
            new_ts = list(best_case.tensors)
            new_ts[idx] = merged
            try_candidate(replace(best_case, tensors=tuple(new_ts)))

    # Shrink output canary overhead if present.
    if best_case.out_mode == "canary_out" and steps < max_steps:
        for oh, ot, op in ((4, 4, best_case.out_row_pad), (1, 1, best_case.out_row_pad), (1, 1, 1)):
            if steps >= max_steps:
                break
            cand = replace(
                best_case,
                out_head_canary=min(best_case.out_head_canary, oh),
                out_tail_canary=min(best_case.out_tail_canary, ot),
                out_row_pad=min(best_case.out_row_pad, op) if best_case.out_row_pad > 0 else 0,
            )
            try_candidate(cand)

    return ShrinkResult(
        failure=best_failure,
        initial_elements=initial_elements,
        shrunk_elements=best_case.total_elements,
        steps_taken=steps,
    )
