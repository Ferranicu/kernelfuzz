"""Main self-differential fuzzing engine orchestrating all contracts and shrinking."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from kernelfuzz.codegen import emit_standalone_reproducer
from kernelfuzz.generator import generate_fuzz_case, materialize_case
from kernelfuzz.graph import run_graph_contract
from kernelfuzz.oracle import compare_outputs, flatten_outputs, precision_tolerances
from kernelfuzz.shrinker import shrink_failure
from kernelfuzz.spec import (
    ContractKind,
    FailureKind,
    FailureRecord,
    FuzzCase,
    FuzzConfig,
    FuzzReport,
    KernelSpec,
    LayoutKind,
    ValueDist,
)
from kernelfuzz.sync_trap import HiddenSyncError, SyncTrap, suspend_sync_trap

_STICKY_CUDA_MARKERS: tuple[str, ...] = (
    "cuda error:",
    "cuda_error_",
    "misaligned address",
    "illegal memory access",
    "device-side assert",
    "an illegal instruction",
    "unspecified launch failure",
    "acceleratorerror",
)


def is_sticky_cuda_fault(text: str, returncode: int = 0) -> bool:
    """Return True if ``text`` or ``returncode`` indicates a sticky/fatal CUDA context fault."""
    low = text.lower()
    if "timed out after" in low:
        return False
    if returncode < 0:
        return True
    return any(marker in low for marker in _STICKY_CUDA_MARKERS)


def _resolve_call_kwargs(
    spec: KernelSpec,
    case: FuzzCase,
    ref_tensors: tuple[torch.Tensor, ...],
) -> dict[str, Any]:
    kwargs = case.kwargs_dict
    if spec.kwargs_factory is not None:
        with suspend_sync_trap():
            kwargs.update(spec.kwargs_factory(ref_tensors))
    return kwargs


def _active_contracts(spec: KernelSpec, config: FuzzConfig) -> tuple[ContractKind, ...]:
    enabled: list[ContractKind] = []
    for c in config.contracts:
        if c == ContractKind.ALIASING and not (
            spec.check_aliasing and (len(spec.inputs) >= 2 or spec.supports_out)
        ):
            continue
        if c == ContractKind.PRECISION_STABILITY and not spec.check_precision:
            continue
        if c == ContractKind.CUDA_GRAPH and not spec.check_graph:
            continue
        if c == ContractKind.SYNC_TRAP and not spec.check_sync:
            continue
        enabled.append(c)
    return tuple(enabled)


def _evaluate_precision(
    fn: Callable[..., Any],
    spec: KernelSpec,
    case: FuzzCase,
    adv_tensors: tuple[torch.Tensor, ...],
    ref_tensors: tuple[torch.Tensor, ...],
    kwargs: dict[str, Any],
) -> FailureRecord | None:
    low_prec_dtypes = {torch.float16, torch.bfloat16}
    if not any(t.dtype in low_prec_dtypes for t in ref_tensors):
        return None
    if any(t.numel() == 0 for t in ref_tensors):
        return None

    try:
        actual_raw = fn(*adv_tensors, **kwargs)
        fp32_inputs = tuple(
            t.detach().to(torch.float32) if t.is_floating_point() else t.clone()
            for t in ref_tensors
        )
        fp32_kwargs = spec.kwargs_factory(fp32_inputs) if spec.kwargs_factory is not None else {}
        merged_fp32_kwargs = {**case.kwargs_dict, **fp32_kwargs}
        expected_fp32_raw = fn(*fp32_inputs, **merged_fp32_kwargs)
        actual_ts = flatten_outputs(actual_raw)
        expected_fp32_ts = flatten_outputs(expected_fp32_raw)
    except Exception as exc:
        return FailureRecord(
            kernel_name=spec.name,
            contract=ContractKind.PRECISION_STABILITY,
            kind=FailureKind.RUNTIME_EXCEPTION,
            message=f"Precision check raised {type(exc).__name__}: {exc}",
            case=case,
        )

    if len(actual_ts) != len(expected_fp32_ts):
        return FailureRecord(
            kernel_name=spec.name,
            contract=ContractKind.PRECISION_STABILITY,
            kind=FailureKind.PRECISION_DIVERGENCE,
            message=(
                f"Output count mismatch vs fp32-upcast: "
                f"actual={len(actual_ts)}, expected={len(expected_fp32_ts)}"
            ),
            case=case,
        )

    expected_ts = tuple(
        e.to(dtype=a.dtype) if e.is_floating_point() and a.is_floating_point() else e
        for a, e in zip(actual_ts, expected_fp32_ts, strict=True)
    )

    # Dynamic-range-calibrated tolerances for fp16/bf16 vs fp32 upcast, keeping strict
    # NaN/Inf parity while avoiding false positives from normal cancellation on reductions.
    is_extreme = any(
        tc.distribution in (ValueDist.EXTREME_LARGE, ValueDist.DYNAMIC_RANGE) for tc in case.tensors
    )
    rtol, atol, scale_tol = precision_tolerances(
        [a.dtype for a in actual_ts],
        rtol=spec.rtol,
        atol=spec.atol,
        is_extreme=is_extreme,
    )
    cmp = compare_outputs(
        actual_ts,
        expected_ts,
        rtol=rtol,
        atol=atol,
        scale_tol=scale_tol,
        mismatch_kind=FailureKind.PRECISION_DIVERGENCE,
    )
    if not cmp.passed:
        return FailureRecord(
            kernel_name=spec.name,
            contract=ContractKind.PRECISION_STABILITY,
            kind=FailureKind.PRECISION_DIVERGENCE,
            message=f"Low-precision divergence vs fp32-upcast: {cmp.message}",
            case=case,
            max_abs_err=cmp.max_abs_err,
            max_rel_err=cmp.max_rel_err,
        )
    return None


def evaluate_case(
    fn: Callable[..., Any],
    spec: KernelSpec,
    case: FuzzCase,
) -> FailureRecord | None:
    """Evaluate one deterministic ``FuzzCase`` and return a ``FailureRecord`` if violated."""
    mat = materialize_case(case, kernel_spec=spec)
    kwargs = _resolve_call_kwargs(spec, case, mat.reference_tensors)

    if case.contract == ContractKind.SYNC_TRAP:
        # Warm up JIT and Triton @triton.autotune caches with identical shapes/dtypes/strides
        # before activating SyncTrap so cold autotuning (do_bench -> synchronize) is never
        # misreported as a runtime hidden host sync.
        warmup_mat = materialize_case(case, kernel_spec=spec)
        warmup_kwargs = _resolve_call_kwargs(spec, case, warmup_mat.reference_tensors)
        warmup_mat.assert_all_view_invariants()
        try:
            _ = fn(*warmup_mat.adversarial_tensors, **warmup_kwargs)
            if torch.device(case.device).type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(torch.device(case.device))
        except Exception as exc:
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.SYNC_TRAP,
                kind=FailureKind.RUNTIME_EXCEPTION,
                message=f"Kernel warmup raised {type(exc).__name__}: {exc}",
                case=case,
            )

        # Preserve adversarial views (e.g. SLICE_OFFSET) so view-dependent syncs are caught!
        mat.assert_all_view_invariants()
        try:
            with SyncTrap(device=case.device, trap_python_syncs=True):
                _ = fn(*mat.adversarial_tensors, **kwargs)
        except HiddenSyncError as exc:
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.SYNC_TRAP,
                kind=FailureKind.HIDDEN_HOST_SYNC,
                message=str(exc),
                case=case,
            )
        except RuntimeError as exc:
            if "sync" in str(exc).lower():
                return FailureRecord(
                    kernel_name=spec.name,
                    contract=ContractKind.SYNC_TRAP,
                    kind=FailureKind.HIDDEN_HOST_SYNC,
                    message=f"CUDA sync debug mode triggered: {exc}",
                    case=case,
                )
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.SYNC_TRAP,
                kind=FailureKind.RUNTIME_EXCEPTION,
                message=f"Kernel raised {type(exc).__name__}: {exc}",
                case=case,
            )
        except Exception as exc:
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.SYNC_TRAP,
                kind=FailureKind.RUNTIME_EXCEPTION,
                message=f"Kernel raised {type(exc).__name__}: {exc}",
                case=case,
            )
        return None

    if case.contract == ContractKind.CUDA_GRAPH:
        g_res = run_graph_contract(
            fn,
            mat.reference_tensors,
            kwargs,
            seed=case.seed,
            rtol=spec.rtol,
            atol=spec.atol,
        )
        if not g_res.passed:
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.CUDA_GRAPH,
                kind=g_res.failure_kind or FailureKind.GRAPH_REPLAY_MISMATCH,
                message=g_res.message,
                case=case,
                max_abs_err=g_res.max_abs_err,
                max_rel_err=g_res.max_rel_err,
            )
        return None

    if case.contract == ContractKind.PRECISION_STABILITY:
        mat.assert_all_view_invariants()
        return _evaluate_precision(
            fn, spec, case, mat.adversarial_tensors, mat.reference_tensors, kwargs
        )

    # STRIDE_VIEW, CANARY_WRITE, INPUT_IMMUTABILITY, ALIASING
    ref_inputs = tuple(t.clone() for t in mat.reference_tensors)
    ref_kwargs = dict(kwargs)
    ref_out: torch.Tensor | None = None
    if mat.out_tensor is not None:
        ref_out = torch.empty(
            mat.out_tensor.shape,
            dtype=mat.out_tensor.dtype,
            device=mat.out_tensor.device,
        )
        ref_kwargs["out"] = ref_out

    try:
        expected_raw = fn(*ref_inputs, **ref_kwargs)
    except Exception as exc:
        return FailureRecord(
            kernel_name=spec.name,
            contract=case.contract,
            kind=FailureKind.RUNTIME_EXCEPTION,
            message=f"Reference contiguous execution failed: {type(exc).__name__}: {exc}",
            case=case,
        )

    mat.snapshot_inputs()
    # Anti-false-pass guard: verify strides/offsets/data_ptrs right before calling the kernel!
    mat.assert_all_view_invariants()

    adv_kwargs = dict(kwargs)
    if mat.out_tensor is not None:
        adv_kwargs["out"] = mat.out_tensor

    try:
        actual_raw = fn(*mat.adversarial_tensors, **adv_kwargs)
    except Exception as exc:
        return FailureRecord(
            kernel_name=spec.name,
            contract=case.contract,
            kind=FailureKind.RUNTIME_EXCEPTION,
            message=f"Adversarial view execution raised {type(exc).__name__}: {exc}",
            case=case,
        )

    # 1. Check canary guard bands on ALL input buffers and out_buffer (syncs CUDA first).
    all_buffers = list(mat.adversarial_buffers)
    if mat.out_buffer is not None:
        all_buffers.append(mat.out_buffer)
    for buf_idx, buf in enumerate(all_buffers):
        violation = buf.check_canaries()
        if violation is not None:
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.CANARY_WRITE,
                kind=FailureKind.CANARY_CORRUPTION,
                message=f"Buffer[{buf_idx}]: {violation.summary()}",
                case=case,
                corrupted_canaries=violation.corrupted_count,
                details={
                    "region": violation.region,
                    "first_index": violation.first_index,
                    "expected_bits": violation.expected_bits,
                    "observed_bits": violation.observed_bits,
                },
            )

    # 2. Check read-only input immutability PER input buffer (only skip buffers legitimately
    # mutated by `spec.inplace`, `t_spec.mutates`, or `out_mode == "alias_input_0"`).
    mutated_buffer_indices: set[int] = set()
    if spec.inplace:
        mutated_buffer_indices.update(range(len(mat.adversarial_buffers)))
    else:
        buf_cursor = 0
        input_to_buf: dict[int, int] = {}
        for inp_idx, (t_spec, tc) in enumerate(zip(spec.inputs, case.tensors, strict=True)):
            if tc.alias_of is None:
                input_to_buf[inp_idx] = buf_cursor
                buf_cursor += 1
            else:
                input_to_buf[inp_idx] = input_to_buf.get(tc.alias_of, 0)
            if (
                t_spec.mutates
                or t_spec.may_mutate
                or (inp_idx == 0 and case.out_mode == "alias_input_0")
            ):
                mutated_buffer_indices.add(input_to_buf[inp_idx])

    for buf_idx, buf in enumerate(mat.adversarial_buffers):
        if buf_idx in mutated_buffer_indices:
            continue
        if not buf.check_input_unmodified():
            return FailureRecord(
                kernel_name=spec.name,
                contract=ContractKind.INPUT_IMMUTABILITY,
                kind=FailureKind.INPUT_MUTATION,
                message=f"Read-only input buffer[{buf_idx}] was silently mutated in-place",
                case=case,
            )

    # 3. Compare outputs (and mutated tensors / out_tensor).
    mismatch_kind = (
        FailureKind.ALIASING_CORRUPTION
        if case.contract == ContractKind.ALIASING
        else FailureKind.OUTPUT_MISMATCH
    )
    cmp = compare_outputs(
        actual_raw,
        expected_raw,
        rtol=spec.rtol,
        atol=spec.atol,
        mismatch_kind=mismatch_kind,
    )
    if not cmp.passed:
        return FailureRecord(
            kernel_name=spec.name,
            contract=case.contract,
            kind=cmp.failure_kind or mismatch_kind,
            message=cmp.message,
            case=case,
            max_abs_err=cmp.max_abs_err,
            max_rel_err=cmp.max_rel_err,
        )

    if mat.out_tensor is not None and ref_out is not None:
        cmp_out = compare_outputs(
            mat.out_tensor,
            ref_out,
            rtol=spec.rtol,
            atol=spec.atol,
            mismatch_kind=mismatch_kind,
        )
        if not cmp_out.passed:
            return FailureRecord(
                kernel_name=spec.name,
                contract=case.contract,
                kind=cmp_out.failure_kind or mismatch_kind,
                message=f"out= buffer mismatch: {cmp_out.message}",
                case=case,
                max_abs_err=cmp_out.max_abs_err,
                max_rel_err=cmp_out.max_rel_err,
            )

    # Compare every mutated input tensor (either `spec.inplace` or per-input `t.mutates=True`).
    mutated_input_indices = [
        i for i, t_spec in enumerate(spec.inputs) if spec.inplace or t_spec.mutates
    ]
    if mutated_input_indices:
        adv_mut = tuple(mat.adversarial_tensors[i] for i in mutated_input_indices)
        ref_mut = tuple(ref_inputs[i] for i in mutated_input_indices)
        cmp_in = compare_outputs(
            adv_mut,
            ref_mut,
            rtol=spec.rtol,
            atol=spec.atol,
            mismatch_kind=mismatch_kind,
        )
        if not cmp_in.passed:
            return FailureRecord(
                kernel_name=spec.name,
                contract=case.contract,
                kind=cmp_in.failure_kind or mismatch_kind,
                message=f"In-place mutated tensor mismatch: {cmp_in.message}",
                case=case,
                max_abs_err=cmp_in.max_abs_err,
                max_rel_err=cmp_in.max_rel_err,
            )

    return None


def _patch_tensor_layout(
    spec: KernelSpec,
    case: FuzzCase,
    input_idx: int,
    layout: LayoutKind,
) -> FuzzCase | None:
    """Apply a specific adversarial layout to ``case.tensors[input_idx]`` if valid."""
    if input_idx >= len(case.tensors) or input_idx >= len(spec.inputs):
        return None
    t_spec = spec.inputs[input_idx]
    tc = case.tensors[input_idx]
    if not t_spec.allow_non_contiguous or tc.alias_of is not None:
        return None
    if layout == LayoutKind.BROADCAST_ZERO_STRIDE and not (
        t_spec.allow_broadcast
        and not t_spec.mutates
        and not t_spec.may_mutate
        and not spec.inplace
        and any(d > 1 for d in tc.shape)
    ):
        return None
    if layout in (LayoutKind.STRIDED_GAP, LayoutKind.TRANSPOSED) and len(tc.shape) < 2:
        return None
    bdims = (
        (next(i for i, d in enumerate(tc.shape) if d > 1),)
        if layout == LayoutKind.BROADCAST_ZERO_STRIDE
        else ()
    )
    tdims = (len(tc.shape) - 2, len(tc.shape) - 1) if layout == LayoutKind.TRANSPOSED else None
    patched = replace(
        tc,
        layout=layout,
        offset=max(tc.offset, 3),
        row_pad=3 if layout == LayoutKind.STRIDED_GAP else 0,
        step=2 if layout == LayoutKind.NON_UNIT_LAST_STRIDE else 1,
        transpose_dims=tdims,
        broadcast_dims=bdims,
    )
    new_ts = list(case.tensors)
    new_ts[input_idx] = patched
    return replace(case, tensors=tuple(new_ts))


def _build_deterministic_schedule(
    spec: KernelSpec,
    config: FuzzConfig,
) -> list[FuzzCase]:
    """Build a deterministic schedule guaranteeing coverage of every enabled contract & input."""
    contracts = _active_contracts(spec, config)
    if not contracts:
        return []

    cases: list[FuzzCase] = []
    trial_seed = config.seed

    # Phase 0: Guaranteed 1 trial for EVERY enabled contract FIRST so small `trials` budgets
    # never silently starve ALIASING, CUDA_GRAPH, SYNC_TRAP, or INPUT_IMMUTABILITY!
    for c in contracts:
        case = generate_fuzz_case(
            spec,
            c,
            trial_seed,
            device=config.device,
            allow_zero_length=config.allow_zero_length,
        )
        trial_seed += 1
        if c == ContractKind.PRECISION_STABILITY:
            case = replace(
                case,
                tensors=tuple(
                    replace(tc, distribution=ValueDist.EXTREME_LARGE) for tc in case.tensors
                ),
            )
        cases.append(case)

    # Phase 1: Guaranteed coverage of every core adversarial layout across ALL eligible inputs
    # (never patching only input 0!).
    if ContractKind.STRIDE_VIEW in contracts and spec.inputs:
        guaranteed_layouts = (
            LayoutKind.SLICE_OFFSET,
            LayoutKind.STRIDED_GAP,
            LayoutKind.TRANSPOSED,
            LayoutKind.NON_UNIT_LAST_STRIDE,
            LayoutKind.BROADCAST_ZERO_STRIDE,
        )
        for input_idx in range(len(spec.inputs)):
            if not spec.inputs[input_idx].allow_non_contiguous:
                continue
            for layout in guaranteed_layouts:
                base = generate_fuzz_case(
                    spec,
                    ContractKind.STRIDE_VIEW,
                    trial_seed,
                    device=config.device,
                    allow_zero_length=False,
                )
                trial_seed += 1
                patched = _patch_tensor_layout(spec, base, input_idx, layout)
                if patched is not None:
                    cases.append(patched)

    # Guaranteed zero-length trial when permitted by spec & config.
    if (
        config.allow_zero_length
        and ContractKind.CANARY_WRITE in contracts
        and spec.inputs
        and any(
            spec.resolve_dim_spec(d, allow_zero_default=spec.inputs[0].allow_zero_length).allow_zero
            for d in spec.inputs[0].dims
        )
    ):
        zcase = generate_fuzz_case(
            spec,
            ContractKind.CANARY_WRITE,
            trial_seed,
            device=config.device,
            allow_zero_length=True,
        )
        trial_seed += 1
        dmap = dict(zcase.dim_values)
        for d_entry in spec.inputs[0].dims:
            d_spec = spec.resolve_dim_spec(
                d_entry, allow_zero_default=spec.inputs[0].allow_zero_length
            )
            if d_spec.allow_zero and not d_spec.symbol.startswith("_const_"):
                dmap[d_spec.symbol] = 0
                break
        z_tensors = []
        for t_spec, tc in zip(spec.inputs, zcase.tensors, strict=True):
            sh = tuple(
                dmap[spec.resolve_dim_spec(de, t_spec.allow_zero_length).symbol]
                for de in t_spec.dims
            )
            z_tensors.append(replace(tc, shape=sh, broadcast_dims=()))
        cases.append(
            replace(zcase, tensors=tuple(z_tensors), dim_values=tuple(sorted(dmap.items())))
        )

    # Phase 2: Fill remaining budget up to config.trials round-robin across contracts.
    idx = 0
    while len(cases) < config.trials:
        c = contracts[idx % len(contracts)]
        cases.append(
            generate_fuzz_case(
                spec,
                c,
                trial_seed,
                device=config.device,
                allow_zero_length=config.allow_zero_length,
            )
        )
        trial_seed += 1
        idx += 1

    # Always keep at least Phase 0 (all active contracts); respect config.trials above that.
    limit = max(config.trials, len(contracts))
    return cases[:limit]


def fuzz_kernel(
    fn: Callable[..., Any],
    spec: KernelSpec,
    config: FuzzConfig | None = None,
    *,
    on_trial_start: Callable[[int, FuzzCase], None] | None = None,
) -> FuzzReport:
    """Fuzz ``fn`` across all configured contracts, shrink failures, and emit a reproducer."""
    cfg = config or FuzzConfig()
    schedule = _build_deterministic_schedule(spec, cfg)

    failures: list[FailureRecord] = []
    trials_run = 0
    for case in schedule:
        trials_run += 1
        if on_trial_start is not None:
            on_trial_start(trials_run, case)
        failure = evaluate_case(fn, spec, case)
        if failure is not None:
            failures.append(failure)
            if cfg.fail_fast:
                break

    if not failures:
        return FuzzReport(
            kernel_name=spec.name,
            seed=cfg.seed,
            trials_run=trials_run,
            device=cfg.device,
        )

    primary = failures[0]
    shrunk_failure: FailureRecord = primary
    initial_elements = primary.case.total_elements
    shrunk_elements = initial_elements
    shrink_steps = 0

    sticky_fault = primary.kind == FailureKind.RUNTIME_EXCEPTION and is_sticky_cuda_fault(
        primary.message
    )
    if cfg.shrink and not sticky_fault:
        s_res = shrink_failure(
            lambda c: evaluate_case(fn, spec, c),
            spec,
            primary,
            max_steps=cfg.max_shrink_steps,
        )
        shrunk_failure = s_res.failure
        initial_elements = s_res.initial_elements
        shrunk_elements = s_res.shrunk_elements
        shrink_steps = s_res.steps_taken

    repro_code = emit_standalone_reproducer(spec, shrunk_failure, fn=fn)

    return FuzzReport(
        kernel_name=spec.name,
        seed=cfg.seed,
        trials_run=trials_run,
        device=cfg.device,
        failures=tuple(failures),
        shrunk_failure=shrunk_failure,
        initial_elements=initial_elements,
        shrunk_elements=shrunk_elements,
        shrink_steps=shrink_steps,
        reproducer_code=repro_code,
    )


def assert_kernel_contracts(
    fn: Callable[..., Any],
    spec: KernelSpec,
    *,
    config: FuzzConfig | None = None,
    repro_dir: Path | None = None,
) -> FuzzReport:
    """Fuzz ``fn`` against all contracts and raise a crisp ``AssertionError`` on violation."""
    report = fuzz_kernel(fn, spec, config=config)
    if report.passed:
        return report

    failure = report.shrunk_failure or report.failures[0]
    saved_path: Path | None = None
    if repro_dir is not None and report.reproducer_code is not None:
        repro_dir.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in spec.name)
        saved_path = repro_dir / f"repro_{safe_name}.py"
        saved_path.write_text(report.reproducer_code, encoding="utf-8")

    shapes = [t.shape for t in failure.case.tensors]
    layouts = [t.layout.value for t in failure.case.tensors]
    dtypes = [t.dtype for t in failure.case.tensors]
    lines = [
        f"kernelfuzz contract violation in `{spec.name}`:",
        f"  contract : {failure.contract.value}",
        f"  kind     : {failure.kind.value}",
        f"  seed     : {failure.case.seed}",
        f"  shapes   : {shapes} (dtypes={dtypes}, layouts={layouts})",
        f"  shrunk   : {report.initial_elements} -> {report.shrunk_elements} elements "
        f"({report.shrink_steps} steps)",
        f"  message  : {failure.message}",
    ]
    if saved_path is not None:
        lines.append(f"  repro    : {saved_path}")
    raise AssertionError("\n".join(lines))
