"""Standalone minimal-reproducer generator (20-40 lines, zero kernelfuzz imports).

Also includes AST-based import verification and fresh-subprocess execution
helpers to guarantee emitted reproducers run cleanly outside ``kernelfuzz``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from kernelfuzz.canary import _compute_layout_geometry
from kernelfuzz.oracle import DEFAULT_TOLERANCES, precision_tolerances
from kernelfuzz.spec import (
    FailureKind,
    FailureRecord,
    KernelSpec,
    LayoutKind,
    TensorCase,
    ValueDist,
    dtype_from_name,
)

# Errors indicating a broken generated script rather than a reproduced kernel violation.
_HARNESS_BUG_ERRORS: tuple[str, ...] = (
    "SyntaxError:",
    "IndentationError:",
    "NameError:",
    "AttributeError:",
    "TypeError:",
    "ImportError:",
    "ModuleNotFoundError:",
)


def resolve_target_import(fn: Callable[..., Any] | None, spec: KernelSpec) -> str:
    """Resolve ``module:name`` import string for standalone code generation."""
    if spec.target_import:
        return spec.target_import
    if fn is not None:
        mod = getattr(fn, "__module__", None)
        name = getattr(fn, "__name__", None)
        qual = getattr(fn, "__qualname__", None)
        if isinstance(mod, str) and isinstance(name, str) and qual == name and mod != "__main__":
            return f"{mod}:{name}"
    return "your_module:your_kernel"


def _import_line(target_import: str) -> str:
    if ":" in target_import:
        mod, attr = target_import.split(":", 1)
        if "." in attr:
            root_attr, rest = attr.split(".", 1)
            return f"from {mod} import {root_attr}; kernel_fn = {root_attr}.{rest}"
        return f"from {mod} import {attr} as kernel_fn"
    return f"import {target_import} as kernel_fn"


def _target_import_lines(fn: Callable[..., Any] | None, spec: KernelSpec) -> list[str]:
    if spec.target_setup:
        return spec.target_setup.strip().splitlines()
    return [_import_line(resolve_target_import(fn, spec))]


def _resolve_tolerances(
    spec: KernelSpec,
    case_tensors: tuple[TensorCase, ...],
    *,
    precision_mode: bool = False,
) -> tuple[float, float, float]:
    dtypes = [dtype_from_name(tc.dtype) for tc in case_tensors]
    if precision_mode:
        is_extreme = any(
            tc.distribution in (ValueDist.EXTREME_LARGE, ValueDist.DYNAMIC_RANGE)
            for tc in case_tensors
        )
        return precision_tolerances(
            dtypes,
            rtol=spec.rtol,
            atol=spec.atol,
            is_extreme=is_extreme,
        )

    # Pick tightest/matching tolerance for the primary floating-point dtype.
    fp_dtypes = [dt for dt in dtypes if dt.is_floating_point]
    if fp_dtypes:
        def_rtol, def_atol = DEFAULT_TOLERANCES.get(fp_dtypes[0], (1e-4, 1e-5))
    else:
        def_rtol, def_atol = (0.0, 0.0)
    return (
        def_rtol if spec.rtol is None else spec.rtol,
        def_atol if spec.atol is None else spec.atol,
        0.0,
    )


def _resolve_emitted_kwargs(spec: KernelSpec, failure: FailureRecord) -> dict[str, Any]:
    kwargs = failure.case.kwargs_dict
    if spec.kwargs_factory is not None:
        dummy_refs = tuple(
            torch.empty(tc.shape, dtype=dtype_from_name(tc.dtype)) for tc in failure.case.tensors
        )
        kwargs.update(spec.kwargs_factory(dummy_refs))
    return kwargs


def _resolve_out_shape(spec: KernelSpec, failure: FailureRecord) -> tuple[int, ...]:
    if not failure.case.tensors:
        return ()
    if spec.out_shape_fn is not None:
        dummy_refs = tuple(
            torch.empty(tc.shape, dtype=dtype_from_name(tc.dtype)) for tc in failure.case.tensors
        )
        return tuple(spec.out_shape_fn(dummy_refs))
    return failure.case.tensors[0].shape


def _dist_expr(tc: TensorCase, var: str) -> list[str]:
    """Emit concise pure-PyTorch lines producing logical tensor ``var``."""
    dt = f"torch.{tc.dtype}"
    shape_s = repr(tc.shape)
    if any(d == 0 for d in tc.shape):
        return [f"{var} = torch.empty({shape_s}, dtype={dt}, device=device)"]

    if tc.dtype == "bool":
        return [
            f"{var} = torch.randint(0, 2, {shape_s}, generator=g, dtype=torch.int8)"
            f".to(dtype=torch.bool, device=device)"
        ]
    if tc.dtype.startswith(("int", "uint")):
        lo, hi = (0, 8)
        if tc.value_range is not None:
            lo = int(tc.value_range[0])
            hi = max(int(tc.value_range[1]), lo + 1)
        return [
            f"{var} = torch.randint({lo}, {hi}, {shape_s}, generator=g, dtype=torch.int64)"
            f".to(dtype={dt}, device=device)"
        ]

    if tc.value_range is not None:
        flo, fhi = tc.value_range
        expr = f"(torch.rand({shape_s}, generator=g) * {fhi - flo!r} + {flo!r})"
    elif tc.distribution == ValueDist.EXTREME_LARGE:
        default_mag = 600.0 if tc.dtype == "float16" else 2000.0
        mag = tc.max_extreme_magnitude if tc.max_extreme_magnitude is not None else default_mag
        expr = (
            f"((torch.rand({shape_s}, generator=g) * 0.5 + 0.5) * {mag!r} * "
            f"torch.where(torch.rand({shape_s}, generator=g) > 0.5, 1.0, -1.0))"
        )
    elif tc.distribution == ValueDist.EXTREME_SMALL:
        scale = 1e-4 if tc.dtype == "float16" else 1e-6
        expr = f"(torch.randn({shape_s}, generator=g) * {scale!r})"
    elif tc.distribution == ValueDist.SUBNORMAL:
        sub = 1e-6 if tc.dtype == "float16" else 1e-38
        expr = (
            f"(torch.full({shape_s}, {sub!r}) * "
            f"torch.where(torch.rand({shape_s}, generator=g) > 0.5, 1.0, -1.0))"
        )
    elif tc.distribution == ValueDist.CONSTANT:
        expr = f"torch.full({shape_s}, float(torch.randn(1, generator=g).item()))"
    elif tc.distribution == ValueDist.ZEROS:
        expr = f"torch.zeros({shape_s})"
    elif tc.distribution == ValueDist.UNIFORM:
        expr = f"(torch.rand({shape_s}, generator=g) * 4.0 - 2.0)"
    elif tc.distribution == ValueDist.ALT_SIGN:
        expr = (
            f"(torch.where((torch.arange({tc.numel}) % 2) == 0, 1.0, -1.0).reshape({shape_s})"
            f" * (torch.rand({shape_s}, generator=g) * 2.0 + 0.5))"
        )
    elif tc.distribution == ValueDist.DYNAMIC_RANGE:
        mag = (
            tc.max_extreme_magnitude
            if tc.max_extreme_magnitude is not None
            else (300.0 if tc.dtype == "float16" else 1000.0)
        )
        return [
            f"{var} = (torch.randn({shape_s}, generator=g) * 0.01).to(dtype={dt}, device=device)",
            f"if {var}.numel(): {var}.reshape(-1)[0] = {mag!r}",
            f"if {var}.numel() > 1: {var}.reshape(-1)[-1] = {-mag * 0.99!r}",
        ]
    else:
        expr = f"torch.randn({shape_s}, generator=g)"

    return [f"{var} = {expr}.to(dtype={dt}, device=device)"]


def _canary_fill_line(parent_var: str, dtype_name: str) -> str:
    if dtype_name == "float32":
        return f"{parent_var}.view(torch.int32).fill_(0x7FC01337)"
    if dtype_name == "float16":
        return f"{parent_var}.view(torch.int16).fill_(0x7E37)"
    if dtype_name == "bfloat16":
        return f"{parent_var}.view(torch.int16).fill_(0x7FC7)"
    if dtype_name == "float64":
        return f"{parent_var}.view(torch.int64).fill_(0x7FF8000000001337)"
    if dtype_name == "int64":
        return f"{parent_var}.fill_(0x5A5A5A5A5A5A5A5A)"
    if dtype_name == "int32":
        return f"{parent_var}.fill_(0x5A5A5A5A)"
    if dtype_name == "int16":
        return f"{parent_var}.fill_(0x5A5A)"
    if dtype_name == "uint8":
        return f"{parent_var}.fill_(0xA5)"
    if dtype_name == "bool":
        return f"{parent_var}.view(torch.uint8).fill_(0xA5)"
    return f"{parent_var}.fill_(0x5A)"


def _raw_view_expr(var: str, dtype_name: str) -> str:
    if dtype_name in ("float32", "int32"):
        return f"{var}.view(torch.int32)"
    if dtype_name in ("float16", "bfloat16", "int16"):
        return f"{var}.view(torch.int16)"
    if dtype_name in ("float64", "int64"):
        return f"{var}.view(torch.int64)"
    return f"{var}.view(torch.uint8)"


def _format_kwargs(kwargs: dict[str, Any]) -> str:
    if not kwargs:
        return ""
    parts = [f"{k}={v!r}" for k, v in sorted(kwargs.items())]
    return ", " + ", ".join(parts)


def _tensor_view_block(
    idx: int,
    tc: TensorCase,
    *,
    need_parent: bool,
    compact: bool = False,
) -> tuple[list[str], str]:
    """Build lines creating view ``x{idx}`` (and optional ``p{idx}``)."""
    var = f"x{idx}"
    if tc.alias_of is not None:
        base = f"x{tc.alias_of}"
        if tc.alias_mode == "transpose":
            return [f"{var} = {base}.transpose(0, 1)"], var
        return [f"{var} = {base}"], var

    lines: list[str] = [f"g = torch.Generator().manual_seed({tc.data_seed})"]
    lines.extend(_dist_expr(tc, f"d{idx}"))

    strides, storage_offset, parent_numel = _compute_layout_geometry(
        tc.shape,
        tc.layout,
        offset=tc.offset,
        row_pad=tc.row_pad,
        step=tc.step,
        head_canary=tc.head_canary,
        tail_canary=tc.tail_canary,
        transpose_dims=tc.transpose_dims,
        broadcast_dims=tc.broadcast_dims,
    )

    if not need_parent and tc.layout == LayoutKind.CONTIGUOUS:
        lines.append(f"{var} = d{idx}")
        return lines, var

    pvar = f"p{idx}"
    fill_stmt = _canary_fill_line(pvar, tc.dtype)
    if compact:
        lines.append(
            f"{pvar} = torch.empty({parent_numel}, dtype=torch.{tc.dtype}, device=device); "
            f"{fill_stmt}"
        )
    else:
        lines.append(f"{pvar} = torch.empty({parent_numel}, dtype=torch.{tc.dtype}, device=device)")
        lines.append(fill_stmt)
    lines.append(f"{var} = torch.as_strided({pvar}, {tc.shape!r}, {strides!r}, {storage_offset})")
    if tc.numel > 0:
        if tc.layout == LayoutKind.BROADCAST_ZERO_STRIDE and any(s == 0 for s in strides):
            sl = ", ".join("0" if s == 0 else ":" for s in strides)
            lines.append(f"{var}[{sl}].copy_(d{idx}[{sl}])")
        elif tc.layout == LayoutKind.OVERLAPPING_STRIDE:
            lines.append(
                f"idx{idx} = torch.tensor([{storage_offset}], dtype=torch.int64, device=device)"
            )
            lines.append(
                f"for _d, _s in zip({tc.shape!r}, {strides!r}): "
                f"idx{idx} = (idx{idx}.unsqueeze(-1) + torch.arange(_d, device=device) * _s)"
                f".reshape(-1)"
            )
            lines.append(f"pos{idx} = torch.unique(idx{idx}, sorted=True)")
            lines.append(f"{pvar}[pos{idx}] = d{idx}.reshape(-1)[:pos{idx}.numel()]")
        else:
            lines.append(f"{var}.copy_(d{idx})")
    return lines, var


def _emit_tuple_check_lines(
    rtol: float,
    atol: float,
    label: str,
    *,
    scale_tol: float = 0.0,
) -> list[str]:
    """Emit compact comparison lines supporting single tensor or tuple/list outputs."""
    if scale_tol > 0.0:
        atol_expr = (
            f"max({atol!r}, {scale_tol!r} * float(e[m].float().abs().max().item())) "
            f"if m.any() else {atol!r}"
        )
        allclose_lines = [
            f"            _at = {atol_expr}",
            f"            assert torch.allclose("
            f"a[m].float(), e[m].float(), rtol={rtol!r}, atol=_at), '{label}: Output mismatch'",
        ]
    else:
        allclose_lines = [
            f"            assert torch.allclose("
            f"a[m].float(), e[m].float(), rtol={rtol!r}, atol={atol!r}), "
            f"'{label}: Output mismatch'",
        ]
    return [
        "def _check(a_raw, e_raw):",
        "    a_ts = (a_raw,) if isinstance(a_raw, torch.Tensor) "
        "else tuple(t for t in a_raw if t is not None)",
        "    e_ts = (e_raw,) if isinstance(e_raw, torch.Tensor) "
        "else tuple(t for t in e_raw if t is not None)",
        f"    assert len(a_ts) == len(e_ts), '{label}: output count mismatch'",
        "    for a, e in zip(a_ts, e_ts):",
        f"        assert a.shape == e.shape and a.dtype == e.dtype, '{label}: shape/dtype'",
        "        if a.is_floating_point():",
        f"            assert torch.isnan(a).equal(torch.isnan(e)), '{label}: NaN mismatch'",
        f"            assert torch.isposinf(a).equal(torch.isposinf(e)), '{label}: +Inf mismatch'",
        f"            assert torch.isneginf(a).equal(torch.isneginf(e)), '{label}: -Inf mismatch'",
        "            m = torch.isfinite(a) & torch.isfinite(e)",
        *allclose_lines,
        "        else:",
        f"            assert torch.equal(a.contiguous(), e.contiguous()), '{label}: Exact'",
    ]


def emit_standalone_reproducer(
    spec: KernelSpec,
    failure: FailureRecord,
    *,
    fn: Callable[..., Any] | None = None,
) -> str:
    """Emit a self-contained 20-40 line Python reproducer with zero kernelfuzz imports."""
    case = failure.case
    resolved_kwargs = _resolve_emitted_kwargs(spec, failure)
    kw_str = _format_kwargs(resolved_kwargs)
    kind = failure.kind
    compact = len(case.tensors) >= 3

    lines: list[str] = [
        f'"""Standalone reproducer for {spec.name} ({kind.value}, seed={case.seed})."""',
        "import gc",
        "import torch",
        *_target_import_lines(fn, spec),
        "",
        f"device = torch.device({case.device!r})",
    ]

    if kind == FailureKind.HIDDEN_HOST_SYNC:
        arg_vars: list[str] = []
        parent_vars: list[str] = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True, compact=compact)
            lines.extend(blk)
            arg_vars.append(v)
            if tc.alias_of is None:
                parent_vars.append(f"p{i}")
        args_s = ", ".join(arg_vars)
        if parent_vars and len(parent_vars) == len(arg_vars):
            p_tup = (
                f"({parent_vars[0]},)" if len(parent_vars) == 1 else f"({', '.join(parent_vars)})"
            )
            x_tup = f"({arg_vars[0]},)" if len(arg_vars) == 1 else f"({args_s})"
            warmup_line = (
                f"_ = kernel_fn(*(torch.as_strided(p.clone(), x.shape, x.stride(), "
                f"x.storage_offset()) for p, x in zip({p_tup}, {x_tup})){kw_str})"
            )
        else:
            warmup_line = f"_ = kernel_fn({args_s}{kw_str})"
        lines.extend(
            [
                warmup_line,
                "if device.type == 'cuda': torch.cuda.synchronize()",
                "def _trap(op):",
                "    def _raise(*_a, **_k):",
                '        raise RuntimeError(f"Hidden host sync via {op}")',
                "    return _raise",
                "t_attrs = ('item', 'tolist', 'numpy', '__bool__', '__int__', '__float__', "
                "'cpu', 'nonzero')",
                "orig_t = {k: getattr(torch.Tensor, k) for k in t_attrs}",
                "orig_cs, orig_nz = torch.cuda.synchronize, torch.nonzero",
                "if device.type == 'cuda': torch.cuda.set_sync_debug_mode('error')",
                "for k in t_attrs: setattr(torch.Tensor, k, _trap(k))",
                "torch.cuda.synchronize = _trap('cuda.synchronize'); "
                "torch.nonzero = _trap('nonzero')",
                "try:",
                f"    kernel_fn({args_s}{kw_str})",
                "finally:",
                "    for k, fn0 in orig_t.items(): setattr(torch.Tensor, k, fn0)",
                "    torch.cuda.synchronize, torch.nonzero = orig_cs, orig_nz",
                "    if device.type == 'cuda': torch.cuda.set_sync_debug_mode(0)",
                'raise SystemExit("Did not trigger hidden host sync")',
            ]
        )
        return "\n".join(lines) + "\n"

    if kind in (
        FailureKind.GRAPH_STALE_POINTER,
        FailureKind.GRAPH_REPLAY_MISMATCH,
        FailureKind.GRAPH_CAPTURE_ERROR,
    ):
        arg_vars = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=False, compact=compact)
            lines.extend(blk)
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        rtol, atol, _ = _resolve_tolerances(spec, case.tensors)
        lines.extend(
            [
                f"in1 = ({args_s},)" if len(arg_vars) == 1 else f"in1 = ({args_s})",
                "g2 = torch.Generator().manual_seed(0x5F3759DF)",
                "def _nxt(t):",
                "    if t.numel() == 0: return torch.empty_like(t)",
                "    if t.dtype == torch.bool: return torch.randint("
                "0, 2, t.shape, generator=g2, dtype=torch.int8).to(torch.bool).to(device)",
                "    if t.is_floating_point(): return (t * -0.5 + ("
                "torch.randn(t.shape, generator=g2) * 0.75 + 1.25)"
                ".to(device=device, dtype=t.dtype)).to(t.dtype)",
                "    return torch.randint(0, 8, t.shape, generator=g2, dtype=torch.int64)"
                ".to(device=device, dtype=t.dtype)",
                "in2 = tuple(_nxt(t) for t in in1)",
                "_cl = lambda o: (o.clone(),) if isinstance(o, torch.Tensor) "
                "else tuple(t.clone() for t in o if t is not None)",
                "e1_in, e2_in = tuple(t.clone() for t in in1), tuple(t.clone() for t in in2)",
                f"eager1, eager2 = _cl(kernel_fn(*e1_in{kw_str})), _cl(kernel_fn(*e2_in{kw_str}))",
                "static = tuple(t.clone() for t in in1)",
            ]
        )
        if case.device.startswith("cuda"):
            lines.extend(
                [
                    "s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())",
                    f"with torch.cuda.stream(s): _ = kernel_fn(*static{kw_str})",
                    "torch.cuda.synchronize(); graph = torch.cuda.CUDAGraph()",
                    f"with torch.cuda.graph(graph, stream=s): sout = kernel_fn(*static{kw_str})",
                    "gc.collect(); torch.cuda.empty_cache()",
                    "plan = ((4096,32),(16384,32),(65536,32),(262144,8),"
                    "(524288,8),(2097152,2),(8388608,2))",
                    "for st in (s, None):",
                    "    ctx = torch.cuda.stream(st) if st is not None else "
                    "torch.cuda.stream(torch.cuda.current_stream())",
                    "    with ctx: _p = [torch.empty(n, dtype=torch.uint8, device=device)"
                    ".fill_(0xFF) for n, c in plan for _ in range(c)]",
                    "    torch.cuda.synchronize(); del _p; gc.collect(); torch.cuda.empty_cache()",
                    "for s_in, src in zip(static, in1): s_in.copy_(src)",
                    "graph.replay(); r1 = _cl(sout)",
                    "for s_in, src in zip(static, in2): s_in.copy_(src)",
                    "graph.replay(); torch.cuda.synchronize(); r2 = _cl(sout)",
                ]
            )
        else:
            lines.extend(
                [
                    f"_ = kernel_fn(*static{kw_str})",
                    "gc.collect()",
                    "poison = [torch.full((65536,), float('nan'), device=device) for _ in (0, 1)]",
                    "for s, src in zip(static, in1): s.copy_(src)",
                    f"r1 = _cl(kernel_fn(*static{kw_str}))",
                    "for s, src in zip(static, in2): s.copy_(src)",
                    f"r2 = _cl(kernel_fn(*static{kw_str}))",
                ]
            )
        lines.extend(
            [
                "for idx, (r, e) in enumerate([(r1, eager1), (r2, eager2)], 1):",
                "    for a, b in zip(r, e):",
                "        assert torch.isnan(a).equal(torch.isnan(b)) "
                "and torch.isposinf(a).equal(torch.isposinf(b)) "
                "and torch.isneginf(a).equal(torch.isneginf(b)), f'Replay {idx} non-finite'",
                f"        m = torch.isfinite(a) & torch.isfinite(b); assert torch.allclose("
                f"a[m].float(), b[m].float(), rtol={rtol!r}, atol={atol!r}), "
                "f'Replay {idx} mismatch'",
            ]
        )
        return "\n".join(lines) + "\n"

    if kind == FailureKind.PRECISION_DIVERGENCE:
        arg_vars = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True, compact=compact)
            lines.extend(blk)
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        fp32_args = ", ".join(f"{v}.float() if {v}.is_floating_point() else {v}" for v in arg_vars)
        rtol, atol, scale_tol = _resolve_tolerances(spec, case.tensors, precision_mode=True)
        lines.extend(
            [
                f"actual = kernel_fn({args_s}{kw_str})",
                f"exp32 = kernel_fn({fp32_args}{kw_str})",
                "if device.type == 'cuda': torch.cuda.synchronize()",
                "a_ts = (actual,) if isinstance(actual, torch.Tensor) "
                "else tuple(t for t in actual if t is not None)",
                "e_ts = (exp32,) if isinstance(exp32, torch.Tensor) "
                "else tuple(t for t in exp32 if t is not None)",
                "e_cast = tuple(e.to(a.dtype) if e.is_floating_point() and a.is_floating_point() "
                "else e for a, e in zip(a_ts, e_ts))",
            ]
        )
        lines.extend(_emit_tuple_check_lines(rtol, atol, "vs fp32", scale_tol=scale_tol))
        lines.append("_check(a_ts, e_cast)")
        return "\n".join(lines) + "\n"

    if kind == FailureKind.CANARY_CORRUPTION:
        arg_vars = []
        check_targets: list[tuple[str, str, tuple[int, ...], tuple[int, ...], int, int]] = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True, compact=compact)
            lines.extend(blk)
            arg_vars.append(v)
            if tc.alias_of is None:
                strides, offset, pnumel = _compute_layout_geometry(
                    tc.shape,
                    tc.layout,
                    offset=tc.offset,
                    row_pad=tc.row_pad,
                    step=tc.step,
                    head_canary=tc.head_canary,
                    tail_canary=tc.tail_canary,
                    transpose_dims=tc.transpose_dims,
                    broadcast_dims=tc.broadcast_dims,
                )
                lines.append(f"snap_p{i} = {_raw_view_expr(f'p{i}', tc.dtype)}.clone()")
                check_targets.append((f"p{i}", tc.dtype, tc.shape, strides, offset, pnumel))

        out_arg = ""
        if case.out_mode == "canary_out" and case.tensors:
            t0 = case.tensors[0]
            out_shape = _resolve_out_shape(spec, failure)
            out_layout = (
                LayoutKind.STRIDED_GAP
                if (case.out_row_pad > 0 and len(out_shape) >= 2)
                else LayoutKind.SLICE_OFFSET
            )
            o_strides, o_off, o_pnumel = _compute_layout_geometry(
                out_shape,
                out_layout,
                offset=0,
                row_pad=case.out_row_pad,
                step=1,
                head_canary=case.out_head_canary,
                tail_canary=case.out_tail_canary,
                transpose_dims=None,
                broadcast_dims=(),
            )
            fill_out = _canary_fill_line("p_out", t0.dtype)
            lines.append(
                f"p_out = torch.empty({o_pnumel}, dtype=torch.{t0.dtype}, device=device); "
                f"{fill_out}"
            )
            lines.append(f"out_v = torch.as_strided(p_out, {out_shape!r}, {o_strides!r}, {o_off})")
            if all(d > 0 for d in out_shape):
                lines.append("out_v.zero_()")
            lines.append(f"snap_p_out = {_raw_view_expr('p_out', t0.dtype)}.clone()")
            check_targets.append(("p_out", t0.dtype, out_shape, o_strides, o_off, o_pnumel))
            out_arg = ", out=out_v"

        args_s = ", ".join(arg_vars)
        lines.append(f"kernel_fn({args_s}{out_arg}{kw_str})")
        lines.append("if device.type == 'cuda': torch.cuda.synchronize()")
        lines.extend(
            [
                "def _cmask(shape, strides, offset, n):",
                "    m = torch.ones(n, dtype=torch.bool, device=device)",
                "    if not any(d == 0 for d in shape):",
                "        idx = torch.tensor([offset], dtype=torch.int64, device=device)",
                "        for d, st in zip(shape, strides):",
                "            if st: idx = (idx.unsqueeze(-1) + "
                "torch.arange(d, device=device) * st).reshape(-1)",
                "        m[idx] = False",
                "    return m",
            ]
        )
        for pvar, dt_name, sh, st, off, pn in check_targets:
            raw_cur = _raw_view_expr(pvar, dt_name)
            lines.append(
                f"assert ({raw_cur} == snap_{pvar})[_cmask({sh!r}, {st!r}, {off}, {pn})].all(), "
                f"'Canary corrupt in {pvar}'"
            )
        return "\n".join(lines) + "\n"

    if kind == FailureKind.INPUT_MUTATION:
        arg_vars = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True, compact=compact)
            lines.extend(blk)
            raw_b = _raw_view_expr(f"{v}.contiguous().reshape(-1)", tc.dtype)
            lines.append(f"before_{i} = {raw_b}.clone()")
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        lines.append("")
        lines.append(f"assert {arg_vars[0]}.shape == {case.tensors[0].shape!r}")
        lines.append(f"_ = kernel_fn({args_s}{kw_str})")
        lines.append("if device.type == 'cuda':")
        lines.append("    torch.cuda.synchronize()")
        for i, (v, tc) in enumerate(zip(arg_vars, case.tensors, strict=True)):
            raw_a = _raw_view_expr(f"{v}.contiguous().reshape(-1)", tc.dtype)
            lines.append(f"assert torch.equal({raw_a}, before_{i}), 'Input {v} was mutated'")
        lines.append("print('Immutability check passed (bug did not reproduce)')")
        return "\n".join(lines) + "\n"

    # Default: STRIDE_VIEW / ALIASING / OUTPUT_MISMATCH / NAN_INF_MISMATCH / RUNTIME_EXCEPTION
    arg_vars = []
    ref_vars = []
    for i, tc in enumerate(case.tensors):
        blk, v = _tensor_view_block(i, tc, need_parent=True, compact=compact)
        lines.extend(blk)
        lines.append(f"r{i} = {v}.contiguous().clone()")
        arg_vars.append(v)
        ref_vars.append(f"r{i}")

    args_s = ", ".join(arg_vars)
    refs_s = ", ".join(ref_vars)
    if case.out_mode == "alias_input_0":
        out_shape = _resolve_out_shape(spec, failure)
        lines.append(
            f"expected = kernel_fn({refs_s}, out=torch.empty({out_shape!r}, "
            f"dtype=r0.dtype, device=device){kw_str})"
        )
        lines.append(f"actual = kernel_fn({args_s}, out=x0{kw_str})")
    else:
        lines.append(f"expected = kernel_fn({refs_s}{kw_str})")
        lines.append(f"actual = kernel_fn({args_s}{kw_str})")

    rtol, atol, _ = _resolve_tolerances(spec, case.tensors)
    lines.append("if device.type == 'cuda': torch.cuda.synchronize()")
    lines.extend(_emit_tuple_check_lines(rtol, atol, kind.value))
    lines.append("_check(actual, expected)")
    mutated_indices = [i for i, t_spec in enumerate(spec.inputs) if spec.inplace or t_spec.mutates]
    for i in mutated_indices:
        if i < len(arg_vars):
            lines.append(f"_check({arg_vars[i]}, {ref_vars[i]})")
    return "\n".join(lines) + "\n"


def assert_zero_kernelfuzz_imports(source: str) -> None:
    """Parse ``source`` via AST and assert zero imports of ``kernelfuzz``."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "kernelfuzz" or alias.name.startswith("kernelfuzz."):
                    raise AssertionError(f"Forbidden kernelfuzz import found: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "kernelfuzz" or mod.startswith("kernelfuzz."):
                raise AssertionError(f"Forbidden kernelfuzz import found: from {mod} import ...")


@dataclass(frozen=True)
class SubprocessReproResult:
    """Outcome of running a standalone reproducer in a fresh Python interpreter."""

    returncode: int
    stdout: str
    stderr: str
    line_count: int

    @property
    def is_harness_error(self) -> bool:
        """Return True if stderr indicates a script/codegen bug rather than a kernel violation."""
        return any(err in self.stderr for err in _HARNESS_BUG_ERRORS)

    @property
    def failed_as_expected(self) -> bool:
        """True iff reproducer failed via a real kernel/contract violation (not harness bug)."""
        if self.returncode == 0 or self.is_harness_error:
            return False
        if self.returncode < 0:
            return True
        expected_markers = (
            "AssertionError",
            "RuntimeError",
            "AcceleratorError",
            "CUDA error",
            "cudaError",
            "CUDNN_STATUS",
            "OutOfResources",
        )
        return any(m in self.stderr for m in expected_markers)


def run_reproducer_subprocess(
    source: str,
    *,
    timeout: float = 30.0,
    cwd: Path | None = None,
    pythonpath_entries: tuple[Path, ...] = (),
    extra_env: dict[str, str] | None = None,
) -> SubprocessReproResult:
    """Write ``source`` to a temp file and execute it in a fresh Python subprocess."""
    assert_zero_kernelfuzz_imports(source)
    line_count = len(source.splitlines())

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    paths = [str(p) for p in pythonpath_entries]
    if cwd is not None:
        paths.append(str(cwd))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths)

    with tempfile.TemporaryDirectory(prefix="kernelfuzz_repro_") as tmpdir:
        repro_path = Path(tmpdir) / "repro.py"
        repro_path.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(repro_path)],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_txt = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err_txt = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            timeout_msg = f"TimeoutExpired: reproducer timed out after {timeout:.1f}s"
            combined_err = f"{err_txt}\n{timeout_msg}".strip() if err_txt else timeout_msg
            return SubprocessReproResult(
                returncode=124,
                stdout=out_txt,
                stderr=combined_err,
                line_count=line_count,
            )
    return SubprocessReproResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        line_count=line_count,
    )
