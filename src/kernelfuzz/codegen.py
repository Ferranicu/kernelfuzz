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

from kernelfuzz.canary import _compute_layout_geometry
from kernelfuzz.spec import (
    FailureKind,
    FailureRecord,
    KernelSpec,
    LayoutKind,
    TensorCase,
    ValueDist,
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
        return f"from {mod} import {attr} as kernel_fn"
    return f"import {target_import} as kernel_fn"


def _dist_expr(tc: TensorCase, var: str) -> list[str]:
    """Emit concise pure-PyTorch lines producing logical tensor ``var``."""
    dt = f"torch.{tc.dtype}"
    dev = repr(tc.device if hasattr(tc, "device") else "cpu")
    _ = dev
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
            lo, hi = int(tc.value_range[0]), max(int(tc.value_range[1]), int(tc.value_range[0]) + 1)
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
        expr = f"(torch.randn({shape_s}, generator=g) * 0.01 + {mag!r})"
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
    if dtype_name == "bool":
        return f"{parent_var}.fill_(True)"
    return f"{parent_var}.fill_(0x5A)"


def _raw_view_expr(var: str, dtype_name: str) -> str:
    if dtype_name in ("float32", "int32"):
        return f"{var}.view(torch.int32)"
    if dtype_name in ("float16", "bfloat16", "int16"):
        return f"{var}.view(torch.int16)"
    if dtype_name in ("float64", "int64"):
        return f"{var}.view(torch.int64)"
    return f"{var}.view(torch.uint8)"


def _format_kwargs(extra_kwargs: tuple[tuple[str, Any], ...]) -> str:
    if not extra_kwargs:
        return ""
    parts = [f"{k}={v!r}" for k, v in extra_kwargs]
    return ", " + ", ".join(parts)


def _tensor_view_block(
    idx: int,
    tc: TensorCase,
    *,
    need_parent: bool,
) -> tuple[list[str], str]:
    """Build lines creating view ``x{idx}`` (and optional ``p{idx}``/``snap{idx}``)."""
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
    lines.append(f"{pvar} = torch.empty({parent_numel}, dtype=torch.{tc.dtype}, device=device)")
    lines.append(_canary_fill_line(pvar, tc.dtype))
    lines.append(f"{var} = torch.as_strided({pvar}, {tc.shape!r}, {strides!r}, {storage_offset})")
    if tc.numel > 0:
        if tc.layout == LayoutKind.BROADCAST_ZERO_STRIDE and any(s == 0 for s in strides):
            sl = ", ".join("0" if s == 0 else ":" for s in strides)
            lines.append(f"{var}[{sl}].copy_(d{idx}[{sl}])")
        else:
            lines.append(f"{var}.copy_(d{idx})")
    return lines, var


def emit_standalone_reproducer(
    spec: KernelSpec,
    failure: FailureRecord,
    *,
    fn: Callable[..., Any] | None = None,
) -> str:
    """Emit a self-contained 20-40 line Python reproducer with zero kernelfuzz imports."""
    case = failure.case
    target_import = resolve_target_import(fn, spec)
    kw_str = _format_kwargs(case.extra_kwargs)
    kind = failure.kind

    lines: list[str] = [
        f'"""Standalone reproducer for {spec.name} ({kind.value}, seed={case.seed})."""',
        "import gc",
        "import torch",
        _import_line(target_import),
        "",
        f"device = torch.device({case.device!r})",
    ]

    if kind == FailureKind.HIDDEN_HOST_SYNC:
        arg_vars: list[str] = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=False)
            lines.extend(blk)
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        lines.extend(
            [
                "def _trap(op):",
                "    def _raise(*_a, **_k):",
                '        raise RuntimeError(f"Hidden host sync via {op}")',
                "    return _raise",
                "",
                "sync_attrs = ('item', 'tolist', 'numpy', '__bool__', 'cpu')",
                "orig = {k: getattr(torch.Tensor, k) for k in sync_attrs}",
                "if device.type == 'cuda':",
                "    torch.cuda.set_sync_debug_mode('error')",
                "for k in sync_attrs:",
                "    setattr(torch.Tensor, k, _trap(k))",
                "try:",
                f"    kernel_fn({args_s}{kw_str})",
                "finally:",
                "    for k, fn_orig in orig.items():",
                "        setattr(torch.Tensor, k, fn_orig)",
                "    if device.type == 'cuda':",
                "        torch.cuda.set_sync_debug_mode(0)",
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
            blk, v = _tensor_view_block(i, tc, need_parent=False)
            lines.extend(blk)
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        if case.device.startswith("cuda"):
            lines.extend(
                [
                    f"in1 = ({args_s},)" if len(arg_vars) == 1 else f"in1 = ({args_s})",
                    "g2 = torch.Generator().manual_seed(0x5F3759DF)",
                    "in2 = tuple((t * -0.5 + (torch.randn(t.shape, generator=g2) * 0.75 + 1.25)"
                    ".to(device=device, dtype=t.dtype)).to(t.dtype) if t.numel() else t.clone() "
                    "for t in in1)",
                    "e1_in, e2_in = tuple(t.clone() for t in in1), tuple(t.clone() for t in in2)",
                    f"eager1 = kernel_fn(*e1_in{kw_str}).clone()",
                    f"eager2 = kernel_fn(*e2_in{kw_str}).clone()",
                    "static = tuple(t.clone() for t in in1)",
                    "graph = torch.cuda.CUDAGraph()",
                    "with torch.cuda.graph(graph):",
                    f"    sout = kernel_fn(*static{kw_str})",
                    "gc.collect()",
                    "torch.cuda.empty_cache()",
                    "poison = [torch.full((65536,), float('nan'), device=device) for _ in (0, 1)]",
                    "for s, src in zip(static, in1): s.copy_(src)",
                    "graph.replay()",
                    "r1 = sout.clone()",
                    "for s, src in zip(static, in2): s.copy_(src)",
                    "graph.replay()",
                    "torch.cuda.synchronize()",
                    "r2 = sout.clone()",
                    "assert torch.isfinite(r1).equal(torch.isfinite(eager1)), 'Replay 1 finite'",
                    "assert torch.allclose(r1, eager1, rtol=2e-2, atol=2e-2), 'Replay 1 mismatch'",
                    "assert torch.isfinite(r2).equal(torch.isfinite(eager2)), 'Replay 2 finite'",
                    "assert torch.allclose(r2, eager2, rtol=2e-2, atol=2e-2), 'Replay 2 mismatch'",
                ]
            )
        else:
            lines.extend(
                [
                    f"in1 = ({args_s},)" if len(arg_vars) == 1 else f"in1 = ({args_s})",
                    "g2 = torch.Generator().manual_seed(0x5F3759DF)",
                    "in2 = tuple((t * -0.5 + (torch.randn(t.shape, generator=g2) * 0.75 + 1.25)"
                    ".to(device=device, dtype=t.dtype)).to(t.dtype) if t.numel() else t.clone() "
                    "for t in in1)",
                    "e1_in, e2_in = tuple(t.clone() for t in in1), tuple(t.clone() for t in in2)",
                    f"eager1 = kernel_fn(*e1_in{kw_str}).clone()",
                    f"eager2 = kernel_fn(*e2_in{kw_str}).clone()",
                    "static = tuple(t.clone() for t in in1)",
                    f"_ = kernel_fn(*static{kw_str})",
                    "gc.collect()",
                    "poison = [torch.full((65536,), float('nan'), device=device) for _ in (0, 1)]",
                    "for s, src in zip(static, in1): s.copy_(src)",
                    f"r1 = kernel_fn(*static{kw_str}).clone()",
                    "for s, src in zip(static, in2): s.copy_(src)",
                    f"r2 = kernel_fn(*static{kw_str}).clone()",
                    "assert torch.isfinite(r1).equal(torch.isfinite(eager1)), 'Replay 1 finite'",
                    "assert torch.allclose(r1, eager1, rtol=2e-2, atol=2e-2), 'Replay 1 mismatch'",
                    "assert torch.isfinite(r2).equal(torch.isfinite(eager2)), 'Replay 2 finite'",
                    "assert torch.allclose(r2, eager2, rtol=2e-2, atol=2e-2), 'Replay 2 mismatch'",
                ]
            )
        return "\n".join(lines) + "\n"

    if kind == FailureKind.PRECISION_DIVERGENCE:
        arg_vars = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=False)
            lines.extend(blk)
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        fp32_args = ", ".join(f"{v}.float() if {v}.is_floating_point() else {v}" for v in arg_vars)
        lines.extend(
            [
                "",
                f"actual = kernel_fn({args_s}{kw_str})",
                f"expected = kernel_fn({fp32_args}{kw_str}).to(actual.dtype)",
                "if device.type == 'cuda':",
                "    torch.cuda.synchronize()",
                "assert actual.shape == expected.shape, 'Shape mismatch'",
                "assert torch.isnan(actual).equal(torch.isnan(expected)), 'NaN mismatch vs fp32'",
                "assert torch.isinf(actual).equal(torch.isinf(expected)), 'Inf mismatch vs fp32'",
                "mask = torch.isfinite(actual) & torch.isfinite(expected)",
                "assert torch.allclose(",
                "    actual[mask], expected[mask], rtol=5e-2, atol=5e-2",
                "), 'Precision divergence vs fp32'",
                "print('Precision check passed (bug did not reproduce)')",
            ]
        )
        return "\n".join(lines) + "\n"

    if kind == FailureKind.CANARY_CORRUPTION:
        arg_vars = []
        check_targets: list[tuple[str, str, tuple[int, ...], tuple[int, ...], int, int]] = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True)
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
            out_layout = (
                LayoutKind.STRIDED_GAP
                if (case.out_row_pad > 0 and len(t0.shape) >= 2)
                else LayoutKind.SLICE_OFFSET
            )
            o_strides, o_off, o_pnumel = _compute_layout_geometry(
                t0.shape,
                out_layout,
                offset=0,
                row_pad=case.out_row_pad,
                step=1,
                head_canary=case.out_head_canary,
                tail_canary=case.out_tail_canary,
                transpose_dims=None,
                broadcast_dims=(),
            )
            lines.append(f"p_out = torch.empty({o_pnumel}, dtype=torch.{t0.dtype}, device=device)")
            lines.append(_canary_fill_line("p_out", t0.dtype))
            lines.append(f"out_v = torch.as_strided(p_out, {t0.shape!r}, {o_strides!r}, {o_off})")
            if t0.numel > 0:
                lines.append("out_v.zero_()")
            lines.append(f"snap_p_out = {_raw_view_expr('p_out', t0.dtype)}.clone()")
            check_targets.append(("p_out", t0.dtype, t0.shape, o_strides, o_off, o_pnumel))
            out_arg = ", out=out_v"

        args_s = ", ".join(arg_vars)
        lines.append(f"kernel_fn({args_s}{out_arg}{kw_str})")
        lines.append("if device.type == 'cuda':")
        lines.append("    torch.cuda.synchronize()")
        lines.extend(
            [
                "def _canary_mask(shape, strides, offset, n):",
                "    m = torch.ones(n, dtype=torch.bool, device=device)",
                "    if not any(d == 0 for d in shape):",
                "        idx = torch.tensor([offset], dtype=torch.int64, device=device)",
                "        for d, st in zip(shape, strides):",
                "            if st:",
                "                idx = (idx.unsqueeze(-1) + torch.arange(d, device=device) * st)",
                "                idx = idx.reshape(-1)",
                "        m[idx] = False",
                "    return m",
            ]
        )
        for pvar, dt_name, sh, st, off, pn in check_targets:
            raw_cur = _raw_view_expr(pvar, dt_name)
            lines.append(f"mask_{pvar} = _canary_mask({sh!r}, {st!r}, {off}, {pn})")
            lines.append(
                f"assert ({raw_cur} == snap_{pvar})[mask_{pvar}].all(), 'Canary corrupt in {pvar}'"
            )
        return "\n".join(lines) + "\n"

    if kind == FailureKind.INPUT_MUTATION:
        arg_vars = []
        for i, tc in enumerate(case.tensors):
            blk, v = _tensor_view_block(i, tc, need_parent=True)
            lines.extend(blk)
            lines.append(f"before_{i} = {v}.contiguous().clone()")
            arg_vars.append(v)
        args_s = ", ".join(arg_vars)
        lines.append("")
        lines.append(f"assert {arg_vars[0]}.shape == {case.tensors[0].shape!r}")
        lines.append(f"_ = kernel_fn({args_s}{kw_str})")
        lines.append("if device.type == 'cuda':")
        lines.append("    torch.cuda.synchronize()")
        for i, v in enumerate(arg_vars):
            lines.append(
                f"assert torch.equal({v}.contiguous(), before_{i}), 'Input {v} was mutated'"
            )
        lines.append("print('Immutability check passed (bug did not reproduce)')")
        return "\n".join(lines) + "\n"

    # Default: STRIDE_VIEW / ALIASING / OUTPUT_MISMATCH / NAN_INF_MISMATCH / RUNTIME_EXCEPTION
    arg_vars = []
    ref_vars = []
    for i, tc in enumerate(case.tensors):
        blk, v = _tensor_view_block(i, tc, need_parent=True)
        lines.extend(blk)
        lines.append(f"r{i} = {v}.contiguous().clone()")
        arg_vars.append(v)
        ref_vars.append(f"r{i}")

    args_s = ", ".join(arg_vars)
    refs_s = ", ".join(ref_vars)
    if case.out_mode == "alias_input_0":
        lines.append(f"expected = kernel_fn({refs_s}, out=torch.empty_like(r0){kw_str})")
        lines.append(f"actual = kernel_fn({args_s}, out=x0{kw_str})")
    else:
        lines.append(f"expected = kernel_fn({refs_s}{kw_str})")
        lines.append(f"actual = kernel_fn({args_s}{kw_str})")

    lines.extend(
        [
            "if device.type == 'cuda':",
            "    torch.cuda.synchronize()",
            "assert actual.shape == expected.shape, 'Shape mismatch'",
            "assert actual.dtype == expected.dtype, 'Dtype mismatch'",
            "if actual.is_floating_point():",
            "    assert torch.isnan(actual).equal(torch.isnan(expected)), 'NaN mask mismatch'",
            "    assert torch.isinf(actual).equal(torch.isinf(expected)), 'Inf mask mismatch'",
            "    m = torch.isfinite(actual) & torch.isfinite(expected)",
            "    assert torch.allclose(",
            "        actual[m].float(), expected[m].float(), rtol=3e-2, atol=3e-2",
            "    ), 'Output mismatch'",
            "else:",
            "    assert torch.equal(actual.contiguous(), expected.contiguous()), 'Exact mismatch'",
        ]
    )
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
    def failed_as_expected(self) -> bool:
        return self.returncode != 0


def run_reproducer_subprocess(
    source: str,
    *,
    timeout: float = 30.0,
    cwd: Path | None = None,
    pythonpath_entries: tuple[Path, ...] = (),
) -> SubprocessReproResult:
    """Write ``source`` to a temp file and execute it in a fresh Python subprocess."""
    assert_zero_kernelfuzz_imports(source)
    line_count = len([ln for ln in source.splitlines()])

    env = os.environ.copy()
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
        proc = subprocess.run(
            [sys.executable, str(repro_path)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    return SubprocessReproResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        line_count=line_count,
    )
