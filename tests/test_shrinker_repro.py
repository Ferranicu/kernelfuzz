"""Automated proof that shrunk standalone reproducers:
1. Have strictly fewer elements than the initial failing input,
2. Contain ZERO ``kernelfuzz`` imports (checked via Python AST),
3. Are compact (20-40 lines), and
4. Reproduce the exact failure deterministically in fresh Python subprocesses.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from kernelfuzz import (
    ContractKind,
    DimSpec,
    FuzzConfig,
    KernelSpec,
    TensorSpec,
    assert_zero_kernelfuzz_imports,
    fuzz_kernel,
    run_reproducer_subprocess,
)
from tests.mutants import cpu_mutants as M

REPO_ROOT = Path(__file__).resolve().parent.parent


SHRINK_REPRO_TARGETS: tuple[tuple[str, Callable[..., Any], KernelSpec, ContractKind, str], ...] = (
    (
        "stride_row_misread",
        M.mutant_contiguous_row_stride,
        KernelSpec(
            name="mutant_contiguous_row_stride",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_contiguous_row_stride",
        ),
        ContractKind.STRIDE_VIEW,
        "mismatch",
    ),
    (
        "canary_tail_write",
        M.mutant_out_of_slice_tail_write,
        KernelSpec(
            name="mutant_out_of_slice_tail_write",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_out_of_slice_tail_write",
        ),
        ContractKind.CANARY_WRITE,
        "Canary corrupt",
    ),
    (
        "canary_inter_row_gap",
        M.mutant_inter_row_gap_write,
        KernelSpec(
            name="mutant_inter_row_gap_write",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 2, 65), "N": DimSpec("N", 2, 65)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_inter_row_gap_write",
        ),
        ContractKind.CANARY_WRITE,
        "Canary corrupt",
    ),
    (
        "silent_input_mutation",
        M.mutant_silent_input_mutation,
        KernelSpec(
            name="mutant_silent_input_mutation",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_silent_input_mutation",
        ),
        ContractKind.INPUT_IMMUTABILITY,
        "was mutated",
    ),
    (
        "aliasing_out_corruption",
        M.mutant_aliasing_out_corruption,
        KernelSpec(
            name="mutant_aliasing_out_corruption",
            inputs=(
                TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),
                TensorSpec("y", ("M", "N"), dtypes=(torch.float32,)),
            ),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_aliasing_out_corruption",
        ),
        ContractKind.ALIASING,
        "Output mismatch",
    ),
    (
        "fp16_precision_overflow",
        M.mutant_fp16_overflow_accumulator,
        KernelSpec(
            name="mutant_fp16_overflow_accumulator",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float16,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 2, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_fp16_overflow_accumulator",
        ),
        ContractKind.PRECISION_STABILITY,
        "vs fp32",
    ),
    (
        "graph_stale_pointer",
        M.mutant_graph_stale_pointer,
        KernelSpec(
            name="mutant_graph_stale_pointer",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_graph_stale_pointer",
        ),
        ContractKind.CUDA_GRAPH,
        "Replay 1",
    ),
    (
        "graph_cached_capture_output",
        M.mutant_graph_cached_capture_output,
        KernelSpec(
            name="mutant_graph_cached_capture_output",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_graph_cached_capture_output",
        ),
        ContractKind.CUDA_GRAPH,
        "Replay 2",
    ),
    (
        "hidden_host_sync",
        M.mutant_hidden_host_sync,
        KernelSpec(
            name="mutant_hidden_host_sync",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 1, 65)},
            target_import="tests.mutants.cpu_mutants:mutant_hidden_host_sync",
        ),
        ContractKind.SYNC_TRAP,
        "Hidden host sync",
    ),
)


@pytest.mark.parametrize(
    "label,fn,spec,contract,expected_err",
    SHRINK_REPRO_TARGETS,
    ids=[t[0] for t in SHRINK_REPRO_TARGETS],
)
def test_shrunk_standalone_reproducer_ast_and_subprocess(
    label: str,
    fn: Callable[..., Any],
    spec: KernelSpec,
    contract: ContractKind,
    expected_err: str,
) -> None:
    # Use a seed where the initial failing tensor has plenty of elements so shrinking
    # demonstrates a strict element count reduction.
    cfg = FuzzConfig(
        trials=25,
        seed=17,
        device="cpu",
        contracts=(contract,),
        shrink=True,
        max_shrink_steps=120,
    )
    report = fuzz_kernel(fn, spec, config=cfg)
    assert not report.passed, f"{label}: expected failure"
    assert report.initial_elements is not None
    assert report.shrunk_elements is not None
    assert report.shrunk_elements < report.initial_elements, (
        f"{label}: expected strictly fewer elements after shrinking "
        f"(initial={report.initial_elements}, shrunk={report.shrunk_elements})"
    )

    repro = report.reproducer_code
    assert repro is not None

    # 1. AST check: ZERO kernelfuzz imports!
    assert_zero_kernelfuzz_imports(repro)

    # 2. Compactness check: strictly 20-40 lines!
    line_count = len(repro.splitlines())
    assert 20 <= line_count <= 40, (
        f"{label}: expected 20-40 line standalone reproducer, got {line_count} lines:\n{repro}"
    )

    # 3. Execute twice in completely fresh Python subprocesses to prove deterministic failure!
    res1 = run_reproducer_subprocess(repro, cwd=REPO_ROOT)
    res2 = run_reproducer_subprocess(repro, cwd=REPO_ROOT)
    assert res1.failed_as_expected, (
        f"{label}: standalone reproducer did not fail in fresh subprocess!\n"
        f"stdout={res1.stdout}\nstderr={res1.stderr}\ncode:\n{repro}"
    )
    assert res2.failed_as_expected, f"{label}: second subprocess run did not reproduce failure!"
    assert expected_err in res1.stderr and expected_err in res2.stderr, (
        f"{label}: expected {expected_err!r} in subprocess stderr:\n{res1.stderr}"
    )
