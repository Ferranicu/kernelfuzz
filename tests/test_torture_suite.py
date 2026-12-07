"""Torture suite proving 100% kill rate across 15 realistic seeded kernel bugs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from kernelfuzz import (
    ContractKind,
    DimSpec,
    FailureKind,
    FuzzConfig,
    KernelSpec,
    TensorSpec,
    fuzz_kernel,
)
from tests.mutants import cpu_mutants as M


@dataclass(frozen=True)
class MutantCase:
    name: str
    fn: Callable[..., Any]
    spec: KernelSpec
    expected_kinds: tuple[FailureKind, ...]
    contracts: tuple[ContractKind, ...] | None = None


TORTURE_MUTANTS: tuple[MutantCase, ...] = (
    MutantCase(
        name="01_contiguous_row_stride",
        fn=M.mutant_contiguous_row_stride,
        spec=KernelSpec(
            name="mutant_contiguous_row_stride",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32, torch.float16)),),
            dim_specs={"M": DimSpec("M", 2, 33), "N": DimSpec("N", 2, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_contiguous_row_stride",
        ),
        expected_kinds=(FailureKind.OUTPUT_MISMATCH, FailureKind.NAN_INF_MISMATCH),
    ),
    MutantCase(
        name="02_ignore_storage_offset",
        fn=M.mutant_ignore_storage_offset,
        spec=KernelSpec(
            name="mutant_ignore_storage_offset",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_ignore_storage_offset",
        ),
        expected_kinds=(FailureKind.NAN_INF_MISMATCH, FailureKind.OUTPUT_MISMATCH),
    ),
    MutantCase(
        name="03_ignore_last_dim_stride",
        fn=M.mutant_ignore_last_dim_stride,
        spec=KernelSpec(
            name="mutant_ignore_last_dim_stride",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 2, 33), "N": DimSpec("N", 2, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_ignore_last_dim_stride",
        ),
        expected_kinds=(FailureKind.NAN_INF_MISMATCH, FailureKind.OUTPUT_MISMATCH),
    ),
    MutantCase(
        name="04_ignore_broadcast_stride",
        fn=M.mutant_ignore_broadcast_stride,
        spec=KernelSpec(
            name="mutant_ignore_broadcast_stride",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,), allow_broadcast=True),),
            dim_specs={"M": DimSpec("M", 2, 33), "N": DimSpec("N", 2, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_ignore_broadcast_stride",
        ),
        expected_kinds=(FailureKind.NAN_INF_MISMATCH, FailureKind.OUTPUT_MISMATCH),
    ),
    MutantCase(
        name="05_out_of_slice_tail_write",
        fn=M.mutant_out_of_slice_tail_write,
        spec=KernelSpec(
            name="mutant_out_of_slice_tail_write",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_out_of_slice_tail_write",
        ),
        expected_kinds=(FailureKind.CANARY_CORRUPTION,),
    ),
    MutantCase(
        name="06_out_of_slice_head_write",
        fn=M.mutant_out_of_slice_head_write,
        spec=KernelSpec(
            name="mutant_out_of_slice_head_write",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,), mutates=True),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            inplace=True,
            target_import="tests.mutants.cpu_mutants:mutant_out_of_slice_head_write",
        ),
        expected_kinds=(FailureKind.CANARY_CORRUPTION,),
    ),
    MutantCase(
        name="07_inter_row_gap_write",
        fn=M.mutant_inter_row_gap_write,
        spec=KernelSpec(
            name="mutant_inter_row_gap_write",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 2, 33), "N": DimSpec("N", 2, 33)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_inter_row_gap_write",
        ),
        expected_kinds=(FailureKind.CANARY_CORRUPTION,),
    ),
    MutantCase(
        name="08_zero_length_oob_write",
        fn=M.mutant_zero_length_oob_write,
        spec=KernelSpec(
            name="mutant_zero_length_oob_write",
            inputs=(
                TensorSpec(
                    "x", ("M", "N"), dtypes=(torch.float32,), mutates=True, allow_zero_length=True
                ),
            ),
            dim_specs={"M": DimSpec("M", 0, 17, allow_zero=True), "N": DimSpec("N", 1, 17)},
            inplace=True,
            target_import="tests.mutants.cpu_mutants:mutant_zero_length_oob_write",
        ),
        expected_kinds=(FailureKind.CANARY_CORRUPTION,),
    ),
    MutantCase(
        name="09_silent_input_mutation",
        fn=M.mutant_silent_input_mutation,
        spec=KernelSpec(
            name="mutant_silent_input_mutation",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_silent_input_mutation",
        ),
        expected_kinds=(FailureKind.INPUT_MUTATION,),
    ),
    MutantCase(
        name="10_aliasing_out_corruption",
        fn=M.mutant_aliasing_out_corruption,
        spec=KernelSpec(
            name="mutant_aliasing_out_corruption",
            inputs=(
                TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),
                TensorSpec("y", ("M", "N"), dtypes=(torch.float32,)),
            ),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            supports_out=True,
            target_import="tests.mutants.cpu_mutants:mutant_aliasing_out_corruption",
        ),
        expected_kinds=(FailureKind.ALIASING_CORRUPTION,),
    ),
    MutantCase(
        name="11_aliasing_input_pair_corruption",
        fn=M.mutant_aliasing_input_pair_corruption,
        spec=KernelSpec(
            name="mutant_aliasing_input_pair_corruption",
            inputs=(
                TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),
                TensorSpec("y", ("M", "N"), dtypes=(torch.float32,)),
            ),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_aliasing_input_pair_corruption",
        ),
        expected_kinds=(FailureKind.ALIASING_CORRUPTION,),
    ),
    MutantCase(
        name="12_fp16_overflow_accumulator",
        fn=M.mutant_fp16_overflow_accumulator,
        spec=KernelSpec(
            name="mutant_fp16_overflow_accumulator",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float16, torch.float32)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 2, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_fp16_overflow_accumulator",
        ),
        expected_kinds=(FailureKind.PRECISION_DIVERGENCE,),
    ),
    MutantCase(
        name="13_graph_stale_pointer",
        fn=M.mutant_graph_stale_pointer,
        spec=KernelSpec(
            name="mutant_graph_stale_pointer",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_graph_stale_pointer",
        ),
        expected_kinds=(FailureKind.GRAPH_STALE_POINTER,),
    ),
    MutantCase(
        name="14_graph_cached_capture_output",
        fn=M.mutant_graph_cached_capture_output,
        spec=KernelSpec(
            name="mutant_graph_cached_capture_output",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_graph_cached_capture_output",
        ),
        expected_kinds=(FailureKind.GRAPH_REPLAY_MISMATCH,),
    ),
    MutantCase(
        name="15_hidden_host_sync",
        fn=M.mutant_hidden_host_sync,
        spec=KernelSpec(
            name="mutant_hidden_host_sync",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
            dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 33)},
            target_import="tests.mutants.cpu_mutants:mutant_hidden_host_sync",
        ),
        expected_kinds=(FailureKind.HIDDEN_HOST_SYNC,),
    ),
)


@pytest.mark.parametrize("mutant", TORTURE_MUTANTS, ids=lambda m: m.name)
def test_torture_suite_100_percent_kill_rate(mutant: MutantCase) -> None:
    cfg = FuzzConfig(
        trials=35,
        seed=42,
        device="cpu",
        contracts=mutant.contracts if mutant.contracts is not None else FuzzConfig().contracts,
        shrink=True,
        max_shrink_steps=80,
    )
    report = fuzz_kernel(mutant.fn, mutant.spec, config=cfg)
    assert not report.passed, f"Mutant `{mutant.name}` escaped fuzzing (FALSE PASS)!"
    assert report.shrunk_failure is not None
    assert report.shrunk_failure.kind in mutant.expected_kinds, (
        f"Mutant `{mutant.name}` failed with unexpected kind {report.shrunk_failure.kind} "
        f"(expected one of {mutant.expected_kinds}): {report.shrunk_failure.message}"
    )
    assert report.reproducer_code is not None
