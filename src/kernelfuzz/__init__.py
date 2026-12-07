"""kernelfuzz: self-differential GPU kernel & CUDA-Graph contract fuzzer."""

from __future__ import annotations

from kernelfuzz.audit import AuditEntry, AuditSummary, run_oss_audit
from kernelfuzz.canary import (
    CanaryBuffer,
    CanaryViolation,
    fill_canary_pattern,
    make_canary_buffer,
    make_empty_canary_output,
)
from kernelfuzz.codegen import (
    SubprocessReproResult,
    assert_zero_kernelfuzz_imports,
    emit_standalone_reproducer,
    run_reproducer_subprocess,
)
from kernelfuzz.generator import generate_fuzz_case, materialize_case
from kernelfuzz.graph import (
    GraphCheckResult,
    current_graph_session,
    is_graph_capturing,
    register_ephemeral_workspace,
    run_graph_contract,
)
from kernelfuzz.oracle import ComparisonResult, compare_outputs, compare_tensors
from kernelfuzz.runner import assert_kernel_contracts, evaluate_case, fuzz_kernel
from kernelfuzz.shrinker import ShrinkResult, shrink_failure
from kernelfuzz.spec import (
    ContractKind,
    DimSpec,
    FailureKind,
    FailureRecord,
    FuzzCase,
    FuzzConfig,
    FuzzReport,
    KernelSpec,
    LayoutKind,
    TensorCase,
    TensorSpec,
    ValueDist,
)
from kernelfuzz.sync_trap import HiddenSyncError, SyncTrap, suspend_sync_trap

__all__ = [
    "__version__",
    "AuditEntry",
    "AuditSummary",
    "CanaryBuffer",
    "CanaryViolation",
    "ComparisonResult",
    "ContractKind",
    "DimSpec",
    "FailureKind",
    "FailureRecord",
    "FuzzCase",
    "FuzzConfig",
    "FuzzReport",
    "GraphCheckResult",
    "HiddenSyncError",
    "KernelSpec",
    "LayoutKind",
    "ShrinkResult",
    "SubprocessReproResult",
    "SyncTrap",
    "TensorCase",
    "TensorSpec",
    "ValueDist",
    "assert_kernel_contracts",
    "assert_zero_kernelfuzz_imports",
    "compare_outputs",
    "compare_tensors",
    "current_graph_session",
    "emit_standalone_reproducer",
    "evaluate_case",
    "fill_canary_pattern",
    "fuzz_kernel",
    "generate_fuzz_case",
    "is_graph_capturing",
    "make_canary_buffer",
    "make_empty_canary_output",
    "materialize_case",
    "register_ephemeral_workspace",
    "run_graph_contract",
    "run_oss_audit",
    "run_reproducer_subprocess",
    "shrink_failure",
    "suspend_sync_trap",
]

__version__ = "0.1.0"
