"""Regression tests encoding every finding from the adversarial verifier audit."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from kernelfuzz import (
    ContractKind,
    DimSpec,
    FailureKind,
    FuzzConfig,
    KernelSpec,
    LayoutKind,
    TensorSpec,
    ValueDist,
    assert_zero_kernelfuzz_imports,
    fuzz_kernel,
    make_canary_buffer,
    run_reproducer_subprocess,
)
from kernelfuzz.codegen import SubprocessReproResult
from kernelfuzz.generator import generate_logical_tensor
from kernelfuzz.graph import _check_cuda_graph_gpu
from kernelfuzz.runner import _build_deterministic_schedule
from kernelfuzz.shrinker import _valid_dim_value
from kernelfuzz.spec import TensorCase
from kernelfuzz.sync_trap import HiddenSyncError, SyncTrap

REPO_ROOT = Path(__file__).resolve().parent.parent


# Importable helper targets for subprocess reproducer tests.
def _tuple_second_bad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    good = x * 2.0
    if not x.is_contiguous() and x.numel() > 0:
        return good, x * 2.0 + 5.0
    return good, x * 2.0


def _subtle_fp32_stride_bug(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous() and x.numel() > 0:
        return x + 0.01  # 100x above fp32 rtol=1e-4, but below old hardcoded 3e-2!
    return x.clone()


def _posinf_vs_neginf_bug(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    out = x.clone()
    out.reshape(-1)[0] = float("-inf") if not x.is_contiguous() else float("inf")
    return out


def _kwargs_factory_bug(x: torch.Tensor, *, scale_dim: int) -> torch.Tensor:
    if not x.is_contiguous() and x.numel() > 0:
        return x * float(scale_dim) + 10.0
    return x * float(scale_dim)


def _out_shape_fn_oob_bug(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    res = x.sum(dim=-1)
    if out is None:
        return res
    out.copy_(res)
    if out.numel() > 0:
        storage = out.untyped_storage()
        flat = torch.empty(0, dtype=out.dtype, device=out.device).set_(
            storage, 0, (storage.nbytes() // out.element_size(),), (1,)
        )
        end = int(out.storage_offset()) + out.numel()
        if end < flat.numel():
            flat[end] = 0.0
    return out


def test_cuda_graph_enters_graph_context_before_sync_trap() -> None:
    """Prevent regression of CUDA Graph capture calling torch.cuda.synchronize inside SyncTrap."""
    import ast
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(_check_cuda_graph_gpu)))
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.With) and len(node.items) >= 2:
            first = ast.unparse(node.items[0].context_expr)
            second = ast.unparse(node.items[1].context_expr)
            if "torch.cuda.graph" in first and "SyncTrap" in second:
                found = True
                break
    assert found, "torch.cuda.graph(...) must be entered BEFORE SyncTrap(...)"


def test_bool_canary_catches_both_true_and_false_oob_writes() -> None:
    logical = torch.tensor([True, False, True], dtype=torch.bool)
    buf = make_canary_buffer(logical, LayoutKind.SLICE_OFFSET, head_canary=4, tail_canary=4)
    assert buf.check_canaries() is None

    # Writing True into head canary MUST be caught!
    buf.parent[0] = True
    v_true = buf.check_canaries()
    assert v_true is not None and v_true.region == "head"

    buf2 = make_canary_buffer(logical, LayoutKind.SLICE_OFFSET, head_canary=4, tail_canary=4)
    buf2.parent[0] = False
    v_false = buf2.check_canaries()
    assert v_false is not None and v_false.region == "head"


def test_sync_trap_catches_extended_host_sync_primitives() -> None:
    x = torch.tensor([1.0])
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = x.nonzero()
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = torch.nonzero(x)
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = x.to("cpu")
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = x.to(torch.device("cpu"))
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = int(x)
    with pytest.raises(HiddenSyncError), SyncTrap("cpu"):
        _ = float(x)
    with SyncTrap("cpu"):
        assert torch.cuda.Stream.synchronize.__name__ == "wrapped_stream_sync"
        assert torch.cuda.Event.synchronize.__name__ == "wrapped_event_sync"


def test_small_trial_budget_never_starves_contracts() -> None:
    spec = KernelSpec(
        name="binary_op",
        inputs=(TensorSpec("x", ("M", "N")), TensorSpec("y", ("M", "N"))),
        supports_out=True,
    )
    cfg = FuzzConfig(trials=7, seed=0)
    schedule = _build_deterministic_schedule(spec, cfg)
    seen = {c.contract for c in schedule}
    assert seen == set(cfg.contracts)


def test_second_input_broadcast_bug_is_caught() -> None:
    def second_input_broadcast_bug(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if any(int(s) == 0 for s in y.stride()):
            return x + y + 10.0
        return x + y

    spec = KernelSpec(
        name="second_input_broadcast_bug",
        inputs=(
            TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),
            TensorSpec("y", ("M", "N"), dtypes=(torch.float32,), allow_broadcast=True),
        ),
        dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
    )
    rep = fuzz_kernel(
        second_input_broadcast_bug,
        spec,
        config=FuzzConfig(trials=15, seed=0, contracts=(ContractKind.STRIDE_VIEW,)),
    )
    assert not rep.passed


def test_sync_trap_preserves_adversarial_views() -> None:
    def offset_only_sync(x: torch.Tensor) -> torch.Tensor:
        if int(x.storage_offset()) > 0 and x.numel() > 0:
            _ = x.sum().item()
        return x * 2.0

    spec = KernelSpec(
        name="offset_only_sync",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
        dim_specs={"M": DimSpec("M", 1, 9), "N": DimSpec("N", 1, 9)},
    )
    rep = fuzz_kernel(
        offset_only_sync,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(ContractKind.SYNC_TRAP,)),
    )
    assert not rep.passed
    assert rep.shrunk_failure is not None
    assert rep.shrunk_failure.kind == FailureKind.HIDDEN_HOST_SYNC


def test_per_input_immutability_and_mutates_comparison() -> None:
    def mutates_readonly_b(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a.mul_(2.0)
        if b.numel() > 0:
            b.reshape(-1)[0] = b.reshape(-1)[0] + 1.0
        return a + b

    spec = KernelSpec(
        name="mutates_readonly_b",
        inputs=(
            TensorSpec("a", ("M", "N"), dtypes=(torch.float32,), mutates=True),
            TensorSpec("b", ("M", "N"), dtypes=(torch.float32,), mutates=False),
        ),
        dim_specs={"M": DimSpec("M", 1, 9), "N": DimSpec("N", 1, 9)},
    )
    rep = fuzz_kernel(
        mutates_readonly_b,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(ContractKind.INPUT_IMMUTABILITY,)),
    )
    assert not rep.passed
    assert rep.shrunk_failure is not None
    assert rep.shrunk_failure.kind == FailureKind.INPUT_MUTATION

    def bad_inplace_mutates_a(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        out = a + b
        if not a.is_contiguous() and a.numel() > 0:
            a.fill_(999.0)
        else:
            a.mul_(2.0)
        return out

    rep2 = fuzz_kernel(
        bad_inplace_mutates_a,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(ContractKind.STRIDE_VIEW,)),
    )
    assert not rep2.passed


def test_uncaught_exceptions_return_failure_records() -> None:
    def raises_value_error(x: torch.Tensor) -> torch.Tensor:
        _ = x
        raise ValueError("bad input")

    spec = KernelSpec(name="raises_val", inputs=(TensorSpec("x", ("M", "N")),))
    rep = fuzz_kernel(
        raises_value_error,
        spec,
        config=FuzzConfig(trials=3, seed=0, contracts=(ContractKind.SYNC_TRAP,), shrink=False),
    )
    assert not rep.passed
    assert rep.failures[0].kind == FailureKind.RUNTIME_EXCEPTION

    def mismatch_tuple_len(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if x.dtype == torch.float32:
            return (x, x)
        return (x,)

    spec2 = KernelSpec(
        name="mismatch_tuple_len",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float16,)),),
        dim_specs={"M": DimSpec("M", 1, 9), "N": DimSpec("N", 1, 9)},
    )
    rep2 = fuzz_kernel(
        mismatch_tuple_len,
        spec2,
        config=FuzzConfig(
            trials=3, seed=0, contracts=(ContractKind.PRECISION_STABILITY,), shrink=False
        ),
    )
    assert not rep2.passed
    assert rep2.failures[0].kind == FailureKind.PRECISION_DIVERGENCE


def test_valid_dim_value_respects_multiple_of() -> None:
    assert _valid_dim_value(10, min_size=1, max_size=64, multiple_of=16) == 16
    assert _valid_dim_value(35, min_size=1, max_size=64, multiple_of=16) == 32
    assert _valid_dim_value(0, min_size=0, max_size=64, multiple_of=16) == 0


def test_subprocess_result_rejects_harness_errors() -> None:
    fake_attr = SubprocessReproResult(
        returncode=1, stdout="", stderr="AttributeError: 'tuple' has no attr", line_count=20
    )
    assert fake_attr.is_harness_error
    assert not fake_attr.failed_as_expected

    real_assert = SubprocessReproResult(
        returncode=1, stdout="", stderr="AssertionError: Output mismatch", line_count=25
    )
    assert not real_assert.is_harness_error
    assert real_assert.failed_as_expected


@pytest.mark.parametrize(
    "fn,spec,contract",
    [
        (
            _tuple_second_bad,
            KernelSpec(
                name="tuple_second_bad",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
                dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
                target_import="tests.test_adversarial_regressions:_tuple_second_bad",
            ),
            ContractKind.STRIDE_VIEW,
        ),
        (
            _subtle_fp32_stride_bug,
            KernelSpec(
                name="subtle_fp32_stride_bug",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
                dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
                target_import="tests.test_adversarial_regressions:_subtle_fp32_stride_bug",
            ),
            ContractKind.STRIDE_VIEW,
        ),
        (
            _posinf_vs_neginf_bug,
            KernelSpec(
                name="posinf_vs_neginf_bug",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
                dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
                target_import="tests.test_adversarial_regressions:_posinf_vs_neginf_bug",
            ),
            ContractKind.STRIDE_VIEW,
        ),
        (
            _kwargs_factory_bug,
            KernelSpec(
                name="kwargs_factory_bug",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
                dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
                kwargs_factory=lambda ts: {"scale_dim": int(ts[0].shape[-1])},
                target_import="tests.test_adversarial_regressions:_kwargs_factory_bug",
            ),
            ContractKind.STRIDE_VIEW,
        ),
        (
            _out_shape_fn_oob_bug,
            KernelSpec(
                name="out_shape_fn_oob_bug",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
                dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
                supports_out=True,
                out_shape_fn=lambda ts: (int(ts[0].shape[0]),),
                target_import="tests.test_adversarial_regressions:_out_shape_fn_oob_bug",
            ),
            ContractKind.CANARY_WRITE,
        ),
    ],
    ids=[
        "tuple_output",
        "subtle_fp32_tol",
        "posinf_vs_neginf",
        "kwargs_factory",
        "out_shape_fn_canary",
    ],
)
def test_adversarial_codegen_reproducers_pass_subprocess_check(
    fn: object,
    spec: KernelSpec,
    contract: ContractKind,
) -> None:
    assert callable(fn)
    rep = fuzz_kernel(
        fn,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(contract,), shrink=True),
    )
    assert not rep.passed
    assert rep.reproducer_code is not None
    assert_zero_kernelfuzz_imports(rep.reproducer_code)
    res = run_reproducer_subprocess(rep.reproducer_code, cwd=REPO_ROOT)
    assert res.failed_as_expected, (
        f"Standalone reproducer failed verification!\nstderr:\n{res.stderr}\ncode:\n"
        f"{rep.reproducer_code}"
    )


def test_dynamic_range_codegen_matches_generator() -> None:
    tc = TensorCase(
        name="x",
        shape=(3, 4),
        dtype="float32",
        layout=LayoutKind.CONTIGUOUS,
        distribution=ValueDist.DYNAMIC_RANGE,
        data_seed=99,
    )
    expected = generate_logical_tensor(tc, torch.device("cpu"))
    assert float(expected.reshape(-1)[0].item()) == 1000.0
    assert abs(float(expected.reshape(-1)[-1].item()) - (-990.0)) < 1e-3


def test_sync_trap_warms_up_cold_autotuner_without_false_positive() -> None:
    """Cold @triton.autotune (sync on first launch per shape/dtype/stride) must pass SyncTrap."""
    autotune_cache: set[tuple[tuple[int, ...], torch.dtype, tuple[int, ...]]] = set()

    def simulated_autotuned_op(x: torch.Tensor) -> torch.Tensor:
        key = (tuple(x.shape), x.dtype, tuple(x.stride()))
        if key not in autotune_cache:
            # Simulates triton.testing.do_bench -> synchronize() on cold autotune launch.
            if x.numel() > 0:
                _ = x.sum().item()
            autotune_cache.add(key)
        return x * 2.0

    spec = KernelSpec(
        name="simulated_autotuned_op",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32, torch.float16)),),
        dim_specs={"M": DimSpec("M", 1, 17), "N": DimSpec("N", 1, 17)},
    )
    rep = fuzz_kernel(
        simulated_autotuned_op,
        spec,
        config=FuzzConfig(trials=12, seed=0, contracts=(ContractKind.SYNC_TRAP,)),
    )
    assert rep.passed, f"Cold autotuner triggered false SyncTrap failure: {rep.failures}"
    assert len(autotune_cache) >= 1

    # Also confirm in-place cold-autotuned op warms up on a separate copy without corrupting input.
    inplace_cache: set[tuple[tuple[int, ...], torch.dtype, tuple[int, ...]]] = set()

    def simulated_inplace_autotuned_op(x: torch.Tensor) -> torch.Tensor:
        key = (tuple(x.shape), x.dtype, tuple(x.stride()))
        if key not in inplace_cache:
            if x.numel() > 0:
                _ = x.sum().item()
            inplace_cache.add(key)
        x.mul_(2.0)
        return x

    inplace_spec = KernelSpec(
        name="simulated_inplace_autotuned_op",
        inputs=(
            TensorSpec(
                "x",
                ("M", "N"),
                dtypes=(torch.float32,),
                mutates=True,
                allow_broadcast=False,
            ),
        ),
        dim_specs={"M": DimSpec("M", 1, 9), "N": DimSpec("N", 1, 9)},
        inplace=True,
    )
    rep_inplace = fuzz_kernel(
        simulated_inplace_autotuned_op,
        inplace_spec,
        config=FuzzConfig(trials=8, seed=1, contracts=(ContractKind.SYNC_TRAP,)),
    )
    assert rep_inplace.passed


def test_hidden_sync_reproducer_includes_warmup_and_kills_persistent_sync() -> None:
    from tests.mutants.cpu_mutants import mutant_hidden_host_sync

    spec = KernelSpec(
        name="mutant_hidden_host_sync",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
        dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
        target_import="tests.mutants.cpu_mutants:mutant_hidden_host_sync",
    )
    rep = fuzz_kernel(
        mutant_hidden_host_sync,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(ContractKind.SYNC_TRAP,)),
    )
    assert not rep.passed
    assert rep.shrunk_failure is not None
    assert rep.shrunk_failure.kind == FailureKind.HIDDEN_HOST_SYNC
    assert rep.reproducer_code is not None

    code = rep.reproducer_code
    assert_zero_kernelfuzz_imports(code)
    trap_pos = code.index("def _trap(op):")
    first_call = code.index("kernel_fn(")
    last_call = code.rindex("kernel_fn(")
    assert first_call < trap_pos < last_call, (
        f"Expected 1 warmup kernel_fn() call before _trap and 1 trapped call after:\n{code}"
    )
    res = run_reproducer_subprocess(code, cwd=REPO_ROOT)
    assert res.failed_as_expected, f"stderr:\n{res.stderr}\ncode:\n{code}"
    assert "Hidden host sync" in res.stderr
