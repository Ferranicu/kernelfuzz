"""GPU mutant & CUDA-Graph test suite (marked `@pytest.mark.gpu`, ready for Colab L4).

Covers 4 realistic GPU/Triton/CUDA-Graph seeded bugs plus 1 clean Triton kernel:
1. Triton 2D kernel assuming contiguous row stride (killed by STRIDE_VIEW).
2. Triton kernel omitting tail store mask (killed by CANARY_WRITE).
3. Real `torch.cuda.CUDAGraph` stale-pointer bug after `empty_cache()` + GPU poison
   reallocation (sglang#50149 pattern, killed by CUDA_GRAPH).
4. CUDA hidden host synchronization via `.item()` / `torch.cuda.synchronize()`
   (killed by `set_sync_debug_mode("error")` / SYNC_TRAP).
5. Clean strided + masked Triton kernel passing all contracts with 0% false positives.
"""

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
    assert_kernel_contracts,
    fuzz_kernel,
)


def _require_cuda_and_triton() -> tuple[Any, Any]:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    triton = pytest.importorskip("triton")
    tl = pytest.importorskip("triton.language")
    return triton, tl


@pytest.mark.gpu
def test_gpu_triton_bad_stride_mutant() -> None:
    """Real Triton kernel assuming contiguous row stride is killed by STRIDE_VIEW."""
    triton, tl = _require_cuda_and_triton()

    @triton.jit  # type: ignore[untyped-decorator]
    def _bad_stride_scale_kernel(
        x_ptr: Any,
        out_ptr: Any,
        n_cols: int,
        BLOCK: tl.constexpr,  # type: ignore[name-defined]
    ) -> None:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        # Bug: assumes contiguous row stride == n_cols and unit col stride == 1!
        offs = row * n_cols + cols
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, vals * 2.0, mask=mask)

    def bad_stride_op(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if x.numel() == 0:
            return out
        rows, cols = x.shape
        block = int(triton.next_power_of_2(max(cols, 16)))
        _bad_stride_scale_kernel[(rows,)](x, out, cols, BLOCK=block)
        return out

    spec = KernelSpec(
        name="gpu_triton_bad_stride",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32, torch.float16)),),
        dim_specs={"M": DimSpec("M", 2, 33), "N": DimSpec("N", 2, 65)},
    )
    report = fuzz_kernel(
        bad_stride_op,
        spec,
        config=FuzzConfig(
            trials=20,
            seed=0,
            device="cuda",
            contracts=(ContractKind.STRIDE_VIEW,),
        ),
    )
    assert not report.passed, "Triton bad-stride mutant escaped GPU fuzzing!"
    assert report.shrunk_failure is not None
    assert report.shrunk_failure.kind in (
        FailureKind.OUTPUT_MISMATCH,
        FailureKind.NAN_INF_MISMATCH,
    )


@pytest.mark.gpu
def test_gpu_triton_oob_canary_write_mutant() -> None:
    """Real Triton kernel omitting store mask corrupts parent canary guard band."""
    triton, tl = _require_cuda_and_triton()

    @triton.jit  # type: ignore[untyped-decorator]
    def _oob_store_kernel(
        x_ptr: Any,
        out_ptr: Any,
        n_elements: int,
        BLOCK: tl.constexpr,  # type: ignore[name-defined]
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # Bug: forgets `mask=mask` on tl.store, spilling past slice into tail canary!
        tl.store(out_ptr + offs, vals * 2.0)

    def oob_store_op(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        target = out if out is not None else torch.empty_like(x)
        if x.numel() == 0:
            return target
        x_c = x.contiguous()
        n = x_c.numel()
        block = 8
        grid = (triton.cdiv(n, block),)
        _oob_store_kernel[grid](x_c, target, n, BLOCK=block)
        return target

    spec = KernelSpec(
        name="gpu_triton_oob_canary_write",
        inputs=(TensorSpec("x", ("N",), dtypes=(torch.float32,)),),
        # Non-multiple of 8 so unmasked tail spills safely inside the 8+ element tail canary.
        dim_specs={"N": DimSpec("N", 3, 15)},
        supports_out=True,
    )
    report = fuzz_kernel(
        oob_store_op,
        spec,
        config=FuzzConfig(
            trials=20,
            seed=1,
            device="cuda",
            contracts=(ContractKind.CANARY_WRITE,),
        ),
    )
    assert not report.passed, "Triton unmasked-store mutant escaped canary detection!"
    assert report.shrunk_failure is not None
    assert report.shrunk_failure.kind == FailureKind.CANARY_CORRUPTION


@pytest.mark.gpu
def test_gpu_cuda_graph_stale_pointer_mutant() -> None:
    """Real `torch.cuda.CUDAGraph` stale-pointer bug (sglang#50149) after poison churn."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    # Simulates an external scratch buffer allocated outside the CUDA Graph's private pool
    # during warmup, captured by raw CUDA pointer inside the graph, then freed before replay
    # so `empty_cache()` + NaN poison reallocation overwrites its memory!
    external_holder: list[torch.Tensor] = []

    def stale_ptr_gpu_op(x: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing() and external_holder:
            ws = external_holder.pop()
            # Captured kernel bakes in ws's raw GPU pointer; Python ref drops immediately!
            return x + ws[: x.numel()].view_as(x)
        ws = torch.ones((16384,), dtype=x.dtype, device=x.device)
        external_holder.clear()
        external_holder.append(ws)
        return x + ws[: x.numel()].view_as(x)

    spec = KernelSpec(
        name="gpu_cuda_graph_stale_pointer",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
        dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
    )
    report = fuzz_kernel(
        stale_ptr_gpu_op,
        spec,
        config=FuzzConfig(
            trials=10,
            seed=2,
            device="cuda",
            contracts=(ContractKind.CUDA_GRAPH,),
            shrink=False,
        ),
    )
    assert not report.passed, "CUDA Graph stale-pointer mutant escaped GPU churn/poison!"
    assert report.shrunk_failure is not None
    assert report.shrunk_failure.kind in (
        FailureKind.GRAPH_STALE_POINTER,
        FailureKind.GRAPH_REPLAY_MISMATCH,
        FailureKind.NAN_INF_MISMATCH,
    )


@pytest.mark.gpu
def test_gpu_cuda_hidden_sync_mutant() -> None:
    """Hidden device-to-host sync on CUDA is caught by set_sync_debug_mode + SyncTrap."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    def hidden_sync_gpu_op(x: torch.Tensor) -> torch.Tensor:
        if x.numel() > 0:
            _ = x.sum().item()
        return x * 2.0

    spec = KernelSpec(
        name="gpu_cuda_hidden_sync",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
        dim_specs={"M": DimSpec("M", 1, 17), "N": DimSpec("N", 1, 17)},
    )
    report = fuzz_kernel(
        hidden_sync_gpu_op,
        spec,
        config=FuzzConfig(
            trials=10,
            seed=3,
            device="cuda",
            contracts=(ContractKind.SYNC_TRAP, ContractKind.CUDA_GRAPH),
        ),
    )
    assert not report.passed, "CUDA hidden host sync escaped SyncTrap!"
    assert report.shrunk_failure is not None
    assert report.shrunk_failure.kind == FailureKind.HIDDEN_HOST_SYNC


@pytest.mark.gpu
def test_gpu_triton_clean_kernel_zero_false_positives() -> None:
    """Clean strided + masked Triton kernel passes all contracts on GPU with 0 false positives."""
    triton, tl = _require_cuda_and_triton()

    @triton.jit  # type: ignore[untyped-decorator]
    def _clean_strided_scale_kernel(
        x_ptr: Any,
        out_ptr: Any,
        stride_xm: int,
        stride_xn: int,
        stride_om: int,
        stride_on: int,
        n_cols: int,
        BLOCK: tl.constexpr,  # type: ignore[name-defined]
    ) -> None:
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x_offs = row * stride_xm + cols * stride_xn
        o_offs = row * stride_om + cols * stride_on
        vals = tl.load(x_ptr + x_offs, mask=mask, other=0.0)
        tl.store(out_ptr + o_offs, vals * 2.0, mask=mask)

    def clean_triton_op(x: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        target = out if out is not None else torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if x.numel() == 0:
            return target
        rows, cols = x.shape
        block = int(triton.next_power_of_2(max(cols, 16)))
        _clean_strided_scale_kernel[(rows,)](
            x,
            target,
            x.stride(0),
            x.stride(1),
            target.stride(0),
            target.stride(1),
            cols,
            BLOCK=block,
        )
        return target

    spec = KernelSpec(
        name="gpu_triton_clean_scale",
        inputs=(
            TensorSpec("x", ("M", "N"), dtypes=(torch.float32, torch.float16, torch.bfloat16)),
        ),
        dim_specs={"M": DimSpec("M", 0, 33, allow_zero=True), "N": DimSpec("N", 1, 65)},
        supports_out=True,
        max_extreme_magnitude=100.0,
    )
    report = assert_kernel_contracts(
        clean_triton_op,
        spec,
        config=FuzzConfig(trials=30, seed=7, device="cuda"),
    )
    assert report.passed
