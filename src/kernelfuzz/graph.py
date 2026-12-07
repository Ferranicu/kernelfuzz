"""CUDA-Graph capture/replay fuzzer with allocator churn and poison reallocation.

Catches four production CUDA-Graph bug classes (including sglang#50149):
1. Capture-time hidden host syncs (``SyncTrap`` + ``set_sync_debug_mode``).
2. Stale pointers to freed external/workspace buffers after allocator churn +
   ``torch.cuda.empty_cache()`` + NaN/sentinel poison reallocation.
3. Cached capture-time values / broken static-input replay (Replay 2 after
   in-place ``static_in.copy_(next_in)`` yields stale Replay 1 values).
4. General capture/replay output corruption relative to eager execution.

On CUDA devices, executes real ``torch.cuda.CUDAGraph`` capture and replay on a
non-default stream with real ``torch.cuda.empty_cache()`` and GPU poison buffers.
On CPU devices, runs an identical contract lifecycle using a lightweight graph
capture/replay harness so graph-safety bugs and CI mutants are testable on CPU.
"""

from __future__ import annotations

import gc
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from kernelfuzz.canary import fill_canary_pattern
from kernelfuzz.oracle import ComparisonResult, compare_outputs, flatten_outputs
from kernelfuzz.spec import FailureKind
from kernelfuzz.sync_trap import HiddenSyncError, SyncTrap


@dataclass(frozen=True)
class GraphCheckResult:
    """Outcome of a CUDA-Graph capture/churn/replay contract check."""

    passed: bool
    failure_kind: FailureKind | None = None
    message: str = ""
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0


# Thread-local capture state so kernels / CPU simulation mutants can interact with
# capture lifecycle and allocator churn identically to CUDA Graph memory pools.
_GRAPH_STATE = threading.local()


class GraphCaptureSession:
    """Tracks ephemeral buffers and captured replay hooks during a CPU graph session."""

    def __init__(self) -> None:
        self.capturing: bool = False
        self._ephemeral_buffers: list[weakref.ref[torch.Tensor]] = []
        self._replay_hook: Callable[[], Any] | None = None

    def register_ephemeral(self, tensor: torch.Tensor) -> None:
        """Register a transient workspace tensor allocated outside the graph pool."""
        self._ephemeral_buffers.append(weakref.ref(tensor))

    def register_replay_hook(self, hook: Callable[[], Any]) -> None:
        """Register a low-level captured replay thunk (mirrors CUDA kernel replay)."""
        self._replay_hook = hook

    def poison_ephemerals(self) -> int:
        """Overwrite any still-reachable ephemeral buffers with NaN/canary poison."""
        poisoned = 0
        for ref in self._ephemeral_buffers:
            buf = ref()
            if buf is not None and buf.numel() > 0:
                flat = buf.reshape(-1)
                if flat.is_contiguous():
                    fill_canary_pattern(flat)
                elif buf.dtype.is_floating_point:
                    buf.fill_(float("nan"))
                else:
                    buf.fill_(0x5A)
                poisoned += 1
        return poisoned

    @property
    def replay_hook(self) -> Callable[[], Any] | None:
        return self._replay_hook


def current_graph_session() -> GraphCaptureSession | None:
    """Return the active ``GraphCaptureSession`` if running under CPU graph harness."""
    session = getattr(_GRAPH_STATE, "session", None)
    return session if isinstance(session, GraphCaptureSession) else None


def is_graph_capturing() -> bool:
    """Return True if currently capturing a CUDA Graph or simulated CPU graph."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    session = current_graph_session()
    return session is not None and session.capturing


def register_ephemeral_workspace(tensor: torch.Tensor) -> None:
    """Mark a tensor as an external/transient workspace for poison testing."""
    session = current_graph_session()
    if session is not None:
        session.register_ephemeral(tensor)


def _churn_and_poison_allocator(
    device: torch.device,
    *,
    size_hints: tuple[int, ...] = (1024, 16384, 262144, 1048576),
    session: GraphCaptureSession | None = None,
) -> list[torch.Tensor]:
    """Trigger allocator churn, ``empty_cache()``, and allocate NaN/sentinel poison buffers.

    Returns the live poison tensors so callers keep them alive during graph replay
    (preventing the allocator from immediately reclaiming the poisoned memory).
    """
    # 1. Poison any tracked ephemeral workspaces (CPU simulation parity).
    if session is not None:
        session.poison_ephemerals()

    # 2. First poison wave BEFORE empty_cache(): immediately claims and overwrites freed
    # caching-allocator blocks at their existing virtual addresses (safe & reliable on CUDA).
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)

    pre_poison: list[torch.Tensor] = []
    for n in size_hints:
        t = torch.empty(n, dtype=torch.float32, device=device)
        fill_canary_pattern(t)
        pre_poison.append(t)
    del pre_poison
    gc.collect()

    # 3. Release unused cached blocks via empty_cache(), then allocate live NaN/sentinel
    # poison buffers across multiple block sizes to overwrite recycled pages.
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    poison_holders: list[torch.Tensor] = []
    for n in size_hints:
        p32 = torch.empty(n, dtype=torch.float32, device=device)
        fill_canary_pattern(p32)
        poison_holders.append(p32)

        p16 = torch.empty(n, dtype=torch.float16, device=device)
        fill_canary_pattern(p16)
        poison_holders.append(p16)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return poison_holders


def _make_next_inputs(
    base_inputs: tuple[torch.Tensor, ...],
    seed: int,
) -> tuple[torch.Tensor, ...]:
    """Create distinct second-replay input tensors with identical shape/dtype/device."""
    gen = torch.Generator(device="cpu").manual_seed(seed ^ 0x5F3759DF)
    next_inputs: list[torch.Tensor] = []
    for t in base_inputs:
        if t.numel() == 0:
            next_inputs.append(torch.empty_like(t))
        elif t.dtype == torch.bool:
            nxt = torch.randint(0, 2, t.shape, generator=gen, dtype=torch.int8).to(torch.bool)
            next_inputs.append(nxt.to(device=t.device))
        elif t.dtype.is_floating_point:
            # Perturb distinctly from capture values while staying within a safe finite range.
            delta = (torch.randn(t.shape, generator=gen, dtype=torch.float32) * 0.75 + 1.25).to(
                dtype=t.dtype, device=t.device
            )
            nxt = (t.detach().contiguous() * -0.5 + delta).to(dtype=t.dtype)
            # Replace any non-finite elements so Replay 2 always has clean finite inputs.
            if not bool(torch.isfinite(nxt).all().item()):
                nxt = delta
            next_inputs.append(nxt)
        else:
            nxt = torch.randint(0, 8, t.shape, generator=gen, dtype=torch.int64).to(
                dtype=t.dtype, device=t.device
            )
            next_inputs.append(nxt)
    return tuple(next_inputs)


def _clone_outputs_detached(out: Any) -> tuple[torch.Tensor, ...]:
    return tuple(t.detach().contiguous().clone() for t in flatten_outputs(out))


def _check_cuda_graph_gpu(
    fn: Callable[..., Any],
    inputs_1: tuple[torch.Tensor, ...],
    inputs_2: tuple[torch.Tensor, ...],
    kwargs: dict[str, Any],
    *,
    rtol: float | None,
    atol: float | None,
) -> GraphCheckResult:
    """Real ``torch.cuda.CUDAGraph`` capture, allocator churn/poison, and 2-step replay."""
    device = inputs_1[0].device
    # Keep eager clones alive simultaneously so they have distinct data_ptr() addresses.
    eager_in_1 = tuple(t.clone() for t in inputs_1)
    eager_in_2 = tuple(t.clone() for t in inputs_2)
    eager_1 = _clone_outputs_detached(fn(*eager_in_1, **kwargs))
    eager_2 = _clone_outputs_detached(fn(*eager_in_2, **kwargs))

    static_inputs = tuple(t.detach().contiguous().clone() for t in inputs_1)

    stream = torch.cuda.Stream(device=device)  # type: ignore[no-untyped-call]
    stream.wait_stream(torch.cuda.current_stream(device))
    try:
        with torch.cuda.stream(stream):
            # Warmup allocations/autotuning before capture (standard PyTorch CUDA Graph recipe).
            for _ in range(2):
                for s_in, src in zip(static_inputs, inputs_1, strict=True):
                    s_in.copy_(src)
                _ = fn(*static_inputs, **kwargs)
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)

        # Reset static inputs to inputs_1 cleanly before capture (critical for in-place ops).
        for s_in, src in zip(static_inputs, inputs_1, strict=True):
            s_in.copy_(src)

        graph = torch.cuda.CUDAGraph()
        # CRITICAL: enter torch.cuda.graph(...) BEFORE SyncTrap because
        # torch.cuda.graph.__enter__() calls torch.cuda.synchronize() before capture starts!
        with (
            torch.cuda.graph(graph, stream=stream),
            SyncTrap(device=device, trap_python_syncs=True),
        ):
            static_out = fn(*static_inputs, **kwargs)
    except HiddenSyncError as exc:
        return GraphCheckResult(
            passed=False,
            failure_kind=FailureKind.HIDDEN_HOST_SYNC,
            message=str(exc),
        )
    except Exception as exc:
        msg = str(exc)
        if "sync" in msg.lower() or "stream capture" in msg.lower():
            kind = (
                FailureKind.HIDDEN_HOST_SYNC
                if "sync" in msg.lower()
                else FailureKind.GRAPH_CAPTURE_ERROR
            )
        else:
            kind = FailureKind.GRAPH_CAPTURE_ERROR
        return GraphCheckResult(
            passed=False,
            failure_kind=kind,
            message=f"CUDA Graph capture failed: {type(exc).__name__}: {msg}",
        )

    # Allocator churn + empty_cache() + poison allocations BEFORE replay (sglang#50149 pattern).
    poison_holders = _churn_and_poison_allocator(device)

    try:
        # Replay 1 with capture input values.
        for s_in, src in zip(static_inputs, inputs_1, strict=True):
            s_in.copy_(src)
        graph.replay()
        torch.cuda.synchronize(device)
        replay_1 = _clone_outputs_detached(static_out)

        cmp1: ComparisonResult = compare_outputs(
            replay_1,
            eager_1,
            rtol=rtol,
            atol=atol,
            mismatch_kind=FailureKind.GRAPH_STALE_POINTER,
        )
        if not cmp1.passed:
            return GraphCheckResult(
                passed=False,
                failure_kind=(
                    FailureKind.GRAPH_STALE_POINTER
                    if cmp1.failure_kind
                    in (FailureKind.NAN_INF_MISMATCH, FailureKind.GRAPH_STALE_POINTER)
                    else FailureKind.GRAPH_REPLAY_MISMATCH
                ),
                message=(
                    f"CUDA Graph replay 1 diverged after allocator churn/poison: {cmp1.message}"
                ),
                max_abs_err=cmp1.max_abs_err,
                max_rel_err=cmp1.max_rel_err,
            )

        # Replay 2 with updated static input buffers (catches cached capture outputs).
        for s_in, src in zip(static_inputs, inputs_2, strict=True):
            s_in.copy_(src)
        graph.replay()
        torch.cuda.synchronize(device)
        replay_2 = _clone_outputs_detached(static_out)

        cmp2 = compare_outputs(
            replay_2,
            eager_2,
            rtol=rtol,
            atol=atol,
            mismatch_kind=FailureKind.GRAPH_REPLAY_MISMATCH,
        )
        if not cmp2.passed:
            return GraphCheckResult(
                passed=False,
                failure_kind=FailureKind.GRAPH_REPLAY_MISMATCH,
                message=(f"CUDA Graph replay 2 diverged after static input update: {cmp2.message}"),
                max_abs_err=cmp2.max_abs_err,
                max_rel_err=cmp2.max_rel_err,
            )
    finally:
        del poison_holders

    return GraphCheckResult(passed=True)


def _check_cuda_graph_cpu(
    fn: Callable[..., Any],
    inputs_1: tuple[torch.Tensor, ...],
    inputs_2: tuple[torch.Tensor, ...],
    kwargs: dict[str, Any],
    *,
    rtol: float | None,
    atol: float | None,
) -> GraphCheckResult:
    """CPU graph-contract simulator exercising capture, sync-trap, poison churn, and replay."""
    device = inputs_1[0].device

    # Fresh eager references (kept alive simultaneously for distinct data_ptr() addresses).
    eager_in_1 = tuple(t.clone() for t in inputs_1)
    eager_in_2 = tuple(t.clone() for t in inputs_2)
    eager_1 = _clone_outputs_detached(fn(*eager_in_1, **kwargs))
    eager_2 = _clone_outputs_detached(fn(*eager_in_2, **kwargs))

    static_inputs = tuple(t.detach().contiguous().clone() for t in inputs_1)

    session = GraphCaptureSession()
    prev_session = getattr(_GRAPH_STATE, "session", None)
    _GRAPH_STATE.session = session
    try:
        session.capturing = True
        try:
            with SyncTrap(device=device, trap_python_syncs=True):
                _ = fn(*static_inputs, **kwargs)
        except HiddenSyncError as exc:
            return GraphCheckResult(
                passed=False,
                failure_kind=FailureKind.HIDDEN_HOST_SYNC,
                message=str(exc),
            )
        except Exception as exc:
            return GraphCheckResult(
                passed=False,
                failure_kind=FailureKind.GRAPH_CAPTURE_ERROR,
                message=f"Graph capture failed: {type(exc).__name__}: {exc}",
            )
        finally:
            session.capturing = False

        # Allocator churn + poison ephemeral workspaces before replay.
        poison_holders = _churn_and_poison_allocator(
            device, size_hints=(1024, 16384, 65536), session=session
        )

        try:
            # Replay 1 with capture input values.
            for s_in, src in zip(static_inputs, inputs_1, strict=True):
                s_in.copy_(src)
            replay_out_1 = (
                session.replay_hook()
                if session.replay_hook is not None
                else fn(*static_inputs, **kwargs)
            )
            replay_1 = _clone_outputs_detached(replay_out_1)

            cmp1 = compare_outputs(
                replay_1,
                eager_1,
                rtol=rtol,
                atol=atol,
                mismatch_kind=FailureKind.GRAPH_STALE_POINTER,
            )
            if not cmp1.passed:
                return GraphCheckResult(
                    passed=False,
                    failure_kind=FailureKind.GRAPH_STALE_POINTER,
                    message=f"Graph replay 1 diverged after allocator churn/poison: {cmp1.message}",
                    max_abs_err=cmp1.max_abs_err,
                    max_rel_err=cmp1.max_rel_err,
                )

            # Replay 2 with updated static input buffers.
            for s_in, src in zip(static_inputs, inputs_2, strict=True):
                s_in.copy_(src)
            replay_out_2 = (
                session.replay_hook()
                if session.replay_hook is not None
                else fn(*static_inputs, **kwargs)
            )
            replay_2 = _clone_outputs_detached(replay_out_2)

            cmp2 = compare_outputs(
                replay_2,
                eager_2,
                rtol=rtol,
                atol=atol,
                mismatch_kind=FailureKind.GRAPH_REPLAY_MISMATCH,
            )
            if not cmp2.passed:
                return GraphCheckResult(
                    passed=False,
                    failure_kind=FailureKind.GRAPH_REPLAY_MISMATCH,
                    message=f"Graph replay 2 diverged after static input update: {cmp2.message}",
                    max_abs_err=cmp2.max_abs_err,
                    max_rel_err=cmp2.max_rel_err,
                )
        finally:
            del poison_holders
    finally:
        _GRAPH_STATE.session = prev_session

    return GraphCheckResult(passed=True)


def run_graph_contract(
    fn: Callable[..., Any],
    inputs: tuple[torch.Tensor, ...],
    kwargs: dict[str, Any],
    *,
    seed: int = 0,
    rtol: float | None = None,
    atol: float | None = None,
) -> GraphCheckResult:
    """Run the full CUDA-Graph capture, allocator churn + poison, and 2-step replay contract."""
    if not inputs:
        return GraphCheckResult(passed=True)

    inputs_1 = tuple(t.detach().contiguous().clone() for t in inputs)
    inputs_2 = _make_next_inputs(inputs_1, seed=seed)
    device = inputs_1[0].device

    if device.type == "cuda" and torch.cuda.is_available():
        return _check_cuda_graph_gpu(fn, inputs_1, inputs_2, kwargs, rtol=rtol, atol=atol)
    return _check_cuda_graph_cpu(fn, inputs_1, inputs_2, kwargs, rtol=rtol, atol=atol)
