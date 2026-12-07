"""Unit tests for SyncTrap and Graph capture/churn/replay contracts."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from kernelfuzz.graph import (
    LARGE_POOL_POISON_PLAN,
    SMALL_POOL_POISON_PLAN,
    _churn_and_poison_allocator,
    current_graph_session,
    is_graph_capturing,
    register_ephemeral_workspace,
    run_graph_contract,
)
from kernelfuzz.spec import FailureKind
from kernelfuzz.sync_trap import HiddenSyncError, SyncTrap, suspend_sync_trap


def test_sync_trap_catches_python_host_syncs_and_restores_cleanly() -> None:
    x = torch.tensor([1.5])
    with pytest.raises(HiddenSyncError, match="Tensor.item"), SyncTrap("cpu"):
        _ = x.item()

    with pytest.raises(HiddenSyncError, match="Tensor.tolist"), SyncTrap("cpu"):
        _ = x.tolist()

    with pytest.raises(HiddenSyncError, match="Tensor.__bool__"), SyncTrap("cpu"):
        _ = bool(x > 0)

    with pytest.raises(HiddenSyncError, match="Tensor.cpu"), SyncTrap("cpu"):
        _ = x.cpu()

    with pytest.raises(HiddenSyncError, match="Tensor.numpy"), SyncTrap("cpu"):
        _ = x.numpy()

    # After context exits, everything works normally again.
    assert x.item() == 1.5
    assert bool(x > 0) is True


def test_sync_trap_suspend_allows_bookkeeping() -> None:
    x = torch.tensor([2.0])
    with SyncTrap("cpu"):
        with suspend_sync_trap():
            val = x.item()
        assert val == 2.0
        with pytest.raises(HiddenSyncError):
            _ = x.item()


def test_graph_contract_passes_on_clean_op() -> None:
    x = torch.randn(4, 7, dtype=torch.float32)
    res = run_graph_contract(F.silu, (x,), {}, seed=11)
    assert res.passed


def test_graph_contract_catches_cached_by_data_ptr_bug() -> None:
    cache: dict[int, torch.Tensor] = {}

    def buggy_data_ptr_cache(x: torch.Tensor) -> torch.Tensor:
        ptr = x.data_ptr()
        if ptr not in cache:
            cache[ptr] = x * 2.0
        return cache[ptr]

    x = torch.randn(3, 5, dtype=torch.float32)
    res = run_graph_contract(buggy_data_ptr_cache, (x,), {}, seed=42)
    assert not res.passed
    assert res.failure_kind == FailureKind.GRAPH_REPLAY_MISMATCH


def test_graph_contract_catches_ephemeral_workspace_stale_pointer() -> None:
    def buggy_stale_workspace(x: torch.Tensor) -> torch.Tensor:
        if is_graph_capturing():
            ws = torch.ones_like(x)
            register_ephemeral_workspace(ws)
            session = current_graph_session()
            assert session is not None
            session.register_replay_hook(lambda: x + ws)
            return x + ws
        return x + 1.0

    x = torch.randn(4, 5, dtype=torch.float32)
    res = run_graph_contract(buggy_stale_workspace, (x,), {}, seed=9)
    assert not res.passed
    assert res.failure_kind == FailureKind.GRAPH_STALE_POINTER


def test_graph_contract_catches_capture_sync() -> None:
    def buggy_sync_op(x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return x * 2.0
        return x * 3.0

    x = torch.randn(3, 4, dtype=torch.float32)
    res = run_graph_contract(buggy_sync_op, (x,), {}, seed=3)
    assert not res.passed
    assert res.failure_kind == FailureKind.HIDDEN_HOST_SYNC


def test_graph_contract_skips_zero_numel_inputs() -> None:
    calls = 0

    def never_called(x: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return x * 2.0

    empty = torch.empty((0, 8), dtype=torch.float32)
    res = run_graph_contract(never_called, (empty,), {}, seed=0)
    assert res.passed
    assert calls == 0


def test_cuda_poison_plan_covers_small_and_large_pools_with_0xff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    small_sizes = {sz for sz, _ in SMALL_POOL_POISON_PLAN}
    large_sizes = {sz for sz, _ in LARGE_POOL_POISON_PLAN}
    assert {4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 512 * 1024}.issubset(small_sizes)
    assert {2 * 1024 * 1024, 8 * 1024 * 1024}.issubset(large_sizes)
    assert sum(sz * cnt for sz, cnt in SMALL_POOL_POISON_PLAN) >= 4 * 1024 * 1024

    events: list[tuple[str, object]] = []

    def fake_spray(dev: torch.device, plan: tuple[tuple[int, int], ...]) -> list[torch.Tensor]:
        _ = dev
        events.append(("spray", tuple(sz for sz, _ in plan)))
        buf = torch.empty(16, dtype=torch.uint8)
        buf.fill_(0xFF)
        assert bool((buf == 0xFF).all().item())
        return [buf]

    def fake_stream_ctx(st: object) -> object:
        events.append(("stream", st))
        return nullcontext()

    monkeypatch.setattr("kernelfuzz.graph._spray_pool_poison", fake_spray)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: events.append(("sync", None)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append(("empty_cache", None)))
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)

    fake_stream = object()
    _churn_and_poison_allocator(torch.device("cuda", 0), stream=fake_stream)

    assert events[0] == ("sync", None)
    assert events[1] == ("empty_cache", None)
    assert ("stream", fake_stream) in events
    spray_events = [payload for kind, payload in events if kind == "spray"]
    assert len(spray_events) == 4  # Small+Large on capture stream, Small+Large on default stream
    assert events[-1] == ("empty_cache", None)
