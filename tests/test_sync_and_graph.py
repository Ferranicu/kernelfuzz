"""Unit tests for SyncTrap and Graph capture/churn/replay contracts."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from kernelfuzz.graph import (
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
