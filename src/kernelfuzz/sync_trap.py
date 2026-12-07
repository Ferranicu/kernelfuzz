"""Host-device synchronization trap for catching hidden syncs on CUDA and CPU.

On CUDA, enables ``torch.cuda.set_sync_debug_mode("error")`` to catch any
implicit device-to-host synchronization inside C++/CUDA/Triton kernels.
On both CPU and CUDA, also intercepts Python-level host-sync primitives
(``Tensor.item``, ``Tensor.tolist``, ``Tensor.numpy``, ``Tensor.__bool__``,
``Tensor.cpu``, ``torch.cuda.synchronize``, ``Stream.synchronize``,
``Event.synchronize``) inside a thread-local guarded context manager so hidden
host syncs are caught deterministically even on CPU CI machines.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Any

import torch


class HiddenSyncError(RuntimeError):
    """Raised when a kernel triggers a forbidden host-device synchronization."""

    def __init__(self, operation: str, message: str | None = None) -> None:
        self.operation = operation
        super().__init__(
            message or f"Hidden host synchronization detected via `{operation}` during kernel call"
        )


_STATE = threading.local()
_PATCH_LOCK = threading.Lock()
_PATCH_REFCOUNT = 0
_ORIGINALS: list[tuple[object, str, Any]] = []


def _is_trapping() -> bool:
    return bool(getattr(_STATE, "active", False))


def _is_suspended() -> bool:
    return int(getattr(_STATE, "suspend_depth", 0)) > 0


def _check_sync(op_name: str, tensor: torch.Tensor | None = None) -> None:
    if not _is_trapping() or _is_suspended():
        return
    _ = tensor
    raise HiddenSyncError(op_name)


def _is_cpu_target(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    device_arg = kwargs.get("device")
    if device_arg is None and args:
        first = args[0]
        if isinstance(first, (str, torch.device)):
            device_arg = first
    if isinstance(device_arg, str):
        return device_arg.startswith("cpu")
    if isinstance(device_arg, torch.device):
        return device_arg.type == "cpu"
    return False


def _install_python_patches() -> None:
    global _PATCH_REFCOUNT
    with _PATCH_LOCK:
        _PATCH_REFCOUNT += 1
        if _PATCH_REFCOUNT > 1:
            return

        orig_item: Callable[..., Any] = torch.Tensor.item
        orig_tolist: Callable[..., Any] = torch.Tensor.tolist
        orig_numpy: Callable[..., Any] = torch.Tensor.numpy
        orig_bool: Callable[..., bool] = torch.Tensor.__bool__
        orig_int: Callable[..., int] = torch.Tensor.__int__
        orig_float: Callable[..., float] = torch.Tensor.__float__
        orig_cpu: Callable[..., torch.Tensor] = torch.Tensor.cpu
        orig_to: Callable[..., torch.Tensor] = torch.Tensor.to
        orig_t_nonzero: Callable[..., Any] = torch.Tensor.nonzero
        orig_nonzero: Callable[..., Any] = torch.nonzero
        orig_cuda_sync: Callable[..., None] = torch.cuda.synchronize
        orig_stream_sync: Callable[..., None] = torch.cuda.Stream.synchronize
        orig_event_sync: Callable[..., None] = torch.cuda.Event.synchronize

        def wrapped_item(self: torch.Tensor) -> Any:
            _check_sync("Tensor.item", self)
            return orig_item(self)

        def wrapped_tolist(self: torch.Tensor) -> Any:
            _check_sync("Tensor.tolist", self)
            return orig_tolist(self)

        def wrapped_numpy(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            _check_sync("Tensor.numpy", self)
            return orig_numpy(self, *args, **kwargs)

        def wrapped_bool(self: torch.Tensor) -> bool:
            _check_sync("Tensor.__bool__", self)
            return orig_bool(self)

        def wrapped_int(self: torch.Tensor) -> int:
            _check_sync("Tensor.__int__", self)
            return orig_int(self)

        def wrapped_float(self: torch.Tensor) -> float:
            _check_sync("Tensor.__float__", self)
            return orig_float(self)

        def wrapped_cpu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            _check_sync("Tensor.cpu", self)
            return orig_cpu(self, *args, **kwargs)

        def wrapped_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            if _is_cpu_target(args, kwargs):
                _check_sync("Tensor.to('cpu')", self)
            return orig_to(self, *args, **kwargs)

        def wrapped_t_nonzero(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            _check_sync("Tensor.nonzero", self)
            return orig_t_nonzero(self, *args, **kwargs)

        def wrapped_nonzero(*args: Any, **kwargs: Any) -> Any:
            _check_sync("torch.nonzero")
            return orig_nonzero(*args, **kwargs)

        def wrapped_cuda_sync(*args: Any, **kwargs: Any) -> None:
            _check_sync("torch.cuda.synchronize")
            orig_cuda_sync(*args, **kwargs)

        def wrapped_stream_sync(self: Any, *args: Any, **kwargs: Any) -> None:
            _check_sync("torch.cuda.Stream.synchronize")
            orig_stream_sync(self, *args, **kwargs)

        def wrapped_event_sync(self: Any, *args: Any, **kwargs: Any) -> None:
            _check_sync("torch.cuda.Event.synchronize")
            orig_event_sync(self, *args, **kwargs)

        patches: list[tuple[object, str, Any, Any]] = [
            (torch.Tensor, "item", orig_item, wrapped_item),
            (torch.Tensor, "tolist", orig_tolist, wrapped_tolist),
            (torch.Tensor, "numpy", orig_numpy, wrapped_numpy),
            (torch.Tensor, "__bool__", orig_bool, wrapped_bool),
            (torch.Tensor, "__int__", orig_int, wrapped_int),
            (torch.Tensor, "__float__", orig_float, wrapped_float),
            (torch.Tensor, "cpu", orig_cpu, wrapped_cpu),
            (torch.Tensor, "to", orig_to, wrapped_to),
            (torch.Tensor, "nonzero", orig_t_nonzero, wrapped_t_nonzero),
            (torch, "nonzero", orig_nonzero, wrapped_nonzero),
            (torch.cuda, "synchronize", orig_cuda_sync, wrapped_cuda_sync),
            (torch.cuda.Stream, "synchronize", orig_stream_sync, wrapped_stream_sync),
            (torch.cuda.Event, "synchronize", orig_event_sync, wrapped_event_sync),
        ]
        _ORIGINALS.clear()
        for target, attr, orig, wrapped in patches:
            _ORIGINALS.append((target, attr, orig))
            setattr(target, attr, wrapped)


def _uninstall_python_patches() -> None:
    global _PATCH_REFCOUNT
    with _PATCH_LOCK:
        _PATCH_REFCOUNT = max(_PATCH_REFCOUNT - 1, 0)
        if _PATCH_REFCOUNT > 0:
            return
        while _ORIGINALS:
            target, attr, orig = _ORIGINALS.pop()
            setattr(target, attr, orig)


class SyncTrap(AbstractContextManager["SyncTrap"]):
    """Context manager that traps forbidden host-device synchronizations.

    Parameters
    ----------
    device:
        Target device (``"cuda"`` enables ``torch.cuda.set_sync_debug_mode("error")``
        in addition to Python-level sync traps).
    trap_python_syncs:
        If True (default), intercepts Python sync calls on both CPU and CUDA.
    """

    def __init__(
        self, device: str | torch.device = "cpu", *, trap_python_syncs: bool = True
    ) -> None:
        self._device = torch.device(device)
        self._trap_python_syncs = trap_python_syncs
        self._prev_active = False
        self._prev_cuda_sync_mode: int | None = None

    def __enter__(self) -> SyncTrap:
        if self._trap_python_syncs:
            _install_python_patches()
            self._prev_active = bool(getattr(_STATE, "active", False))
            _STATE.active = True

        if self._device.type == "cuda" and torch.cuda.is_available():
            self._prev_cuda_sync_mode = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._prev_cuda_sync_mode is not None and torch.cuda.is_available():
            torch.cuda.set_sync_debug_mode(self._prev_cuda_sync_mode)
            self._prev_cuda_sync_mode = None

        if self._trap_python_syncs:
            _STATE.active = self._prev_active
            _uninstall_python_patches()


class suspend_sync_trap(AbstractContextManager[None]):  # noqa: N801
    """Temporarily pause an active ``SyncTrap`` for trusted harness bookkeeping."""

    def __enter__(self) -> None:
        depth = int(getattr(_STATE, "suspend_depth", 0))
        _STATE.suspend_depth = depth + 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        depth = int(getattr(_STATE, "suspend_depth", 0))
        _STATE.suspend_depth = max(depth - 1, 0)
