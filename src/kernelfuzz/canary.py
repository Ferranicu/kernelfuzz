"""Canary-guarded storage buffers for detecting out-of-slice and strided-gap writes.

Every adversarial view created by ``kernelfuzz`` lives inside an oversized 1D
parent storage filled with bit-exact sentinel patterns (signaling/payload NaNs
for floating-point dtypes, distinctive non-zero bit patterns for integers).

This catches two bug classes simultaneously:
1. Read-side bugs (ignoring stride, storage_offset, or broadcast stride 0):
   the kernel reads out-of-slice canary NaNs and contaminates its output.
2. Write-side bugs (writing past slice boundaries, before storage_offset, into
   inter-row padding gaps, or into zero-length tensors, like vllm#69663 and
   vllm#70758): bit-exact inspection of all non-owned storage locations catches
   even a single corrupted bit — including overwriting one NaN with another NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from kernelfuzz.spec import LayoutKind

# Distinct quiet-NaN bit payloads (different from canonical 0x7FC00000 / 0x7E00 / 0x7FC0)
# so even overwriting a canary with a standard NaN is caught by bit-exact comparison.
_FP32_CANARY_BITS = 0x7FC01337
_FP16_CANARY_BITS = 0x7E37
_BF16_CANARY_BITS = 0x7FC7
_FP64_CANARY_BITS = 0x7FF8000000001337


def fill_canary_pattern(storage: torch.Tensor) -> None:
    """Fill a 1D contiguous storage tensor in-place with a dtype-specific sentinel."""
    if storage.ndim != 1 or not storage.is_contiguous():
        raise ValueError("Canary storage must be 1D contiguous")
    if storage.numel() == 0:
        return

    dt = storage.dtype
    if dt == torch.float32:
        storage.view(torch.int32).fill_(_FP32_CANARY_BITS)
    elif dt == torch.float16:
        storage.view(torch.int16).fill_(_FP16_CANARY_BITS)
    elif dt == torch.bfloat16:
        storage.view(torch.int16).fill_(_BF16_CANARY_BITS)
    elif dt == torch.float64:
        storage.view(torch.int64).fill_(_FP64_CANARY_BITS)
    elif dt == torch.int64:
        storage.fill_(0x5A5A5A5A5A5A5A5A)
    elif dt == torch.int32:
        storage.fill_(0x5A5A5A5A)
    elif dt == torch.int16:
        storage.fill_(0x5A5A)
    elif dt == torch.int8:
        storage.fill_(0x5A)
    elif dt == torch.uint8:
        storage.fill_(0xA5)
    elif dt == torch.bool:
        # Use non-0/1 byte sentinel 0xA5 so OOB writes of either False (0x00) or True (0x01)
        # are caught by bit-exact comparison.
        storage.view(torch.uint8).fill_(0xA5)
    else:
        raise ValueError(f"Unsupported canary dtype: {dt}")


def _raw_view(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous 1D tensor as an integer tensor of identical element width."""
    dt = tensor.dtype
    if dt in (torch.float32, torch.int32):
        return tensor.view(torch.int32)
    if dt in (torch.float16, torch.bfloat16, torch.int16):
        return tensor.view(torch.int16)
    if dt in (torch.float64, torch.int64):
        return tensor.view(torch.int64)
    if dt in (torch.int8, torch.uint8, torch.bool):
        return tensor.view(torch.uint8)
    raise ValueError(f"Unsupported raw view dtype: {dt}")


def compute_owned_indices(
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    storage_offset: int,
    parent_numel: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a boolean mask of length ``parent_numel`` where True means owned by the view."""
    owned = torch.zeros(parent_numel, dtype=torch.bool, device=device)
    if len(shape) == 0:
        if 0 <= storage_offset < parent_numel:
            owned[storage_offset] = True
        return owned
    if any(d == 0 for d in shape):
        return owned

    # Compute all reachable flat indices iteratively without materializing huge meshgrids
    # unnecessarily (still vectorized on device).
    indices = torch.tensor([storage_offset], dtype=torch.int64, device=device)
    for dim_size, dim_stride in zip(shape, stride, strict=True):
        if dim_stride == 0:
            continue
        offsets = torch.arange(dim_size, dtype=torch.int64, device=device) * dim_stride
        indices = (indices.unsqueeze(-1) + offsets).reshape(-1)

    if indices.numel() > 0:
        if int(indices.min().item()) < 0 or int(indices.max().item()) >= parent_numel:
            raise ValueError(
                f"View indices out of parent bounds [0, {parent_numel}): "
                f"shape={shape}, stride={stride}, offset={storage_offset}"
            )
        owned[indices] = True
    return owned


@dataclass(frozen=True)
class CanaryViolation:
    """Diagnostic details for corrupted canary elements in parent storage."""

    corrupted_count: int
    total_canaries: int
    first_index: int
    view_start: int
    view_end: int
    region: str  # "head" | "tail" | "inter_gap" | "zero_len"
    expected_bits: int
    observed_bits: int

    def summary(self) -> str:
        return (
            f"Canary corruption in {self.region}: {self.corrupted_count}/{self.total_canaries} "
            f"guard elements overwritten (first at storage[{self.first_index}], "
            f"view spans [{self.view_start}, {self.view_end}), "
            f"expected=0x{self.expected_bits:x}, got=0x{self.observed_bits:x})"
        )


@dataclass
class CanaryBuffer:
    """A tensor view backed by a canary-guarded 1D parent storage."""

    parent: torch.Tensor
    view: torch.Tensor
    expected_parent_raw: torch.Tensor
    canary_mask: torch.Tensor
    owned_mask: torch.Tensor
    expected_stride: tuple[int, ...]
    expected_offset: int
    expected_data_ptr: int
    initial_view_snapshot: torch.Tensor | None = None

    def assert_view_invariants(self) -> None:
        """Verify the view was not silently re-materialized or copied before kernel launch."""
        if tuple(self.view.stride()) != self.expected_stride:
            raise AssertionError(
                f"View stride drifted before kernel call: "
                f"expected {self.expected_stride}, got {tuple(self.view.stride())}"
            )
        if self.view.storage_offset() != self.expected_offset:
            raise AssertionError(
                f"View storage_offset drifted before kernel call: "
                f"expected {self.expected_offset}, got {self.view.storage_offset()}"
            )
        if self.view.data_ptr() != self.expected_data_ptr:
            raise AssertionError(
                f"View data_ptr drifted before kernel call: "
                f"expected {self.expected_data_ptr}, got {self.view.data_ptr()}"
            )

    def snapshot_owned_values(self) -> None:
        """Capture a contiguous clone of the owned logical elements for immutability checks."""
        self.initial_view_snapshot = self.view.detach().contiguous().clone()

    def check_canaries(self) -> CanaryViolation | None:
        """Synchronize device (if CUDA) and verify every non-owned element is bit-exact."""
        if self.parent.is_cuda:
            torch.cuda.synchronize(self.parent.device)

        total_canaries = int(self.canary_mask.sum().item())
        if total_canaries == 0:
            return None

        actual_raw = _raw_view(self.parent)
        mismatch = (actual_raw != self.expected_parent_raw) & self.canary_mask
        corrupted_count = int(mismatch.sum().item())
        if corrupted_count == 0:
            return None

        bad_indices = mismatch.nonzero(as_tuple=False).reshape(-1)
        first_idx = int(bad_indices[0].item())

        owned_indices = self.owned_mask.nonzero(as_tuple=False).reshape(-1)
        if owned_indices.numel() == 0:
            view_start = self.expected_offset
            view_end = self.expected_offset
            region = "zero_len"
        else:
            view_start = int(owned_indices[0].item())
            view_end = int(owned_indices[-1].item()) + 1
            if first_idx < view_start:
                region = "head"
            elif first_idx >= view_end:
                region = "tail"
            else:
                region = "inter_gap"

        expected_val = int(self.expected_parent_raw[first_idx].item())
        observed_val = int(actual_raw[first_idx].item())
        # Mask negative signed ints to unsigned hex representation for clear diagnostics.
        bit_width = actual_raw.element_size() * 8
        mask = (1 << bit_width) - 1
        return CanaryViolation(
            corrupted_count=corrupted_count,
            total_canaries=total_canaries,
            first_index=first_idx,
            view_start=view_start,
            view_end=view_end,
            region=region,
            expected_bits=expected_val & mask,
            observed_bits=observed_val & mask,
        )

    def check_input_unmodified(self) -> bool:
        """Return True if owned logical elements remain bit-identical to pre-call snapshot."""
        if self.initial_view_snapshot is None:
            return True
        if self.parent.is_cuda:
            torch.cuda.synchronize(self.parent.device)
        current = self.view.detach().contiguous()
        if current.numel() == 0:
            return True
        cur_raw = _raw_view(current.reshape(-1))
        snap_raw = _raw_view(self.initial_view_snapshot.reshape(-1))
        return bool(torch.equal(cur_raw, snap_raw))


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= max(shape[i], 1)
    return tuple(strides)


def _compute_layout_geometry(
    shape: tuple[int, ...],
    layout: LayoutKind,
    *,
    offset: int,
    row_pad: int,
    step: int,
    head_canary: int,
    tail_canary: int,
    transpose_dims: tuple[int, int] | None,
    broadcast_dims: tuple[int, ...],
) -> tuple[tuple[int, ...], int, int]:
    """Compute ``(strides, storage_offset, parent_numel)`` for a view layout."""
    ndim = len(shape)
    effective_offset = max(head_canary, 0) + max(offset, 0)

    if ndim == 0 or any(d == 0 for d in shape):
        strides = _contiguous_strides(shape)
        parent_numel = effective_offset + max(tail_canary, 16) + 1
        return strides, effective_offset, parent_numel

    if layout in (LayoutKind.CONTIGUOUS, LayoutKind.SLICE_OFFSET):
        strides = _contiguous_strides(shape)
    elif layout == LayoutKind.STRIDED_GAP:
        pad = max(row_pad, 1)
        strides_list = [1] * ndim
        running = 1
        for i in range(ndim - 1, -1, -1):
            strides_list[i] = running
            dim_extent = shape[i] + (pad if i == ndim - 1 else 0)
            running *= dim_extent
        strides = tuple(strides_list)
    elif layout == LayoutKind.NON_UNIT_LAST_STRIDE:
        s = max(step, 2)
        strides_list = [1] * ndim
        running = s
        for i in range(ndim - 1, -1, -1):
            strides_list[i] = running
            running *= shape[i]
        strides = tuple(strides_list)
    elif layout == LayoutKind.TRANSPOSED:
        if ndim < 2:
            strides = _contiguous_strides(shape)
        else:
            d0, d1 = transpose_dims if transpose_dims is not None else (ndim - 2, ndim - 1)
            d0 = d0 % ndim
            d1 = d1 % ndim
            if d0 == d1:
                d0, d1 = ndim - 2, ndim - 1
            perm_shape = list(shape)
            perm_shape[d0], perm_shape[d1] = perm_shape[d1], perm_shape[d0]
            base_strides = list(_contiguous_strides(tuple(perm_shape)))
            base_strides[d0], base_strides[d1] = base_strides[d1], base_strides[d0]
            strides = tuple(base_strides)
    elif layout == LayoutKind.BROADCAST_ZERO_STRIDE:
        bdims = set(d % ndim for d in broadcast_dims) if broadcast_dims else {0}
        strides_list = [0] * ndim
        running = 1
        for i in range(ndim - 1, -1, -1):
            if i in bdims and shape[i] > 1:
                strides_list[i] = 0
            else:
                strides_list[i] = running
                running *= shape[i]
        strides = tuple(strides_list)
    elif layout == LayoutKind.OVERLAPPING_STRIDE:
        # Overlapping strides (e.g., stride=1 on outer dim while inner dim > 1)
        if ndim >= 2 and shape[-1] > 1:
            strides_list = list(_contiguous_strides(shape))
            strides_list[-2] = 1
            strides = tuple(strides_list)
        else:
            strides = _contiguous_strides(shape)
    else:
        raise ValueError(f"Unsupported layout kind: {layout}")

    max_span = sum((d - 1) * st for d, st in zip(shape, strides, strict=True))
    parent_numel = effective_offset + max_span + 1 + max(tail_canary, 0)
    return strides, effective_offset, parent_numel


def make_canary_buffer(
    logical_data: torch.Tensor,
    layout: LayoutKind,
    *,
    offset: int = 0,
    row_pad: int = 0,
    step: int = 1,
    head_canary: int = 16,
    tail_canary: int = 16,
    transpose_dims: tuple[int, int] | None = None,
    broadcast_dims: tuple[int, ...] = (),
) -> CanaryBuffer:
    """Place ``logical_data`` into a canary-guarded parent storage with ``layout``."""
    shape = tuple(logical_data.shape)
    dtype = logical_data.dtype
    device = logical_data.device

    strides, storage_offset, parent_numel = _compute_layout_geometry(
        shape,
        layout,
        offset=offset,
        row_pad=row_pad,
        step=step,
        head_canary=head_canary,
        tail_canary=tail_canary,
        transpose_dims=transpose_dims,
        broadcast_dims=broadcast_dims,
    )

    parent = torch.empty(parent_numel, dtype=dtype, device=device)
    fill_canary_pattern(parent)
    expected_parent_raw = _raw_view(parent).clone()

    view = torch.as_strided(parent, size=shape, stride=strides, storage_offset=storage_offset)

    # Populate view values safely even when strides contain 0 (broadcast) or overlap.
    if view.numel() > 0:
        if layout == LayoutKind.BROADCAST_ZERO_STRIDE and any(st == 0 for st in strides):
            # Take index 0 along every zero-stride dimension and copy only the unique slice.
            slices = tuple(0 if st == 0 else slice(None) for st in strides)
            view[slices].copy_(logical_data[slices])
        elif layout == LayoutKind.OVERLAPPING_STRIDE:
            # Fill underlying owned span deterministically from flat logical data.
            owned_tmp = compute_owned_indices(shape, strides, storage_offset, parent_numel, device)
            owned_pos = owned_tmp.nonzero(as_tuple=False).reshape(-1)
            flat_src = logical_data.contiguous().reshape(-1)
            if flat_src.numel() >= owned_pos.numel():
                parent[owned_pos] = flat_src[: owned_pos.numel()]
            else:
                repeats = (owned_pos.numel() + flat_src.numel() - 1) // flat_src.numel()
                parent[owned_pos] = flat_src.repeat(repeats)[: owned_pos.numel()]
        else:
            view.copy_(logical_data)

    owned_mask = compute_owned_indices(shape, strides, storage_offset, parent_numel, device)
    canary_mask = ~owned_mask

    buf = CanaryBuffer(
        parent=parent,
        view=view,
        expected_parent_raw=expected_parent_raw,
        canary_mask=canary_mask,
        owned_mask=owned_mask,
        expected_stride=tuple(int(s) for s in view.stride()),
        expected_offset=int(view.storage_offset()),
        expected_data_ptr=int(view.data_ptr()),
    )
    buf.assert_view_invariants()
    return buf


def make_empty_canary_output(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    *,
    head_canary: int = 16,
    tail_canary: int = 16,
    row_pad: int = 0,
) -> CanaryBuffer:
    """Allocate a canary-guarded output tensor for ``out=`` contract checks."""
    layout = (
        LayoutKind.STRIDED_GAP if (row_pad > 0 and len(shape) >= 2) else LayoutKind.SLICE_OFFSET
    )
    zeros = torch.zeros(shape, dtype=dtype, device=device)
    return make_canary_buffer(
        zeros,
        layout=layout,
        offset=0,
        row_pad=row_pad,
        head_canary=head_canary,
        tail_canary=tail_canary,
    )
