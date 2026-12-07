"""15 realistic seeded CPU kernel bugs covering every kernelfuzz bug class.

Every mutant uses zero-copy storage views (``untyped_storage``) to faithfully
reproduce real C++/CUDA/Triton raw-pointer, stride, canary, aliasing,
low-precision accumulation, graph stale-pointer, and hidden-sync bugs without
requiring a GPU and without undefined-behavior segfaults.
"""

from __future__ import annotations

import weakref

import torch


def _flat_storage(x: torch.Tensor) -> torch.Tensor:
    """Zero-copy 1D tensor over ``x``'s full underlying storage (simulates raw data_ptr)."""
    storage = x.untyped_storage()
    n_elems = storage.nbytes() // x.element_size()
    return torch.empty(0, dtype=x.dtype, device=x.device).set_(storage, 0, (n_elems,), (1,))


# 1. Assumes contiguous row-major storage from storage_offset (ignores stride(0)/transposes).
def mutant_contiguous_row_stride(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    flat = _flat_storage(x)
    off = int(x.storage_offset())
    if off + x.numel() > flat.numel():
        return torch.full_like(x, float("nan"))
    raw = flat[off : off + x.numel()].reshape(x.shape)
    return raw * 2.0 + 1.0


# 2. Ignores tensor.storage_offset() and reads starting from storage[0] (reads head canary).
def mutant_ignore_storage_offset(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    flat = _flat_storage(x)
    misread = torch.as_strided(flat, size=x.shape, stride=x.stride(), storage_offset=0)
    return misread * 2.0


# 3. Assumes inner-most stride(-1) == 1 (breaks on x[..., ::2] and transposed views).
def mutant_ignore_last_dim_stride(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0 or x.ndim == 0:
        return x.clone()
    flat = _flat_storage(x)
    off = int(x.storage_offset())
    strides = list(int(s) for s in x.stride())
    strides[-1] = 1
    bad_view = torch.as_strided(flat, size=x.shape, stride=tuple(strides), storage_offset=off)
    return bad_view + 0.5


# 4. Ignores stride-0 broadcast dimension, advancing pointer as if stride were contiguous.
def mutant_ignore_broadcast_stride(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0 or not any(int(s) == 0 for s in x.stride()):
        return x * 1.5
    flat = _flat_storage(x)
    off = int(x.storage_offset())
    # Treat zero-stride dims as having stride equal to trailing product -> walks into canary!
    strides = list(int(s) for s in x.stride())
    running = 1
    for i in range(x.ndim - 1, -1, -1):
        if strides[i] == 0:
            strides[i] = running
        running *= max(x.shape[i], 1)
    max_needed = off + sum((d - 1) * s for d, s in zip(x.shape, strides, strict=True)) + 1
    if max_needed <= flat.numel():
        bad = torch.as_strided(flat, size=x.shape, stride=tuple(strides), storage_offset=off)
        return bad * 1.5
    return torch.full_like(x, float("nan"))


# 5. Out-of-slice tail canary write (like vllm#69663 vectorized store spilling past slice end).
def mutant_out_of_slice_tail_write(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    res = x * 2.0
    if out is None:
        return res
    out.copy_(res)
    if out.numel() > 0:
        flat = _flat_storage(out)
        last_idx = int(out.storage_offset()) + sum(
            (d - 1) * int(s) for d, s in zip(out.shape, out.stride(), strict=True)
        )
        if last_idx + 1 < flat.numel():
            flat[last_idx + 1] = 0.0
    return out


# 6. Out-of-slice head canary write (like vllm#70758 writing before storage_offset).
def mutant_out_of_slice_head_write(x: torch.Tensor) -> torch.Tensor:
    x.mul_(2.0)
    off = int(x.storage_offset())
    if x.numel() > 0 and off > 0:
        flat = _flat_storage(x)
        flat[off - 1] = 0.0
    return x


# 7. Inter-row padding gap write in 2D strided-gap view (logical output is 100% right!).
def mutant_inter_row_gap_write(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    res = x + 1.0
    if out is None:
        return res
    out.copy_(res)
    if out.ndim >= 2 and out.numel() > 0:
        row_stride = int(out.stride(-2))
        cols = int(out.shape[-1])
        if row_stride > cols and int(out.stride(-1)) == 1:
            flat = _flat_storage(out)
            gap_idx = int(out.storage_offset()) + cols
            if gap_idx < flat.numel():
                # Overwrite gap canary with canonical NaN (tests bit-exact canary check too!).
                flat[gap_idx] = float("nan")
    return out


# 8. Zero-length OOB write: forgets `if numel == 0: return` and writes element 0 into canary.
def mutant_zero_length_oob_write(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        flat = _flat_storage(x)
        off = int(x.storage_offset())
        if off < flat.numel():
            flat[off] = 0.0
        return x
    return x.relu_()


# 9. Silent read-only input mutation: returns exact answer while mutating input in-place.
def mutant_silent_input_mutation(x: torch.Tensor) -> torch.Tensor:
    out = x * 2.0 + 3.0
    if x.numel() > 0:
        # Silently corrupts first element of supposedly read-only input!
        flat_idx = (0,) * x.ndim
        x[flat_idx] = x[flat_idx] + 1.0
    return out


# 10. Aliasing out= corruption: writes intermediate into `out` before reading second input `y`.
def mutant_aliasing_out_corruption(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        return x * 2.0 + y * 3.0
    # Bug: clobbers `out` with `x * 2` BEFORE reading `y`; breaks whenever `out` aliases `y`!
    out.copy_(x)
    out.mul_(2.0)
    out.add_(y * 3.0)
    return out


# 11. Aliasing input-pair corruption: mutates `x` temporarily before reading `y`.
def mutant_aliasing_input_pair_corruption(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0 or any(int(s) == 0 for s in x.stride()):
        return x * 2.0 + y
    # Bug: temporarily scales `x` in-place to avoid allocating a temp, then restores `x`.
    # Passes immutability check when x != y, but corrupts `y` when x and y alias!
    x.mul_(2.0)
    result = x + y
    x.mul_(0.5)
    return result


# 12. FP16 accumulation overflow (RMSNorm that squares x in fp16 instead of fp32).
def mutant_fp16_overflow_accumulator(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    # Bug: computes `x * x` in native low precision (fp16 overflows at sqrt(65504) ~= 256!).
    mean_sq = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean_sq + 1e-6)


# 13. Graph stale-pointer mutant (sglang#50149 CPU model): binds non-owning weakref to
# ephemeral workspace on capture; after gc.collect() + churn/poison, replay reads NaN!
_STALE_WS_MAP: dict[tuple[int, int], weakref.ref[torch.Tensor]] = {}


def mutant_graph_stale_pointer(x: torch.Tensor) -> torch.Tensor:
    key = (id(x), int(x.data_ptr()))
    if key not in _STALE_WS_MAP:
        ws = torch.ones_like(x)
        _STALE_WS_MAP[key] = weakref.ref(ws)
        weakref.finalize(x, _STALE_WS_MAP.pop, key, None)
        return x + ws

    ws_live = _STALE_WS_MAP[key]()
    if ws_live is None:
        # Simulates dereferencing freed workspace overwritten by NaN poison!
        return x + float("nan")
    return x + ws_live


# 14. Graph cached-capture-output mutant: memoizes output by data_ptr(), returning stale
# Replay 1 output when static input buffer is updated in-place before Replay 2.
_PTR_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def mutant_graph_cached_capture_output(x: torch.Tensor) -> torch.Tensor:
    key = (id(x), int(x.data_ptr()))
    if key not in _PTR_CACHE:
        _PTR_CACHE[key] = (x * 2.0 + 1.0).clone()
        weakref.finalize(x, _PTR_CACHE.pop, key, None)
    return _PTR_CACHE[key]


# 15. Hidden host sync mutant: calls `.item()` on tensor inside the kernel.
def mutant_hidden_host_sync(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return x.clone()
    scale = 2.0 if float(x.sum().item()) >= 0.0 else 2.0
    return x * scale
