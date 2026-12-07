---
name: verify-fuzzer
description: Verify kernelfuzz changes, run scripts/doctor.py, validate standalone reproducers in fresh subprocesses, and catch false passes in kernel fuzzing.
---

# verify-fuzzer

## Triggers (`situation -> action`)

- Before every commit or after editing `src/`, `tests/`, or `scripts/` -> run `uv run python scripts/doctor.py` and fix every failure.
- Adding or changing a fuzzer, canary check, CUDA Graph check, or shrinker -> run a standalone reproducer in a fresh Python subprocess to prove it fails on a known-bad kernel and passes on a reference kernel.
- A kernel unexpectedly passes fuzzing or a shrunk reproducer stops failing -> audit for false passes below before trusting the result.

## Verification Steps

1. **Run the mechanical verifier**
   ```bash
   uv run python scripts/doctor.py
   ```
   This runs `ruff check`, `ruff format --check`, `mypy`, and CPU `pytest -m "not gpu"`.
2. **Run GPU tests on a CUDA host**
   ```bash
   uv run pytest -m gpu
   ```
3. **Test standalone reproducers in fresh subprocesses**
   - Always execute generated or shrunk reproducers via a clean interpreter (`python repro.py`, not imported inside an existing pytest session) so CUDA context, caching allocator state, and autotune caches start fresh.
   - Re-run twice with fixed seeds to confirm determinism; use `CUDA_LAUNCH_BLOCKING=1` when isolating async CUDA faults.

## Watch Out for False Passes

- **Accidental `.contiguous()` or `.clone()`**: materializing a view silently erases non-contiguous strides, zero strides (broadcast), negative strides, or storage aliasing before the kernel sees the tensor. Assert `.stride()`, `.storage_offset()`, and `data_ptr()` right before the kernel call.
- **Skipping `torch.cuda.empty_cache()` or only poisoning one allocator pool**: PyTorch's `CUDACachingAllocator` splits allocations into a **Small Pool** (`< 1 MB`, carved from 2 MB slabs that `torch.cuda.empty_cache()` cannot unmap while any sibling small tensor lives in the slab) and a **Large Pool** (`>= 1 MB`), AND partitions free blocks by allocating stream. In CUDA Graph stale-pointer tests, large-only poison allocations never touch freed Small-Pool workspaces. After capture ends (`gc.collect()` + `torch.cuda.empty_cache()`), spray and `fill_(0xFF)` **both** Small-Pool blocks (`4 KB, 16 KB, 64 KB, 256 KB, 512 KB`, totaling several MB) and Large-Pool blocks (`2 MB, 8 MB`) on both the capture stream and the default stream, `torch.cuda.synchronize()`, release them, and call `torch.cuda.empty_cache()` again before replay.
- **Sticky CUDA context poisoning across targets**: fatal device faults such as `CUDA_ERROR_MISALIGNED_ADDRESS` (716), illegal memory access, or device-side asserts permanently poison the process's CUDA context so every subsequent kernel call fails with the same sticky error. Always isolate each OSS audit target in its own child subprocess, skip in-process shrinking after a sticky CUDA fault, and retry once with `CUDA_LAUNCH_BLOCKING=1` in a fresh subprocess to pinpoint the failing kernel cleanly.
- **Missing `torch.cuda.synchronize()`**: async kernel launches can let canary checks read stale memory or exit before a device-side assert fires. Synchronize before inspecting canary guard bands or timing/error checks.
- **Cold Triton autotuning inside `SyncTrap`**: `@triton.autotune` calls `triton.testing.do_bench -> synchronize()` on the first launch for a given shape/dtype/stride; always run 1 untrusted warmup call with identical shapes/dtypes/strides (and `torch.cuda.synchronize()` on CUDA) before enabling `SyncTrap`, including in emitted `hidden_host_sync` standalone reproducers.
- **Over-loose or NaN-hiding comparisons**: avoid blanket high `atol`/`rtol` or `equal_nan=True` without checking where NaN/Inf first appeared; compare both values and exact finiteness/NaN masks.
- **Contaminated allocator or cache state**: Triton autotune caches and PyTorch allocator warmups can mask first-launch or address-dependent bugs—always verify in a fresh subprocess.
