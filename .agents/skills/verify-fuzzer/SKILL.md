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
- **Skipping `torch.cuda.empty_cache()` / memory reuse**: in CUDA Graph stale-pointer tests, freed buffers often keep their old bytes until the caching allocator recycles or releases them. Call `del` -> `gc.collect()` -> `torch.cuda.empty_cache()` and allocate overwriting poison tensors before replaying the graph.
- **Missing `torch.cuda.synchronize()`**: async kernel launches can let canary checks read stale memory or exit before a device-side assert fires. Synchronize before inspecting canary guard bands or timing/error checks.
- **Over-loose or NaN-hiding comparisons**: avoid blanket high `atol`/`rtol` or `equal_nan=True` without checking where NaN/Inf first appeared; compare both values and exact finiteness/NaN masks.
- **Contaminated allocator or cache state**: Triton autotune caches and PyTorch allocator warmups can mask first-launch or address-dependent bugs—always verify in a fresh subprocess.
