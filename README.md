# kernelfuzz

Self-differential GPU kernel & CUDA-Graph contract fuzzer for PyTorch, Triton, and CUDA kernels — **zero reference implementation required**.

Drop `kernelfuzz` into CI to catch silent stride/offset/broadcast misreads, out-of-slice parent-buffer writes, storage aliasing bugs, FP16/BF16 accumulation overflows, CUDA-Graph stale pointers, and hidden host synchronizations — and automatically shrink every hit into a 20–40 line standalone Python reproducer with zero `kernelfuzz` imports.

## Contracts Checked (Zero Reference Implementation Required)

| Contract | Bug Class Caught | Mechanism |
| --- | --- | --- |
| `STRIDE_VIEW` | Contiguous assumptions, ignored `storage_offset`, non-unit last stride, broadcast stride-0 misreads | Self-differential comparison of canary-backed strided/sliced/transposed/broadcast views against `.contiguous().clone()` with pre-call stride/offset/`data_ptr` assertions |
| `CANARY_WRITE` | Out-of-slice head/tail writes, inter-row padding gap overwrites, zero-length OOB writes (e.g. `vllm#69663`, `vllm#70758`) | Oversized parent storage filled with distinct quiet-NaN bit payloads (`0x7FC01337` / `0x7E37` / `0x7FC7`) verified bit-exact after synchronization |
| `INPUT_IMMUTABILITY` | Silent in-place mutation of read-only inputs | Pre/post raw bit-exact snapshot of owned logical elements |
| `ALIASING` | Corrupted output when inputs alias each other or `out=` aliases an input | Self-differential comparison against distinct non-aliased clones |
| `PRECISION_STABILITY` | FP16/BF16 reduction/accumulation overflow & NaN divergence | Self-differential FP32-upcast check with exact NaN/+Inf/-Inf mask equality |
| `CUDA_GRAPH` | Stale pointers after allocator churn + `torch.cuda.empty_cache()` + poison reallocation (e.g. `sglang#50149`), cached capture outputs, capture corruption | Real `torch.cuda.CUDAGraph` on CUDA (plus CPU graph-contract harness): warmup -> capture -> GC/`empty_cache()`/NaN poison -> 2-step static-input replay |
| `SYNC_TRAP` | Hidden host-device syncs breaking CUDA Graphs & throughput | `torch.cuda.set_sync_debug_mode("error")` on CUDA + Python sync interceptor (`.item()`, `.tolist()`, `.numpy()`, `bool(t)`, `.cpu()`, `torch.cuda.synchronize()`) |

## Quickstart (Pytest / CI Integration)

```python
import torch
from kernelfuzz import DimSpec, FuzzConfig, KernelSpec, TensorSpec, assert_kernel_contracts

spec = KernelSpec(
    name="my_rms_norm",
    inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32, torch.float16, torch.bfloat16)),),
    dim_specs={"M": DimSpec("M", 1, 65), "N": DimSpec("N", 2, 65)},
    target_import="my_pkg.kernels:my_rms_norm",
)


def test_my_rms_norm_contracts(kernelfuzz_config: FuzzConfig) -> None:
    assert_kernel_contracts(my_rms_norm, spec, config=kernelfuzz_config)
```

`kernelfuzz` registers a `pytest11` plugin automatically:

```bash
pytest --kernelfuzz-seed=42 --kernelfuzz-trials=50 --kernelfuzz-device=cuda --kernelfuzz-repro-dir=repros/
```

## CLI

```bash
# Fuzz any importable callable (`module:callable`)
uv run kernelfuzz run torch.nn.functional:silu --trials 30 --seed 0 --out-dir repros/

# Audit installed OSS ops (torch.nn.functional, liger_kernel, fla) and write Markdown report
uv run kernelfuzz audit --targets torch,liger,fla --device auto --out-dir audit_out/

# AST-check zero kernelfuzz imports and run a standalone reproducer in fresh subprocesses
uv run kernelfuzz verify-repro repros/repro_my_op.py --repeat 2
```

## Single-Command Colab L4 Runner

`torch` and `triton` are intentionally unpinned in `pyproject.toml` so Colab's CUDA stack stays intact. On a Colab L4 runtime:

```bash
pip install --no-deps -e .
python scripts/colab_l4_audit.py --out-dir audit_out
```

This records the exact GPU/driver/PyTorch/Triton environment header, runs `pytest -m gpu` (Triton + real `torch.cuda.CUDAGraph` mutants), audits installed OSS operators (`torch.nn.functional`, `liger_kernel`, `fla`), saves any shrunk standalone reproducers, and writes `audit_out/audit_report.md`.

## Local Verification Status

- **CPU Verification (`uv run python scripts/doctor.py`)**: Passing (`ruff check`, `ruff format --check`, `mypy --strict`, CPU `pytest -m "not gpu"`).
  - **CPU Torture Suite**: 15/15 realistic seeded kernel bugs killed (100% kill rate) across stride/offset/broadcast misreads, head/tail/inter-row/zero-length canary writes, input mutation, aliasing, FP16 overflow, graph stale pointers, cached capture outputs, and hidden host syncs.
  - **Clean PyTorch Ops**: 10/10 real PyTorch ops (`F.silu`, `F.gelu`, `F.softmax`, `F.layer_norm`, `F.rms_norm`, `torch.matmul`, `F.linear`, `F.scaled_dot_product_attention`, `torch.add(out=...)`, `F.relu_`) pass all contracts with 0% false positives.
  - **Standalone Reproducers**: Verified via Python AST (0 `kernelfuzz` imports), 20–40 line compactness, strict element reduction from shrinking, and deterministic reproduction in fresh Python subprocesses.
- **Colab L4 GPU & External OSS Audit (`pytest -m gpu`, `liger_kernel`, `fla`)**: **Pending** execution on a CUDA/Colab L4 host (5 `@pytest.mark.gpu` Triton/CUDA-Graph tests and `scripts/colab_l4_audit.py` are implemented and lint/typechecked, awaiting L4 run).

## Development

```bash
uv sync --group dev
uv run python scripts/doctor.py
# On a CUDA host:
uv run pytest -m gpu
```
