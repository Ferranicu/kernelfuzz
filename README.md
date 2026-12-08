# kernelfuzz

Self-differential GPU kernel and CUDA-Graph contract fuzzer for PyTorch, Triton, and CUDA kernels, with **zero reference implementation required**.

Drop `kernelfuzz` into CI to catch silent stride/offset/broadcast misreads, out-of-slice parent-buffer writes, storage aliasing bugs, FP16/BF16 accumulation overflows, CUDA-Graph stale pointers, and hidden host synchronizations. Every failure is automatically shrunk into a standalone Python reproducer with zero `kernelfuzz` imports.

## Contracts Checked

| Contract | Bug Class Caught | Mechanism |
| --- | --- | --- |
| `STRIDE_VIEW` | Contiguous assumptions, ignored `storage_offset`, non-unit last stride, broadcast stride-0 misreads | Self-differential comparison of canary-backed strided/sliced/transposed/broadcast views against `.contiguous().clone()` with pre-call stride/offset/`data_ptr` assertions |
| `CANARY_WRITE` | Out-of-slice head/tail writes, inter-row padding gap overwrites, zero-length OOB writes | Oversized parent storage filled with distinct quiet-NaN bit payloads (`0x7FC01337` / `0x7E37` / `0x7FC7`) verified bit-exact after synchronization |
| `INPUT_IMMUTABILITY` | Silent in-place mutation of read-only inputs (supports `mutates=True` and conditional `may_mutate=True`) | Pre/post raw bit-exact snapshot of owned logical elements |
| `ALIASING` | Corrupted output when inputs alias each other or `out=` aliases an input | Self-differential comparison against distinct non-aliased clones |
| `PRECISION_STABILITY` | FP16/BF16 reduction/accumulation overflow and NaN divergence | Self-differential FP32-upcast check with exact NaN/+Inf/-Inf mask equality and dynamic-range scaling |
| `CUDA_GRAPH` | Stale pointers after allocator churn + `torch.cuda.empty_cache()` + Small/Large-Pool poison reallocation, cached capture outputs, capture corruption | Real `torch.cuda.CUDAGraph` on CUDA (plus CPU graph-contract harness): warmup -> capture -> GC/`empty_cache()`/Small+Large-Pool `0xFF` poison -> 2-step static-input replay |
| `SYNC_TRAP` | Hidden host-device syncs breaking CUDA Graphs and throughput | Warmed up past cold Triton autotuning, then `torch.cuda.set_sync_debug_mode("error")` on CUDA + Python sync interceptor (`.item()`, `.tolist()`, `.numpy()`, `bool(t)`, `.cpu()`, `torch.cuda.synchronize()`) |

## Quickstart (Pytest / CI Integration)

```bash
uv sync  # or: pip install -e .
```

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
python scripts/colab_l4_audit.py --out-dir audit_out --targets liger,fla,torch --trials 50
```

Each OSS operator runs in an isolated child subprocess so sticky CUDA device faults cannot poison subsequent targets; active trials are persisted before kernel launch and retried once with `CUDA_LAUNCH_BLOCKING=1` on sticky CUDA faults.

## Verified Hardware Results (Google Colab NVIDIA L4)

### Environment

| Field | Value |
| --- | --- |
| GPU | `NVIDIA L4` (`sm_89`, 23034 MiB, driver `580.82.07`) |
| OS | `Linux-6.6.159+-x86_64-with-glibc2.39` |
| Python | `3.13.16` |
| PyTorch / CUDA | `2.14.1+cu130` (CUDA `13.0`) |
| Triton | `3.8.0` |
| `liger-kernel` | `0.8.6` |
| `flash-linear-attention` | `0.6.1` (`fla-core 0.6.1`) |

### Mutant Kill & Clean-Op Verification

| Suite | Environment | Result | Notes |
| --- | --- | --- | --- |
| CPU static checks + unit/regression tests (`scripts/doctor.py`) | Local CPU (Python 3.12) | **94/94 passed** | `ruff check`, `ruff format --check`, `mypy --strict`, CPU `pytest -m "not gpu"` |
| CPU torture mutants (`tests/test_torture_suite.py`) | Local CPU | **15/15 killed (100%)** | Stride/offset/broadcast misreads, head/tail/inter-row/zero-length canary writes, input mutation, aliasing, FP16 overflow, graph stale pointers, cached outputs, hidden host syncs |
| CPU clean PyTorch ops (`tests/test_clean_ops.py`) | Local CPU | **10/10 passed (0% FP)** | `F.silu`, `F.gelu`, `F.softmax`, `F.layer_norm`, `F.rms_norm`, `torch.matmul`, `F.linear`, `F.scaled_dot_product_attention`, `torch.add(out=...)`, `F.relu_` |
| GPU Triton + CUDA-Graph mutants (`pytest -m gpu`) | Colab NVIDIA L4 | **6/6 passed** (`8.07s`) | 4/4 GPU mutants killed (Triton bad-stride, Triton unmasked tail canary write, real `torch.cuda.CUDAGraph` stale pointer after Small+Large-Pool poison, CUDA hidden host sync) + 2/2 clean Triton ops (strided/masked + cold `@triton.autotune`) with 0% false positives |

### OSS Kernel Audit Results on NVIDIA L4 (`--trials 50`, 28 Operators)

Summary: **22/28 clean passes**, **6/28 real confirmed failures** (0% false positives; all 6 auto-shrunk reproducers verified in fresh subprocesses and independently confirmed from `/tmp` with zero `kernelfuzz` imports).

| Suite | Operator | Status | Trials | Classification / Details |
| --- | --- | --- | ---: | --- |
| `liger` | `LigerRMSNormFunction` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `liger` | `LigerLayerNormFunction` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `liger` | `LigerSiLUMulFunction` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `liger` | `LigerGELUMulFunction` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `liger` | `LigerRopeFunction` | **PASS** | 50 | Clean (`may_mutate=True`, including `B=0`) |
| `liger` | `LigerDyTFunction` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `liger` | `LigerCrossEntropyFunction` | **FAIL** | 6 | **New unreported bug**: `hidden_host_sync` via `target_mask.sum().item()` (`cross_entropy.py:404`) invalidates `torch.cuda.CUDAGraph` capture; also crashes on empty batch `N=0` (`cross_entropy.py:405`). Drafts: [liger_cross_entropy_cudagraph_sync.md](docs/findings/liger_cross_entropy_cudagraph_sync.md), [liger_empty_batch_crashes.md](docs/findings/liger_empty_batch_crashes.md) |
| `liger` | `LigerFusedLinearCrossEntropyFunction` | **FAIL** | 6 | **New unreported bug**: `hidden_host_sync` via `target_mask.sum().item()` (`fused_linear_cross_entropy.py:132`) invalidates `torch.cuda.CUDAGraph` capture; also raises `ZeroDivisionError` on empty batch `BT=0` (`fused_linear_cross_entropy.py:106`). Drafts: [liger_cross_entropy_cudagraph_sync.md](docs/findings/liger_cross_entropy_cudagraph_sync.md), [liger_empty_batch_crashes.md](docs/findings/liger_empty_batch_crashes.md) |
| `liger` | `LigerGroupNormFunction` | **FAIL** | 17 | **New unreported bug**: crashes on empty batch `B=0` (`RuntimeError: cannot reshape tensor of 0 elements into shape [0, 4, -1]` at `group_norm.py:212`, where `nn.GroupNorm` succeeds). Draft: [liger_empty_batch_crashes.md](docs/findings/liger_empty_batch_crashes.md). Passes 50/50 non-empty forward trials; backward `float16` hardcoded `tl.bfloat16` (`group_norm.py:258`) separately confirmed as known upstream `Liger-Kernel#1676` |
| `fla` | `fla.ops.utils.softmax_fwd` | **FAIL** | 1 | **Confirmed known bug (`fla#1768`)**: `RuntimeError` on transposed views and silent inter-row memory reads on strided-gap views (verified with finite `999.0` guards: `max_diff=0.2283`) |
| `fla` | `fla.ops.utils.logsumexp_fwd` | **FAIL** | 1 | **Confirmed known bug (`fla#1768`)**: silent out-of-slice memory reads on broadcast and strided-gap views (verified with finite `999.0` guards: `1002.71` vs expected `3.27`) |
| `fla` | `fla.ops.gla.chunk_gla` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.gla.fused_recurrent_gla` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.retention.chunk_retention` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.retention.fused_recurrent_retention` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.gated_delta_rule.chunk_gated_delta_rule` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.ops.simple_gla.chunk_simple_gla` | **PASS** | 50 | Clean across all contracts |
| `fla` | `fla.modules.rms_norm` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `fla` | `fla.modules.layer_norm` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `fla` | `fla.modules.l2_norm` | **PASS** | 50 | Clean across all contracts (including `B=0`) |
| `torch` | `torch.nn.functional.silu` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.nn.functional.gelu` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.nn.functional.softmax` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.nn.functional.layer_norm` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.nn.functional.rms_norm` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.matmul` | **PASS** | 50 | Clean across all contracts |
| `torch` | `torch.nn.functional.scaled_dot_product_attention` | **FAIL** | 2 | **Confirmed known bug (PyTorch 2.14.1, fixed on upstream `main`)**: `CUDA_ERROR_MISALIGNED_ADDRESS` on odd `storage_offset`, isolated and verified via `CUDA_LAUNCH_BLOCKING=1` |

<details>
<summary>Example auto-shrunk standalone reproducer (zero kernelfuzz imports)</summary>

Standalone `LigerGroupNorm` empty-batch reproducer (from [docs/findings/liger_empty_batch_crashes.md](docs/findings/liger_empty_batch_crashes.md), shrunk by `kernelfuzz` to `B=0`):

```python
import torch
import torch.nn as nn
from liger_kernel.transformers.group_norm import LigerGroupNorm

x_empty = torch.empty(0, 8, 4, device="cuda", dtype=torch.bfloat16)
assert nn.GroupNorm(4, 8, device="cuda", dtype=torch.bfloat16)(x_empty).shape == (0, 8, 4)

# Raises RuntimeError: cannot reshape tensor of 0 elements into shape [0, 4, -1]
LigerGroupNorm(num_channels=8, num_groups=4).to(device="cuda", dtype=torch.bfloat16)(x_empty)
```

</details>

## Development

```bash
uv sync --group dev
uv run python scripts/doctor.py
# On a CUDA host:
uv run pytest -m gpu
```
