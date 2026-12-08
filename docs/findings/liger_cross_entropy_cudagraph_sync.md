# Draft Issue: Unconditional `.item()` Host Sync in `LigerCrossEntropyLoss` and `LigerFusedLinearCrossEntropyLoss` Breaks `torch.cuda.CUDAGraph` Capture

Target repository: `linkedin/Liger-Kernel`
Status: Draft saved locally for review (not filed automatically).

## Environment

- GPU: `NVIDIA L4` (`sm_89`, 23034 MiB, driver `580.82.07`)
- OS: `Linux-6.6.159+-x86_64-with-glibc2.39`
- Python: `3.13.16`
- PyTorch: `2.14.1+cu130` (CUDA `13.0`)
- Triton: `3.8.0`
- `liger-kernel`: `0.8.6`

## Summary

Both `LigerCrossEntropyLoss` (`LigerCrossEntropyFunction`) and `LigerFusedLinearCrossEntropyLoss` (`LigerFusedLinearCrossEntropyFunction`) unconditionally execute a device-to-host synchronization via `target_mask.sum().item()` on every forward call. This prevents capturing either loss inside a `torch.cuda.CUDAGraph` (unlike `torch.nn.functional.cross_entropy`, which captures and replays cleanly) and stalls the GPU pipeline on every training step.

## Minimal Standalone Reproducer

```python
import torch
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss, LigerFusedLinearCrossEntropyLoss

logits = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
h = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
w = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
target = torch.randint(0, 32, (4,), device="cuda", dtype=torch.int64)

# Warmup all kernels before CUDA Graph capture
_ = F.cross_entropy(logits, target)
_ = LigerCrossEntropyLoss()(logits, target)
_ = LigerFusedLinearCrossEntropyLoss()(w, h, target)
torch.cuda.synchronize()

g_pt = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_pt):
    out_pt = F.cross_entropy(logits, target)
g_pt.replay()
torch.cuda.synchronize()
print("PyTorch F.cross_entropy CUDAGraph: OK", round(out_pt.item(), 4))

for name, fn in [
    ("LigerCrossEntropyLoss", lambda: LigerCrossEntropyLoss()(logits, target)),
    ("LigerFusedLinearCrossEntropyLoss", lambda: LigerFusedLinearCrossEntropyLoss()(w, h, target)),
]:
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            _ = fn()
        print(f"{name} CUDAGraph: OK")
    except Exception as exc:
        print(f"{name} CUDAGraph:", type(exc).__name__, str(exc).splitlines()[0])
```

## Observed vs Expected Output

Observed on NVIDIA L4 (`liger-kernel==0.8.6`):

```text
PyTorch F.cross_entropy CUDAGraph: OK 4.4062
LigerCrossEntropyLoss CUDAGraph: AcceleratorError CUDA error: operation failed due to a previous error during capture
LigerFusedLinearCrossEntropyLoss CUDAGraph: AcceleratorError CUDA error: operation failed due to a previous error during capture
```

Expected:

Both `LigerCrossEntropyLoss` and `LigerFusedLinearCrossEntropyLoss` should support `torch.cuda.CUDAGraph` capture without host-device synchronization, matching `torch.nn.functional.cross_entropy`.

## Root Cause in Installed Source (`liger-kernel 0.8.6`)

1. **`liger_kernel/ops/cross_entropy.py:403-408`** (`cross_entropy_forward`):
   ```python
   target_mask = target != ignore_index
   n_non_ignore = target_mask.sum().item()
   assert (target * target_mask).max() < _input.shape[-1], ...
   assert (target * target_mask).min() >= 0, ...
   ```
   Line `404` calls `.item()` unconditionally (and lines `405`/`408` also trigger host syncs via `assert` on GPU scalar booleans, plus lines `416-417` call `.item()` when `weight is not None`).

2. **`liger_kernel/ops/fused_linear_cross_entropy.py:130-132`** (`fused_linear_cross_entropy_forward`):
   ```python
   # TODO: evaluate how CUDA synchronization caused by .item() affects the speed
   total_n_non_ignore = target_mask.sum().item()
   ```
   Lines `132` (and `141`/`143` when `ce_weight is not None`) copy the scalar sum back to the host. Passing `n_non_ignore` as a 0-D device tensor pointer into the Triton kernels (or dividing on-device after reduction, as in PyTorch's `F.cross_entropy`) eliminates the host sync and enables CUDA Graph capture.
