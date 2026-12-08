# Draft Issue: Empty-Batch (`N=0` / `B=0`) Crashes in `LigerGroupNorm`, `LigerCrossEntropyLoss`, and `LigerFusedLinearCrossEntropyLoss`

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

Passing a zero-length batch (`batch_size == 0` or `BT == 0`) crashes three core `liger-kernel` operators (`LigerGroupNorm`, `LigerCrossEntropyLoss`, and `LigerFusedLinearCrossEntropyLoss`), whereas PyTorch's eager `nn.GroupNorm` / `nn.CrossEntropyLoss` / `F.cross_entropy` and 11 other Liger operators (`LigerRMSNormFunction`, `LigerLayerNormFunction`, `LigerSiLUMulFunction`, `LigerGELUMulFunction`, `LigerRopeFunction`, `LigerDyTFunction`, `LigerSoftmaxFunction`, `LigerSparsemaxFunction`, `LigerPolyNormFunction`, `LigerReLUSquaredFunction`, `LigerFusedAddRMSNormFunction`) handle empty batches cleanly.

Empty batches arise in practice under sequence-parallel/MoE token routing, dynamic filtering, and distributed micro-batching.

## Minimal Standalone Reproducer

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss, LigerFusedLinearCrossEntropyLoss
from liger_kernel.transformers.group_norm import LigerGroupNorm

x_empty = torch.empty(0, 8, 4, device="cuda", dtype=torch.bfloat16)
assert nn.GroupNorm(4, 8, device="cuda", dtype=torch.bfloat16)(x_empty).shape == (0, 8, 4)
try:
    LigerGroupNorm(num_channels=8, num_groups=4).to(device="cuda", dtype=torch.bfloat16)(x_empty)
except Exception as exc:
    print("LigerGroupNorm:", type(exc).__name__, exc)

logits_empty = torch.empty(0, 16, device="cuda", dtype=torch.bfloat16)
target_empty = torch.empty(0, device="cuda", dtype=torch.int64)
assert torch.isnan(nn.CrossEntropyLoss()(logits_empty, target_empty))
try:
    LigerCrossEntropyLoss()(logits_empty, target_empty)
except Exception as exc:
    print("LigerCrossEntropyLoss:", type(exc).__name__, exc)

h_empty = torch.empty(0, 16, device="cuda", dtype=torch.bfloat16)
w = torch.randn(32, 16, device="cuda", dtype=torch.bfloat16)
assert torch.isnan(F.cross_entropy(h_empty @ w.T, target_empty))
try:
    LigerFusedLinearCrossEntropyLoss()(w, h_empty, target_empty)
except Exception as exc:
    print("LigerFusedLinearCrossEntropyLoss:", type(exc).__name__, exc)
```

## Observed vs Expected Output

Observed on NVIDIA L4 (`liger-kernel==0.8.6`):

```text
LigerGroupNorm: RuntimeError cannot reshape tensor of 0 elements into shape [0, 4, -1] because the unspecified dimension size -1 can be any value and is ambiguous
LigerCrossEntropyLoss: RuntimeError max(): Expected reduction dim to be specified for input.numel() == 0. Specify the reduction dim with the 'dim' argument.
LigerFusedLinearCrossEntropyLoss: ZeroDivisionError integer division or modulo by zero
```

Expected (matching PyTorch `nn.GroupNorm` and `nn.CrossEntropyLoss`):

- `LigerGroupNorm` returns an empty tensor of shape `(0, 8, 4)`.
- `LigerCrossEntropyLoss` and `LigerFusedLinearCrossEntropyLoss` return `tensor(nan)` for `reduction="mean"` (or `tensor(0.0)` for `reduction="sum"`, empty `(0,)` for `reduction="none"`), matching PyTorch `F.cross_entropy`.

## Root Cause in Installed Source (`liger-kernel 0.8.6`)

1. **`liger_kernel/ops/group_norm.py:212`** (`group_norm_forward`, and similarly `group_norm_backward` at line `247`):
   ```python
   X = X.view(batch_size, num_groups, -1).contiguous()
   ```
   When `batch_size == 0`, `-1` is ambiguous in `Tensor.view` and raises `RuntimeError`. Passing the explicit flattened size `channels_per_group * math.prod(shape[2:])` or returning early when `batch_size == 0` avoids the crash.

2. **`liger_kernel/ops/cross_entropy.py:405-408`** (`cross_entropy_forward`):
   ```python
   assert (target * target_mask).max() < _input.shape[-1], (
       f"Target {target.max()} is out of bounds. Expected < {_input.shape[-1]}"
   )
   assert (target * target_mask).min() >= 0, f"Target {target.min()} is out of bounds. Expected >= 0"
   ```
   When `target.numel() == 0`, calling `.max()` / `.min()` without a dim raises `RuntimeError`. Guarding the assertion on `n_non_ignore > 0` (or `target.numel() > 0`) handles empty inputs cleanly.

3. **`liger_kernel/ops/fused_linear_cross_entropy.py:104-106`** (`fused_linear_cross_entropy_forward`):
   ```python
   chunk_size = triton.next_power_of_2(triton.cdiv(BT, inc_factor))
   chunk_size = min(chunk_size, BT)
   num_chunks = triton.cdiv(BT, chunk_size)
   ```
   When `BT == 0`, `chunk_size` becomes `0`, and `triton.cdiv(0, 0)` divides by zero (`ZeroDivisionError`). Handling `BT == 0` with an early return before chunk computation prevents the crash.
