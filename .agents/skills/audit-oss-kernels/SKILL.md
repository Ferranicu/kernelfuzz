---
name: audit-oss-kernels
description: Run kernelfuzz on Colab L4 against real OSS kernel repos (Liger-Kernel, flash-linear-attention, vLLM) and verify bugs standalone outside kernelfuzz before reporting.
---

# audit-oss-kernels

## Triggers (`situation -> action`)

- Starting a kernel audit session on Google Colab L4 -> preserve Colab's CUDA/PyTorch/Triton stack and record exact environment versions first.
- Auditing `Liger-Kernel`, `flash-linear-attention`, or `vLLM` kernels -> target high-risk entrypoints with contract, canary, and CUDA Graph fuzzing, then shrink any hit.
- Found a candidate kernel bug -> rewrite and reproduce it in a fresh subprocess with zero `kernelfuzz` imports before filing an upstream issue.

## 1. Colab L4 Setup (Keep CUDA Stack Intact)

- Never reinstall or pin `torch` or `triton` on Colab. Install `kernelfuzz` without overriding preinstalled packages:
  ```bash
  pip install --no-deps -e /path/to/kernelfuzz
  ```
- Capture the exact environment header for every run:
  ```bash
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name(0))"
  ```
- Clone the target repo (`Liger-Kernel`, `flash-linear-attention`, or `vLLM`) and record `git rev-parse HEAD` before fuzzing.

## 2. Targeted Fuzzing Playbook

- **Liger-Kernel**: fused RMSNorm, LayerNorm, RoPE, SwiGLU, CrossEntropy, FusedLinearCrossEntropy — stress non-contiguous last/inner dims, sliced batch views, large/odd hidden dims (non-power-of-two, >64K), `bf16`/`fp16`/`fp32`, and `ignore_index` / empty-mask edge cases.
- **flash-linear-attention (`fla`)**: chunk/fused recurrent kernels (GLA, Mamba/DeltaNet, RetNet) — stress unaligned sequence lengths, varlen/cu_seqlens boundaries, head-dim padding edges, non-contiguous `(B, T, H, D)` transposes, and backward pass canary corruption.
- **vLLM**: custom Triton/CUDA attention, quantization, activation, and RoPE ops — stress PagedAttention block-table boundaries, split-K/decode shapes, non-contiguous KV-cache strides, and CUDA Graph capture/replay with freed/reallocated scratch tensors.
- Run all three oracles where applicable:
  1. Self-differential contract check (view/stride/slice/clone equivalence against eager PyTorch or contiguous self-reference).
  2. Canary guard bands around output and in-place buffers (synchronized before check).
  3. CUDA Graph capture -> `del` + `torch.cuda.empty_cache()` + poison allocation -> replay.
- Shrink every hit to the smallest shape, simplest strides, and shortest call sequence.

## 3. Mandatory Independent Verification Before Reporting

1. **Strip `kernelfuzz` completely**: write a single standalone `repro.py` importing only `torch` and the target library.
2. **Run in a fresh subprocess**: `python repro.py` (and `CUDA_LAUNCH_BLOCKING=1 python repro.py` for CUDA faults) must fail deterministically.
3. **Rule out false positives**: confirm input contracts/docs in the upstream repo do not explicitly forbid the tested layout/dtype, and verify whether eager PyTorch produces the expected result.
4. **Check upstream status**: search open/closed issues and recent commits on the target repo for the exact op/error before opening an issue with environment info, commit SHA, minimal `repro.py`, and observed vs. expected output.
