# kernelfuzz

Self-differential contract fuzzer, canary-buffer corruption detector, CUDA Graph stale-pointer fuzzer, and minimal-reproducer shrinker for PyTorch, Triton, and CUDA kernels.

## Development

```bash
uv sync --group dev
uv run python scripts/doctor.py
```

GPU tests are marked with `@pytest.mark.gpu` and excluded from `scripts/doctor.py`. Run them on a CUDA machine with:

```bash
uv run pytest -m gpu
```

`torch` and `triton` are intentionally unpinned so Colab and local CUDA stacks stay intact.
