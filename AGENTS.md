# AGENTS.md

`kernelfuzz` is a Python 3.12 library for fuzzing PyTorch/Triton/CUDA kernels (self-differential contract fuzzing, canary-buffer corruption detection, CUDA Graph stale-pointer fuzzing, and minimal-reproducer shrinking).

## Commands

- Sync dev environment: `uv sync --group dev`
- Verify everything (ruff, mypy, CPU pytest): `uv run python scripts/doctor.py`
- Run GPU tests (on CUDA host): `uv run pytest -m gpu`

## Operating Rules

1. **Evidence before confidence.** Run checks and standalone reproducers; observe actual output before claiming a fix or a bug. Never infer kernel behavior from reading code alone.
2. **Every recurring mistake becomes a mechanical rule.** When a bug or review issue repeats, encode it as a ruff/mypy setting, a `scripts/doctor.py` check, or a regression test—not more prose.
3. **Green `scripts/doctor.py` before every commit.** Never commit with failing lint, format, typecheck, or CPU tests.
4. **Granular Conventional Commits.** One logical change per commit (`feat:`, `fix:`, `test:`, `refactor:`, `chore:`, `docs:`).
5. **Keep `torch` and `triton` unpinned.** Never add version pins for `torch` or `triton` in `pyproject.toml`; Google Colab's CUDA stack must stay intact.
6. **Mark GPU tests.** Every test requiring CUDA must carry `@pytest.mark.gpu` so CPU-only `scripts/doctor.py` stays fast and reliable.

## Skills (`situation -> action`)

- Finishing changes, validating a fuzzer check, or confirming a shrunk reproducer -> read `.agents/skills/verify-fuzzer/SKILL.md`.
- Auditing external PyTorch/Triton/CUDA kernel repos on Colab L4 or preparing an upstream bug report -> read `.agents/skills/audit-oss-kernels/SKILL.md`.
