"""Pytest plugin exposing kernelfuzz CLI options, fixtures, and assertion helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelfuzz.runner import assert_kernel_contracts
from kernelfuzz.spec import FuzzConfig

__all__ = [
    "assert_kernel_contracts",
    "kernelfuzz_config",
    "kernelfuzz_repro_dir",
    "pytest_addoption",
]


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register kernelfuzz CLI options with pytest."""
    group = parser.getgroup("kernelfuzz", "GPU kernel & CUDA-Graph contract fuzzing")
    group.addoption(
        "--kernelfuzz-seed",
        action="store",
        type=int,
        default=0,
        help="Deterministic base RNG seed for kernelfuzz trials (default: 0).",
    )
    group.addoption(
        "--kernelfuzz-trials",
        action="store",
        type=int,
        default=30,
        help="Number of fuzz trials per kernel (default: 30).",
    )
    group.addoption(
        "--kernelfuzz-device",
        action="store",
        type=str,
        default="cpu",
        help="Target device for kernelfuzz fixture: 'cpu' or 'cuda' (default: 'cpu').",
    )
    group.addoption(
        "--kernelfuzz-repro-dir",
        action="store",
        type=str,
        default=None,
        help="Optional directory to write standalone reproducer scripts on failure.",
    )


@pytest.fixture
def kernelfuzz_config(request: pytest.FixtureRequest) -> FuzzConfig:
    """Return a ``FuzzConfig`` configured from pytest CLI flags."""
    return FuzzConfig(
        trials=int(request.config.getoption("--kernelfuzz-trials")),
        seed=int(request.config.getoption("--kernelfuzz-seed")),
        device=str(request.config.getoption("--kernelfuzz-device")),
    )


@pytest.fixture
def kernelfuzz_repro_dir(request: pytest.FixtureRequest) -> Path | None:
    """Return the optional reproducer output directory configured via CLI."""
    raw = request.config.getoption("--kernelfuzz-repro-dir")
    return Path(str(raw)) if raw else None
