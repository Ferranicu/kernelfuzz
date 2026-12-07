"""Tests for CLI commands, pytest plugin fixtures, and OSS audit reporting."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from kernelfuzz import FuzzConfig, assert_kernel_contracts
from kernelfuzz.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_pytest_plugin_fixture_available(kernelfuzz_config: FuzzConfig) -> None:
    assert isinstance(kernelfuzz_config, FuzzConfig)
    assert kernelfuzz_config.trials > 0
    assert kernelfuzz_config.device == "cpu"


def test_cli_run_passes_on_clean_op() -> None:
    code = cli_main(["run", "torch.nn.functional:silu", "--trials", "10", "--seed", "0"])
    assert code == 0


def test_cli_run_catches_mutant_and_writes_verifiable_repro(tmp_path: Path) -> None:
    code = cli_main(
        [
            "run",
            "tests.mutants.cpu_mutants:mutant_contiguous_row_stride",
            "--trials",
            "15",
            "--seed",
            "5",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 1
    repros = list(tmp_path.glob("repro_*.py"))
    assert len(repros) == 1

    verify_code = cli_main(["verify-repro", str(repros[0]), "--repeat", "2"])
    assert verify_code == 0


def test_cli_audit_runs_torch_and_writes_markdown_report(tmp_path: Path) -> None:
    code = cli_main(
        [
            "audit",
            "--targets",
            "torch,liger,fla",
            "--device",
            "cpu",
            "--trials",
            "10",
            "--seed",
            "0",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert code == 0
    report_md = tmp_path / "audit_report.md"
    assert report_md.exists()
    text = report_md.read_text(encoding="utf-8")
    assert "# kernelfuzz Audit Report" in text
    assert "torch.nn.functional.silu" in text
    assert "liger" in text
    assert "fla" in text


def test_colab_l4_runner_dry_run_on_cpu(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_l4_audit.py"),
            "--allow-cpu",
            "--trials",
            "8",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert (tmp_path / "audit_report.md").exists()


def test_assert_kernel_contracts_saves_repro_on_failure(tmp_path: Path) -> None:
    from kernelfuzz import DimSpec, KernelSpec, TensorSpec
    from tests.mutants.cpu_mutants import mutant_hidden_host_sync

    spec = KernelSpec(
        name="mutant_hidden_host_sync",
        inputs=(TensorSpec("x", ("M", "N")),),
        dim_specs={"M": DimSpec("M", 1, 17), "N": DimSpec("N", 1, 17)},
        target_import="tests.mutants.cpu_mutants:mutant_hidden_host_sync",
    )
    with pytest.raises(AssertionError, match="hidden_host_sync"):
        assert_kernel_contracts(
            mutant_hidden_host_sync,
            spec,
            config=FuzzConfig(trials=15, seed=0),
            repro_dir=tmp_path,
        )
    assert (tmp_path / "repro_mutant_hidden_host_sync.py").exists()
