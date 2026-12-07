"""Tests for CLI commands, pytest plugin fixtures, and OSS audit reporting."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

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


def _tuple_with_none_bad(x: torch.Tensor) -> tuple[torch.Tensor, None]:
    if not x.is_contiguous() and x.numel() > 0:
        return (x * 2.0 + 5.0, None)
    return (x * 2.0, None)


def test_codegen_dotted_import_target_setup_and_tuple_with_none_repro() -> None:
    import torch

    from kernelfuzz import (
        ContractKind,
        DimSpec,
        FuzzConfig,
        KernelSpec,
        TensorSpec,
        assert_zero_kernelfuzz_imports,
        fuzz_kernel,
        run_reproducer_subprocess,
    )
    from kernelfuzz.codegen import SubprocessReproResult, _import_line

    assert _import_line("fla.ops.gla:chunk_gla") == "from fla.ops.gla import chunk_gla as kernel_fn"
    assert (
        _import_line("liger_kernel.ops:LigerSiLUMulFunction.apply")
        == "from liger_kernel.ops import LigerSiLUMulFunction; "
        "kernel_fn = LigerSiLUMulFunction.apply"
    )

    acc_err = SubprocessReproResult(
        returncode=1,
        stdout="",
        stderr="torch.AcceleratorError: CUDA error: misaligned address",
        line_count=25,
    )
    assert acc_err.failed_as_expected

    spec = KernelSpec(
        name="tuple_with_none_bad",
        inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float32,)),),
        dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
        target_import="tests.test_cli_and_plugin:_tuple_with_none_bad",
    )
    rep = fuzz_kernel(
        _tuple_with_none_bad,
        spec,
        config=FuzzConfig(trials=10, seed=0, contracts=(ContractKind.STRIDE_VIEW,)),
    )
    assert not rep.passed
    assert rep.reproducer_code is not None
    assert "from tests.test_cli_and_plugin import _tuple_with_none_bad as kernel_fn" in (
        rep.reproducer_code
    )
    assert "your_module" not in rep.reproducer_code
    assert_zero_kernelfuzz_imports(rep.reproducer_code)
    sub = run_reproducer_subprocess(rep.reproducer_code, cwd=REPO_ROOT)
    assert sub.failed_as_expected, f"stderr:\n{sub.stderr}\ncode:\n{rep.reproducer_code}"


def test_audit_subprocess_isolation_sticky_cuda_retry_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    import torch.nn.functional as F

    from kernelfuzz import DimSpec, KernelSpec, TensorSpec
    from kernelfuzz.audit import AuditTarget, run_oss_audit

    fake_targets = [
        AuditTarget(
            suite="torch",
            name="fake.sticky_fault_op",
            fn=F.silu,
            spec=KernelSpec(
                name="fake.sticky_fault_op",
                inputs=(TensorSpec("x", ("M", "N")),),
                dim_specs={"M": DimSpec("M", 1, 5), "N": DimSpec("N", 1, 5)},
                target_import="torch.nn.functional:silu",
            ),
        ),
        AuditTarget(
            suite="torch",
            name="fake.healthy_after_fault",
            fn=F.silu,
            spec=KernelSpec(
                name="fake.healthy_after_fault",
                inputs=(TensorSpec("x", ("M", "N")),),
                dim_specs={"M": DimSpec("M", 1, 5), "N": DimSpec("N", 1, 5)},
                target_import="torch.nn.functional:silu",
            ),
        ),
    ]
    monkeypatch.setattr(
        "kernelfuzz.audit.discover_audit_targets",
        lambda suites, device: (fake_targets, []),
    )

    calls: list[tuple[str, bool]] = []

    def fake_invoke(
        *,
        suite: str,
        target_name: str,
        device: str,
        trials: int,
        seed: int,
        result_json: Path,
        repro_dir: Path | None,
        timeout: float,
        blocking_cuda: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _ = (suite, device, trials, seed, repro_dir, timeout)
        calls.append((target_name, blocking_cuda))
        if target_name == "fake.sticky_fault_op":
            payload = {
                "status": "FAIL",
                "trials_run": 3,
                "reason": "CUDA error: misaligned address (716)",
                "sticky_cuda_fault": True,
                "repro_path": None,
            }
            result_json.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="CUDA error: misaligned address"
            )
        payload = {
            "status": "PASS",
            "trials_run": 5,
            "reason": "All contracts passed",
            "sticky_cuda_fault": False,
        }
        result_json.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr("kernelfuzz.audit._invoke_worker_subprocess", fake_invoke)

    summary = run_oss_audit(
        suites=("torch",),
        device="cpu",
        trials=5,
        seed=0,
        out_dir=tmp_path,
        isolate_subprocesses=True,
    )
    out = capsys.readouterr().out
    assert "[1/2] auditing fake.sticky_fault_op..." in out
    assert "[2/2] auditing fake.healthy_after_fault..." in out
    assert calls == [
        ("fake.sticky_fault_op", False),
        ("fake.sticky_fault_op", True),
        ("fake.healthy_after_fault", False),
    ]
    assert summary.failed_count == 1
    assert summary.passed_count == 1
    assert summary.entries[0].sticky_cuda_fault is True
    assert "CUDA_LAUNCH_BLOCKING=1" in summary.entries[0].reason
    assert summary.entries[1].status == "PASS"


def test_colab_l4_runner_skip_pytest_flag(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "colab_l4_audit.py"),
            "--allow-cpu",
            "--skip-pytest",
            "--targets",
            "torch",
            "--trials",
            "4",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    report_text = (tmp_path / "audit_report.md").read_text(encoding="utf-8")
    assert "Skipped (`--skip-pytest`)." in report_text
    assert "[1/" in proc.stdout
