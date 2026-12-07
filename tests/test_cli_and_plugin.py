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


def test_expanded_liger_and_fla_discovery_and_real_repro_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from collections.abc import Callable
    from typing import Any

    from kernelfuzz import (
        ContractKind,
        FailureKind,
        FailureRecord,
        assert_zero_kernelfuzz_imports,
        emit_standalone_reproducer,
        generate_fuzz_case,
    )
    from kernelfuzz.audit import _discover_fla_targets, _discover_liger_targets

    def _make_autograd_stub(fwd_fn: Callable[..., Any]) -> type:
        return type(
            "StubFn",
            (),
            {
                "forward": staticmethod(fwd_fn),
                "apply": staticmethod(lambda *a, **k: fwd_fn(None, *a, **k)),
            },
        )

    # Fake liger_kernel module hierarchy covering all 9 targets.
    liger_pkg = types.ModuleType("liger_kernel")
    liger_ops = types.ModuleType("liger_kernel.ops")
    liger_ops.LigerRMSNormFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, X, W, eps, offset=0.0, casting_mode="llama", in_place=True: X
    )
    liger_ops.LigerLayerNormFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, X, W, B, eps: X
    )
    liger_ops.LigerSiLUMulFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, a, b: a
    )
    liger_ops.LigerGELUMulFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, a, b: a
    )
    liger_ops.LigerRopeFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, q, k, cos, sin, position_ids=None, unsqueeze_dim=1: (
            q.mul_(cos.unsqueeze(1) + 1.0),
            k.mul_(sin.unsqueeze(1) + 1.0),
        )
    )
    liger_ops.LigerCrossEntropyFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, _input, target, weight, ignore_index=-100: _input.sum()
    )
    liger_ops.LigerFusedLinearCrossEntropyFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, _input, weight, target, bias=None: _input
    )
    liger_ops.LigerDytFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, x, alpha, gamma, beta: x
    )
    liger_ops.LigerGroupNormFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, X, weight, bias, num_groups, num_channels, eps: X
    )
    monkeypatch.setitem(sys.modules, "liger_kernel", liger_pkg)
    monkeypatch.setitem(sys.modules, "liger_kernel.ops", liger_ops)

    liger_targets, liger_skip = _discover_liger_targets("cuda")
    assert liger_skip is None
    assert len(liger_targets) == 9
    liger_names = {t.name for t in liger_targets}
    assert {
        "liger_kernel.LigerRMSNormFunction",
        "liger_kernel.LigerLayerNormFunction",
        "liger_kernel.LigerSiLUMulFunction",
        "liger_kernel.LigerGELUMulFunction",
        "liger_kernel.LigerRopeFunction",
        "liger_kernel.LigerCrossEntropyFunction",
        "liger_kernel.LigerFusedLinearCrossEntropyFunction",
        "liger_kernel.LigerDytFunction",
        "liger_kernel.LigerGroupNormFunction",
    } == liger_names

    # Verify mixed float + int64 target keeps float inputs same dtype and target int64.
    flce = next(
        t for t in liger_targets if t.name == "liger_kernel.LigerFusedLinearCrossEntropyFunction"
    )
    flce_case = generate_fuzz_case(flce.spec, ContractKind.STRIDE_VIEW, seed=7, device="cpu")
    assert flce_case.tensors[0].dtype == flce_case.tensors[1].dtype
    assert flce_case.tensors[0].dtype in ("float16", "bfloat16", "float32")
    assert flce_case.tensors[2].dtype == "int64"

    # Fake fla module hierarchy covering all 11 targets.
    fla_pkg = types.ModuleType("fla")
    fla_ops = types.ModuleType("fla.ops")
    fla_utils = types.ModuleType("fla.ops.utils")
    fla_softmax = types.ModuleType("fla.ops.utils.softmax")
    fla_lse = types.ModuleType("fla.ops.utils.logsumexp")
    fla_gla = types.ModuleType("fla.ops.gla")
    fla_ret = types.ModuleType("fla.ops.retention")
    fla_gdr = types.ModuleType("fla.ops.gated_delta_rule")
    fla_sgla = types.ModuleType("fla.ops.simple_gla")
    fla_mods = types.ModuleType("fla.modules")
    fla_rms = types.ModuleType("fla.modules.rmsnorm")
    fla_ln = types.ModuleType("fla.modules.layernorm")

    fla_softmax.softmax_fwd = lambda x, dtype=None: x  # type: ignore[attr-defined]
    fla_lse.logsumexp_fwd = lambda x, scale=None, dtype=None: x  # type: ignore[attr-defined]
    fla_gla.chunk_gla = lambda q, k, v, g: (q, None)  # type: ignore[attr-defined]
    fla_gla.fused_recurrent_gla = lambda q, k, v, gk=None: (q, None)  # type: ignore[attr-defined]
    fla_ret.chunk_retention = lambda q, k, v: (q, None)  # type: ignore[attr-defined]
    fla_ret.fused_recurrent_retention = lambda q, k, v: (q, None)  # type: ignore[attr-defined]
    gdr_seen: dict[str, Any] = {}

    def _fake_fused_recurrent_gdr(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor | None = None,
        gk: torch.Tensor | None = None,
        gv: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
    ) -> tuple[torch.Tensor, None]:
        gdr_seen.update(
            {
                "g": g,
                "gk": gk,
                "gv": gv,
                "beta": beta,
                "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
            }
        )
        assert gk is None and gv is None, "beta must not be bound positionally to gk/gv"
        assert beta is not None
        return (q, None)

    fla_gdr.chunk_gated_delta_rule = (  # type: ignore[attr-defined]
        lambda q, k, v, g, beta, use_qk_l2norm_in_kernel=False: (q, None)
    )
    fla_gdr.fused_recurrent_gated_delta_rule = _fake_fused_recurrent_gdr  # type: ignore[attr-defined]
    fla_sgla.chunk_simple_gla = lambda q, k, v, g=None: (q, None)  # type: ignore[attr-defined]
    fla_rms.rms_norm = lambda x, weight, bias=None, eps=1e-6: x  # type: ignore[attr-defined]
    fla_ln.layer_norm = lambda x, weight, bias, eps=1e-6: x  # type: ignore[attr-defined]

    for mname, mod in (
        ("fla", fla_pkg),
        ("fla.ops", fla_ops),
        ("fla.ops.utils", fla_utils),
        ("fla.ops.utils.softmax", fla_softmax),
        ("fla.ops.utils.logsumexp", fla_lse),
        ("fla.ops.gla", fla_gla),
        ("fla.ops.retention", fla_ret),
        ("fla.ops.gated_delta_rule", fla_gdr),
        ("fla.ops.simple_gla", fla_sgla),
        ("fla.modules", fla_mods),
        ("fla.modules.rmsnorm", fla_rms),
        ("fla.modules.layernorm", fla_ln),
    ):
        monkeypatch.setitem(sys.modules, mname, mod)

    fla_targets, fla_skip = _discover_fla_targets("cuda")
    assert fla_skip is None
    assert len(fla_targets) == 11
    gdr = next(
        t for t in fla_targets if t.name == "fla.ops.gated_delta_rule.chunk_gated_delta_rule"
    )
    assert gdr.spec.static_kwargs.get("use_qk_l2norm_in_kernel") is True

    # 1. Verify fused_recurrent_gated_delta_rule passes beta as keyword (never bound to gk).
    fr_gdr = next(
        t
        for t in fla_targets
        if t.name == "fla.ops.gated_delta_rule.fused_recurrent_gated_delta_rule"
    )
    dummy_q = torch.randn(1, 16, 1, 16)
    dummy_g = torch.full((1, 16, 1), -1.0)
    dummy_beta = torch.full((1, 16, 1), 0.5)
    fr_gdr.fn(dummy_q, dummy_q, dummy_q, dummy_g, dummy_beta, **fr_gdr.spec.static_kwargs)
    assert gdr_seen["gk"] is None and gdr_seen["gv"] is None
    assert gdr_seen["g"] is dummy_g
    assert gdr_seen["beta"] is dummy_beta
    assert gdr_seen["use_qk_l2norm_in_kernel"] is True
    assert fr_gdr.spec.target_setup is not None and "beta=beta" in fr_gdr.spec.target_setup

    # 2. Verify LigerCrossEntropyFunction supplies required `weight=None` without TypeError.
    ce = next(t for t in liger_targets if t.name == "liger_kernel.LigerCrossEntropyFunction")
    ce_out = ce.fn(torch.randn(4, 16), torch.zeros(4, dtype=torch.int64))
    assert isinstance(ce_out, torch.Tensor)
    assert ce.spec.target_setup is not None and "None" in ce.spec.target_setup

    # 3. Verify LigerRopeFunction permits in-place mutation of q, k while fuzzing all contracts.
    rope = next(t for t in liger_targets if t.name == "liger_kernel.LigerRopeFunction")
    assert rope.spec.inputs[0].mutates is True and rope.spec.inputs[1].mutates is True
    assert rope.spec.inputs[0].allow_broadcast is False
    assert rope.spec.inputs[1].allow_broadcast is False
    assert rope.spec.inputs[2].mutates is False and rope.spec.inputs[3].mutates is False
    rope_rep = assert_kernel_contracts(
        rope.fn,
        rope.spec,
        config=FuzzConfig(trials=14, seed=0, device="cpu"),
    )
    assert rope_rep.passed

    # Verify EVERY discovered liger + fla target emits valid standalone code with real imports!
    for target in [*liger_targets, *fla_targets]:
        assert target.spec.target_import is not None
        case = generate_fuzz_case(target.spec, ContractKind.STRIDE_VIEW, seed=1, device="cuda")
        fake_fail = FailureRecord(
            kernel_name=target.name,
            contract=ContractKind.STRIDE_VIEW,
            kind=FailureKind.OUTPUT_MISMATCH,
            message="synthetic",
            case=case,
        )
        code = emit_standalone_reproducer(target.spec, fake_fail, fn=target.fn)
        assert "your_module" not in code, f"{target.name} emitted placeholder import:\n{code}"
        assert_zero_kernelfuzz_imports(code)
