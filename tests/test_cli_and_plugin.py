"""Tests for CLI commands, pytest plugin fixtures, and OSS audit reporting."""

from __future__ import annotations

import os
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
    cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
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
        env=cpu_env,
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
        active_trial_json: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = (suite, device, trials, seed, repro_dir, timeout, active_trial_json)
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
    cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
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
        env=cpu_env,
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

    def _fake_rope_fwd(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: Any = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (ctx, position_ids, unsqueeze_dim)
        # Match liger_kernel/ops/rope.py: mutate in-place when transpose(1, 2) is contiguous,
        # otherwise copy via .contiguous() and leave caller's non-contiguous view unmodified.
        q_t = q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2).contiguous()
        q_t.mul_(cos.unsqueeze(2) + 1.0)
        k_t.mul_(sin.unsqueeze(2) + 1.0)
        return q_t.transpose(1, 2), k_t.transpose(1, 2)

    liger_ops.LigerRopeFunction = _make_autograd_stub(_fake_rope_fwd)  # type: ignore[attr-defined]
    liger_ops.LigerCrossEntropyFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, _input, target, weight, ignore_index=-100: _input.sum()
    )
    liger_ops.LigerFusedLinearCrossEntropyFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, _input, weight, target, bias=None: _input
    )
    liger_ops.LigerDytFunction = _make_autograd_stub(  # type: ignore[attr-defined]
        lambda ctx, x, alpha, gamma, beta: x
    )
    gn_seen: dict[str, int] = {}

    def _fake_group_norm_fwd(
        ctx: Any,
        X: torch.Tensor,
        affine_scaling_weight: torch.Tensor,
        affine_shifting_bias: torch.Tensor,
        num_channels: int,
        num_groups: int,
        eps: float,
    ) -> torch.Tensor:
        _ = (ctx, affine_scaling_weight, affine_shifting_bias, eps)
        gn_seen["num_channels"] = num_channels
        gn_seen["num_groups"] = num_groups
        assert num_channels == X.shape[1], f"Expected num_channels={X.shape[1]}, got {num_channels}"
        assert num_channels % num_groups == 0 and num_groups == 4
        return X

    liger_ops.LigerGroupNormFunction = _make_autograd_stub(_fake_group_norm_fwd)  # type: ignore[attr-defined]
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
    fla_norm = types.ModuleType("fla.modules.norm")
    fla_ln = types.ModuleType("fla.modules.norm.layernorm")
    fla_l2 = types.ModuleType("fla.modules.norm.l2norm")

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
    fla_ln.rms_norm = lambda x, weight, bias, eps=1e-6: x  # type: ignore[attr-defined]
    fla_ln.layer_norm = lambda x, weight, bias, eps=1e-6: x  # type: ignore[attr-defined]
    fla_l2.l2_norm = lambda x, eps=1e-6: x  # type: ignore[attr-defined]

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
        ("fla.modules.norm", fla_norm),
        ("fla.modules.norm.layernorm", fla_ln),
        ("fla.modules.norm.l2norm", fla_l2),
    ):
        monkeypatch.setitem(sys.modules, mname, mod)

    fla_targets, fla_skip = _discover_fla_targets("cuda")
    assert fla_skip is None
    assert len(fla_targets) == 12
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

    # 3. Verify LigerRopeFunction uses may_mutate=True so conditional in-place mutation passes.
    rope = next(t for t in liger_targets if t.name == "liger_kernel.LigerRopeFunction")
    assert rope.spec.inputs[0].may_mutate is True and rope.spec.inputs[1].may_mutate is True
    assert rope.spec.inputs[0].mutates is False and rope.spec.inputs[1].mutates is False
    assert rope.spec.inputs[0].allow_broadcast is False
    assert rope.spec.inputs[1].allow_broadcast is False
    assert rope.spec.inputs[2].may_mutate is False and rope.spec.inputs[3].may_mutate is False
    rope_rep = assert_kernel_contracts(
        rope.fn,
        rope.spec,
        config=FuzzConfig(trials=14, seed=0, device="cpu"),
    )
    assert rope_rep.passed

    # 4. Verify LigerGroupNormFunction passes (num_channels=x.shape[1], num_groups=4) in order.
    gn = next(t for t in liger_targets if t.name == "liger_kernel.LigerGroupNormFunction")
    gn_out = gn.fn(torch.randn(2, 16, 8), torch.ones(16), torch.zeros(16))
    assert gn_out.shape == (2, 16, 8)
    assert gn_seen == {"num_channels": 16, "num_groups": 4}
    assert gn.spec.target_setup is not None and "x.shape[1], 4, 1e-6" in gn.spec.target_setup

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


def test_fuzz_case_json_round_trip() -> None:
    import json

    from kernelfuzz import ContractKind, DimSpec, KernelSpec, TensorSpec, generate_fuzz_case
    from kernelfuzz.spec import fuzz_case_from_dict, fuzz_case_to_dict

    spec = KernelSpec(
        name="round_trip_op",
        inputs=(
            TensorSpec("x", ("M", "N"), dtypes=(torch.float16,), value_range=(-1.0, 1.0)),
            TensorSpec("y", ("M", "N"), dtypes=(torch.float16,)),
        ),
        dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
        static_kwargs={"scale": 0.5, "causal": True},
        supports_out=True,
        max_extreme_magnitude=12.0,
    )
    for idx, contract in enumerate(
        (ContractKind.STRIDE_VIEW, ContractKind.CANARY_WRITE, ContractKind.ALIASING)
    ):
        case = generate_fuzz_case(spec, contract, seed=100 + idx, device="cuda")
        encoded = json.dumps(fuzz_case_to_dict(case))
        decoded = fuzz_case_from_dict(json.loads(encoded))
        assert decoded == case


def test_sticky_cuda_hard_crash_recovers_reproducer_and_shape_stride_in_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch.nn.functional as F

    from kernelfuzz import (
        ContractKind,
        DimSpec,
        FuzzCase,
        KernelSpec,
        LayoutKind,
        TensorSpec,
        ValueDist,
        assert_zero_kernelfuzz_imports,
    )
    from kernelfuzz.audit import (
        AuditTarget,
        _format_case_geometry,
        _load_active_trial_json,
        _worker_main,
        _write_active_trial_json,
        run_oss_audit,
    )
    from kernelfuzz.spec import TensorCase

    crashing_target = AuditTarget(
        suite="torch",
        name="fake.illegal_addr_op",
        fn=F.silu,
        spec=KernelSpec(
            name="fake.illegal_addr_op",
            inputs=(TensorSpec("x", ("M", "N"), dtypes=(torch.float16,)),),
            dim_specs={"M": DimSpec("M", 2, 17), "N": DimSpec("N", 2, 17)},
            target_import="torch.nn.functional:silu",
        ),
    )
    crashing_case = FuzzCase(
        seed=777,
        contract=ContractKind.STRIDE_VIEW,
        tensors=(
            TensorCase(
                name="x",
                shape=(3, 5),
                dtype="float16",
                layout=LayoutKind.STRIDED_GAP,
                distribution=ValueDist.NORMAL,
                data_seed=99,
                offset=3,
                row_pad=4,
                head_canary=16,
                tail_canary=16,
            ),
        ),
        dim_values=(("M", 3), ("N", 5)),
        device="cpu",
    )
    monkeypatch.setattr(
        "kernelfuzz.audit.discover_audit_targets",
        lambda suites, device: ([crashing_target], []),
    )

    seen_calls: list[tuple[bool, bool]] = []

    def fake_invoke_crash(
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
        active_trial_json: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = (suite, target_name, device, trials, seed, result_json, repro_dir, timeout)
        seen_calls.append((blocking_cuda, active_trial_json is not None))
        assert active_trial_json is not None
        if not blocking_cuda:
            # First run hits async CUDA_ERROR_ILLEGAL_ADDRESS (700) without writing result.json.
            _write_active_trial_json(active_trial_json, 2, crashing_case)
            return subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout="",
                stderr="CUDA error: an illegal memory access was encountered (700)",
            )
        # Blocking retry persists exact trial 4 right before hard segfault (-11); no result.json!
        _write_active_trial_json(active_trial_json, 4, crashing_case)
        return subprocess.CompletedProcess(
            args=[],
            returncode=-11,
            stdout="",
            stderr="CUDA_ERROR_ILLEGAL_ADDRESS (700): Segmentation fault",
        )

    monkeypatch.setattr("kernelfuzz.audit._invoke_worker_subprocess", fake_invoke_crash)

    summary = run_oss_audit(
        suites=("torch",),
        device="cpu",
        trials=10,
        seed=0,
        out_dir=tmp_path,
        isolate_subprocesses=True,
    )
    assert seen_calls == [(False, True), (True, True)]
    assert summary.failed_count == 1
    entry = summary.entries[0]
    assert entry.sticky_cuda_fault is True
    assert entry.trials_run == 4
    assert entry.repro_path is not None and entry.repro_path.exists()
    repro_text = entry.repro_path.read_text(encoding="utf-8")
    assert_zero_kernelfuzz_imports(repro_text)
    assert "torch.as_strided" in repro_text
    assert "(3, 5)" in repro_text
    assert "(9, 1)" in repro_text  # shape=(3, 5), row_pad=4 => stride=(9, 1)

    assert summary.report_path is not None
    report_md = summary.report_path.read_text(encoding="utf-8")
    expected_geom = _format_case_geometry(crashing_case)
    assert "shapes=[(3, 5)]" in expected_geom
    assert "strides=[(9, 1)]" in expected_geom
    assert "shapes=[(3, 5)]" in report_md
    assert "strides=[(9, 1)]" in report_md
    assert "[CUDA_LAUNCH_BLOCKING=1]" in report_md
    assert entry.repro_path.name in report_md

    # Also verify real `_worker_main` writes active_trial_json on every trial before execution.
    monkeypatch.undo()
    worker_res = tmp_path / "worker_res.json"
    worker_active = tmp_path / "worker_active.json"
    rc = _worker_main(
        [
            "--suite",
            "torch",
            "--target",
            "torch.nn.functional.silu",
            "--device",
            "cpu",
            "--trials",
            "4",
            "--seed",
            "0",
            "--result-json",
            str(worker_res),
            "--active-trial-json",
            str(worker_active),
        ]
    )
    assert rc == 0
    loaded_active = _load_active_trial_json(worker_active)
    assert loaded_active is not None
    assert loaded_active[0] >= 4
    assert loaded_active[1].device == "cpu"


def test_async_only_sticky_cuda_fault_is_never_masked_by_passing_blocking_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import torch.nn.functional as F

    from kernelfuzz import DimSpec, KernelSpec, TensorSpec
    from kernelfuzz.audit import AuditTarget, run_oss_audit

    flaky_target = AuditTarget(
        suite="torch",
        name="fake.async_only_fault",
        fn=F.silu,
        spec=KernelSpec(
            name="fake.async_only_fault",
            inputs=(TensorSpec("x", ("M", "N")),),
            dim_specs={"M": DimSpec("M", 1, 5), "N": DimSpec("N", 1, 5)},
            target_import="torch.nn.functional:silu",
        ),
    )
    monkeypatch.setattr(
        "kernelfuzz.audit.discover_audit_targets",
        lambda suites, device: ([flaky_target], []),
    )

    def fake_invoke_async_only(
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
        active_trial_json: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = (suite, target_name, device, trials, seed, repro_dir, timeout, active_trial_json)
        if not blocking_cuda:
            payload = {
                "status": "FAIL",
                "trials_run": 3,
                "reason": "CUDA error: an illegal memory access was encountered",
                "sticky_cuda_fault": True,
                "repro_path": None,
            }
            result_json.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="CUDA error: illegal memory access"
            )
        # Blocking retry unexpectedly passes (timing-dependent / async-only fault).
        payload = {
            "status": "PASS",
            "trials_run": 5,
            "reason": "All contracts passed",
            "sticky_cuda_fault": False,
        }
        result_json.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

    monkeypatch.setattr("kernelfuzz.audit._invoke_worker_subprocess", fake_invoke_async_only)

    summary = run_oss_audit(
        suites=("torch",),
        device="cpu",
        trials=5,
        seed=0,
        out_dir=tmp_path,
        isolate_subprocesses=True,
    )
    assert summary.failed_count == 1
    assert summary.passed_count == 0
    entry = summary.entries[0]
    assert entry.status == "FAIL"
    assert entry.sticky_cuda_fault is True
    assert "async-only sticky CUDA fault" in entry.reason
    assert "CUDA_LAUNCH_BLOCKING=1 retry passed" in entry.reason


def test_worker_timeout_not_sticky_and_repro_timeout_does_not_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch.nn.functional as F

    from kernelfuzz import DimSpec, KernelSpec, TensorSpec, run_reproducer_subprocess
    from kernelfuzz.audit import AuditTarget, run_oss_audit
    from kernelfuzz.runner import is_sticky_cuda_fault

    assert not is_sticky_cuda_fault("Timed out after 300s", -1)

    sub_timeout = run_reproducer_subprocess("import time\ntime.sleep(5)\n", timeout=0.2)
    assert sub_timeout.returncode == 124
    assert not sub_timeout.failed_as_expected
    assert "TimeoutExpired" in sub_timeout.stderr

    slow_target = AuditTarget(
        suite="torch",
        name="fake.slow_compile_op",
        fn=F.silu,
        spec=KernelSpec(
            name="fake.slow_compile_op",
            inputs=(TensorSpec("x", ("M", "N")),),
            dim_specs={"M": DimSpec("M", 1, 5), "N": DimSpec("N", 1, 5)},
            target_import="torch.nn.functional:silu",
        ),
    )
    monkeypatch.setattr(
        "kernelfuzz.audit.discover_audit_targets",
        lambda suites, device: ([slow_target], []),
    )

    calls: list[bool] = []

    def fake_invoke_timeout(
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
        active_trial_json: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        _ = (suite, target_name, device, trials, seed, result_json, repro_dir, active_trial_json)
        calls.append(blocking_cuda)
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=timeout)

    monkeypatch.setattr("kernelfuzz.audit._invoke_worker_subprocess", fake_invoke_timeout)

    summary = run_oss_audit(
        suites=("torch",),
        device="cpu",
        trials=5,
        seed=0,
        out_dir=tmp_path,
        isolate_subprocesses=True,
        target_timeout=10.0,
    )
    # Must NOT retry with CUDA_LAUNCH_BLOCKING=1 after a timeout.
    assert calls == [False]
    assert summary.failed_count == 1
    entry = summary.entries[0]
    assert entry.sticky_cuda_fault is False
    assert "Subprocess timeout" in entry.reason
    assert entry.repro_path is None
