"""OSS kernel discovery, audit runner, and Markdown report generator.

Audits installed operators from ``torch.nn.functional``, ``liger_kernel``,
and ``fla`` (flash-linear-attention), shrinking any detected violations into
standalone zero-import reproducers and verifying them in fresh subprocesses.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from kernelfuzz.codegen import assert_zero_kernelfuzz_imports, run_reproducer_subprocess
from kernelfuzz.runner import fuzz_kernel, is_sticky_cuda_fault
from kernelfuzz.spec import DimSpec, FuzzConfig, FuzzReport, KernelSpec, TensorSpec


@dataclass(frozen=True)
class AuditTarget:
    """One discoverable OSS operator target for fuzz auditing."""

    suite: str
    name: str
    fn: Callable[..., Any]
    spec: KernelSpec


@dataclass(frozen=True)
class AuditEntry:
    """Recorded audit outcome for a single OSS operator."""

    suite: str
    name: str
    status: str  # "PASS" | "FAIL" | "SKIP"
    report: FuzzReport | None = None
    repro_path: Path | None = None
    repro_verified: bool | None = None
    reason: str = ""
    trials_run: int | None = None
    sticky_cuda_fault: bool = False


@dataclass(frozen=True)
class AuditSummary:
    """Aggregated outcome across all audited OSS targets."""

    environment: dict[str, str]
    entries: tuple[AuditEntry, ...]
    skipped_suites: tuple[tuple[str, str], ...] = ()
    report_path: Path | None = None
    gpu_pytest_summary: str | None = None
    extra_notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "PASS")

    @property
    def failed_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "FAIL")


def collect_environment_info() -> dict[str, str]:
    """Capture exact Python, PyTorch, CUDA, Triton, and GPU versions without mutating state."""
    info: dict[str, str] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_version": str(torch.version.cuda or "none"),
        "cuda_available": str(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = str(torch.cuda.get_device_name(0))
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["nvidia_smi"] = proc.stdout.strip().splitlines()[0]
        except OSError:
            pass
    else:
        info["gpu_name"] = "none (CPU)"

    for pkg in ("triton", "liger-kernel", "flash-linear-attention", "vllm"):
        try:
            info[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            info[pkg] = "not installed"

    return info


def _torch_functional_targets(device: str) -> list[AuditTarget]:
    """Curated set of core ``torch.nn.functional`` / ``torch`` ops relevant to LLM workloads."""
    dtypes_3 = (torch.float32, torch.float16, torch.bfloat16)
    _ = device

    return [
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.silu",
            fn=F.silu,
            spec=KernelSpec(
                name="torch.nn.functional.silu",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=dtypes_3),),
                dim_specs={"M": DimSpec("M", 1, 33, allow_zero=True), "N": DimSpec("N", 1, 65)},
                target_import="torch.nn.functional:silu",
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.gelu",
            fn=F.gelu,
            spec=KernelSpec(
                name="torch.nn.functional.gelu",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=dtypes_3),),
                dim_specs={"M": DimSpec("M", 1, 33, allow_zero=True), "N": DimSpec("N", 1, 65)},
                target_import="torch.nn.functional:gelu",
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.softmax",
            fn=F.softmax,
            spec=KernelSpec(
                name="torch.nn.functional.softmax",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=dtypes_3),),
                dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 1, 65)},
                target_import="torch.nn.functional:softmax",
                static_kwargs={"dim": -1},
                max_extreme_magnitude=50.0,
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.layer_norm",
            fn=F.layer_norm,
            spec=KernelSpec(
                name="torch.nn.functional.layer_norm",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=dtypes_3),),
                dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 2, 65)},
                kwargs_factory=lambda ts: {"normalized_shape": (ts[0].shape[-1],)},
                target_import="torch.nn.functional:layer_norm",
                max_extreme_magnitude=200.0,
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.rms_norm",
            fn=F.rms_norm,
            spec=KernelSpec(
                name="torch.nn.functional.rms_norm",
                inputs=(TensorSpec("x", ("M", "N"), dtypes=dtypes_3),),
                dim_specs={"M": DimSpec("M", 1, 33), "N": DimSpec("N", 2, 65)},
                kwargs_factory=lambda ts: {"normalized_shape": (ts[0].shape[-1],)},
                target_import="torch.nn.functional:rms_norm",
                max_extreme_magnitude=200.0,
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.matmul",
            fn=torch.matmul,
            spec=KernelSpec(
                name="torch.matmul",
                inputs=(
                    TensorSpec("a", ("B", "M", "K"), dtypes=dtypes_3),
                    TensorSpec("b", ("B", "K", "N"), dtypes=dtypes_3),
                ),
                dim_specs={
                    "B": DimSpec("B", 1, 5),
                    "M": DimSpec("M", 1, 17),
                    "K": DimSpec("K", 1, 17),
                    "N": DimSpec("N", 1, 17),
                },
                target_import="torch:matmul",
                max_extreme_magnitude=20.0,
            ),
        ),
        AuditTarget(
            suite="torch",
            name="torch.nn.functional.scaled_dot_product_attention",
            fn=F.scaled_dot_product_attention,
            spec=KernelSpec(
                name="torch.nn.functional.scaled_dot_product_attention",
                inputs=(
                    TensorSpec("q", ("B", "H", "T", "D"), dtypes=dtypes_3),
                    TensorSpec("k", ("B", "H", "T", "D"), dtypes=dtypes_3),
                    TensorSpec("v", ("B", "H", "T", "D"), dtypes=dtypes_3),
                ),
                dim_specs={
                    "B": DimSpec("B", 1, 3),
                    "H": DimSpec("H", 1, 5),
                    "T": DimSpec("T", 1, 17),
                    "D": DimSpec("D", 4, 32, multiple_of=4),
                },
                target_import="torch.nn.functional:scaled_dot_product_attention",
                max_extreme_magnitude=10.0,
            ),
        ),
    ]


def _discover_liger_targets(device: str) -> tuple[list[AuditTarget], str | None]:
    if not device.startswith("cuda"):
        return [], "liger_kernel requires CUDA"
    try:
        liger_ops = importlib.import_module("liger_kernel.ops")
    except Exception as exc:
        return [], f"liger_kernel not installed ({type(exc).__name__})"

    targets: list[AuditTarget] = []
    dtypes = (torch.float16, torch.bfloat16, torch.float32)

    rms_fn = getattr(liger_ops, "LigerRMSNormFunction", None)
    if rms_fn is not None and hasattr(rms_fn, "apply"):
        targets.append(
            AuditTarget(
                suite="liger",
                name="liger_kernel.LigerRMSNormFunction",
                fn=lambda x, w: rms_fn.apply(x, w, 1e-6, 0.0, "llama", False),
                spec=KernelSpec(
                    name="liger_kernel.LigerRMSNormFunction",
                    inputs=(
                        TensorSpec("x", ("B", "T", "H"), dtypes=dtypes),
                        TensorSpec("w", ("H",), dtypes=dtypes, allow_broadcast=False),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import="liger_kernel.ops:LigerRMSNormFunction.apply",
                    target_setup=(
                        "from liger_kernel.ops import LigerRMSNormFunction\n"
                        "kernel_fn = lambda x, w: LigerRMSNormFunction.apply("
                        'x, w, 1e-6, 0.0, "llama", False)'
                    ),
                    max_extreme_magnitude=100.0,
                ),
            )
        )

    swiglu_fn = getattr(liger_ops, "LigerSiLUMulFunction", None)
    if swiglu_fn is not None and hasattr(swiglu_fn, "apply"):
        targets.append(
            AuditTarget(
                suite="liger",
                name="liger_kernel.LigerSiLUMulFunction",
                fn=swiglu_fn.apply,
                spec=KernelSpec(
                    name="liger_kernel.LigerSiLUMulFunction",
                    inputs=(
                        TensorSpec("a", ("B", "T", "H"), dtypes=dtypes),
                        TensorSpec("b", ("B", "T", "H"), dtypes=dtypes),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import="liger_kernel.ops:LigerSiLUMulFunction.apply",
                    max_extreme_magnitude=20.0,
                ),
            )
        )

    if not targets:
        return [], "liger_kernel installed but no known op entrypoints discovered"
    return targets, None


def _discover_fla_targets(device: str) -> tuple[list[AuditTarget], str | None]:
    if not device.startswith("cuda"):
        return [], "fla (flash-linear-attention) requires CUDA"
    try:
        fla_ops = importlib.import_module("fla.ops.gla")
    except Exception as exc:
        return [], f"fla not installed ({type(exc).__name__})"

    targets: list[AuditTarget] = []
    dtypes = (torch.float16, torch.bfloat16)

    chunk_gla = getattr(fla_ops, "chunk_gla", None)
    if callable(chunk_gla):
        targets.append(
            AuditTarget(
                suite="fla",
                name="fla.ops.gla.chunk_gla",
                fn=chunk_gla,
                spec=KernelSpec(
                    name="fla.ops.gla.chunk_gla",
                    inputs=(
                        TensorSpec("q", ("B", "T", "H", "D"), dtypes=dtypes),
                        TensorSpec("k", ("B", "T", "H", "D"), dtypes=dtypes),
                        TensorSpec("v", ("B", "T", "H", "D"), dtypes=dtypes),
                        TensorSpec(
                            "g",
                            ("B", "T", "H", "D"),
                            dtypes=dtypes,
                            value_range=(-4.0, -0.1),
                        ),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 3),
                        "T": DimSpec("T", 16, 65),
                        "H": DimSpec("H", 1, 4),
                        "D": DimSpec("D", 16, 64, multiple_of=16),
                    },
                    target_import="fla.ops.gla:chunk_gla",
                    max_extreme_magnitude=10.0,
                ),
            )
        )

    if not targets:
        return [], "fla installed but no known op entrypoints discovered"
    return targets, None


def render_markdown_report(summary: AuditSummary) -> str:
    """Format an ``AuditSummary`` into a crisp Markdown report."""
    lines = [
        "# kernelfuzz Audit Report",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "| --- | --- |",
    ]
    for k, v in summary.environment.items():
        lines.append(f"| `{k}` | `{v}` |")

    if summary.gpu_pytest_summary:
        lines.extend(["", "## GPU Test Suite (`pytest -m gpu`)", "", summary.gpu_pytest_summary])

    lines.extend(
        [
            "",
            "## Operator Audit Results",
            "",
            "| Suite | Operator | Status | Trials | Details | Reproducer |",
            "| --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for e in summary.entries:
        if e.report is not None:
            trials = str(e.report.trials_run)
        elif e.trials_run is not None:
            trials = str(e.trials_run)
        else:
            trials = "-"
        repro_col = f"`{e.repro_path.name}`" if e.repro_path is not None else "-"
        if e.repro_verified is True:
            repro_col += " (verified)"
        elif e.repro_verified is False:
            repro_col += " (unverified)"
        detail = e.reason
        if e.report is not None and not e.report.passed:
            f = e.report.shrunk_failure or e.report.failures[0]
            detail = (
                f"`{f.kind.value}` ({e.report.initial_elements} -> "
                f"{e.report.shrunk_elements} elems): {f.message[:120]}"
            )
        lines.append(
            f"| `{e.suite}` | `{e.name}` | **{e.status}** | {trials} | {detail} | {repro_col} |"
        )

    if summary.skipped_suites:
        lines.extend(["", "## Skipped Suites", ""])
        for suite_name, reason in summary.skipped_suites:
            lines.append(f"- `{suite_name}`: {reason}")

    lines.extend(
        [
            "",
            f"**Summary**: {summary.passed_count} passed, {summary.failed_count} failed, "
            f"{len(summary.skipped_suites)} suite(s) skipped.",
            "",
        ]
    )
    return "\n".join(lines)


def discover_audit_targets(
    suites: Sequence[str],
    device: str,
) -> tuple[list[AuditTarget], list[tuple[str, str]]]:
    """Discover all available OSS targets across ``suites`` without launching CUDA kernels."""
    targets: list[AuditTarget] = []
    skipped: list[tuple[str, str]] = []
    for suite in suites:
        if suite == "torch":
            targets.extend(_torch_functional_targets(device))
        elif suite == "liger":
            found, skip_reason = _discover_liger_targets(device)
            targets.extend(found)
            if skip_reason:
                skipped.append((suite, skip_reason))
        elif suite == "fla":
            found, skip_reason = _discover_fla_targets(device)
            targets.extend(found)
            if skip_reason:
                skipped.append((suite, skip_reason))
        else:
            skipped.append((suite, f"Unknown suite {suite!r}"))
    return targets, skipped


def _safe_repro_filename(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name)
    return f"repro_{safe}.py"


def _audit_target_in_process(
    target: AuditTarget,
    *,
    device: str,
    trials: int,
    seed: int,
    out_dir: Path | None,
) -> AuditEntry:
    cfg = FuzzConfig(trials=trials, seed=seed, device=device)
    report = fuzz_kernel(target.fn, target.spec, config=cfg)
    if report.passed:
        return AuditEntry(
            suite=target.suite,
            name=target.name,
            status="PASS",
            report=report,
            reason="All contracts passed",
            trials_run=report.trials_run,
        )

    primary = report.shrunk_failure or report.failures[0]
    sticky = is_sticky_cuda_fault(primary.message)
    repro_path: Path | None = None
    repro_verified: bool | None = None
    if out_dir is not None and report.reproducer_code is not None:
        repro_path = out_dir / _safe_repro_filename(target.name)
        assert_zero_kernelfuzz_imports(report.reproducer_code)
        repro_path.write_text(report.reproducer_code, encoding="utf-8")
        sub = run_reproducer_subprocess(
            report.reproducer_code,
            cwd=Path.cwd(),
            extra_env={"CUDA_LAUNCH_BLOCKING": "1"} if sticky else None,
        )
        repro_verified = sub.failed_as_expected

    detail = (
        f"`{primary.kind.value}` ({report.initial_elements} -> "
        f"{report.shrunk_elements} elems): {primary.message[:120]}"
    )
    return AuditEntry(
        suite=target.suite,
        name=target.name,
        status="FAIL",
        report=report,
        repro_path=repro_path,
        repro_verified=repro_verified,
        reason=detail,
        trials_run=report.trials_run,
        sticky_cuda_fault=sticky,
    )


def _invoke_worker_subprocess(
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
    """Run one audit target inside a clean child Python subprocess."""
    cmd = [
        sys.executable,
        "-m",
        "kernelfuzz.audit",
        "--suite",
        suite,
        "--target",
        target_name,
        "--device",
        device,
        "--trials",
        str(trials),
        "--seed",
        str(seed),
        "--result-json",
        str(result_json),
    ]
    if repro_dir is not None:
        cmd.extend(["--repro-dir", str(repro_dir)])

    env = os.environ.copy()
    src_dir = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    if blocking_cuda:
        env["CUDA_LAUNCH_BLOCKING"] = "1"

    return subprocess.run(
        cmd,
        cwd=Path.cwd(),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _audit_target_isolated(
    target: AuditTarget,
    *,
    device: str,
    trials: int,
    seed: int,
    out_dir: Path | None,
    timeout: float,
) -> AuditEntry:
    """Audit a single target in an isolated child process with sticky-CUDA retry."""

    def _run_once(blocking_cuda: bool) -> tuple[dict[str, Any] | None, int, str]:
        with tempfile.TemporaryDirectory(prefix="kernelfuzz_audit_") as tmpdir:
            res_json = Path(tmpdir) / "result.json"
            try:
                proc = _invoke_worker_subprocess(
                    suite=target.suite,
                    target_name=target.name,
                    device=device,
                    trials=trials,
                    seed=seed,
                    result_json=res_json,
                    repro_dir=out_dir,
                    timeout=timeout,
                    blocking_cuda=blocking_cuda,
                )
            except subprocess.TimeoutExpired:
                return None, -1, f"Timed out after {timeout:.0f}s"

            payload: dict[str, Any] | None = None
            if res_json.exists():
                try:
                    loaded = json.loads(res_json.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                except json.JSONDecodeError:
                    payload = None
            combined = (proc.stderr or "") + ("\n" + proc.stdout if proc.stdout else "")
            return payload, proc.returncode, combined.strip()

    payload, rc, output = _run_once(blocking_cuda=False)
    sticky = bool(payload.get("sticky_cuda_fault")) if payload is not None else False
    if not sticky:
        sticky = is_sticky_cuda_fault(output, rc)

    retried_blocking = False
    if sticky:
        print(
            f"  -> sticky CUDA fault on {target.name}; retrying with CUDA_LAUNCH_BLOCKING=1...",
            flush=True,
        )
        retried_blocking = True
        payload2, rc2, output2 = _run_once(blocking_cuda=True)
        if payload2 is not None or output2:
            payload, rc, output = payload2, rc2, output2

    if payload is None:
        tail = " | ".join(output.splitlines()[-3:]) if output else f"exit code {rc}"
        prefix = "CUDA_LAUNCH_BLOCKING=1 crash" if retried_blocking else "Subprocess crash"
        return AuditEntry(
            suite=target.suite,
            name=target.name,
            status="FAIL",
            reason=f"{prefix} (exit={rc}): {tail[:160]}",
            sticky_cuda_fault=sticky,
        )

    status = str(payload.get("status", "FAIL"))
    trials_run_val = payload.get("trials_run")
    trials_run = int(trials_run_val) if isinstance(trials_run_val, int) else None
    reason = str(payload.get("reason", ""))
    if retried_blocking and status == "FAIL" and "CUDA_LAUNCH_BLOCKING=1" not in reason:
        reason = f"[CUDA_LAUNCH_BLOCKING=1] {reason}"

    repro_path_str = payload.get("repro_path")
    repro_path = Path(repro_path_str) if isinstance(repro_path_str, str) else None
    repro_verified: bool | None = None
    if repro_path is not None and repro_path.exists():
        repro_source = repro_path.read_text(encoding="utf-8")
        assert_zero_kernelfuzz_imports(repro_source)
        sub = run_reproducer_subprocess(
            repro_source,
            cwd=Path.cwd(),
            extra_env={"CUDA_LAUNCH_BLOCKING": "1"} if sticky else None,
        )
        repro_verified = sub.failed_as_expected

    return AuditEntry(
        suite=target.suite,
        name=target.name,
        status=status,
        repro_path=repro_path,
        repro_verified=repro_verified,
        reason=reason,
        trials_run=trials_run,
        sticky_cuda_fault=sticky,
    )


def run_oss_audit(
    *,
    suites: tuple[str, ...] = ("torch", "liger", "fla"),
    device: str = "cpu",
    trials: int = 25,
    seed: int = 0,
    out_dir: Path | None = None,
    gpu_pytest_summary: str | None = None,
    isolate_subprocesses: bool = True,
    target_timeout: float = 300.0,
) -> AuditSummary:
    """Run fuzz audits across selected installed OSS kernel suites and save report/reproducers."""
    env = collect_environment_info()
    targets, skipped = discover_audit_targets(suites, device)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[AuditEntry] = []
    total = len(targets)
    for idx, target in enumerate(targets, start=1):
        print(f"[{idx}/{total}] auditing {target.name}...", flush=True)
        target_seed = seed + (idx - 1) * 1000
        if isolate_subprocesses:
            entry = _audit_target_isolated(
                target,
                device=device,
                trials=trials,
                seed=target_seed,
                out_dir=out_dir,
                timeout=target_timeout,
            )
        else:
            entry = _audit_target_in_process(
                target,
                device=device,
                trials=trials,
                seed=target_seed,
                out_dir=out_dir,
            )
        entries.append(entry)

    report_path = (out_dir / "audit_report.md") if out_dir is not None else None
    summary = AuditSummary(
        environment=env,
        entries=tuple(entries),
        skipped_suites=tuple(skipped),
        report_path=report_path,
        gpu_pytest_summary=gpu_pytest_summary,
    )
    if report_path is not None:
        report_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary


def _worker_main(argv: Sequence[str] | None = None) -> int:
    """Internal subprocess worker auditing a single discovered OSS target."""
    parser = argparse.ArgumentParser(description="kernelfuzz isolated single-target audit worker")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--repro-dir", default=None)
    args = parser.parse_args(argv)

    targets, _ = discover_audit_targets((args.suite,), args.device)
    matched = next((t for t in targets if t.name == args.target), None)
    result_path = Path(args.result_json)
    if matched is None:
        payload: dict[str, Any] = {
            "status": "SKIP",
            "trials_run": 0,
            "reason": f"Target {args.target!r} not discovered in suite {args.suite!r}",
            "sticky_cuda_fault": False,
        }
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        return 2

    cfg = FuzzConfig(trials=args.trials, seed=args.seed, device=args.device)
    report = fuzz_kernel(matched.fn, matched.spec, config=cfg)

    if report.passed:
        payload = {
            "status": "PASS",
            "trials_run": report.trials_run,
            "reason": "All contracts passed",
            "sticky_cuda_fault": False,
        }
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        return 0

    primary = report.shrunk_failure or report.failures[0]
    sticky = is_sticky_cuda_fault(primary.message)
    repro_path_str: str | None = None
    if args.repro_dir is not None and report.reproducer_code is not None:
        repro_dir = Path(args.repro_dir)
        repro_dir.mkdir(parents=True, exist_ok=True)
        repro_path = repro_dir / _safe_repro_filename(matched.name)
        assert_zero_kernelfuzz_imports(report.reproducer_code)
        repro_path.write_text(report.reproducer_code, encoding="utf-8")
        repro_path_str = str(repro_path)

    detail = (
        f"`{primary.kind.value}` ({report.initial_elements} -> "
        f"{report.shrunk_elements} elems): {primary.message[:120]}"
    )
    payload = {
        "status": "FAIL",
        "trials_run": report.trials_run,
        "reason": detail,
        "failure_kind": primary.kind.value,
        "contract": primary.contract.value,
        "repro_path": repro_path_str,
        "sticky_cuda_fault": sticky,
    }
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    return 1


def run_gpu_pytest_check(repo_root: Path) -> tuple[int, str]:
    """Run ``pytest -m gpu`` in a subprocess and return ``(exit_code, formatted_summary)``."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "gpu", "-v"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
    status = "PASSED" if proc.returncode == 0 else f"FAILED (exit={proc.returncode})"
    summary = f"**Status**: {status}\n\n```text\n{tail}\n```"
    return proc.returncode, summary


if __name__ == "__main__":
    raise SystemExit(_worker_main())
