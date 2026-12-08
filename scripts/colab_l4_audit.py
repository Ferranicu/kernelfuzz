"""Single-command Colab L4 runner for GPU tests and OSS kernel auditing.

Usage on Google Colab L4 (after `pip install --no-deps -e .`):
    python scripts/colab_l4_audit.py --out-dir audit_out

Preserves Colab's preinstalled CUDA/PyTorch/Triton stack, runs `pytest -m gpu`,
audits installed OSS ops (`torch.nn.functional`, `liger_kernel`, `fla`) in
isolated subprocesses (persisting active trials before sticky CUDA crashes for
`CUDA_LAUNCH_BLOCKING=1` reproducer recovery), saves all standalone reproducers,
and writes `audit_out/audit_report.md`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kernelfuzz.audit import (  # noqa: E402
    collect_environment_info,
    render_markdown_report,
    run_gpu_pytest_check,
    run_oss_audit,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-command Colab L4 GPU test + OSS kernel audit runner."
    )
    parser.add_argument("--out-dir", type=str, default="audit_out")
    parser.add_argument("--targets", type=str, default="torch,liger,fla")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-timeout", type=float, default=900.0)
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip running pytest -m gpu before auditing OSS kernels.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow running the OSS audit on CPU if CUDA is unavailable (skips GPU pytest).",
    )
    args = parser.parse_args(argv)

    env = collect_environment_info()
    print("=== kernelfuzz Colab L4 Runner Environment ===", flush=True)
    for k, v in env.items():
        print(f"  {k}: {v}", flush=True)

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not args.allow_cpu:
        print(
            "ERROR: CUDA is not available. Run on a Colab L4 / CUDA host, "
            "or pass --allow-cpu for a CPU-only dry run.",
            file=sys.stderr,
        )
        return 2

    gpu_exit = 0
    gpu_summary: str | None = None
    if args.skip_pytest:
        gpu_summary = "Skipped (`--skip-pytest`)."
    elif has_cuda:
        print("\n=== Running GPU mutant & CUDA-Graph test suite (pytest -m gpu) ===", flush=True)
        gpu_exit, gpu_summary = run_gpu_pytest_check(ROOT)
        print(gpu_summary, flush=True)
    else:
        gpu_summary = "Skipped (`--allow-cpu` on non-CUDA host)."

    device = "cuda" if has_cuda else "cpu"
    suites = tuple(s.strip() for s in args.targets.split(",") if s.strip())
    out_dir = Path(args.out_dir)

    print(f"\n=== Auditing OSS kernels ({', '.join(suites)}) on {device} ===", flush=True)
    summary = run_oss_audit(
        suites=suites,
        device=device,
        trials=args.trials,
        seed=args.seed,
        out_dir=out_dir,
        gpu_pytest_summary=gpu_summary,
        target_timeout=args.target_timeout,
    )
    print(render_markdown_report(summary), flush=True)
    print(f"Report written to: {summary.report_path}", flush=True)
    saved_repros = [e for e in summary.entries if e.repro_path is not None]
    if saved_repros:
        print("Saved reproducers:", flush=True)
        for e in saved_repros:
            status_tag = (
                "verified"
                if e.repro_verified is True
                else ("unverified" if e.repro_verified is False else "saved")
            )
            print(f"  - {e.name}: {e.repro_path} ({status_tag})", flush=True)

    if gpu_exit != 0 or summary.failed_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
