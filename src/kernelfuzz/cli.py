"""Command-line interface for kernelfuzz (`kernelfuzz run|audit|verify-repro`)."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from kernelfuzz.audit import render_markdown_report, run_oss_audit
from kernelfuzz.codegen import assert_zero_kernelfuzz_imports, run_reproducer_subprocess
from kernelfuzz.runner import fuzz_kernel
from kernelfuzz.spec import DimSpec, FuzzConfig, KernelSpec, TensorSpec, dtype_from_name


def _import_callable(target: str) -> Callable[..., Any]:
    if ":" not in target:
        raise ValueError(f"Target must be in 'module:callable' format, got {target!r}")
    mod_name, attr_path = target.split(":", 1)
    obj: Any = importlib.import_module(mod_name)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Imported target {target!r} is not callable")
    return cast(Callable[..., Any], obj)


def _cmd_run(args: argparse.Namespace) -> int:
    fn = _import_callable(args.target)
    dtypes = tuple(dtype_from_name(d.strip()) for d in args.dtypes.split(",") if d.strip())
    dim_names = [f"D{i}" for i in range(args.ndim)]
    dim_specs = {
        name: DimSpec(name, min_size=1, max_size=args.max_dim, allow_zero=(i == 0))
        for i, name in enumerate(dim_names)
    }
    inputs = tuple(
        TensorSpec(f"x{i}", tuple(dim_names), dtypes=dtypes) for i in range(args.num_inputs)
    )
    spec = KernelSpec(
        name=args.target,
        inputs=inputs,
        dim_specs=dim_specs,
        target_import=args.target,
    )
    cfg = FuzzConfig(trials=args.trials, seed=args.seed, device=args.device)
    report = fuzz_kernel(fn, spec, config=cfg)

    if report.passed:
        print(
            f"PASS: `{args.target}` passed {report.trials_run} trials "
            f"(seed={report.seed}, device={report.device})."
        )
        return 0

    failure = report.shrunk_failure or report.failures[0]
    print(f"FAIL: `{args.target}` violated `{failure.contract.value}` ({failure.kind.value})")
    print(f"  message: {failure.message}")
    print(
        f"  shrunk : {report.initial_elements} -> {report.shrunk_elements} elements "
        f"({report.shrink_steps} steps)"
    )
    if args.out_dir and report.reproducer_code is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in args.target)
        repro_path = out_dir / f"repro_{safe}.py"
        repro_path.write_text(report.reproducer_code, encoding="utf-8")
        print(f"  repro  : {repro_path}")
    return 1


def _cmd_audit(args: argparse.Namespace) -> int:
    suites = tuple(s.strip() for s in args.targets.split(",") if s.strip())
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir) if args.out_dir else None
    summary = run_oss_audit(
        suites=suites,
        device=device,
        trials=args.trials,
        seed=args.seed,
        out_dir=out_dir,
    )
    print(render_markdown_report(summary))
    return 1 if summary.failed_count > 0 else 0


def _cmd_verify_repro(args: argparse.Namespace) -> int:
    path = Path(args.repro_path)
    source = path.read_text(encoding="utf-8")
    assert_zero_kernelfuzz_imports(source)
    codes: list[int] = []
    for _ in range(args.repeat):
        res = run_reproducer_subprocess(source, cwd=Path.cwd())
        codes.append(res.returncode)
    if all(c != 0 for c in codes):
        print(
            f"VERIFIED: {path} has 0 kernelfuzz imports and reproduced failure "
            f"{args.repeat}/{args.repeat} times in fresh subprocesses."
        )
        return 0
    print(f"NOT REPRODUCED: {path} exited with codes {codes}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernelfuzz",
        description="Self-differential GPU kernel & CUDA-Graph contract fuzzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Fuzz a single Python/PyTorch/Triton callable.")
    p_run.add_argument("target", help="Import path in 'module:callable' format.")
    p_run.add_argument("--trials", type=int, default=30)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--device", type=str, default="cpu")
    p_run.add_argument("--ndim", type=int, default=2)
    p_run.add_argument("--num-inputs", type=int, default=1)
    p_run.add_argument("--max-dim", type=int, default=33)
    p_run.add_argument("--dtypes", type=str, default="float32,float16,bfloat16")
    p_run.add_argument("--out-dir", type=str, default=None)
    p_run.set_defaults(func=_cmd_run)

    p_audit = sub.add_parser(
        "audit",
        help="Audit installed OSS ops (torch, liger, fla) and emit a Markdown report.",
    )
    p_audit.add_argument("--targets", type=str, default="torch,liger,fla")
    p_audit.add_argument("--device", type=str, default="auto")
    p_audit.add_argument("--trials", type=int, default=25)
    p_audit.add_argument("--seed", type=int, default=0)
    p_audit.add_argument("--out-dir", type=str, default="audit_out")
    p_audit.set_defaults(func=_cmd_audit)

    p_ver = sub.add_parser(
        "verify-repro",
        help="AST-check zero kernelfuzz imports and run a reproducer in fresh subprocesses.",
    )
    p_ver.add_argument("repro_path", help="Path to standalone reproducer script.")
    p_ver.add_argument("--repeat", type=int, default=2)
    p_ver.set_defaults(func=_cmd_verify_repro)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    raise SystemExit(main())
