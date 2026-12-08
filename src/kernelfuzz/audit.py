"""OSS kernel discovery, audit runner, and Markdown report generator.

Audits installed operators from ``torch.nn.functional``, ``liger_kernel``,
and ``fla`` (flash-linear-attention), shrinking any detected violations into
standalone zero-import reproducers and verifying them in fresh subprocesses.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import inspect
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

from kernelfuzz.canary import _compute_layout_geometry
from kernelfuzz.codegen import (
    assert_zero_kernelfuzz_imports,
    emit_standalone_reproducer,
    run_reproducer_subprocess,
)
from kernelfuzz.runner import fuzz_kernel, is_sticky_cuda_fault
from kernelfuzz.spec import (
    DimSpec,
    FailureKind,
    FailureRecord,
    FuzzCase,
    FuzzConfig,
    FuzzReport,
    KernelSpec,
    TensorSpec,
    fuzz_case_from_dict,
    fuzz_case_to_dict,
)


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


def _try_import(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def _resolve_attr(
    candidates: Sequence[tuple[str, str]],
) -> tuple[str, str, Any] | None:
    """Resolve the first existing ``(module_name, attr_name, obj)`` from ``candidates``."""
    for mod_name, attr_name in candidates:
        mod = _try_import(mod_name)
        if mod is None:
            continue
        obj = getattr(mod, attr_name, None)
        if obj is not None:
            return mod_name, attr_name, obj
    return None


def _introspect_params(obj: Any) -> list[inspect.Parameter] | None:
    """Safely inspect callable or ``autograd.Function.forward`` parameters (excluding ctx/self)."""
    target = getattr(obj, "forward", obj) if hasattr(obj, "apply") else obj
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if params and params[0].name in ("ctx", "self", "cls"):
        params = params[1:]
    return params


def _discover_liger_targets(device: str) -> tuple[list[AuditTarget], str | None]:
    if not device.startswith("cuda"):
        return [], "liger_kernel requires CUDA"
    if _try_import("liger_kernel") is None:
        return [], "liger_kernel not installed"

    targets: list[AuditTarget] = []
    dtypes = (torch.float16, torch.bfloat16, torch.float32)

    # 1. LigerRMSNormFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerRMSNormFunction"),
            ("liger_kernel.ops.rms_norm", "LigerRMSNormFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, rms_fn = found
        params = _introspect_params(rms_fn)
        pnames = [p.name for p in params] if params else ["X", "W", "eps", "offset", "casting_mode"]
        trailing: list[Any] = []
        defaults_map: dict[str, Any] = {
            "eps": 1e-6,
            "offset": 0.0,
            "casting_mode": "llama",
            "in_place": False,
        }
        for name in pnames[2:]:
            if name in defaults_map:
                trailing.append(defaults_map[name])
            else:
                break
        trailing_tuple = tuple(trailing)
        trailing_repr = ", ".join(repr(v) for v in trailing_tuple)
        setup_call = (
            f"{attr_name}.apply(x, w, {trailing_repr})"
            if trailing_repr
            else f"{attr_name}.apply(x, w)"
        )
        targets.append(
            AuditTarget(
                suite="liger",
                name="liger_kernel.LigerRMSNormFunction",
                fn=lambda x, w, _f=rms_fn, _t=trailing_tuple: _f.apply(x, w, *_t),
                spec=KernelSpec(
                    name="liger_kernel.LigerRMSNormFunction",
                    inputs=(
                        TensorSpec("x", ("B", "T", "H"), dtypes=dtypes),
                        TensorSpec("w", ("H",), dtypes=dtypes, allow_broadcast=False),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    target_setup=(
                        f"from {mod_name} import {attr_name}\nkernel_fn = lambda x, w: {setup_call}"
                    ),
                    max_extreme_magnitude=100.0,
                ),
            )
        )

    # 2. LigerLayerNormFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerLayerNormFunction"),
            ("liger_kernel.ops.layer_norm", "LigerLayerNormFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, ln_fn = found
        params = _introspect_params(ln_fn)
        has_eps = params is None or len(params) >= 4
        ln_call = f"{attr_name}.apply(x, w, b, 1e-6)" if has_eps else f"{attr_name}.apply(x, w, b)"
        targets.append(
            AuditTarget(
                suite="liger",
                name="liger_kernel.LigerLayerNormFunction",
                fn=(
                    (lambda x, w, b, _f=ln_fn: _f.apply(x, w, b, 1e-6))
                    if has_eps
                    else (lambda x, w, b, _f=ln_fn: _f.apply(x, w, b))
                ),
                spec=KernelSpec(
                    name="liger_kernel.LigerLayerNormFunction",
                    inputs=(
                        TensorSpec("x", ("B", "T", "H"), dtypes=dtypes),
                        TensorSpec("w", ("H",), dtypes=dtypes, allow_broadcast=False),
                        TensorSpec("b", ("H",), dtypes=dtypes, allow_broadcast=False),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    target_setup=(
                        f"from {mod_name} import {attr_name}\nkernel_fn = lambda x, w, b: {ln_call}"
                    ),
                    max_extreme_magnitude=100.0,
                ),
            )
        )

    # 3. LigerSiLUMulFunction (SwiGLU)
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerSiLUMulFunction"),
            ("liger_kernel.ops.swiglu", "LigerSiLUMulFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, swiglu_fn = found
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
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    max_extreme_magnitude=20.0,
                ),
            )
        )

    # 4. LigerGEGLUMulFunction / LigerGELUMulFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerGEGLUMulFunction"),
            ("liger_kernel.ops", "LigerGELUMulFunction"),
            ("liger_kernel.ops.geglu", "LigerGELUMulFunction"),
            ("liger_kernel.ops.geglu", "LigerGEGLUMulFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, geglu_fn = found
        targets.append(
            AuditTarget(
                suite="liger",
                name=f"liger_kernel.{attr_name}",
                fn=geglu_fn.apply,
                spec=KernelSpec(
                    name=f"liger_kernel.{attr_name}",
                    inputs=(
                        TensorSpec("a", ("B", "T", "H"), dtypes=dtypes),
                        TensorSpec("b", ("B", "T", "H"), dtypes=dtypes),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    max_extreme_magnitude=20.0,
                ),
            )
        )

    # 5. LigerRopeFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerRopeFunction"),
            ("liger_kernel.ops.rope", "LigerRopeFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, rope_fn = found
        params = _introspect_params(rope_fn)
        if params is None or len(params) >= 4:
            targets.append(
                AuditTarget(
                    suite="liger",
                    name="liger_kernel.LigerRopeFunction",
                    fn=rope_fn.apply,
                    spec=KernelSpec(
                        name="liger_kernel.LigerRopeFunction",
                        inputs=(
                            TensorSpec(
                                "q",
                                ("B", "H", "T", "D"),
                                dtypes=dtypes,
                                may_mutate=True,
                                allow_broadcast=False,
                            ),
                            TensorSpec(
                                "k",
                                ("B", "H", "T", "D"),
                                dtypes=dtypes,
                                may_mutate=True,
                                allow_broadcast=False,
                            ),
                            TensorSpec("cos", ("B", "T", "D"), dtypes=dtypes),
                            TensorSpec("sin", ("B", "T", "D"), dtypes=dtypes),
                        ),
                        dim_specs={
                            "B": DimSpec("B", 1, 3, allow_zero=True),
                            "H": DimSpec("H", 1, 5),
                            "T": DimSpec("T", 1, 33),
                            "D": DimSpec("D", 16, 64, multiple_of=2),
                        },
                        target_import=f"{mod_name}:{attr_name}.apply",
                        max_extreme_magnitude=20.0,
                    ),
                )
            )

    # 6. LigerCrossEntropyFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerCrossEntropyFunction"),
            ("liger_kernel.ops.cross_entropy", "LigerCrossEntropyFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, ce_fn = found
        params = _introspect_params(ce_fn)
        if params is None or len(params) >= 2:
            ce_defaults: dict[str, Any] = {
                "weight": None,
                "ignore_index": -100,
                "lse_square_scale": 0.0,
                "label_smoothing": 0.0,
                "reduction": "mean",
                "softcap": None,
                "return_z_loss": False,
            }
            ce_trailing: list[Any] = []
            if params is None:
                ce_trailing.append(None)
            else:
                last_needed = 1
                for idx_p in range(2, len(params)):
                    p = params[idx_p]
                    if p.name == "weight" or p.default is inspect.Parameter.empty:
                        last_needed = idx_p
                for idx_p in range(2, last_needed + 1):
                    p = params[idx_p]
                    if p.name in ce_defaults:
                        ce_trailing.append(ce_defaults[p.name])
                    elif p.default is not inspect.Parameter.empty:
                        ce_trailing.append(p.default)
                    else:
                        break
            ce_trailing_tuple = tuple(ce_trailing)
            ce_trailing_repr = ", ".join(repr(v) for v in ce_trailing_tuple)
            ce_call = (
                f"{attr_name}.apply(logits, target, {ce_trailing_repr})"
                if ce_trailing_repr
                else f"{attr_name}.apply(logits, target)"
            )
            targets.append(
                AuditTarget(
                    suite="liger",
                    name="liger_kernel.LigerCrossEntropyFunction",
                    fn=lambda logits, target, _f=ce_fn, _t=ce_trailing_tuple: _f.apply(
                        logits, target, *_t
                    ),
                    spec=KernelSpec(
                        name="liger_kernel.LigerCrossEntropyFunction",
                        inputs=(
                            TensorSpec("logits", ("N", "V"), dtypes=dtypes),
                            TensorSpec(
                                "target",
                                ("N",),
                                dtypes=(torch.int64,),
                                value_range=(0.0, 16.0),
                                allow_broadcast=False,
                            ),
                        ),
                        dim_specs={
                            "N": DimSpec("N", 1, 33),
                            "V": DimSpec("V", 16, 257),
                        },
                        target_import=f"{mod_name}:{attr_name}.apply",
                        target_setup=(
                            f"from {mod_name} import {attr_name}\n"
                            f"kernel_fn = lambda logits, target: {ce_call}"
                        ),
                        max_extreme_magnitude=20.0,
                    ),
                )
            )

    # 7. LigerFusedLinearCrossEntropyFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerFusedLinearCrossEntropyFunction"),
            (
                "liger_kernel.ops.fused_linear_cross_entropy",
                "LigerFusedLinearCrossEntropyFunction",
            ),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, flce_fn = found
        params = _introspect_params(flce_fn)
        if params is None or len(params) >= 3:
            targets.append(
                AuditTarget(
                    suite="liger",
                    name="liger_kernel.LigerFusedLinearCrossEntropyFunction",
                    fn=flce_fn.apply,
                    spec=KernelSpec(
                        name="liger_kernel.LigerFusedLinearCrossEntropyFunction",
                        inputs=(
                            TensorSpec("x", ("N", "H"), dtypes=dtypes),
                            TensorSpec("weight", ("V", "H"), dtypes=dtypes),
                            TensorSpec(
                                "target",
                                ("N",),
                                dtypes=(torch.int64,),
                                value_range=(0.0, 16.0),
                                allow_broadcast=False,
                            ),
                        ),
                        dim_specs={
                            "N": DimSpec("N", 1, 17),
                            "H": DimSpec("H", 16, 129),
                            "V": DimSpec("V", 16, 129),
                        },
                        target_import=f"{mod_name}:{attr_name}.apply",
                        max_extreme_magnitude=10.0,
                    ),
                )
            )

    # 8. LigerDytFunction / LigerDyTFunction (Dynamic Tanh)
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerDytFunction"),
            ("liger_kernel.ops", "LigerDyTFunction"),
            ("liger_kernel.ops.dyt", "LigerDytFunction"),
            ("liger_kernel.ops.dyt", "LigerDyTFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, dyt_fn = found
        params = _introspect_params(dyt_fn)
        pnames = [p.name.lower() for p in params] if params else ["x", "alpha", "gamma", "beta"]
        dyt_inputs: list[TensorSpec] = [TensorSpec("x", ("B", "T", "H"), dtypes=dtypes)]
        if len(pnames) >= 2:
            dyt_inputs.append(
                TensorSpec(
                    "alpha",
                    (1,),
                    dtypes=dtypes,
                    allow_broadcast=False,
                    allow_non_contiguous=False,
                )
            )
        if len(pnames) >= 3 and any(k in pnames[2] for k in ("gamma", "weight", "w")):
            dyt_inputs.append(TensorSpec("gamma", ("H",), dtypes=dtypes, allow_broadcast=False))
        if len(pnames) >= 4 and any(k in pnames[3] for k in ("beta", "bias", "b")):
            dyt_inputs.append(TensorSpec("beta", ("H",), dtypes=dtypes, allow_broadcast=False))
        targets.append(
            AuditTarget(
                suite="liger",
                name=f"liger_kernel.{attr_name}",
                fn=dyt_fn.apply,
                spec=KernelSpec(
                    name=f"liger_kernel.{attr_name}",
                    inputs=tuple(dyt_inputs),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    max_extreme_magnitude=20.0,
                ),
            )
        )

    # 9. LigerGroupNormFunction
    found = _resolve_attr(
        (
            ("liger_kernel.ops", "LigerGroupNormFunction"),
            ("liger_kernel.ops.group_norm", "LigerGroupNormFunction"),
        )
    )
    if found is not None and hasattr(found[2], "apply"):
        mod_name, attr_name, gn_fn = found
        params = _introspect_params(gn_fn)
        pnames = [p.name.lower() for p in params] if params else []
        has_num_channels = "num_channels" in pnames
        channels_first = (
            has_num_channels
            and "num_groups" in pnames
            and pnames.index("num_channels") < pnames.index("num_groups")
        )
        if channels_first:

            def _gn_channels_first(
                x: torch.Tensor,
                w: torch.Tensor,
                b: torch.Tensor,
                _f: Any = gn_fn,
            ) -> Any:
                return _f.apply(x, w, b, x.shape[1], 4, 1e-6)

            gn_callable: Callable[..., Any] = _gn_channels_first
            gn_setup = (
                f"from {mod_name} import {attr_name}\n"
                f"kernel_fn = lambda x, w, b: {attr_name}.apply(x, w, b, x.shape[1], 4, 1e-6)"
            )
        elif has_num_channels:

            def _gn_groups_first(
                x: torch.Tensor,
                w: torch.Tensor,
                b: torch.Tensor,
                _f: Any = gn_fn,
            ) -> Any:
                return _f.apply(x, w, b, 4, x.shape[1], 1e-6)

            gn_callable = _gn_groups_first
            gn_setup = (
                f"from {mod_name} import {attr_name}\n"
                f"kernel_fn = lambda x, w, b: {attr_name}.apply(x, w, b, 4, x.shape[1], 1e-6)"
            )
        else:

            def _gn_no_channels(
                x: torch.Tensor,
                w: torch.Tensor,
                b: torch.Tensor,
                _f: Any = gn_fn,
            ) -> Any:
                return _f.apply(x, w, b, 4, 1e-6)

            gn_callable = _gn_no_channels
            gn_setup = (
                f"from {mod_name} import {attr_name}\n"
                f"kernel_fn = lambda x, w, b: {attr_name}.apply(x, w, b, 4, 1e-6)"
            )
        targets.append(
            AuditTarget(
                suite="liger",
                name="liger_kernel.LigerGroupNormFunction",
                fn=gn_callable,
                spec=KernelSpec(
                    name="liger_kernel.LigerGroupNormFunction",
                    inputs=(
                        TensorSpec("x", ("B", "C", "L"), dtypes=dtypes),
                        TensorSpec("w", ("C",), dtypes=dtypes, allow_broadcast=False),
                        TensorSpec("b", ("C",), dtypes=dtypes, allow_broadcast=False),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 4, allow_zero=True),
                        "C": DimSpec("C", 8, 64, multiple_of=4),
                        "L": DimSpec("L", 4, 33),
                    },
                    target_import=f"{mod_name}:{attr_name}.apply",
                    target_setup=gn_setup,
                    max_extreme_magnitude=50.0,
                ),
            )
        )

    if not targets:
        return [], "liger_kernel installed but no known op entrypoints discovered"
    return targets, None


def _discover_fla_targets(device: str) -> tuple[list[AuditTarget], str | None]:
    if not device.startswith("cuda"):
        return [], "fla (flash-linear-attention) requires CUDA"
    if _try_import("fla") is None:
        return [], "fla not installed"

    targets: list[AuditTarget] = []
    dtypes_lp = (torch.float16, torch.bfloat16)
    dtypes_3 = (torch.float16, torch.bfloat16, torch.float32)
    seq_dims = {
        "B": DimSpec("B", 1, 3),
        "T": DimSpec("T", 16, 65),
        "H": DimSpec("H", 1, 4),
        "D": DimSpec("D", 16, 64, multiple_of=16),
    }

    # 1. fla.ops.utils.softmax_fwd
    found = _resolve_attr(
        (
            ("fla.ops.utils.softmax", "softmax_fwd"),
            ("fla.ops.utils", "softmax_fwd"),
        )
    )
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name="fla.ops.utils.softmax_fwd",
                fn=fn_obj,
                spec=KernelSpec(
                    name="fla.ops.utils.softmax_fwd",
                    inputs=(TensorSpec("x", ("B", "T", "H"), dtypes=dtypes_3),),
                    dim_specs={
                        "B": DimSpec("B", 1, 4),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=50.0,
                ),
            )
        )

    # 2. fla.ops.utils.logsumexp_fwd
    found = _resolve_attr(
        (
            ("fla.ops.utils.logsumexp", "logsumexp_fwd"),
            ("fla.ops.utils", "logsumexp_fwd"),
        )
    )
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name="fla.ops.utils.logsumexp_fwd",
                fn=fn_obj,
                spec=KernelSpec(
                    name="fla.ops.utils.logsumexp_fwd",
                    inputs=(TensorSpec("x", ("B", "T", "H"), dtypes=dtypes_3),),
                    dim_specs={
                        "B": DimSpec("B", 1, 4),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 257),
                    },
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=50.0,
                ),
            )
        )

    # 3 & 4. fla.ops.gla.{chunk_gla, fused_recurrent_gla}
    for op_name in ("chunk_gla", "fused_recurrent_gla"):
        found = _resolve_attr((("fla.ops.gla", op_name),))
        if found is None or not callable(found[2]):
            continue
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.ops.gla.{op_name}",
                fn=fn_obj,
                spec=KernelSpec(
                    name=f"fla.ops.gla.{op_name}",
                    inputs=(
                        TensorSpec("q", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("k", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("v", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec(
                            "g",
                            ("B", "T", "H", "D"),
                            dtypes=dtypes_lp,
                            value_range=(-4.0, -0.1),
                        ),
                    ),
                    dim_specs=dict(seq_dims),
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=10.0,
                ),
            )
        )

    # 5 & 6. fla.ops.retention.{chunk_retention, fused_recurrent_retention}
    for op_name in ("chunk_retention", "fused_recurrent_retention"):
        found = _resolve_attr((("fla.ops.retention", op_name),))
        if found is None or not callable(found[2]):
            continue
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.ops.retention.{op_name}",
                fn=fn_obj,
                spec=KernelSpec(
                    name=f"fla.ops.retention.{op_name}",
                    inputs=(
                        TensorSpec("q", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("k", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("v", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                    ),
                    dim_specs=dict(seq_dims),
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=10.0,
                ),
            )
        )

    # 7 & 8. fla.ops.gated_delta_rule.{chunk_gated_delta_rule, fused_recurrent_gated_delta_rule}
    for op_name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"):
        found = _resolve_attr((("fla.ops.gated_delta_rule", op_name),))
        if found is None or not callable(found[2]):
            continue
        mod_name, attr_name, fn_obj = found
        params = _introspect_params(fn_obj)
        pnames = [p.name for p in params] if params else ["q", "k", "v", "g", "beta"]
        g_spec = TensorSpec("g", ("B", "T", "H"), dtypes=dtypes_lp, value_range=(-4.0, -0.1))
        beta_spec = TensorSpec("beta", ("B", "T", "H"), dtypes=dtypes_lp, value_range=(0.01, 0.99))
        extra_kw: dict[str, Any] = {}
        if "use_qk_l2norm_in_kernel" in pnames:
            extra_kw["use_qk_l2norm_in_kernel"] = True

        # Bind `g` and `beta` by keyword so signatures with optional `gk=None, gv=None`
        # (e.g. `fused_recurrent_gated_delta_rule(q, k, v, g=None, gk=None, gv=None, beta=None)`)
        # never bind `beta` positionally to `gk`.
        if "g" in pnames and "beta" in pnames:

            def _gdr_kw_call(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                g: torch.Tensor,
                beta: torch.Tensor,
                _f: Any = fn_obj,
                **kw: Any,
            ) -> Any:
                return _f(q, k, v, g=g, beta=beta, **kw)

            gdr_fn: Callable[..., Any] = _gdr_kw_call
            gdr_setup: str | None = (
                f"from {mod_name} import {attr_name}\n"
                f"kernel_fn = lambda q, k, v, g, beta, **kw: "
                f"{attr_name}(q, k, v, g=g, beta=beta, **kw)"
            )
            tail_specs = (g_spec, beta_spec)
        else:
            gdr_fn = fn_obj
            gdr_setup = None
            if len(pnames) >= 5 and pnames[3] == "beta" and pnames[4] == "g":
                tail_specs = (beta_spec, g_spec)
            else:
                tail_specs = (g_spec, beta_spec)

        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.ops.gated_delta_rule.{op_name}",
                fn=gdr_fn,
                spec=KernelSpec(
                    name=f"fla.ops.gated_delta_rule.{op_name}",
                    inputs=(
                        TensorSpec("q", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("k", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("v", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        *tail_specs,
                    ),
                    dim_specs=dict(seq_dims),
                    static_kwargs=extra_kw,
                    target_import=f"{mod_name}:{attr_name}",
                    target_setup=gdr_setup,
                    max_extreme_magnitude=4.0,
                ),
            )
        )

    # 9. fla.ops.simple_gla.chunk_simple_gla
    found = _resolve_attr((("fla.ops.simple_gla", "chunk_simple_gla"),))
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name="fla.ops.simple_gla.chunk_simple_gla",
                fn=fn_obj,
                spec=KernelSpec(
                    name="fla.ops.simple_gla.chunk_simple_gla",
                    inputs=(
                        TensorSpec("q", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("k", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec("v", ("B", "T", "H", "D"), dtypes=dtypes_lp),
                        TensorSpec(
                            "g",
                            ("B", "T", "H"),
                            dtypes=dtypes_lp,
                            value_range=(-4.0, -0.1),
                        ),
                    ),
                    dim_specs=dict(seq_dims),
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=10.0,
                ),
            )
        )

    # 10. fla.modules.norm.layernorm / fla.modules.rmsnorm (functional rms_norm)
    found = _resolve_attr(
        (
            ("fla.modules.norm.layernorm", "rms_norm"),
            ("fla.modules.rmsnorm", "rms_norm"),
            ("fla.modules.rmsnorm", "rmsnorm"),
            ("fla.modules", "rms_norm"),
        )
    )
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        params = _introspect_params(fn_obj)
        rms_inputs: list[TensorSpec] = [
            TensorSpec("x", ("B", "T", "H"), dtypes=dtypes_3),
            TensorSpec("weight", ("H",), dtypes=dtypes_3, allow_broadcast=False),
        ]
        if (
            params is not None
            and len(params) >= 3
            and params[2].default is inspect.Parameter.empty
            and "bias" in params[2].name.lower()
        ):
            rms_inputs.append(TensorSpec("bias", ("H",), dtypes=dtypes_3, allow_broadcast=False))
        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.modules.{attr_name}",
                fn=fn_obj,
                spec=KernelSpec(
                    name=f"fla.modules.{attr_name}",
                    inputs=tuple(rms_inputs),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 128, multiple_of=16),
                    },
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=100.0,
                ),
            )
        )

    # 11. fla.modules.norm.layernorm / fla.modules.layernorm (functional layer_norm)
    found = _resolve_attr(
        (
            ("fla.modules.norm.layernorm", "layer_norm"),
            ("fla.modules.layernorm", "layer_norm"),
            ("fla.modules.layernorm", "layernorm"),
            ("fla.modules", "layer_norm"),
        )
    )
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.modules.{attr_name}",
                fn=fn_obj,
                spec=KernelSpec(
                    name=f"fla.modules.{attr_name}",
                    inputs=(
                        TensorSpec("x", ("B", "T", "H"), dtypes=dtypes_3),
                        TensorSpec("weight", ("H",), dtypes=dtypes_3, allow_broadcast=False),
                        TensorSpec("bias", ("H",), dtypes=dtypes_3, allow_broadcast=False),
                    ),
                    dim_specs={
                        "B": DimSpec("B", 1, 5, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 16, 128, multiple_of=16),
                    },
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=100.0,
                ),
            )
        )

    # 12. fla.modules.norm.l2norm (functional l2_norm)
    found = _resolve_attr(
        (
            ("fla.modules.norm.l2norm", "l2_norm"),
            ("fla.modules.norm.l2norm", "l2norm"),
            ("fla.modules.l2norm", "l2_norm"),
        )
    )
    if found is not None and callable(found[2]):
        mod_name, attr_name, fn_obj = found
        targets.append(
            AuditTarget(
                suite="fla",
                name=f"fla.modules.{attr_name}",
                fn=fn_obj,
                spec=KernelSpec(
                    name=f"fla.modules.{attr_name}",
                    inputs=(TensorSpec("x", ("B", "T", "H", "D"), dtypes=dtypes_3),),
                    dim_specs={
                        "B": DimSpec("B", 1, 3, allow_zero=True),
                        "T": DimSpec("T", 1, 33),
                        "H": DimSpec("H", 1, 4),
                        "D": DimSpec("D", 16, 64, multiple_of=16),
                    },
                    target_import=f"{mod_name}:{attr_name}",
                    max_extreme_magnitude=50.0,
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
        safe_detail = detail.replace("|", "\\|")
        lines.append(
            f"| `{e.suite}` | `{e.name}` | **{e.status}** | {trials} | "
            f"{safe_detail} | {repro_col} |"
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


def _describe_case_geometry(case: FuzzCase) -> list[dict[str, Any]]:
    """Compute exact materialized shape, strides, offset, dtype, and layout for each tensor."""
    geoms: list[dict[str, Any]] = []
    for tc in case.tensors:
        strides: tuple[int, ...]
        if tc.alias_of is not None and 0 <= tc.alias_of < len(geoms):
            base = geoms[tc.alias_of]
            base_strides = tuple(int(s) for s in base["strides"])
            if tc.alias_mode == "transpose" and len(base_strides) == 2:
                strides = (base_strides[1], base_strides[0])
            else:
                strides = base_strides
            offset = int(base["storage_offset"])
        else:
            strides, offset, _ = _compute_layout_geometry(
                tc.shape,
                tc.layout,
                offset=tc.offset,
                row_pad=tc.row_pad,
                step=tc.step,
                head_canary=tc.head_canary,
                tail_canary=tc.tail_canary,
                transpose_dims=tc.transpose_dims,
                broadcast_dims=tc.broadcast_dims,
            )
        geoms.append(
            {
                "name": tc.name,
                "shape": list(tc.shape),
                "strides": list(strides),
                "storage_offset": offset,
                "dtype": tc.dtype,
                "layout": tc.layout.value,
            }
        )
    return geoms


def _format_case_geometry(case: FuzzCase) -> str:
    """Format exact failing shapes, strides, dtypes, and layouts for ``audit_report.md``."""
    geoms = _describe_case_geometry(case)
    shapes = [tuple(g["shape"]) for g in geoms]
    strides = [tuple(g["strides"]) for g in geoms]
    dtypes = [str(g["dtype"]) for g in geoms]
    layouts = [str(g["layout"]) for g in geoms]
    return (
        f"contract={case.contract.value}, shapes={shapes}, strides={strides}, "
        f"dtypes={dtypes}, layouts={layouts}"
    )


def _write_active_trial_json(path: Path, trial_num: int, case: FuzzCase) -> None:
    """Atomically persist and fsync the active trial spec before kernel execution."""
    payload = {
        "trial": trial_num,
        "case": fuzz_case_to_dict(case),
        "geometry": _describe_case_geometry(case),
    }
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _load_active_trial_json(path: Path) -> tuple[int, FuzzCase] | None:
    """Load a persisted active trial spec after a hard worker crash or sticky CUDA fault."""
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return None
        raw_case = loaded.get("case")
        if not isinstance(raw_case, dict):
            return None
        trial_num = int(loaded.get("trial", 0))
        return trial_num, fuzz_case_from_dict(raw_case)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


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
        repro_timeout = 120.0 if device.startswith("cuda") else 30.0
        sub = run_reproducer_subprocess(
            report.reproducer_code,
            timeout=repro_timeout,
            cwd=Path.cwd(),
            extra_env={"CUDA_LAUNCH_BLOCKING": "1"} if sticky else None,
        )
        repro_verified = sub.failed_as_expected

    geom_suffix = f"; {_format_case_geometry(primary.case)}" if sticky else ""
    detail = (
        f"`{primary.kind.value}` ({report.initial_elements} -> "
        f"{report.shrunk_elements} elems{geom_suffix}): {primary.message[:120]}"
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
    active_trial_json: Path | None = None,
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
    if active_trial_json is not None:
        cmd.extend(["--active-trial-json", str(active_trial_json)])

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

    def _run_once(
        blocking_cuda: bool,
    ) -> tuple[dict[str, Any] | None, tuple[int, FuzzCase] | None, int, str, bool]:
        with tempfile.TemporaryDirectory(prefix="kernelfuzz_audit_") as tmpdir:
            res_json = Path(tmpdir) / "result.json"
            active_json = Path(tmpdir) / "active_trial.json"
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
                    active_trial_json=active_json,
                )
            except subprocess.TimeoutExpired:
                active = _load_active_trial_json(active_json)
                return None, active, 124, f"Timed out after {timeout:.0f}s", True

            payload: dict[str, Any] | None = None
            if res_json.exists():
                try:
                    loaded = json.loads(res_json.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        payload = loaded
                except json.JSONDecodeError:
                    payload = None
            active = _load_active_trial_json(active_json)
            combined = (proc.stderr or "") + ("\n" + proc.stdout if proc.stdout else "")
            return payload, active, proc.returncode, combined.strip(), False

    payload, active_trial, rc, output, timed_out = _run_once(blocking_cuda=False)
    sticky = (
        False
        if timed_out
        else (bool(payload.get("sticky_cuda_fault")) if payload is not None else False)
    )
    if not timed_out and not sticky:
        sticky = is_sticky_cuda_fault(output, rc)

    retried_blocking = False
    async_only_fault = False
    if sticky:
        print(
            f"  -> sticky CUDA fault on {target.name}; retrying with CUDA_LAUNCH_BLOCKING=1...",
            flush=True,
        )
        retried_blocking = True
        payload2, active_trial2, rc2, output2, timed_out2 = _run_once(blocking_cuda=True)
        retry_passed = payload2 is not None and payload2.get("status") == "PASS"
        if retry_passed:
            # Never silently mask an async-only sticky CUDA fault as PASS when
            # CUDA_LAUNCH_BLOCKING=1 changes timing and avoids the fault.
            async_only_fault = True
        elif payload2 is not None or active_trial2 is not None or output2:
            payload, active_trial, rc, output, timed_out = (
                payload2,
                active_trial2,
                rc2,
                output2,
                timed_out2,
            )

    repro_timeout = 120.0 if device.startswith("cuda") else 30.0

    if payload is None:
        tail = "; ".join(output.splitlines()[-3:]) if output else f"exit code {rc}"
        if timed_out:
            prefix = "Subprocess timeout"
        elif async_only_fault:
            prefix = "[async-only sticky CUDA fault; CUDA_LAUNCH_BLOCKING=1 retry passed] crash"
        elif retried_blocking:
            prefix = "[CUDA_LAUNCH_BLOCKING=1] crash"
        else:
            prefix = "Subprocess crash"
        if active_trial is not None:
            trial_num, crashed_case = active_trial
            geom_summary = _format_case_geometry(crashed_case)
            if timed_out:
                return AuditEntry(
                    suite=target.suite,
                    name=target.name,
                    status="FAIL",
                    reason=f"{prefix} (exit={rc}, trial={trial_num}; {geom_summary}): {tail[:120]}",
                    trials_run=trial_num,
                    sticky_cuda_fault=False,
                )
            synthetic_failure = FailureRecord(
                kernel_name=target.name,
                contract=crashed_case.contract,
                kind=FailureKind.RUNTIME_EXCEPTION,
                message=f"{prefix} (exit={rc}): {tail[:160]}",
                case=crashed_case,
            )
            repro_code = emit_standalone_reproducer(target.spec, synthetic_failure, fn=target.fn)
            assert_zero_kernelfuzz_imports(repro_code)
            crash_repro_path: Path | None = None
            crash_repro_verified: bool | None = None
            if out_dir is not None:
                crash_repro_path = out_dir / _safe_repro_filename(target.name)
                crash_repro_path.write_text(repro_code, encoding="utf-8")
                sub = run_reproducer_subprocess(
                    repro_code,
                    timeout=repro_timeout,
                    cwd=Path.cwd(),
                    extra_env={"CUDA_LAUNCH_BLOCKING": "1"}
                    if (sticky or retried_blocking)
                    else None,
                )
                crash_repro_verified = sub.failed_as_expected
            return AuditEntry(
                suite=target.suite,
                name=target.name,
                status="FAIL",
                repro_path=crash_repro_path,
                repro_verified=crash_repro_verified,
                reason=f"{prefix} (exit={rc}, trial={trial_num}; {geom_summary}): {tail[:120]}",
                trials_run=trial_num,
                sticky_cuda_fault=sticky,
            )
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
    if async_only_fault and status == "FAIL":
        reason = f"[async-only sticky CUDA fault; CUDA_LAUNCH_BLOCKING=1 retry passed] {reason}"
    elif retried_blocking and status == "FAIL" and "CUDA_LAUNCH_BLOCKING=1" not in reason:
        reason = f"[CUDA_LAUNCH_BLOCKING=1] {reason}"

    repro_path_str = payload.get("repro_path")
    repro_path = Path(repro_path_str) if isinstance(repro_path_str, str) else None
    repro_verified: bool | None = None
    if repro_path is not None and repro_path.exists():
        repro_source = repro_path.read_text(encoding="utf-8")
        assert_zero_kernelfuzz_imports(repro_source)
        sub = run_reproducer_subprocess(
            repro_source,
            timeout=repro_timeout,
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
    target_timeout: float = 900.0,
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
    parser.add_argument("--active-trial-json", default=None)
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

    active_trial_path = Path(args.active_trial_json) if args.active_trial_json is not None else None
    on_trial_start: Callable[[int, FuzzCase], None] | None = None
    if active_trial_path is not None:

        def _persist_trial(trial_num: int, case: FuzzCase) -> None:
            _write_active_trial_json(active_trial_path, trial_num, case)

        on_trial_start = _persist_trial

    cfg = FuzzConfig(trials=args.trials, seed=args.seed, device=args.device)
    report = fuzz_kernel(matched.fn, matched.spec, config=cfg, on_trial_start=on_trial_start)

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

    geom_suffix = f"; {_format_case_geometry(primary.case)}" if sticky else ""
    detail = (
        f"`{primary.kind.value}` ({report.initial_elements} -> "
        f"{report.shrunk_elements} elems{geom_suffix}): {primary.message[:120]}"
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
