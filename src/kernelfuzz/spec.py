"""Core specifications, enums, and structured fuzz-case types for kernelfuzz."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import torch


class ContractKind(StrEnum):
    """Contract classes checked by kernelfuzz without a reference implementation."""

    STRIDE_VIEW = "stride_view"
    CANARY_WRITE = "canary_write"
    INPUT_IMMUTABILITY = "input_immutability"
    ALIASING = "aliasing"
    PRECISION_STABILITY = "precision_stability"
    CUDA_GRAPH = "cuda_graph"
    SYNC_TRAP = "sync_trap"


class LayoutKind(StrEnum):
    """Adversarial memory layouts exercised against a kernel."""

    CONTIGUOUS = "contiguous"
    SLICE_OFFSET = "slice_offset"
    STRIDED_GAP = "strided_gap"
    TRANSPOSED = "transposed"
    NON_UNIT_LAST_STRIDE = "non_unit_last_stride"
    BROADCAST_ZERO_STRIDE = "broadcast_zero_stride"
    OVERLAPPING_STRIDE = "overlapping_stride"


class ValueDist(StrEnum):
    """Adversarial value distributions for tensor generation."""

    NORMAL = "normal"
    UNIFORM = "uniform"
    EXTREME_LARGE = "extreme_large"
    EXTREME_SMALL = "extreme_small"
    SUBNORMAL = "subnormal"
    CONSTANT = "constant"
    ZEROS = "zeros"
    ALT_SIGN = "alt_sign"
    DYNAMIC_RANGE = "dynamic_range"


class FailureKind(StrEnum):
    """Structured classification of detected kernel contract violations."""

    OUTPUT_MISMATCH = "output_mismatch"
    NAN_INF_MISMATCH = "nan_inf_mismatch"
    CANARY_CORRUPTION = "canary_corruption"
    INPUT_MUTATION = "input_mutation"
    ALIASING_CORRUPTION = "aliasing_corruption"
    PRECISION_DIVERGENCE = "precision_divergence"
    GRAPH_REPLAY_MISMATCH = "graph_replay_mismatch"
    GRAPH_STALE_POINTER = "graph_stale_pointer"
    GRAPH_CAPTURE_ERROR = "graph_capture_error"
    HIDDEN_HOST_SYNC = "hidden_host_sync"
    RUNTIME_EXCEPTION = "runtime_exception"


DTYPE_NAME_TO_TORCH: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}

TORCH_TO_DTYPE_NAME: dict[torch.dtype, str] = {v: k for k, v in DTYPE_NAME_TO_TORCH.items()}


def dtype_from_name(name: str) -> torch.dtype:
    """Resolve a canonical dtype string to a ``torch.dtype``."""
    if name not in DTYPE_NAME_TO_TORCH:
        raise ValueError(f"Unsupported dtype name: {name!r}")
    return DTYPE_NAME_TO_TORCH[name]


def dtype_to_name(dtype: torch.dtype) -> str:
    """Resolve a ``torch.dtype`` to its canonical string name."""
    if dtype not in TORCH_TO_DTYPE_NAME:
        raise ValueError(f"Unsupported torch.dtype: {dtype!r}")
    return TORCH_TO_DTYPE_NAME[dtype]


@dataclass(frozen=True)
class DimSpec:
    """Bounds and symbolic grouping for a tensor dimension.

    Dimensions sharing the same ``symbol`` within a ``KernelSpec`` always take
    the same size during both fuzz generation and shrinking.
    """

    symbol: str
    min_size: int = 1
    max_size: int = 65
    allow_zero: bool = False
    multiple_of: int = 1

    def __post_init__(self) -> None:
        if self.min_size < 0:
            raise ValueError(f"min_size must be >= 0, got {self.min_size}")
        if self.max_size < self.min_size:
            raise ValueError(f"max_size ({self.max_size}) < min_size ({self.min_size})")
        if self.multiple_of < 1:
            raise ValueError(f"multiple_of must be >= 1, got {self.multiple_of}")


@dataclass(frozen=True)
class TensorSpec:
    """Specification for a single kernel input tensor."""

    name: str
    dims: tuple[DimSpec | str | int, ...]
    dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.float16, torch.bfloat16)
    allow_broadcast: bool = True
    allow_non_contiguous: bool = True
    allow_overlapping: bool = False
    allow_zero_length: bool = True
    mutates: bool = False
    may_mutate: bool = False
    value_range: tuple[float, float] | None = None
    allow_extremes: bool = True
    min_val: float | None = None
    max_val: float | None = None


@dataclass(frozen=True)
class KernelSpec:
    """Declarative contract specification for a kernel under test.

    No reference implementation is required; contracts check self-differential
    invariants (layout, aliasing, precision promotion, graph replay) and
    memory-safety invariants (canary guard bands, input immutability, no syncs).
    """

    name: str
    inputs: tuple[TensorSpec, ...]
    dim_specs: dict[str, DimSpec] = field(default_factory=dict)
    kwargs_factory: Callable[[tuple[torch.Tensor, ...]], dict[str, Any]] | None = None
    static_kwargs: dict[str, Any] = field(default_factory=dict)
    supports_out: bool = False
    out_shape_fn: Callable[[tuple[torch.Tensor, ...]], tuple[int, ...]] | None = None
    inplace: bool = False
    check_precision: bool = True
    check_aliasing: bool = True
    check_graph: bool = True
    check_sync: bool = True
    target_import: str | None = None
    target_setup: str | None = None
    rtol: float | None = None
    atol: float | None = None
    max_extreme_magnitude: float | None = None
    same_dtype_inputs: bool = True

    def resolve_dim_spec(self, dim: DimSpec | str | int, allow_zero_default: bool) -> DimSpec:
        """Resolve a dimension entry into a concrete ``DimSpec``."""
        if isinstance(dim, DimSpec):
            return dim
        if isinstance(dim, int):
            return DimSpec(
                symbol=f"_const_{dim}",
                min_size=dim,
                max_size=dim,
                allow_zero=(dim == 0),
            )
        if dim in self.dim_specs:
            return self.dim_specs[dim]
        return DimSpec(symbol=dim, min_size=1, max_size=65, allow_zero=allow_zero_default)


@dataclass(frozen=True)
class TensorCase:
    """Serializable recipe for materializing a single adversarial input tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    layout: LayoutKind
    distribution: ValueDist
    data_seed: int
    offset: int = 0
    row_pad: int = 0
    step: int = 1
    head_canary: int = 16
    tail_canary: int = 16
    transpose_dims: tuple[int, int] | None = None
    broadcast_dims: tuple[int, ...] = ()
    alias_of: int | None = None
    alias_mode: str = "same"
    value_range: tuple[float, float] | None = None
    max_extreme_magnitude: float | None = None

    @property
    def numel(self) -> int:
        total = 1
        for d in self.shape:
            total *= d
        return total


@dataclass(frozen=True)
class FuzzCase:
    """Complete deterministic specification of one fuzz trial."""

    seed: int
    contract: ContractKind
    tensors: tuple[TensorCase, ...]
    dim_values: tuple[tuple[str, int], ...] = ()
    extra_kwargs: tuple[tuple[str, Any], ...] = ()
    out_mode: str | None = None  # None | "canary_out" | "alias_input_0"
    out_head_canary: int = 16
    out_tail_canary: int = 16
    out_row_pad: int = 0
    device: str = "cpu"

    @property
    def total_elements(self) -> int:
        return sum(t.numel for t in self.tensors)

    @property
    def kwargs_dict(self) -> dict[str, Any]:
        return dict(self.extra_kwargs)

    @property
    def dim_map(self) -> dict[str, int]:
        return dict(self.dim_values)


@dataclass(frozen=True)
class FuzzConfig:
    """Configuration controlling fuzzing trials, contracts, and shrinking."""

    trials: int = 40
    seed: int = 0
    device: str = "cpu"
    contracts: tuple[ContractKind, ...] = (
        ContractKind.STRIDE_VIEW,
        ContractKind.CANARY_WRITE,
        ContractKind.INPUT_IMMUTABILITY,
        ContractKind.ALIASING,
        ContractKind.PRECISION_STABILITY,
        ContractKind.CUDA_GRAPH,
        ContractKind.SYNC_TRAP,
    )
    shrink: bool = True
    max_shrink_steps: int = 120
    fail_fast: bool = True
    allow_zero_length: bool = True


@dataclass(frozen=True)
class FailureRecord:
    """Detailed diagnostic record for a detected contract violation."""

    kernel_name: str
    contract: ContractKind
    kind: FailureKind
    message: str
    case: FuzzCase
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    corrupted_canaries: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FuzzReport:
    """Outcome of fuzzing a single kernel across trials and contracts."""

    kernel_name: str
    seed: int
    trials_run: int
    device: str
    failures: tuple[FailureRecord, ...] = ()
    shrunk_failure: FailureRecord | None = None
    initial_elements: int | None = None
    shrunk_elements: int | None = None
    shrink_steps: int = 0
    reproducer_code: str | None = None

    @property
    def passed(self) -> bool:
        return len(self.failures) == 0


def tensor_case_to_dict(tc: TensorCase) -> dict[str, Any]:
    """Serialize a ``TensorCase`` into a JSON-compatible dictionary."""
    return {
        "name": tc.name,
        "shape": list(tc.shape),
        "dtype": tc.dtype,
        "layout": tc.layout.value,
        "distribution": tc.distribution.value,
        "data_seed": tc.data_seed,
        "offset": tc.offset,
        "row_pad": tc.row_pad,
        "step": tc.step,
        "head_canary": tc.head_canary,
        "tail_canary": tc.tail_canary,
        "transpose_dims": list(tc.transpose_dims) if tc.transpose_dims is not None else None,
        "broadcast_dims": list(tc.broadcast_dims),
        "alias_of": tc.alias_of,
        "alias_mode": tc.alias_mode,
        "value_range": list(tc.value_range) if tc.value_range is not None else None,
        "max_extreme_magnitude": tc.max_extreme_magnitude,
    }


def tensor_case_from_dict(data: dict[str, Any]) -> TensorCase:
    """Deserialize a ``TensorCase`` from a dictionary produced by ``tensor_case_to_dict``."""
    raw_td = data.get("transpose_dims")
    transpose_dims = (int(raw_td[0]), int(raw_td[1])) if raw_td is not None else None
    raw_vr = data.get("value_range")
    value_range = (float(raw_vr[0]), float(raw_vr[1])) if raw_vr is not None else None
    raw_mag = data.get("max_extreme_magnitude")
    max_extreme_magnitude = float(raw_mag) if raw_mag is not None else None
    raw_alias = data.get("alias_of")
    alias_of = int(raw_alias) if raw_alias is not None else None
    return TensorCase(
        name=str(data["name"]),
        shape=tuple(int(d) for d in data["shape"]),
        dtype=str(data["dtype"]),
        layout=LayoutKind(str(data["layout"])),
        distribution=ValueDist(str(data["distribution"])),
        data_seed=int(data["data_seed"]),
        offset=int(data.get("offset", 0)),
        row_pad=int(data.get("row_pad", 0)),
        step=int(data.get("step", 1)),
        head_canary=int(data.get("head_canary", 16)),
        tail_canary=int(data.get("tail_canary", 16)),
        transpose_dims=transpose_dims,
        broadcast_dims=tuple(int(d) for d in data.get("broadcast_dims", ())),
        alias_of=alias_of,
        alias_mode=str(data.get("alias_mode", "same")),
        value_range=value_range,
        max_extreme_magnitude=max_extreme_magnitude,
    )


def fuzz_case_to_dict(case: FuzzCase) -> dict[str, Any]:
    """Serialize a ``FuzzCase`` into a JSON-compatible dictionary."""
    return {
        "seed": case.seed,
        "contract": case.contract.value,
        "tensors": [tensor_case_to_dict(tc) for tc in case.tensors],
        "dim_values": [[k, v] for k, v in case.dim_values],
        "extra_kwargs": [[k, v] for k, v in case.extra_kwargs],
        "out_mode": case.out_mode,
        "out_head_canary": case.out_head_canary,
        "out_tail_canary": case.out_tail_canary,
        "out_row_pad": case.out_row_pad,
        "device": case.device,
    }


def fuzz_case_from_dict(data: dict[str, Any]) -> FuzzCase:
    """Deserialize a ``FuzzCase`` from a dictionary produced by ``fuzz_case_to_dict``."""
    raw_out_mode = data.get("out_mode")
    out_mode = str(raw_out_mode) if raw_out_mode is not None else None
    return FuzzCase(
        seed=int(data["seed"]),
        contract=ContractKind(str(data["contract"])),
        tensors=tuple(tensor_case_from_dict(item) for item in data["tensors"]),
        dim_values=tuple((str(k), int(v)) for k, v in data.get("dim_values", ())),
        extra_kwargs=tuple((str(k), v) for k, v in data.get("extra_kwargs", ())),
        out_mode=out_mode,
        out_head_canary=int(data.get("out_head_canary", 16)),
        out_tail_canary=int(data.get("out_tail_canary", 16)),
        out_row_pad=int(data.get("out_row_pad", 0)),
        device=str(data.get("device", "cpu")),
    )
