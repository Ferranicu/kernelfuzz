"""Seeded deterministic adversarial input generator for kernelfuzz."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from kernelfuzz.canary import CanaryBuffer, make_canary_buffer, make_empty_canary_output
from kernelfuzz.spec import (
    ContractKind,
    DimSpec,
    FuzzCase,
    KernelSpec,
    LayoutKind,
    TensorCase,
    TensorSpec,
    ValueDist,
    dtype_from_name,
    dtype_to_name,
)

# Primes, tile-boundary +/- 1 values, and small edge shapes that break naive kernels.
ADVERSARIAL_DIMS: tuple[int, ...] = (1, 2, 3, 5, 7, 13, 15, 17, 31, 33, 63, 65)


def _pick_dim_size(rng: random.Random, dim_spec: DimSpec, allow_zero: bool) -> int:
    if dim_spec.min_size == dim_spec.max_size:
        return dim_spec.min_size

    candidates: list[int] = []
    if (
        allow_zero
        and dim_spec.allow_zero
        and dim_spec.min_size <= 0 <= dim_spec.max_size
        and rng.random() < 0.12
    ):
        return 0

    for d in ADVERSARIAL_DIMS:
        if dim_spec.min_size <= d <= dim_spec.max_size and d % dim_spec.multiple_of == 0:
            candidates.append(d)

    if candidates and rng.random() < 0.8:
        return rng.choice(candidates)

    low = (
        max(dim_spec.min_size, 1) if not (allow_zero and dim_spec.allow_zero) else dim_spec.min_size
    )
    if dim_spec.multiple_of > 1:
        start = ((low + dim_spec.multiple_of - 1) // dim_spec.multiple_of) * dim_spec.multiple_of
        end = (dim_spec.max_size // dim_spec.multiple_of) * dim_spec.multiple_of
        if start <= end:
            steps = (end - start) // dim_spec.multiple_of
            return start + rng.randint(0, steps) * dim_spec.multiple_of
    return rng.randint(low, dim_spec.max_size)


@dataclass(frozen=True)
class _LayoutParams:
    offset: int = 0
    row_pad: int = 0
    step: int = 1
    head_canary: int = 16
    tail_canary: int = 16
    transpose_dims: tuple[int, int] | None = None
    broadcast_dims: tuple[int, ...] = ()


def _pick_layout(
    rng: random.Random,
    spec: TensorSpec,
    shape: tuple[int, ...],
    contract: ContractKind,
) -> tuple[LayoutKind, _LayoutParams]:
    ndim = len(shape)
    if not spec.allow_non_contiguous or ndim == 0:
        return LayoutKind.CONTIGUOUS, _LayoutParams()

    if contract == ContractKind.CANARY_WRITE:
        choices: list[LayoutKind] = [LayoutKind.SLICE_OFFSET]
        if ndim >= 2:
            choices.append(LayoutKind.STRIDED_GAP)
        layout = rng.choice(choices)
    elif contract == ContractKind.STRIDE_VIEW:
        choices = [LayoutKind.SLICE_OFFSET, LayoutKind.NON_UNIT_LAST_STRIDE]
        if ndim >= 2:
            choices.extend([LayoutKind.STRIDED_GAP, LayoutKind.TRANSPOSED])
        if (
            spec.allow_broadcast
            and not spec.mutates
            and not spec.may_mutate
            and any(d > 1 for d in shape)
        ):
            choices.append(LayoutKind.BROADCAST_ZERO_STRIDE)
        if spec.allow_overlapping and ndim >= 2 and shape[-1] > 1:
            choices.append(LayoutKind.OVERLAPPING_STRIDE)
        layout = rng.choice(choices)
    elif contract in (
        ContractKind.CUDA_GRAPH,
        ContractKind.SYNC_TRAP,
        ContractKind.PRECISION_STABILITY,
    ):
        layout = rng.choice([LayoutKind.CONTIGUOUS, LayoutKind.SLICE_OFFSET])
    else:
        layout = LayoutKind.SLICE_OFFSET

    offset = rng.choice([1, 3, 7, 13]) if layout != LayoutKind.CONTIGUOUS else 0
    head_canary = rng.choice([8, 16, 32])
    tail_canary = rng.choice([8, 16, 32])
    row_pad = rng.choice([1, 3, 5, 7]) if layout == LayoutKind.STRIDED_GAP else 0
    step = rng.choice([2, 3]) if layout == LayoutKind.NON_UNIT_LAST_STRIDE else 1
    transpose_dims: tuple[int, int] | None = None
    if layout == LayoutKind.TRANSPOSED and ndim >= 2:
        d0 = rng.randrange(0, ndim - 1)
        d1 = rng.randrange(d0 + 1, ndim)
        transpose_dims = (d0, d1)
    broadcast_dims: tuple[int, ...] = ()
    if layout == LayoutKind.BROADCAST_ZERO_STRIDE:
        eligible = [i for i, d in enumerate(shape) if d > 1]
        broadcast_dims = (rng.choice(eligible),) if eligible else ()

    return layout, _LayoutParams(
        offset=offset,
        row_pad=row_pad,
        step=step,
        head_canary=head_canary,
        tail_canary=tail_canary,
        transpose_dims=transpose_dims,
        broadcast_dims=broadcast_dims,
    )


def _pick_distribution(rng: random.Random, spec: TensorSpec, contract: ContractKind) -> ValueDist:
    if spec.value_range is not None:
        return ValueDist.UNIFORM
    if contract == ContractKind.PRECISION_STABILITY:
        return rng.choice(
            [ValueDist.EXTREME_LARGE, ValueDist.DYNAMIC_RANGE, ValueDist.NORMAL, ValueDist.ALT_SIGN]
        )
    if not spec.allow_extremes:
        return rng.choice(
            [ValueDist.NORMAL, ValueDist.UNIFORM, ValueDist.CONSTANT, ValueDist.ZEROS]
        )
    return rng.choice(
        [
            ValueDist.NORMAL,
            ValueDist.NORMAL,
            ValueDist.UNIFORM,
            ValueDist.EXTREME_LARGE,
            ValueDist.EXTREME_SMALL,
            ValueDist.SUBNORMAL,
            ValueDist.CONSTANT,
            ValueDist.ZEROS,
            ValueDist.ALT_SIGN,
            ValueDist.DYNAMIC_RANGE,
        ]
    )


def generate_fuzz_case(
    kernel_spec: KernelSpec,
    contract: ContractKind,
    seed: int,
    *,
    device: str = "cpu",
    allow_zero_length: bool = True,
) -> FuzzCase:
    """Deterministically generate one adversarial ``FuzzCase`` from ``seed``."""
    rng = random.Random(seed)

    # Resolve symbolic dimensions consistently across all inputs.
    dim_values: dict[str, int] = {}
    resolved_shapes: list[tuple[int, ...]] = []
    for t_spec in kernel_spec.inputs:
        shape: list[int] = []
        for dim_entry in t_spec.dims:
            d_spec = kernel_spec.resolve_dim_spec(
                dim_entry, allow_zero_default=(allow_zero_length and t_spec.allow_zero_length)
            )
            if d_spec.symbol not in dim_values:
                # For precision stability, aliasing, or CUDA Graph capture, avoid empty tensors
                # (empty inputs launch zero CUDA kernels and trigger empty-graph warnings).
                can_zero = (
                    allow_zero_length
                    and t_spec.allow_zero_length
                    and contract
                    not in (
                        ContractKind.PRECISION_STABILITY,
                        ContractKind.ALIASING,
                        ContractKind.CUDA_GRAPH,
                    )
                )
                dim_values[d_spec.symbol] = _pick_dim_size(rng, d_spec, allow_zero=can_zero)
            shape.append(dim_values[d_spec.symbol])
        resolved_shapes.append(tuple(shape))

    # Pick dtypes (share floating-point dtype across float inputs when same_dtype_inputs=True,
    # while allowing non-float inputs such as int64 target indices to keep their own dtype).
    if kernel_spec.same_dtype_inputs and kernel_spec.inputs:
        float_specs = [
            t_spec
            for t_spec in kernel_spec.inputs
            if any(d.is_floating_point for d in t_spec.dtypes)
        ]
        if float_specs:
            common_floats = [d for d in float_specs[0].dtypes if d.is_floating_point]
            for t_spec in float_specs[1:]:
                common_floats = [d for d in common_floats if d in t_spec.dtypes]
            if contract == ContractKind.PRECISION_STABILITY:
                low_prec = [d for d in common_floats if d in (torch.float16, torch.bfloat16)]
                chosen_float = (
                    rng.choice(low_prec)
                    if low_prec
                    else (rng.choice(common_floats) if common_floats else float_specs[0].dtypes[0])
                )
            else:
                chosen_float = (
                    rng.choice(common_floats) if common_floats else float_specs[0].dtypes[0]
                )
            dtypes = [
                chosen_float
                if any(d.is_floating_point for d in t_spec.dtypes)
                else rng.choice(t_spec.dtypes)
                for t_spec in kernel_spec.inputs
            ]
        else:
            common_dtypes = list(kernel_spec.inputs[0].dtypes)
            for t_spec in kernel_spec.inputs[1:]:
                common_dtypes = [d for d in common_dtypes if d in t_spec.dtypes]
            chosen_common = (
                rng.choice(common_dtypes) if common_dtypes else kernel_spec.inputs[0].dtypes[0]
            )
            dtypes = [chosen_common for _ in kernel_spec.inputs]
    else:
        dtypes = []
        for t_spec in kernel_spec.inputs:
            if contract == ContractKind.PRECISION_STABILITY:
                low_prec = [d for d in t_spec.dtypes if d in (torch.float16, torch.bfloat16)]
                dtypes.append(rng.choice(low_prec) if low_prec else rng.choice(t_spec.dtypes))
            else:
                dtypes.append(rng.choice(t_spec.dtypes))

    tensor_cases: list[TensorCase] = []
    for idx, (t_spec, t_shape, dt) in enumerate(
        zip(kernel_spec.inputs, resolved_shapes, dtypes, strict=True)
    ):
        layout, params = _pick_layout(rng, t_spec, t_shape, contract)
        dist = _pick_distribution(rng, t_spec, contract)
        data_seed = rng.randint(0, (1 << 31) - 1)

        alias_of: int | None = None
        alias_mode = "same"
        if contract == ContractKind.ALIASING and idx > 0 and not kernel_spec.inplace:
            for prev_idx in range(idx):
                if (t_spec.mutates or t_spec.may_mutate) and (
                    kernel_spec.inputs[prev_idx].mutates or kernel_spec.inputs[prev_idx].may_mutate
                ):
                    continue
                prev = tensor_cases[prev_idx]
                if prev.dtype == dtype_to_name(dt) and prev.shape == t_shape:
                    alias_of = prev_idx
                    alias_mode = "same"
                    break
                if (
                    prev.dtype == dtype_to_name(dt)
                    and len(prev.shape) == 2
                    and len(t_shape) == 2
                    and prev.shape == (t_shape[1], t_shape[0])
                ):
                    alias_of = prev_idx
                    alias_mode = "transpose"
                    break

        tensor_cases.append(
            TensorCase(
                name=t_spec.name,
                shape=t_shape,
                dtype=dtype_to_name(dt),
                layout=layout,
                distribution=dist,
                data_seed=data_seed,
                offset=params.offset,
                row_pad=params.row_pad,
                step=params.step,
                head_canary=params.head_canary,
                tail_canary=params.tail_canary,
                transpose_dims=params.transpose_dims,
                broadcast_dims=params.broadcast_dims,
                alias_of=alias_of,
                alias_mode=alias_mode,
                value_range=t_spec.value_range,
                max_extreme_magnitude=kernel_spec.max_extreme_magnitude,
            )
        )

    out_mode: str | None = None
    out_row_pad = 0
    if kernel_spec.supports_out:
        if contract == ContractKind.CANARY_WRITE:
            out_mode = "canary_out"
            out_row_pad = rng.choice([0, 3, 5])
        elif contract == ContractKind.ALIASING:
            out_mode = "alias_input_0"

    return FuzzCase(
        seed=seed,
        contract=contract,
        tensors=tuple(tensor_cases),
        dim_values=tuple(sorted(dim_values.items())),
        extra_kwargs=tuple(sorted(kernel_spec.static_kwargs.items())),
        out_mode=out_mode,
        out_head_canary=rng.choice([8, 16]),
        out_tail_canary=rng.choice([8, 16]),
        out_row_pad=out_row_pad,
        device=device,
    )


def generate_logical_tensor(case: TensorCase, device: torch.device) -> torch.Tensor:
    """Materialize the logical contiguous tensor for a ``TensorCase`` deterministically."""
    dtype = dtype_from_name(case.dtype)
    shape = case.shape
    gen = torch.Generator(device="cpu").manual_seed(case.data_seed)

    if any(d == 0 for d in shape):
        return torch.empty(shape, dtype=dtype, device=device)

    if dtype == torch.bool:
        t = torch.randint(0, 2, shape, generator=gen, dtype=torch.int8).to(torch.bool)
        return t.to(device)

    if not dtype.is_floating_point:
        low, high = (0, 8)
        if case.value_range is not None:
            low, high = (
                int(case.value_range[0]),
                max(int(case.value_range[1]), int(case.value_range[0]) + 1),
            )
        t = torch.randint(low, high, shape, generator=gen, dtype=torch.int64).to(dtype)
        return t.to(device)

    # Floating-point distributions (always generated on CPU with explicit generator for
    # cross-device determinism, then cast & transferred to target device).
    dist = case.distribution
    if case.value_range is not None:
        lo, hi = case.value_range
        base = torch.rand(shape, generator=gen, dtype=torch.float32) * (hi - lo) + lo
    elif dist == ValueDist.NORMAL:
        base = torch.randn(shape, generator=gen, dtype=torch.float32)
    elif dist == ValueDist.UNIFORM:
        base = torch.rand(shape, generator=gen, dtype=torch.float32) * 4.0 - 2.0
    elif dist == ValueDist.EXTREME_LARGE:
        # Large finite values that trigger naive fp16/bf16 accumulation overflow while
        # remaining well-defined in fp32 (e.g. 500..2000 for fp16, 1e3..1e4 for bf16/fp32).
        default_mag = 600.0 if dtype == torch.float16 else 2000.0
        mag = case.max_extreme_magnitude if case.max_extreme_magnitude is not None else default_mag
        base = (torch.rand(shape, generator=gen, dtype=torch.float32) * 0.5 + 0.5) * mag
        signs = torch.where(torch.rand(shape, generator=gen, dtype=torch.float32) > 0.5, 1.0, -1.0)
        base = base * signs
    elif dist == ValueDist.EXTREME_SMALL:
        scale = 1e-4 if dtype == torch.float16 else 1e-6
        base = torch.randn(shape, generator=gen, dtype=torch.float32) * scale
    elif dist == ValueDist.SUBNORMAL:
        sub = 1e-6 if dtype == torch.float16 else 1e-38
        signs = torch.where(torch.rand(shape, generator=gen, dtype=torch.float32) > 0.5, 1.0, -1.0)
        base = torch.full(shape, sub, dtype=torch.float32) * signs
    elif dist == ValueDist.CONSTANT:
        val = float(torch.randn(1, generator=gen, dtype=torch.float32).item())
        base = torch.full(shape, val, dtype=torch.float32)
    elif dist == ValueDist.ZEROS:
        base = torch.zeros(shape, dtype=torch.float32)
    elif dist == ValueDist.ALT_SIGN:
        flat_n = 1
        for d in shape:
            flat_n *= d
        vals = torch.arange(flat_n, dtype=torch.float32)
        base = torch.where((vals % 2) == 0, 1.0, -1.0).reshape(shape) * (
            torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 + 0.5
        )
    elif dist == ValueDist.DYNAMIC_RANGE:
        mag = (
            case.max_extreme_magnitude
            if case.max_extreme_magnitude is not None
            else (300.0 if dtype == torch.float16 else 1000.0)
        )
        base = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.01
        flat = base.reshape(-1)
        if flat.numel() > 0:
            flat[0] = mag
        if flat.numel() > 1:
            flat[-1] = -mag * 0.99
    else:
        base = torch.randn(shape, generator=gen, dtype=torch.float32)

    return base.to(dtype=dtype, device=device)


@dataclass
class MaterializedCase:
    """Materialized adversarial buffers and clean contiguous reference inputs."""

    adversarial_buffers: tuple[CanaryBuffer, ...]
    adversarial_tensors: tuple[torch.Tensor, ...]
    reference_tensors: tuple[torch.Tensor, ...]
    out_buffer: CanaryBuffer | None = None
    out_tensor: torch.Tensor | None = None

    def assert_all_view_invariants(self) -> None:
        for buf in self.adversarial_buffers:
            buf.assert_view_invariants()
        if self.out_buffer is not None:
            self.out_buffer.assert_view_invariants()

    def snapshot_inputs(self) -> None:
        for buf in self.adversarial_buffers:
            buf.snapshot_owned_values()


def materialize_case(
    case: FuzzCase,
    *,
    kernel_spec: KernelSpec | None = None,
) -> MaterializedCase:
    """Materialize adversarial canary-backed views and matching contiguous references."""
    device = torch.device(case.device)
    buffers: list[CanaryBuffer] = []
    adv_tensors: list[torch.Tensor] = []
    ref_tensors: list[torch.Tensor] = []

    for tc in case.tensors:
        if tc.alias_of is not None and 0 <= tc.alias_of < len(adv_tensors):
            base_view = adv_tensors[tc.alias_of]
            if tc.alias_mode == "transpose" and base_view.ndim == 2:
                aliased = base_view.transpose(0, 1)
            else:
                aliased = base_view
            adv_tensors.append(aliased)
            # Reference gets an independent contiguous clone with identical logical values!
            ref_tensors.append(aliased.detach().contiguous().clone())
            continue

        logical = generate_logical_tensor(tc, device)
        buf = make_canary_buffer(
            logical,
            layout=tc.layout,
            offset=tc.offset,
            row_pad=tc.row_pad,
            step=tc.step,
            head_canary=tc.head_canary,
            tail_canary=tc.tail_canary,
            transpose_dims=tc.transpose_dims,
            broadcast_dims=tc.broadcast_dims,
        )
        buffers.append(buf)
        adv_tensors.append(buf.view)
        # Always derive reference from the materialized view so broadcast/overlap values match.
        ref_tensors.append(buf.view.detach().contiguous().clone())

    out_buf: CanaryBuffer | None = None
    out_tensor: torch.Tensor | None = None
    if case.out_mode is not None and adv_tensors:
        if case.out_mode == "alias_input_0":
            out_shape = (
                kernel_spec.out_shape_fn(tuple(ref_tensors))
                if (kernel_spec is not None and kernel_spec.out_shape_fn is not None)
                else tuple(ref_tensors[0].shape)
            )
            if tuple(adv_tensors[0].shape) == out_shape and not any(
                st == 0 for st in adv_tensors[0].stride()
            ):
                out_tensor = adv_tensors[0]
            else:
                out_buf = make_empty_canary_output(
                    out_shape,
                    ref_tensors[0].dtype,
                    device,
                    head_canary=case.out_head_canary,
                    tail_canary=case.out_tail_canary,
                    row_pad=case.out_row_pad,
                )
                out_tensor = out_buf.view
        elif case.out_mode == "canary_out":
            out_shape = (
                kernel_spec.out_shape_fn(tuple(ref_tensors))
                if (kernel_spec is not None and kernel_spec.out_shape_fn is not None)
                else tuple(ref_tensors[0].shape)
            )
            out_buf = make_empty_canary_output(
                out_shape,
                ref_tensors[0].dtype,
                device,
                head_canary=case.out_head_canary,
                tail_canary=case.out_tail_canary,
                row_pad=case.out_row_pad,
            )
            out_tensor = out_buf.view

    return MaterializedCase(
        adversarial_buffers=tuple(buffers),
        adversarial_tensors=tuple(adv_tensors),
        reference_tensors=tuple(ref_tensors),
        out_buffer=out_buf,
        out_tensor=out_tensor,
    )
