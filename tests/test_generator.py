"""Unit tests for deterministic seeded adversarial input generation."""

from __future__ import annotations

import torch

from kernelfuzz.generator import generate_fuzz_case, materialize_case
from kernelfuzz.spec import ContractKind, DimSpec, KernelSpec, LayoutKind, TensorSpec


def test_generator_is_deterministic_from_seed() -> None:
    spec = KernelSpec(
        name="matmul",
        inputs=(
            TensorSpec("a", ("B", "M", "K")),
            TensorSpec("b", ("B", "K", "N")),
        ),
        dim_specs={
            "B": DimSpec("B", 1, 7),
            "M": DimSpec("M", 1, 17),
            "K": DimSpec("K", 1, 17),
            "N": DimSpec("N", 1, 17),
        },
    )

    c1 = generate_fuzz_case(spec, ContractKind.STRIDE_VIEW, seed=12345)
    c2 = generate_fuzz_case(spec, ContractKind.STRIDE_VIEW, seed=12345)
    assert c1 == c2

    m1 = materialize_case(c1, kernel_spec=spec)
    m2 = materialize_case(c2, kernel_spec=spec)
    for t1, t2 in zip(m1.adversarial_tensors, m2.adversarial_tensors, strict=True):
        assert t1.shape == t2.shape
        assert t1.stride() == t2.stride()
        assert t1.storage_offset() == t2.storage_offset()
        assert torch.equal(t1.contiguous(), t2.contiguous())


def test_generator_preserves_symbolic_dims_and_aliasing() -> None:
    spec = KernelSpec(
        name="add",
        inputs=(
            TensorSpec("x", ("M", "N")),
            TensorSpec("y", ("M", "N")),
        ),
        supports_out=True,
    )

    case = generate_fuzz_case(spec, ContractKind.ALIASING, seed=7)
    assert case.tensors[0].shape == case.tensors[1].shape
    assert case.tensors[1].alias_of == 0
    assert case.out_mode == "alias_input_0"

    mat = materialize_case(case, kernel_spec=spec)
    mat.assert_all_view_invariants()
    x, y = mat.adversarial_tensors
    assert x.data_ptr() == y.data_ptr()
    assert mat.out_tensor is not None
    assert mat.out_tensor.data_ptr() == x.data_ptr()
    # Reference tensors must be distinct non-aliased copies!
    rx, ry = mat.reference_tensors
    assert rx.data_ptr() != ry.data_ptr()


def test_generator_exercises_all_non_contiguous_layouts() -> None:
    spec = KernelSpec(
        name="unary",
        inputs=(TensorSpec("x", ("M", "N"), allow_broadcast=True),),
        dim_specs={"M": DimSpec("M", 2, 9), "N": DimSpec("N", 2, 9)},
    )
    seen_layouts: set[LayoutKind] = set()
    for s in range(60):
        case = generate_fuzz_case(spec, ContractKind.STRIDE_VIEW, seed=s)
        seen_layouts.add(case.tensors[0].layout)
        mat = materialize_case(case, kernel_spec=spec)
        mat.assert_all_view_invariants()

    expected = {
        LayoutKind.SLICE_OFFSET,
        LayoutKind.STRIDED_GAP,
        LayoutKind.TRANSPOSED,
        LayoutKind.NON_UNIT_LAST_STRIDE,
        LayoutKind.BROADCAST_ZERO_STRIDE,
    }
    assert expected.issubset(seen_layouts)
