"""Unit tests for CanaryBuffer sentinel patterns and out-of-slice write detection."""

from __future__ import annotations

import pytest
import torch

from kernelfuzz.canary import CanaryBuffer, make_canary_buffer, make_empty_canary_output
from kernelfuzz.spec import LayoutKind


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.uint8],
)
def test_canary_buffer_clean_for_all_dtypes(dtype: torch.dtype) -> None:
    if dtype.is_floating_point:
        logical = torch.randn(5, 7, dtype=dtype)
    else:
        logical = torch.arange(35, dtype=torch.int64).reshape(5, 7).to(dtype)

    buf = make_canary_buffer(logical, LayoutKind.STRIDED_GAP, offset=3, row_pad=4)
    buf.assert_view_invariants()
    assert torch.equal(buf.view.contiguous(), logical)
    assert buf.check_canaries() is None


def test_canary_detects_head_tail_and_inter_row_writes() -> None:
    logical = torch.ones((4, 5), dtype=torch.float32)
    buf = make_canary_buffer(
        logical, LayoutKind.STRIDED_GAP, offset=2, row_pad=3, head_canary=8, tail_canary=8
    )
    assert buf.check_canaries() is None

    # Corrupt tail canary
    tail_idx = int(buf.owned_mask.nonzero(as_tuple=False)[-1].item()) + 1
    buf.parent[tail_idx] = 0.0
    violation = buf.check_canaries()
    assert violation is not None
    assert violation.region == "tail"
    assert violation.corrupted_count == 1

    # Reset and corrupt head canary
    buf2 = make_canary_buffer(logical, LayoutKind.SLICE_OFFSET, offset=0, head_canary=8)
    buf2.parent[buf2.expected_offset - 1] = 42.0
    v_head = buf2.check_canaries()
    assert v_head is not None
    assert v_head.region == "head"

    # Reset and corrupt inter-row gap with a standard NaN (proving bit-exact detection!)
    buf3 = make_canary_buffer(logical, LayoutKind.STRIDED_GAP, offset=0, row_pad=3, head_canary=8)
    gap_idx = buf3.expected_offset + 5  # right after row 0's 5 elements
    buf3.parent[gap_idx] = float("nan")  # standard 0x7FC00000 NaN != 0x7FC01337 canary NaN!
    v_gap = buf3.check_canaries()
    assert v_gap is not None
    assert v_gap.region == "inter_gap"


def test_canary_detects_zero_length_write() -> None:
    logical = torch.empty((0, 5), dtype=torch.float32)
    buf = make_canary_buffer(logical, LayoutKind.SLICE_OFFSET, head_canary=8, tail_canary=8)
    assert buf.check_canaries() is None
    buf.parent[buf.expected_offset] = 1.0
    v = buf.check_canaries()
    assert v is not None
    assert v.region == "zero_len"


def test_canary_immutability_snapshot() -> None:
    logical = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    buf: CanaryBuffer = make_canary_buffer(logical, LayoutKind.NON_UNIT_LAST_STRIDE, step=2)
    buf.snapshot_owned_values()
    assert buf.check_input_unmodified()
    buf.view[1] = 99.0
    assert not buf.check_input_unmodified()


def test_make_empty_canary_output() -> None:
    out_buf = make_empty_canary_output((3, 5), torch.float32, torch.device("cpu"), row_pad=2)
    assert out_buf.view.shape == (3, 5)
    assert out_buf.view.stride() == (7, 1)
    assert out_buf.check_canaries() is None
