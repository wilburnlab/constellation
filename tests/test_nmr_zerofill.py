"""Tests for `constellation.nmr.processing.zerofill`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from constellation.core.io.schemas import pack_metadata, unpack_metadata
from constellation.nmr.io.schemas import fid_to_complex, points_acquired
from constellation.nmr.processing import zerofill
from _nmr_fixtures import read_synthetic


def test_to_size_pads_to_exact_length(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_size(result.primary, target_size=512)
    fid = fid_to_complex(out)
    assert fid.shape == (512,)


def test_to_size_pad_with_zeros(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=64, DTYPA=2)
    fid_in = fid_to_complex(result.primary)
    out = zerofill.to_size(result.primary, target_size=128)
    fid_out = fid_to_complex(out)
    # Original values preserved at the start; zeros at the end.
    assert torch.allclose(fid_out[:64], fid_in, atol=1e-12)
    assert torch.allclose(
        fid_out[64:], torch.zeros(64, dtype=torch.complex128), atol=1e-12
    )


def test_to_size_updates_shape_metadata(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_size(result.primary, target_size=512)
    meta = unpack_metadata(out.schema.metadata)
    assert meta["x.nmr.shape"] == [512]


def test_to_size_preserves_other_metadata(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_size(result.primary, target_size=512)
    meta_in = unpack_metadata(result.primary.schema.metadata)
    meta_out = unpack_metadata(out.schema.metadata)
    assert meta_out["x.nmr.sw_hz"] == meta_in["x.nmr.sw_hz"]
    assert meta_out["x.nmr.sfo1_mhz"] == meta_in["x.nmr.sfo1_mhz"]
    assert meta_out["x.nmr.axis_domain"] == ["time"]


def test_to_size_same_as_current_is_a_logged_noop(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_size(result.primary, target_size=128)
    assert torch.equal(fid_to_complex(out), fid_to_complex(result.primary))
    meta = unpack_metadata(out.schema.metadata)
    assert meta["x.nmr.processing_history"][-1] == {
        "step": "zerofill.to_size", "params": {"target_size": 128, "no_op": True}}  # fmt: skip
    assert "x.nmr.points_acquired" not in meta


def test_the_points_measured_are_kept_through_every_zero_fill(tmp_path: Path) -> None:
    fid = read_synthetic(tmp_path, n_complex=100, DTYPA=2).primary
    twice = zerofill.double(zerofill.to_next_power_of_two(fid))
    meta = unpack_metadata(twice.schema.metadata)
    assert meta["x.nmr.shape"] == [256] and meta.get("x.nmr.points_acquired") == 100


def test_no_more_points_were_measured_than_there_are(tmp_path: Path) -> None:
    table = read_synthetic(tmp_path, n_complex=128, DTYPA=2).primary
    meta = unpack_metadata(table.schema.metadata) | {"x.nmr.points_acquired": 512}
    assert points_acquired(table.replace_schema_metadata(pack_metadata(meta))) == 128


def test_to_size_smaller_raises(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    with pytest.raises(ValueError, match="one-way"):
        zerofill.to_size(result.primary, target_size=64)


def test_double_doubles_direct_dim(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=100, DTYPA=2)
    out = zerofill.double(result.primary)
    assert unpack_metadata(out.schema.metadata)["x.nmr.shape"] == [200]


def test_to_next_power_of_two(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=100, DTYPA=2)
    out = zerofill.to_next_power_of_two(result.primary)
    # Next power of two ≥ 100 is 128.
    assert unpack_metadata(out.schema.metadata)["x.nmr.shape"] == [128]


def test_to_next_power_of_two_already_power(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_next_power_of_two(result.primary)
    assert torch.equal(fid_to_complex(out), fid_to_complex(result.primary))


def test_logs_step(tmp_path: Path) -> None:
    result = read_synthetic(tmp_path, n_complex=128, DTYPA=2)
    out = zerofill.to_size(result.primary, target_size=512)
    history = unpack_metadata(out.schema.metadata).get("x.nmr.processing_history", [])
    assert len(history) == 1
    assert history[0]["step"] == "zerofill.to_size"
    assert history[0]["params"] == {"target_size": 512, "no_op": False}


def test_zerofill_refuses_a_spectrum(tmp_path: Path) -> None:
    from constellation.nmr.processing import fourier

    spectrum = fourier.fft(read_synthetic(tmp_path, n_complex=64).primary)
    with pytest.raises(ValueError, match="time domain"):
        zerofill.double(spectrum)


def test_zerofill_refuses_a_fid_with_its_filter_in_place(tmp_path: Path) -> None:
    fid = read_synthetic(tmp_path, n_complex=64, GRPDLY=67.98).primary
    with pytest.raises(ValueError, match="remove_digital_filter"):
        zerofill.double(fid)
