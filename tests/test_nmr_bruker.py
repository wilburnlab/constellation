"""Tests for `constellation.nmr.io.bruker.BrukerReader` and helpers.

Uses programmatically generated synthetic Bruker 1D experiment
directories — minimal `acqus` (JCAMP-DX text) plus `fid` binary
(interleaved real / imag). Real Bruker datasets are not vendored yet;
adding an integration test against a real Lysin spectrum is a separate
step once the test-fixture binary handling decision lands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from constellation.core.io.bundle import DirBundle
from constellation.core.io.readers import ReadResult
from constellation.core.io.schemas import pack_metadata, unpack_metadata, with_metadata
from constellation.nmr.io.bruker import BrukerReader
from constellation.nmr.io.schemas import NMR_FID_TABLE, acquisition_value, fid_to_complex, log_step, require_domain
from _nmr_fixtures import DEFAULT_ACQUS, read_synthetic, write_acqus, write_fid_binary, write_synthetic_bruker_1d


# ──────────────────────────────────────────────────────────────────────
# Core read path — happy cases
# ──────────────────────────────────────────────────────────────────────


def test_read_returns_nmr_fid_table_with_two_rows(tmp_path: Path) -> None:
    real, imag = write_synthetic_bruker_1d(tmp_path, n_complex=512)
    result = BrukerReader().read(tmp_path)

    assert isinstance(result, ReadResult)
    assert result.primary.schema.equals(NMR_FID_TABLE.with_metadata(
        result.primary.schema.metadata
    ))
    assert result.primary.num_rows == 2

    components = result.primary.column("component").to_pylist()
    assert set(components) == {"real", "imag"}


def test_read_recovers_fid_values_int32_le(tmp_path: Path) -> None:
    n = 256
    # Use integer values that round-trip cleanly through int32 storage.
    real = np.arange(n, dtype=np.float64) - n // 2  # symmetric around 0
    imag = np.arange(n, dtype=np.float64) * 2
    write_synthetic_bruker_1d(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=0, BYTORDA=0
    )
    result = BrukerReader().read(tmp_path)

    fid = fid_to_complex(result.primary)
    assert fid.dtype == torch.complex128
    assert fid.shape == (n,)
    assert torch.allclose(fid.real, torch.from_numpy(real), atol=1e-10)
    assert torch.allclose(fid.imag, torch.from_numpy(imag), atol=1e-10)


def test_read_recovers_fid_values_float64_le(tmp_path: Path) -> None:
    n = 256
    real = np.sin(np.linspace(0.0, np.pi, n, dtype=np.float64))
    imag = np.cos(np.linspace(0.0, np.pi, n, dtype=np.float64))
    write_synthetic_bruker_1d(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2, BYTORDA=0
    )
    result = BrukerReader().read(tmp_path)

    fid = fid_to_complex(result.primary)
    assert torch.allclose(fid.real, torch.from_numpy(real), atol=1e-15)
    assert torch.allclose(fid.imag, torch.from_numpy(imag), atol=1e-15)


def test_read_recovers_fid_values_int32_big_endian(tmp_path: Path) -> None:
    n = 128
    real = (np.arange(n, dtype=np.float64) - 64) * 100  # integer values
    imag = (np.arange(n, dtype=np.float64) - 32) * 50
    write_synthetic_bruker_1d(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=0, BYTORDA=1
    )
    result = BrukerReader().read(tmp_path)

    fid = fid_to_complex(result.primary)
    assert torch.allclose(fid.real, torch.from_numpy(real), atol=1e-10)
    assert torch.allclose(fid.imag, torch.from_numpy(imag), atol=1e-10)


def test_read_recovers_fid_values_float64_big_endian(tmp_path: Path) -> None:
    n = 128
    real = np.linspace(0.1, 0.9, n, dtype=np.float64)
    imag = np.linspace(-0.5, 0.5, n, dtype=np.float64)
    write_synthetic_bruker_1d(
        tmp_path, n_complex=n, real=real, imag=imag, DTYPA=2, BYTORDA=1
    )
    result = BrukerReader().read(tmp_path)

    fid = fid_to_complex(result.primary)
    assert torch.allclose(fid.real, torch.from_numpy(real), atol=1e-15)
    assert torch.allclose(fid.imag, torch.from_numpy(imag), atol=1e-15)


# ──────────────────────────────────────────────────────────────────────
# Metadata stamping
# ──────────────────────────────────────────────────────────────────────


def test_metadata_stamps_required_x_nmr_keys(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=512)
    result = BrukerReader().read(tmp_path)
    meta = unpack_metadata(result.primary.schema.metadata)

    assert meta["x.nmr.shape"] == [512]
    assert meta["x.nmr.dimensionality"] == 1
    assert meta["x.nmr.axis_domain"] == ["time"]
    assert meta["x.nmr.sw_hz"] == 10000.0
    assert meta["x.nmr.sfo1_mhz"] == 600.0024
    assert meta["x.nmr.bf1_mhz"] == 600.0
    assert meta["x.nmr.o1_hz"] == 2400.0
    assert meta["x.nmr.dtypa"] == 0
    assert meta["x.nmr.bytorda"] == 0


def test_metadata_stamps_optional_keys_when_present(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=256, GRPDLY=67.98, DIGMOD=1, DECIM=1680, DSPFVS=20)
    result = BrukerReader().read(tmp_path)
    meta = unpack_metadata(result.primary.schema.metadata)

    assert meta["x.nmr.grpdly"] == 67.98
    assert meta["x.nmr.digmod"] == 1.0
    assert meta["x.nmr.decim"] == 1680.0
    assert meta["x.nmr.dspfvs"] == 20.0
    assert meta["x.nmr.nucleus"] == "1H"
    assert meta["x.nmr.ns"] == 16
    assert meta["x.nmr.rg"] == 256.0
    assert meta["x.nmr.pulprog"] == "zg30"
    assert meta["x.nmr.temp_k"] == 298.0
    assert meta["x.nmr.solvent"] == "D2O"


def test_metadata_skips_optional_keys_when_absent(tmp_path: Path) -> None:
    # Override the optional fields to be absent by passing only required ones.
    minimal_params = {
        "TD": 2 * 256,
        "SW_h": 8000.0,
        # SFO1 = BF1 + O1/1e6 → 500.0 + 0.0025 = 500.0025.
        "SFO1": 500.0025,
        "BF1": 500.0,
        "O1": 2500.0,
        "DTYPA": 0,
        "BYTORDA": 0,
        "AQ_mod": 1,
    }
    write_acqus(tmp_path / "acqus", minimal_params)
    real = np.zeros(256, dtype=np.float64)
    imag = np.zeros(256, dtype=np.float64)
    write_fid_binary(
        tmp_path / "fid", real=real, imag=imag, dtypa=0, bytorda=0
    )

    result = BrukerReader().read(tmp_path)
    meta = unpack_metadata(result.primary.schema.metadata)

    # Required keys present:
    assert "x.nmr.sw_hz" in meta
    # Optional keys absent (must not be silently sentinel-filled):
    for key in (
        "x.nmr.grpdly",
        "x.nmr.nucleus",
        "x.nmr.ns",
        "x.nmr.rg",
        "x.nmr.pulprog",
        "x.nmr.temp_k",
        "x.nmr.solvent",
    ):
        assert key not in meta, f"unexpected sentinel for absent acqus field: {key}"


def test_run_metadata_populated(tmp_path: Path) -> None:
    expno_dir = tmp_path / "lysin-20260512" / "1"
    expno_dir.mkdir(parents=True)
    write_synthetic_bruker_1d(expno_dir, n_complex=128)

    result = BrukerReader().read(expno_dir)
    assert result.run_metadata["device"] == "Bruker"
    assert result.run_metadata["instrument_id"] == "AVANCE600"
    assert result.run_metadata["run_id"] == "lysin-20260512/1"
    assert "raw_acqus" in result.run_metadata
    assert result.run_metadata["raw_acqus"]["TD"] == 256  # 2 × 128


# ──────────────────────────────────────────────────────────────────────
# DirBundle input
# ──────────────────────────────────────────────────────────────────────


def test_read_accepts_dirbundle(tmp_path: Path) -> None:
    real, imag = write_synthetic_bruker_1d(tmp_path, n_complex=64)
    bundle = DirBundle(tmp_path, primary="fid")

    result = BrukerReader().read(bundle)
    fid = fid_to_complex(result.primary)
    assert torch.allclose(fid.real, torch.from_numpy(real), atol=1e-10)
    assert torch.allclose(fid.imag, torch.from_numpy(imag), atol=1e-10)


# ──────────────────────────────────────────────────────────────────────
# Error paths
# ──────────────────────────────────────────────────────────────────────


def test_missing_acqus_raises(tmp_path: Path) -> None:
    (tmp_path / "fid").write_bytes(b"\x00" * 1024)
    with pytest.raises(FileNotFoundError, match="acqus"):
        BrukerReader().read(tmp_path)


def test_missing_fid_and_ser_raises(tmp_path: Path) -> None:
    write_acqus(tmp_path / "acqus", DEFAULT_ACQUS)
    with pytest.raises(FileNotFoundError, match="neither 'fid' nor 'ser'"):
        BrukerReader().read(tmp_path)


def test_ser_present_raises_not_implemented(tmp_path: Path) -> None:
    """2D+ datasets should raise a clear NotImplementedError pointing at the future plan."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    # Add a sham `ser` file alongside the `fid` to trigger the 2D+ dispatch.
    (tmp_path / "ser").write_bytes(b"\x00" * 1024)

    with pytest.raises(NotImplementedError, match="2D"):
        BrukerReader().read(tmp_path)


def test_bad_dtypa_raises(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64, DTYPA=99)
    with pytest.raises(ValueError, match="DTYPA"):
        BrukerReader().read(tmp_path)


def test_bad_bytorda_raises(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64, BYTORDA=99)
    with pytest.raises(ValueError, match="BYTORDA"):
        BrukerReader().read(tmp_path)


def test_non_directory_source_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "not-a-dir.txt"
    bogus.write_text("hello")
    with pytest.raises(NotADirectoryError):
        BrukerReader().read(bogus)


# ──────────────────────────────────────────────────────────────────────
# Schema helper — fid_to_complex
# ──────────────────────────────────────────────────────────────────────


def test_fid_to_complex_rejects_malformed_row_count() -> None:
    # Build a table with three rows instead of two.
    components = pa.array(["real", "imag", "extra"], type=pa.string())
    fid_lists = pa.array(
        [[0.0], [0.0], [0.0]], type=pa.list_(pa.float64())
    )
    source = pa.nulls(3, pa.string())
    table = pa.Table.from_arrays([components, source, fid_lists], schema=NMR_FID_TABLE)
    with pytest.raises(ValueError, match="exactly 2 rows"):
        fid_to_complex(table)


def test_fid_to_complex_rejects_missing_shape_metadata() -> None:
    components = pa.array(["real", "imag"], type=pa.string())
    fid_lists = pa.array(
        [[0.0, 1.0], [2.0, 3.0]], type=pa.list_(pa.float64())
    )
    source = pa.nulls(2, pa.string())
    table = pa.Table.from_arrays([components, source, fid_lists], schema=NMR_FID_TABLE)
    # NMR_FID_TABLE already carries schema_name metadata but not x.nmr.shape.
    with pytest.raises(ValueError, match="x.nmr.shape"):
        fid_to_complex(table)


def test_odd_td_is_refused(tmp_path: Path) -> None:
    """An odd TD gave real and imag rows of different lengths, a table that
    fid_to_complex could not read back."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    params = {**DEFAULT_ACQUS, "TD": 127}
    write_acqus(tmp_path / "acqus", params)
    with pytest.raises(ValueError, match="even"):
        BrukerReader().read(tmp_path)


def test_ser_is_refused_without_being_read(tmp_path: Path) -> None:
    """A ser file can be gigabytes; refusing 2D data must not read it first
    (a directory named ser cannot be read at all)."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    (tmp_path / "ser").mkdir()
    with pytest.raises(NotImplementedError):
        BrukerReader().read(tmp_path)


# ──────────────────────────────────────────────────────────────────────
# Files the reader must refuse, and the identity it gives a run
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("aq_mod", [0, 2, 7])
def test_data_not_sampled_in_complex_pairs_are_refused(tmp_path: Path, aq_mod: int) -> None:
    """qf (0) is one real channel and qseq (2) samples the channels in turn;
    both were read as (real, imag) pairs."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64, AQ_mod=aq_mod)
    with pytest.raises(ValueError, match="AQ_mod"):
        BrukerReader().read(tmp_path)


@pytest.mark.parametrize("aq_mod", [1, 3])
def test_simultaneous_quadrature_is_read_and_recorded(tmp_path: Path, aq_mod: int) -> None:
    real, imag = write_synthetic_bruker_1d(tmp_path, n_complex=64, AQ_mod=aq_mod)
    table = BrukerReader().read(tmp_path).primary
    assert np.array_equal(fid_to_complex(table).numpy(), real + 1j * imag)
    assert unpack_metadata(table.schema.metadata)["x.nmr.aq_mod"] == aq_mod


@pytest.mark.parametrize("key", ["TD", "DTYPA", "BYTORDA", "AQ_mod", "SW_h", "SFO1", "BF1", "O1"])
def test_a_missing_parameter_is_refused_by_name(tmp_path: Path, key: str) -> None:
    """DTYPA fell back to int32, so float64 samples without it came out as noise."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    write_acqus(tmp_path / "acqus", {k: v for k, v in {**DEFAULT_ACQUS, "TD": 128}.items() if k != key})
    with pytest.raises(ValueError, match=key):
        BrukerReader().read(tmp_path)


@pytest.mark.parametrize("key, value", [
    ("TD", 127.5), ("DTYPA", 0.5), ("DTYPA", 1), ("BYTORDA", 0.5),
    ("SW_h", 0.0), ("SW_h", -10000.0), ("SW_h", float("nan")), ("SW_h", float("inf")),
    ("SFO1", 0.0), ("SFO1", float("nan")), ("BF1", -600.0), ("O1", float("inf")), ("NS", 1.5),
])  # fmt: skip
def test_a_parameter_that_cannot_be_right_is_refused_by_name(tmp_path: Path, key: str, value: float) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    write_acqus(tmp_path / "acqus", {**DEFAULT_ACQUS, "TD": 128, key: value})
    with pytest.raises(ValueError, match=key):
        BrukerReader().read(tmp_path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "abc"])
@pytest.mark.parametrize("key", ["GRPDLY", "DIGMOD", "DECIM", "DSPFVS", "RG", "TE", "NS", "SW_h", "SFO1", "BF1", "O1"])
def test_every_number_kept_is_a_number(tmp_path: Path, key: str, value) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    write_acqus(tmp_path / "acqus", {**DEFAULT_ACQUS, "TD": 128, key: value})
    with pytest.raises(ValueError, match=f"acqus {key}.*Experiment"):
        BrukerReader().read(tmp_path)


def test_a_number_with_an_underscore_is_text(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    text = (tmp_path / "acqus").read_text(encoding="latin-1").replace("##$SW_h= 10000.000000", "##$SW_h= 10_000")
    (tmp_path / "acqus").write_text(text, encoding="latin-1")
    with pytest.raises(ValueError, match="SW_h"):
        BrukerReader().read(tmp_path)


def test_a_fid_longer_than_td_is_refused_unless_it_is_padding(tmp_path: Path) -> None:
    """The rest of the file was cut off without a word."""
    write_synthetic_bruker_1d(tmp_path, n_complex=64)
    whole = (tmp_path / "fid").read_bytes()
    want = fid_to_complex(BrukerReader().read(tmp_path).primary)
    (tmp_path / "fid").write_bytes(whole + bytes(512))
    assert torch.equal(fid_to_complex(BrukerReader().read(tmp_path).primary), want)
    for extra in (whole, bytes(1024), bytes(511) + b"\x01"):
        (tmp_path / "fid").write_bytes(whole + extra)
        with pytest.raises(ValueError, match="TD"):
            BrukerReader().read(tmp_path)


def _two_runs(tmp_path: Path) -> list[Path]:
    dirs = [tmp_path / "set" / "1", tmp_path / "set" / "2"]
    for i, d in enumerate(dirs):
        d.mkdir(parents=True)
        write_synthetic_bruker_1d(d, n_complex=64, real=np.arange(64.0) + i)
    return dirs


def test_a_run_has_one_id_however_its_path_is_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one, _ = _two_runs(tmp_path)
    want = BrukerReader().read(one)
    monkeypatch.chdir(one)
    for typed in (Path("."), Path("../1"), Path("../../set/1")):
        got = BrukerReader().read(typed)
        assert got.run_metadata["run_id"] == want.run_metadata["run_id"] == "set/1"
        assert got.primary.equals(want.primary, check_metadata=True)


def test_rows_of_two_runs_do_not_make_an_fid(tmp_path: Path) -> None:
    a, b = (BrukerReader().read(d).primary for d in _two_runs(tmp_path))
    mixed = pa.concat_tables([a.slice(0, 1), b.replace_schema_metadata(a.schema.metadata).slice(1, 1)])
    with pytest.raises(ValueError, match="source|acquisition"):
        fid_to_complex(mixed)
    meta = [unpack_metadata(t.schema.metadata) for t in (a, b)]
    assert [m["x.nmr.run_id"] for m in meta] == ["set/1", "set/2"]
    assert meta[0]["x.nmr.source_sha256"] != meta[1]["x.nmr.source_sha256"]


def test_a_table_with_missing_samples_or_a_broken_record_is_refused(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=4)
    table = BrukerReader().read(tmp_path).primary
    meta = unpack_metadata(table.schema.metadata)
    holed = table.set_column(table.schema.get_field_index("fid"), table.schema.field("fid"),
                             pa.array([[1.0, None, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]], pa.list_(pa.float64())))  # fmt: skip
    with pytest.raises(ValueError, match="missing"):
        fid_to_complex(holed)
    for key, bad, step in (("x.nmr.shape", [4.5], fid_to_complex), ("x.nmr.source_sha256", "0" * 64, fid_to_complex),
                           ("x.nmr.processing_history", "em", lambda t: log_step(t, "a.step"))):  # fmt: skip
        with pytest.raises((TypeError, ValueError), match="x.nmr|metadata"):
            step(table.replace_schema_metadata(pack_metadata(meta | {key: bad})))


def test_the_digest_covers_both_files_whole(tmp_path: Path) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=64)

    def digest() -> str:
        return unpack_metadata(BrukerReader().read(tmp_path).primary.schema.metadata)["x.nmr.source_sha256"]

    seen = [digest()]
    data = bytearray((tmp_path / "fid").read_bytes())
    data[300] ^= 1
    (tmp_path / "fid").write_bytes(data)
    seen.append(digest())
    write_acqus(tmp_path / "acqus", {**DEFAULT_ACQUS, "TD": 128, "TE": 310.0})
    seen.append(digest())
    assert len(set(seen)) == 3


def test_a_bundle_names_its_run_by_its_resolved_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    one, _ = _two_runs(tmp_path)
    monkeypatch.chdir(one)
    assert BrukerReader().read(DirBundle(Path("."), primary="fid")).run_metadata["run_id"] == "set/1"


@pytest.mark.parametrize("state", ["freq", [], None, ["Time"], [1]])
def test_a_domain_that_is_not_one_is_refused(tmp_path: Path, state) -> None:
    """The string "freq" was read letter by letter, and its last is neither word."""
    write_synthetic_bruker_1d(tmp_path, n_complex=4)
    table = with_metadata(BrukerReader().read(tmp_path).primary, {"x.nmr.axis_domain": state})
    for domain in ("time", "freq"):
        with pytest.raises(ValueError, match="is a list"):
            require_domain(table, domain, "a step")


@pytest.mark.parametrize("bad", [0.0, -10000.0, "wide"])
def test_a_recorded_sweep_that_cannot_be_right_is_refused(tmp_path: Path, bad) -> None:
    write_synthetic_bruker_1d(tmp_path, n_complex=4)
    table = with_metadata(BrukerReader().read(tmp_path).primary, {"x.nmr.sw_hz": bad})
    with pytest.raises(ValueError, match="sw_hz"):
        acquisition_value(table, "x.nmr.sw_hz")


def test_an_fid_with_a_whole_row_missing_is_refused(tmp_path: Path) -> None:
    table = read_synthetic(tmp_path, n_complex=8, DTYPA=2).primary
    at = table.schema.get_field_index("fid")
    rows = pa.array([table.column("fid")[0].as_py(), None], table.schema.field(at).type)
    nullable = table.schema.field(at).with_nullable(True)
    try:
        with pytest.raises(ValueError, match="null"):
            fid_to_complex(table.set_column(at, nullable, rows))
    except AttributeError as e:
        pytest.fail(f"not a refusal: {e}")
