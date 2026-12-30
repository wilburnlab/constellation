"""Point features (ladder-evidence §1.4, `massspec.sweep.features`): what a
match carries of its point beyond m/z and intensity, named in the settings
and computed once per scan. Held to: exact values on a synthetic scan (ties
ranked as the evidence gate ranks them), the same values and point ids in
every layout and worker count, null where a bundle has no column, the MS1
percentile refused precursor-major, and nothing changed when none is asked."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import _xic_scan_major_oracle as oracle
from _massspec_fixtures import planted_run, write_bundle, write_bundle_manifest
from constellation.massspec.precursor_major import build_precursor_major, describe, find_precursor_major
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.schemas import PEAK_INSTRUMENT_COLUMNS
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.evidence import _evidence_peaks
from constellation.massspec.sweep.features import POINT_FEATURES, compute, normalize
from constellation.massspec.sweep.reduce import FEATURE_PREFIX, Matches, QuerySummaryReducer
from constellation.massspec.sweep.rules import AllWithin, Nearest, SumWithin

_TOL = {1: (20.0, "ppm"), 2: (0.35, "Da")}
_ALL = tuple(POINT_FEATURES)
#: Every feature a precursor-major sweep gives at MS1 (not the percentile).
_MS1 = tuple(n for n in _ALL if not POINT_FEATURES[n].whole_scan)


# ── the values ───────────────────────────────────────────────────────


def test_derived_features_are_exact_on_a_synthetic_scan_with_ties():
    offsets = np.array([0, 5, 7, 7])  # three scans, the last empty
    intensity = np.array([10.0, 30.0, 30.0, 5.0, 20.0, 1.0, 1.0])
    noise = np.array([2.0, 0.0, np.nan, 1.0, 4.0, 0.5, 0.5])
    baseline = np.array([1.0, 1.0, 1.0, np.nan, 0.0, 0.0, 0.25])
    resolution = np.array([6e4, 6e4, 5e4, 4e4, 3e4, np.nan, 1e5])
    tic = np.array([95.0, 2.0, 7.0])
    iit = np.array([50.0, np.nan, 3.0])
    got = compute(_ALL, offsets, intensity,
                  {"peak_noise": noise, "peak_baseline": baseline, "peak_resolution": resolution}, tic, iit)  # fmt: skip
    # Ranks ascending, ties to the lower m/z as the more intense: the 30s
    # at positions 1 and 2 are ranks 5 and 4 of 5, the 1s ranks 2 and 1 of 2.
    np.testing.assert_array_equal(got["percentile"], [0.4, 1.0, 0.8, 0.2, 0.6, 1.0, 0.5])
    np.testing.assert_array_equal(got["tic_share"], intensity / np.repeat(tic[:2], [5, 2]))
    np.testing.assert_array_equal(got["intensity_x_iit"], intensity * np.repeat([0.05, np.nan], [5, 2]))
    with np.errstate(divide="ignore", invalid="ignore"):
        want_snr = (intensity - baseline) / noise
    want_snr[~(noise > 0)] = np.nan  # no noise, zero noise: no ratio
    np.testing.assert_array_equal(got["snr"], want_snr)
    assert np.isnan(got["snr"][[1, 2, 3]]).all()  # zero noise, null noise, null baseline
    np.testing.assert_array_equal(got["peak_noise"], noise)
    np.testing.assert_array_equal(got["peak_resolution"], resolution)
    assert all(v.dtype == np.float64 for v in got.values())


def test_the_percentile_ranks_as_the_evidence_gate_does():
    rng = np.random.default_rng(3)
    counts = rng.integers(1, 40, size=25)
    offsets = np.r_[0, np.cumsum(counts)]
    # Few distinct values, so most scans have ties.
    intensity = rng.integers(1, 6, size=offsets[-1]).astype(np.float64)
    pct = compute(("percentile",), offsets, intensity, {}, np.ones(25), np.ones(25))["percentile"]
    n = np.repeat(counts, counts)
    rank = np.rint(n - pct * n).astype(np.int64)  # 0 for the most intense
    for top in (1, 3, 10):
        kept, _ = _evidence_peaks(offsets, np.arange(25), intensity, top)
        np.testing.assert_array_equal(kept, np.flatnonzero(rank < top))


def test_names_are_checked_and_ordered():
    assert normalize({2: ["snr", "percentile", "snr"]}) == {2: ("percentile", "snr")}
    with pytest.raises(ValueError, match="unknown point features"):
        SweepSettings(tolerances=_TOL, point_features={2: ["signal"]})
    with pytest.raises(TypeError):
        SweepSettings(tolerances=_TOL, point_features={2: "snr"})
    s = SweepSettings(tolerances=_TOL, point_features={2: ("snr",)})
    assert s.features_for(2) == ("snr",) and s.features_for(1) == ()


# ── through a sweep ──────────────────────────────────────────────────


def _instrument(mz: np.ndarray, intensity: np.ndarray) -> dict[str, np.ndarray]:
    """Per-point instrument values, with nulls and zero noise among them."""
    noise = (mz % 7.0) * 10.0 + 1.0
    noise[::11] = 0.0
    return {
        "peak_noise": noise,
        "peak_baseline": intensity * 0.01 + (mz % 3.0),
        "peak_resolution": 1e5 - mz * 10.0,
    }


def _with_columns(bundle: Path, nulls: bool) -> None:
    """Give a fixture bundle's peak parts per-point instrument columns (the
    fixture writes one value a scan); every 13th point null when ``nulls``."""
    for path in sorted((bundle / "peaks").glob("part-*.parquet")):
        t = pq.read_table(path)
        values = _instrument(t.column("mz").to_numpy(), t.column("intensity").to_numpy())
        for name in PEAK_INSTRUMENT_COLUMNS:
            v = values[name]
            mask = np.zeros(v.size, bool)
            if nulls:
                mask[::13] = True
            i = t.schema.get_field_index(name)
            t = t.set_column(i, t.schema.field(i), pa.array(v, pa.float32(), mask=mask))
        pq.write_table(t, path, row_group_size=97)


@functools.lru_cache(maxsize=None)
def _run(root: str, acquisition: str, columns: bool):
    run = planted_run(acquisition=acquisition, cycles=30, window_width=100.0)
    scans = []
    for i, s in enumerate(run.scans):
        # A TIC that is not the points' sum and an injection time that varies.
        scans.append(dict(s, tic=float(s["intensity"].sum()) * 1.5 + 1.0, iit=5.0 + (i % 7)))
    name = f"{acquisition}-{'columns' if columns else 'none'}"
    bundle = write_bundle_manifest(write_bundle(Path(root), name, scans, row_group_size=97))
    if columns:
        _with_columns(bundle, nulls=True)
    build_precursor_major(bundle)
    return run, bundle, scans


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("point_features"))


def _targets(run) -> pa.Table:
    return pa.Table.from_pylist(run.targets.to_pylist(), schema=XIC_TARGET_TABLE)


_MATCH_COLUMNS = ["query", "level", "scan", "channel", "point_index", "mz", "intensity"]


class _MatchRows:
    """A reducer writing every match with its features, so that each layout
    and worker count is compared through what a sweep returns."""

    gated = False

    def __init__(self, names: tuple[str, ...]):
        self.name = "match_rows"
        self.names = names
        self.schema = pa.schema([("query", pa.int64()), ("level", pa.int8()), ("scan", pa.int64()),
                                 ("channel", pa.int64()), ("point_index", pa.int64()), ("mz", pa.float64()),
                                 ("intensity", pa.float64()),
                                 *[(FEATURE_PREFIX + n, pa.float64()) for n in names]])  # fmt: skip

    def reduce(self, batch):
        m = batch.matches
        cols = {c: getattr(m, c) for c in _MATCH_COLUMNS}
        cols["query"] = batch.plan.global_query(m.query)
        for n in self.names:
            v = m.features.get(n, np.full(m.n, np.nan))
            cols[FEATURE_PREFIX + n] = pa.array(v, pa.float64(), mask=np.isnan(v))
        return pa.table(cols, schema=self.schema)


def _sorted(t: pa.Table) -> pa.Table:
    keys = [t.column(c).to_numpy() for c in reversed(["query", "level", "scan", "channel", "point_index"])]
    return t.take(pa.array(np.lexsort(keys))).replace_schema_metadata(None)


def _sweep(bundle, plan, settings, names, **kw) -> pa.Table:
    return _sorted(sweep(bundle, plan, settings, reducers=[_MatchRows(names)], **kw).table("match_rows"))


def _expected(scans, got: pa.Table) -> dict[str, np.ndarray]:
    """Every match's features that read no instrument column, from the
    fixture's own scan: a match names its point by stored position."""
    by_scan = {s["scan"]: s for s in scans}
    names = ("percentile", "tic_share", "intensity_x_iit")
    out = {n: np.full(got.num_rows, np.nan) for n in names}
    point = got.column("point_index").to_numpy()
    for k, s in enumerate(got.column("scan").to_pylist()):
        if point[k] < 0:
            continue
        sc = by_scan[s]
        intensity = sc["intensity"].astype(np.float64)
        tic = float(sc["intensity"].sum()) * 1.5 + 1.0
        f = compute(names, np.array([0, intensity.size]), intensity, {}, np.array([tic]), np.array([sc["iit"]]))
        for name, values in f.items():
            out[name][k] = values[point[k]]
    return out


@pytest.mark.parametrize("acquisition", ["dia", "dda"])
@pytest.mark.parametrize("rule", [Nearest(), AllWithin(), SumWithin()], ids=lambda r: r.name)
def test_features_and_point_ids_are_the_same_in_every_layout_and_worker_count(root, tmp_path, acquisition, rule):
    run, bundle, scans = _run(root, acquisition, True)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, rule=rule, point_features={1: _MS1, 2: _ALL})
    a = _sweep(bundle, plan, settings, _ALL)
    b = _sweep(bundle, plan, settings, _ALL, workers=2, work_dir=tmp_path / "w")
    c = _sweep(bundle, plan, settings, _ALL, layout="precursor_major")
    # In memory past ``memory_rows``: the matches spill to disk mid-sweep.
    d = _sweep(bundle, plan, replace(settings, memory_rows=500), _ALL, spill_dir=tmp_path / "spill")
    assert a.num_rows > 0
    assert a.equals(d), "spilled"
    assert a.equals(b), "two workers on disk"
    assert a.equals(c), "precursor-major"
    level = a.column("level").to_numpy()
    point = a.column("point_index").to_numpy()
    snr = a.column(FEATURE_PREFIX + "snr").to_numpy(zero_copy_only=False)
    pct = a.column(FEATURE_PREFIX + "percentile").to_numpy(zero_copy_only=False)
    if rule.name == "sum":
        # A sum of points is no point: it has no features.
        assert (point < 0).any()
        assert np.isnan(snr[point < 0]).all()
    # Not asked at MS1: the percentile.
    assert np.isnan(pct[level == 1]).all()
    held = point >= 0
    assert np.isfinite(pct[held & (level == 2)]).all()
    # The derived features against the fixture's own scans.
    want = _expected(scans, a)
    for name in ("tic_share", "intensity_x_iit"):
        got = a.column(FEATURE_PREFIX + name).to_numpy(zero_copy_only=False)
        np.testing.assert_allclose(got[held], want[name][held], rtol=1e-12)
    np.testing.assert_array_equal(pct[held & (level == 2)], want["percentile"][held & (level == 2)])
    if rule.name != "sum":
        # Some matches have no SNR (zero or null noise), most have one.
        assert np.isnan(snr[held]).any() and np.isfinite(snr[held]).mean() > 0.5


def test_a_bundle_without_the_columns_gives_null_instrument_features(root):
    run, bundle, _ = _run(root, "dia", False)
    # The fixture writes the columns null: as a reader that has none would.
    assert describe(bundle)["point_columns"].keys() == set(PEAK_INSTRUMENT_COLUMNS)
    plan = compile_queries(_targets(run), levels=[2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, rule=AllWithin(), point_features={2: _ALL})
    for layout in ("scan_major", "precursor_major"):
        t = _sweep(bundle, plan, settings, _ALL, layout=layout)
        assert t.num_rows > 0
        for name in (*PEAK_INSTRUMENT_COLUMNS, "snr"):
            assert t.column(FEATURE_PREFIX + name).null_count == t.num_rows, (layout, name)
        assert t.column(FEATURE_PREFIX + "percentile").null_count == 0


def test_a_peak_list_without_the_columns_at_all(tmp_path):
    """A peak part that lacks the columns (another reader's) reads as null,
    and its precursor-major layout copies none."""
    run = planted_run(acquisition="dia", cycles=30, window_width=100.0)
    bundle = write_bundle_manifest(write_bundle(tmp_path, "bare", run.scans, row_group_size=97))
    for path in sorted((bundle / "peaks").glob("part-*.parquet")):
        t = pq.read_table(path)
        pq.write_table(t.drop_columns(list(PEAK_INSTRUMENT_COLUMNS)), path, row_group_size=97)
    build_precursor_major(bundle)
    layout = find_precursor_major(bundle)
    assert layout.point_columns == () and describe(bundle)["point_columns"] == {}
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, rule=AllWithin(), point_features={1: _MS1, 2: _ALL})
    a = _sweep(bundle, plan, settings, _ALL)
    c = _sweep(bundle, plan, settings, _ALL, layout="precursor_major")
    assert a.num_rows > 0 and a.equals(c)
    assert a.column(FEATURE_PREFIX + "snr").null_count == a.num_rows
    assert a.column(FEATURE_PREFIX + "tic_share").null_count == a.num_rows  # the fixture records no TIC


def test_the_layout_copies_the_columns_in_its_sort_order(root):
    _, bundle, _ = _run(root, "dia", True)
    layout = find_precursor_major(bundle)
    assert layout.point_columns == PEAK_INSTRUMENT_COLUMNS
    sizes = describe(bundle)["point_columns"]
    assert set(sizes) == set(PEAK_INSTRUMENT_COLUMNS) and all(v > 0 for v in sizes.values())
    # Each copied value is its point's: the layout's (scan, m/z, columns)
    # are the peak list's, nulls included.
    cols = ["scan", "mz", *PEAK_INSTRUMENT_COLUMNS]

    def rows(paths):
        t = pa.concat_tables(pq.read_table(p, columns=cols) for p in paths)
        return sorted(zip(*(t.column(c).fill_null(-1.0).to_pylist() if c in PEAK_INSTRUMENT_COLUMNS
                            else t.column(c).to_pylist() for c in cols), strict=True))  # fmt: skip

    want = rows(sorted((bundle / "peaks").glob("part-*.parquet")))
    got = rows([p for level in layout.levels for p in layout.files(level)])
    assert got == want
    assert sum(r[2] == -1.0 for r in want) > 0  # nulls among them


def test_the_ms1_percentile_is_refused_precursor_major(root):
    run, bundle, _ = _run(root, "dia", True)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, point_features={1: ("percentile",)})
    with pytest.raises(ValueError, match="percentile"):
        sweep(bundle, plan, settings, reducers=[QuerySummaryReducer()], layout="precursor_major")
    # At MS2 it is given, and an MS1 percentile with no MS1 queries is no refusal.
    ms2 = compile_queries(_targets(run), levels=[2], rt_window=20.0)
    sweep(bundle, ms2, settings, reducers=[QuerySummaryReducer()], layout="precursor_major")


def test_cells_and_the_dense_view_carry_the_matches_features(root):
    run, bundle, _ = _run(root, "dia", True)
    plan = compile_queries(_targets(run), levels=[2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, point_features={2: ("snr", "percentile")})
    seen = []

    class _Look:
        name, gated, zero_fills = "look", False, True
        schema = pa.schema([("n", pa.int64())])

        def reduce(self, batch):
            m = batch.matches
            key = {(q, s, c): (m.features["snr"][i], m.features["percentile"][i])
                   for i, (q, s, c) in enumerate(zip(m.query.tolist(), m.scan.tolist(), m.channel.tolist(), strict=True))
                   if m.level[i] == 2}  # fmt: skip
            cells = batch.cells(2)
            matched = 0
            for i in range(cells.query.size):
                k = (int(cells.query[i]), int(cells.scans.scan[cells.row[i]]), int(cells.channel[i]))
                snr, pct = cells.features["snr"][i], cells.features["percentile"][i]
                if k in key:
                    matched += 1
                    np.testing.assert_array_equal([snr, pct], key[k])
                else:
                    assert np.isnan(snr) and np.isnan(pct)
            d = batch.dense(2)
            f = d.features["percentile"].numpy()
            assert np.isnan(f[~d.matched.numpy()]).all()
            assert np.isfinite(f[d.matched.numpy()]).all()
            seen.append(matched)
            return pa.table({"n": [matched]}, schema=self.schema)

    sweep(bundle, plan, settings, reducers=[_Look()])
    assert sum(seen) > 0


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_no_features_asked_gives_today_s_rows(root, layout):
    run, bundle, _ = _run(root, "dia", True)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    plain = SweepSettings(tolerances=_TOL)
    asked = SweepSettings(tolerances=_TOL, point_features={2: _ALL})
    reducers = [XicTraceReducer(drop_unmatched=False), QuerySummaryReducer()]
    a = sweep(bundle, plan, plain, reducers=reducers, layout=layout)
    b = sweep(bundle, plan, asked, reducers=reducers, layout=layout)
    for name in a.schemas:
        t = b.table(name)
        meta = {k: v for k, v in t.schema.metadata.items() if k != b"x.massspec.sweep.point_features"}
        oracle.assert_traces_identical(t.replace_schema_metadata(meta), a.table(name))
    # Only a sweep that asks is stamped with what it asked.
    assert b"x.massspec.sweep.point_features" not in (a.table("query_summary").schema.metadata or {})
    stamped = b.table("query_summary").schema.metadata[b"x.massspec.sweep.point_features"]
    assert json.loads(stamped) == {"ms2": list(_ALL)}
    # Matches carry nothing when nothing is asked, and their table no column.
    rows = _sweep(bundle, plan, plain, (), layout=layout)
    assert not any(c.startswith(FEATURE_PREFIX) for c in rows.column_names)
    m = Matches.from_table(Matches.empty().table())
    assert m.features == {}


# ── Codex's review (2026-12-24) ──────────────────────────────────────


class _Keys:
    """A reducer writing the features each batch's matches hold."""

    name, gated = "keys", False
    schema = pa.schema([("keys", pa.string()), ("n", pa.int64())])

    def reduce(self, batch):
        return pa.table({"keys": [",".join(batch.matches.features)], "n": [batch.matches.n]}, schema=self.schema)


@pytest.mark.parametrize("workers", [1, 2])
def test_runs_of_different_levels_share_one_schema_on_disk(root, tmp_path, workers):
    """A1: each level asking its own features, and runs small enough that
    some hold one level only: a run's columns were in the order its own
    matches held them, and the reduce refused the runs' differing schemas."""
    run, bundle, _ = _run(root, "dia", True)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    names = ("tic_share", "percentile")
    for features in ({1: ("tic_share",), 2: ("percentile",)}, {1: _MS1, 2: _ALL}):
        settings = SweepSettings(tolerances=_TOL, point_features=features, run_rows=100)
        want = _sweep(bundle, plan, settings, names)
        got = _sweep(bundle, plan, settings, names, workers=workers, work_dir=tmp_path / f"w{len(features[1])}")
        spilled = _sweep(bundle, plan, replace(settings, memory_rows=300), names, spill_dir=tmp_path / "s")
        assert want.num_rows > 0 and got.equals(want) and spilled.equals(want)


@pytest.mark.parametrize("missing", [0, 1])
def test_peak_parts_with_different_columns(tmp_path, missing):
    """A2: a peak part without ``peak_noise`` beside one with it. Scan-major
    took the columns from the first part: it lost the other part's values,
    or, the first part having it, failed reading a part without it."""
    run = planted_run(acquisition="dia", cycles=30, window_width=100.0)
    bundle = write_bundle_manifest(write_bundle(tmp_path, "mixed", run.scans, row_group_size=97))
    _with_columns(bundle, nulls=False)
    parts = sorted((bundle / "peaks").glob("part-*.parquet"))
    pq.write_table(pq.read_table(parts[missing]).drop_columns(["peak_noise"]), parts[missing], row_group_size=97)
    build_precursor_major(bundle)
    plan = compile_queries(_targets(run), levels=[2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, rule=AllWithin(), point_features={2: ("peak_noise", "snr")})
    a = _sweep(bundle, plan, settings, ("peak_noise", "snr"))
    c = _sweep(bundle, plan, settings, ("peak_noise", "snr"), layout="precursor_major")
    assert a.num_rows > 0 and a.equals(c)
    # Null exactly in the part without the column: its scans' matches.
    without = set(pq.read_table(parts[missing], columns=["scan"]).column("scan").to_pylist())
    in_without = np.isin(a.column("scan").to_numpy(), list(without))
    noise = a.column(FEATURE_PREFIX + "peak_noise").to_numpy(zero_copy_only=False)
    assert in_without.any() and (~in_without).any()
    assert np.isnan(noise[in_without]).all() and np.isfinite(noise[~in_without]).all()


def test_features_are_computed_only_at_the_levels_that_ask(root, monkeypatch):
    """B1: the percentile asked at MS2 ranked every MS1 scan too (the union
    of the levels' features was computed over every scan of a block)."""
    import constellation.massspec.sweep.features as features

    run, bundle, scans = _run(root, "dia", True)
    seen = []
    real = features.compute

    def spy(names, offsets, *args, **kw):
        seen.append((tuple(names), int(offsets[-1] - offsets[0])))
        return real(names, offsets, *args, **kw)

    monkeypatch.setattr(features, "compute", spy)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, point_features={2: ("percentile",), 1: ("tic_share",)})
    sweep(bundle, plan, settings, reducers=[QuerySummaryReducer()])
    ms2 = sum(s["mz"].size for s in scans if s["level"] == 2)
    ms1 = sum(s["mz"].size for s in scans if s["level"] == 1)
    assert sum(n for names, n in seen if "percentile" in names) == ms2
    assert sum(n for names, n in seen if "tic_share" in names) == ms1


def test_a_tic_or_injection_time_not_above_zero_gives_no_value():
    """B2: a TIC of 0 gave an infinite share, which the match table kept."""
    offsets = np.arange(6)
    intensity = np.ones(5) * 2.0
    bad = np.array([0.0, -1.0, np.nan, np.inf, 4.0])
    with np.errstate(all="raise"):
        got = compute(("tic_share", "intensity_x_iit"), offsets, intensity, {}, bad, bad)
    np.testing.assert_array_equal(got["tic_share"], [np.nan, np.nan, np.nan, np.nan, 0.5])
    np.testing.assert_array_equal(got["intensity_x_iit"], [np.nan, np.nan, np.nan, np.nan, 0.008])


@pytest.mark.parametrize("layout,workers", [("scan_major", 1), ("scan_major", 2), ("precursor_major", 1)])
def test_every_batch_holds_the_features_asked(tmp_path, layout, workers):
    """B3: the matches of a batch held the features of the levels that
    matched in memory, every feature asked on disk: an MS1-only run asked
    for an MS2 feature gave a reducer the key on disk and not in memory."""
    run = planted_run(acquisition="dia", cycles=30, window_width=100.0)
    ms1 = [s for s in run.scans if s["level"] == 1]
    bundle = write_bundle_manifest(write_bundle(tmp_path, "ms1", ms1, row_group_size=97))
    build_precursor_major(bundle)
    plan = compile_queries(_targets(run), levels=[1, 2], rt_window=20.0)
    settings = SweepSettings(tolerances=_TOL, point_features={2: ("tic_share",), 1: ("snr",)})
    kw = dict(workers=workers, work_dir=tmp_path / "w") if workers > 1 else {}
    t = sweep(bundle, plan, settings, reducers=[_Keys()], layout=layout, **kw).table("keys")
    assert sum(t.column("n").to_pylist()) > 0
    assert set(t.column("keys").to_pylist()) == {"tic_share,snr"}


def test_the_spill_estimate_counts_the_feature_columns():
    """B4: a spilled match row was estimated at 48 bytes whatever it held."""
    from constellation.massspec.sweep import engine

    none = SweepSettings(tolerances=_TOL)
    every = SweepSettings(tolerances=_TOL, point_features={1: _MS1, 2: _ALL})
    assert engine._spill_bytes_per_row(none, [1, 2]) == engine.SPILL_BYTES_PER_ROW
    assert engine._spill_bytes_per_row(every, [1, 2]) == engine.SPILL_BYTES_PER_ROW + 8 * len(_ALL)
    assert engine._spill_bytes_per_row(every, [1]) == engine.SPILL_BYTES_PER_ROW + 8 * len(_MS1)
