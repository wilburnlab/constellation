"""Ragged matches, shadow channels and window channels (ladder-evidence
plan §1.5): a match rule per MS level, and the cell view as E reads it
under ``all`` (every candidate point of a cell with its point id and raw
error, empty cells kept, and two ions served by one point found by that
point's id); and each cell's shadows, its chance count by either
definition, held to a count by brute force."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.massspec.precursor_major import build_precursor_major
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.evidence import EvidenceGate
from constellation.massspec.sweep.reduce import QuerySummaryReducer
from constellation.massspec.sweep.rules import AllWithin, Nearest
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS, ShadowSettings

#: E's raw fragment tolerance (the prototype's), and MS1's.
_TOL = {1: (20.0, "ppm"), 2: (30.0, "ppm")}
#: I/L twins: every fragment channel of one is the other's.
_TWINS = (("PEPTIDEK", 2), ("PEPTLDEK", 2))
_LAYOUTS = [("scan_major", 1), ("scan_major", 2), ("precursor_major", 1)]


def _plan():
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None)
            for i, (s, z) in enumerate(_TWINS)]  # fmt: skip
    return compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[1, 2])


def _ions(plan) -> tuple[float, float, float]:
    """Three of the twins' fragment channels, far apart: the ragged one,
    the shared one and the empty one."""
    ch = plan.fragments
    mz = np.sort(ch.mz[ch.offsets[0]:ch.offsets[1]])
    return float(mz[1]), float(mz[len(mz) // 2]), float(mz[-2])


def _scans(plan) -> list[dict]:
    ragged, shared, _ = _ions(plan)
    iso = plan.isotopes
    ms1 = np.sort(iso.mz[iso.offsets[0]:iso.offsets[1]])
    mz2 = np.sort(np.array([ragged * (1 - 1e-6), ragged * (1 + 7e-6), shared]))
    centre = float(plan.precursor_mz[0])
    scans = []
    for cycle in range(3):
        n = 1 + 2 * cycle
        scans.append(dict(scan=n, level=1, rt=10.0 * cycle, mz=ms1, intensity=np.full(ms1.size, 1e5),
                          scan_window_lower=300.0, scan_window_upper=1500.0))  # fmt: skip
        scans.append(dict(scan=n + 1, level=2, rt=10.0 * cycle + 1, mz=mz2, intensity=np.array([3e3, 4e3, 5e3]),
                          isolation_lower=centre - 50.0, isolation_upper=centre + 50.0, precursor_scan=float(n),
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
    return scans


def _bundle(tmp_path: Path, plan) -> Path:
    bundle = write_bundle_manifest(write_bundle(tmp_path, "twins", _scans(plan)))
    build_precursor_major(bundle)
    return bundle


_CELLS = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()), ("mz", pa.float64()),
                    ("matched", pa.bool_()), ("point", pa.int64()), ("error_ppm", pa.float64())])  # fmt: skip


class _CellRows:
    """Every MS2 cell, matched or not, as E reads them."""

    name, gated, zero_fills = "cell_rows", False, True
    schema = _CELLS

    def reduce(self, batch):
        c = batch.cells(2)
        mz = c.mz_theoretical
        with np.errstate(invalid="ignore"):
            err = (c.mz_observed - mz) / mz * 1e6
        return pa.table({"query": c.global_query, "scan": c.scans.scan[c.row], "channel": c.channel, "mz": mz,
                         "matched": c.matched, "point": c.point_index, "error_ppm": err}, schema=_CELLS)  # fmt: skip


def _cells(bundle, plan, settings, layout, workers, tmp_path) -> pa.Table:
    kw = dict(workers=workers, work_dir=tmp_path / f"w{layout}{workers}") if workers > 1 else {}
    t = sweep(bundle, plan, settings, reducers=[_CellRows()], layout=layout, **kw).table("cell_rows")
    keys = [t.column(c).to_numpy() for c in ("point", "channel", "scan", "query")]
    t = t.take(pa.array(np.lexsort(keys))).replace_schema_metadata(None)
    # Unmatched cells have no error: null, which compares equal, not NaN.
    err = t.column("error_ppm").to_numpy()
    return t.set_column(t.schema.get_field_index("error_ppm"), "error_ppm",
                        pa.array(err, pa.float64(), mask=np.isnan(err)))  # fmt: skip


@pytest.mark.parametrize(("layout", "workers"), _LAYOUTS)
def test_every_candidate_of_a_cell_is_kept_with_its_point_id(tmp_path, layout, workers):
    plan = _plan()
    bundle = _bundle(tmp_path, plan)
    settings = SweepSettings(tolerances=_TOL, rules={2: "all"})
    t = _cells(bundle, plan, settings, layout, workers, tmp_path)
    ragged, shared, empty = _ions(plan)
    rows = t.to_pylist()
    for q in (0, 1):
        for scan in (2, 4, 6):
            at = lambda target: [r for r in rows if r["query"] == q and r["scan"] == scan  # noqa: E731
                                 and abs(r["mz"] - target) < 1e-9]  # fmt: skip
            # Both candidates of the ragged ion, as two rows with their raw errors.
            two = at(ragged)
            assert [round(r["error_ppm"], 6) for r in two] == [-1.0, 7.0] and all(r["matched"] for r in two)
            # Which is selected is the scorer's (§3.1): an offset of +8 ppm moves it.
            pick = lambda offset: min(two, key=lambda r: abs(r["error_ppm"] - offset))["point"]  # noqa: E731
            assert pick(0.0) != pick(8.0)
            one, none = at(shared), at(empty)
            assert len(one) == 1 and one[0]["matched"]
            assert len(none) == 1 and not none[0]["matched"] and none[0]["point"] == -1
    # Two ions served by one point share its id; the ragged ion's two points are distinct.
    by = {(r["query"], r["scan"], round(r["mz"], 9)): r["point"] for r in rows if r["matched"] and r["mz"] == shared}
    for scan in (2, 4, 6):
        assert by[(0, scan, round(shared, 9))] == by[(1, scan, round(shared, 9))]
    ids = {r["point"] for r in rows if r["matched"] and abs(r["mz"] - ragged) < 1e-9 and r["scan"] == 2}
    assert len(ids) == 2


def test_the_cells_are_the_same_in_every_layout_and_worker_count(tmp_path):
    plan = _plan()
    bundle = _bundle(tmp_path, plan)
    settings = SweepSettings(tolerances=_TOL, rules={2: "all"})
    want = _cells(bundle, plan, settings, "scan_major", 1, tmp_path)
    for layout, workers in _LAYOUTS[1:]:
        assert _cells(bundle, plan, settings, layout, workers, tmp_path).equals(want), (layout, workers)


class _Dense:
    name, gated, zero_fills = "dense", False, True
    schema = pa.schema([("level", pa.int8()), ("ok", pa.bool_())])

    def reduce(self, batch):
        out = []
        for level in (1, 2):
            try:
                batch.dense(level)
                out.append((level, True))
            except ValueError as e:
                assert "'all' rule" in str(e) and f"MS{level}" in str(e)
                out.append((level, False))
        return pa.table({"level": [lv for lv, _ in out], "ok": [ok for _, ok in out]}, schema=self.schema)


def test_each_level_matches_by_its_own_rule(tmp_path):
    """``all`` at MS2 beside ``nearest`` at MS1: each level's matches are a
    sweep of that level alone with that rule, and MS1's dense view is there
    (a sweep-wide ``all`` refused it)."""
    plan = _plan()
    bundle = _bundle(tmp_path, plan)
    mixed = SweepSettings(tolerances=_TOL, rules={2: AllWithin()})
    assert mixed.rule_for(1) == Nearest() and mixed.rule_for(2) == AllWithin()
    got = sweep(bundle, plan, mixed, reducers=[_Dense()])
    t = got.table("dense")
    assert set(zip(t.column("level").to_pylist(), t.column("ok").to_pylist(), strict=True)) == {(1, True), (2, False)}
    m = got.matches
    for level, rule in ((1, "nearest"), (2, "all")):
        alone = sweep(bundle, compile_queries(_plan_targets(), levels=[level]),
                      SweepSettings(tolerances=_TOL, rule=rule), reducers=[]).matches  # fmt: skip
        sel = np.flatnonzero(m.level == level)
        for f in ("query", "scan", "channel", "point_index", "mz", "intensity", "n_points"):
            np.testing.assert_array_equal(getattr(m, f)[sel], getattr(alone, f), err_msg=f"MS{level} {f}")
    # MS2: the ragged ion's two points and the shared one, per twin and scan.
    assert (m.level == 2).sum() == 2 * 3 * 3 and (m.level == 1).sum() > 0
    with pytest.raises(ValueError, match="unknown match rule"):
        SweepSettings(tolerances=_TOL, rules={2: "every"})


def _plan_targets() -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None)
            for i, (s, z) in enumerate(_TWINS)]  # fmt: skip
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def test_shared_points_count_per_cell_only_where_the_level_sums(tmp_path):
    """Claims: under ``sum`` a match is a cell over several points and counts
    once; under ``all`` each (point, cell) is a match. With the rule per
    level, each level counts its own way."""
    plan = _plan()
    bundle = _bundle(tmp_path, plan)

    def shared(**kw):
        r = sweep(bundle, plan, SweepSettings(tolerances=_TOL, claims=True, **kw), reducers=[QuerySummaryReducer()])
        s = r.table("query_summary")
        return dict(zip(s.column("query").to_pylist(), s.column("n_shared_matches").to_pylist(), strict=True))

    every = shared(rule=AllWithin())
    summed = shared(rule=AllWithin(), rules={2: "sum"})
    # MS2 per scan: the ragged ion's two points and the shared one, three
    # matches under all; two cells under sum. MS1 is the same either way.
    ms1 = every[0] - 3 * 3
    assert summed[0] == ms1 + 2 * 3 and summed[1] == summed[0]



# ── shadows ───────────────────────────────────────────────────────────

#: A 3+ precursor, so fragments come at charges 1 and 2.
_SHADOWED = (("PEPTIDEKR", 3), ("ELVISLIVESK", 3))


def _shadow_plan():
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, rt_center=None)
            for i, (s, z) in enumerate(_SHADOWED)]  # fmt: skip
    return compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[1, 2])


def _shadow_bundle(tmp_path: Path, plan, seed: int = 0) -> Path:
    """MS2 scans with a dense background, half the channels matched, and
    points planted at some of each matched channel's shadow positions
    (inside 20 ppm), several at one position."""
    rng = np.random.default_rng(seed)
    ch = plan.fragments
    mz, z = ch.mz, np.maximum(ch.fragment_charge, 1)
    iso = plan.isotopes
    scans = []
    for cycle in range(4):
        n = 1 + 2 * cycle
        ms1 = np.sort(iso.mz)
        scans.append(dict(scan=n, level=1, rt=10.0 * cycle, mz=ms1, intensity=np.full(ms1.size, 1e5),
                          scan_window_lower=300.0, scan_window_upper=1500.0))  # fmt: skip
        pts = [rng.uniform(100.0, 2000.0, 1500)]
        lit = rng.random(mz.size) < 0.5
        pts.append(mz[lit] * (1 + rng.uniform(-5e-6, 5e-6, int(lit.sum()))))
        for c in np.flatnonzero(lit)[::2]:
            for k in rng.choice(np.asarray(SHADOW_SHIFTS), 6, replace=False):
                pos = mz[c] + k * (MASS_CLUSTER_SPACING / z[c])
                pts.append(pos * (1 + rng.uniform(-15e-6, 15e-6, int(rng.integers(1, 3)))))
        pts = np.sort(np.concatenate(pts))
        scans.append(dict(scan=n + 1, level=2, rt=10.0 * cycle + 1, mz=pts,
                          intensity=np.round(rng.uniform(1e2, 1e5, pts.size), -2),
                          isolation_lower=float(plan.precursor_mz.min()) - 50.0,
                          isolation_upper=float(plan.precursor_mz.max()) + 50.0, precursor_scan=float(n),
                          scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, f"shadows{seed}", scans))
    build_precursor_major(bundle)
    return bundle, {s["scan"]: (s["mz"], s["intensity"]) for s in scans if s["level"] == 2}


_SHADOW_CELLS = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()),
                           ("mz", pa.float64()), ("charge", pa.int64()), ("matched", pa.bool_()),
                           ("count", pa.int64()), ("intensity", pa.float64()), ("hits", pa.int64())])  # fmt: skip


class _ShadowRows:
    """Every MS2 cell with its shadows, and their dense view's agreement."""

    name, zero_fills = "shadow_rows", True
    schema = _SHADOW_CELLS

    def __init__(self, gated: bool = False):
        self.gated = gated

    def reduce(self, batch):
        c = batch.cells(2)
        d = batch.dense(2)
        if c.shadow_count is not None:
            # The dense view lays out the same values, NaN where not given.
            q = np.searchsorted(d.queries, c.query)
            got = d.shadow_count.numpy().astype(np.float64)
            for i in range(c.n):
                s = int(np.flatnonzero(d.row.numpy()[q[i]] == c.row[i])[0])
                v = got[q[i], s, c.channel[i]]
                assert (np.isnan(v) and c.shadow_count[i] < 0) or v == c.shadow_count[i]
        none = np.full(c.n, -9)
        return pa.table({"query": c.global_query, "scan": c.scan, "channel": c.channel, "mz": c.mz_theoretical,
                         "charge": c._of("fragment_charge"), "matched": c.matched,
                         "count": none if c.shadow_count is None else c.shadow_count,
                         "intensity": np.full(c.n, np.nan) if c.shadow_intensity is None else c.shadow_intensity,
                         "hits": none if c.shadow_hits is None else c.shadow_hits}, schema=_SHADOW_CELLS)  # fmt: skip


def _brute_shadows(points, mz, charge, how: ShadowSettings):
    """(count, mean intensity, hits) of one cell by a loop over its scan's points."""
    pmz, pint = points
    if how.count == "points":
        n = int(((pmz >= mz - how.tolerance_ppm * mz * 1e-6) & (pmz <= mz + how.tolerance_ppm * mz * 1e-6)).sum())
        return min(n, how.cap), float("nan"), 0
    count, tops, hits = 0, [], 0
    for j, k in enumerate(how.shifts):
        pos = mz + k * (how.spacing / max(abs(charge), 1))
        half = how.tolerance_ppm * pos * 1e-6
        inside = (pmz >= pos - half) & (pmz <= pos + half)
        if inside.any():
            count += 1
            tops.append(pint[inside].max())
            hits |= 1 << j
    return count, (float(np.sum(tops)) / count if count else float("nan")), hits


def _shadow_table(bundle, plan, settings, layout, workers, tmp_path, gated=False) -> pa.Table:
    kw = dict(workers=workers, work_dir=tmp_path / f"s{layout}{workers}") if workers > 1 else {}
    t = sweep(bundle, plan, settings, reducers=[_ShadowRows(gated)], layout=layout, **kw).table("shadow_rows")
    keys = [t.column(c).to_numpy() for c in ("channel", "scan", "query")]
    t = t.take(pa.array(np.lexsort(keys))).replace_schema_metadata(None)
    v = t.column("intensity").to_numpy()
    return t.set_column(t.schema.get_field_index("intensity"), "intensity",
                        pa.array(v, pa.float64(), mask=np.isnan(v)))  # fmt: skip


@pytest.mark.parametrize("count", ["positions", "points"])
@pytest.mark.parametrize("cells", ["matched", "eligible"])
def test_a_cells_chance_count_is_a_brute_force_count(tmp_path, count, cells):
    plan = _shadow_plan()
    bundle, points = _shadow_bundle(tmp_path, plan)
    how = ShadowSettings(count=count, cells=cells)
    settings = SweepSettings(tolerances=_TOL, shadows={2: how})
    rows = _shadow_table(bundle, plan, settings, "scan_major", 1, tmp_path).to_pylist()
    assert sum(r["matched"] for r in rows) > 20 and sum(not r["matched"] for r in rows) > 20
    hit = 0
    for r in rows:
        if cells == "matched" and not r["matched"]:
            assert (r["count"], r["hits"]) == (-1, 0) and r["intensity"] is None
            continue
        n, mean, hits = _brute_shadows(points[r["scan"]], r["mz"], r["charge"], how)
        assert (r["count"], r["hits"]) == (n, hits), r
        assert (r["intensity"] is None) if np.isnan(mean) else r["intensity"] == pytest.approx(mean, rel=1e-12)
        hit += n > 0
    assert hit > 10
    if count == "positions":
        assert max(r["count"] for r in rows) >= 6


_SHADOW_LAYOUTS = [("scan_major", 2), ("precursor_major", 1), ("precursor_major", 2), ("spill", 1)]


@pytest.mark.parametrize("cells", ["matched", "eligible"])
def test_shadows_are_the_same_in_every_layout_and_worker_count(tmp_path, cells):
    plan = _shadow_plan()
    bundle, _ = _shadow_bundle(tmp_path, plan, seed=1)
    settings = SweepSettings(tolerances=_TOL, shadows={2: ShadowSettings(cells=cells)})
    want = _shadow_table(bundle, plan, settings, "scan_major", 1, tmp_path)
    for layout, workers in _SHADOW_LAYOUTS:
        if layout == "spill":
            # Past memory_rows in memory, the sweep carries on on disk.
            got = _shadow_table(bundle, plan, SweepSettings(tolerances=_TOL, shadows={2: ShadowSettings(cells=cells)},
                                                            memory_rows=50), "scan_major", 1, tmp_path)  # fmt: skip
        else:
            got = _shadow_table(bundle, plan, settings, layout, workers, tmp_path)
        assert got.equals(want), (layout, workers)
    # A gated sweep (the gate decided first precursor-major) gives what passed the same shadows.
    gate = EvidenceGate(min_fragments=1, top_peaks=None, min_consecutive=1)
    gated = SweepSettings(tolerances=_TOL, gate=gate, shadows={2: ShadowSettings(cells=cells)})
    a = _shadow_table(bundle, plan, gated, "scan_major", 1, tmp_path, gated=True)
    b = _shadow_table(bundle, plan, gated, "precursor_major", 1, tmp_path, gated=True)
    assert a.num_rows > 0 and a.equals(b) and a.equals(want.filter(pc_isin(want, a)))


def pc_isin(table: pa.Table, sub: pa.Table):
    import pyarrow.compute as pc

    return pc.is_in(table.column("query"), sub.column("query").unique())


def test_shadows_cost_nothing_unless_asked(tmp_path):
    """Without shadows the cells carry none and the sweep's matches are the
    same bytes; with them, nothing else of the sweep changes."""
    plan = _shadow_plan()
    bundle, _ = _shadow_bundle(tmp_path, plan, seed=2)
    plain = sweep(bundle, plan, SweepSettings(tolerances=_TOL), reducers=[_ShadowRows()])
    shadowed = sweep(bundle, plan, SweepSettings(tolerances=_TOL, shadows={2: True}), reducers=[_ShadowRows()])
    assert set(plain.table("shadow_rows").column("count").to_pylist()) == {-9}
    for f in ("query", "level", "scan", "channel", "point_index", "mz", "intensity", "n_points"):
        np.testing.assert_array_equal(getattr(plain.matches, f), getattr(shadowed.matches, f))
    assert b"x.massspec.sweep.shadows" not in (plain.table("shadow_rows").schema.metadata or {})
    meta = shadowed.table("shadow_rows").schema.metadata
    assert b"x.massspec.sweep.shadows" in meta and b'"positions"' in meta[b"x.massspec.sweep.shadows"]
    a, b = plain.table("shadow_rows"), shadowed.table("shadow_rows")
    for name in ("query", "scan", "channel", "matched"):
        assert a.column(name).equals(b.column(name))
    with pytest.raises(ValueError, match="MS1 shadows"):
        sweep(bundle, plan, SweepSettings(tolerances=_TOL, shadows={1: True}), reducers=[], layout="precursor_major")
    with pytest.raises(ValueError, match="shadow count"):
        ShadowSettings(count="density")
    with pytest.raises(ValueError, match="none of them 0"):
        ShadowSettings(shifts=(0, 4))


def test_the_settings_keep_the_positions_they_had():
    # Codex's review of §1.5: ``rules`` inserted before ``gate`` took a gate
    # passed by position as rules. The fields before §1.5, in order (7a7674b):
    import dataclasses

    before = ("tolerances", "rule", "gate", "claims", "kernel", "crossover", "mz_axis", "acquisition_id",
              "block_rows", "kernel_elements", "shard_rows", "reduce_rows", "run_rows", "run_row_group_rows",
              "memory_rows", "unit_cells", "batch_cells", "gate_first", "point_features")  # fmt: skip
    assert tuple(f.name for f in dataclasses.fields(SweepSettings))[: len(before)] == before
    gate = EvidenceGate(min_fragments=1)
    s = SweepSettings({2: (0.35, "Da")}, Nearest(), gate)
    assert s.gate == gate and s.rules == {}


@pytest.mark.parametrize("cells", ["matched", "eligible"])
@pytest.mark.parametrize("count", ["positions", "points"])
def test_shadows_cut_into_small_chunks_are_the_same(tmp_path, count, cells):
    """Shadows are matched a bounded chunk of cells at a time (Codex's review
    of §1.5); chunks of one or a few cells give the same rows."""
    plan = _shadow_plan()
    bundle, _ = _shadow_bundle(tmp_path, plan, seed=3)
    how = ShadowSettings(count=count, cells=cells)
    want = _shadow_table(bundle, plan, SweepSettings(tolerances=_TOL, shadows={2: how}), "scan_major", 1, tmp_path)
    assert (want.column("count").to_numpy() > 0).sum() > 20
    for elements in (40, 41, 400):
        small = SweepSettings(tolerances=_TOL, shadows={2: how}, kernel_elements=elements)
        assert _shadow_table(bundle, plan, small, "scan_major", 1, tmp_path).equals(want), elements


def test_eligible_shadows_are_found_from_each_querys_interval():
    """Codex's review of §1.5: every scan of a window group was paired with
    every channel before eligibility was asked, 1.6 GB of indices for 1,000
    scans and 100,000 channels. 400 scans and 50,000 channels of 5,000
    queries, each eligible in two scans, now cost what those cells do."""
    import tracemalloc
    from types import SimpleNamespace

    from constellation.massspec.sweep.engine import _group_shadows
    from constellation.massspec.sweep.schedule import pair_eligible

    n_rows, n_q, per_q = 400, 5000, 10
    rt = np.arange(n_rows, dtype=np.float64)
    scan = np.arange(n_rows) + 1
    block = SimpleNamespace(mz=np.full(n_rows, 999.0), intensity=np.ones(n_rows), offsets=np.arange(n_rows + 1),
                            rt=rt, scan=scan)  # fmt: skip
    rows = np.arange(n_rows)
    channel_query = np.repeat(np.arange(n_q), per_q)
    channel_mz = np.random.default_rng(0).uniform(300.0, 1500.0, n_q * per_q)
    ordinal = np.tile(np.arange(per_q), n_q)
    lo = (np.arange(n_q) % (n_rows - 1)).astype(np.float64)
    hi = lo + 1.0

    def eligible(q, r):
        return pair_eligible(q, rt[r], scan[r], lo, hi, None)

    kw = dict(kernel="auto", crossover=0.25, max_elements=1 << 21)
    tracemalloc.start()
    got = _group_shadows(block, rows, channel_mz, np.full(channel_mz.size, 2), channel_query, ordinal, None,
                         eligible, ShadowSettings(cells="eligible"), 2, kw, (lo, hi))  # fmt: skip
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # rows × channels as two int64 arrays alone would be 320 MB.
    assert peak < 64e6, peak
    # Every shadow is of an eligible cell, and the planted point gives some.
    assert got.n > 0 and eligible(got.query, got.scan - 1).all()


def test_shadow_rows_are_counted_when_reduce_buckets_are_sized(tmp_path):
    """Codex's review of §1.5: a bucket was sized by its matches alone when
    no reducer zero-filled, so eligible shadows (a row per eligible cell)
    were not counted."""
    from constellation.massspec.sweep.engine import _reduce_weights, _scan_metadata
    from constellation.massspec.sweep.reduce import eligible_counts

    plan = _shadow_plan()
    bundle, _ = _shadow_bundle(tmp_path, plan, seed=4)
    ledger = _scan_metadata(bundle)
    matches = np.array([7, 3], np.int64)

    class Plain:
        name, zero_fills = "plain", False

    def weights(shadows=None):
        settings = SweepSettings(tolerances=_TOL, shadows=shadows or {})
        return _reduce_weights(plan, ledger, settings, [Plain()], matches)

    cells = sum(eligible_counts(plan, ledger, lv, np.arange(2)) * plan.channels_for_level(lv).counts()
                for lv in (2,))  # fmt: skip
    assert weights().tolist() == matches.tolist()
    assert weights({2: ShadowSettings()}).tolist() == (2 * matches).tolist()
    assert weights({2: ShadowSettings(cells="eligible")}).tolist() == (matches + cells).tolist()
