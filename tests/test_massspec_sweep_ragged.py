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
from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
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
        # The cells' own error (the test planted -1 and +7 ppm), not one
        # worked out here (Codex's second review of §1.5).
        return pa.table({"query": c.global_query, "scan": c.scans.scan[c.row], "channel": c.channel,
                         "mz": c.mz_theoretical, "matched": c.matched, "point": c.point_index,
                         "error_ppm": c.mz_error_ppm}, schema=_CELLS)  # fmt: skip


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


def _shadow_bundle(tmp_path: Path, plan, seed: int = 0, ms2_lower: float = 100.0) -> Path:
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
                          scan_window_lower=ms2_lower, scan_window_upper=2000.0))  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, f"shadows{seed}-{ms2_lower:g}", scans))
    build_precursor_major(bundle)
    return bundle, {s["scan"]: (s["mz"], s["intensity"]) for s in scans if s["level"] == 2}


_SHADOW_CELLS = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()),
                           ("mz", pa.float64()), ("charge", pa.int64()), ("matched", pa.bool_()),
                           ("count", pa.int64()), ("intensity", pa.float64()), ("hits", pa.int64()),
                           ("exposed", pa.int64()), ("exposed_hits", pa.int64())])  # fmt: skip


class _ShadowRows:
    """Every MS2 cell with its shadows, and their dense view's agreement."""

    name, zero_fills = "shadow_rows", True
    schema = _SHADOW_CELLS

    def __init__(self, gated: bool = False):
        self.gated = gated

    def reduce(self, batch):
        c = batch.cells(2)
        if c.shadow_count is not None:
            # The dense view lays out the same values, NaN where not given:
            # the count, the mean intensity (NaN where no position hit, as
            # in the cells), the positions acquired and those hit. Given,
            # each is the cell's; not given, each is NaN, never the cells'
            # -1 (Codex's third review of §1.5: an assertion of either
            # passed a view that wrote -1). For the whole batch, and for
            # its queries after the first (a subset not starting at 0).
            subsets = [None] + ([batch.queries[1:]] if batch.queries.size > 1 else [])
            for subset in subsets:
                d = batch.dense(2, queries=subset)
                count = d.shadow_count.numpy().astype(np.float64)
                mean = d.shadow_intensity.numpy().astype(np.float64)
                exposed = d.shadow_exposed.numpy().astype(np.float64)
                exposed_hits = d.shadow_exposed_hits.numpy().astype(np.float64)
                laid = np.zeros(count.shape, bool)
                for i in np.flatnonzero(np.isin(c.query, d.queries)):
                    q = int(np.searchsorted(d.queries, c.query[i]))
                    s = int(np.flatnonzero(d.row.numpy()[q] == c.row[i])[0])
                    at = (q, s, c.channel[i])
                    laid[at] = True
                    if c.shadow_count[i] >= 0:
                        assert count[at] == c.shadow_count[i] and exposed[at] == c.shadow_exposed[i]
                        assert exposed_hits[at] == c.shadow_exposed_hits[i]
                    else:
                        assert np.isnan(count[at]) and np.isnan(exposed[at]) and np.isnan(exposed_hits[at])
                    assert np.isnan(mean[at]) == np.isnan(c.shadow_intensity[i])
                    if not np.isnan(mean[at]):
                        assert mean[at] == np.float32(c.shadow_intensity[i])
                # Padding (slots and channels a query does not have) is NaN.
                for values in (count, mean, exposed, exposed_hits):
                    assert np.isnan(values[~laid]).all()
        none = np.full(c.n, -9)
        return pa.table({"query": c.global_query, "scan": c.scan, "channel": c.channel, "mz": c.mz_theoretical,
                         "charge": c._of("fragment_charge"), "matched": c.matched,
                         "count": none if c.shadow_count is None else c.shadow_count,
                         "intensity": np.full(c.n, np.nan) if c.shadow_intensity is None else c.shadow_intensity,
                         "hits": none if c.shadow_hits is None else c.shadow_hits,
                         "exposed": none if c.shadow_exposed is None else c.shadow_exposed,
                         "exposed_hits": none if c.shadow_exposed_hits is None else c.shadow_exposed_hits},
                        schema=_SHADOW_CELLS)  # fmt: skip


#: The MS2 scans' acquired range in ``_shadow_bundle``.
_MS2_RANGE = (100.0, 2000.0)


def _own_shifts_of(plan) -> dict:
    """Each fragment channel's own-isotope shifts by the independent oracle
    (``tests/_own_isotope_oracle.py``), keyed by (query, m/z): positions on
    an isotope its ion can have whose mean m/z is within the position's
    tolerance (the second Claude review of §1.3, F1 and F2). Keyed with the
    charge too: ELVISLIVESK's b5⁺ and b10²⁺ are anagrams, at one m/z."""
    import _own_isotope_oracle as O

    from constellation.massspec.peptide.ions import IonType

    ch = plan.fragments
    q_of = ch.query_of()
    seqs = plan.targets.column("modified_sequence").to_pylist()
    names = {int(IonType.B): "b", int(IonType.Y): "y"}
    # What each query's isolation lets its fragments carry (the third Claude
    # review of §1.3, S5): its envelope's last isotope, the plan's and the
    # oracle's.
    env = plan.isolation_envelope
    tops = {}
    for q, seq in enumerate(seqs):
        tops[q] = O.envelope_top(O.precursor_atoms(seq)[0])
        assert bool(env.modelled[q]) and O.envelope_top(O.precursor_atoms(seq)[0], tail=1e-6) == int(env.counts()[q]) - 1
    out = {}
    for c in range(ch.n):
        assert int(ch.loss[c]) == 0 and int(ch.isotope[c]) == 0
        nat, heavy, comp = O.fragment_atoms(seqs[q_of[c]], names[int(ch.ion_type[c])], int(ch.position[c]),
                                            complement=True)  # fmt: skip
        # Its own isotopes and its own water and ammonia losses (the PI,
        # 2026-12-27).
        out[int(q_of[c]), float(ch.mz[c]), int(ch.fragment_charge[c])] = set(
            O.own_shifts_and_losses(nat, heavy, float(ch.mz[c]), int(ch.fragment_charge[c]), 0, 0, 0, SHADOW_SHIFTS,
                                    MASS_CLUSTER_SPACING, on_spacing=False, envelope_top=tops[int(q_of[c])],
                                    complement=comp))  # fmt: skip
    assert len(out) == ch.n
    return out


def _brute_shadows(points, mz, charge, how: ShadowSettings, acquired=_MS2_RANGE, isotope=0, bottom=0, top=0,
                   own=None):  # fmt: skip
    """(count, mean intensity, hits, positions acquired, positions acquired
    and hit) of one cell by a loop over its scan's points; None for a cell
    whose channel its scan did not acquire, which has no shadows (Codex's
    second review of §1.5). A position on the ion's own isotope (one its
    plan places, ``bottom..top``, or one it has physically within the
    position's tolerance; the Claude review of §1.3) is neither hit nor
    exposed: ``own``, the oracle's shifts (:func:`_own_shifts_of`), or
    where not given the channel's m/z + k·δ/z from 0 up."""
    pmz, pint = points
    lo, hi = acquired
    if not lo <= mz <= hi:
        return None
    if how.count == "points":
        n = int(((pmz >= mz - how.tolerance_ppm * mz * 1e-6) & (pmz <= mz + how.tolerance_ppm * mz * 1e-6)).sum())
        # The bench's h is the points near the ion, capped; its one position
        # is occupied or not, so the hits among those acquired are 0 or 1
        # (Codex's fourth review of §1.5: h over 1 was a "rate" of 3).
        return min(n, how.cap), float("nan"), 0, 1, int(n > 0)
    count, tops, hits, exposed, exposed_hits = 0, [], 0, 0, 0
    for j, k in enumerate(how.shifts):
        pos = mz + k * (how.spacing / max(abs(charge), 1))
        half = how.tolerance_ppm * pos * 1e-6
        own_isotope = isotope + k
        if own is not None:
            if k in own:
                continue
        elif bottom <= own_isotope <= top or (own_isotope >= 0 and abs(mz + k * ISOTOPE_MASS_DIFF
                                                                       / max(abs(charge), 1) - pos) <= half):  # fmt: skip
            continue
        exposed += lo <= pos <= hi
        inside = (pmz >= pos - half) & (pmz <= pos + half)
        if inside.any():
            count += 1
            tops.append(pint[inside].max())
            hits |= 1 << j
            exposed_hits += lo <= pos <= hi
    return count, (float(np.sum(tops)) / count if count else float("nan")), hits, exposed, exposed_hits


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
    own = _own_shifts_of(plan)
    hit = outside = 0
    for r in rows:
        want = _brute_shadows(points[r["scan"]], r["mz"], r["charge"], how, own=own[r["query"], r["mz"], r["charge"]])
        if (cells == "matched" and not r["matched"]) or want is None:
            # A matched channel outside the scan's range (b1 at 98 Th, its
            # point planted below the scan's 100 Th) is given no shadows.
            assert (r["count"], r["hits"], r["exposed"], r["exposed_hits"]) == (-1, 0, -1, -1)
            assert r["intensity"] is None
            outside += want is None
            continue
        n, mean, hits, exposed, exposed_hits = want
        assert (r["count"], r["hits"], r["exposed"], r["exposed_hits"]) == (n, hits, exposed, exposed_hits), r
        assert (r["intensity"] is None) if np.isnan(mean) else r["intensity"] == pytest.approx(mean, rel=1e-12)
        hit += n > 0
    assert hit > 10 and outside > 0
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
    # Cut small, so that several shards, units and batches are made
    # (Codex's second review: the defaults made one of each here), and
    # each path is seen to have made them.
    from dataclasses import replace

    from constellation.massspec.bundle import scan_range_shards
    from constellation.massspec.sweep.engine import _scan_metadata
    from constellation.massspec.sweep.precursor_major import _tasks, _units_and_groups

    small = replace(settings, block_rows=800, shard_rows=1000, unit_cells=1, batch_cells=1, reduce_rows=1,
                    run_rows=130, run_row_group_rows=15, kernel_elements=1000)  # fmt: skip
    ledger = _scan_metadata(bundle)
    ledger.n_points[:] = ledger.peak_count
    assert len(scan_range_shards(bundle, target_rows=1000)) > 1
    assert len(_tasks(_units_and_groups(plan, ledger, 1)[1], 2)) > 1
    for layout, workers in (("scan_major", 2), ("precursor_major", 1), ("precursor_major", 2)):
        work = tmp_path / f"small-{layout}{workers}"
        res = sweep(bundle, plan, small, reducers=[_ShadowRows()], layout=layout, workers=workers, work_dir=work)
        assert len(res.parts.get("shadow_rows", [])) > 1, (layout, workers)
        if layout == "scan_major":
            assert len(list((res.work / "shadows").glob("*"))) > 1
        t = res.table("shadow_rows")
        t = t.take(pa.array(np.lexsort([t.column(c).to_numpy() for c in ("channel", "scan", "query")])))
        v = t.column("intensity").to_numpy()
        t = t.replace_schema_metadata(None).set_column(t.schema.get_field_index("intensity"), "intensity",
                                                       pa.array(v, pa.float64(), mask=np.isnan(v)))  # fmt: skip
        assert t.equals(want), (layout, workers, "small")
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
    # A sweep's ledger knows each scan's points (a scan without any is not
    # eligible); a bare one counts none, which made every eligible count 0
    # and this test vacuous (Codex's second review of §1.5).
    ledger.n_points[:] = ledger.peak_count
    matches = np.array([7, 3], np.int64)

    class Plain:
        name, zero_fills = "plain", False

    class Fills:
        name, zero_fills = "fills", True

    def weights(shadows=None, reducer=Plain):
        settings = SweepSettings(tolerances=_TOL, shadows=shadows or {})
        return _reduce_weights(plan, ledger, settings, [reducer()], matches)

    assert eligible_counts(plan, ledger, 2, np.arange(2)).tolist() == [4, 4]
    assert eligible_counts(plan, ledger, 1, np.arange(2)).tolist() == [4, 4]
    ms2 = 4 * plan.fragments.counts()
    ms1 = 4 * plan.isotopes.counts()
    assert weights().tolist() == matches.tolist()
    assert weights({2: ShadowSettings()}).tolist() == (2 * matches).tolist()
    assert weights({2: ShadowSettings(cells="eligible")}).tolist() == (matches + ms2).tolist() == [135, 163]
    # A zero-filling reducer builds every cell of both levels, and eligible
    # shadows a row more for each MS2 cell.
    assert weights(reducer=Fills).tolist() == (matches + ms1 + ms2).tolist()
    assert weights({2: ShadowSettings(cells="eligible")}, Fills).tolist() == (matches + ms1 + 2 * ms2).tolist()


# ── Codex's second review of §1.5 ─────────────────────────────────────


def test_shadows_of_cells_sharing_points_grow_with_the_cells():
    """Codex's second review: each chunk matched its scans against all its
    channels and kept the cells asked, so N cells of one m/z, one in each
    of N scans, cost N² (9.9, 39.1 and 155.2 MB for 250, 500 and 1,000).
    Each cell is looked for in its own scan, so the cost is linear."""
    import tracemalloc
    from types import SimpleNamespace

    from constellation.massspec.sweep.engine import _group_shadows

    peak = {}
    for n in (250, 500, 1000):
        row = np.arange(n)
        rt = row.astype(float)
        block = SimpleNamespace(mz=np.full(n, 500 + 4 * MASS_CLUSTER_SPACING), intensity=np.ones(n),
                                offsets=np.arange(n + 1), rt=rt, scan=row + 1)  # fmt: skip
        tracemalloc.start()
        got = _group_shadows(block, row, np.full(n, 500.0), np.ones(n), row, row * 0, None, lambda q, r: q == r,
                             ShadowSettings(cells="eligible"), 2, dict(kernel="auto", max_elements=1 << 21),
                             (rt, rt))  # fmt: skip
        peak[n] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert got.n == n and set(got.count.tolist()) == {1}
    assert peak[500] < 2.6 * peak[250] and peak[1000] < 2.6 * peak[500], peak


def _one_ion_scans(plan, mz: float, intensity, **ms2) -> list[dict]:
    """``_scans`` with every MS2 scan's points replaced."""
    scans = _scans(plan)
    for s in scans:
        if s["level"] == 2:
            s.update(dict(mz=np.asarray(mz, float), intensity=np.asarray(intensity, float)), **ms2)
    return scans


class _ShadowsSeen:
    """Every shadow row of a batch and every MS2 cell it has."""

    name, gated, zero_fills = "seen", False, True
    schema = pa.schema([("kind", pa.string()), ("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()),
                        ("count", pa.int64())])  # fmt: skip

    def reduce(self, batch):
        sh, c = batch.shadows, batch.cells(2)
        n = sh.n
        return pa.table({"kind": ["shadow"] * n + ["cell"] * c.n,
                         "query": np.r_[batch.plan.global_query(sh.query), c.global_query],
                         "scan": np.r_[sh.scan, c.scan], "channel": np.r_[sh.channel, c.channel],
                         "count": np.r_[sh.count, np.full(c.n, -1)]}, schema=self.schema)  # fmt: skip


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_shadow_count_past_what_is_stored_is_refused(tmp_path, layout):
    """Codex's second review: a cap of 40,000 stored 33,000 points as an
    int16, -32,536, on disk (33,000 in memory). The cap is at most 32,767."""
    with pytest.raises(ValueError, match="at most 32767"):
        ShadowSettings(count="points", cap=40_000)
    plan = _plan()
    _, shared, _ = _ions(plan)
    scans = _one_ion_scans(plan, np.full(33_000, shared), np.ones(33_000))
    bundle = write_bundle_manifest(write_bundle(tmp_path, "crowded", scans))
    build_precursor_major(bundle)
    how = ShadowSettings(count="points", cap=32_767)
    for kw in ({}, dict(workers=2, work_dir=tmp_path / f"disk-{layout}")):
        t = sweep(bundle, plan, SweepSettings(tolerances=_TOL, rules={2: "any"}, shadows={2: how}),
                  reducers=[_ShadowsSeen()], layout=layout, **kw).table("seen")  # fmt: skip
        counts = [r["count"] for r in t.to_pylist() if r["kind"] == "shadow"]
        assert counts and max(counts) == 32_767 and min(counts) > 0, kw


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_shadow_is_of_a_cell_its_scan_acquired(tmp_path, layout):
    """Codex's second review: a channel below its scan's range, its fourth
    shadow position inside it and holding a point, had a shadow row the cell
    view did not have a cell for. A channel its scan did not acquire has no
    shadows; every shadow row is a cell's."""
    plan = _plan()
    ch = plan.fragments
    c = int(ch.offsets[0]) + 5
    mz, z = float(ch.mz[c]), int(max(ch.fragment_charge[c], 1))
    # And a shadow of an ion the scan acquired, so that some row is made.
    _, shared, _ = _ions(plan)
    zs = int(max(ch.fragment_charge[ch.offsets[0] + np.argmin(np.abs(ch.mz[ch.offsets[0]:ch.offsets[1]] - shared))], 1))
    pts = np.sort([mz + 4 * MASS_CLUSTER_SPACING / z, shared + 5 * MASS_CLUSTER_SPACING / zs])
    assert shared > mz + 1.0
    scans = _one_ion_scans(plan, pts, [1.0, 1.0], scan_window_lower=mz + 1.0)
    bundle = write_bundle_manifest(write_bundle(tmp_path, "edge", scans))
    build_precursor_major(bundle)
    t = sweep(bundle, plan, SweepSettings(tolerances=_TOL, shadows={2: ShadowSettings(cells="eligible")}),
              reducers=[_ShadowsSeen()], layout=layout).table("seen").to_pylist()  # fmt: skip
    cells = {(r["query"], r["scan"], r["channel"]) for r in t if r["kind"] == "cell"}
    shadows = {(r["query"], r["scan"], r["channel"]) for r in t if r["kind"] == "shadow"}
    assert shadows and shadows <= cells
    assert not any(q == 0 and k == 5 for q, _, k in shadows) and not any(q == 0 and k == 5 for q, _, k in cells)


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_shadows_exposure_is_the_positions_its_scan_acquired(tmp_path, layout):
    """Codex's second review: a channel near its scan's edge was counted
    out of its 40 positions with as many lying outside the scan (h = 20 of
    20 read λ 0.69). Each shadow row says how many of its positions the
    scan acquired (``exposed``), so a chance rate can be taken over those."""
    plan = _shadow_plan()
    bundle, points = _shadow_bundle(tmp_path, plan, seed=5, ms2_lower=130.0)
    how = ShadowSettings(cells="eligible")
    rows = _shadow_table(bundle, plan, SweepSettings(tolerances=_TOL, shadows={2: how}), layout, 1,
                         tmp_path).to_pylist()  # fmt: skip
    partial = 0
    own = _own_shifts_of(plan)
    for r in rows:
        want = _brute_shadows(points[r["scan"]], r["mz"], r["charge"], how, acquired=(130.0, 2000.0),
                              own=own[r["query"], r["mz"], r["charge"]])  # fmt: skip
        if want is None:
            assert r["count"] == -1 and r["exposed"] == -1 and r["exposed_hits"] == -1
            continue
        assert (r["count"], r["exposed"], r["exposed_hits"]) == (want[0], want[3], want[4]), r
        assert r["exposed_hits"] <= r["exposed"]
        partial += 0 < r["exposed"] < len(how.shifts)
    assert partial > 0


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_point_of_no_m_z_hides_no_match_in_a_sweep(tmp_path, layout):
    """Codex's second review: an MS2 scan of [ion, NaN] matched nothing
    channel-driven and the ion point-driven."""
    plan = _plan()
    _, shared, _ = _ions(plan)
    bundle = write_bundle_manifest(write_bundle(tmp_path, "nan", _one_ion_scans(plan, [shared, np.nan], [3.0, 5.0])))
    build_precursor_major(bundle)
    seen = {}
    for kernel in ("channel", "point"):
        t = _cells(bundle, plan, SweepSettings(tolerances=_TOL, rules={2: "any"}, kernel=kernel), layout, 1,
                   tmp_path).to_pylist()  # fmt: skip
        seen[kernel] = sorted((r["query"], r["scan"], r["channel"], r["point"]) for r in t if r["matched"])
    assert seen["channel"] == seen["point"] and len(seen["channel"]) == 6
    assert {p for *_, p in seen["channel"]} == {0}


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_gate_with_tolerances_per_channel_is_refused_before_either_layout(tmp_path, layout):
    """Codex's second review: the refusal sat in the scan-major map, so a
    window holding no query (800–805 Th) passed precursor-major. It is now
    checked with the gate, before the layout is chosen."""
    from dataclasses import replace

    plan = _plan()
    ch = plan.fragments
    per_channel = replace(plan, fragments=replace(ch, tolerance=np.full(ch.n, 0.5), tolerance_unit="Da"))
    scans = _scans(plan)
    for s in scans:
        if s["level"] == 2:
            s["isolation_lower"], s["isolation_upper"] = 800.0, 805.0
    bundle = write_bundle_manifest(write_bundle(tmp_path, "far", scans))
    build_precursor_major(bundle)
    with pytest.raises(ValueError, match="tolerances of their own"):
        sweep(bundle, per_channel, SweepSettings(tolerances=_TOL, gate=EvidenceGate(min_fragments=1)),
              layout=layout, reducers=[QuerySummaryReducer()])  # fmt: skip


def test_the_rules_stamped_are_every_levels_own():
    """Codex's second review: with only MS2's rule given, the stamp said
    {"2": "any"} whatever MS1 matched by (nearest, 25 per point, or sum,
    100). Every swept level's rule is stamped, the default's too."""
    import tempfile

    from constellation.massspec.quant.chromatogram import XicTraceReducer

    plan = _plan()
    with tempfile.TemporaryDirectory() as tmp:
        scans = _scans(plan)
        iso = plan.isotopes
        m0 = float(iso.mz[iso.offsets[0]])
        for s in scans:
            if s["level"] == 1:
                s.update(mz=np.array([m0, m0 + 0.002]), intensity=np.array([25.0, 75.0]))
        bundle = write_bundle_manifest(write_bundle(Path(tmp), "stamp", scans))
        stamps = {}
        for rule in ("nearest", "sum"):
            t = sweep(bundle, plan, SweepSettings(tolerances={1: (10.0, "ppm"), 2: (30.0, "ppm")}, rule=rule,
                                                  rules={2: "any"}),
                      reducers=[XicTraceReducer()]).table("xic_trace")  # fmt: skip
            stamps[rule] = t.schema.metadata[b"x.massspec.sweep.rules"]
    assert stamps == {"nearest": b'{"1": "nearest", "2": "any"}', "sum": b'{"1": "sum", "2": "any"}'}
