"""Regression tests for Codex's re-review of the ladder scorer (PR A,
2026-12-25; ladder-evidence plan §3.7, D26 onwards). Each fails on the code
before its fix (c6251b2): the re-review's probes, made into assertions."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderIonReducer,
    LadderScorer,
    ParameterSet,
    ParityOffset,
    ion_llr,
    ladder_cells,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from _ladder_own import own_shifts
from test_massspec_search_ladder import (
    MODE,
    PEPTIDE,
    _bundle,
    _expected_e,
    _ladder,
    _ms2,
    _pmz,
    _random_params,
    _run,
    _targets,
)
from test_massspec_search_ladder_review import _envelope_run, _one_scan, _ps, _purity_params, _sc, _target

E, I = "ladder_evidence", "ladder_ions"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = np.random.default_rng(201)
    scans, pmz = _run(rng)
    return _bundle(tmp_path_factory.mktemp("rereview"), scans), scans, pmz


class _Capture:
    """A reducer that keeps its batch: what a caller hands ladder_cells."""

    name = "capture"
    schema = pa.schema([("a", pa.int64())])
    gated = False
    zero_fills = True

    def reduce(self, batch):
        self.batch = batch
        return self.schema.empty_table()


def _fit_rows(bundle, targets, **settings):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    plan = compile_queries(targets, levels=[2], channels=ChannelSettings.for_ladder())
    red = LadderIonReducer(LadderContext(window=20.0, supply="scan"))
    st = ladder_sweep_settings(shadow_cells="eligible", **settings)
    return sweep(bundle, plan, st, reducers=[red]).table(I)


# ── #1: the fit rows' identity ─────────────────────────────────────────


def test_fit_rows_name_their_sequence_and_charge_and_the_sweeps_acquisition(run):
    bundle, scans, pmz = run
    a = _fit_rows(bundle, _target("LVNELTEFAK", precursor_mz=pmz))
    b = _fit_rows(bundle, _target("IVNELTEFAK", precursor_mz=pmz))
    assert a.num_rows == b.num_rows > 0
    assert not a.equals(b)  # were equal: neither had a library id
    assert set(a.column("modified_sequence").to_pylist()) == {"LVNELTEFAK"}
    assert set(b.column("modified_sequence").to_pylist()) == {"IVNELTEFAK"}
    assert set(a.column("precursor_charge").to_pylist()) == {2}
    c = _fit_rows(bundle, _target("LVNELTEFAK", precursor_mz=pmz), acquisition_id=72)
    assert set(c.column("acquisition_id").to_pylist()) == {72}  # was 0, the reducer's default
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    plan = compile_queries(_target("LVNELTEFAK", precursor_mz=pmz), levels=[2], channels=ChannelSettings.for_ladder())
    red = LadderIonReducer(LadderContext(window=20.0, supply="scan"), acquisition_id=5)
    with pytest.raises(ValueError, match="acquisition_id"):
        sweep(bundle, plan, ladder_sweep_settings(shadow_cells="eligible", acquisition_id=72), reducers=[red])


# ── #2: a damaged parameter table ──────────────────────────────────────


def test_a_parameter_table_that_lost_a_group_or_an_array_is_refused():
    rng = np.random.default_rng(202)
    p, q = _random_params(rng), _random_params(rng)
    lam = np.full(360, 0.5)
    ps = ParameterSet({("X", 0): replace(p, lam=lam), ("Y", 0): q}, fallbacks={"X": "Y"})
    t = ps.table()
    assert ParameterSet.from_table(t).key() == ps.key()
    # The whole of X removed: was read as Y's fallback.
    only_y = t.filter(pc.equal(t["mode"], "Y"))
    with pytest.raises(ValueError, match="groups"):
        ParameterSet.from_table(only_y)
    # X's λ removed whole (an optional array): was read without it.
    no_lam = t.filter(pc.invert(pc.equal(t["parameter"], "lam")))
    with pytest.raises(ValueError, match="digest"):
        ParameterSet.from_table(no_lam)
    # A value changed.
    vals = t.column("value").to_numpy().copy()
    vals[5] += 1.0
    with pytest.raises(ValueError, match="digest"):
        ParameterSet.from_table(t.set_column(4, t.schema.field(4), pa.array(vals)))
    # A float index (0.7 was truncated to 0) and a null.
    fidx = t.set_column(3, "index", pc.add(pc.cast(t["index"], pa.float64()), 0.7))
    with pytest.raises(ValueError, match="index"):
        ParameterSet.from_table(fidx)
    nul = t.set_column(4, t.schema.field(4), pa.array([None] + vals[1:].tolist(), pa.float64()))
    with pytest.raises(ValueError, match="null"):
        ParameterSet.from_table(nul)


# ── #3: held-out folds and pooled parameters ───────────────────────────


def test_a_held_out_fold_never_takes_parameters_fitted_on_it(run):
    bundle, scans, pmz = run
    rng = np.random.default_rng(203)
    pooled, held = _random_params(rng), _random_params(rng)
    ps = ParameterSet({(MODE, ALL_FOLDS): pooled, ("ref", 1): held}, fallbacks={MODE: "ref"})
    # Fold 1: its own chain within fold 1 (the fallback), never the pooled
    # parameters, which were fitted on fold 1 too.
    assert ps.resolve(MODE, 1) == ("ref", held)
    assert ps.resolve(MODE, ALL_FOLDS) == (MODE, pooled)
    t = _targets(pmz).slice(0, 1)
    ev = score_ladder(bundle, t, ps, fold=1, mu_run=0.0, layout="scan_major").table(E)
    assert set(ev.column("parameter_mode").to_pylist()) == {"ref"} and set(ev.column("fold").to_pylist()) == {1}
    alone = score_ladder(bundle, t, ParameterSet({("ref", ALL_FOLDS): held}, fallbacks={"*": "ref"}), mu_run=0.0,
                         layout="scan_major").table(E)  # fmt: skip
    assert ev.column("evidence").to_pylist() == alone.column("evidence").to_pylist()
    # Pooled parameters alone are deployed only when asked for.
    only = ParameterSet({(MODE, ALL_FOLDS): pooled})
    with pytest.raises(KeyError, match="fold=ALL_FOLDS"):
        score_ladder(bundle, t, only, fold=0, mu_run=0.0, layout="scan_major")
    per_fold = ParameterSet({(MODE, 0): pooled, (MODE, 1): held})
    with pytest.raises(KeyError, match="fitted per fold"):
        per_fold.resolve(MODE, ALL_FOLDS)


# ── #4, #5: the chance rate's denominator, and measured points ─────────


def _edge_scan(tmp_path, name, *, lo=100.0, hi=1500.0, extra=()):
    """One scan holding an ion's point and all 20 of its negative shadow
    positions; ``lo`` and ``hi`` the scan's bounds; ``extra`` intensities
    put at the first positive positions (empty otherwise). The negative
    ones since §1.3: a positive position on the ion's own isotope is neither
    a hit nor exposed, and an unlabelled ion has no own isotope below it."""
    a = _ladder(PEPTIDE)[-1][6]
    pmz = _pmz(PEPTIDE, 2)
    mz = [a] + [a - i * 1.000495 for i in range(4, 24)] + [a + i * 1.000495 for i in range(4, 4 + len(extra))]
    inten = [1e5] + [1e4] * 20 + list(extra)
    s = _ms2(2, 600.0, np.asarray(mz), np.asarray(inten, np.float64), pmz, lo=lo, hi=hi)
    s["tic"] = 1e6
    return _bundle(tmp_path, [s], name), a, pmz


def _flat(rng, **kw):
    p = _random_params(rng, **kw)
    return replace(p, kappa=np.ones(360), f_real=np.ones(10), f_null=np.ones(10), a=np.zeros(360),
                   beta=np.zeros(6), sigma=np.full(11, 2.0))  # fmt: skip


def _ion(result, mz):
    return next(r for r in result.table(I).to_pylist() if abs(r["mz_theoretical"] - mz) < 1e-9)


def test_production_puts_the_hits_over_the_positions_acquired(tmp_path):
    from constellation.massspec.search.ladder.model import chance_rate, q_prob

    rng = np.random.default_rng(204)
    p = _flat(rng)
    full, a, pmz = _edge_scan(tmp_path, "full")
    half, _, _ = _edge_scan(tmp_path, "half", hi=_ladder(PEPTIDE)[-1][6])
    t = _target(PEPTIDE, precursor_mz=pmz)
    r_full, r_half = _ion(_sc(full, t, _ps(p), mu_run=0.0), a), _ion(_sc(half, t, _ps(p), mu_run=0.0), a)
    # Since §1.3 the ion's own positive positions are not exposed (the
    # independent oracle's count of them).
    it, _, num, fz, theo = _ladder(PEPTIDE)
    n_own = len(own_shifts(PEPTIDE, int(it[6]), int(num[6]), int(fz[6]), float(theo[6])))
    assert 0 < n_own < 20 and all(k > 0 for k in own_shifts(PEPTIDE, int(it[6]), int(num[6]), int(fz[6]),
                                                            float(theo[6])))  # fmt: skip
    assert (r_full["chance_count"], r_full["shadow_exposed"], r_full["shadow_exposed_hits"]) == (20, 40 - n_own, 20)
    assert (r_half["chance_count"], r_half["shadow_exposed"], r_half["shadow_exposed_hits"]) == (20, 20, 20)
    # 20.5 / (41 − own) against 20.5 / 21: every acquired position held a
    # point in the second, about half of them in the first; their LLRs were
    # equal.
    assert r_half["llr"] < r_full["llr"] - 0.2
    for r, n in ((r_full, 40 - n_own), (r_half, 20)):
        q = float(q_prob(chance_rate(np.array([20]), 20.0, np.array([n])), np.array([1.0]))[0])
        assert np.isclose(np.exp(r["llr"]), (0.5 * np.exp(-0.5 * (r["error"] / 2.0) ** 2) / (np.sqrt(2 * np.pi) * 2.0)
                                             / 1.0 + 0.5 * q / 40) / (q / 40), rtol=1e-9)  # fmt: skip
    # Parity keeps the pilot's h out of 40: equal in both scans.
    par = _ps(_flat(rng, objective="parity"))
    zero = ParityOffset((0.0,), (0.0,))
    a1 = _ion(_sc(full, t, par, parity_offset=zero), a)["llr"]
    a2 = _ion(_sc(half, t, par, parity_offset=zero), a)["llr"]
    assert a1 == a2


@pytest.mark.parametrize("filler", [0.0, np.nan])
def test_a_point_of_no_measured_intensity_is_no_shadow_hit(tmp_path, filler):
    rng = np.random.default_rng(205)
    p = _flat(rng)
    plain, a, pmz = _edge_scan(tmp_path, "plain")
    filled, _, _ = _edge_scan(tmp_path, "filled", extra=[filler] * 20)
    t = _target(PEPTIDE, precursor_mz=pmz)
    r0, r1 = _ion(_sc(plain, t, _ps(p), mu_run=0.0), a), _ion(_sc(filled, t, _ps(p), mu_run=0.0), a)
    assert r1["chance_count"] == r0["chance_count"] == 20  # was 40: the empty positions' unmeasured points
    assert r1["shadow_exposed_hits"] == 20 and r1["llr"] == pytest.approx(r0["llr"], abs=1e-12)


def test_the_ladders_shadows_count_measured_points_only(run):
    from constellation.massspec.sweep.shadows import ShadowSettings

    bundle, scans, pmz = run
    assert ladder_sweep_settings().shadows_for(2).measured
    st = replace(ladder_sweep_settings(), shadows={2: ShadowSettings()})
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    plan = compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())
    with pytest.raises(ValueError, match="measured"):
        sweep(bundle, plan, st, reducers=[LadderScorer(LadderContext(parameters=_ps(_random_params(
            np.random.default_rng(206)))))])  # fmt: skip


def test_the_feature_set_is_version_4():
    """Version 2 here; version 3 since the merged §1.5 bracket rule changed
    a purity g, and E marked uncalibrated (plan §3.7, D46); 4 since §1.3's
    own isotopes left the shadows (D48)."""
    from constellation.massspec.search.ladder import FEATURE_SET

    assert FEATURE_SET == {"name": "ladder-evidence", "version": 4, "calibrated": False}


# ── #6: parameters cannot change under their key ───────────────────────


def test_parameters_cannot_change_under_their_key(run):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    bundle, scans, pmz = run
    a = np.random.default_rng(207).normal(0, 1.5, 360)
    p = replace(_random_params(np.random.default_rng(208)), a=a)
    a[:] = 9.0  # the caller's array: not the parameters'
    assert not np.any(p.a == 9.0)
    with pytest.raises(ValueError):
        p.a[:] = 5.0
    ps = _ps(p)
    red = LadderScorer(LadderContext(parameters=ps, mu_run=0.0))
    plan = compile_queries(_targets(pmz).slice(0, 1), levels=[2], channels=ChannelSettings.for_ladder())
    first = sweep(bundle, plan, ladder_sweep_settings(), reducers=[red]).table(E)
    # The caller swaps the set's parameters after the scorer was made: a
    # set's mappings are read-only (D40), and the scorer scores with what it
    # was given, under that key.
    with pytest.raises(TypeError):
        ps.params[(MODE, ALL_FOLDS)] = replace(p, a=np.full(360, 5.0))
    second = sweep(bundle, plan, ladder_sweep_settings(), reducers=[red]).table(E)
    assert second.column("evidence").to_pylist() == first.column("evidence").to_pylist()
    assert set(second.column("parameters").to_pylist()) == {red.context.parameters.key()}
    meta = {"note": ["a"]}
    q = ParameterSet({(MODE, ALL_FOLDS): p}, meta=meta)
    key = q.key()
    meta["note"].append("b")
    assert q.key() == key


# ── #7: the public feature function ────────────────────────────────────


@pytest.mark.parametrize("change", ["nearest", "spacing"])
def test_the_public_feature_function_checks_its_sweep(tmp_path, change):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep
    from constellation.massspec.sweep.shadows import ShadowSettings

    rng = np.random.default_rng(209)
    *_, theo = _ladder(PEPTIDE)
    pmz = _pmz(PEPTIDE, 2)
    b = _one_scan(tmp_path, "pub", [theo[6] * (1 - 1e-6), theo[6] * (1 + 7e-6)], [3e4, 2e4], pmz=pmz)
    plan = compile_queries(_target(PEPTIDE, precursor_mz=pmz), levels=[2], channels=ChannelSettings.for_ladder())
    st = ladder_sweep_settings()
    st = replace(st, rules={2: "nearest"}) if change == "nearest" else replace(
        st, shadows={2: ShadowSettings(spacing=1e-6, measured=True)})  # fmt: skip
    c = _Capture()
    sweep(b, plan, st, reducers=[c])
    with pytest.raises(ValueError, match="'all'" if change == "nearest" else "shadows"):
        ladder_cells(c.batch, LadderContext(parameters=_ps(_random_params(rng)), mu_run=0.0))


# ── #8: widths ─────────────────────────────────────────────────────────


def test_non_finite_or_negative_widths_are_refused(run):
    bundle, scans, pmz = run
    rng = np.random.default_rng(210)
    ps = _ps(_random_params(rng))
    for bad in (np.nan, -1.0, 0.0, np.inf):
        with pytest.raises(ValueError, match="tight_ppm"):
            LadderContext(parameters=ps, tight_ppm=bad)
        with pytest.raises(ValueError, match="header_tolerance_ppm"):
            LadderContext(parameters=ps, header_tolerance_ppm=bad)
    t = _targets(pmz).slice(0, 1)
    pu = _ps(_purity_params(rng))
    for bad in (np.nan, -1.0, np.inf):
        with pytest.raises(ValueError, match="MS1 tolerance"):
            score_ladder(bundle, t, pu, ms1_tolerance=(bad, "ppm"), layout="scan_major")
        with pytest.raises(ValueError, match="rt_window"):
            score_ladder(bundle, t, ps, rt_window=bad, layout="scan_major")
    # A direct purity reducer on a sweep of NaN MS1 tolerance.
    st = replace(ladder_sweep_settings(purity=True), tolerances={1: (float("nan"), "ppm"), 2: (30.0, "ppm")})
    from constellation.massspec.search.ladder.scorer import ladder_plan
    from constellation.massspec.sweep.engine import sweep

    lp = ladder_plan(bundle, t, supply="purity")
    with pytest.raises(ValueError, match="MS1 tolerance"):
        sweep(bundle, lp.plan, st, reducers=[LadderScorer(LadderContext(parameters=pu), lp.totals)])


# ── #9: parity's raw window and float32 ────────────────────────────────


def test_parity_needs_room_in_its_raw_window_for_float32(tmp_path):
    pmz = _pmz(PEPTIDE, 2)
    mz = _ladder(PEPTIDE)[-1][6]
    t = _target(PEPTIDE, precursor_mz=pmz)
    zero = ParityOffset((0.0,), (0.0,))
    for w in (10.0, 20.0):
        prm = _ps(replace(_random_params(np.random.default_rng(211), objective="parity"), window_ppm=w))
        b = _one_scan(tmp_path, f"edge{int(w)}", [mz * (1 + (w + 1e-7) / 1e6)], [1e5], pmz=pmz)
        with pytest.raises(ValueError, match="float32"):
            _sc(b, t, prm, raw_ppm=w, parity_offset=zero)  # censored the point float32 rounds onto W
        r = _sc(b, t, prm, raw_ppm=w + 1, parity_offset=zero)
        assert r.table(E).column("n_matched").to_pylist() == [1]
    # Production keeps R ≥ W + |μ| exactly.
    _sc(b, t, _ps(replace(_random_params(np.random.default_rng(212)), window_ppm=20.0)), raw_ppm=20.0, mu_run=0.0)


# ── #10: one plan for the fit and the scorer ───────────────────────────


def test_the_fit_and_the_scorer_compile_one_plan(tmp_path):
    from constellation.massspec.search.ladder.scorer import ladder_plan
    from constellation.massspec.sweep.engine import sweep

    b, t, _ = _envelope_run(tmp_path, "LVNELTEFAKLVNELTEFAK", 3, "wide")
    ev = _sc(b, t, _ps(_purity_params(np.random.default_rng(213)))).table(E).to_pylist()
    lp = ladder_plan(b, t, supply="purity")
    assert lp.isotopes["given"] is False and lp.isotopes["compiled"] >= lp.isotopes["needed"] > 6
    red = LadderIonReducer(LadderContext(window=20.0, supply="purity"), lp.totals)
    fit = sweep(b, lp.plan, ladder_sweep_settings(purity=True, shadow_cells="eligible"), reducers=[red]).table(I)
    assert fit.num_rows > 0
    pairs = {(r["scan"], r["g_bin"], r["g_source"]) for r in fit.to_pylist()}
    assert pairs == {(r["scan"], r["g_bin"], r["g_source"]) for r in ev} == {(2, ev[0]["g_bin"], "purity")}


# ── #11, #14: the roll-up ──────────────────────────────────────────────


def test_the_roll_up_sorts_each_row_a_bounded_number_of_times(run, monkeypatch):
    from constellation.massspec.search.ladder import scorer as s

    bundle, scans, pmz = run
    ev = score_ladder(bundle, _targets(pmz).slice(0, 1), _ps(_random_params(np.random.default_rng(214))),
                      mu_run=0.0, layout="scan_major").table(E).slice(0, 1)  # fmt: skip
    n = 400
    many = pa.concat_tables([ev.set_column(ev.schema.get_field_index("modified_sequence"), "modified_sequence",
                                           pa.array([f"PEPTIDE{j}K"])) for j in range(n)])  # fmt: skip
    seen = []
    real = s._best_per_key

    def counted(table, keys):
        seen.append(table.num_rows)
        return real(table, keys)

    monkeypatch.setattr(s, "_best_per_key", counted)
    out = ladder_precursor_scores(many, max_rows=4)
    assert out.num_rows == n
    assert sum(seen) <= 8 * n  # was quadratic: 80k rows sorted for 400 keys
    # A whole table is read in batches of at most max_rows.
    sizes = []
    batches = s._batches

    def recorded(*args):
        for b in batches(*args):
            sizes.append(b.num_rows)
            yield b

    monkeypatch.setattr(s, "_batches", recorded)
    ladder_precursor_scores(many.combine_chunks(), max_rows=16)
    assert sum(sizes) == n and max(sizes) <= 16


@pytest.mark.parametrize("column, value", [("evidence", np.inf), ("evidence", np.nan), ("evidence", None),
                                           ("parameters", "")])  # fmt: skip
def test_the_roll_up_refuses_rows_it_cannot_score(run, column, value):
    bundle, scans, pmz = run
    ev = score_ladder(bundle, _targets(pmz).slice(0, 1), _ps(_random_params(np.random.default_rng(215))),
                      mu_run=0.0, layout="scan_major").table(E)  # fmt: skip
    i = ev.schema.get_field_index(column)
    bad = ev.slice(0, 1).set_column(i, ev.schema.field(i), pa.array([value], ev.schema.field(i).type))
    with pytest.raises(ValueError):
        ladder_precursor_scores(pa.concat_tables([ev, bad]))
    with pytest.raises(ValueError, match="engine"):
        ladder_precursor_scores(ev, engine="")


# ── #12: chunks ────────────────────────────────────────────────────────


def test_chunks_index_the_batch_once(run, monkeypatch):
    from constellation.massspec.search.ladder import scorer as s
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    bundle, scans, pmz = run
    plan = compile_queries(_targets(pmz).slice(0, 1), levels=[2], channels=ChannelSettings.for_ladder())
    plan = plan.take(np.zeros(100, np.int64))
    c = _Capture()
    sweep(bundle, plan, ladder_sweep_settings(shadow_cells="eligible"), reducers=[c])
    full = (c.batch.matches.query, c.batch.shadows.query)
    assert full[0].size > 100
    visited = []
    for name in ("diff", "isin"):
        real = getattr(np, name)

        def watched(a, *args, _real=real, **kw):
            if any(a is f for f in full):
                visited.append(a.size)
            return _real(a, *args, **kw)

        monkeypatch.setattr(np, name, watched)
    chunks = list(s._chunks(c.batch, 1))
    assert len(chunks) == 100
    assert sum(visited) <= 2 * (full[0].size + full[1].size)  # was a whole-column diff per chunk


# ── #13: invalid identities ────────────────────────────────────────────


def test_invalid_identities_are_refused_on_every_path(run, tmp_path):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    bundle, scans, pmz = run
    ps = _ps(_random_params(np.random.default_rng(216)))
    t = _target(PEPTIDE, precursor_mz=pmz)
    no_id = t.set_column(0, t.schema.field(0), pa.array([None], pa.int64()))
    for work in (None, tmp_path / "w"):
        with pytest.raises(ValueError, match="target_id"):
            _sc(bundle, no_id, ps, mu_run=0.0, work_dir=work)
        with pytest.raises(ValueError, match="role"):
            _sc(bundle, t, ps, mu_run=0.0, role=None, work_dir=work)
    plan = compile_queries(no_id, levels=[2], channels=ChannelSettings.for_ladder())
    with pytest.raises(ValueError, match="target_id"):
        sweep(bundle, plan, ladder_sweep_settings(), reducers=[LadderScorer(LadderContext(parameters=ps))])
    for kw in ({"role": None}, {"role": ""}, {"pass_": 0}, {"pass_": True}):
        with pytest.raises(ValueError):
            LadderScorer(LadderContext(parameters=ps), **kw)
        with pytest.raises(ValueError):
            LadderIonReducer(LadderContext(window=20.0, supply="scan"), **kw)


# ── #15: the stage key ─────────────────────────────────────────────────


def test_the_stage_key_hashes_the_sweeps_stamps_and_not_its_layout_or_a_scalars_type(run):
    from constellation.massspec.precursor_major import build_precursor_major

    bundle, scans, pmz = run
    build_precursor_major(bundle)
    ps = _ps(_random_params(np.random.default_rng(217)))
    t = _targets(pmz).slice(0, 1)
    keys = []
    for layout, mu in (("scan_major", 0), ("scan_major", 0.0), ("precursor_major", 0.0)):
        r = score_ladder(bundle, t, ps, mu_run=mu, layout=layout)
        rec = json.loads(r.metadata[E][b"x.massspec.ladder"])
        assert {"x.massspec.sweep.rules", "x.massspec.sweep.shadows"} <= set(rec["sweep"]["stamps"])
        assert "x.massspec.sweep.layout" not in rec["sweep"]["stamps"]
        keys.append(r.metadata[E][b"x.massspec.ladder.key"])
    assert len(set(keys)) == 1


# ── #16: an offset from the parameters' table selects ──────────────────


def test_a_fitted_offset_selects_and_corrects_as_a_given_one(tmp_path):
    # Candidates at −1 and +7 ppm, W = 5, the run's offset +6 from the
    # parameters' table: production selects +7 (e = +1, matched), as with
    # the offset given.
    from constellation.massspec.sweep.engine import run_identity

    rng = np.random.default_rng(218)
    *_, theo = _ladder(PEPTIDE)
    k = theo.size // 2
    scans, pmz = _run(rng, skip=(k,), extra=(np.array([theo[k] * (1 - 1e-6), theo[k] * (1 + 7e-6)]),
                                             np.array([3e4, 2e4])))  # fmt: skip
    bundle = _bundle(tmp_path, scans)
    p = _random_params(rng, window=5.0)
    t = _targets(pmz).slice(0, 1)
    fitted = score_ladder(bundle, t, _ps(p, run_offsets={run_identity(bundle): {"FTMS": 6.0}}), layout="scan_major",
                          per_ion=True)  # fmt: skip
    given = score_ladder(bundle, t, _ps(p), mu_run=6.0, layout="scan_major", per_ion=True)
    row = next(i for i in fitted.table(I).to_pylist() if i["scan"] == 2 and abs(i["mz_theoretical"] - theo[k]) < 1e-9)
    assert row["error_raw"] == pytest.approx(7.0, abs=1e-6) and row["error"] == pytest.approx(1.0, abs=1e-6)
    assert row["matched"]
    a = {r["scan"]: r["evidence"] for r in fitted.table(E).to_pylist()}
    b = {r["scan"]: r["evidence"] for r in given.table(E).to_pylist()}
    assert a == b
    assert a[2] == pytest.approx(_expected_e(scans[1], PEPTIDE, 2, p, 6.0), abs=1e-9)


def test_e_is_recomputed_where_two_points_share_an_mz_and_an_intensity(tmp_path):
    rng = np.random.default_rng(219)
    pmz = _pmz(PEPTIDE, 2)
    a = _ladder(PEPTIDE)[-1][6]
    s = _ms2(2, 600.0, np.array([a, a]), np.array([500.0, 500.0]), pmz, lo=100.0)
    s["tic"] = 1e6
    b = _bundle(tmp_path, [s], "tie")
    p = _random_params(rng)
    ev = _sc(b, _target(PEPTIDE, precursor_mz=pmz), _ps(p), mu_run=0.0).table(E)
    assert ev.column("evidence").to_pylist()[0] == pytest.approx(_expected_e(s, PEPTIDE, 2, p, 0.0), abs=1e-9)


def test_e_is_recomputed_for_a_measured_zero_supply(tmp_path):
    rng = np.random.default_rng(220)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2:
            s["tic"] = 0.0
    b = _bundle(tmp_path, scans, "zero")
    p = _random_params(rng)
    ev = score_ladder(b, _targets(pmz).slice(0, 1), _ps(p), mu_run=0.0, layout="scan_major").table(E).to_pylist()
    for r in ev:
        assert r["g_bin"] == 0
        s = next(x for x in scans if x["scan"] == r["scan"])
        assert r["evidence"] == pytest.approx(_expected_e(s, PEPTIDE, 2, p, 0.0), abs=1e-9)


# ── #18: the early return ──────────────────────────────────────────────


def test_production_refuses_a_mean_before_its_early_return():
    p = _random_params(np.random.default_rng(221))
    with pytest.raises(ValueError, match="centred at 0"):
        ion_llr(p, cls=[0], g_bin=[0], matched=[False], error=[np.nan], intensity=[np.nan], percentile=[np.nan],
                chance_count=[-1], mu=5.0)  # fmt: skip


# ── #16: the replay's remaining edges, and the fixture's winners per run ─


def test_the_replay_scores_a_finite_error_outside_its_window_as_0_and_refuses_a_missing_fold():
    from constellation.massspec.search.ladder.replay import replay_pilot

    p = _random_params(np.random.default_rng(222), objective="parity", mu=0.0)
    seq = "PEPTIDEK"
    pairs = pa.table({"run": ["r", "r"], "pair": [0, 1], "modified_sequence": [seq] * 2, "L": [8, 8], "qz": [2, 2],
                      "tic": [1e6, 1e6], "iit_s": [0.05, 0.05], "win_lo": pa.array([150.0, 150.0], pa.float32()),
                      "win_hi": pa.array([1500.0, 1500.0], pa.float32()), "mode": ["DDA/28", "DDA/28"],
                      "fold": [0, 0]})  # fmt: skip
    # Pair 1's one ion lies below its window with a finite, matched error:
    # out of range, 0, not a match.
    ions = pa.table({"run": ["r", "r"], "pair": [0, 1], "ion_type": [4, 4], "ion_number": [3, 3], "frag_z": [1, 1],
                     "mz": pa.array([400.0, 120.0], pa.float32()), "err": pa.array([1.0, 1.0], pa.float32()),
                     "inten": pa.array([1e4, 1e4], pa.float32()), "pct": pa.array([0.5, 0.5], pa.float32()),
                     "shift_hits": [2, 2], "offset": pa.array([0.0, 0.0], pa.float32())})  # fmt: skip
    got = replay_pilot(pairs, ions, ParameterSet({("DDA/28", 0): p}))
    assert got[1] == 0.0 and got[0] != 0.0
    # A fold whose parameters are not there (a skipped reference) is refused,
    # not scored by another fold's or by pooled parameters.
    other = pairs.set_column(pairs.schema.get_field_index("fold"), "fold", pa.array([1, 1], pa.int64()))
    for ps in (ParameterSet({("DDA/28", 0): p}), ParameterSet({("DDA/28", 0): p, ("DDA/28", ALL_FOLDS): p})):
        with pytest.raises(KeyError):
            replay_pilot(other, ions, ps)


def test_the_fixtures_exported_winners_cover_both_runs():
    import pyarrow.parquet as pq

    from test_massspec_search_ladder_parity import DATA

    pairs = pq.read_table(DATA / "pairs.parquet")
    gold = pc.is_valid(pairs.column("gold_s")).to_numpy(zero_copy_only=False)
    gold &= ~np.isnan(pairs.column("gold_s").to_numpy(zero_copy_only=False).astype(np.float64))
    runs = np.asarray(pairs.column("run").to_pylist())
    per_run = {r: int(gold[runs == r].sum()) for r in np.unique(runs)}
    assert len(per_run) == 2 and min(per_run.values()) >= 20, per_run  # 26 and 28 of 281 pairs
