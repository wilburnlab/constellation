"""Codex's review of PR B after the PR A merge (2026-12-28, ladder-evidence
plan §3.9, F30): each finding's case, from its probe, failing on e9a9e00."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_fit import (
    MODE,
    SETTINGS,
    F,
    _fit,
    _one_cell_runs,
    _set,
    _synthetic,
)
from test_massspec_search_ladder_fit_merge_prA_review import _with
from test_massspec_search_ladder_fit_pilot import frozen  # noqa: F401  (a fixture)

from constellation.core.stats.fit_trace import FitTrace, trace_key
from constellation.massspec.search.ladder.fit_pilot import fit_pilot, fit_pilot_mode
from constellation.massspec.search.ladder.replay import pilot_rows
from constellation.massspec.search.ladder.scorer import check_feature_set

SMALL = dataclasses.replace(SETTINGS, min_train_pairs=30, min_null_cells=50, max_iter=15)


@pytest.fixture(scope="module")
def small():
    return _synthetic(n_train=60, n_null=60, n_cells=10)


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def _fit_small(tmp_path, ions, pairs, runs, settings=SMALL, name="w"):
    return _quiet(_fit, tmp_path, _with(ions), pairs, runs, settings=settings, name=name)


def _offsets(tmp_path, ions, pairs, runs, parameters, name="new"):
    path = tmp_path / f"{name}.parquet"
    pq.write_table(ions, path)
    return _quiet(F.fit_offsets, path, pairs, runs, parameters, settings=SMALL, work_dir=tmp_path / f"{name}-work",
                  unverified=True)  # fmt: skip


# ── H1: a fit needs training pairs of its own ──────────────────────────


def test_a_mode_of_null_rows_alone_is_not_fitted(small, tmp_path):
    """H1: with ``min_train_pairs=0`` a mode whose rows were null pairs alone
    was fitted, its π the hierarchy's upper bracket (0.98) from empty counts."""
    ions, pairs, runs = small
    only_null = ions.filter(pc.greater_equal(ions.column("query"), 60))
    with pytest.raises(ValueError, match="nothing can score"):
        _fit_small(tmp_path, only_null, pairs, runs, settings=dataclasses.replace(SMALL, min_train_pairs=0))


# ── H2: a run asked for, with no rows, loses its offset ────────────────


def test_a_refit_run_without_rows_loses_its_offset(small, tmp_path):
    """H2: a run given again with its training pairs but no ion rows kept its
    earlier offset and was not weak; it is now weak, of weight 0, with no
    offset, and returned among the weak runs."""
    ions, pairs, runs = small
    fit = _fit_small(tmp_path, ions, pairs, runs)
    assert "run0" in fit.parameters.run_offsets
    without = _with(ions.filter(pc.not_equal(ions.column("acquisition_id"), 100)))
    out, weak = _offsets(tmp_path, without, pairs, runs, fit.parameters)
    assert "run0" not in out.run_offsets
    entry = out.meta["runs"]["100"]
    assert entry["weak"] is True and entry["offset"] is None and entry["held_out_weight"] == 0.0
    assert "run0" in weak and "run0" in out.meta["weak_runs"]
    # The other runs are solved again as before.
    assert set(out.run_offsets) == {"run1", "run2", "run3"}


def test_a_fit_marks_a_run_of_training_pairs_and_no_rows_weak(small, tmp_path):
    """H2, in the main fit: a run with training pairs and no rows had zero
    anchors and ``weak=False``."""
    ions, pairs, runs = small
    fit = _fit_small(tmp_path, ions.filter(pc.not_equal(ions.column("acquisition_id"), 100)), pairs, runs)
    assert fit.parameters.meta["runs"]["100"]["weak"] is True
    assert "run0" in fit.weak_runs and "run0" not in fit.parameters.run_offsets


# ── M1: offsets on versionless rows ────────────────────────────────────


def test_offsets_of_versionless_rows_give_a_set_that_does_not_score(small, tmp_path):
    """M1: offsets solved on rows without a feature version kept the set's
    version 5 and scored; the set now records none, as fit_ladder's would."""
    ions, pairs, runs = small
    fit = _fit_small(tmp_path, ions, pairs, runs)
    assert fit.parameters.feature_version is not None
    out, _ = _offsets(tmp_path, ions, pairs, runs, fit.parameters)  # no feature_version column
    assert out.feature_version is None
    with pytest.raises(ValueError, match="record no feature version"):
        check_feature_set(out)
    # Rows that record it keep it.
    kept, _ = _offsets(tmp_path, _with(ions), pairs, runs, fit.parameters, name="v")
    assert kept.feature_version == fit.parameters.feature_version


# ── M2, M3, the pair check: rows read whole ────────────────────────────


@pytest.mark.parametrize("key", ["scan", "query"])
def test_a_null_join_key_is_refused(small, tmp_path, key):
    """M2: rows with a null scan (or query) left the inner join silently, and
    the fit ran on fewer training pairs."""
    ions, pairs, runs = small
    v = ions.column(key).to_pylist()
    bad = _set(ions, key, [None if i < 90 else x for i, x in enumerate(v)])
    with pytest.raises(ValueError, match=f"has no {key}"):
        _fit_small(tmp_path, bad, pairs, runs)


@pytest.mark.parametrize("column", ["error_raw", "intensity", "percentile"])
def test_a_measurement_without_a_point_is_refused(small, tmp_path, column):
    """M3: a row with a finite error, intensity and percentile but no point
    index was read as an empty cell (a miss)."""
    ions, pairs, runs = small
    has = ~ions.column("point_index").is_null().to_numpy(zero_copy_only=False)
    i = int(np.flatnonzero(has)[0])
    point = ions.column("point_index").to_pylist()
    point[i] = None
    bad = _set(ions, "point_index", point)
    if column != "error_raw":  # keep only ``column`` measured on that row
        for other in {"error_raw", "intensity", "percentile"} - {column}:
            vals = bad.column(other).to_pylist()
            vals[i] = None
            bad = _set(bad, other, vals)
    with pytest.raises(ValueError, match=f"a {column} but no point index"):
        _fit_small(tmp_path, bad, pairs, runs)


def test_a_pair_split_across_modes_is_refused(small, tmp_path):
    """The boundary note: a (query, scan) whose cells named two modes had its
    training pair counted for the first mode only."""
    ions, pairs, runs = small
    acq, q, ch = (ions.column(k).to_numpy() for k in ("acquisition_id", "query", "channel"))
    one = (acq == 100) & (q == 0) & (ch == int(ch[(acq == 100) & (q == 0)].max()))
    mode = np.where(one, "FTMS/HCD/35", np.array(ions.column("mode").to_pylist(), dtype=object))
    with pytest.raises(ValueError, match="disagree on its mode"):
        _fit_small(tmp_path, _set(ions, "mode", mode.tolist()), pairs, runs)


# ── M4, M5, L1: solves with no support, out of reach ───────────────────

_KAPPA_ROWS = [("train", 0.0, 0.55)] * 250 + [("train", None, None)] * 250 + [("null", 0.0, 0.55)] * 10 \
    + [("null", None, None)] * 90  # fmt: skip


def _kappa_case(tmp_path, settings, name):
    ions, pairs, runs = _one_cell_runs([_KAPPA_ROWS, [], _KAPPA_ROWS])
    ions = _set(ions, "ion_class", ([0] * 500 + [1] * 10 + [0] * 90) * 2)
    path = tmp_path / f"{name}.parquet"
    pq.write_table(_with(ions), path)
    return _quiet(F.fit_ladder, path, pairs, runs, work_dir=tmp_path / f"{name}-w", settings=settings,
                  unverified=True)  # fmt: skip


def test_a_class_with_no_cells_takes_the_global_kappa(tmp_path):
    """M4: with ``min_kappa_cells=0`` every class solved its own κ, a class
    of no cells running to the upper bracket (κ ≈ 403)."""
    fit = _kappa_case(tmp_path, F.FitSettings(min_kappa_cells=0), "k0")
    p = fit.parameters.params[(MODE, 0)]
    assert p.extra["chance"]["classes_own"] == 2  # classes 0 and 1 have cells
    assert p.kappa[7] == p.kappa[2] < 400


def test_an_empty_class_keeps_its_parents_intercept_without_shrinkage():
    """M4: with ``prior_k=0`` a class of no channels solved 0 = 0 and ran to
    −12; it now keeps its parent's intercept, as with shrinkage."""
    n = np.zeros((360, 6))
    n[0, 0], n[0, 1] = 100, 1
    r = n.copy()
    r[0, 0] = 40
    a0, _, _ = F._pi_from_counts(r, n, 6, 0.0, production=True)
    a100, _, _ = F._pi_from_counts(r, n, 6, 100.0, production=True)
    assert a0[7] > -11
    assert a0[7] == pytest.approx(a100[7], abs=1e-9)


def test_a_pinned_supply_bin_is_counted():
    """L1: a supply bin whose target was out of reach (1.5 of at most 1) was
    left out of ``pi_pinned``, taken from the centred coarse intercepts."""
    n = np.zeros((360, 6))
    n[0, 0], n[0, 1] = 100, 1
    r = n.copy()
    r[0, 0] = 40
    _, _, pinned = F._pi_from_counts(r, n, 6, 100.0, production=True)
    assert pinned >= 1


def test_an_out_of_reach_class_kappa_is_an_error_under_strict(tmp_path):
    """M5: a class's κ pinned at a bracket end was recorded but never raised
    under ``strict``, as F11 says it must; without ``strict`` it is a warning."""
    with pytest.raises(RuntimeError, match="κ of class"):
        _kappa_case(tmp_path, F.FitSettings(strict=True, min_kappa_cells=10), "strict")
    fit = _kappa_case(tmp_path, F.FitSettings(min_kappa_cells=10), "loose")
    assert list(fit.parameters.params[(MODE, 0)].extra["chance"]["classes_pinned"]) == [1]
    assert any("κ of class" in w for w in fit.warnings)


# ── L2: one row per trace identity ─────────────────────────────────────


def test_a_production_traces_digest_does_not_depend_on_row_order(tmp_path):
    """L2: the selected model's final σ was recorded as a parameter and as a
    solve under one identity, and reversing the trace changed its digest."""
    fit = _kappa_case(tmp_path, F.FitSettings(min_kappa_cells=10), "trace")
    t = fit.trace
    assert trace_key(t) == trace_key(t.take(pa.array(np.arange(t.num_rows)[::-1])))


def test_a_trace_with_two_rows_of_one_identity_is_refused():
    """L2: ``trace_key`` refuses a trace whose canonical order is not one."""
    tr = FitTrace("t")
    tr.record("s", "g", 0, sigma=np.array([1.0]))
    tr.solve("s", "g", 0, "sigma", np.array([1.5]), residual=0.0, bracket=1e-3, lower=0.0, upper=2.0)
    with pytest.raises(ValueError, match="sharing"):
        trace_key(tr.table())


# ── M7, L3: the pilot's lower-level fit ────────────────────────────────


def _pilot_args(data):
    pairs, ions, _, train, ctl = data
    rows = pilot_rows(pairs, ions)
    use = rows.fold == 1
    return rows, use[rows.g], train & use, ctl & use


def test_fit_pilot_mode_refuses_integer_masks(frozen):  # noqa: F811
    """M7: an integer 0/1 control mask was read as indices and changed μ
    under the same reported counts."""
    rows, sel, train, ctl = _pilot_args(frozen)
    with pytest.raises(ValueError, match="boolean flags"):
        fit_pilot_mode(rows, sel, train, ctl.astype(int))
    with pytest.raises(ValueError, match="boolean flags"):
        fit_pilot_mode(rows, sel.astype(int), train, ctl)
    with pytest.raises(ValueError, match="one flag per pair"):
        fit_pilot_mode(rows, sel, train[:-1], ctl)


def test_fit_pilot_refuses_overlapping_masks_and_no_iterations(frozen):  # noqa: F811
    """M7: overlapping training and control pairs, and ``n_iter=0`` (the
    starting widths and μ = 0 returned as fitted), were accepted."""
    pairs, ions, _, train, ctl = frozen
    with pytest.raises(ValueError, match="both training and control"):
        fit_pilot(pairs, ions, train=train, control=train | ctl, min_train_pairs=1)
    with pytest.raises(ValueError, match="n_iter"):
        fit_pilot(pairs, ions, train=train, control=ctl, min_train_pairs=1, n_iter=0)
    rows, sel, tr, ct = _pilot_args(frozen)
    with pytest.raises(ValueError, match="both training and control"):
        fit_pilot_mode(rows, sel, tr, tr | ct)
    with pytest.raises(ValueError, match="n_iter"):
        fit_pilot_mode(rows, sel, tr, ct, n_iter=0)


def test_the_pilot_trace_pairs_each_objective_with_its_state(frozen):  # noqa: F811
    """L3: each EM row held the updated parameters beside the objective of
    the parameters before the update. Now a row's parameters are those its
    objective was evaluated at, and the returned state has a row of its own,
    whose objective is the next iteration's."""
    rows, sel, tr_mask, ct_mask = _pilot_args(frozen)

    def em(n):
        tr = FitTrace("pilot")
        x = fit_pilot_mode(rows, sel, tr_mask, ct_mask, trace=tr, n_iter=n)
        t = tr.table().filter(pc.equal(tr.table().column("stage"), "em"))
        return x, t

    def at(t, it, param):
        m = pc.and_(pc.equal(t.column("iteration"), it), pc.equal(t.column("parameter"), param))
        return t.filter(m)

    one, t1 = em(1)
    two, t2 = em(2)
    assert at(t1, 0, "mu").column("value")[0].as_py() == 0.0  # the starting μ
    assert at(t1, 1, "mu").column("value")[0].as_py() == one.mu  # the returned μ
    # The returned state's objective is the one the next iteration evaluates.
    assert at(t1, 1, "objective").column("objective")[0].as_py() == at(t2, 1, "objective").column("objective")[0].as_py()
    assert two.mu != one.mu


# ── L4: p0's counts, row by row ────────────────────────────────────────


@pytest.mark.parametrize("tight, in_range", [([150, -50], [100, 100]), ([5, 0], [4, 10])])
def test_p0_refuses_impossible_counts(tight, in_range):
    """L4: rows of n_tight 150 and −50 of 100 each summed to a p0 of 0.5."""
    ev = pa.table({"n_tight": tight, "n_in_range": in_range, "header_match": [0, 0]})
    with pytest.raises(ValueError, match="0 ≤ n_tight ≤ n_in_range"):
        F.ladder_p0(ev, min_channels=10)


def test_p0_refuses_fractional_counts():
    ev = pa.table({"n_tight": [1.5, 2.0], "n_in_range": [10.0, 10.0], "header_match": [0, 0]})
    with pytest.raises(ValueError, match="whole counts"):
        F.ladder_p0(ev, min_channels=10)


# ── H3: ion rows into a new or empty directory ─────────────────────────


def test_ion_rows_refuse_a_directory_that_holds_files(tmp_path):
    """H3: a second extraction into the same directory left the first's
    surplus parts there, and a fit read them as its own rows."""
    from test_massspec_search_ladder import _bundle, _run, _targets

    from constellation.massspec.search.ladder.scorer import ladder_ion_rows

    scans, pmz = _run(np.random.default_rng(20))
    bundle = _bundle(tmp_path / "b", scans)
    targets = _targets(pmz)
    out = _quiet(ladder_ion_rows, bundle, targets, tmp_path / "out", layout="scan_major")
    assert any(out.glob("*.parquet"))
    with pytest.raises(FileExistsError, match="not empty"):
        ladder_ion_rows(bundle, targets.slice(0, 1), tmp_path / "out", layout="scan_major")
    (tmp_path / "empty").mkdir()
    again = _quiet(ladder_ion_rows, bundle, targets.slice(0, 1), tmp_path / "empty", layout="scan_major")
    assert any(again.glob("*.parquet"))
