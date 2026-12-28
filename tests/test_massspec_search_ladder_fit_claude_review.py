"""The Claude review of PR B (the production fit): one test per finding, each
failing on the code before (``cac4003``). Plan §3.9 F27–F30."""

from __future__ import annotations

import dataclasses
import json
from functools import partial
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_fit import (
    MODE,
    SETTINGS,
    _gem_rows,
    _one_cell_runs,
    _record,
    _set,
    _stamped,
    _synthetic,
)

from constellation.core.stats.fit_trace import FitTrace
from constellation.massspec.search.ladder import fit as F
from constellation.massspec.search.ladder.model import Q_CLIP, intensity_bins, q_prob, thaw_json

_fit_ladder = partial(F.fit_ladder, unverified=True)
PURITY = F.FitSettings(supply="purity", strict=True)


def _write(path, t, rec, key="k"):
    pq.write_table(t.replace_schema_metadata({b"x.massspec.ladder": json.dumps(rec).encode(),
                                              b"x.massspec.ladder.key": key.encode()}), path)  # fmt: skip
    return path


def _acq(t, acq):
    return t.filter(pc.equal(t.column("acquisition_id"), acq))


# ── H1 / S3 / X1: a run's identity is the one its rows were swept from ──


def test_the_runs_table_must_name_the_run_the_rows_were_swept_from(tmp_path):
    ions, pairs, runs = _gem_rows(260)
    tol = {"ms1_tolerance": [10.0, "ppm"]}
    # Stamps name each run by its digest; the table by a file stem.
    src = _stamped(tmp_path, ions, "a", run=lambda a: f"digest-{a}")
    with pytest.raises(ValueError, match="swept from run"):
        F.fit_ladder(src, pairs, runs, settings=PURITY, work_dir=tmp_path / "w1")
    # Another analyzer than the stamp's.
    src = _stamped(tmp_path, ions, "b")
    itms = _set(runs, "analyzer", ["ITMS"] * runs.num_rows)
    with pytest.raises(ValueError, match="swept from run"):
        F.fit_ladder(src, pairs, itms, settings=PURITY, work_dir=tmp_path / "w2")
    # Two runs swept under one acquisition (ladder_ion_rows' default 0).
    d = tmp_path / "merged"
    d.mkdir()
    for acq, run in ((0, "r0"), (2, "r2")):
        _write(d / f"{run}.parquet", _set(_acq(ions, acq), "acquisition_id", [0] * _acq(ions, acq).num_rows),
               {**_record(0, run, "purity"), **tol})  # fmt: skip
    with pytest.raises(ValueError, match="rows of 2 runs"):
        F.fit_ladder(d, pairs, runs, settings=PURITY, work_dir=tmp_path / "w3")
    # One run under two acquisitions.
    d = tmp_path / "twice"
    d.mkdir()
    for acq in (0, 2):
        _write(d / f"{acq}.parquet", _acq(ions, acq), {**_record(acq, "r0", "purity"), **tol})
    with pytest.raises(ValueError, match="is acquisitions"):
        F.fit_ladder(d, pairs, runs, settings=PURITY, work_dir=tmp_path / "w4")
    # The stamp's acquisition is its rows'.
    d = tmp_path / "moved"
    d.mkdir()
    _write(d / "0.parquet", _acq(ions, 0), {**_record(2, "r2", "purity"), **tol})
    _write(d / "2.parquet", _acq(ions, 2), {**_record(2, "r2", "purity"), **tol})
    with pytest.raises(ValueError, match="acquisition"):
        F.fit_ladder(d, pairs, runs, settings=PURITY, work_dir=tmp_path / "w5")
    # The table's own names: checked, and said so.
    fit = F.fit_ladder(_stamped(tmp_path, ions, "c"), pairs, runs, settings=PURITY, work_dir=tmp_path / "w6")
    # Acquisition 1 has no rows: nothing names it, so nothing checked it.
    assert {k: v["identity_checked"] for k, v in fit.parameters.meta["runs"].items()} == {"0": True, "1": False,
                                                                                         "2": True}  # fmt: skip
    # A stamp that names no run is not a fit's.
    rec = _record(0, "r0", "purity")
    del rec["run"]
    with pytest.raises(ValueError, match="does not name its run"):
        F.fit_ladder(_write(tmp_path / "x.parquet", _acq(ions, 0), {**rec, **tol}), pairs, runs, settings=PURITY,
                     work_dir=tmp_path / "w7")  # fmt: skip


def test_offsets_keep_the_stamped_run_of_every_acquisition(tmp_path):
    ions, pairs, runs = _gem_rows(260)
    fit = F.fit_ladder(_stamped(tmp_path, ions, "f"), pairs, runs, settings=PURITY, work_dir=tmp_path / "w")
    s = F.FitSettings(supply="purity")
    # Another source for a known acquisition, stamped and tabled alike.
    other = _set(runs, "source", [f"x{a}" for a in runs.column("acquisition_id").to_pylist()])
    with pytest.raises(ValueError, match="is source"):
        F.fit_offsets(_stamped(tmp_path, ions, "o1", run=lambda a: f"x{a}"), pairs, other, fit.parameters,
                      settings=s, work_dir=tmp_path / "o1w")  # fmt: skip
    # A known run under a new acquisition.
    new = ions.set_column(0, "acquisition_id", pc.add(ions.column("acquisition_id"), 10))
    new_pairs = pairs.set_column(0, "acquisition_id", pc.add(pairs.column("acquisition_id"), 10))
    new_runs = runs.set_column(0, "acquisition_id", pc.add(runs.column("acquisition_id"), 10))
    with pytest.raises(ValueError, match="is acquisition"):
        F.fit_offsets(_stamped(tmp_path, new, "o2", run=lambda a: f"r{a - 10}"), new_pairs, new_runs,
                      fit.parameters, settings=s, work_dir=tmp_path / "o2w")  # fmt: skip
    # A runs table that is not the stamps'.
    with pytest.raises(ValueError, match="swept from run"):
        F.fit_offsets(_stamped(tmp_path, ions, "o3", run=lambda a: f"y{a}"), pairs, runs, fit.parameters,
                      settings=s, work_dir=tmp_path / "o3w")  # fmt: skip
    ps, _ = F.fit_offsets(_stamped(tmp_path, ions, "o4"), pairs, runs, fit.parameters, settings=s,
                          work_dir=tmp_path / "o4w")  # fmt: skip
    added = ps.meta["offsets_added"][-1]
    assert added["settings"]["min_anchors"] == s.min_anchors and added["settings"]["supply"] == "purity"  # L5
    assert added["code"] == F._code_version()
    assert [v["identity_checked"] for v in ps.meta["runs"].values() if v["source"] != "r1"] == [True, True]


def test_a_bundle_sweeps_rows_refuse_a_runs_table_of_other_sources(tmp_path):
    """End to end (X1): ion rows from two bundle sweeps. A runs table of
    file stems, of the two identities swapped, or of two runs swept under
    ladder_ion_rows' default acquisition 0, is refused; the sweep's own
    identities fit, and the scorer finds the run's offset under them."""
    from test_massspec_search_ladder import _bundle, _run, _targets

    from constellation.massspec.search.ladder.scorer import ladder_ion_rows
    from constellation.massspec.sweep.engine import run_identity

    groups, i = {}, 0
    while len(groups) < 2:
        groups.setdefault(F.fold_of(f"pool{i}"), f"pool{i}")
        i += 1
    files, zero, runs = [], [], []
    for r, ppm in enumerate((4.0, -3.0)):
        scans, pmz = _run(np.random.default_rng(20 + r), planted_ppm=ppm, skip=())
        b = _bundle(tmp_path / f"b{r}", scans, name=f"run{r}")
        files.append(ladder_ion_rows(b, _targets(pmz), tmp_path / f"ions{r}", acquisition_id=r, layout="scan_major"))
        zero.append(ladder_ion_rows(b, _targets(pmz), tmp_path / f"zero{r}", layout="scan_major"))
        runs.append({"acquisition_id": r, "group": groups[r], "source": run_identity(b), "analyzer": "FTMS"})
    ions = pa.concat_tables([pq.read_table(f) for f in files])
    key = {(a, q, s, t) for a, q, s, t in zip(*(ions.column(c).to_pylist() for c in
                                                   ("acquisition_id", "query", "scan", "target_id")), strict=True)}  # fmt: skip
    pairs = pa.Table.from_pylist([{"acquisition_id": a, "query": q, "scan": s, "target_id": t,
                                   "role": "train" if t == 1 else "null"}
                                  for a, q, s, t in sorted(key) if t == 2 or s == 2])  # fmt: skip
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, min_kappa_cells=1, min_anchors=3.0, max_iter=60)
    good = pa.Table.from_pylist(runs)
    for name, table in (("stems", _set(good, "source", ["run0", "run1"])),
                        ("swapped", _set(good, "source", [runs[1]["source"], runs[0]["source"]]))):  # fmt: skip
        with pytest.raises(ValueError, match="swept from run"):
            F.fit_ladder(files, pairs, table, settings=s, work_dir=tmp_path / name)
    zero_pairs = pairs.filter(pc.equal(pairs.column("acquisition_id"), 0))
    with pytest.raises(ValueError, match="rows of 2 runs"):
        F.fit_ladder(zero, zero_pairs, good.slice(0, 1), settings=s, work_dir=tmp_path / "zero")
    fit = F.fit_ladder(files, pairs, good, settings=s, work_dir=tmp_path / "good")
    assert fit.parameters.offset(runs[0]["source"], "FTMS") == pytest.approx(4.0, abs=0.2)
    assert all(v["identity_checked"] for v in fit.parameters.meta["runs"].values())


# ── M2: a fit reads unscored rows of its feature set and fold ─────────


def test_scored_or_foreign_rows_are_refused(tmp_path):
    ions, pairs, runs = _gem_rows(260)
    tol = {"ms1_tolerance": [10.0, "ppm"]}
    scored = _record(0, "r0", "purity", **tol)
    scored["context"]["parameters"] = "abc"
    with pytest.raises(ValueError, match="a scorer wrote"):
        F.fit_ladder(_write(tmp_path / "s.parquet", _acq(ions, 0), scored), pairs, runs, settings=PURITY,
                     work_dir=tmp_path / "w0")  # fmt: skip
    rows = _acq(ions, 0)
    n = rows.num_rows
    for i, (col, arr, match) in enumerate((
        ("parameters", pa.array(["abc"] * n), "parameters"),
        ("feature_version", pa.array([2] * n, pa.int16()), "feature"),
        ("fold", pa.array([1] * n, pa.int8()), "fold"),
    )):  # fmt: skip
        t = rows.append_column(col, arr)
        with pytest.raises(ValueError, match=match):
            F.fit_ladder(_write(tmp_path / f"r{i}.parquet", t, {**_record(0, "r0", "purity"), **tol}), pairs, runs,
                         settings=PURITY, work_dir=tmp_path / f"w{i + 1}")  # fmt: skip


# ── M3: parameters are of the feature set they score ────────────────────


def test_parameters_of_another_feature_set_are_refused_by_the_scorer(tmp_path):
    from constellation.massspec.search.ladder.evidence import LadderContext
    from constellation.massspec.search.ladder.scorer import FEATURE_SET, LadderIonReducer, LadderScorer

    ions, pairs, runs = _gem_rows(260)
    ps = F.fit_ladder(_stamped(tmp_path, ions, "a"), pairs, runs, settings=PURITY, work_dir=tmp_path / "w").parameters
    assert "+git." in ps.meta["code"] or "commit unknown" in ps.meta["code"]
    ctx = LadderContext(parameters=ps, configuration="production")
    LadderScorer(context=ctx, totals=object())  # this version's: accepted
    meta = thaw_json(ps.meta)
    for fs in ({**FEATURE_SET, "version": FEATURE_SET["version"] - 1}, None):
        old = dataclasses.replace(ps, meta={**meta, "feature_set": fs} if fs else
                                  {k: v for k, v in meta.items() if k != "feature_set"})  # fmt: skip
        # The context refuses them itself since D55; each reducer's own check
        # is reached past it.
        with pytest.raises(ValueError, match="older version"):
            LadderContext(parameters=old, configuration="production")
        ctx = LadderContext(parameters=ps, configuration="production")
        object.__setattr__(ctx, "parameters", old)
        with pytest.raises(ValueError, match="older version"):
            LadderScorer(context=ctx, totals=object())
        with pytest.raises(ValueError, match="older version"):
            LadderIonReducer(context=ctx, totals=object())
        with pytest.raises(ValueError, match="older version"):
            F.fit_offsets(_stamped(tmp_path, ions, f"o{fs is None}"), pairs, runs, old,
                          settings=F.FitSettings(supply="purity"), work_dir=tmp_path / f"o{fs is None}w")  # fmt: skip


def test_the_code_version_names_the_commit():
    import subprocess
    from pathlib import Path

    here = Path(F.__file__).resolve().parent
    head = subprocess.run(["git", "-C", str(here), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True)
    if head.returncode:
        assert "commit unknown" in F._code_version()
    else:
        assert head.stdout.strip() in F._code_version()


# ── S1 / S5: one estimator of π whatever the path; a reachable tolerance ──


def test_pi_is_the_hierarchys_fixed_point_whatever_the_iteration_limit(tmp_path):
    """Under F18 a fit's π was the hierarchy's until one proposal was
    refused and the MLE's for good after, so a fit's two folds could end at
    different estimators and ``max_iter`` could flip one. Now π is the
    hierarchy's fixed point in every fit, the same under any settings that
    converge, with the estimator and its gap recorded."""
    ions, pairs, runs = _synthetic(seed=2, n_train=200, n_null=200, n_cells=12)
    fits = [_fit_ladder_dir(tmp_path, ions, pairs, runs, F.FitSettings(**{**SETTINGS.as_dict(), **kw}), f"f{i}")
            for i, kw in enumerate(({"tolerance": 1e-6, "max_iter": 200}, {"tolerance": 1e-7, "max_iter": 1000}))]  # fmt: skip
    for key in fits[0].parameters.params:
        p, q = (f.parameters.params[key] for f in fits)
        for x in (p, q):
            assert x.extra["pi_estimator"] == "hierarchy" and x.extra["converged"]
            assert x.extra["pi_fixed_point_gap"] < 1e-6
        np.testing.assert_allclose(p.a, q.a, atol=1e-5)
        np.testing.assert_allclose(p.beta, q.beta, atol=1e-5)
    with pytest.raises(ValueError, match="below what the M-steps solve to"):
        F.FitSettings(tolerance=1e-8)


def _fit_ladder_dir(tmp_path, ions, pairs, runs, s, name):
    d = tmp_path / name
    d.mkdir()
    pq.write_table(ions, d / "part-0.parquet")
    return _fit_ladder(d, pairs, runs, settings=s, work_dir=tmp_path / f"{name}-work")


def test_the_hierarchy_proposal_is_taken_where_f18_refused_it(tmp_path):
    """Codex's 12-bin case, where the hierarchy lowers the observed
    objective at every step: F18 refused it and took the MLE (bin 0 at
    260/478); π is now the hierarchy's, shrunk towards the class, and the
    fit converges under strict."""
    ions, pairs, runs = _gem_rows(260)
    p = F.fit_ladder(_stamped(tmp_path, ions, "a"), pairs, runs, settings=PURITY,
                     work_dir=tmp_path / "w").parameters.params[(MODE, 0)]  # fmt: skip
    pi = 1 / (1 + np.exp(-(p.a[0] + p.beta)))
    assert p.extra["pi_estimator"] == "hierarchy" and p.extra["converged"]
    assert p.extra["pi_fixed_point_gap"] < 1e-6
    assert abs(pi[0] - 260 / 478) > 5e-3  # not the MLE


# ── S2: σ of a bin without data, and σ at a bound ───────────────────────


def test_sigma_of_an_empty_bin_is_pooled_and_a_pinned_sigma_is_said(tmp_path):
    """Real ions are planted at 10^4..10^7 and chance at 10^3..10^6: bins 0
    , 1 and 10 hold nothing (they kept σ's start, 3.0) and bins 2–3 chance
    alone (σ at the 15 ppm bound, unsaid). Now an empty bin takes the
    fit's pooled σ and a bound is in the trace, the parameters and a
    warning, which ``strict`` does not raise."""
    ions, pairs, runs = _synthetic(seed=0, n_train=200, n_null=200, n_cells=12)
    s = F.FitSettings(**{**SETTINGS.as_dict(), "strict": True})
    fit = _fit_ladder_dir(tmp_path, ions, pairs, runs, s, "a")
    empty = sorted(set(range(11)) - set(intensity_bins(ions.column("intensity").drop_null().to_numpy()).tolist()))
    assert empty == [0, 1, 10]
    floor = int(intensity_bins(np.array([1.0001e4]))[0])
    pinned_bins = set()
    for p in fit.parameters.params.values():
        for stage in (p.extra, p.extra["calibration"]):
            assert list(stage["sigma_pooled"]) == empty
            pinned_bins |= set(stage["sigma_pinned"])
    assert pinned_bins and pinned_bins <= set(range(floor))  # bins of chance alone
    for p in fit.parameters.params.values():
        assert p.sigma[0] == p.sigma[10] != 3.0
        assert all(F._SIG_BOUNDS[0] < p.sigma[b] < F._SIG_BOUNDS[1] for b in empty)
    rows = fit.trace.filter(pc.equal(fit.trace.column("parameter"), "sigma"))
    pinned = rows.filter(pc.equal(rows.column("pinned"), True))
    assert set(pc.unique(pinned.column("stage")).to_pylist()) == {"calibration", "selected"}
    assert any("σ of intensity bin" in w for w in fit.warnings)


# ── S4: κ's equation is over cells with exposure ───────────────────────


def _chance_of(h_counts, hits, hits_n0):
    n_fit = h_counts.shape[0]
    sel = SimpleNamespace(h_counts=h_counts, hits=hits, hits_n0=hits_n0, null_pct=np.ones((n_fit, 10)),
                          n_null=h_counts.sum((1, 2)), null_short=np.zeros((n_fit, 3)))  # fmt: skip
    data = SimpleNamespace(n_fit=n_fit, modes=[MODE])
    s = F.FitSettings(min_null_cells=1, min_kappa_cells=10**9)
    return F._chance(sel, data, None, s, FitTrace("t"), ["m"], F._Problems(False))


def test_cells_of_no_exposure_leave_kappa_alone():
    """S4: n = 0 cells (chance code 0) entered κ's moment equation at the
    prior's rate and pulled κ towards it (0.92 → 0.59 at 20 % of cells);
    κ is now the same with them or without, and their count is recorded."""
    full = np.zeros((1, 360, F._NC))
    code = F._chance_code(np.arange(41), np.full(41, 40))
    full[0, 0, code] = 100
    hits = np.zeros((1, 360))
    hits[0, 0] = 400.0
    a = _chance_of(full, hits, np.zeros((1, 360)))
    with_n0 = full.copy()
    with_n0[0, 0, 0] = 1000  # n = 0 cells, half of them hit
    hits_n0 = np.zeros((1, 360))
    hits_n0[0, 0] = 500.0
    b = _chance_of(with_n0, hits + hits_n0, hits_n0)
    assert b.kappa[0, 0] == a.kappa[0, 0]
    d = b.diagnostics[0]
    assert d["exposure_0"] == 1000 and d["null_hits_exposure_0"] == 500  # X2: exposure_0
    assert d["kappa_cells"] == full.sum() and d["kappa_hits"] == 400


# ── X2: the fit's q is the scorer's; a cell's rows agree ───────────────


def test_the_fits_q_is_the_scorers_including_its_clip():
    rate = np.r_[0.0, 1e-6, F._code_rates(20.0), 50.0]
    for kappa in (1e-3, 1.0, 400.0):
        np.testing.assert_allclose(F._qprob(rate, kappa), q_prob(rate, kappa).numpy(), rtol=1e-12, atol=0)
    q = F._qprob(rate, 400.0)
    assert q.min() == Q_CLIP[0] and q.max() == Q_CLIP[1]


@pytest.mark.parametrize("column", ["shadow_exposed", "shadow_exposed_hits"])
def test_rows_of_one_cell_disagreeing_on_its_exposure_are_refused(tmp_path, column):
    ions, pairs, runs = _synthetic(seed=0, n_train=60, n_null=60, n_cells=6)
    cell = ("acquisition_id", "query", "scan", "channel")
    counts = ions.group_by(list(cell)).aggregate([("channel", "count")])
    many = counts.filter(pc.greater(counts.column("channel_count"), 1)).slice(0, 1).to_pylist()[0]
    mask = np.ones(ions.num_rows, bool)
    for c in cell:
        mask &= ions.column(c).to_numpy() == many[c]
    first = int(np.flatnonzero(mask)[0])
    col = ions.column(column).to_pylist()
    col[first] = (col[first] + 1) % 40
    with pytest.raises(ValueError, match="disagree on its shadow"):
        _fit_ladder_dir(tmp_path, _set(ions, column, col), pairs, runs, SETTINGS, "a")


# ── L4–L9 ───────────────────────────────────────────────────────────────


def test_unstamped_purity_rows_need_the_tolerance_even_beside_stamped_ones(tmp_path):
    """L4: a stamped file's MS1 tolerance had been taken for unverified
    rows of no stamp beside it."""
    ions, pairs, runs = _gem_rows(260)
    d = tmp_path / "mixed"
    d.mkdir()
    _write(d / "0.parquet", _acq(ions, 0), {**_record(0, "r0", "purity"), "ms1_tolerance": [10.0, "ppm"]})
    pq.write_table(_acq(ions, 2), d / "2.parquet")
    with pytest.raises(ValueError, match="MS1 tolerance"):
        F.fit_ladder(d, pairs, runs, settings=F.FitSettings(supply="purity"), work_dir=tmp_path / "w",
                     unverified=True)  # fmt: skip
    fit = F.fit_ladder(d, pairs, runs, settings=F.FitSettings(supply="purity", ms1_tolerance=(10.0, "ppm")),
                       work_dir=tmp_path / "w2", unverified=True)  # fmt: skip
    assert {k: v["identity_checked"] for k, v in fit.parameters.meta["runs"].items()} == {"0": True, "1": False,
                                                                                         "2": False}  # fmt: skip


@pytest.mark.parametrize("kw", [{"window_ppm": True}, {"raw_ppm": "30"}, {"max_iter": 80.0}, {"max_iter": 0},
                                {"min_train_pairs": float("nan")}, {"min_null_cells": -1}, {"min_anchors": 0},
                                {"tolerance": float("inf")}, {"prior_k": -1.0}, {"strict": "yes"},
                                {"supply": 5}, {"namespace": ""}, {"reference_mode": ""}])  # fmt: skip
def test_settings_are_refused_unless_canonical(kw):
    with pytest.raises(ValueError):
        F.FitSettings(**kw)


def test_settings_equal_in_value_are_one_set():
    a, b = F.FitSettings(window_ppm=20, raw_ppm=30, min_anchors=50, prior_k=100), F.FitSettings()
    assert json.dumps(a.as_dict(), sort_keys=True) == json.dumps(b.as_dict(), sort_keys=True)


def test_ids_must_be_integers_and_pairs_not_empty(tmp_path):
    ions, pairs, runs = _gem_rows(260)
    src = _stamped(tmp_path, ions, "a")
    as_float = runs.set_column(0, "acquisition_id", runs.column("acquisition_id").cast(pa.float64()))
    with pytest.raises(ValueError, match="integer"):
        F.fit_ladder(src, pairs, as_float, settings=PURITY, work_dir=tmp_path / "w1")
    as_float = pairs.set_column(0, "acquisition_id", pairs.column("acquisition_id").cast(pa.float64()))
    with pytest.raises(ValueError, match="integer"):
        F.fit_ladder(src, as_float, runs, settings=PURITY, work_dir=tmp_path / "w2")
    with pytest.raises(ValueError, match="pairs table is empty"):
        F.fit_ladder(src, pairs.slice(0, 0), runs, settings=PURITY, work_dir=tmp_path / "w3")


def test_the_pilot_refuses_masks_that_are_not_flags_and_folds_it_cannot_train():
    from pathlib import Path

    from constellation.massspec.search.ladder.fit_pilot import fit_pilot

    data = Path(__file__).parent / "data" / "ladder_pilot_fit"
    pairs, ions = pq.read_table(data / "pairs.parquet"), pq.read_table(data / "ions.parquet")
    label = np.asarray(pairs.column("label").to_pylist())
    train = (label == "in_pool") & (pairs.column("s").to_numpy() >= 4)
    ctl = label == "control"
    nan = train.astype(float)
    nan[np.flatnonzero(~train)[0]] = np.nan  # np.asarray(nan, bool) had made it a training pair
    with pytest.raises(ValueError, match="boolean"):
        fit_pilot(pairs, ions, train=nan, control=ctl, min_train_pairs=100)
    fold = pairs.column("fold").to_numpy().copy()
    fold[fold == 1] = 2  # check_fold admits 2; the pilot trained on fold 0 only and said nothing
    p2 = pairs.set_column(pairs.schema.get_field_index("fold"), "fold", pa.array(fold, pairs.schema.field("fold").type))
    with pytest.raises(ValueError, match="0 or 1"):
        fit_pilot(p2, ions, train=train, control=ctl, min_train_pairs=100)


def test_p0_refuses_null_counts_and_numeric_masks():
    ev = pa.table({"n_tight": pa.array([1, None, 2], pa.int32()), "n_in_range": pa.array([900, 900, 900], pa.int32()),
                   "header_match": pa.array([0, 0, 0], pa.int8())})  # fmt: skip
    with pytest.raises(ValueError, match="nulls"):
        F.ladder_p0(ev, min_channels=1)
    ev = ev.set_column(0, "n_tight", pa.array([1, 3, 2], pa.int32()))
    with pytest.raises(ValueError, match="boolean"):
        F.ladder_p0(ev, np.array([1.0, np.nan, 0.0]), min_channels=1)
    assert F.ladder_p0(ev, np.array([True, False, True]), min_channels=1) == (3 / 1800, "null")


def test_one_cell_rows_and_the_no_pairs_error_name_what_is_wrong(tmp_path):
    """L7: the error an empty training set gives says so."""
    null = [("null", 0.0, 0.55), ("null", None, None)]
    ions, pairs, runs = _one_cell_runs([[("train", 1.0, 0.55)] * 50 + null, [], [("train", 2.0, 0.55)] * 50 + null])
    with pytest.raises(ValueError, match="pairs table is empty"):
        _fit_ladder_dir(tmp_path, ions, pairs.slice(0, 0), runs, F.FitSettings(min_train_pairs=1, min_null_cells=1),
                        "a")  # fmt: skip


def test_a_logit_near_zero_converges_on_its_absolute_change():
    """S5: a logit of 0.002 moved by the hierarchy's solve precision (1e-9)
    is a fit at its fixed point, not a change of 5e-7; σ's change is
    relative."""
    n_g = 6
    old = F._Theta(a=np.full((1, 360), 2e-3), beta=np.full((1, n_g), -1e-3), sigma=np.full((1, 11), 3.0),
                   f_real=np.full((1, 10), 0.1))  # fmt: skip
    new = old.copy()
    new.a += 1e-9
    new.beta -= 1e-9
    change = F._change(old, new, 0, n_g)
    assert change == pytest.approx(1e-9, rel=1e-6) and change < F.MIN_TOLERANCE
    new.sigma *= 1 + 2e-7
    assert F._change(old, new, 0, n_g) == pytest.approx(2e-7, rel=1e-6)
