"""The production ladder fit (``search.ladder.fit``, ladder-evidence §3.8)."""

from __future__ import annotations

from functools import partial

import numpy as np
import pyarrow as pa
import pyarrow.compute  # noqa: F401
import pyarrow.parquet as pq
import pytest

from constellation.massspec.search.ladder import fit as F
from constellation.massspec.search.ladder.fit_pilot import _fit_pi
from constellation.massspec.search.ladder.model import N_SHIFTS, SHADOW_PPM, intensity_bins
from constellation.massspec.search.ladder.parameters import ParameterSet

# The synthetic rows carry no ladder stamp: every fit of them says so.
_fit_ladder = partial(F.fit_ladder, unverified=True)
_fit_offsets = partial(F.fit_offsets, unverified=True)

MODE = "FTMS/HCD/28"
R, W, SIGMA = 30.0, 20.0, 3.0


def _groups():
    """Two group names in each fold."""
    out = {0: [], 1: []}
    i = 0
    while min(len(v) for v in out.values()) < 2:
        g = f"pool{i}"
        f = F.fold_of(g)
        if len(out[f]) < 2:
            out[f].append(g)
        i += 1
    return out[0] + out[1]


OFFSETS = (3.0, -2.0, 5.0, 0.5)


def _synthetic(seed=0, n_train=300, n_null=300, n_cells=24, pi=0.6, kappa=1.0, offsets=OFFSETS, prefix="run",
               spec=None, acq0=100, exposure=(20, 41)):  # fmt: skip
    """Rows of planted runs; ``spec`` gives each run its (mode, training
    pairs, null pairs) blocks (default: one block of MODE). Each cell's scan
    acquired n of the 40 shadow positions, n drawn from ``exposure`` (a
    range, or one value), and its background is planted at production's
    rate (h + ½)/(n + 1) (D26)."""
    rng = np.random.default_rng(seed)
    rng_n = np.random.default_rng(seed + 10_000)
    rows = {k: [] for k in ("acquisition_id", "query", "target_id", "scan", "mode", "channel", "ion_class", "g_bin",
                            "point_index", "error_raw", "intensity", "percentile", "chance_count",
                            "shadow_exposed", "shadow_exposed_hits")}  # fmt: skip
    pairs = {"acquisition_id": [], "query": [], "scan": [], "target_id": [], "role": []}
    groups = _groups()
    blocks = [((MODE, n_train, n_null),)] * len(offsets) if spec is None else spec
    todo = []
    for r, mu in enumerate(offsets):
        for b, (mode, nt, nn) in enumerate(blocks[r]):
            todo += [(r, mu, mode, nt, b * 100000 + p, p < nt) for p in range(nt + nn)]
    for r, mu, mode, n_train, p, is_train in todo:
        acq = acq0 + r
        role = "train" if is_train else "null"
        q, scan = p, 1000 + p
        pairs["acquisition_id"].append(acq)
        pairs["query"].append(q)
        pairs["scan"].append(scan)
        pairs["target_id"].append(q)
        pairs["role"].append(role)
        gb = int(rng.integers(0, 6))
        point = 0
        for c in range(n_cells):
            cls = c % 6
            h = int(rng.integers(0, 12))
            n_exp = int(exposure) if np.isscalar(exposure) else int(rng_n.integers(*exposure))
            h = min(h, n_exp)
            rate = -np.log1p(-(h + 0.5) / (n_exp + 1)) * W / SHADOW_PPM
            n_bg = rng.poisson(kappa * rate * R / W)
            cands = [
                (rng.uniform(-R, R), 10 ** rng.uniform(3, 6), rng.uniform(0, 1))
                for _ in range(n_bg)
            ]
            if role == "train" and rng.uniform() < pi:
                while True:
                    x = mu + rng.normal(0, SIGMA)
                    if abs(x) <= R:
                        break
                cands.append((x, 10 ** rng.uniform(4, 7), rng.beta(5, 1)))
            if not cands:
                cands = [(None, None, None)]
            for x, inten, pct in cands:
                rows["acquisition_id"].append(acq)
                rows["query"].append(q)
                rows["target_id"].append(q)
                rows["scan"].append(scan)
                rows["mode"].append(mode)
                rows["channel"].append(c)
                rows["ion_class"].append(cls)
                rows["g_bin"].append(gb)
                rows["point_index"].append(None if x is None else point)
                point += x is not None
                rows["error_raw"].append(x)
                rows["intensity"].append(inten)
                rows["percentile"].append(pct)
                rows["chance_count"].append(h)
                rows["shadow_exposed"].append(n_exp)
                rows["shadow_exposed_hits"].append(h)
    ions = pa.table({
        "acquisition_id": pa.array(rows["acquisition_id"], pa.int64()),
        "query": pa.array(rows["query"], pa.int64()),
        "target_id": pa.array(rows["target_id"], pa.int64()),
        "scan": pa.array(rows["scan"], pa.int64()),
        "mode": pa.array(rows["mode"], pa.string()),
        "channel": pa.array(rows["channel"], pa.int32()),
        "ion_class": pa.array(rows["ion_class"], pa.int16()),
        "g_bin": pa.array(rows["g_bin"], pa.int8()),
        "point_index": pa.array(rows["point_index"], pa.int32()),
        "error_raw": pa.array(rows["error_raw"], pa.float64()),
        "intensity": pa.array(rows["intensity"], pa.float64()),
        "percentile": pa.array(rows["percentile"], pa.float64()),
        "chance_count": pa.array(rows["chance_count"], pa.int16()),
        "shadow_exposed": pa.array(rows["shadow_exposed"], pa.int16()),
        "shadow_exposed_hits": pa.array(rows["shadow_exposed_hits"], pa.int16()),
    })  # fmt: skip
    runs = pa.table({
        "acquisition_id": pa.array([acq0 + r for r in range(len(offsets))], pa.int64()),
        "group": groups[: len(offsets)],
        "source": [f"{prefix}{r}" for r in range(len(offsets))],
        "analyzer": ["FTMS"] * len(offsets),
    })  # fmt: skip
    return ions, pa.table(pairs), runs


SETTINGS = F.FitSettings(min_train_pairs=100, min_null_cells=1000, min_kappa_cells=500, min_anchors=20, max_iter=80,
                         tolerance=1e-5)  # fmt: skip


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    ions, pairs, runs = _synthetic()
    d = tmp_path_factory.mktemp("ions")
    pq.write_table(ions, d / "part-0.parquet")
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _fit_ladder(d, pairs, runs, settings=SETTINGS, work_dir=d / "work")
    # The only calibration warnings are σ pins (F28) of bins below the
    # planted ions' intensities (10^4..10^7), which hold chance alone.
    floor = int(intensity_bins(np.array([1.0001e4]))[0])  # the first bin with real ions
    assert all("σ of intensity bin" in str(w.message) for w in caught if "calibration" in str(w.message))
    for prm in fit.parameters.params.values():
        assert set(prm.extra["calibration"]["sigma_pinned"]) <= set(range(floor))
    return ions, pairs, runs, d, fit


def test_fold_of_is_a_content_hash():
    assert F.fold_of("HLA2_99") == F.fold_of("HLA2_99")
    folds = {F.fold_of(f"pool{i}") for i in range(20)}
    assert folds == {0, 1}
    assert F.fold_of("a", "pool") != F.fold_of("a", "other") or F.fold_of(
        "b", "pool"
    ) != F.fold_of("b", "other")
    with pytest.raises(ValueError):
        F.fold_of("")


def test_weighted_pi_equals_the_pilots_on_expanded_channels():
    """π's hierarchy on per (class, supply bin) counts is the pilot's on
    the channels those counts stand for."""
    rng = np.random.default_rng(3)
    cls_t = rng.integers(0, 360, 4000)
    gb_t = rng.integers(0, 6, 4000)
    hit = rng.uniform(size=4000) < 0.5
    r_ion = rng.uniform(size=hit.sum())
    a_ref, b_ref = _fit_pi(r_ion, cls_t[hit], gb_t[hit], cls_t, gb_t, 100.0)
    r_cg = np.zeros((360, 6))
    n_cg = np.zeros((360, 6))
    np.add.at(r_cg, (cls_t[hit], gb_t[hit]), r_ion)
    np.add.at(n_cg, (cls_t, gb_t), 1.0)
    a, b = F._pi_from_counts(r_cg, n_cg, 6, 100.0)
    np.testing.assert_allclose(b, b_ref, rtol=0, atol=1e-9)
    np.testing.assert_allclose(a, a_ref, rtol=0, atol=1e-9)


def test_recovers_planted_offsets_and_width(synthetic):
    _, _, _, _, fit = synthetic
    ps = fit.parameters
    for r, mu in enumerate(OFFSETS):
        assert ps.offset(f"run{r}", "FTMS") == pytest.approx(mu, abs=0.3)
    for fold in (0, 1):
        _, p = ps.resolve(MODE, fold)
        assert p.objective == "production" and p.mu == 0.0
        # Every bin with real ions: σ about 3 ppm.
        cal_sigma = np.asarray(p.extra["calibration"]["sigma"])
        assert np.median(p.sigma) == pytest.approx(SIGMA, rel=0.15)
        assert np.median(cal_sigma) == pytest.approx(SIGMA, rel=0.15)
        # f_R rises toward the top percentiles (beta(5, 1)); f_N is flat.
        assert p.f_real[-1] > 3 * p.f_real[0]
        assert p.f_null.max() / p.f_null.min() < 1.6
        # κ about 1 on the classes that carry their own.
        assert np.median(p.kappa[:6]) == pytest.approx(1.0, rel=0.25)
        # π's class logits: about logit(0.6) where trained.
        pi = 1 / (1 + np.exp(-(p.a[:6, None] + p.beta[None, :])))
        assert np.median(pi) == pytest.approx(0.6, abs=0.1)


def _objectives(trace, stage, group):
    pc = pa.compute
    t = trace.filter(pc.and_(pc.and_(pc.equal(trace.column("stage"), stage), pc.equal(trace.column("group"), group)),
                             pc.equal(trace.column("parameter"), "objective")))  # fmt: skip
    return np.asarray(t.sort_by("iteration").column("objective").to_pylist())


def test_calibration_and_selected_objectives_never_fall(synthetic):
    """Calibration is exact ECM per training fold, so its objective never
    falls. The selected model takes the hierarchy's π (§3.9 F27), which
    maximizes no objective: its objective is traced, not required to rise,
    and each fit records the estimator and its distance from the fixed
    point."""
    trace = synthetic[4].trace
    for k in (0, 1):
        obj = _objectives(trace, "calibration", f"trained on fold {k}")
        assert obj.size > 3
        assert np.all(np.diff(obj) >= -1e-9 * np.abs(obj[:-1]))
        sel = _objectives(trace, "selected", f"{MODE}|trained on fold {k}")
        assert sel.size > 3 and np.all(np.isfinite(sel))
    for p in synthetic[4].parameters.params.values():
        assert p.extra["pi_estimator"] == "hierarchy" and p.extra["converged"]
        assert 0 <= p.extra["pi_fixed_point_gap"] < 1e-3


def test_parameters_score_the_other_fold_and_round_trip(synthetic, tmp_path):
    ps = synthetic[4].parameters
    assert {k[1] for k in ps.params} == {0, 1}
    for (_, fold), p in ps.params.items():
        assert p.extra["trained_on_fold"] == 1 - fold
    assert ps.meta["fit"] == "production"
    path = tmp_path / "p.parquet"
    ps.save(path)
    assert ParameterSet.load(path).key() == ps.key()


def test_row_order_does_not_change_the_fit(synthetic, tmp_path):
    ions, pairs, runs, _, fit = synthetic
    perm = np.random.default_rng(1).permutation(ions.num_rows)
    pq.write_table(ions.take(pa.array(perm)), tmp_path / "part-0.parquet")
    again = _fit_ladder(tmp_path / "part-0.parquet", pairs.take(pa.array(np.arange(pairs.num_rows)[::-1])), runs,
                         settings=SETTINGS, work_dir=tmp_path / "work")  # fmt: skip
    assert again.parameters.key() == fit.parameters.key()


def test_any_partition_of_the_rows_gives_the_same_fit(synthetic, tmp_path):
    """Rows interleaved across files (a pair split between them), the files
    in reverse order, and the runs table permuted: the same parameter key,
    bit for bit (Codex H8: the sums ran in file order)."""
    ions, pairs, runs, _, fit = synthetic
    q = ions.column("query").to_numpy()
    ch = ions.column("channel").to_numpy()
    files = []
    for i in range(4):
        files.append(tmp_path / f"part-{i}.parquet")
        pq.write_table(ions.filter(pa.array((q + ch) % 4 == i)), files[-1])
    for order in (files, files[::-1]):
        again = _fit_ladder(order, pairs, runs.take(pa.array([2, 0, 3, 1])), settings=SETTINGS,
                             work_dir=tmp_path / "work")  # fmt: skip
        assert again.parameters.key() == fit.parameters.key()


def test_refusals(synthetic, tmp_path):
    ions, pairs, runs, d, _ = synthetic
    one_fold = runs.set_column(
        1, "group", pa.array([runs.column("group")[0].as_py()] * runs.num_rows)
    )
    with pytest.raises(ValueError, match="one fold"):
        _fit_ladder(
            d / "part-0.parquet",
            pairs,
            one_fold,
            settings=SETTINGS,
            work_dir=tmp_path / "w1",
        )
    both = pa.concat_tables(
        [pairs, pairs.slice(0, 1).set_column(pairs.schema.get_field_index("role"), "role", pa.array(["null"]))]
    )
    with pytest.raises(ValueError, match="both a training and a null"):
        _fit_ladder(
            d / "part-0.parquet",
            both,
            runs,
            settings=SETTINGS,
            work_dir=tmp_path / "w2",
        )
    with pytest.raises(ValueError, match="given twice"):
        _fit_ladder([d / "part-0.parquet", d / "part-0.parquet"], pairs, runs, settings=SETTINGS,
                     work_dir=tmp_path / "w3")  # fmt: skip
    nulls = ions.set_column(ions.schema.get_field_index("shadow_exposed"), "shadow_exposed",
                            pa.nulls(ions.num_rows, pa.int16()))  # fmt: skip
    pq.write_table(nulls, tmp_path / "n.parquet")
    with pytest.raises(ValueError, match="shadow exposure"):
        _fit_ladder(
            tmp_path / "n.parquet",
            pairs,
            runs,
            settings=SETTINGS,
            work_dir=tmp_path / "w4",
        )
    with pytest.raises(ValueError, match="R − W|exceed"):
        _fit_ladder(d / "part-0.parquet", pairs, runs, settings=F.FitSettings(raw_ppm=20.0),
                     work_dir=tmp_path / "w5")  # fmt: skip


def test_no_mode_with_enough_training_pairs_is_refused(synthetic, tmp_path):
    _, pairs, runs, d, _ = synthetic
    s = F.FitSettings(**{**SETTINGS.as_dict(), "min_train_pairs": 10**6})
    with pytest.raises(ValueError, match="nothing can score fold"):
        _fit_ladder(d / "part-0.parquet", pairs, runs, settings=s, work_dir=tmp_path / "w")


def test_a_weak_run_keeps_no_offset(synthetic, tmp_path):
    ions, pairs, runs, d, _ = synthetic
    acq = pairs.column("acquisition_id").to_numpy()
    role = np.asarray(pairs.column("role").to_pylist())
    # Run 3 keeps one training pair: too few anchors.
    q = pairs.column("query").to_numpy()
    keep = ~((acq == 103) & (role == "train") & (q > 0))
    fit = _fit_ladder(d / "part-0.parquet", pairs.filter(pa.array(keep)), runs, settings=SETTINGS,
                       work_dir=tmp_path / "w")  # fmt: skip
    assert fit.weak_runs == ("run3",)
    assert fit.parameters.offset("run3", "FTMS") is None
    assert fit.parameters.offset("run0", "FTMS") == pytest.approx(OFFSETS[0], abs=0.3)


def test_an_offset_past_r_minus_w_is_refused(tmp_path):
    ions, pairs, runs = _synthetic(n_train=120, n_null=120, offsets=(12.0, 0.0, 1.0, -1.0))
    pq.write_table(ions, tmp_path / "part-0.parquet")
    with pytest.raises(ValueError, match="R − W"):
        _fit_ladder(tmp_path / "part-0.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")


def test_an_offset_far_from_zero_is_found(tmp_path):
    """A start at the mode of the raw errors: an 8 ppm offset is found."""
    ions, pairs, runs = _synthetic(n_train=150, n_null=150, offsets=(8.0, -7.0, 0.0, 2.0))
    pq.write_table(ions, tmp_path / "part-0.parquet")
    fit = _fit_ladder(tmp_path / "part-0.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")
    assert fit.parameters.offset("run0", "FTMS") == pytest.approx(8.0, abs=0.4)
    assert fit.parameters.offset("run1", "FTMS") == pytest.approx(-7.0, abs=0.4)


def test_offsets_of_runs_the_fit_did_not_see(synthetic, tmp_path):
    fit = synthetic[4]
    new = (-4.0, 6.0, 1.5, -0.5)
    ions, pairs, runs = _synthetic(seed=5, n_train=150, n_null=0, offsets=new, prefix="new", acq0=200)
    pq.write_table(ions, tmp_path / "part-0.parquet")
    ps, weak = _fit_offsets(tmp_path / "part-0.parquet", pairs, runs, fit.parameters, settings=SETTINGS,
                             work_dir=tmp_path / "w")  # fmt: skip
    assert weak == ()
    for r, mu in enumerate(new):
        assert ps.offset(f"new{r}", "FTMS") == pytest.approx(mu, abs=0.3)
    # The fit's own runs keep theirs.
    assert ps.offset("run0", "FTMS") == fit.parameters.offset("run0", "FTMS")
    assert ps.key() != fit.parameters.key()


def test_p0_from_null_then_off_target_then_pooled():
    ev = pa.table({"n_tight": [3, 1, 0, 2], "n_in_range": [600, 500, 400, 300],
                   "header_match": pa.array([1, 0, 0, None], pa.int8())})  # fmt: skip
    assert F.ladder_p0(ev, np.array([True, True, False, False]), min_channels=800) == (pytest.approx(4 / 1100), "null")
    assert F.ladder_p0(ev, np.array([False, False, False, True]), min_channels=800) == (pytest.approx(1 / 900), "off-target")
    assert F.ladder_p0(ev, None, min_channels=10**6, pooled=0.01) == (0.01, "pooled")
    with pytest.raises(ValueError, match="pooled"):
        F.ladder_p0(ev, None, min_channels=10**6)


# ── Codex's review of PR B (2026-12-25): a test for each finding ────────

MODE2 = "FTMS/HCD/35"


def _fit(tmp_path, ions, pairs, runs, settings=SETTINGS, name="w"):
    path = tmp_path / f"{name}.parquet"
    pq.write_table(ions, path)
    return _fit_ladder(path, pairs, runs, settings=settings, work_dir=tmp_path / f"{name}-work")


def _set(table, name, values):
    return table.set_column(table.schema.get_field_index(name), name, pa.array(values, table.schema.field(name).type))


def test_a_held_out_offset_does_not_depend_on_other_runs_of_its_fold(synthetic, tmp_path):
    """H1: run 1, in run 0's fold, changed: run 0's held-out offset and the
    parameters that score its fold are the same, bit for bit (the held-out
    solve had started from the joint calibration, which run 1 moves)."""
    ions, pairs, runs, _, fit = synthetic
    f0 = F.fold_of(runs.column("group")[0].as_py())
    assert F.fold_of(runs.column("group")[1].as_py()) == f0
    acq = ions.column("acquisition_id").to_numpy()
    pct = ions.column("percentile").to_numpy(zero_copy_only=False)
    x = ions.column("error_raw").to_numpy(zero_copy_only=False)
    other = acq == 101
    changed = _set(_set(ions, "percentile", np.where(other, 1 - pct, pct)), "error_raw", np.where(other, x * 0.5, x))
    again = _fit(tmp_path, changed, pairs, runs)
    assert again.parameters.offset("run1", "FTMS") != fit.parameters.offset("run1", "FTMS")
    assert again.parameters.offset("run0", "FTMS") == fit.parameters.offset("run0", "FTMS")
    for name in ("a", "beta", "kappa", "sigma", "f_real", "f_null", "lam"):
        np.testing.assert_array_equal(getattr(again.parameters.params[(MODE, f0)], name),
                                      getattr(fit.parameters.params[(MODE, f0)], name))  # fmt: skip


def _independent_objective(ions, pairs, fit, mode, trained, settings):
    """A fit's training cells' selected-channel likelihood at the returned
    parameters, through the scorer's ``ion_llr`` plus the null likelihood
    and the f_R prior: the objective its trace must end at."""
    from constellation.massspec.search.ladder.model import N_SHIFTS as _NS
    from constellation.massspec.search.ladder.model import PCT_EDGES, chance_rate, ion_llr, percentile_bins

    ps = fit.parameters
    p = ps.params[(mode, 1 - trained)]
    runs_meta = ps.meta["runs"]
    mu = {int(a): (0.0 if v["calibration_weight"] < settings.min_anchors else v["calibration_mu"])
          for a, v in runs_meta.items() if ps.meta["folds"][a] == trained}  # fmt: skip
    t = ions.join(pairs, keys=["acquisition_id", "query", "scan"], join_type="inner")
    t = t.filter(pa.compute.and_(pa.compute.equal(t.column("role"), "train"), pa.compute.equal(t.column("mode"), mode)))
    acq = t.column("acquisition_id").to_numpy()
    keep = np.isin(acq, list(mu))
    t = t.filter(pa.array(keep))
    acq = t.column("acquisition_id").to_numpy()
    x = t.column("error_raw").to_numpy(zero_copy_only=False)
    e = np.where(np.isnan(x), np.inf, x - np.array([mu[int(a)] for a in acq]))
    key = [t.column(c).to_numpy() for c in ("acquisition_id", "query", "scan", "channel")]
    order = np.lexsort((np.abs(e), *key[::-1]))
    k = [a[order] for a in key]
    first = np.r_[True, np.any([a[1:] != a[:-1] for a in k], axis=0)]
    pick = order[first]
    W = p.window_ppm
    e = e[pick]
    matched = np.abs(e) <= W
    cls = t.column("ion_class").to_numpy()[pick].astype(np.int64)
    gb = t.column("g_bin").to_numpy()[pick].astype(np.int64)
    h = t.column("shadow_exposed_hits").to_numpy()[pick].astype(np.int64)
    n = t.column("shadow_exposed").to_numpy()[pick].astype(np.int64)
    inten = t.column("intensity").to_numpy(zero_copy_only=False)[pick]
    pct = t.column("percentile").to_numpy(zero_copy_only=False)[pick]
    llr = ion_llr(p, cls=cls, g_bin=gb, matched=matched, error=np.where(matched, e, 0.0),
                  intensity=np.where(matched, inten, 1.0), percentile=np.where(matched, pct, 0.5), chance_count=h,
                  exposed=n)  # fmt: skip
    assert h.max() <= n.max() <= _NS
    q = np.clip(1 - np.exp(-p.kappa[cls] * chance_rate(h, W, n)), 1e-4, 0.98)
    pb = percentile_bins(np.where(matched, pct, 0.5))
    null = np.where(matched, np.log(q / (2 * W) * p.f_null[pb]), np.log1p(-q))
    return float(llr.sum() + null.sum() + np.sum(np.log(p.f_real * np.diff(PCT_EDGES))))


def _final(trace, stage, group):
    return _objectives(trace, stage, group)[-1]


def test_a_borrowed_chance_model_is_the_one_the_em_fitted_with(tmp_path):
    """H2 and M5: MODE2 has too few null cells and takes MODE's κ and f_N;
    the trace's last objective, for MODE and for MODE2, is the training
    cells' likelihood at the returned parameters, rebuilt through the
    scorer's own ``ion_llr``."""
    spec = [((MODE, 150, 150), (MODE2, 150, 3))] * 4
    ions, pairs, runs = _synthetic(seed=2, spec=spec)
    s = F.FitSettings(**{**SETTINGS.as_dict(), "reference_mode": MODE})
    fit = _fit(tmp_path, ions, pairs, runs, settings=s)
    for k in (0, 1):
        p2 = fit.parameters.params[(MODE2, k)]
        assert p2.extra["chance_from"] == MODE and p2.extra["fitted_as"] == MODE2
        np.testing.assert_array_equal(p2.kappa, fit.parameters.params[(MODE, k)].kappa)
        for mode in (MODE, MODE2):
            got = _final(fit.trace, "selected", f"{mode}|trained on fold {1 - k}")
            want = _independent_objective(ions, pairs, fit, mode, 1 - k, s)
            assert got == pytest.approx(want, rel=1e-9)


def test_a_mode_short_of_pairs_in_one_fold_takes_the_references_there(tmp_path):
    """H3: MODE2 has enough training pairs in fold 0 only: it scores fold 1
    with its own parameters and fold 0 with MODE's (an entry of its own),
    and an offset solved by ``fit_offsets`` on the same rows is the fit's."""
    groups = _groups()
    spec = [((MODE, 150, 150), (MODE2, 80, 0))] * 2 + [((MODE, 150, 150), (MODE2, 3, 0))] * 2
    ions, pairs, runs = _synthetic(seed=3, spec=spec)
    assert [F.fold_of(g) for g in groups] == [0, 0, 1, 1]
    s = F.FitSettings(**{**SETTINGS.as_dict(), "reference_mode": MODE})
    fit = _fit(tmp_path, ions, pairs, runs, settings=s)
    ps = fit.parameters
    to, p0 = ps.resolve(MODE2, 0)
    assert to == MODE2 and p0.extra["fitted_as"] == MODE
    np.testing.assert_array_equal(p0.a, ps.params[(MODE, 0)].a)
    assert ps.resolve(MODE2, 1)[1].extra["fitted_as"] == MODE2
    again, weak = _fit_offsets(tmp_path / "w.parquet", pairs, runs, ps, settings=s, work_dir=tmp_path / "o")
    assert weak == tuple(fit.weak_runs)
    for r in range(4):
        assert again.offset(f"run{r}", "FTMS") == ps.offset(f"run{r}", "FTMS")


def _lone_point_rows(acq, n, *, x=5.0, scan=12, q0=500000, pct=None, empty=0):
    """``n`` training pairs of one cell each, every one holding point 0 of
    ``scan`` (or, with ``pct``, its own scan and point) at error ``x``; and
    ``empty`` pairs of one empty cell."""
    rows, pairs = [], []
    for i in range(n + empty):
        q = q0 + i
        sc = scan if pct is None else 900000 + i
        has = i < n
        rows.append({"acquisition_id": acq, "query": q, "target_id": q, "scan": sc, "mode": MODE, "channel": 0, "ion_class": 0,
                     "g_bin": 0, "point_index": 0 if has else None, "error_raw": x if has else None,
                     "intensity": 1e5 if has else None,
                     "percentile": (0.5 if pct is None else pct[i % len(pct)]) if has else None,
                     "chance_count": 3, "shadow_exposed": 40, "shadow_exposed_hits": 3})  # fmt: skip
        pairs.append({"acquisition_id": acq, "query": q, "scan": sc, "target_id": q, "role": "train"})
    return rows, pairs


def _with(ions, pairs, rows, more):
    return (pa.concat_tables([ions, pa.Table.from_pylist(rows, schema=ions.schema)]),
            pa.concat_tables([pairs, pa.Table.from_pylist(more, schema=pairs.schema)]))  # fmt: skip


def test_one_point_claimed_by_many_queries_is_no_anchor(tmp_path):
    """H5: run 0's only training cells are 100 queries' claims on one point
    of one scan, split over two files: no anchor, so the run is weak."""
    spec = [((MODE, 0, 150),)] + [((MODE, 150, 150),)] * 3
    ions, pairs, runs = _synthetic(seed=4, spec=spec)
    rows, more = _lone_point_rows(100, 100)
    ions, pairs = _with(ions, pairs, rows, more)
    q = ions.column("query").to_numpy()
    pq.write_table(ions.filter(pa.array(q % 2 == 0)), tmp_path / "a.parquet")
    pq.write_table(ions.filter(pa.array(q % 2 == 1)), tmp_path / "b.parquet")
    s = F.FitSettings(**{**SETTINGS.as_dict(), "min_anchors": 50})
    fit = _fit_ladder([tmp_path / "a.parquet", tmp_path / "b.parquet"], pairs, runs, settings=s,
                       work_dir=tmp_path / "w")  # fmt: skip
    assert "run0" in fit.weak_runs and fit.parameters.offset("run0", "FTMS") is None
    assert fit.parameters.meta["runs"]["100"]["anchors"] == 0


def _one_cell_runs(data):
    """Runs of one-cell pairs (Codex's probes): per run, rows of (role, x,
    percentile); x None for an empty cell."""
    groups = _groups()
    ions, pairs, runs = [], [], []
    for r, rows in enumerate(data):
        runs.append({"acquisition_id": r, "group": groups[r], "source": f"r{r}", "analyzer": "FTMS"})
        for i, (role, x, pct) in enumerate(rows):
            pairs.append({"acquisition_id": r, "query": i, "scan": i, "target_id": i, "role": role})
            ions.append({"acquisition_id": r, "query": i, "target_id": i, "scan": i, "mode": MODE, "channel": 0, "ion_class": 0,
                         "g_bin": 0, "point_index": None if x is None else 0, "error_raw": x,
                         "intensity": None if x is None else 1e4, "percentile": pct, "chance_count": 4,
                         "shadow_exposed": 40, "shadow_exposed_hits": 4})  # fmt: skip
    schema = _synthetic(n_train=1, n_null=0, n_cells=1, offsets=(0.0,))[0].schema
    return pa.Table.from_pylist(ions, schema=schema), pa.Table.from_pylist(pairs), pa.Table.from_pylist(runs)


def test_a_weak_run_does_not_break_the_calibrations_ascent(tmp_path):
    """H4 (Codex's case): each fold's only training cells are one run's 40
    candidates at +9.5 ppm across the percentile bins and 460 empty cells.
    The run ends weak, and the calibration objective never falls (a run
    made weak mid-fit had its μ set to 0, which is no M-step)."""
    weak = [("train", 9.5, (i % 10 + 0.5) / 10) for i in range(40)] + [("train", None, None)] * 460
    weak += [("null", 1.0, 0.5), ("null", None, None)]
    ions, pairs, runs = _one_cell_runs([weak, [], weak])
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, min_kappa_cells=1)
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = _fit(tmp_path, ions, pairs, runs, settings=s)
    assert not [w for w in caught if "fell" in str(w.message)]
    assert set(fit.weak_runs) == {"r0", "r2"}
    for k in (0, 1):
        obj = _objectives(fit.trace, "calibration", f"trained on fold {k}")
        assert obj.size > 1 and np.all(np.diff(obj) >= -1e-9 * np.abs(obj[:-1]))


def test_unsupported_supply_bins_and_classes_get_pooled_pi():
    """H6: with one class and one supply bin trained, an unseen bin and an
    unsupported coarse class get the pooled rate, not the bracket's 0.98
    (parity keeps the prototype's)."""
    r_cg = np.zeros((360, 6))
    n_cg = np.zeros((360, 6))
    n_cg[0, 0], r_cg[0, 0] = 1000.0, 100.0
    a, b, pinned = F._pi_from_counts(r_cg, n_cg, 6, 100.0, production=True)
    pi = 1 / (1 + np.exp(-(a[:, None] + b[None, :])))
    assert pi[0, 0] == pytest.approx(0.1, abs=0.01)
    assert pi[0, 3] == pytest.approx(pi[0, 0], abs=1e-9)
    assert pi[7, 0] == pytest.approx(0.1, abs=0.02)  # coarse class 1: no channels
    assert pinned == 0
    a0, b0 = F._pi_from_counts(r_cg, n_cg, 6, 100.0)
    assert 1 / (1 + np.exp(-(a0[0] + b0[3]))) > 0.97


def test_a_fold_without_training_or_chance_support_is_refused(synthetic, tmp_path):
    """H9: fold 1's runs with no training pairs, or no null pairs (no
    reference to borrow from): nothing can score fold 0."""
    ions, pairs, runs, _, _ = synthetic
    acq = pairs.column("acquisition_id").to_numpy()
    role = np.asarray(pairs.column("role").to_pylist())
    fold1 = np.isin(acq, [102, 103])
    for drop in ("train", "null"):
        with pytest.raises(ValueError, match="nothing can score fold 0"):
            _fit(tmp_path, ions, pairs.filter(pa.array(~(fold1 & (role == drop)))), runs, name=drop)


def test_narrow_raw_windows_and_bad_settings():
    """M1: R − W of 1 and 3 ppm (shorter than the smoothing kernel) start at
    the data's mode; impossible settings are refused when made."""
    for R_, W_ in ((21.0, 20.0), (23.0, 20.0), (20.1, 20.0)):
        s = F.FitSettings(raw_ppm=R_, window_ppm=W_)
        x = np.full(100, 0.4 * (R_ - W_))
        assert abs(F._offset_start(x, s) - x[0]) <= 0.25
    for bad in ({"max_iter": 0}, {"tolerance": 0.0}, {"window_ppm": float("nan")}, {"supply": "x"},
                {"min_anchors": 0}):  # fmt: skip
        with pytest.raises(ValueError):
            F.FitSettings(**bad)


def test_run_identity_and_fold_assignments_are_checked(synthetic, tmp_path):
    """M2: two acquisitions under one (source, analyzer), a null source, and
    for ``fit_offsets`` a run moved to another group or another namespace."""
    ions, pairs, runs, d, fit = synthetic
    with pytest.raises(ValueError, match="same run"):
        _fit_ladder(d / "part-0.parquet", pairs, _set(runs, "source", ["run0", "run0", "run2", "run3"]),
                     settings=SETTINGS, work_dir=tmp_path / "a")  # fmt: skip
    with pytest.raises(ValueError, match="nulls"):
        _fit_ladder(d / "part-0.parquet", pairs, _set(runs, "source", ["run0", None, "run2", "run3"]),
                     settings=SETTINGS, work_dir=tmp_path / "b")  # fmt: skip
    g = runs.column("group").to_pylist()
    with pytest.raises(ValueError, match="was fitted in group"):
        _fit_offsets(d / "part-0.parquet", pairs, _set(runs, "group", [g[2], g[1], g[0], g[3]]), fit.parameters,
                      settings=SETTINGS, work_dir=tmp_path / "c")  # fmt: skip
    other = F.FitSettings(**{**SETTINGS.as_dict(), "namespace": "batch"})
    with pytest.raises(ValueError, match="namespace"):
        _fit_offsets(d / "part-0.parquet", pairs, runs, fit.parameters, settings=other, work_dir=tmp_path / "d")


def test_rows_outside_the_membership_and_null_only_modes_are_ignored(synthetic, tmp_path):
    """M3: rows of no pair (even with no mode) change nothing; a null-only
    pair of a mode the parameters do not know does not stop
    ``fit_offsets``."""
    ions, pairs, runs, _, fit = synthetic
    stray = _set(_set(ions.slice(0, 5), "query", [10**7 + i for i in range(5)]), "mode", [None] * 5)
    again = _fit(tmp_path, pa.concat_tables([ions, stray]), pairs, runs)
    assert again.parameters.key() == fit.parameters.key()
    spec = [((MODE, 150, 0), ("ITMS/CID/35", 0, 2))] * 4
    new, new_pairs, new_runs = _synthetic(seed=5, offsets=(-4.0, 6.0, 1.5, -0.5), prefix="new", spec=spec, acq0=200)
    pq.write_table(new, tmp_path / "new.parquet")
    ps, weak = _fit_offsets(tmp_path / "new.parquet", new_pairs, new_runs, fit.parameters, settings=SETTINGS,
                             work_dir=tmp_path / "o")  # fmt: skip
    assert weak == () and ps.offset("new0", "FTMS") == pytest.approx(-4.0, abs=0.3)


def test_rows_extracted_with_other_settings_are_refused(synthetic, tmp_path):
    """M4: a stamp of another R or another supply covariate."""
    import json

    ions, pairs, runs, _, _ = synthetic
    for rec, match in (({"raw_ppm": 40.0, "context": {"window_ppm": 20.0, "g": "scan"}}, "raw_ppm"),
                       ({"raw_ppm": 30.0, "context": {"window_ppm": 20.0, "g": "purity"}}, "supply")):  # fmt: skip
        stamp = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": b"k"}
        pq.write_table(ions.replace_schema_metadata(stamp), tmp_path / "s.parquet")
        with pytest.raises(ValueError, match=match):
            _fit_ladder(tmp_path / "s.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")


def test_strict_refuses_a_fit_that_did_not_converge(synthetic, tmp_path):
    """M6: one iteration is not convergence: refused under ``strict``,
    otherwise warned, recorded in the warnings and in each parameter."""
    ions, pairs, runs, d, _ = synthetic
    one = {**SETTINGS.as_dict(), "max_iter": 1}
    with pytest.raises(RuntimeError, match="did not converge"):
        _fit_ladder(d / "part-0.parquet", pairs, runs, settings=F.FitSettings(**{**one, "strict": True}),
                     work_dir=tmp_path / "a")  # fmt: skip
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit = _fit_ladder(d / "part-0.parquet", pairs, runs, settings=F.FitSettings(**one), work_dir=tmp_path / "b")
    assert any("did not converge" in w for w in fit.warnings)
    assert fit.parameters.params[(MODE, 0)].extra["converged"] is False


def test_repeated_fits_in_one_work_directory(synthetic, tmp_path):
    """M9: a work directory inside the input directory, twice: the second
    fit reads no file of the first, and each removes its own."""
    ions, pairs, runs, _, fit = synthetic
    inp = tmp_path / "in"
    inp.mkdir()
    pq.write_table(ions, inp / "part-0.parquet")
    a = _fit_ladder(inp, pairs, runs, settings=SETTINGS, work_dir=inp / "work")
    b = _fit_ladder(inp, pairs, runs, settings=SETTINGS, work_dir=inp / "work")
    assert a.parameters.key() == b.parameters.key() == fit.parameters.key()
    assert not list((inp / "work").iterdir())


@pytest.mark.parametrize("column,value,match", [("shadow_exposed_hits", -1, "shadow_exposed_hits"),
                                                ("shadow_exposed", 41, "shadow_exposed"),
                                                ("shadow_exposed_hits", 39, "shadow_exposed_hits"),
                                                ("point_index", -1, "negative point"),
                                                ("g_bin", -1, "g_bin"), ("ion_class", 400, "ion_class")])  # fmt: skip
def test_out_of_domain_rows_are_refused(synthetic, tmp_path, column, value, match):
    """L1: values that once were clipped, wrapped or read as a candidate."""
    ions, pairs, runs, _, _ = synthetic
    i = int(np.flatnonzero(~ions.column("point_index").is_null().to_numpy(zero_copy_only=False))[0])
    col = ions.column(column).to_pylist()
    col[i] = value
    with pytest.raises(ValueError, match=match):
        _fit(tmp_path, _set(ions, column, col), pairs, runs)


def test_the_ion_table_is_version_5():
    """v3 added the shadows' exposure (F25); v4 (PR A's D42) each row's
    regime: the parameters key, the feature version and a fold never null;
    v5 (D61) what each cell could expose."""
    from constellation.massspec.search.ladder.schemas import LADDER_ION_TABLE

    assert LADDER_ION_TABLE.metadata[b"schema_version"] == b"5"
    assert LADDER_ION_TABLE.field("shadow_exposable").nullable
    assert not LADDER_ION_TABLE.field("fold").nullable
    assert not LADDER_ION_TABLE.field("feature_version").nullable
    assert LADDER_ION_TABLE.field("parameters").nullable  # unscored rows (a fit's) have none


def test_the_chance_model_is_fitted_over_the_positions_each_scan_acquired(tmp_path):
    """F25 (D26): the same hits among fewer acquired positions are a higher
    chance rate, so the κ that explains the same null hits is lower; a fit
    that read only the hits (the pilot's h of 40) would give both one κ. And
    rows from before the exposure was recorded (ion table v2) are refused."""
    full, pairs, runs = _synthetic(seed=7, exposure=40)
    half = full.set_column(full.schema.get_field_index("shadow_exposed"), "shadow_exposed",
                           pa.array(np.maximum(full.column("shadow_exposed_hits").to_numpy(), 20).astype(np.int16)))  # fmt: skip
    a = _fit(tmp_path, full, pairs, runs, name="a")
    b = _fit(tmp_path, half, pairs, runs, name="b")
    ka, kb = (f.parameters.params[(MODE, 0)].kappa for f in (a, b))
    assert np.all(kb < ka)
    old = full.drop_columns(["shadow_exposed", "shadow_exposed_hits"])
    with pytest.raises(ValueError, match="no shadow exposure"):
        _fit(tmp_path, old, pairs, runs, name="c")


def test_p0_is_one_runs_rate():
    """L3: rows of two acquisitions are refused; a rate of 0 is no rate."""
    two = pa.table({"acquisition_id": [1, 2], "n_tight": [1, 100], "n_in_range": [1000, 1000],
                    "header_match": pa.array([0, 0], pa.int8())})  # fmt: skip
    with pytest.raises(ValueError, match="one rate per acquisition"):
        F.ladder_p0(two)
    zero = pa.table({"n_tight": [0, 0], "n_in_range": [1000, 1000], "header_match": pa.array([0, 0], pa.int8())})
    with pytest.raises(ValueError, match="pooled"):
        F.ladder_p0(zero)
    assert F.ladder_p0(zero, pooled=0.01) == (0.01, "pooled")


# ── Codex's re-review of PR B (2026-12-25): a test for each finding ─────


def _gem_rows(h: int):
    """Codex's 12-bin case: one class, 478 one-cell pairs of purity bin 0
    with ``h`` hits at 0 ppm, and one hit in two cells of each other bin;
    five null hits in 100 null cells. In each fold's run."""
    rows = [("train", 0.0, 0.55)] * h + [("train", None, None)] * (478 - h)
    rows += [("train", 0.0, 0.55), ("train", None, None)] * 11
    rows += [("null", 0.0, 0.55)] * 5 + [("null", None, None)] * 95
    ions, pairs, runs = _one_cell_runs([rows, [], rows])
    gb = ([0] * 478 + list(np.repeat(np.arange(1, 12), 2)) + [0] * 100) * 2
    return _set(ions, "g_bin", gb), pairs, runs


def test_a_mode_in_one_fold_leaves_the_other_folds_fit_bit_identical(tmp_path):
    """Re-review 1: one null scan of a fold-0 run given another mode (one
    that sorts first, so every fit index moves) changes nothing trained on
    fold 1, bit for bit: its parameters, its runs' calibration offsets, and
    the held-out offsets of fold 0's runs, which those parameters give."""
    ions, pairs, runs = _synthetic(seed=0, n_train=250, n_null=100, n_cells=6)
    s = F.FitSettings(**{**SETTINGS.as_dict(), "reference_mode": MODE})
    acq = ions.column("acquisition_id").to_numpy()
    q = ions.column("query").to_numpy()
    moved = _set(ions, "mode", np.where((acq == 101) & (q == 250), "FTMS/CID/35", MODE).tolist())
    a = _fit(tmp_path, ions, pairs, runs, settings=s, name="a")
    b = _fit(tmp_path, moved, pairs, runs, settings=s, name="b")
    assert "FTMS/CID/35" in {k[0] for k in b.parameters.params}
    pa_, pb_ = a.parameters.params[(MODE, 0)], b.parameters.params[(MODE, 0)]
    for name in ("a", "beta", "kappa", "sigma", "f_real", "f_null", "lam"):
        np.testing.assert_array_equal(getattr(pa_, name), getattr(pb_, name))
    for k in ("102", "103"):
        assert a.parameters.meta["runs"][k]["calibration_mu"] == b.parameters.meta["runs"][k]["calibration_mu"]
    for r in ("run0", "run1"):
        assert a.parameters.offset(r, "FTMS") == b.parameters.offset(r, "FTMS")


def test_a_held_out_offset_is_the_same_alone_or_beside_any_runs(tmp_path):
    """Re-review 2: a run's offset by ``fit_offsets`` alone, beside a run of
    its fold, beside a run of the other fold, and beside all: the fit's own,
    bit for bit, and so is its weight (a weak decision cannot flip)."""
    ions, pairs, runs = _synthetic(seed=0, n_train=25, n_null=30, n_cells=10)
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, max_iter=60, min_anchors=5, tolerance=1e-5)
    fit = _fit(tmp_path, ions, pairs, runs, settings=s)
    sets = []
    for sub in ([0], [0, 1], [0, 2], [0, 1, 2, 3]):
        keep = pa.compute.is_in(pairs.column("acquisition_id"), value_set=pa.array([100 + j for j in sub]))
        ps, _ = _fit_offsets(tmp_path / "w.parquet", pairs.filter(keep), runs.take(sub), fit.parameters, settings=s,
                             work_dir=tmp_path / f"o{len(sub)}{sub[-1]}")  # fmt: skip
        sets.append(ps)
    assert {ps.offset("run0", "FTMS") for ps in sets} == {fit.parameters.offset("run0", "FTMS")}
    weights = {ps.meta["offsets_added"][-1]["runs"]["100"]["weight"] for ps in sets}
    assert weights == {fit.parameters.meta["runs"]["100"]["held_out_weight"]}


def test_a_weak_run_does_not_shrink_the_widths(tmp_path):
    """Re-review 5: a weak run's one training point centred on itself had
    driven its fold's σ to 0.25 ppm, which then moved a strong run of the
    other fold from +3 to +5 ppm; and an all-weak fit had learned nothing
    (π = 0.001). Weak runs are now refitted at μ = 0."""
    null = [("null", 0.0, 0.55)] + [("null", None, None)] * 99
    weak = [("train", 8.0, 0.55)] + [("train", None, None)] * 499 + null
    strong = [("train", 1.0, 0.55)] * 250 + [("train", 5.0, 0.55)] * 250 + null
    fit = _fit(tmp_path, *_one_cell_runs([weak, [], strong]), settings=F.FitSettings(strict=True), name="a")
    assert fit.weak_runs == ("r0",)
    assert fit.parameters.meta["runs"]["0"]["calibration_mu"] == 0.0
    assert fit.parameters.offset("r2", "FTMS") == pytest.approx(3.0, abs=0.1)
    assert fit.parameters.params[(MODE, 1)].extra["calibration"]["sigma"][3] > 1.0
    rows = [("train", 9.5, (i % 10 + 0.5) / 10) for i in range(40)] + [("train", None, None)] * 460
    rows += [("null", 1.0, 0.55)] + [("null", None, None)] * 99
    fit = _fit(tmp_path, *_one_cell_runs([rows, [], rows]), settings=F.FitSettings(strict=True), name="b")
    p = fit.parameters.params[(MODE, 0)]
    assert p.sigma[3] > 1.0 and 1 / (1 + np.exp(-(p.a[0] + p.beta[0]))) > 0.01
    assert p.extra["objective"] > -320.0  # −360.95 with σ at 0.25


def _small_fit(tmp_path):
    null = [("null", 0.0, 0.55), ("null", None, None)]
    data = [[("train", 4.0, 0.55)] * 100 + null, [], [("train", -3.0, 0.55)] * 100 + null]
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, max_iter=60)
    return _fit(tmp_path, *_one_cell_runs(data), settings=s), s


def _more(tmp_path, rows, acq, source, group):
    ions, pairs, _ = _one_cell_runs([rows])
    ions, pairs = _set(ions, "acquisition_id", [acq] * ions.num_rows), _set(pairs, "acquisition_id",
                                                                           [acq] * pairs.num_rows)  # fmt: skip
    runs = pa.table({"acquisition_id": [acq], "group": [group], "source": [source], "analyzer": ["FTMS"]})
    pq.write_table(ions, tmp_path / "more.parquet")
    return ions, pairs, runs


def test_fit_offsets_keeps_each_runs_identity(tmp_path):
    """Re-review 6: a new acquisition under a known (source, analyzer), and
    a known acquisition under a new source, are refused (one had replaced
    the other's offset); a run solved again and now weak loses its offset
    and is listed weak; the history records each run's analyzer."""
    fit, s = _small_fit(tmp_path)
    g = _groups()
    ps = fit.parameters
    _, pairs, runs = _more(tmp_path, [("train", -8.0, 0.55)] * 100, 12, "r0", g[2])
    with pytest.raises(ValueError, match="collide"):
        _fit_offsets(tmp_path / "more.parquet", pairs, runs, ps, settings=s, work_dir=tmp_path / "w1")
    _, pairs, runs = _more(tmp_path, [("train", 1.0, 0.55)] * 100, 0, "new", g[0])
    with pytest.raises(ValueError, match="is source"):
        _fit_offsets(tmp_path / "more.parquet", pairs, runs, ps, settings=s, work_dir=tmp_path / "w2")
    _, pairs, runs = _more(tmp_path, [("train", 1.0, 0.55)] * 5, 0, "r0", g[0])
    again, weak = _fit_offsets(tmp_path / "more.parquet", pairs, runs, ps, settings=s, work_dir=tmp_path / "w3")
    assert weak == ("r0",) and again.offset("r0", "FTMS") is None
    assert "r0" in again.meta["weak_runs"] and again.meta["runs"]["0"]["weak"]
    assert again.meta["offsets_added"][-1]["runs"]["0"]["analyzer"] == "FTMS"
    assert F.run_fold(again, "r0", "FTMS") == F.fold_of(g[0])
    assert F.run_fold(again, "nobody", "FTMS") is None


def test_explicit_inputs_are_read_wherever_they_are(tmp_path):
    """Re-review 8: an explicit file inside ``work_dir`` had been skipped
    without a word (one run's training pairs lost); only a fit's own
    working directory is never read."""
    null = [("null", 0.0, 0.55), ("null", None, None)]
    ions, pairs, runs = _one_cell_runs([[("train", x, 0.55)] * 100 + null for x in (1.0, 5.0, 2.0)])
    inside = tmp_path / "work"
    inside.mkdir()
    files = []
    for j in range(3):
        files.append((inside if j == 1 else tmp_path) / f"r{j}.parquet")
        pq.write_table(ions.filter(pa.compute.equal(ions.column("acquisition_id"), j)), files[-1])
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, max_iter=60)
    out = _fit_ladder(files, pairs, runs, settings=s, work_dir=tmp_path / "elsewhere")
    under = _fit_ladder(files, pairs, runs, settings=s, work_dir=inside)
    assert under.parameters.key() == out.parameters.key()
    assert under.parameters.offset("r1", "FTMS") == pytest.approx(5.0, abs=0.1)
    marked = tmp_path / "ladder-fit-x"
    marked.mkdir()
    (marked / F._MARKER).touch()
    pq.write_table(ions, marked / "run.parquet")
    with pytest.raises(ValueError, match="working"):
        _fit_ladder(marked / "run.parquet", pairs, runs, settings=s, work_dir=tmp_path / "w")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no ion rows in"):
        _fit_ladder([files[0], empty], pairs, runs, settings=s, work_dir=tmp_path / "w")


def test_membership_is_bound_to_its_targets_and_rows_to_their_stamp(tmp_path):
    """Re-review 9: membership made for another extraction (a query that is
    now another target) had silently trained on a decoy; unstamped rows, a
    stamp missing a field, and malformed rows are refused."""
    import json

    null = [("null", 0.0, 0.55), ("null", None, None)]
    ions, pairs, runs = _one_cell_runs([[("train", 1.0, 0.55)] * 50 + null, [], [("train", 2.0, 0.55)] * 50 + null])
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, max_iter=60)
    t = pairs.column("target_id").to_numpy()
    with pytest.raises(ValueError, match="another extraction"):
        _fit(tmp_path, ions, _set(pairs, "target_id", np.where(t == 0, 99, t).tolist()), runs, settings=s)
    with pytest.raises(ValueError, match="target_id"):
        _fit(tmp_path, ions, pairs.drop_columns(["target_id"]), runs, settings=s)
    pq.write_table(ions, tmp_path / "u.parquet")
    with pytest.raises(ValueError, match="no ladder stamp"):
        F.fit_ladder(tmp_path / "u.parquet", pairs, runs, settings=s, work_dir=tmp_path / "w")
    rec = {"raw_ppm": 30.0, "context": {"g": "scan"}}
    stamp = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": b"k"}
    pq.write_table(ions.replace_schema_metadata(stamp), tmp_path / "s.parquet")
    with pytest.raises(ValueError, match="lacks"):
        F.fit_ladder(tmp_path / "s.parquet", pairs, runs, settings=s, work_dir=tmp_path / "w")
    for column, value, match in (("mode", "", "mode is empty"), ("channel", None, "no channel")):
        col = ions.column(column).to_pylist()
        col[0] = value
        with pytest.raises(ValueError, match=match):
            _fit(tmp_path, _set(ions, column, col), pairs, runs, settings=s)


def test_the_plan_says_how_each_mode_and_fold_is_scored(tmp_path):
    """Re-review 7 (the fit's side): every (mode, scoring fold) is recorded
    as its own fit, the reference's, or skipped with why, so a scorer can
    leave a skipped pair unscored rather than fail, and report the mode
    whose parameters it used."""
    null = [("null", 0.0, 0.55), ("null", None, None)]
    rows = [("train", 0.0, 0.55)] * 100 + null
    ions, pairs, runs = _one_cell_runs([rows + [("train", -2.0, 0.55)] * 60 + null, [], rows])
    n = ions.num_rows
    is_b = (ions.column("acquisition_id").to_numpy() == 0) & (ions.column("query").to_numpy() >= 102)
    ions = _set(ions, "mode", np.where(is_b, MODE2, MODE).tolist())
    s = F.FitSettings(min_train_pairs=1, min_null_cells=1, max_iter=60)
    plan = _fit(tmp_path, ions, pairs, runs, settings=s, name="a").parameters.meta["plan"]
    assert plan[f"{MODE2}|0"]["status"] == "skipped" and plan[f"{MODE2}|0"]["fitted_as"] is None
    assert plan[f"{MODE2}|1"] == {"status": "own", "fitted_as": MODE2, "reason": ""}
    ref = F.FitSettings(**{**s.as_dict(), "reference_mode": MODE})
    plan = _fit(tmp_path, ions, pairs, runs, settings=ref, name="b").parameters.meta["plan"]
    assert plan[f"{MODE2}|0"]["status"] == "reference" and plan[f"{MODE2}|0"]["fitted_as"] == MODE
    assert n == ions.num_rows


def test_hits_of_a_finished_fit_are_not_read(tmp_path):
    """Re-review 3: an E-step reads only the hit files of fits still
    iterating (it had decoded every file and then masked its rows)."""
    sel = F._Selection(h_counts=np.zeros((2, 360, F._NC)), hits=np.zeros((2, 360)), hits_n0=np.zeros((2, 360)),
                       null_pct=np.zeros((2, 10)),
                       n_null=np.zeros(2), miss_g=np.zeros((2, 360, 6)), miss_h=np.zeros((2, 360, F._NC)),
                       exposure=np.zeros((2, 360, 6)),
                       hit_parts=[(tmp_path / "absent.parquet", np.array([1]))])  # fmt: skip
    theta = F._Theta(a=np.zeros((2, 360)), beta=np.zeros((2, 6)), sigma=np.full((2, 11), 3.0),
                     f_real=np.ones((2, 10)))  # fmt: skip
    chance = F._Chance(kappa=np.ones((2, 360)), f_null=np.ones((2, 10)), source=np.array([0, 1]), notes={})
    obj, _ = F._evaluate(theta, sel, chance, np.array([True, False]), F.FitSettings(), 6)
    assert np.isfinite(obj[0])


def test_chance_codes_are_productions_rates_and_the_pilots_at_full_exposure():
    """F25: every (hits, exposed) code's rate is ``chance_rate``'s with the
    exposure; at all 40 positions acquired, the pilot's (h + ½)/41."""
    from constellation.massspec.search.ladder.model import chance_rate

    W = 10.0
    rates = F._code_rates(W)
    assert rates.size == F._NC == 861
    for n in (0, 1, 17, 40):
        h = np.arange(n + 1)
        np.testing.assert_array_equal(rates[F._chance_code(h, n)], chance_rate(h, W, np.full(h.size, n)))
    h = np.arange(41)
    np.testing.assert_allclose(rates[F._chance_code(h, 40)], chance_rate(h, W), rtol=0, atol=0)


def test_rows_of_another_feature_set_are_refused(synthetic, tmp_path):
    """F25: D26 changed what the chance columns mean, so stamped rows of
    another feature set, or of none, are refused; the current one passes."""
    import json

    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    ions = synthetic[0]
    rec = _record(100, "run0", SETTINGS.supply, SETTINGS.raw_ppm, SETTINGS.window_ppm)
    del rec["feature_set"]
    for fs, ok in ((None, False), ({"name": "ladder-evidence", "version": 1}, False), (FEATURE_SET, True)):
        stamp = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": b"k"}
        if fs is not None:
            stamp[b"x.massspec.feature_set"] = json.dumps(fs).encode()
        path = tmp_path / f"fs-{fs and fs['version']}.parquet"
        pq.write_table(ions.slice(0, 10).replace_schema_metadata(stamp), path)
        if ok:
            keys, unstamped, tols, ids, experimental, versionless = F._stamps([path], SETTINGS, False)
            # a scan stamp: no MS1 tolerance (F26); rows without a feature_version column (D59)
            assert (keys, unstamped, tols, experimental, versionless) == (["k"], 0, {None}, [], 1)
            assert ids == {path: F._Stamped(run="run0", analyzer="FTMS", acquisition_id=100, fold=-1)}
        else:
            with pytest.raises(ValueError, match="feature set"):
                F._stamps([path], SETTINGS, False)


def test_the_fit_records_its_chance_model_and_diagnostics(synthetic):
    """F25 (Codex's second re-review of PR A, "Fit requirements" 3–4): the
    fit says how κ was made and, per parameters, what its solve saw: null
    cells and hits, the classes with a κ of their own, the cells whose q is
    clipped, and how many null cells had less than full exposure."""
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    fit = synthetic[4]
    meta = fit.parameters.meta
    assert meta["feature_set"] == FEATURE_SET
    cm = meta["chance_model"]
    assert "D26" in cm["rate"] and cm["q_clip"] == (1e-4, 0.98)  # frozen provenance (D41)
    assert cm["class_plus_half_min_cells"] == SETTINGS.min_kappa_cells
    assert cm["borrow_below_null_cells"] == SETTINGS.min_null_cells
    assert cm["deployment_gates"]
    p = fit.parameters.params[(MODE, 0)]
    d = p.extra["chance"]
    assert d["null_cells"] == p.extra["n_null_cells"] > 0
    assert 0 < d["null_hits"] < d["null_cells"]
    assert d["classes_own"] + d["classes_global"] == 360 and d["classes_own"] >= 1
    # These rows say nothing of what a cell could expose (no
    # shadow_exposable, D61): every null cell is counted as unknown.
    assert d["exposable_unknown"] == d["null_cells"] and d["exposure_below_exposable"] == 0
    assert d["exposure_below_20"] == 0 and d["exposure_0"] == 0  # exposure drawn from 20..40
    sparse = np.isclose(np.log(p.kappa), d["global_log_kappa"], rtol=0, atol=1e-12)
    assert int(sparse.sum()) >= d["classes_global"] > 0  # a sparse class takes the global κ


def test_an_out_of_reach_class_kappa_is_recorded_as_pinned():
    """F25: a class whose null cells are all hits cannot reach its target
    under the 0.98 clip; its κ pins at the bracket and the record says so."""
    from types import SimpleNamespace

    from constellation.core.stats.fit_trace import FitTrace

    h = np.zeros((1, 360, F._NC))
    code = F._chance_code(np.array(5), np.array(40))
    h[0, 0, code] = 3000  # class 0: every null cell hit
    h[0, 1, code] = 3000  # class 1: one in ten
    hits = np.zeros((1, 360))
    hits[0, 0], hits[0, 1] = 3000, 300
    sel = F._Selection(h_counts=h, hits=hits, hits_n0=np.zeros((1, 360)), null_pct=np.ones((1, 10)), n_null=np.array([6000.0]),
                       miss_g=np.zeros((1, 360, 6)), miss_h=np.zeros((1, 360, F._NC)), exposure=np.zeros((1, 360, 6)),
                       hit_parts=[], null_short=np.zeros((1, 3)))  # fmt: skip
    data = SimpleNamespace(n_fit=1, modes=[MODE])
    s = F.FitSettings(min_null_cells=1, min_kappa_cells=2000)
    ch = F._chance(sel, data, None, s, FitTrace("t"), ["m"], F._Problems(False))
    d = ch.diagnostics[0]
    assert d["classes_own"] == 2 and d["classes_pinned"] == [0]
    assert d["q_clipped_high"] == 3000 and not d["global_pinned"]


# ── F26: a purity fit records the MS1 tolerance its rows were swept at ──


def _record(acq: int, run: str, g: str = "scan", raw_ppm: float = 30.0, window_ppm: float = 20.0, **extra) -> dict:
    """A stamp's record as ``ladder_ion_rows`` writes it, for one run."""
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    return {"raw_ppm": raw_ppm, "context": {"window_ppm": window_ppm, "g": g, "parameters": None, "fold": -1},
            "feature_set": FEATURE_SET, "run": run, "analyzer": "FTMS", "acquisition_id": int(acq),
            "outputs": {"ladder_ions": "4"}, **extra}  # fmt: skip


def _stamped(tmp_path, ions, name, g="purity", tol=(10.0, "ppm"), run=lambda acq: f"r{acq}", **extra):
    """``ions`` written as ``ladder_ion_rows`` writes them, a file per
    acquisition stamped with its run (``run(acq)``, the runs table's source
    by default), of supply ``g`` swept at MS1 ``tol`` (a key of ``None``
    drops it); returns their directory."""
    import json

    d = tmp_path / name
    d.mkdir()
    for acq in pa.compute.unique(ions.column("acquisition_id")).to_pylist():
        rec = _record(acq, run(acq), g, **extra)
        if tol != "absent":
            rec["ms1_tolerance"] = None if tol is None else list(tol)
        stamp = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": name.encode()}
        part = ions.filter(pa.compute.equal(ions.column("acquisition_id"), acq))
        if "feature_version" not in part.column_names:  # as ladder_ion_rows writes them (D59)
            from constellation.massspec.search.ladder.scorer import FEATURE_SET

            part = part.append_column("feature_version", pa.array([FEATURE_SET["version"]] * part.num_rows, pa.int16()))
        pq.write_table(part.replace_schema_metadata(stamp), d / f"acq-{acq}.parquet")
    return d


def test_a_purity_fit_records_the_ms1_tolerance_of_its_rows(tmp_path):
    """PR A's D44 binds purity parameters to an MS1 tolerance; the fit had
    passed none, so every purity set said 10 ppm whatever its rows were
    swept at, and a scoring sweep at 10 ppm was admitted for rows of 30."""
    ions, pairs, runs = _gem_rows(260)
    s = F.FitSettings(supply="purity", strict=True)
    a = F.fit_ladder(_stamped(tmp_path, ions, "a", tol=(30.0, "ppm")), pairs, runs, settings=s,
                     work_dir=tmp_path / "wa")  # fmt: skip
    assert a.parameters.ms1_tolerance == (30.0, "ppm")
    b = F.fit_ladder(_stamped(tmp_path, ions, "b", tol=(0.01, "Da")), pairs, runs, settings=s,
                     work_dir=tmp_path / "wb")  # fmt: skip
    assert b.parameters.ms1_tolerance == (0.01, "Da") and b.parameters.key() != a.parameters.key()
    # Rows with no stamp say nothing: the setting says it, never a default.
    c = _fit(tmp_path, ions, pairs, runs, settings=F.FitSettings(supply="purity", ms1_tolerance=(5.0, "ppm")),
             name="c")  # fmt: skip
    assert c.parameters.ms1_tolerance == (5.0, "ppm")


@pytest.mark.parametrize("case", ["two", "none", "absent", "contradicted", "unstamped"])
def test_a_purity_fit_of_an_unknown_or_mixed_ms1_tolerance_is_refused(tmp_path, case):
    ions, pairs, runs = _gem_rows(260)
    s = F.FitSettings(supply="purity")
    if case == "two":
        d = tmp_path / "two"
        d.mkdir()
        half = ions.num_rows // 2
        _stamped(d, ions.slice(0, half), "x", tol=(10.0, "ppm"))
        _stamped(d, ions.slice(half), "y", tol=(20.0, "ppm"))
        src, match = d, "MS1 tolerances"
    elif case in ("none", "absent"):
        src, match = _stamped(tmp_path, ions, "n", tol=None if case == "none" else "absent"), "no MS1 tolerance"
    elif case == "contradicted":
        src, match = _stamped(tmp_path, ions, "k", tol=(10.0, "ppm")), "the settings say"
        s = F.FitSettings(supply="purity", ms1_tolerance=(20.0, "ppm"))
    else:
        src, match = tmp_path / "u.parquet", "needs the MS1 tolerance"
        pq.write_table(ions, src)
    with pytest.raises(ValueError, match=match):
        F.fit_ladder(src, pairs, runs, settings=s, work_dir=tmp_path / "w", unverified=case == "unstamped")


def test_a_scan_fit_takes_no_ms1_tolerance():
    with pytest.raises(ValueError, match="scan g has none"):
        F.FitSettings(supply="scan", ms1_tolerance=(10.0, "ppm"))
    with pytest.raises(ValueError, match="MS1 tolerance"):
        F.FitSettings(supply="purity", ms1_tolerance=(float("nan"), "ppm"))


def test_offsets_are_added_from_rows_of_the_parameters_tolerance_and_supply(tmp_path):
    """``fit_offsets`` had checked only the window: rows of another MS1
    tolerance, or of another supply covariate, were read under the set."""
    ions, pairs, runs = _gem_rows(260)
    s = F.FitSettings(supply="purity", ms1_tolerance=(10.0, "ppm"))
    fit = _fit(tmp_path, ions, pairs, runs, settings=s, name="f")
    other = _stamped(tmp_path, ions, "o", tol=(30.0, "ppm"))
    with pytest.raises(ValueError, match="fitted at"):
        F.fit_offsets(other, pairs, runs, fit.parameters, settings=F.FitSettings(supply="purity"),
                      work_dir=tmp_path / "o1")  # fmt: skip
    with pytest.raises(ValueError, match="supply"):
        F.fit_offsets(_stamped(tmp_path, ions, "sc", g="scan", tol="absent"), pairs, runs, fit.parameters,
                      settings=F.FitSettings(supply="scan"), work_dir=tmp_path / "o2")  # fmt: skip
