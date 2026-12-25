"""The production ladder fit (``search.ladder.fit``, ladder-evidence §3.8)."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute  # noqa: F401
import pyarrow.parquet as pq
import pytest

from constellation.massspec.search.ladder import fit as F
from constellation.massspec.search.ladder.fit_pilot import _fit_pi
from constellation.massspec.search.ladder.model import N_SHIFTS, SHADOW_PPM
from constellation.massspec.search.ladder.parameters import ParameterSet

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


def _synthetic(seed=0, n_train=300, n_null=300, n_cells=24, pi=0.6, kappa=1.0, offsets=OFFSETS, prefix="run"):
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("acquisition_id", "query", "scan", "mode", "channel", "ion_class", "g_bin", "point_index",
                            "error_raw", "intensity", "percentile", "chance_count")}  # fmt: skip
    pairs = {"acquisition_id": [], "query": [], "scan": [], "role": []}
    groups = _groups()
    for r, mu in enumerate(offsets):
        acq = 100 + r
        for p in range(n_train + n_null):
            role = "train" if p < n_train else "null"
            q, scan = p, 1000 + p
            pairs["acquisition_id"].append(acq)
            pairs["query"].append(q)
            pairs["scan"].append(scan)
            pairs["role"].append(role)
            gb = int(rng.integers(0, 6))
            point = 0
            for c in range(n_cells):
                cls = c % 6
                h = int(rng.integers(0, 12))
                rate = -np.log1p(-(h + 0.5) / (N_SHIFTS + 1)) * W / SHADOW_PPM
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
                    rows["scan"].append(scan)
                    rows["mode"].append(MODE)
                    rows["channel"].append(c)
                    rows["ion_class"].append(cls)
                    rows["g_bin"].append(gb)
                    rows["point_index"].append(None if x is None else point)
                    point += x is not None
                    rows["error_raw"].append(x)
                    rows["intensity"].append(inten)
                    rows["percentile"].append(pct)
                    rows["chance_count"].append(h)
    ions = pa.table({
        "acquisition_id": pa.array(rows["acquisition_id"], pa.int64()),
        "query": pa.array(rows["query"], pa.int64()),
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
    })  # fmt: skip
    runs = pa.table({
        "acquisition_id": pa.array([100 + r for r in range(len(offsets))], pa.int64()),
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
        fit = F.fit_ladder(d, pairs, runs, settings=SETTINGS, work_dir=d / "work")
    assert not [w for w in caught if "calibration" in str(w.message)]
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


def test_calibration_objective_never_falls(synthetic):
    trace = synthetic[4].trace
    pc = pa.compute
    t = trace.filter(pc.and_(pc.equal(trace.column("stage"), "calibration"),
                             pc.equal(trace.column("parameter"), "objective")))  # fmt: skip
    obj = np.asarray(t.sort_by("iteration").column("objective").to_pylist())
    assert obj.size > 3
    assert np.all(np.diff(obj) >= -1e-7 * np.abs(obj[:-1]))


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
    again = F.fit_ladder(tmp_path / "part-0.parquet", pairs.take(pa.array(np.arange(pairs.num_rows)[::-1])), runs,
                         settings=SETTINGS, work_dir=tmp_path / "work")  # fmt: skip
    assert again.parameters.key() == fit.parameters.key()


def test_files_split_by_pair_give_the_same_fit(synthetic, tmp_path):
    ions, pairs, runs, _, fit = synthetic
    acq = ions.column("acquisition_id").to_numpy()
    for i, a in enumerate(np.unique(acq)):
        pq.write_table(ions.filter(pa.array(acq == a)), tmp_path / f"part-{i}.parquet")
    again = F.fit_ladder(sorted(tmp_path.glob("part-*.parquet")), pairs, runs, settings=SETTINGS,
                         work_dir=tmp_path / "work")  # fmt: skip
    for k, p in fit.parameters.params.items():
        q = again.parameters.params[k]
        for name in ("a", "beta", "kappa", "f_real", "f_null", "sigma"):
            np.testing.assert_allclose(
                getattr(q, name), getattr(p, name), rtol=1e-8, atol=1e-10
            )
    for run, v in fit.parameters.run_offsets.items():
        assert again.parameters.run_offsets[run]["FTMS"] == pytest.approx(
            v["FTMS"], abs=1e-8
        )


def test_refusals(synthetic, tmp_path):
    ions, pairs, runs, d, _ = synthetic
    one_fold = runs.set_column(
        1, "group", pa.array([runs.column("group")[0].as_py()] * runs.num_rows)
    )
    with pytest.raises(ValueError, match="one fold"):
        F.fit_ladder(
            d / "part-0.parquet",
            pairs,
            one_fold,
            settings=SETTINGS,
            work_dir=tmp_path / "w1",
        )
    both = pa.concat_tables(
        [pairs, pairs.slice(0, 1).set_column(3, "role", pa.array(["null"]))]
    )
    with pytest.raises(ValueError, match="both a training and a null"):
        F.fit_ladder(
            d / "part-0.parquet",
            both,
            runs,
            settings=SETTINGS,
            work_dir=tmp_path / "w2",
        )
    half = ions.num_rows // 2
    pq.write_table(ions.slice(0, half + 1), tmp_path / "a.parquet")
    pq.write_table(ions.slice(half + 1), tmp_path / "b.parquet")
    with pytest.raises(ValueError, match="more than one file"):
        F.fit_ladder([tmp_path / "a.parquet", tmp_path / "b.parquet"], pairs, runs, settings=SETTINGS,
                     work_dir=tmp_path / "w3")  # fmt: skip
    nulls = ions.set_column(ions.schema.get_field_index("chance_count"), "chance_count",
                            pa.nulls(ions.num_rows, pa.int16()))  # fmt: skip
    pq.write_table(nulls, tmp_path / "n.parquet")
    with pytest.raises(ValueError, match="chance count"):
        F.fit_ladder(
            tmp_path / "n.parquet",
            pairs,
            runs,
            settings=SETTINGS,
            work_dir=tmp_path / "w4",
        )
    with pytest.raises(ValueError, match="R − W|exceed"):
        F.fit_ladder(d / "part-0.parquet", pairs, runs, settings=F.FitSettings(raw_ppm=20.0),
                     work_dir=tmp_path / "w5")  # fmt: skip


def test_too_few_training_pairs_falls_back_or_skips(synthetic, tmp_path):
    _, pairs, runs, d, _ = synthetic
    s = F.FitSettings(**{**SETTINGS.as_dict(), "min_train_pairs": 10**6})
    with pytest.raises(ValueError, match="enough training pairs"):
        F.fit_ladder(
            d / "part-0.parquet", pairs, runs, settings=s, work_dir=tmp_path / "w"
        )


def test_a_weak_run_keeps_no_offset(synthetic, tmp_path):
    ions, pairs, runs, d, _ = synthetic
    acq = pairs.column("acquisition_id").to_numpy()
    role = np.asarray(pairs.column("role").to_pylist())
    # Run 3 keeps one training pair: too few anchors.
    q = pairs.column("query").to_numpy()
    keep = ~((acq == 103) & (role == "train") & (q > 0))
    fit = F.fit_ladder(d / "part-0.parquet", pairs.filter(pa.array(keep)), runs, settings=SETTINGS,
                       work_dir=tmp_path / "w")  # fmt: skip
    assert fit.weak_runs == ("run3",)
    assert fit.parameters.offset("run3", "FTMS") is None
    assert fit.parameters.offset("run0", "FTMS") == pytest.approx(OFFSETS[0], abs=0.3)


def test_an_offset_past_r_minus_w_is_refused(tmp_path):
    ions, pairs, runs = _synthetic(n_train=120, n_null=120, offsets=(12.0, 0.0, 1.0, -1.0))
    pq.write_table(ions, tmp_path / "part-0.parquet")
    with pytest.raises(ValueError, match="R − W"):
        F.fit_ladder(tmp_path / "part-0.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")


def test_an_offset_far_from_zero_is_found(tmp_path):
    """A start at the mode of the raw errors: an 8 ppm offset is found."""
    ions, pairs, runs = _synthetic(n_train=150, n_null=150, offsets=(8.0, -7.0, 0.0, 2.0))
    pq.write_table(ions, tmp_path / "part-0.parquet")
    fit = F.fit_ladder(tmp_path / "part-0.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")
    assert fit.parameters.offset("run0", "FTMS") == pytest.approx(8.0, abs=0.4)
    assert fit.parameters.offset("run1", "FTMS") == pytest.approx(-7.0, abs=0.4)


def test_offsets_of_runs_the_fit_did_not_see(synthetic, tmp_path):
    fit = synthetic[4]
    new = (-4.0, 6.0, 1.5, -0.5)
    ions, pairs, runs = _synthetic(seed=5, n_train=150, n_null=0, offsets=new, prefix="new")
    pq.write_table(ions, tmp_path / "part-0.parquet")
    ps, weak = F.fit_offsets(tmp_path / "part-0.parquet", pairs, runs, fit.parameters, settings=SETTINGS,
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
