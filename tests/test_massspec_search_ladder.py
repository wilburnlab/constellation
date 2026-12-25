"""The ladder scorer (``massspec.search.ladder``; ladder-evidence plan §3.6 A).

The model's arithmetic is held to a direct NumPy transcription of the
prototype's ``llr`` and ``ion_class`` (protostar ``pool_dda_frag_score.py``);
E on a synthetic DDA run is held to an independent recomputation from the
run's own points (nearest candidate, the 40 shifted positions, the
within-scan percentile), and the outputs to every layout and worker count.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet  # noqa: F401
import pytest

from _massspec_fixtures import with_scan_stats, write_bundle, write_bundle_manifest
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderParameters,
    ParameterSet,
    ParityOffset,
    ion_classes,
    ion_llr,
    ladder_precursor_scores,
    score_ladder,
)
from constellation.massspec.search.ladder.model import (
    G_EDGES,
    INT_EDGES,
    PCT_EDGES,
    POS_EDGES,
    supply_bins,
)

PEPTIDE = "LVNELTEFAK"
DECOY = "LAFETLENVK"  # its interior reversed: the same mass
MODE = "FTMS/hcd/28"
SHIFTS = np.r_[-23:-3, 4:24].astype(np.float64)
SPACING = 1.000495


# ── the prototype, transcribed ────────────────────────────────────────


def _proto_llr(inten, pct, shift_hits, e, cls, gb, W, prm, *, selected=False):
    """``pool_dda_frag_score.llr``, line for line (its I.inten, I.pct and
    I.shift_hits as arrays); ``selected`` normalizes the Gaussian on ±W, as
    production's selected-channel density does."""
    pi = np.clip(1 / (1 + np.exp(-(np.asarray(prm["a_c"])[cls] + np.asarray(prm["beta_g"])[gb]))), 1e-3, 0.98)
    matched = np.abs(e) <= W
    p = (shift_hits + 0.5) / 41
    rate = -np.log1p(-p) * W / 20.0
    q = np.clip(1 - np.exp(-np.asarray(prm["kappa"])[cls] * rate), 1e-4, 0.98)
    ib = np.clip(np.searchsorted(INT_EDGES, np.log10(np.maximum(inten, 1))), 0, len(INT_EDGES))
    pb = np.clip(np.searchsorted(PCT_EDGES, pct, side="right") - 1, 0, 9)
    sig = np.asarray(prm["sig"])[ib]
    fR, fN = np.asarray(prm["fR"])[pb], np.asarray(prm["fN"])[pb]
    ez = np.where(matched, e, 0.0)
    norm = np.exp(-0.5 * ((ez - prm["mu"]) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
    if selected:
        from scipy.special import erf

        norm = norm / erf(W / (np.sqrt(2) * sig))
    null = q / (2 * W) * fN
    alt = pi * norm * fR + (1 - pi) * null
    return np.where(matched, np.log(alt) - np.log(null), np.log1p(-pi))


def _proto_class(residues, L, qz, ion_type, ion_number, frag_z):
    """``pool_dda_frag_score.ion_class`` for one ion per row."""
    qz = np.clip(qz, 1, 5)
    n = ion_number
    rel = n / L
    pos = np.where(n == 1, 0, np.where(n == 2, 1, 2 + np.searchsorted(POS_EDGES, rel)))
    t = (ion_type == 4).astype(int)
    fz = frag_z - 1
    term = np.array([0 if r[-1] in "KR" else (1 if r[0] in "KR" else 2) for r in residues])
    return (term * 120 + (((t * 2 + fz) * 5 + (qz - 1)) * 6 + pos)).astype(np.int16)


def _random_params(rng, *, objective="production", g="scan", window=20.0, mu=0.0) -> LadderParameters:
    f_real = rng.uniform(0.2, 2.0, 10)
    f_null = rng.uniform(0.2, 2.0, 10)
    return LadderParameters(
        a=rng.normal(0.0, 1.5, 360), beta=rng.normal(0.0, 0.5, 6), kappa=rng.uniform(0.3, 3.0, 360),
        f_real=f_real / f_real.mean(), f_null=f_null / f_null.mean(), mu=mu, sigma=rng.uniform(1.0, 5.0, 11),
        window_ppm=window, g=g, objective=objective,
    )  # fmt: skip


def _proto_params(p: LadderParameters) -> dict:
    return {"a_c": p.a, "beta_g": p.beta, "kappa": p.kappa, "sig": p.sigma, "fR": p.f_real, "fN": p.f_null,
            "mu": p.mu}  # fmt: skip


# ── the model ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("objective", ["parity", "production"])
def test_the_llr_is_the_prototypes(objective):
    rng = np.random.default_rng(3)
    n = 5000
    p = _random_params(rng, mu=0.7 if objective == "parity" else 0.0, objective=objective)
    W = p.window_ppm
    cls = rng.integers(0, 360, n)
    gb = rng.integers(0, 6, n)
    e = rng.uniform(-1.6 * W, 1.6 * W, n)
    inten = 10 ** rng.uniform(1.0, 8.0, n)
    pct = rng.uniform(0.0, 1.0, n)
    pct[:20] = np.linspace(0, 1, 11).repeat(2)[:20]  # bin edges exactly
    h = rng.integers(0, 41, n)
    want = _proto_llr(inten, pct, h, e, cls, gb, W, _proto_params(p), selected=objective == "production")
    got = ion_llr(p, cls=cls, g_bin=gb, matched=np.abs(e) <= W, error=e, intensity=inten, percentile=pct,
                  chance_count=h)  # fmt: skip
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_the_classes_are_the_prototypes():
    rng = np.random.default_rng(5)
    seqs = ["PEPTIDEK", "KPEPTIDE", "PEPTIDE", "LVNELTEFAKR", "RPEPTIDEK", "AK"]
    rows = []
    for _ in range(3000):
        s = seqs[rng.integers(len(seqs))]
        L = len(s)
        ion_type = int(rng.choice([1, 4]))
        position = int(rng.integers(0, L - 1))
        number = position + 1 if ion_type == 1 else L - 1 - position
        rows.append((s, L, int(rng.integers(0, 8)), ion_type, position, number, int(rng.integers(1, 3))))
    s, L, qz, it, pos, num, fz = (np.array(c) for c in zip(*rows))
    term = np.array([0 if x[-1] in "KR" else (1 if x[0] in "KR" else 2) for x in s])
    got = ion_classes(term, it, fz, qz, pos, L)
    np.testing.assert_array_equal(got, _proto_class(s, L, qz, it, num, fz))


def test_ion_3_of_12_is_in_the_first_quarter():
    # n/L = 0.25 exactly: the quarters are right-closed.
    got = ion_classes(np.array([2, 2]), np.array([1, 1]), np.array([1, 1]), np.array([2, 2]), np.array([2, 3]),
                      np.array([12, 12]))  # fmt: skip
    assert (got % 6).tolist() == [2, 3]


def test_supply_bins_put_a_non_finite_g_in_bin_2():
    assert supply_bins(np.array([np.nan, np.inf, -np.inf, 0.0, 4.3, 4.31, 5.6, 9.0])).tolist() == [2, 2, 2, 0, 0, 1, 4,
                                                                                                 5]  # fmt: skip
    assert G_EDGES.size == 5


def test_an_uncertain_purity_takes_bins_of_its_own():
    from constellation.massspec.search.ladder.model import purity_supply_bins

    got = purity_supply_bins(np.array([4.0, 4.0, np.nan]), np.array([True, False, False]), np.array([5.8, 5.8, 4.5]))
    assert got.tolist() == [0, 6 + 5, 6 + 1]


def test_float32_inputs_are_binned_in_float32():
    from constellation.massspec.search.ladder.model import intensity_bins, percentile_bins

    # float32(10000.001) has a float32 log10 of exactly 4.0 (bin 3), but a
    # float64 one just above it (bin 4): the prototype's rows are float32.
    i32 = np.array([10000.001], np.float32)
    assert intensity_bins(i32).tolist() == [3]
    assert intensity_bins(i32.astype(np.float64)).tolist() == [4]
    # float32(0.9) is below the float64 edge 0.9.
    assert percentile_bins(np.array([0.9], np.float32)).tolist() == [8]
    assert percentile_bins(np.array([0.9])).tolist() == [9]


def test_classes_refuse_a_y_fragment_charge_above_2():
    with pytest.raises(ValueError, match="fragment charges 1 and 2"):
        ion_classes(np.array([0]), np.array([4]), np.array([3]), np.array([4]), np.array([1]), np.array([10]))


# ── parameters ────────────────────────────────────────────────────────


def test_a_parameter_table_reads_back_and_its_key_follows_its_values(tmp_path):
    rng = np.random.default_rng(7)
    ps = ParameterSet({(MODE, 0): _random_params(rng), (MODE, 1): _random_params(rng)},
                      fallbacks={"*": MODE}, run_offsets={"run-a": {"FTMS": 1.25}}, meta={"code": "test"})  # fmt: skip
    ps.save(tmp_path / "p.parquet")
    back = ParameterSet.load(tmp_path / "p.parquet")
    assert back.key() == ps.key()
    for k, p in ps.params.items():
        np.testing.assert_array_equal(back.params[k].a, p.a)
        np.testing.assert_array_equal(back.params[k].sigma, p.sigma)
    assert back.run_offsets == {"run-a": {"FTMS": 1.25}}
    changed = dict(ps.params)
    a = changed[(MODE, 0)].a.copy()
    a[17] += 1e-9
    changed[(MODE, 0)] = LadderParameters(**{**changed[(MODE, 0)].__dict__, "a": a})
    assert ParameterSet(changed, fallbacks=ps.fallbacks, run_offsets=ps.run_offsets, meta=ps.meta).key() != ps.key()


def test_a_mode_resolves_to_its_own_then_its_fallback_then_every_modes():
    rng = np.random.default_rng(8)
    p, q = _random_params(rng), _random_params(rng)
    ps = ParameterSet({(MODE, ALL_FOLDS): p, ("FTMS/hcd/30", 1): q}, fallbacks={"FTMS/hcd/27": "FTMS/hcd/30"})
    assert ps.resolve(MODE, 0) == (MODE, p)
    assert ps.resolve("FTMS/hcd/30", 1)[1] is q
    assert ps.resolve("FTMS/hcd/27", 1) == ("FTMS/hcd/30", q)
    with pytest.raises(KeyError, match="in fold 0"):
        ps.resolve("FTMS/hcd/30", 0)
    with pytest.raises(KeyError, match="no fallback"):
        ps.resolve("ITMS/cid/35", 0)
    with pytest.raises(KeyError, match="no fallback"):
        ps.resolve("*", 0)
    every = ParameterSet({(MODE, ALL_FOLDS): p}, fallbacks={"*": MODE})
    assert every.resolve("ITMS/cid/35", 0) == (MODE, p)
    assert every.resolve("*", 0) == (MODE, p)


def test_a_context_refuses_parameters_of_another_objective():
    rng = np.random.default_rng(9)
    ps = ParameterSet({(MODE, ALL_FOLDS): _random_params(rng, objective="parity")})
    with pytest.raises(ValueError, match="fitted under 'parity'"):
        LadderContext(parameters=ps, configuration="production")
    with pytest.raises(ValueError, match="parity_offset"):
        LadderContext(parameters=ps, configuration="parity")
    LadderContext(parameters=ps, configuration="parity", parity_offset=ParityOffset((0.0,), (1.0,)))
    with pytest.raises(ValueError, match="window"):
        LadderContext(parameters=None, configuration="production")


# ── a synthetic DDA run ───────────────────────────────────────────────


def _ladder(seq: str):
    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.ions import fragment_ladder

    t, _ = fragment_ladder(parse_proforma(seq), max_fragment_charge=1, return_tensor=False)
    t = t.filter(pa.compute.and_(pa.compute.is_null(t.column("loss_id")),
                                 pa.compute.is_in(t.column("ion_type"), pa.array([1, 4], t.column("ion_type").type))))  # fmt: skip
    L = len(seq)
    it = t.column("ion_type").to_numpy().astype(np.int64)
    pos = t.column("position").to_numpy().astype(np.int64)
    num = np.where(it == 1, pos + 1, L - 1 - pos)
    return it, pos, num, t.column("charge").to_numpy().astype(np.int64), t.column("mz_theoretical").to_numpy()


def _pmz(seq: str, z: int) -> float:
    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.mz import precursor_mz

    return float(precursor_mz(parse_proforma(seq), charge=z))


def _ms2(number, rt, mz, inten, pmz, *, analyzer="FTMS", energy=28.0, lo=150.0, hi=1500.0, iit=50.0):
    order = np.argsort(mz, kind="stable")
    return {
        "scan": number, "level": 2, "rt": rt, "iit": iit, "mz": np.asarray(mz)[order],
        "intensity": np.asarray(inten)[order], "isolation_lower": pmz - 0.8, "isolation_upper": pmz + 0.8,
        "precursor_mz": pmz, "precursor_charge": 2, "precursor_scan": float(number - 1),
        "ms2_isolation_offset": 0.0, "activation_type": "hcd", "analyzer": analyzer,
        "collision_energy": energy, "scan_window_lower": lo, "scan_window_upper": hi,
        "filter_string": f"{analyzer} + p NSI d Full ms2 {pmz:.4f}@hcd{energy:.2f} [{lo:.4f}-{hi:.4f}]",
    }  # fmt: skip


def _ms1(number, rt, pmz, rng):
    mz = np.concatenate([pmz + np.arange(4) * 1.00335 / 2, rng.uniform(360.0, 1240.0, 30)])
    inten = np.concatenate([[1e6, 6e5, 2e5, 5e4], rng.uniform(1e3, 1e5, 30)])
    order = np.argsort(mz)
    return {"scan": number, "level": 1, "rt": rt, "iit": 10.0, "mz": mz[order], "intensity": inten[order],
            "filter_string": "FTMS + p NSI Full ms [350.0000-1250.0000]", "analyzer": "FTMS"}  # fmt: skip


def _run(rng, *, planted_ppm=3.0, skip=(0, 5), extra=None, analyzer2="FTMS", n_noise=60):
    """MS1, MS2 holding PEPTIDE's b/y ladder (all ions but ``skip``, each
    ``planted_ppm`` high) over noise, MS1, MS2 of noise only, MS1."""
    pmz = _pmz(PEPTIDE, 2)
    *_, theo = _ladder(PEPTIDE)
    keep = np.setdiff1d(np.arange(theo.size), skip)
    lad_mz = theo[keep] * (1 + planted_ppm * 1e-6)
    lad_int = 10 ** rng.uniform(4.0, 5.5, keep.size)
    noise = rng.uniform(150.0, 1500.0, n_noise)
    n_int = 10 ** rng.uniform(2.5, 4.5, n_noise)
    mz2 = np.concatenate([lad_mz, noise] + ([extra[0]] if extra else []))
    in2 = np.concatenate([lad_int, n_int] + ([extra[1]] if extra else []))
    scans = [
        _ms1(1, 600.0, pmz, rng),
        _ms2(2, 600.5, mz2, in2, pmz),
        _ms1(3, 601.0, pmz, rng),
        _ms2(4, 601.5, rng.uniform(150.0, 1500.0, n_noise), 10 ** rng.uniform(2.5, 4.5, n_noise), pmz,
             analyzer=analyzer2),
        _ms1(5, 602.0, pmz, rng),
    ]  # fmt: skip
    return with_scan_stats(scans), pmz


def _targets(pmz):
    return pa.Table.from_pylist(
        [
            {"target_id": 1, "modified_sequence": PEPTIDE, "precursor_charge": 2, "precursor_mz": pmz,
             "rt_center": 601.0, "rt_start": 590.0, "rt_end": 610.0, "precursor_id": 11, "peptide_id": 21,
             "is_decoy": False, "decoy_set": None},
            {"target_id": 2, "modified_sequence": DECOY, "precursor_charge": 2, "precursor_mz": pmz,
             "rt_center": 601.0, "rt_start": 590.0, "rt_end": 610.0, "precursor_id": 12, "peptide_id": 22,
             "is_decoy": True, "decoy_set": 1},
        ],
        schema=XIC_TARGET_TABLE,
    )  # fmt: skip


def _bundle(tmp_path: Path, scans, name="run") -> Path:
    return write_bundle_manifest(write_bundle(tmp_path, name, scans, acquisition={"analyzers": ["FTMS"]},
                                              row_group_size=13))  # fmt: skip


def _expected_e(scan: dict, seq: str, z: int, params: LadderParameters, mu_run: float, g_bin: int):
    """E of ``seq`` in ``scan`` recomputed from the scan's own points, as the
    prototype's ion step and llr do it (nearest by |x − μ_run|, which is the
    raw nearest when μ_run is 0)."""
    it, pos, num, fz, theo = _ladder(seq)
    mz, inten = scan["mz"], scan["intensity"]
    lo, hi = scan["scan_window_lower"], scan["scan_window_upper"]
    pct = (np.argsort(np.argsort(inten, kind="stable"), kind="stable") + 1) / mz.size
    total = 0.0
    W = params.window_ppm
    for k in range(theo.size):
        if theo[k] < lo or theo[k] > hi:
            continue
        x = (mz - theo[k]) / theo[k] * 1e6
        cand = np.flatnonzero(np.abs(x) <= 30.0)
        cls = _proto_class([seq], np.array([len(seq)]), np.array([z]), np.array([it[k]]), np.array([num[k]]),
                           np.array([fz[k]]))  # fmt: skip
        if cand.size == 0:
            total += float(np.log1p(-np.clip(1 / (1 + np.exp(-(params.a[cls] + params.beta[g_bin]))), 1e-3, 0.98))[0])
            continue
        j = cand[np.lexsort((mz[cand], np.abs(x[cand] - mu_run)))[0]]
        e = x[j] - mu_run
        sh = theo[k] + SHIFTS * SPACING / fz[k]
        hits = sum(bool(np.any(np.abs((mz - s) / s * 1e6) <= 20.0)) for s in sh)
        total += float(_proto_llr(np.array([inten[j]]), np.array([pct[j]]), np.array([hits]), np.array([e]),
                                  cls, np.array([g_bin]), W, {**_proto_params(params), "mu": 0.0},
                                  selected=params.objective == "production")[0])  # fmt: skip
    return total / np.log(10)


def _params_set(rng, **kw) -> ParameterSet:
    return ParameterSet({(MODE, ALL_FOLDS): _random_params(rng, **kw)})


def _get(result, name) -> pa.Table:
    return result.table(name)


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    rng = np.random.default_rng(11)
    scans, pmz = _run(rng)
    root = tmp_path_factory.mktemp("ladder")
    return _bundle(root, scans), scans, pmz


def _sorted(t: pa.Table) -> pa.Table:
    keys = [("query", "ascending"), ("scan", "ascending")]
    if "channel" in t.column_names:
        keys += [("channel", "ascending")]
        if "point_index" in t.column_names:
            keys += [("point_index", "ascending")]
    return t.sort_by(keys)


def test_e_is_recomputed_from_the_runs_own_points(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(12)
    ps = _params_set(rng)
    result = score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major", per_ion=True)
    ev = _sorted(_get(result, "ladder_evidence"))
    assert ev.num_rows == 4  # two queries × two MS2 scans
    rows = ev.to_pylist()
    by = {(r["target_id"], r["scan"]): r for r in rows}
    scan_of = {s["scan"]: s for s in scans}
    for (tid, scan), r in by.items():
        seq = PEPTIDE if tid == 1 else DECOY
        assert r["mode"] == MODE and r["parameter_mode"] == MODE
        assert r["g_source"] == "scan" and r["mu_source"] == "given" and r["mu_run"] == 0.0
        s = scan_of[scan]
        g = np.log10(max(s["tic"] * s["iit"] / 1000.0, 1.0))
        assert r["g"] == pytest.approx(g, abs=1e-12)
        want = _expected_e(s, seq, 2, ps.params[(MODE, ALL_FOLDS)], 0.0, int(r["g_bin"]))
        assert r["evidence"] == pytest.approx(want, abs=1e-9), (tid, scan)
    n_ions = _ladder(PEPTIDE)[-1].size
    target_hit = by[(1, 2)]
    assert target_hit["n_ions"] == n_ions and target_hit["n_in_range"] <= n_ions
    assert target_hit["n_matched"] >= n_ions - 2 - 1  # every planted ion in range (one may sit below 150 Th)
    assert target_hit["n_tight"] == target_hit["n_matched"] or target_hit["n_tight"] >= n_ions - 3
    assert target_hit["header_match"] == 1
    ions = _get(result, "ladder_ions")
    assert ions.num_rows == int(sum(r["n_in_range"] for r in rows))
    per = ions.group_by(["query", "scan"]).aggregate([("llr", "sum")]).to_pylist()
    for p in per:
        r = next(x for x in rows if x["query"] == p["query"] and x["scan"] == p["scan"])
        assert p["llr_sum"] / np.log(10) == pytest.approx(r["evidence"], abs=1e-9)


def test_a_planted_ladder_stands_out_from_chance(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(13)
    # π high for every class: a matched ladder is evidence, a missing one is not.
    p = _random_params(rng)
    p = LadderParameters(**{**p.__dict__, "a": np.full(360, 1.5), "beta": np.zeros(6), "kappa": np.ones(360),
                            "f_real": np.ones(10), "f_null": np.ones(10), "sigma": np.full(11, 3.0), "mu": 0.0})  # fmt: skip
    ps = ParameterSet({(MODE, ALL_FOLDS): p})
    ev = _sorted(_get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major"), "ladder_evidence"))
    e = {(r["target_id"], r["scan"]): r["evidence"] for r in ev.to_pylist()}
    assert e[(1, 2)] > 10.0
    assert e[(1, 2)] > e[(2, 2)] + 10.0  # the decoy shares b1/y-end ions at most
    assert e[(1, 4)] < 0.0 and e[(2, 4)] < 0.0


@pytest.mark.parametrize("workers", [1, 2])
def test_every_layout_gives_the_same_rows(planted, tmp_path, workers):
    from constellation.massspec.precursor_major import build_precursor_major

    bundle, scans, pmz = planted
    rng = np.random.default_rng(14)
    ps = _params_set(rng)
    want = None
    try:
        build_precursor_major(bundle)
    except FileExistsError:
        pass
    for layout in ("scan_major", "precursor_major"):
        r = score_ladder(bundle, _targets(pmz), ps, mu_run=0.5, layout=layout, workers=workers, per_ion=True,
                         work_dir=tmp_path / f"{layout}-{workers}")  # fmt: skip
        got = (_sorted(_get(r, "ladder_evidence")), _sorted(_get(r, "ladder_ions")))
        if want is None:
            want = got
        else:
            assert got[0].equals(want[0]) and got[1].equals(want[1]), layout


def test_selection_differs_between_parity_and_production(tmp_path):
    # One ion with two candidates, at −1 and +7 ppm raw, under an offset of
    # +6 ppm and W = 5: parity takes the raw nearest (−1, e = −7, unmatched);
    # production the nearest after the offset (+7, e = +1, matched).
    rng = np.random.default_rng(15)
    *_, theo = _ladder(PEPTIDE)
    k = theo.size // 2
    t = theo[k]
    scans, pmz = _run(rng, skip=(k,), extra=(np.array([t * (1 - 1e-6), t * (1 + 7e-6)]), np.array([3e4, 2e4])))
    bundle = _bundle(tmp_path, scans)
    targets = _targets(pmz).slice(0, 1)
    prod = ParameterSet({(MODE, ALL_FOLDS): _random_params(rng, window=5.0)})
    par = ParameterSet({(MODE, ALL_FOLDS): _random_params(rng, window=5.0, objective="parity", mu=0.0)})
    r1 = score_ladder(bundle, targets, prod, mu_run=6.0, layout="scan_major", per_ion=True)
    r2 = score_ladder(bundle, targets, par, parity_offset=ParityOffset((0.0,), (6.0,)), layout="scan_major",
                      per_ion=True)  # fmt: skip
    mz_t = float(t)

    def row(result):
        ions = _get(result, "ladder_ions").to_pylist()
        return next(i for i in ions if i["scan"] == 2 and abs(i["mz_theoretical"] - mz_t) < 1e-9)

    a, b = row(r1), row(r2)
    assert a["error_raw"] == pytest.approx(7.0, abs=1e-6) and a["matched"] and a["error"] == pytest.approx(1.0, abs=1e-6)
    assert b["error_raw"] == pytest.approx(-1.0, abs=1e-6) and not b["matched"]
    assert b["error"] == pytest.approx(float(np.float32(b["error_raw"]) - np.float32(6.0)), abs=0)
    ev = _get(r2, "ladder_evidence").to_pylist()
    assert {r["mu_source"] for r in ev} == {"parity"}


def test_a_mode_the_parameters_lack_is_refused_unless_a_fallback_names_it(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(16)
    other = ParameterSet({("FTMS/hcd/30", ALL_FOLDS): _random_params(rng)})
    with pytest.raises(KeyError, match="FTMS/hcd/28"):
        score_ladder(bundle, _targets(pmz), other, mu_run=0.0, layout="scan_major")
    fallback = ParameterSet(other.params, fallbacks={"*": "FTMS/hcd/30"})
    ev = _get(score_ladder(bundle, _targets(pmz), fallback, mu_run=0.0, layout="scan_major"), "ladder_evidence")
    assert set(ev.column("mode").to_pylist()) == {MODE}
    assert set(ev.column("parameter_mode").to_pylist()) == {"FTMS/hcd/30"}


def test_a_run_measuring_ms2_with_two_analyzers_is_refused(tmp_path):
    rng = np.random.default_rng(17)
    scans, pmz = _run(rng, analyzer2="ITMS")
    bundle = _bundle(tmp_path, scans)
    ps = ParameterSet({(MODE, ALL_FOLDS): _random_params(rng)}, fallbacks={"*": MODE})
    with pytest.raises(ValueError, match="several analyzers"):
        score_ladder(bundle, _targets(pmz), ps, layout="scan_major")


def test_the_runs_offset_comes_from_the_parameters_when_not_given(planted):
    from constellation.massspec.sweep.engine import run_identity

    bundle, scans, pmz = planted
    rng = np.random.default_rng(18)
    p = _random_params(rng)
    none = ParameterSet({(MODE, ALL_FOLDS): p})
    ev = _get(score_ladder(bundle, _targets(pmz), none, layout="scan_major"), "ladder_evidence").to_pylist()
    assert {r["mu_source"] for r in ev} == {"none"} and all(r["mu_run"] is None for r in ev)
    fitted = ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={run_identity(bundle): {"FTMS": 2.5}})
    ev = _get(score_ladder(bundle, _targets(pmz), fitted, layout="scan_major"), "ladder_evidence").to_pylist()
    assert {r["mu_source"] for r in ev} == {"fitted"} and {r["mu_run"] for r in ev} == {2.5}


def test_parity_ignores_an_imputed_injection_time(tmp_path):
    rng = np.random.default_rng(19)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2:
            s.pop("iit")
    bundle = _bundle(tmp_path, scans)
    par = ParameterSet({(MODE, ALL_FOLDS): _random_params(rng, objective="parity")})
    ev = _get(score_ladder(bundle, _targets(pmz), par, parity_offset=ParityOffset((0.0,), (0.0,)),
                           layout="scan_major"), "ladder_evidence").to_pylist()  # fmt: skip
    assert {r["g_bin"] for r in ev} == {2} and all(r["g"] is None for r in ev)


def test_precursor_scores_take_each_querys_best_scan(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(20)
    ps = _params_set(rng)
    ev = _get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major"), "ladder_evidence")
    out = ladder_precursor_scores(ev)
    assert out.num_rows == 2
    best = {}
    for r in ev.to_pylist():
        best[r["precursor_id"]] = max(best.get(r["precursor_id"], -np.inf), r["evidence"])
    for r in out.to_pylist():
        assert r["score"] == best[r["precursor_id"]]
        assert r["engine"].startswith("ladder-evidence:")
        assert r["qvalue"] is None and r["pep"] is None
    assert [r["is_decoy"] for r in out.to_pylist()] == [False, True]


def test_the_outputs_are_stamped(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(21)
    ps = _params_set(rng)
    r = score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major")
    meta = r.metadata["ladder_evidence"]
    assert b"x.massspec.ladder.key" in meta
    import json

    record = json.loads(meta[b"x.massspec.ladder"])
    assert record["context"]["parameters"] == ps.key()
    r2 = score_ladder(bundle, _targets(pmz), ps, mu_run=0.25, layout="scan_major")
    assert r2.metadata["ladder_evidence"][b"x.massspec.ladder.key"] != meta[b"x.massspec.ladder.key"]


def test_a_match_for_a_channel_outside_the_acquired_range_is_not_counted(tmp_path):
    # y1 (147.11 Th) lies below the MS2 scan's 150 Th: its planted point is
    # in the peak list, and the sweep matches it, but the channel was not
    # acquired, so it is out of range and scores 0 (Codex's design review, H3).
    rng = np.random.default_rng(22)
    scans, pmz = _run(rng, skip=())
    bundle = _bundle(tmp_path, scans)
    *_, theo = _ladder(PEPTIDE)
    below = int(np.sum(theo < 150.0))
    assert below >= 1
    ps = _params_set(rng)
    r = score_ladder(bundle, _targets(pmz).slice(0, 1), ps, mu_run=0.0, layout="scan_major", per_ion=True)
    ev = {x["scan"]: x for x in r.table("ladder_evidence").to_pylist()}
    assert ev[2]["n_in_range"] == theo.size - below
    assert ev[2]["n_matched"] == theo.size - below
    ions = r.table("ladder_ions")
    assert pa.compute.min(ions.column("mz_theoretical")).as_py() >= 150.0


def test_an_offset_past_the_raw_tolerance_is_refused(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(23)
    ps = _params_set(rng)
    with pytest.raises(ValueError, match="narrower than the window plus the run's offset"):
        score_ladder(bundle, _targets(pmz), ps, mu_run=12.0, raw_ppm=30.0, layout="scan_major")
    score_ladder(bundle, _targets(pmz), ps, mu_run=12.0, raw_ppm=32.0, layout="scan_major")


def test_targets_without_a_sequence_a_charge_or_a_population_are_refused(planted):
    bundle, scans, pmz = planted
    rng = np.random.default_rng(24)
    ps = _params_set(rng)
    t = _targets(pmz)
    for name in ("modified_sequence", "precursor_charge", "is_decoy"):
        i = t.schema.get_field_index(name)
        bad = t.set_column(i, t.schema.field(name), pa.array([None, None], t.schema.field(name).type))
        with pytest.raises(ValueError, match=name):
            score_ladder(bundle, bad, ps, mu_run=0.0, layout="scan_major")


def test_a_purity_g_is_the_purity_times_the_scans_supply(tmp_path):
    rng = np.random.default_rng(25)
    scans, pmz = _run(rng)
    bundle = _bundle(tmp_path, scans)
    p = _random_params(rng)
    p = LadderParameters(**{**p.__dict__, "g": "purity", "beta": rng.normal(0, 0.5, 12)})
    ps = ParameterSet({(MODE, ALL_FOLDS): p})
    r = score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major")
    rows = r.table("ladder_evidence").to_pylist()
    scan_of = {s["scan"]: s for s in scans}
    assert {x["g_source"] for x in rows} <= {"purity", "scan:unknown", "scan:partial", "scan:incomplete"}
    assert any(x["g_source"] == "purity" for x in rows)
    for x in rows:
        s = scan_of[x["scan"]]
        supply = s["tic"] * s["iit"] / 1000.0
        if x["g_source"] == "purity":
            assert 0.0 < x["purity"] <= 1.0
            assert x["g"] == pytest.approx(np.log10(max(x["purity"] * supply, 1.0)), abs=1e-12)
            assert x["g_bin"] < 6
        else:
            assert x["g"] == pytest.approx(np.log10(max(supply, 1.0)), abs=1e-12)
            assert x["g_bin"] >= 6
    # A purity g needs the window totals: a scan-g parameter set never reads MS1.
    assert r.table("ladder_evidence").num_rows == 4


def test_ion_rows_fit_and_score_end_to_end(tmp_path):
    """Two runs of different folds, their ladders planted +4 and −3 ppm
    off: ion rows from the sweep, the production fit over them, and the
    fitted parameters scoring each run with its held-out offset."""
    from constellation.massspec.search.ladder import fit as F
    from constellation.massspec.search.ladder.scorer import ladder_ion_rows
    from constellation.massspec.sweep.engine import run_identity

    groups, i = {}, 0
    while len(groups) < 2:
        groups.setdefault(F.fold_of(f"pool{i}"), f"pool{i}")
        i += 1
    planted = (4.0, -3.0)
    bundles, files, runs = [], [], []
    for r, ppm in enumerate(planted):
        scans, pmz = _run(np.random.default_rng(20 + r), planted_ppm=ppm, skip=())
        b = _bundle(tmp_path / f"b{r}", scans, name=f"run{r}")
        bundles.append(b)
        files.append(ladder_ion_rows(b, _targets(pmz), tmp_path / f"ions{r}", acquisition_id=r, layout="scan_major"))
        runs.append({"acquisition_id": r, "group": groups[r], "source": run_identity(b), "analyzer": "FTMS"})
    ions = pa.concat_tables([pa.parquet.read_table(f) for f in files])
    assert ions.column("chance_count").null_count == 0
    assert set(ions.column("mode").to_pylist()) == {MODE}
    key = {(a, q, s, t) for a, q, s, t in zip(*(ions.column(c).to_pylist() for c in
                                                   ("acquisition_id", "query", "scan", "target_id")), strict=True)}  # fmt: skip
    pairs = pa.Table.from_pylist([{"acquisition_id": a, "query": q, "scan": s, "target_id": t,
                                   "role": "train" if t == 1 else "null"}
                                  for a, q, s, t in sorted(key) if t == 2 or s == 2])  # fmt: skip
    settings = F.FitSettings(min_train_pairs=1, min_null_cells=1, min_kappa_cells=1, min_anchors=3.0, max_iter=60)
    fit = F.fit_ladder(files, pairs, pa.Table.from_pylist(runs), settings=settings, work_dir=tmp_path / "work")
    ps = fit.parameters
    for r, ppm in enumerate(planted):
        assert ps.offset(runs[r]["source"], "FTMS") == pytest.approx(ppm, abs=0.2)
    for r, b in enumerate(bundles):
        _, pmz = _run(np.random.default_rng(20 + r), planted_ppm=planted[r], skip=())
        ev = _get(score_ladder(b, _targets(pmz), ps, fold=F.fold_of(groups[r]), layout="scan_major"),
                  "ladder_evidence").to_pylist()  # fmt: skip
        assert {e["mu_source"] for e in ev} == {"fitted"}
        best = {t: max(e["evidence"] for e in ev if e["target_id"] == t) for t in (1, 2)}
        assert best[1] > best[2] + 3


def test_ion_rows_stream_from_a_sweep_on_disk(tmp_path, monkeypatch):
    """Codex's review of PR B, H7: on disk, ``ladder_ion_rows`` writes the
    sweep's parts one by one and never reads its whole output into memory
    (``SweepResult.table``); the rows and the stamp are the in-memory run's."""
    from constellation.massspec.search.ladder.scorer import ladder_ion_rows
    from constellation.massspec.sweep.engine import SweepResult

    scans, pmz = _run(np.random.default_rng(20), planted_ppm=4.0, skip=())
    b = _bundle(tmp_path / "b", scans, name="run0")
    mem = pa.parquet.read_table(ladder_ion_rows(b, _targets(pmz), tmp_path / "mem", layout="scan_major"))

    def whole(self, name):
        raise AssertionError("the whole sweep output was read into memory")

    monkeypatch.setattr(SweepResult, "table", whole)
    disk = pa.parquet.read_table(ladder_ion_rows(b, _targets(pmz), tmp_path / "disk", layout="scan_major", workers=2,
                                                 work_dir=tmp_path / "work"))  # fmt: skip
    keys = [(c, "ascending") for c in ("acquisition_id", "query", "scan", "channel", "point_index")]
    assert disk.sort_by(keys).equals(mem.sort_by(keys))
    assert disk.schema.metadata[b"x.massspec.ladder.key"] == mem.schema.metadata[b"x.massspec.ladder.key"]
