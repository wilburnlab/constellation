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

from _ladder_own import own_shifts
from _massspec_fixtures import with_scan_stats, write_bundle, write_bundle_manifest
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderIonReducer,
    LadderParameters,
    LadderScorer,
    ParameterSet,
    ParityOffset,
    ion_classes,
    ion_llr,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from constellation.massspec.search.ladder.model import supply_bins

PEPTIDE = "LVNELTEFAK"
DECOY = "LAFETLENVK"  # its interior reversed: the same mass
MODE = "FTMS/hcd/28"
SHIFTS = np.r_[-23:-3, 4:24].astype(np.float64)
SPACING = 1.000495
# The prototype's bin edges, frozen here rather than read from the code under
# test (Codex's review of PR A, M12), and held to the code's by one test.
INT_EDGES = np.array([2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0])
PCT_EDGES = np.linspace(0.0, 1.0, 11)  # the pilot's own expression: its 0.3 is 0.30000000000000004
POS_EDGES = np.array([0.25, 0.5, 0.75])
G_EDGES = np.array([4.3, 4.7, 5.0, 5.3, 5.6])


# ── the prototype, transcribed ────────────────────────────────────────


def _proto_llr(inten, pct, shift_hits, e, cls, gb, W, prm, *, selected=False, exposed=None):
    """``pool_dda_frag_score.llr``, line for line (its I.inten, I.pct and
    I.shift_hits as arrays); ``selected`` normalizes the Gaussian on ±W, as
    production's selected-channel density does, and ``exposed`` puts the
    hits over the positions acquired instead of the pilot's 40 (D26)."""
    pi = np.clip(1 / (1 + np.exp(-(np.asarray(prm["a_c"])[cls] + np.asarray(prm["beta_g"])[gb]))), 1e-3, 0.98)
    matched = np.abs(e) <= W
    p = (shift_hits + 0.5) / (41 if exposed is None else np.asarray(exposed) + 1)
    rate = -np.log1p(-p) * W / 20.0
    q = np.clip(1 - np.exp(-np.asarray(prm["kappa"])[cls] * rate), 1e-4, 0.98)
    # The pilot's float32 log10, correctly rounded: numpy's float32 kernel
    # differs in its last bit between CPUs (D65), which moved a pinned
    # intensity at an edge from bin 3 to bin 4 on some CI runners.
    inten = np.asarray(inten)
    li = np.log10(np.maximum(inten, 1).astype(np.float64))
    ib = np.clip(np.searchsorted(INT_EDGES, li.astype(inten.dtype) if inten.dtype == np.float32 else li), 0,
                 len(INT_EDGES))  # fmt: skip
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
    exposed = None
    if objective == "production":
        # Production's hits are among the positions acquired (D26): any
        # exposure from h to 40, none at all among them.
        exposed = rng.integers(h, 41)
        exposed[:50], h[:50] = 0, 0
    want = _proto_llr(inten, pct, h, e, cls, gb, W, _proto_params(p), selected=objective == "production",
                      exposed=exposed)  # fmt: skip
    got = ion_llr(p, cls=cls, g_bin=gb, matched=np.abs(e) <= W, error=e, intensity=inten, percentile=pct,
                  chance_count=h, exposed=exposed)  # fmt: skip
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


def test_the_models_edges_are_the_prototypes():
    from constellation.massspec.search.ladder import model

    for name in ("INT_EDGES", "PCT_EDGES", "POS_EDGES", "G_EDGES"):
        np.testing.assert_array_equal(getattr(model, name), globals()[name], err_msg=name)


def test_supply_bins_put_a_missing_g_in_bin_2_and_a_measured_zero_in_bin_0():
    # NaN (missing) and +inf as the prototype's strength_bin; −inf is a
    # measured zero supply, the lowest bin (Codex's review of PR A, M7).
    assert supply_bins(np.array([np.nan, np.inf, -np.inf, 0.0, 4.3, 4.31, 5.6, 9.0])).tolist() == [2, 2, 0, 0, 0, 1, 4,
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
    # Within the fold asked for, held out (k >= 0) or pooled (ALL_FOLDS),
    # never one for the other (D28).
    rng = np.random.default_rng(8)
    p, q = _random_params(rng), _random_params(rng)
    ps = ParameterSet({(MODE, ALL_FOLDS): p, ("FTMS/hcd/30", 1): q}, fallbacks={"FTMS/hcd/27": "FTMS/hcd/30"})
    assert ps.resolve(MODE, ALL_FOLDS) == (MODE, p)
    with pytest.raises(KeyError, match="pooled parameters were fitted on every fold"):
        ps.resolve(MODE, 0)
    assert ps.resolve("FTMS/hcd/30", 1)[1] == q
    assert ps.resolve("FTMS/hcd/27", 1) == ("FTMS/hcd/30", q)
    with pytest.raises(KeyError, match="in fold 0"):
        ps.resolve("FTMS/hcd/30", 0)
    with pytest.raises(KeyError, match="no fallback"):
        ps.resolve("ITMS/cid/35", 0)
    with pytest.raises(KeyError, match="no fallback"):
        ps.resolve("*", 0)
    every = ParameterSet({(MODE, ALL_FOLDS): p}, fallbacks={"*": MODE})
    assert every.resolve("ITMS/cid/35", ALL_FOLDS) == (MODE, p)
    assert every.resolve("*", ALL_FOLDS) == (MODE, p)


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


def _oracle_g_bin(scan: dict) -> int:
    """β's bin of a scan's supply, from its own TIC and injection time and
    the frozen edges (production: no floor; a measured zero supply, −inf,
    the lowest bin, and only a missing one bin 2: Codex's re-review, #16)."""
    with np.errstate(divide="ignore"):
        g = np.log10(scan["tic"] * scan["iit"] / 1000.0)
    if g == -np.inf:
        return 0
    return int(np.searchsorted(G_EDGES, g)) if np.isfinite(g) else 2


def _oracle_percentile(mz: np.ndarray, inten: np.ndarray) -> np.ndarray:
    """(rank + 1) / n, ascending by intensity; of two equal intensities the
    lower m/z ranks above, and of two at one m/z too the earlier stored
    (``sweep.features``' documented rule, recomputed here by a sort of its
    own; Codex's re-review, #16, found the oracle ranking those the other
    way)."""
    order = sorted(range(mz.size), key=lambda i: (inten[i], -mz[i], -i))
    rank = np.empty(mz.size)
    rank[order] = np.arange(mz.size)
    return (rank + 1) / mz.size


def _expected_e(scan: dict, seq: str, z: int, params: LadderParameters, mu_run: float, g_bin: int | None = None,
                *, detail: bool = False):  # fmt: skip
    """E of ``seq`` in ``scan`` recomputed from the scan's own points, as the
    prototype's ion step and llr do it (nearest by |x − μ_run|, which is the
    raw nearest when μ_run is 0); with ``detail`` also each in-range ion's
    (m/z, selected point or None, matched, tight). Only a point of measured
    intensity (finite, above 0) is a candidate or a shadow hit (D22, D27);
    production's chance count is the hits among the shadow positions inside
    the scan's range, over how many are (D26)."""
    it, pos, num, fz, theo = _ladder(seq)
    mz, inten = scan["mz"], scan["intensity"]
    lo, hi = scan["scan_window_lower"], scan["scan_window_upper"]
    pct = _oracle_percentile(mz, inten)
    with np.errstate(invalid="ignore"):
        measured = np.isfinite(inten) & (inten > 0)
    production = params.objective == "production"
    g_bin = _oracle_g_bin(scan) if g_bin is None else g_bin
    total = 0.0
    ions = []
    W = params.window_ppm
    for k in range(theo.size):
        if theo[k] < lo or theo[k] > hi:
            continue
        x = (mz - theo[k]) / theo[k] * 1e6
        cand = np.flatnonzero((np.abs(x) <= 30.0) & measured)
        cls = _proto_class([seq], np.array([len(seq)]), np.array([z]), np.array([it[k]]), np.array([num[k]]),
                           np.array([fz[k]]))  # fmt: skip
        if cand.size == 0:
            total += float(np.log1p(-np.clip(1 / (1 + np.exp(-(params.a[cls] + params.beta[g_bin]))), 1e-3, 0.98))[0])
            ions.append((float(theo[k]), None, False, False))
            continue
        j = cand[np.lexsort((mz[cand], np.abs(x[cand] - mu_run)))[0]]
        e = x[j] - mu_run
        sh = theo[k] + SHIFTS * SPACING / fz[k]
        # A position s is hit by a point in [s − h, s + h], h = 20·s·1e-6,
        # the sweep's m/z interval (the pilot's |ppm| ≤ 20 can differ at
        # its last bit: Codex's second re-review of PR A, M).
        hit = np.array([bool(np.any((mz[measured] >= s - 20.0 * s * 1e-6) & (mz[measured] <= s + 20.0 * s * 1e-6)))
                        for s in sh])  # fmt: skip
        inside = (sh >= lo) & (sh <= hi)
        # A position on the ion's own isotopes is neither a hit nor exposed
        # (§1.3), from the independent oracle; the pilot's parity count keeps
        # every position, own isotopes among them (the parity sweep's
        # ``exclude_own=False``, D50).
        if production:
            mine = own_shifts(seq, int(it[k]), int(num[k]), int(fz[k]), float(theo[k]))
            other = ~np.isin(SHIFTS, sorted(mine))
            hit, inside = hit & other, inside & other
        hits = int((hit & inside).sum()) if production else int(hit.sum())
        total += float(_proto_llr(np.array([inten[j]]), np.array([pct[j]]), np.array([hits]), np.array([e]),
                                  cls, np.array([g_bin]), W, {**_proto_params(params), "mu": 0.0},
                                  selected=production, exposed=[int(inside.sum())] if production else None)[0])  # fmt: skip
        ions.append((float(theo[k]), int(j), bool(abs(e) <= W), bool(np.min(np.abs(x[cand])) <= 10.0)))
    return (total / np.log(10), ions) if detail else total / np.log(10)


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
        g = np.log10(s["tic"] * s["iit"] / 1000.0)
        assert r["g"] == pytest.approx(g, abs=1e-12)
        assert r["g_bin"] == _oracle_g_bin(s)
        want, detail = _expected_e(s, seq, 2, ps.params[(MODE, ALL_FOLDS)], 0.0, detail=True)
        assert r["evidence"] == pytest.approx(want, abs=1e-9), (tid, scan)
        assert r["n_in_range"] == len(detail)
        assert r["n_matched"] == sum(d[2] for d in detail) and r["n_tight"] == sum(d[3] for d in detail)
    n_ions = _ladder(PEPTIDE)[-1].size
    target_hit = by[(1, 2)]
    assert target_hit["n_ions"] == n_ions and target_hit["n_in_range"] <= n_ions
    assert target_hit["n_matched"] >= n_ions - 2 - 1  # every planted ion in range (one may sit below 150 Th)
    assert target_hit["n_tight"] == target_hit["n_matched"] or target_hit["n_tight"] >= n_ions - 3
    assert target_hit["header_match"] == 1
    ions = _get(result, "ladder_ions")
    assert ions.num_rows == int(sum(r["n_in_range"] for r in rows))
    # Each ion's selected point, by its id, and an empty cell's nulls.
    for ion in ions.to_pylist():
        seq = PEPTIDE if ion["target_id"] == 1 else DECOY
        _, detail = _expected_e(scan_of[ion["scan"]], seq, 2, ps.params[(MODE, ALL_FOLDS)], 0.0, detail=True)
        want = next(d for d in detail if abs(d[0] - ion["mz_theoretical"]) < 1e-9)
        assert ion["point_index"] == want[1] and ion["matched"] == want[2]
        if want[1] is None:
            assert all(ion[k] is None for k in ("mz_observed", "error_raw", "intensity", "percentile", "error"))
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


def test_e_is_recomputed_where_intensities_tie(tmp_path):
    # Every planted ion and some noise at one intensity: the percentile's tie
    # rule decides the bins (Codex's review of PR A, M12).
    rng = np.random.default_rng(31)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2:
            s["intensity"] = np.where(np.arange(s["mz"].size) % 2 == 0, 2e4, s["intensity"])
    bundle = _bundle(tmp_path, scans)
    ps = _params_set(rng)
    ev = score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major").table("ladder_evidence")
    scan_of = {s["scan"]: s for s in scans}
    for r in ev.to_pylist():
        seq = PEPTIDE if r["target_id"] == 1 else DECOY
        want = _expected_e(scan_of[r["scan"]], seq, 2, ps.params[(MODE, ALL_FOLDS)], 0.0)
        assert r["evidence"] == pytest.approx(want, abs=1e-9)


SHARED_SEQ = "FIEAYEYGYANWKKDE"  # its y and b ions at 1878.854 / 1878.870 Th, 8.1 ppm apart


@pytest.fixture(scope="module")
def layout_run(tmp_path_factory):
    """Two copies of the planted run (MS2 isolating 250–850 Th, one scan
    whose range excludes the ladder), each MS2 holding duplicate points near
    an ion and a point two ions of ``SHARED_SEQ`` select: what the layouts,
    workers, shards, spills and chunks must agree on."""
    from constellation.massspec.precursor_major import build_precursor_major

    rng = np.random.default_rng(41)
    scans, pmz = _run(rng)
    scans = scans + [dict(s, scan=s["scan"] + 5, rt=s["rt"] + 3.0) for s in scans]
    a = _ladder(PEPTIDE)[-1][6]
    for s in scans:
        if s["level"] == 2:
            s["isolation_lower"], s["isolation_upper"] = 250.0, 850.0
            s["scan_window_lower"] = 100.0 if s["scan"] != 9 else 1300.0
            s["scan_window_upper"] = 2500.0
            mz = np.r_[s["mz"], a, a, a + 4.00198, a * 1.000004, 1878.85447073438]
            inten = np.r_[s["intensity"], 1e4, 2e4, 2e4, 2e4, 3e4]
            o = np.argsort(mz, kind="stable")
            s.update(mz=mz[o], intensity=inten[o])
    root = tmp_path_factory.mktemp("layouts")
    bundle = _bundle(root, scans)
    build_precursor_major(bundle)
    seqs = [PEPTIDE, "PEPTIDE", "PEPTIDEK", DECOY, "AAAPEPTIDEK", "AAAAGGGGGK", "KPEPTIDE", SHARED_SEQ, "GGPDEK",
            "PEPTIDER", "ACDEEFGHK", "PEPTLDEK"]  # fmt: skip
    targets = pa.Table.from_pylist(
        [{"target_id": i, "modified_sequence": x, "precursor_charge": 3 if x == SHARED_SEQ else 2 + (i % 3 == 2),
          "is_decoy": i % 2 == 1, "precursor_id": 100 + i} for i, x in enumerate(seqs)], schema=XIC_TARGET_TABLE)  # fmt: skip
    return bundle, targets, root


def test_every_layout_gives_the_same_rows(layout_run):
    """One in-memory baseline; both layouts, one and two workers, a spill at
    one row, many shards, units and reduce buckets, chunks of one query: the
    scorer's and the fit's rows the same (Codex's review of PR A, M13)."""
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import run_identity, sweep
    from constellation.massspec.sweep.windows import window_totals, with_ms1_brackets

    bundle, targets, root = layout_run
    rng = np.random.default_rng(42)
    p = _random_params(rng)
    p = LadderParameters(**{**p.__dict__, "g": "purity", "beta": rng.normal(0, 0.5, 12)})
    ps = ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={run_identity(bundle): {"FTMS": 2.0}})
    plan = with_ms1_brackets(compile_queries(targets, levels=[1, 2], channels=ChannelSettings.for_ladder()), bundle)
    totals = window_totals(bundle, isolation=plan.isolation)
    configs = [("scan_major", 1, 1 << 30, False, 12), ("scan_major", 1, 1, False, 1),
               ("scan_major", 2, 100000, True, 2), ("precursor_major", 1, 100000, True, 2),
               ("precursor_major", 2, 100000, True, 1)]  # fmt: skip
    for fit in (False, True):
        base = None
        for n, (layout, workers, memory_rows, disk, chunk) in enumerate(configs):
            st = ladder_sweep_settings(purity=True, shadow_cells="eligible" if fit else "matched",
                                       memory_rows=memory_rows, shard_rows=100, run_rows=55, run_row_group_rows=30,
                                       reduce_rows=310 if disk or memory_rows == 1 else 100000, unit_cells=350,
                                       batch_cells=250, block_rows=100)  # fmt: skip
            if fit:
                red = LadderIonReducer(LadderContext(window=20.0, supply="purity"), totals, max_queries=chunk)
            else:
                red = LadderScorer(LadderContext(parameters=ps), totals, per_ion=True, max_queries=chunk)
            r = sweep(bundle, plan, st, reducers=[red], layout=layout, workers=workers,
                      work_dir=root / f"w{int(fit)}{n}" if disk else None, spill_dir=root / f"s{int(fit)}{n}")  # fmt: skip
            names = ["ladder_ions"] if fit else ["ladder_evidence", "ladder_ions"]
            # The configuration did what it is here for (Codex's re-review,
            # #16): a spill at one row spilled, and a run on disk wrote its
            # outputs in several parts (shards, units, reduce buckets).
            if memory_rows == 1:
                assert r.work is not None and all(len(r.parts.get(name, [])) > 1 for name in names)
            if disk:
                assert r.work is not None and all(len(r.parts[name]) > 1 for name in names), (layout, workers)
            got = {name: _sorted(r.table(name)) for name in names}
            if base is None:
                base = got
                if not fit:
                    ev = got["ladder_evidence"]
                    assert ev.num_rows > 10 and pa.compute.max(ev.column("n_shared")).as_py() >= 2
                    assert set(ev.column("mu_run").to_pylist()) == {2.0}
                else:
                    ions = got["ladder_ions"]
                    assert ions.num_rows > 100 and ions.column("llr").null_count == ions.num_rows
                    # Every cell of a fit has its chance count and exposure.
                    for col in ("chance_count", "shadow_exposed", "shadow_exposed_hits"):
                        assert ions.column(col).null_count == 0, col
                continue
            for name in names:
                assert got[name].equals(base[name]), (fit, layout, workers, memory_rows, name)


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
    # No offset: the 0 applied is recorded as 0 (Codex's review of PR A, L1).
    assert {r["mu_source"] for r in ev} == {"none"} and {r["mu_run"] for r in ev} == {0.0}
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
        assert r["engine"].startswith("ladder-evidence/v5/pooled:")
        assert r["qvalue"] is None and r["pep"] is None
    assert {r["precursor_id"]: r["is_decoy"] for r in out.to_pylist()} == {11: False, 12: True}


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
    with pytest.raises(ValueError, match="narrower than the tight window"):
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


# ── Codex's re-review of PR B: the scorer's side (#6, #7, #9) ─────────


def _two_folds(rng, **meta) -> ParameterSet:
    return ParameterSet({(MODE, 0): _random_params(rng), (MODE, 1): _random_params(rng)}, meta=meta)


def test_a_mode_the_fit_skipped_is_refused_not_borrowed(planted):
    # The fit skipped FTMS/hcd/28 in fold 0 and every other mode falls back
    # to FTMS/HCD/35: the skipped pairs are not scored by the fallback.
    bundle, scans, pmz = planted
    rng = np.random.default_rng(40)
    other = "FTMS/HCD/35"
    ps = ParameterSet({(other, 0): _random_params(rng), (other, 1): _random_params(rng)}, fallbacks={"*": other},
                      meta={"plan": {f"{MODE}|0": {"status": "skipped", "fitted_as": None, "reason": "too few"}}})  # fmt: skip
    with pytest.raises(KeyError, match="skipped"):
        score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, fold=0, layout="scan_major")
    ev = _get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, fold=1, layout="scan_major"), "ladder_evidence")
    assert set(ev.column("parameter_mode").to_pylist()) == {other}


def test_the_parameter_mode_reported_is_the_one_fitted(planted):
    # A reference mode's parameters stand under the scan's mode, with
    # extra["fitted_as"] naming the mode they were fitted as.
    bundle, scans, pmz = planted
    rng = np.random.default_rng(41)
    ref = LadderParameters(**{**_random_params(rng).__dict__, "extra": {"fitted_as": "FTMS/HCD/35"}})
    ps = ParameterSet({(MODE, ALL_FOLDS): ref})
    ev = _get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major"), "ladder_evidence")
    assert set(ev.column("mode").to_pylist()) == {MODE}
    assert set(ev.column("parameter_mode").to_pylist()) == {"FTMS/HCD/35"}


def test_a_known_run_is_scored_in_its_own_fold(planted):
    from constellation.massspec.sweep.engine import run_identity

    bundle, scans, pmz = planted
    rng = np.random.default_rng(42)
    runs = {"7": {"source": run_identity(bundle), "analyzer": "FTMS", "fold": 1}}
    ps = _two_folds(rng, runs=runs)
    implied = _get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, layout="scan_major"), "ladder_evidence")
    given = _get(score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, fold=1, layout="scan_major"), "ladder_evidence")
    assert set(implied.column("fold").to_pylist()) == {1}
    assert implied.column("evidence").to_pylist() == given.column("evidence").to_pylist()
    # Fold 0's parameters were trained on this run.
    with pytest.raises(ValueError, match="is in fold 1"):
        score_ladder(bundle, _targets(pmz), ps, mu_run=0.0, fold=0, layout="scan_major")
    # A run the parameters do not know needs its fold.
    stranger = _two_folds(rng, runs={"7": {"source": "another", "analyzer": "FTMS", "fold": 1}})
    with pytest.raises(ValueError, match="unknown to these parameters"):
        score_ladder(bundle, _targets(pmz), stranger, mu_run=0.0, layout="scan_major")
    assert set(_get(score_ladder(bundle, _targets(pmz), stranger, mu_run=0.0, fold=0, layout="scan_major"),
                    "ladder_evidence").column("fold").to_pylist()) == {0}  # fmt: skip


def test_ion_rows_are_written_part_by_part_each_with_the_full_stamp(tmp_path, monkeypatch):
    import json

    from constellation.massspec.search.ladder.scorer import ladder_ion_rows
    from constellation.massspec.sweep.engine import SweepResult, run_identity

    scans, pmz = _run(np.random.default_rng(43), planted_ppm=4.0, skip=())
    b = _bundle(tmp_path / "b", scans, name="run0")
    swapped = _targets(pmz)
    swapped = swapped.set_column(0, "target_id", pa.array([2, 1], swapped.column("target_id").type))
    other = ladder_ion_rows(b, swapped, tmp_path / "swapped", layout="scan_major")

    def one_file(self, name, path, **kw):
        raise AssertionError("a sweep on disk was consolidated into one file")

    monkeypatch.setattr(SweepResult, "write", one_file)
    out = ladder_ion_rows(b, _targets(pmz), tmp_path / "ions", layout="scan_major", workers=2,
                          work_dir=tmp_path / "work")  # fmt: skip
    files = sorted(out.glob("part-*.parquet"))
    assert files
    keys = set()
    for f in files:
        meta = pa.parquet.read_schema(f).metadata
        rec = json.loads(meta[b"x.massspec.ladder"])
        assert rec["run"] == run_identity(b) and rec["analyzer"] == "FTMS" and rec["acquisition_id"] == 0
        assert rec["context"]["window_ppm"] == 20.0 and rec["context"]["g"] == "scan" and rec["raw_ppm"] == 30.0
        assert rec["targets"] and rec["channels"]["ion_types"]
        keys.add(meta[b"x.massspec.ladder.key"])
    assert len(keys) == 1
    # Other targets under the same queries are another extraction.
    assert pa.parquet.read_schema(next(other.glob("part-*.parquet"))).metadata[b"x.massspec.ladder.key"] not in keys


def test_scoring_fold_takes_a_fold_exactly():
    """A run's fold is checked as resolve checks it (Codex's second re-review
    of PR A, E): a float or bool fold is refused, not truncated."""

    ps = _params_set(np.random.default_rng(5))
    for bad in (0.99, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            ps.scoring_fold(bad, "run", "FTMS")


def test_parameters_that_know_runs_need_the_runs_identity(planted):
    """D47 as widened on PR B: parameters that know runs (``meta["runs"]``)
    look each run's fold up by its identity, so a scorer with them joins by
    run, even with ``mu_run`` given; without the identity the sweep is
    refused, not scored as an unknown run in a fold trained on it."""
    from constellation.massspec.search.ladder import LadderContext, LadderScorer, ladder_sweep_settings
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import joins_by_run, run_identity, sweep

    bundle, scans, pmz = planted
    rng = np.random.default_rng(44)
    ps = _two_folds(rng, runs={"7": {"source": run_identity(bundle), "analyzer": "FTMS", "fold": 1}})
    ctx = LadderContext(parameters=ps, mu_run=0.0, mu_source="given")
    assert ctx.needs_run and joins_by_run(LadderScorer(ctx))
    assert not LadderContext(parameters=_two_folds(rng), mu_run=0.0, mu_source="given").needs_run

    class _Blind(LadderScorer):
        joins_by_run = False

    plan = compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())
    with pytest.raises(ValueError, match="but the sweep read none"):
        sweep(bundle, plan, ladder_sweep_settings(), reducers=[_Blind(ctx)])
