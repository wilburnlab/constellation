"""Regression tests for Codex's review of the ladder scorer (PR A, 2026-12-25;
ladder-evidence plan §3.7, D8 onwards). Each fails on the code before its fix
(5833f25): the probes of the review, made into assertions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _massspec_fixtures import with_scan_stats
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderIonReducer,
    LadderParameters,
    LadderScorer,
    ParameterSet,
    ParityOffset,
    ion_llr,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from test_massspec_search_ladder import (
    MODE,
    PEPTIDE,
    _bundle,
    _ladder,
    _ms2,
    _pmz,
    _random_params,
    _run,
    _targets,
)

E, I = "ladder_evidence", "ladder_ions"
DATA = Path(__file__).parent / "data" / "ladder_pilot"


def _ps(p: LadderParameters, **kw) -> ParameterSet:
    return ParameterSet({(MODE, ALL_FOLDS): p}, **kw)


def _purity_params(rng, **kw) -> LadderParameters:
    p = _random_params(rng, **kw)
    return replace(p, g="purity", beta=np.arange(12) / 2)


def _target(seq: str, z: int = 2, **kw) -> pa.Table:
    row = {"target_id": 1, "modified_sequence": seq, "precursor_charge": z, "is_decoy": False, **kw}
    return pa.Table.from_pylist([row], schema=XIC_TARGET_TABLE)


def _sc(bundle, targets, ps, **kw):
    return score_ladder(bundle, targets, ps, layout="scan_major", per_ion=True, **kw)


def _one_scan(tmp_path: Path, name: str, points, intensities=None, *, pmz: float, lo=100.0, hi=1500.0, tic=1e6):
    points = np.asarray(points, np.float64)
    if intensities is None:
        intensities = np.full(points.size, 1e4)
    s = _ms2(2, 600.0, points, np.asarray(intensities, np.float64), pmz, lo=lo, hi=hi)
    s["tic"] = tic
    return _bundle(tmp_path, [s], name)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = np.random.default_rng(101)
    scans, pmz = _run(rng)
    return _bundle(tmp_path_factory.mktemp("review"), scans), scans, pmz


# ── H1: the analyzer check on every path ───────────────────────────────


def test_a_mixed_analyzer_run_is_refused_whatever_gives_the_offset(tmp_path):
    rng = np.random.default_rng(1)
    mixed = _bundle(tmp_path, _run(rng, analyzer2="ITMS")[0], "mixed")
    pmz = _pmz(PEPTIDE, 2)
    t = _targets(pmz).slice(0, 1)
    prod = _ps(_random_params(rng), fallbacks={"*": MODE})
    par = _ps(_random_params(rng, objective="parity"), fallbacks={"*": MODE})
    with pytest.raises(ValueError, match="several analyzers"):
        _sc(mixed, t, prod, mu_run=0.0)
    with pytest.raises(ValueError, match="several analyzers"):
        _sc(mixed, t, par, parity_offset=ParityOffset((0.0,), (0.0,)))
    # The fit's reducer too.
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    plan = compile_queries(t, levels=[2], channels=ChannelSettings.for_ladder())
    fit = LadderIonReducer(LadderContext(window=20.0, supply="scan"))
    with pytest.raises(ValueError, match="several analyzers"):
        sweep(mixed, plan, ladder_sweep_settings(shadow_cells="eligible"), reducers=[fit])


def test_a_run_naming_its_analyzer_on_some_scans_only_is_refused(tmp_path):
    rng = np.random.default_rng(2)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2 and s["scan"] == 4:
            s["analyzer"] = None
    b = _bundle(tmp_path, scans)
    with pytest.raises(ValueError, match="some MS2 scans"):
        _sc(b, _targets(pmz).slice(0, 1), _ps(_random_params(rng), fallbacks={"*": MODE}), mu_run=0.0)


# ── H2: the parsed sequence ─────────────────────────────────────────────


def test_a_proforma_annotation_does_not_change_the_ladder(tmp_path):
    from constellation.massspec.sweep import ChannelSettings, compile_queries

    rng = np.random.default_rng(3)
    seq0 = "KM[Oxidation]PEPTIDEK"
    pmz = _pmz(seq0, 2)
    plan = compile_queries(_target(seq0), levels=[2], channels=ChannelSettings.for_ladder())
    b = _one_scan(tmp_path, "mod", plan.fragments.mz, pmz=pmz)
    ps = _ps(_random_params(rng))
    out = {}
    for seq in (seq0, "KM[Oxidation|INFO:x/y]PEPTIDEK"):
        r = _sc(b, _target(seq), ps, mu_run=0.0)
        ions = r.table(I).to_pylist()
        out[seq] = (r.table(E).column("evidence").to_pylist(),
                    sorted((i["ion_type"], i["ion_number"], i["ion_class"]) for i in ions))  # fmt: skip
    a, c = out.values()
    assert a == c
    assert max(n for _, n, _ in a[1]) == 9  # ten residues: y1..y9


# ── H3 and M7: the purity's isotopes and the supply ─────────────────────


def _envelope_run(tmp_path, seq, z, name, *, ms1_points=None):
    from constellation.massspec.sweep import ChannelSettings, compile_queries

    t = _target(seq, z)
    plan = compile_queries(t, levels=[1, 2], channels=ChannelSettings.for_ladder())
    m = float(plan.precursor_mz[0])
    env = plan.isolation_envelope
    mz1 = np.sort(np.r_[m - 0.25, env.mz]) if ms1_points is None else np.asarray(ms1_points)
    in1 = np.r_[1e6, np.full(env.mz.size, 1e6 / env.mz.size)] if ms1_points is None else np.full(mz1.size, 3e5)
    ms1 = {"level": 1, "mz": mz1, "intensity": in1, "iit": 50.0, "analyzer": "FTMS", "scan_window_lower": 100.0,
           "scan_window_upper": 2000.0, "filter_string": "FTMS + p NSI Full ms [100.0000-2000.0000]"}  # fmt: skip
    ms2 = _ms2(2, 600.5, plan.fragments.mz, np.full(plan.fragments.n, 1e5), m)
    ms2.update(isolation_lower=m - 5.0, isolation_upper=m + 5.0, precursor_charge=z)
    scans = with_scan_stats([dict(ms1, scan=1, rt=600.0), ms2, dict(ms1, scan=3, rt=601.0)])
    return _bundle(tmp_path, scans, name), t, m


def test_the_default_ms1_channels_cover_the_envelope(tmp_path):
    from constellation.massspec.sweep import ChannelSettings

    rng = np.random.default_rng(4)
    b, t, _ = _envelope_run(tmp_path, "LVNELTEFAKLVNELTEFAK", 3, "wide")
    pu = _ps(_purity_params(rng))
    default = _sc(b, t, pu).table(E).to_pylist()
    wide = _sc(b, t, pu, channels=ChannelSettings.for_ladder(12)).table(E).to_pylist()
    assert [r["g_source"] for r in default] == ["purity"]
    assert default[0]["purity"] == pytest.approx(wide[0]["purity"], abs=1e-12)
    assert default[0]["evidence"] == pytest.approx(wide[0]["evidence"], abs=1e-9)
    # A plan given too few isotopes says so, even where the purity is null.
    short = _sc(b, t, pu, channels=ChannelSettings.for_ladder(6)).table(E).to_pylist()
    assert short[0]["purity_complete"] is False and short[0]["g_source"] == "scan:incomplete"


def test_a_subunit_supply_keeps_its_logarithm(tmp_path):
    rng = np.random.default_rng(5)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2:
            s["tic"] = 1.0  # TIC·iit = 1 × 0.05 s
    b = _bundle(tmp_path, scans)
    ev = _sc(b, _targets(pmz).slice(0, 1), _ps(_random_params(rng)), mu_run=0.0).table(E).to_pylist()
    assert [r["g"] for r in ev] == pytest.approx([np.log10(0.05)] * len(ev), abs=1e-12)
    assert {r["g_bin"] for r in ev} == {0}


def test_a_missing_tic_is_missing_and_not_an_incomplete_purity(tmp_path):
    rng = np.random.default_rng(6)
    scans, pmz = _run(rng)
    for s in scans:
        if s["level"] == 2:
            s["tic"] = np.nan
    b = _bundle(tmp_path, scans)
    ev = _sc(b, _targets(pmz).slice(0, 1), _ps(_purity_params(rng))).table(E).to_pylist()
    assert {r["g_source"] for r in ev} == {"missing"}
    assert all(r["g"] is None for r in ev) and {r["g_bin"] for r in ev} == {6 + 2}


def test_a_measured_zero_purity_is_minus_infinity_in_bin_0(tmp_path):
    rng = np.random.default_rng(7)
    seq, z = PEPTIDE, 2
    m = _pmz(seq, z)
    # MS1 holds a point inside the window but none of the precursor's.
    b, t, _ = _envelope_run(tmp_path, seq, z, "zero", ms1_points=[m + 0.35])
    ev = _sc(b, t, _ps(_purity_params(rng))).table(E).to_pylist()
    assert [r["g_source"] for r in ev] == ["purity"]
    assert ev[0]["purity"] == 0.0 and ev[0]["g"] == -np.inf and ev[0]["g_bin"] == 0


def test_the_parity_objective_has_no_purity_g():
    rng = np.random.default_rng(8)
    with pytest.raises(ValueError, match="parity"):
        _purity_params(rng, objective="parity")
    with pytest.raises(ValueError, match="parity"):
        LadderContext(configuration="parity", window=20.0, supply="purity", parity_offset=ParityOffset((0.0,), (0.0,)))


# ── H4: the stage key ───────────────────────────────────────────────────


def _key(result) -> bytes:
    return result.metadata[E][b"x.massspec.ladder.key"]


def test_the_stage_key_covers_targets_acquisition_offset_and_outputs(run, tmp_path):
    from constellation.massspec.sweep.engine import run_identity

    bundle, scans, pmz = run
    rng = np.random.default_rng(9)
    p = _random_params(rng)
    ps = _ps(p)
    t = _targets(pmz)
    base = _sc(bundle, t.slice(0, 1), ps, mu_run=0.0)
    assert _key(base) != _key(_sc(bundle, t.slice(1, 1), ps, mu_run=0.0))
    assert _key(base) != _key(_sc(bundle, t.slice(0, 1), ps, mu_run=0.0, acquisition_id=99))
    assert _key(base) != _key(score_ladder(bundle, t.slice(0, 1), ps, mu_run=0.0, layout="scan_major"))
    # Two runs, one parameter set, offsets +2 and −2 found for them.
    other = _bundle(tmp_path, _run(np.random.default_rng(10), planted_ppm=2.0)[0], "other")
    fitted = _ps(p, run_offsets={run_identity(bundle): {"FTMS": 2.0}, run_identity(other): {"FTMS": -2.0}})
    a, c = _sc(bundle, t, fitted), _sc(other, t, fitted)
    assert _key(a) != _key(c)
    record = json.loads(a.metadata[E][b"x.massspec.ladder"])
    assert record["offset"] == {"mu_run": 2.0, "mu_source": "fitted"}
    assert record["channels"]["n_isotopes"] == 6  # ChannelSettings.to_dict, not a repr


# ── H5, H6, M4, M10: precursor scores and populations ───────────────────


def test_two_windows_of_one_precursor_give_one_score(run):
    from constellation.massspec.search.search import _check_no_precursor_score_duplicates

    bundle, scans, pmz = run
    rng = np.random.default_rng(11)
    one = _targets(pmz).slice(0, 1).to_pylist()[0]
    dup = pa.Table.from_pylist([dict(one, rt_start=600.0, rt_end=601.0),
                                dict(one, rt_start=601.0, rt_end=602.0, target_id=3)], schema=XIC_TARGET_TABLE)  # fmt: skip
    ev = _sc(bundle, dup, _ps(_random_params(rng)), mu_run=0.0).table(E)
    assert ev.num_rows == 2
    out = ladder_precursor_scores(ev)
    _check_no_precursor_score_duplicates(out)
    assert out.num_rows == 1 and out.column("score")[0].as_py() == max(ev.column("evidence").to_pylist())


def test_a_target_and_a_decoy_scored_apart_keep_both_scores(run):
    bundle, scans, pmz = run
    ps = _ps(_random_params(np.random.default_rng(12)))
    t = _targets(pmz)
    parts = [_sc(bundle, t.slice(i, 1), ps, mu_run=0.0).table(E) for i in (0, 1)]
    out = ladder_precursor_scores(pa.concat_tables(parts))
    assert sorted(out.column("precursor_id").to_pylist()) == [11, 12]


def test_one_key_naming_two_precursors_is_refused(run):
    bundle, scans, pmz = run
    t = _targets(pmz).slice(0, 1)
    ev = _sc(bundle, t, _ps(_random_params(np.random.default_rng(13))), mu_run=0.0).table(E)
    other = ev.set_column(ev.schema.get_field_index("precursor_id"), ev.schema.field("precursor_id"),
                          pa.array([99] * ev.num_rows, pa.int64()))  # fmt: skip
    with pytest.raises(ValueError, match="several precursor_ids"):
        ladder_precursor_scores(pa.concat_tables([ev, other]))


def test_a_direct_reducer_refuses_an_unknown_population(run):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    bundle, scans, pmz = run
    t = _targets(pmz).slice(0, 1)
    bad = t.set_column(t.schema.get_field_index("is_decoy"), t.schema.field("is_decoy"), pa.array([None], pa.bool_()))
    plan = compile_queries(bad, levels=[2], channels=ChannelSettings.for_ladder())
    red = LadderScorer(LadderContext(parameters=_ps(_random_params(np.random.default_rng(14)))))
    with pytest.raises(ValueError, match="is_decoy"):
        sweep(bundle, plan, ladder_sweep_settings(), reducers=[red])
    with pytest.raises(ValueError, match="is_decoy"):
        sweep(bundle, plan, ladder_sweep_settings(shadow_cells="eligible"),
              reducers=[LadderIonReducer(LadderContext(window=20.0, supply="scan"))])  # fmt: skip


def test_an_empty_sequence_is_refused(run):
    bundle, scans, pmz = run
    with pytest.raises(ValueError, match="modified_sequence"):
        _sc(bundle, _target("", precursor_mz=pmz), _ps(_purity_params(np.random.default_rng(15))))


def test_precursor_scores_refuse_an_unknown_population(run):
    bundle, scans, pmz = run
    ev = _sc(bundle, _targets(pmz), _ps(_random_params(np.random.default_rng(16))), mu_run=0.0).table(E)
    bad = ev.set_column(ev.schema.get_field_index("is_decoy"), ev.schema.field("is_decoy"),
                        pa.array([None] * ev.num_rows, pa.bool_()))  # fmt: skip
    with pytest.raises(ValueError, match="population"):
        ladder_precursor_scores(bad)


def test_the_engine_is_each_rows_parameters_key(run, tmp_path):
    bundle, scans, pmz = run
    rng = np.random.default_rng(17)
    p1, p2 = _ps(_random_params(rng)), _ps(_random_params(rng))
    t = _targets(pmz)
    a = _sc(bundle, t, p1, mu_run=0.0, acquisition_id=1, work_dir=tmp_path / "a")
    c = _sc(bundle, t, p2, mu_run=0.0, acquisition_id=2).table(E)
    for both in ([a.table(E), c], [c, a.table(E)]):
        out = ladder_precursor_scores(pa.concat_tables(both))
        got = dict(zip(out.column("acquisition_id").to_pylist(), out.column("engine").to_pylist(), strict=False))
        assert got == {1: f"ladder-evidence/v5/pooled:{p1.key()}", 2: f"ladder-evidence/v5/pooled:{p2.key()}"}
    # The part on disk names its parameters itself.
    part = pq.read_table(a.parts[E][0])
    assert set(ladder_precursor_scores(part).column("engine").to_pylist()) == {f"ladder-evidence/v5/pooled:{p1.key()}"}
    with pytest.raises(ValueError, match="engine"):
        ladder_precursor_scores(part.drop_columns(["parameters"]))


def test_precursor_scores_read_a_dataset_as_they_read_a_table(run, tmp_path):
    bundle, scans, pmz = run
    ev = _sc(bundle, _targets(pmz), _ps(_random_params(np.random.default_rng(18))), mu_run=0.0).table(E)
    d = tmp_path / "ev"
    d.mkdir()
    pq.write_table(ev.slice(0, 2), d / "part-0.parquet")
    pq.write_table(ev.slice(2), d / "part-1.parquet")
    assert ladder_precursor_scores(d).equals(ladder_precursor_scores(ev))
    assert ladder_precursor_scores(d, max_rows=1).equals(ladder_precursor_scores(ev))


# ── H7: the raw window ──────────────────────────────────────────────────


def test_a_raw_window_that_censors_is_refused(tmp_path):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    rng = np.random.default_rng(19)
    p = _random_params(rng)
    pmz = _pmz(PEPTIDE, 2)
    mz = _ladder(PEPTIDE)[-1][6]
    b = _one_scan(tmp_path, "tight", [mz * 1.000008], pmz=pmz)
    t = _target(PEPTIDE, precursor_mz=pmz)
    w5 = _ps(replace(p, window_ppm=5.0))
    with pytest.raises(ValueError, match="tight window"):
        _sc(b, t, w5, raw_ppm=5.0, mu_run=0.0)  # a +8 ppm point is tight, past R
    assert _sc(b, t, w5, raw_ppm=10.0, mu_run=0.0).table(E).column("n_tight").to_pylist() == [1]
    with pytest.raises(ValueError, match="finite"):
        _sc(b, t, _ps(p), raw_ppm=np.nan, mu_run=0.0)
    # No slack: R ≥ W + |μ| exactly.
    with pytest.raises(ValueError, match="narrower"):
        _sc(b, t, _ps(p), raw_ppm=30.0 - 8e-10, mu_run=10.0)
    _sc(b, t, _ps(p), raw_ppm=30.0, mu_run=10.0)
    # A plan's own channel tolerances are refused.
    plan = compile_queries(t, levels=[2], channels=ChannelSettings.for_ladder())
    plan = replace(plan, fragments=replace(plan.fragments, tolerance=np.full(plan.fragments.n, 1.0),
                                           tolerance_unit="ppm"))  # fmt: skip
    with pytest.raises(ValueError, match="tolerances of their own"):
        sweep(b, plan, ladder_sweep_settings(), reducers=[LadderScorer(LadderContext(parameters=_ps(p)))])


# ── H8: the parameters' domain ──────────────────────────────────────────


@pytest.mark.parametrize("change", [
    {"sigma": np.zeros(11)}, {"f_real": np.full(10, 2.0)}, {"f_null": np.zeros(10)},
    {"f_null": np.r_[np.zeros(1), np.full(9, 10 / 9)]}, {"kappa": -np.ones(360)}, {"window_ppm": np.inf},
    {"lam": np.full(360, 1.5)}, {"lam": np.full(3, 0.5)},
])  # fmt: skip
def test_parameters_outside_their_domain_are_refused(change):
    p = _random_params(np.random.default_rng(20))
    with pytest.raises(ValueError):
        replace(p, **change)


def test_production_refuses_a_mean_and_a_non_finite_llr():
    p = _random_params(np.random.default_rng(21))
    one = {"cls": np.array([0]), "g_bin": np.array([0]), "matched": np.array([True]), "intensity": np.array([1e4]),
           "percentile": np.array([0.5]), "chance_count": np.array([3])}  # fmt: skip
    with pytest.raises(ValueError, match="centred at 0"):
        ion_llr(p, error=np.array([1.0]), mu=5.0, **one)
    with pytest.raises(ValueError, match="not finite"):
        ion_llr(p, error=np.array([np.nan]), exposed=np.array([40]), **one)


# ── M1: fallbacks per fold, unknown modes ───────────────────────────────


def test_a_mode_borrows_its_fallback_in_the_fold_it_lacks():
    rng = np.random.default_rng(22)
    p, q = _random_params(rng), _random_params(rng)
    ps = ParameterSet({("X", 0): p, ("DDA/28", 1): q}, fallbacks={"X": "DDA/28"})
    assert ps.resolve("X", 0) == ("X", p)
    assert ps.resolve("X", 1) == ("DDA/28", q)
    every = ParameterSet({("DDA/28", ALL_FOLDS): q}, fallbacks={"*": "DDA/28"})
    assert every.resolve(None, ALL_FOLDS) == ("DDA/28", q)


def test_the_replay_scores_pairs_of_no_mode_by_the_wildcard():
    from constellation.massspec.search.ladder.replay import replay_pilot

    pairs, ions = pq.read_table(DATA / "pairs.parquet"), pq.read_table(DATA / "ions.parquet")
    ps = ParameterSet.load(DATA / "parameters.parquet")
    folds = {f: ps.params[("DDA/28", f)] for f in (0, 1)}
    # The modes renamed to "*" alone: the wildcard's fallback names the fit.
    star = ParameterSet({("DDA/28", f): v for f, v in folds.items()}, fallbacks={"*": "DDA/28"})
    unknown = pairs.set_column(pairs.schema.get_field_index("mode"), "mode", pa.array([None] * pairs.num_rows,
                                                                                         pa.string()))  # fmt: skip
    np.testing.assert_allclose(replay_pilot(unknown, ions, star), pairs.column("expected_e").to_numpy(), rtol=0,
                               atol=1e-9)  # fmt: skip


# ── M2: parity's offset and nearest ─────────────────────────────────────


def test_a_parity_offset_is_a_valid_grid_of_values(run):
    bundle, scans, pmz = run
    par = _ps(_random_params(np.random.default_rng(23), objective="parity"))
    with pytest.raises(ValueError, match="ParityOffset"):
        score_ladder(bundle, _targets(pmz), par, parity_offset=lambda rt: rt * 0, layout="scan_major")
    for rt, off in [((602.0, 600.0), (4.0, 0.0)), ((), ()), ((600.0, 601.0), (0.0,)), ((600.0, np.nan), (0.0, 1.0))]:
        with pytest.raises(ValueError):
            ParityOffset(rt, off)
    assert ParityOffset((600, 601), (0, 1)) == ParityOffset((600.0, 601.0), (0.0, 1.0))


def test_parity_takes_the_last_of_equal_points_below_and_the_first_above(tmp_path):
    rng = np.random.default_rng(24)
    pmz = _pmz(PEPTIDE, 2)
    mz = _ladder(PEPTIDE)[-1][6]
    t = _target(PEPTIDE, precursor_mz=pmz)
    par = _ps(_random_params(rng, objective="parity"))
    zero = ParityOffset((0.0,), (0.0,))
    for name, at, want in (("below", mz * (1 - 2e-6), 1), ("above", mz * (1 + 2e-6), 0)):
        b = _one_scan(tmp_path, name, [at, at], [10.0, 1000.0], pmz=pmz)
        ions = _sc(b, t, par, parity_offset=zero).table(I).to_pylist()
        row = next(i for i in ions if abs(i["mz_theoretical"] - mz) < 1e-9)
        assert row["point_index"] == want, name


# ── M3: the parameter table ─────────────────────────────────────────────


def test_a_parameter_table_is_read_whole_or_refused():
    p = _random_params(np.random.default_rng(25))
    t = _ps(p).table()
    row = t.slice(0, 1).set_column(4, t.schema.field(4), pa.array([8.0]))
    with pytest.raises(ValueError, match="twice"):
        ParameterSet.from_table(pa.concat_tables([row, t]))
    with pytest.raises(ValueError, match="misses"):
        ParameterSet.from_table(t.slice(1))
    meta = dict(t.schema.metadata)
    key = b"x.massspec.ladder.parameters"
    rec = json.loads(meta[key])
    rec["edges"]["supply"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    with pytest.raises(ValueError, match="edges"):
        ParameterSet.from_table(t.replace_schema_metadata({**meta, key: json.dumps(rec).encode()}))
    with pytest.raises(ValueError, match="schema version"):
        ParameterSet.from_table(t.replace_schema_metadata({**meta, b"schema_version": b"0"}))
    # One model, one key, whatever a scalar's type.
    assert _ps(replace(p, mu=0)).key() == _ps(p).key() == ParameterSet.from_table(_ps(replace(p, mu=0)).table()).key()
    assert _ps(p, run_offsets={"r": {"FTMS": 1}}).key() == _ps(p, run_offsets={"r": {"FTMS": 1.0}}).key()


# ── M5: the ion rows' identity ──────────────────────────────────────────


def test_ion_rows_carry_their_pairs_identity_and_covariates(run):
    bundle, scans, pmz = run
    ions = _sc(bundle, _targets(pmz), _ps(_random_params(np.random.default_rng(26))), mu_run=1.5, pass_=2,
               role="calibrant").table(I)  # fmt: skip
    rows = ions.to_pylist()
    assert {(r["precursor_id"], r["is_decoy"]) for r in rows} == {(11, False), (12, True)}
    assert {(r["pass"], r["role"], r["mode"], r["fold"], r["g_source"], r["mu_run"]) for r in rows} == \
        {(2, "calibrant", MODE, ALL_FOLDS, "scan", 1.5)}  # fmt: skip
    assert ions.schema.field("error").metadata == {b"unit": b"ppm"}


# ── M6: the ladder and its shadows ──────────────────────────────────────


def test_shadows_other_than_the_pilots_are_refused(run):
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep
    from constellation.massspec.sweep.shadows import ShadowSettings

    bundle, scans, pmz = run
    plan = compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())
    narrow = replace(ladder_sweep_settings(), shadows={2: ShadowSettings(spacing=0.000001)})
    red = LadderScorer(LadderContext(parameters=_ps(_random_params(np.random.default_rng(27)))))
    with pytest.raises(ValueError, match="shadows"):
        sweep(bundle, plan, narrow, reducers=[red])


@pytest.mark.parametrize("change", [{"neutral_losses": ("H2O",)}, {"min_fragment_mz": 2000.0}])
def test_channels_other_than_the_ladder_are_refused(run, change):
    from constellation.massspec.sweep import ChannelSettings

    bundle, scans, pmz = run
    with pytest.raises(ValueError, match="ladder"):
        _sc(bundle, _targets(pmz), _ps(_random_params(np.random.default_rng(28))), mu_run=0.0,
            channels=replace(ChannelSettings.for_ladder(), **change))  # fmt: skip


def test_a_target_with_no_ladder_is_refused(run):
    bundle, scans, pmz = run
    with pytest.raises(ValueError):
        _sc(bundle, _target("K", precursor_mz=pmz), _ps(_random_params(np.random.default_rng(29))), mu_run=0.0)


# ── M8: unmeasured points ───────────────────────────────────────────────


def test_a_point_of_no_measured_intensity_is_no_candidate(tmp_path):
    rng = np.random.default_rng(30)
    pmz = _pmz(PEPTIDE, 2)
    mz = _ladder(PEPTIDE)[-1][6]
    t = _target(PEPTIDE, precursor_mz=pmz)
    ps = _ps(_random_params(rng))
    b = _one_scan(tmp_path, "nan", [mz, mz * 1.000002], [np.nan, 1e5], pmz=pmz)
    row = next(i for i in _sc(b, t, ps, mu_run=0.0).table(I).to_pylist() if abs(i["mz_theoretical"] - mz) < 1e-9)
    assert row["point_index"] == 1 and row["error_raw"] == pytest.approx(2.0, abs=1e-6)
    b = _one_scan(tmp_path, "zero", [mz], [0.0], pmz=pmz)
    ev = _sc(b, t, ps, mu_run=0.0).table(E).to_pylist()
    assert ev[0]["n_tight"] == 0 and ev[0]["n_matched"] == 0


# ── M9, M11: chunks ─────────────────────────────────────────────────────


def test_each_chunk_is_scored_on_a_plan_of_its_own(run, monkeypatch):
    from constellation.massspec.search.ladder import scorer

    bundle, scans, pmz = run
    seen = []
    real = scorer._ladder_cells

    def spy(batch, ctx, **kw):
        seen.append(batch.plan.n_queries)
        return real(batch, ctx, **kw)

    monkeypatch.setattr(scorer, "_ladder_cells", spy)
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import sweep

    plan = compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())
    red = LadderScorer(LadderContext(parameters=_ps(_random_params(np.random.default_rng(31)), ), mu_run=0.0),
                       max_queries=1)  # fmt: skip
    sweep(bundle, plan, ladder_sweep_settings(), reducers=[red])
    assert seen and max(seen) == 1


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_max_queries_must_be_a_positive_integer(bad):
    ps = _ps(_random_params(np.random.default_rng(32)))
    with pytest.raises(ValueError, match="max_queries"):
        LadderScorer(LadderContext(parameters=ps), max_queries=bad)
    with pytest.raises(ValueError, match="max_queries"):
        LadderIonReducer(LadderContext(window=20.0, supply="scan"), max_queries=bad)


def test_a_purity_fit_reducer_needs_totals():
    with pytest.raises(ValueError, match="totals"):
        LadderIonReducer(LadderContext(window=20.0, supply="purity"))


# ── L1, L2 ──────────────────────────────────────────────────────────────


def test_an_offset_said_to_be_none_is_refused():
    ps = _ps(_random_params(np.random.default_rng(33)))
    with pytest.raises(ValueError, match="mu_source"):
        LadderContext(parameters=ps, mu_run=5.0, mu_source="none")


def test_a_point_two_ions_select_is_shared_matched_or_not(tmp_path):
    seq = "FIEAYEYGYANWKKDE"  # its y and b ions at 1878.854 / 1878.870 Th, 8.1 ppm apart
    pmz = _pmz(seq, 2)
    p = _random_params(np.random.default_rng(34))
    b = _one_scan(tmp_path, "share", [1878.85447073438], pmz=pmz, hi=2500.0)
    for w in (20.0, 5.0):
        ions = _sc(b, _target(seq, precursor_mz=pmz), _ps(replace(p, window_ppm=w)), mu_run=0.0).table(I)
        held = [r for r in ions.to_pylist() if r["point_index"] is not None]
        assert len(held) == 2 and all(r["shared"] for r in held), w
        assert sum(r["matched"] for r in held) == (2 if w == 20.0 else 1)


# ── L3: pinned replay cases ─────────────────────────────────────────────


def test_pinned_replay_cases_at_the_edges():
    from constellation.massspec.search.ladder.replay import replay_pilot
    from test_massspec_search_ladder import _proto_class, _proto_llr, _proto_params

    rng = np.random.default_rng(35)
    p = _random_params(rng, objective="parity", mu=0.0)
    # Held-out folds score with their own parameters only (D28).
    ps = ParameterSet({("DDA/28", 0): p, ("DDA/28", 1): p}, fallbacks={"*": "DDA/28"})
    W = p.window_ppm
    seq = "PEPTIDEK"
    pairs = pa.table({"run": ["r", "r", "r"], "pair": [0, 1, 2], "modified_sequence": [seq] * 3, "L": [8, 8, 8],
                      "qz": [2, 2, 2], "tic": [1e6, 1e6, 1e6], "iit_s": [0.05, 0.05, 0.05],
                      "win_lo": pa.array([150.0, np.nan, 150.0], pa.float32()),
                      "win_hi": pa.array([1500.0, 1500.0, 1500.0], pa.float32()),
                      "mode": ["DDA/28", "DDA/28", "DDA/30"], "fold": [0, 1, 0]})  # fmt: skip
    # pair 0: |e| = W exactly (matched), and an infinite error (a miss);
    # pair 1: a NaN lower window bound (never outside); pair 2: its mode
    # borrowed, and an intensity whose float32 log10 is 4.0 exactly (σ's bin
    # 3) where float64's is past it (bin 4), under unequal σ: widening the
    # replay's intensity is caught (Codex's re-review, #16).
    from constellation.massspec.search.ladder.model import intensity_bins

    inten = np.array([1e4, 1e4, 2e4, 10000.001], np.float32)
    assert intensity_bins(inten[3:]).tolist() == [3] and intensity_bins(inten[3:].astype(np.float64)).tolist() == [4]
    assert p.sigma[3] != p.sigma[4]
    err = np.array([W, np.inf, 3.0, -4.0], np.float32)
    ions = pa.table({"run": ["r"] * 4, "pair": [0, 0, 1, 2], "ion_type": [4, 4, 1, 4], "ion_number": [3, 4, 2, 5],
                     "frag_z": [1, 1, 1, 1], "mz": pa.array([400.0, 500.0, 120.0, 600.0], pa.float32()),
                     "err": pa.array(err), "inten": pa.array(inten, pa.float32()),
                     "pct": pa.array([0.5, 0.6, 0.7, 0.8], pa.float32()), "shift_hits": [2, 3, 4, 5],
                     "offset": pa.array([0.0] * 4, pa.float32())})  # fmt: skip
    got = replay_pilot(pairs, ions, ps)
    cls = _proto_class([seq] * 4, np.full(4, 8), np.full(4, 2), np.array([4, 4, 1, 4]), np.array([3, 4, 2, 5]),
                       np.ones(4, np.int64))  # fmt: skip
    gb = np.full(4, np.searchsorted(np.array([4.3, 4.7, 5.0, 5.3, 5.6]), np.log10(5e4)))  # frozen edges
    llr = _proto_llr(inten, np.array([0.5, 0.6, 0.7, 0.8], np.float32),
                     np.array([2, 3, 4, 5]), err.astype(np.float64), cls, gb, W, _proto_params(p))  # fmt: skip
    want = np.array([llr[0] + llr[1], llr[2], llr[3]]) / np.log(10)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    assert llr[0] > np.log1p(-0.98)  # |e| = W is a match, not a miss



def test_a_reducer_joins_by_run_exactly_when_it_needs_the_run(run):
    """After §1.5's Claude review a sweep reads the run's identity only for a
    reducer that joins by run (``sweep.engine.joins_by_run``). The ladder's
    reducers look a fitted offset up by the run, so they must say so; on
    the merge they did not, and a fitted offset was read as none."""
    from constellation.massspec.search.ladder import LadderIonReducer
    from constellation.massspec.sweep import ChannelSettings, compile_queries
    from constellation.massspec.sweep.engine import joins_by_run, run_identity, sweep

    bundle, scans, pmz = run
    p = _random_params(np.random.default_rng(9))
    plain, fitted = _ps(p), _ps(p, run_offsets={run_identity(bundle): {"FTMS": 2.0}})
    assert not joins_by_run(LadderScorer(LadderContext(parameters=plain)))
    assert joins_by_run(LadderScorer(LadderContext(parameters=fitted)))
    assert not joins_by_run(LadderScorer(LadderContext(parameters=fitted, mu_run=0.0, mu_source="given")))
    # Ion rows are a fit's, keyed by run: always (PR B's F26).
    assert joins_by_run(LadderIonReducer(LadderContext(parameters=plain)))
    assert joins_by_run(LadderIonReducer(LadderContext(window=20.0, supply="scan")))
    result = _sc(bundle, _targets(pmz).slice(0, 1), fitted)
    record = json.loads(result.metadata[E][b"x.massspec.ladder"])
    assert record["offset"] == {"mu_run": 2.0, "mu_source": "fitted"}
    assert record["run"] == run_identity(bundle)

    # A reducer that needs the run but is swept without its identity is
    # refused, never scored as if no offset had been fitted.
    class _Blind(LadderScorer):
        joins_by_run = False

    plan = compile_queries(_targets(pmz).slice(0, 1), levels=[2], channels=ChannelSettings.for_ladder())
    with pytest.raises(ValueError, match="read no run identity|but the sweep read none"):
        sweep(bundle, plan, ladder_sweep_settings(), reducers=[_Blind(LadderContext(parameters=fitted))])
