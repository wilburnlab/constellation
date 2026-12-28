"""Regression tests for Codex's second re-review of the ladder scorer (PR A,
2026-12-25; ladder-evidence plan §3.7, D35 onwards), findings A–N. 42 of the
49 fail on the code before the fix (0ee7d96), counted by overlaying them on
it. The seven that pass there pin behaviour that was already right: H's
arithmetic (two cases), M's interval convention, and four permissions and
positive controls around refusals (different folds for different
acquisitions, fold −2 refused, the Parquet round trip, h > n refused)."""

from __future__ import annotations

import io
import json
import math
import pickle
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderScorer,
    ParameterSet,
    ParityOffset,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from test_massspec_search_ladder import MODE, PEPTIDE, _bundle, _ladder, _ms2, _pmz, _random_params, _run, _targets
from test_massspec_search_ladder_review import _envelope_run, _ps, _purity_params, _sc, _target

E, I = "ladder_evidence", "ladder_ions"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = np.random.default_rng(301)
    scans, pmz = _run(rng)
    return _bundle(tmp_path_factory.mktemp("second_rereview"), scans), scans, pmz


def _evidence(bundle, pmz, ps, **kw):
    return score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, **kw).table(E)


# ── A: one regime per precursor score ──────────────────────────────────


@pytest.fixture(scope="module")
def two_folds(run):
    """The same targets scored held out of fold 0 and pooled (deployment),
    by one parameter set holding both: two regimes under one engine."""
    bundle, _, pmz = run
    rng = np.random.default_rng(302)
    p = _random_params(rng)
    ps = ParameterSet({(MODE, 0): p, (MODE, ALL_FOLDS): replace(p, a=np.full(360, 5.0))})
    held = _evidence(bundle, pmz, ps, fold=0)
    pooled = _evidence(bundle, pmz, ps)
    return held, pooled


@pytest.mark.parametrize("order", ["held_first", "pooled_first"])
def test_a_key_scored_in_two_folds_is_refused_not_reduced(two_folds, order, tmp_path):
    held, pooled = two_folds
    assert set(held.column("fold").to_pylist()) == {0} and set(pooled.column("fold").to_pylist()) == {ALL_FOLDS}
    assert held.column("parameters")[0] == pooled.column("parameters")[0]
    parts = [held, pooled] if order == "held_first" else [pooled, held]
    with pytest.raises(ValueError, match="several folds or feature versions"):
        ladder_precursor_scores(pa.concat_tables(parts), max_rows=1)
    # Across files too: each file's metadata certifies nothing of the other.
    for i, t in enumerate(parts):
        pq.write_table(t, tmp_path / f"part-{i}.parquet")
    with pytest.raises(ValueError, match="several folds or feature versions"):
        ladder_precursor_scores(tmp_path, max_rows=1)
    # Each alone is a score.
    assert ladder_precursor_scores(held).num_rows == ladder_precursor_scores(pooled).num_rows > 0


def test_different_acquisitions_may_be_of_different_folds(run):
    bundle, _, pmz = run
    rng = np.random.default_rng(303)
    p = _random_params(rng)
    ps = ParameterSet({(MODE, 0): p, (MODE, ALL_FOLDS): p})
    a = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, fold=0, acquisition_id=1).table(E)
    b = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, acquisition_id=2).table(E)
    out = ladder_precursor_scores(pa.concat_tables([a, b]), max_rows=1)
    assert sorted(set(out.column("acquisition_id").to_pylist())) == [1, 2]


@pytest.mark.parametrize("order", [0, 1])
def test_rows_of_two_feature_versions_are_refused(two_folds, order):
    held, _ = two_folds
    old = held.set_column(held.schema.get_field_index("feature_version"), held.schema.field("feature_version"),
                          pa.array(np.ones(held.num_rows, np.int16)))  # fmt: skip
    parts = [held, old] if order == 0 else [old, held]
    with pytest.raises(ValueError, match="several folds or feature versions"):
        ladder_precursor_scores(pa.concat_tables(parts), max_rows=1)


def test_evidence_rows_without_their_regime_are_refused(two_folds):
    """A file of the v2 evidence table (no feature version) cannot be told
    from rows of this definition: it is refused, not reduced with them."""
    held, _ = two_folds
    with pytest.raises(ValueError, match="fold and feature version"):
        ladder_precursor_scores(held.drop_columns(["feature_version"]))


def test_evidence_rows_carry_the_feature_version():
    from constellation.massspec.search.ladder import FEATURE_SET
    from constellation.massspec.search.ladder.schemas import LADDER_EVIDENCE_TABLE

    assert LADDER_EVIDENCE_TABLE.metadata[b"schema_version"] == b"4"  # 3 until D51
    assert LADDER_EVIDENCE_TABLE.field("feature_version").type == pa.int16()
    for name in ("modified_sequence", "precursor_charge", "is_decoy", "fold", "feature_version"):
        assert not LADDER_EVIDENCE_TABLE.field(name).nullable, name
    assert FEATURE_SET["version"] == 5  # 2 at this review; 3 since D46; 4 since D48; 5 since D50


# ── B: the scorer's parameters cannot change under its key ─────────────


def _plan(pmz):
    from constellation.massspec.sweep import ChannelSettings, compile_queries

    return compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())


def test_parameters_changed_through_the_scorer_are_refused(run):
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    rng = np.random.default_rng(304)
    p = _random_params(rng)
    red = LadderScorer(LadderContext(parameters=_ps(p), mu_run=0.0))
    plan, st = _plan(pmz), ladder_sweep_settings()
    first = sweep(bundle, plan, st, reducers=[red]).table(E)
    assert first.num_rows > 0
    # Since D40 the set's mappings are read-only: the replacement itself is
    # refused, and a set swapped on the context is refused before scoring.
    with pytest.raises(TypeError):
        red.context.parameters.params[(MODE, ALL_FOLDS)] = replace(p, a=np.full(360, 5.0))
    object.__setattr__(red.context, "parameters", _ps(replace(p, a=np.full(360, 5.0))))
    with pytest.raises(ValueError, match="changed after it took their key"):
        sweep(bundle, plan, st, reducers=[red])


@pytest.mark.parametrize("protocol", [4, 5])
def test_a_deserialized_scorer_keeps_its_parameters_read_only_and_checked(run, protocol):
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    rng = np.random.default_rng(305)
    p = _random_params(rng)
    red = pickle.loads(pickle.dumps(LadderScorer(LadderContext(parameters=_ps(p), mu_run=0.0)), protocol=protocol))
    held = red.context.parameters.params[(MODE, ALL_FOLDS)]
    assert not held.a.flags.writeable and not held.sigma.flags.writeable
    with pytest.raises(ValueError):
        held.a.setflags(write=True)  # D40: frozen for good, after unpickling too
    with pytest.raises(TypeError):
        red.context.parameters.params[(MODE, ALL_FOLDS)] = replace(p, a=np.full(360, 5.0))
    object.__setattr__(red.context, "parameters", _ps(replace(p, a=np.full(360, 5.0))))
    with pytest.raises(ValueError, match="changed after it took their key"):
        sweep(bundle, _plan(pmz), ladder_sweep_settings(), reducers=[red])


# ── C: eligible shadows compact their group once ───────────────────────


def test_eligible_shadows_compact_a_group_once_however_many_chunks(monkeypatch):
    from types import SimpleNamespace

    from constellation.massspec.sweep import engine, shadows

    calls = []
    real = shadows.measured_points

    def counting(mz, intensity, offsets, rows):
        calls.append(int(offsets[rows + 1].sum() - offsets[rows].sum()))
        return real(mz, intensity, offsets, rows)

    monkeypatch.setattr(shadows, "measured_points", counting)
    n, q, nc = 200, 10, 32
    rows = np.arange(n)
    inten = np.ones(n * 100)
    inten[::7] = 0.0  # some unmeasured points, so the group is compacted
    block = SimpleNamespace(scan=rows, rt=rows.astype(float), mz=np.tile(np.arange(100.0) + 100, n),
                            intensity=inten, offsets=np.arange(n + 1) * 100)  # fmt: skip
    sh = ladder_sweep_settings(shadow_cells="eligible").shadows_for(2)
    cells = q * nc * n
    budget = engine._shadow_budget(sh, {})
    assert cells > 4 * budget  # several chunks of cells
    engine._group_shadows(block, rows, np.full(q * nc, 500.0), np.ones(q * nc), np.repeat(np.arange(q), nc),
                          np.tile(np.arange(nc), q), None, lambda a, b: a >= 0, sh, 2, {},
                          (np.zeros(q), np.full(q, float(n))))  # fmt: skip
    assert calls == [n * 100]  # once, over the group's points (was once per chunk)


# ── D: a purity is of each MS1 channel's nearest point ─────────────────


def test_a_purity_g_needs_ms1_matched_by_nearest(tmp_path):
    from constellation.massspec.search.ladder.scorer import ladder_plan
    from constellation.massspec.sweep.engine import sweep

    m = _pmz(PEPTIDE, 2)
    bundle, t, _ = _envelope_run(tmp_path, PEPTIDE, 2, "dup", ms1_points=[m + 0.001 * k for k in range(6)])
    ps = _ps(_purity_params(np.random.default_rng(306)))
    lp = ladder_plan(bundle, t, supply="purity")
    st = ladder_sweep_settings(purity=True)
    ok = sweep(bundle, lp.plan, st, reducers=[LadderScorer(LadderContext(parameters=ps, mu_run=0.0), lp.totals)])
    assert ok.table(E).num_rows == 1
    with pytest.raises(ValueError, match="match MS1 by 'nearest'"):
        sweep(bundle, lp.plan, replace(st, rules={1: "all", 2: "all"}),
              reducers=[LadderScorer(LadderContext(parameters=ps, mu_run=0.0), lp.totals)])  # fmt: skip


# ── E: folds and acquisition ids exactly ───────────────────────────────


@pytest.mark.parametrize("fold", [1.5, True, -1.1, 128, -2, 0.99, np.float64(1.0)])
def test_a_fold_is_an_integer_exactly(fold):
    p = _random_params(np.random.default_rng(307))
    with pytest.raises(ValueError, match="fold"):
        ParameterSet({(MODE, fold): p})
    ok = ParameterSet({(MODE, 1): p, (MODE, ALL_FOLDS): p})
    with pytest.raises(ValueError, match="fold"):
        ok.resolve(MODE, fold)
    with pytest.raises(ValueError, match="fold"):
        LadderContext(parameters=ok, fold=fold)


def test_the_replay_refuses_a_fold_that_is_no_integer():
    from pathlib import Path

    from constellation.massspec.search.ladder.replay import replay_pilot

    data = Path(__file__).parent / "data" / "ladder_pilot"
    pairs, ions = pq.read_table(data / "pairs.parquet"), pq.read_table(data / "ions.parquet")
    ps = ParameterSet.load(data / "parameters.parquet")
    bad = pairs.set_column(pairs.schema.get_field_index("fold"), "fold", pa.array(np.full(pairs.num_rows, 0.99)))
    with pytest.raises(ValueError, match="fold must be an integer column"):
        replay_pilot(bad, ions, ps)


@pytest.mark.parametrize("acq", [1.7, True, 1 << 63])
def test_an_acquisition_id_is_an_int64_exactly(run, acq):
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    with pytest.raises(ValueError, match="acquisition_id"):
        ladder_sweep_settings(acquisition_id=acq)
    # A sweep made otherwise still reaches the reducer's check.
    st = replace(ladder_sweep_settings(), acquisition_id=acq)
    red = LadderScorer(LadderContext(parameters=_ps(_random_params(np.random.default_rng(308))), mu_run=0.0))
    with pytest.raises(Exception, match="acquisition"):
        sweep(bundle, _plan(pmz), st, reducers=[red])


# ── F: the roll-up refuses what its destination cannot hold ────────────


@pytest.mark.parametrize("field,value", [("modified_sequence", None), ("precursor_charge", None), ("role", None),
                                         ("pass", 0), ("acquisition_id", None), ("modified_sequence", ""),
                                         ("precursor_charge", 0), ("fold", None), ("fold", -2)])  # fmt: skip
def test_the_roll_up_refuses_rows_it_could_not_write(two_folds, field, value):
    held, _ = two_folds
    one = held.slice(0, 1)
    i = one.schema.get_field_index(field)
    bad = one.set_column(i, one.schema.field(field).with_nullable(True), pa.array([value], one.schema.field(field).type))
    with pytest.raises(ValueError):
        ladder_precursor_scores(bad)


def test_the_roll_up_writes_and_reads_back(two_folds):
    held, _ = two_folds
    out = ladder_precursor_scores(held)
    buf = io.BytesIO()
    pq.write_table(out, buf)
    assert pq.read_table(io.BytesIO(buf.getvalue())).equals(out)


# ── G: the table's whole key ───────────────────────────────────────────


def test_a_parameter_table_whose_description_was_edited_is_refused():
    p = _random_params(np.random.default_rng(309))
    ps = ParameterSet({(MODE, ALL_FOLDS): p}, fallbacks={"*": MODE}, run_offsets={"run": {"FTMS": 2.0}})
    t = ps.table()
    meta = dict(t.schema.metadata)
    k = b"x.massspec.ladder.parameters"
    for edit in ({"window_ppm": 5.0}, {"fallbacks": {}}, {"run_offsets": {}}):
        d = {**json.loads(meta[k]), **edit}
        with pytest.raises(ValueError, match="key differs"):
            ParameterSet.from_table(t.replace_schema_metadata({**meta, k: json.dumps(d).encode()}))
    no_key = {a: b for a, b in meta.items() if a != b"x.massspec.ladder.parameters.key"}
    with pytest.raises(ValueError, match="without its key"):
        ParameterSet.from_table(t.replace_schema_metadata(no_key))
    assert ParameterSet.from_table(t).key() == ps.key()


@pytest.mark.parametrize("offset", [math.nan, math.inf])
def test_a_run_offset_is_finite_even_when_unused(offset):
    p = _random_params(np.random.default_rng(310))
    with pytest.raises(ValueError, match="finite"):
        ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={"unused": {"FTMS": offset}})


# ── H: production's numerator is the hits at acquired positions ────────


def _flat(rng, **kw):
    p = _random_params(rng, **kw)
    return replace(p, kappa=np.ones(360), f_real=np.ones(10), f_null=np.ones(10), a=np.zeros(360),
                   beta=np.zeros(6), sigma=np.full(11, 2.0))  # fmt: skip


def _llr_flat(q: float) -> float:
    """The LLR of a matched ion at e = 0 under the flat parameters: π = ½,
    σ = 2 ppm, f_real = f_null = 1, W = 20 ppm, against a chance point at q
    over 2W (the Gaussian's mass on ±W is 1 to double precision)."""
    phi = 1.0 / (math.sqrt(2 * math.pi) * 2.0)
    return math.log((0.5 * phi + 0.5 * q / 40.0) / (q / 40.0))


def _q(p_hit: float) -> float:
    """q = 1 − exp(−κλ) at κ = 1, W = 20: λ = −ln(1 − p)."""
    return 1.0 - math.exp(math.log1p(-p_hit))


@pytest.mark.parametrize("case", ["outside", "gap"])
def test_production_counts_the_hits_at_acquired_positions_only(tmp_path, case):
    """Codex's case: a point inside the scan's range within tolerance of a
    shadow position just outside it is a pilot hit (h) and no hit at an
    acquired position (h_a). ``outside``: no position acquired (n_a = 0,
    h_a = 0, h = 1); ``gap``: one acquired and hit, one not (n_a = 1,
    h_a = 1, h = 2). Production's rate is (h_a + ½)/(n_a + 1), parity's
    (h + ½)/41; a scorer that passed h as production's numerator raises or
    scores otherwise."""
    rng = np.random.default_rng(311)
    a = float(_ladder(PEPTIDE)[-1][6])
    sp = 1.000495
    pmz = _pmz(PEPTIDE, 2)
    # Below the ion (since §1.3 a position on its own isotope, above it, is
    # neither a hit nor exposed; an unlabelled ion has none below).
    if case == "outside":
        s4 = a - 4 * sp
        lo, hi, mz, want = s4 + 0.001, a + 1.0, [s4 + 0.002, a], (1, 0, 0)
    else:
        s4, s5 = a - 4 * sp, a - 5 * sp
        lo, hi, mz, want = s5 + 0.001, a + 1.0, [s5 + 0.002, s4, a], (2, 1, 1)
    s = _ms2(2, 600.0, np.asarray(mz), np.asarray([1e4] * (len(mz) - 1) + [1e5]), pmz, lo=lo, hi=hi)
    s["tic"] = 1e6
    bundle = _bundle(tmp_path, [s], case)
    t = _target(PEPTIDE, precursor_mz=pmz)
    prod = next(r for r in _sc(bundle, t, _ps(_flat(rng)), mu_run=0.0).table(I).to_pylist()
                if abs(r["mz_theoretical"] - a) < 1e-9)  # fmt: skip
    assert (prod["chance_count"], prod["shadow_exposed"], prod["shadow_exposed_hits"]) == want
    h, n_a, h_a = want
    assert prod["error"] == 0.0 and prod["matched"]
    assert prod["llr"] == pytest.approx(_llr_flat(_q((h_a + 0.5) / (n_a + 1))), rel=1e-12)
    par = next(r for r in _sc(bundle, t, _ps(_flat(rng, objective="parity")),
                              parity_offset=ParityOffset((0.0,), (0.0,))).table(I).to_pylist()
               if abs(r["mz_theoretical"] - a) < 1e-9)  # fmt: skip
    assert par["llr"] == pytest.approx(_llr_flat(_q((h + 0.5) / 41)), rel=1e-12)
    if case == "outside":  # Codex's numbers
        assert prod["llr"] == pytest.approx(2.137574, abs=1e-6)
        assert par["llr"] == pytest.approx(4.696328, abs=1e-6)


# ── J: a table is read a batch at a time ───────────────────────────────


def test_a_table_is_not_split_into_every_batch_at_once():
    import tracemalloc

    from constellation.massspec.search.ladder.scorer import _SCORE_COLUMNS, _batches

    n = 200_000
    cols = {c: pa.array(np.zeros(n, np.int64)) for c in _SCORE_COLUMNS}
    cols["parameters"] = pa.array(["k"] * n)
    t = pa.table(cols)
    tracemalloc.start()
    it = _batches(t, list(_SCORE_COLUMNS) + ["parameters"], 1)
    next(it)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2_000_000  # was 8.8 MB at 100k rows, 44 MB at 500k: a list of every batch


# ── K: a zero offset has no sign ───────────────────────────────────────


def test_a_signed_zero_offset_is_the_one_zero(run):
    bundle, _, pmz = run
    p = _random_params(np.random.default_rng(312))
    key = b"x.massspec.ladder.key"
    a = score_ladder(bundle, _targets(pmz), _ps(p), layout="scan_major", mu_run=0.0).metadata[E][key]
    b = score_ladder(bundle, _targets(pmz), _ps(p), layout="scan_major", mu_run=-0.0).metadata[E][key]
    assert a == b
    assert ParityOffset((0.0,), (-0.0,)) == ParityOffset((-0.0,), (0.0,))
    assert ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={"r": {"FTMS": -0.0}}).key() == \
        ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={"r": {"FTMS": 0.0}}).key()  # fmt: skip


# ── L: the rate function takes counts ──────────────────────────────────


@pytest.mark.parametrize("h,n,w", [(math.nan, 40, 20.0), (0, math.nan, 20.0), (0.5, 1, 20.0), (0, 1.5, 20.0),
                                   (0, 40, math.nan), (0, 40, 0.0), (1, 0, 20.0)])  # fmt: skip
def test_the_chance_rate_takes_whole_counts_and_a_positive_window(h, n, w):
    from constellation.massspec.search.ladder.model import chance_rate

    with pytest.raises(ValueError):
        chance_rate(np.array([h]), w, np.array([n]))


def test_the_chance_rate_wants_one_shape():
    from constellation.massspec.search.ladder.model import chance_rate

    with pytest.raises(ValueError, match="one shape"):
        chance_rate(np.array([0, 1]), 20.0, np.array([40]))


# ── M: the shadow interval is the sweep's m/z interval ─────────────────


def test_a_shadow_hit_is_within_the_sweeps_mz_interval(tmp_path):
    """Pins the convention (not a change): a shadow position S is hit by a
    point in [S − h, S + h], h = 20 · S · 1e-6 in float64, as the sweep
    computes it; the pilot's ``|ppm| ≤ 20`` can differ at the last bit.
    One point at S + h is a hit; one past it by 1e-6 Th is not."""
    rng = np.random.default_rng(313)
    a = float(_ladder(PEPTIDE)[-1][6])
    s4 = a - 4 * 1.000495  # below the ion: no own isotope there (§1.3)
    edge = s4 - 20.0 * s4 * 1e-6
    pmz = _pmz(PEPTIDE, 2)
    t = _target(PEPTIDE, precursor_mz=pmz)
    got = []
    for name, x in (("on", edge), ("past", edge - 1e-6)):
        s = _ms2(2, 600.0, np.asarray([x, a]), np.asarray([1e4, 1e5]), pmz, lo=100.0, hi=1500.0)
        s["tic"] = 1e6
        r = next(r for r in _sc(_bundle(tmp_path, [s], name), t, _ps(_flat(rng)), mu_run=0.0).table(I).to_pylist()
                 if abs(r["mz_theoretical"] - a) < 1e-9)  # fmt: skip
        got.append(r["chance_count"])
    assert got == [1, 0]
