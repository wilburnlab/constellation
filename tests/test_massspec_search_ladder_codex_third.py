"""Codex's third review of PR A (2026-12-28; ladder-evidence plan §3.7, D64).

Each test fails on f50a865 (the merge of §1.3 under PR A):

- H1: an isotope channel's own MS1 tolerance took precedence over the
  sweep's, so a purity was matched at 30 ppm under parameters fitted at 10;
- H2: an empty input without the ``parameters`` column dropped the column
  from every input, and two parameter sets under one ``engine=`` were taken
  as one;
- H3: a read-only parameter array's strides could be reassigned, moving E
  under an unchanged key;
- M1: a plan narrowed at compile time (``acquired_ranges``) scored a part of
  the ladder under the ladder's settings;
- M2: a co-isolation share of another sweep scored a batch it was not of;
- M3: a non-boolean population was cast (NaN and 2 became True), and a
  fractional fold or feature version was read as a regime;
- M4: a reducer's experimental paths beyond the sweep's were lost from its
  output's metadata;
- M5: the frozen replay took parameters of another feature version, a
  uint64 fold that wrapped to pooled, and fractional chance counts;
- L1: ``ion_llr`` took NaN observations, a class of −1 and mismatched
  shapes;
- L2: a parameter table's or dict's scalars went through ``float()`` before
  their checks;
- L3: a finite but very broad width scored a match as a miss.
"""

from __future__ import annotations

import json
import math
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder import MODE, PEPTIDE, _bundle, _params_set, _run, _targets
from test_massspec_search_ladder_parity import DATA
from test_massspec_search_ladder_rereview import _Capture
from test_massspec_search_ladder_review import _envelope_run, _purity_params

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.search.ladder import (
    LadderContext,
    LadderParameters,
    LadderScorer,
    ParameterSet,
    ion_llr,
    ladder_cells,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from constellation.massspec.search.ladder import model as ladder_model
from constellation.massspec.search.ladder.evidence import check_population
from constellation.massspec.search.ladder.replay import replay_pilot
from constellation.massspec.search.ladder.scorer import ladder_plan
from constellation.massspec.sweep import ChannelSettings, compile_queries
from constellation.massspec.sweep.engine import sweep
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY
from constellation.massspec.sweep.windows import co_isolation

E = "ladder_evidence"


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    scans, pmz = _run(np.random.default_rng(11))
    root = tmp_path_factory.mktemp("codex3")
    return _bundle(root, scans), pmz, root


@pytest.fixture(scope="module")
def evidence(planted):
    b, pmz, _ = planted
    return score_ladder(b, _targets(pmz), _params_set(np.random.default_rng(11)), layout="scan_major").table(E)


def _put(t: pa.Table, name: str, values) -> pa.Table:
    return t.set_column(t.column_names.index(name), name, pa.array(values))


# ── H1: an isotope channel's own MS1 tolerance ────────────────────────


@pytest.fixture(scope="module")
def purity_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("codex3_purity")
    _, _, m = _envelope_run(root, PEPTIDE, 2, "first")
    b, tar, _ = _envelope_run(root, PEPTIDE, 2, "second", ms1_points=[m - 0.25, m * (1 + 20e-6)])
    lp = ladder_plan(b, tar, supply="purity")
    ctx = LadderContext(parameters=ParameterSet({(MODE, -1): _purity_params(np.random.default_rng(418))}))
    return b, lp, ctx


def test_isotope_channels_of_their_own_tolerance_are_refused_for_a_purity(purity_run):
    b, lp, ctx = purity_run
    iso = lp.plan.isotopes
    plan = replace(lp.plan, isotopes=replace(iso, tolerance=np.full(iso.n, 30.0), tolerance_unit="ppm"))
    with pytest.raises(ValueError, match="isotope channels tolerances of their own"):
        sweep(b, plan, ladder_sweep_settings(purity=True), reducers=[LadderScorer(ctx, totals=lp.totals)])
    # The same plan at the sweep's tolerance scores (the parameters' 10 ppm).
    got = sweep(b, lp.plan, ladder_sweep_settings(purity=True), reducers=[LadderScorer(ctx, totals=lp.totals)])
    assert got.table(E).column("purity").to_pylist() == [0.0]


# ── M2: a co-isolation share of another sweep ─────────────────────────


def test_a_co_isolation_share_of_another_sweep_is_refused(purity_run):
    b, lp, ctx = purity_run

    def capture(settings, plan=lp.plan):
        cap = _Capture()
        cap.joins_by_run = True
        sweep(b, plan, settings, reducers=[cap])
        return cap.batch

    own = capture(ladder_sweep_settings(purity=True))
    wide = capture(ladder_sweep_settings(purity=True, ms1_tolerance=(30.0, "ppm")))
    ok = ladder_cells(own, ctx, co_isolation=co_isolation(own, lp.totals))
    assert ok.purity.tolist() == [0.0]
    foreign = co_isolation(wide, lp.totals)
    # The same local query and row numbers: only the binding tells them apart.
    assert np.array_equal(foreign.query, ok.query) and np.array_equal(foreign.row, ok.row)
    with pytest.raises(ValueError, match="not of this batch"):
        ladder_cells(own, ctx, co_isolation=foreign)
    # A share made by hand, bound to nothing, is refused too.
    with pytest.raises(ValueError, match="not of this batch"):
        ladder_cells(own, ctx, co_isolation=replace(co_isolation(own, lp.totals), binding=None))


# ── H2: parameter identities across inputs ────────────────────────────


def test_an_empty_input_without_parameters_does_not_hide_two_sets(evidence):
    r = evidence.slice(0, 1)
    r2 = pa.Table.from_pylist([dict(r.to_pylist()[0], parameters="other", evidence=99.0)], schema=r.schema)
    empty = r.slice(0, 0).drop_columns(["parameters"])
    for src in ([r, r2], [r, r2, empty], [empty, r, r2]):
        with pytest.raises(ValueError, match="parameter sets"):
            ladder_precursor_scores(src, engine="test")
    # An empty input carries no weight: one set and an empty input score.
    assert ladder_precursor_scores([r, empty], engine="test").column("score").to_pylist() == [
        r.column("evidence")[0].as_py()]


def test_rows_with_and_without_parameters_are_not_reduced_under_one_engine(evidence):
    r = evidence.slice(0, 1)
    bare = r.drop_columns(["parameters"])
    for src in ([r, bare], [bare, r]):
        with pytest.raises(ValueError, match="name their parameters and rows that name none"):
            ladder_precursor_scores(src, engine="test")
    # Rows that name none, alone, take the engine given.
    assert ladder_precursor_scores(bare, engine="test").column("engine").to_pylist() == ["test"]


def test_a_dataset_whose_files_differ_in_their_parameters_column_is_refused(evidence, tmp_path):
    r = evidence.slice(0, 1)
    r2 = pa.Table.from_pylist([dict(r.to_pylist()[0], parameters="other", evidence=99.0)], schema=r.schema)
    d = tmp_path / "mixed"
    d.mkdir()
    # The first file (the dataset's schema) has no column; the second names
    # another set: the second's identity was dropped.
    pq.write_table(r.drop_columns(["parameters"]), d / "a.parquet")
    pq.write_table(r2, d / "b.parquet")
    with pytest.raises(ValueError, match="differ in whether they name their parameters"):
        ladder_precursor_scores(d, engine="test")
    with pytest.raises(ValueError, match="differ in whether they name their parameters"):
        ladder_precursor_scores(d)


# ── H3: a parameter array's interpretation ────────────────────────────


def test_reassigned_strides_are_refused_before_scoring(planted):
    b, pmz, _ = planted
    ps = _params_set(np.random.default_rng(11))
    red = LadderScorer(context=LadderContext(parameters=ps))
    lp = ladder_plan(b, _targets(pmz))
    before = sweep(b, lp.plan, ladder_sweep_settings(), reducers=[red], layout="scan_major").table(E)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        red.context.parameters.params[MODE, -1].a.strides = (0,)
    with pytest.raises(ValueError, match="layout was changed"):
        red.context.parameters.check()
    with pytest.raises(ValueError, match="layout was changed"):
        sweep(b, lp.plan, ladder_sweep_settings(), reducers=[red], layout="scan_major")
    # Pickled (as to a worker), the copy reads the altered values afresh: a
    # set that is not the one keyed, refused.
    copy = pickle.loads(pickle.dumps(red))
    with pytest.raises(ValueError, match="changed after it took their key"):
        sweep(b, lp.plan, ladder_sweep_settings(), reducers=[copy], layout="scan_major")
    assert before.num_rows


def test_every_parameter_array_and_the_bin_edges_are_checked_by_layout():
    p = _params_set(np.random.default_rng(5), objective="production").params[MODE, -1]
    p = replace(p, lam=np.full(360, 0.5))
    for name in ("a", "beta", "kappa", "f_real", "f_null", "sigma", "lam"):
        q = replace(p)
        arr = getattr(q, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            arr.strides = (0,)
        with pytest.raises(ValueError, match="layout was changed"):
            q.check()
    edges = ladder_model.INT_EDGES
    with pytest.raises(ValueError):
        edges[0] = 0.0  # read-only
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            edges.strides = (0,)
        with pytest.raises(ValueError, match="layout was changed"):
            p.check()
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            edges.strides = (8,)
    p.check()


# ── M1: the whole ladder per query ────────────────────────────────────


@pytest.mark.parametrize("ranges", [(150.0, 1500.0), (300.0, 800.0)])
def test_a_plan_narrowed_at_compile_time_is_refused(planted, ranges):
    b, pmz, _ = planted
    tar = _targets(pmz)
    plan = compile_queries(tar, levels=[2], channels=ChannelSettings.for_ladder(), acquired_ranges=ranges)
    red = LadderScorer(LadderContext(parameters=_params_set(np.random.default_rng(11))))
    with pytest.raises(ValueError, match="not its whole b/y ladder"):
        sweep(b, plan, ladder_sweep_settings(), reducers=[red])
    with pytest.raises(ValueError, match="not its whole b/y ladder"):
        check_population(plan, np.arange(plan.n_queries))


def test_the_whole_ladder_is_taken_at_every_precursor_charge():
    tar = _targets(500.0)
    for z in (1, 2, 3, 6):
        tz = _put(tar, "precursor_charge", pa.array([z, z], pa.int8()))
        plan = compile_queries(tz, levels=[2], channels=ChannelSettings.for_ladder())
        check_population(plan, np.arange(2))
        assert int(np.diff(plan.fragments.offsets)[0]) == 2 * (len(PEPTIDE) - 1) * min(2, max(1, z - 1))


def test_a_ladder_with_an_ion_given_twice_in_place_of_another_is_refused():
    """A count alone would take a duplicated ion for a missing one. A plan's
    own checks refuse channels edited so; the inventory refuses them too, on
    any plan it is handed (here a stand-in holding only what it reads)."""
    from types import SimpleNamespace

    from constellation.massspec.search.ladder.evidence import _check_inventory

    tar = _targets(500.0).slice(0, 1)
    plan = compile_queries(tar, levels=[2], channels=ChannelSettings.for_ladder())
    fr = plan.fragments
    arrays = {n: np.array(getattr(fr, n), copy=True) for n in ("ion_type", "position", "fragment_charge")}

    def stand_in(**edit):
        frag = SimpleNamespace(offsets=fr.offsets, **{**arrays, **edit})
        return SimpleNamespace(fragments=frag, precursor_charge=plan.precursor_charge)

    _check_inventory(stand_in(), np.arange(1), plan.targets)
    # Channel 1 a second copy of channel 0: the count is still the ladder's.
    dup = {k: v.copy() for k, v in arrays.items()}
    for v in dup.values():
        v[1] = v[0]
    with pytest.raises(ValueError, match="not its whole b/y ladder"):
        _check_inventory(stand_in(**dup), np.arange(1), plan.targets)
    for name, value in (("position", len(PEPTIDE) - 1), ("fragment_charge", 2), ("ion_type", 2)):
        bad = arrays[name].copy()
        bad[0] = value
        with pytest.raises(ValueError, match="not its whole b/y ladder"):
            _check_inventory(stand_in(**{name: bad}), np.arange(1), plan.targets)


# ── M3: populations and regimes in their own types ────────────────────


@pytest.mark.parametrize("values", [[2, 1], [1.0, float("nan")], [1.0, 0.0]])
def test_a_population_that_is_not_boolean_is_refused(planted, values):
    b, pmz, _ = planted
    tar = _targets(pmz)
    bad = tar.set_column(tar.column_names.index("is_decoy"), "is_decoy", pa.array(values))
    with pytest.raises(ValueError, match="is_decoy is a boolean"):
        ladder_plan(b, bad)
    with pytest.raises(ValueError, match="is_decoy is a boolean"):
        score_ladder(b, bad, _params_set(np.random.default_rng(11)))


@pytest.mark.parametrize("name,values", [("is_decoy", [1, 2]), ("fold", [0.5, 0.5]),
                                         ("feature_version", [1.5, 1.5]), ("pass", [1.0, 1.0])])  # fmt: skip
def test_evidence_fields_in_other_types_are_refused(evidence, name, values):
    two = pa.concat_tables([evidence.slice(0, 1), evidence.slice(0, 1)])
    with pytest.raises(ValueError, match="is a boolean|is a whole number"):
        ladder_precursor_scores(_put(two, name, values))


# ── M4: a reducer's own experimental paths ────────────────────────────


@pytest.fixture(scope="module")
def labelled(tmp_path_factory):
    from test_massspec_search_ladder_marks_layout import labelled as fixture

    return fixture.__wrapped__(tmp_path_factory)


@pytest.mark.parametrize("kind", ["scorer", "ions"])
@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_a_reducers_extra_experimental_paths_reach_every_output(labelled, tmp_path, kind, layout):
    from test_massspec_search_ladder_marks_layout import _reducer, _settings

    bundle, lp, settings, whole = labelled
    given = tuple(whole) + ("fit-label",)
    name = "ladder_ions" if kind == "ions" else E
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        r = sweep(bundle, lp.plan, _settings(settings, kind), reducers=[_reducer(kind, lp, experimental=given)],
                  layout=layout, work_dir=tmp_path)  # fmt: skip
    want = list(given)
    if r.parts.get(name):
        assert json.loads(pq.read_schema(r.parts[name][0]).metadata[EXPERIMENTAL_KEY]) == want
    assert json.loads(r.table(name).schema.metadata[EXPERIMENTAL_KEY]) == want
    out = r.write(name, tmp_path / "out.parquet")
    assert json.loads(pq.read_schema(out).metadata[EXPERIMENTAL_KEY]) == want
    if kind == "scorer":
        # Every row names them, and the roll-up keeps them.
        t = r.table(name)
        assert t.num_rows and set(t.column("experimental").to_pylist()) == {json.dumps(want)}
        rolled = ladder_precursor_scores(t)
        # The roll-up's union is sorted (D56), whatever order its inputs give.
        assert json.loads(rolled.schema.metadata[EXPERIMENTAL_KEY]) == sorted(want)


# ── M5: the frozen replay's inputs ────────────────────────────────────


@pytest.fixture(scope="module")
def pilot():
    return (pq.read_table(DATA / "pairs.parquet"), pq.read_table(DATA / "ions.parquet"),
            ParameterSet.load(DATA / "parameters.parquet"))  # fmt: skip


def test_the_replay_refuses_parameters_of_another_feature_version(pilot):
    pairs, ions, ps = pilot
    assert ps.feature_version is None
    replay_pilot(pairs, ions, ps)  # the pilot's set records none, and is taken
    with pytest.raises(ValueError, match="version 4"):
        replay_pilot(pairs, ions, replace(ps, feature_version=4))


def test_the_replay_reads_folds_and_chance_counts_in_their_own_types(pilot):
    pairs, ions, ps = pilot
    fold = pairs.column("fold")[0].as_py()
    pooled = ParameterSet({(m, -1): v for (m, k), v in ps.params.items() if k == fold}, fallbacks=dict(ps.fallbacks))
    wrapped = _put(pairs, "fold", pa.array(np.full(pairs.num_rows, 2**64 - 1, np.uint64)))
    with pytest.raises(ValueError, match="fold"):
        replay_pilot(wrapped, ions, pooled)
    frac = _put(ions, "shift_hits", pa.array(ions.column("shift_hits").to_numpy().astype(np.float64) + 0.75))
    with pytest.raises(ValueError, match="whole number"):
        replay_pilot(pairs, frac, ps)
    # Whole counts given as floats are read as the counts they are.
    whole = _put(ions, "shift_hits", pa.array(ions.column("shift_hits").to_numpy().astype(np.float64)))
    np.testing.assert_array_equal(replay_pilot(pairs, whole, ps), replay_pilot(pairs, ions, ps))


# ── L1, L3: ion_llr's inputs and a broad width ────────────────────────


def _prod_params(**kw) -> LadderParameters:
    return LadderParameters(np.zeros(360), np.zeros(6), np.ones(360), np.arange(1, 11) / 5.5, np.ones(10), 0,
                            np.ones(11) * 3, objective="production", **kw)  # fmt: skip


def _llr(p, **kw):
    args = dict(cls=[0], g_bin=[0], matched=[True], error=[1.0], intensity=[100.0], percentile=[0.95],
                chance_count=[2], exposed=[9])  # fmt: skip
    return ion_llr(p, **(args | kw))


@pytest.mark.parametrize("kw", [dict(intensity=[np.nan]), dict(percentile=[np.nan]), dict(percentile=[1.5]),
                                dict(error=[np.inf]), dict(cls=[-1]), dict(cls=[360]), dict(g_bin=[6]),
                                dict(cls=[0.0]), dict(matched=[True, False]), dict(matched=[1]),
                                dict(chance_count=[2, 2])])  # fmt: skip
def test_ion_llr_refuses_malformed_ions(kw):
    with pytest.raises(ValueError):
        _llr(_prod_params(), **kw)


def test_ion_llr_takes_an_unmatched_ions_missing_observations():
    got = _llr(_prod_params(), matched=[False], error=[np.nan], intensity=[np.nan], percentile=[np.nan])
    assert got.tolist() == [math.log(0.5)]


def test_a_broad_width_tends_to_the_uniform_and_ordinary_widths_are_unchanged():
    q = 1 - math.exp(math.log1p(-2.5 / 10))
    wide = _llr(replace(_prod_params(), sigma=np.full(11, 1e308)))[0]
    assert wide == pytest.approx(math.log(0.5 + 0.5 * (10 / 5.5) / q), rel=1e-12)
    for s in (1e6, 1e12, 1e200):
        assert _llr(replace(_prod_params(), sigma=np.full(11, s)))[0] == pytest.approx(wide, rel=1e-6)
    # An ordinary width: the direct form, bit for bit.
    import torch

    norm = math.exp(-0.5 / 9) / (math.sqrt(2 * math.pi) * 3)
    direct = (torch.tensor(norm, dtype=torch.float64) / torch.erf(torch.tensor(20 / (math.sqrt(2.0) * 3),
                                                                             dtype=torch.float64))).item()  # fmt: skip
    pi, f_r, f_n = 0.5, 10 / 5.5, 1.0
    null = q / 40 * f_n
    want = math.log(pi * direct * f_r + (1 - pi) * null) - math.log(null)
    assert _llr(_prod_params())[0] == pytest.approx(want, rel=1e-15)


# ── L2: scalars through their checks ─────────────────────────────────


def test_a_dicts_and_a_tables_scalars_reach_their_checks_as_written():
    p = _prod_params()
    with pytest.raises(ValueError, match="window_ppm"):
        LadderParameters.from_dict(dict(p.as_dict(), window_ppm=True))
    with pytest.raises(ValueError, match="window_ppm"):
        LadderParameters.from_dict(dict(p.as_dict(), window_ppm="20"))
    from constellation.massspec.search.ladder.parameters import _META_KEY

    tbl = ParameterSet({("test", -1): p}).table()
    for edit in ({"mu": {"test|-1": False}}, {"window_ppm": "20"}, {"run_offsets": {"r": {"FTMS": "1"}}}):
        meta = dict(tbl.schema.metadata)
        d = json.loads(meta[_META_KEY])
        d.update(edit)
        meta[_META_KEY] = json.dumps(d).encode()
        with pytest.raises(ValueError):
            ParameterSet.from_table(tbl.replace_schema_metadata(meta))
    assert ParameterSet.from_table(tbl).key() == ParameterSet({("test", -1): p}).key()
