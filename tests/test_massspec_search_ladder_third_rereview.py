"""Regression tests for the Claude pre-review of PR A at 926333d (2026-12-25;
ladder-evidence plan §3.7, D40–D46): the boundaries, science and execution
reviewers' findings. Each test fails on 926333d unless its docstring says it
pins behaviour that was already right (a test the execution reviewer found
missing: a mutation of the fix now turns it red)."""

from __future__ import annotations

import json
import pickle
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pyarrow as pa
import pytest

from constellation.massspec.search.ladder import (
    ALL_FOLDS,
    LadderContext,
    LadderIonReducer,
    LadderScorer,
    ParameterSet,
    ParityOffset,
    ladder_precursor_scores,
    ladder_sweep_settings,
    score_ladder,
)
from constellation.massspec.search.ladder.model import LadderParameters
from test_massspec_search_ladder import MODE, PEPTIDE, _bundle, _pmz, _random_params, _run, _targets
from test_massspec_search_ladder_review import _envelope_run, _ps, _purity_params

E, I = "ladder_evidence", "ladder_ions"
OTHER = "ITMS/CID/35"


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rng = np.random.default_rng(401)
    scans, pmz = _run(rng)
    return _bundle(tmp_path_factory.mktemp("third_rereview"), scans), scans, pmz


def _plan(pmz):
    from constellation.massspec.sweep import ChannelSettings, compile_queries

    return compile_queries(_targets(pmz), levels=[2], channels=ChannelSettings.for_ladder())


def _reducer(kind: str, ps: ParameterSet):
    ctx = LadderContext(parameters=ps, mu_run=0.0)
    return LadderScorer(ctx) if kind == "scorer" else LadderIonReducer(ctx)


def _settings(kind: str):
    return ladder_sweep_settings(shadow_cells="eligible" if kind == "ions" else "matched")


def _two_modes(rng) -> tuple[ParameterSet, LadderParameters]:
    """A set whose scored mode (MODE) is not its first: the boundaries and
    science reviewers' case (S1, finding 2)."""
    p = _random_params(rng)
    return ParameterSet({(OTHER, ALL_FOLDS): p, (MODE, ALL_FOLDS): p}), p


# ── D40: a set cannot change under its key ─────────────────────────────


@pytest.mark.parametrize("kind", ["scorer", "ions"])
def test_a_non_first_modes_window_cannot_be_replaced_through_the_reducer(run, kind):
    """The reviewers' route: the scored mode replaced by one of window 5 ppm
    moved E (24.72 → 25.76) under an unchanged key, since the key describes
    the window once. Now the mapping refuses the write, and a set whose
    mappings were swapped behind the API is refused before any batch, by
    either reducer (execution L2)."""
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    ps, p = _two_modes(np.random.default_rng(402))
    red = _reducer(kind, ps)
    with pytest.raises(TypeError):
        red.context.parameters.params[(MODE, ALL_FOLDS)] = replace(p, window_ppm=5.0)
    held = red.context.parameters
    swapped = dict(held.params)
    swapped[(MODE, ALL_FOLDS)] = replace(p, window_ppm=5.0)
    object.__setattr__(held, "params", swapped)
    with pytest.raises(ValueError, match="read-only|window"):
        sweep(bundle, _plan(pmz), _settings(kind), reducers=[red])
    object.__setattr__(held, "params", MappingProxyType(swapped))
    with pytest.raises(ValueError, match="share its window"):
        sweep(bundle, _plan(pmz), _settings(kind), reducers=[red])


def test_the_feature_function_refuses_a_mode_of_another_window(run):
    """Below the reducers' check: ``_ladder_cells`` tests hits at the set's W
    and scores each mode's LLR by its own, so it refuses a resolved mode
    whose window is not the set's rather than mix the two."""
    from constellation.massspec.search.ladder.evidence import _ladder_cells
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    ps, p = _two_modes(np.random.default_rng(403))
    ctx = LadderContext(parameters=ps, mu_run=0.0)
    object.__setattr__(ps, "params", MappingProxyType({(OTHER, ALL_FOLDS): p,
                                                       (MODE, ALL_FOLDS): replace(p, window_ppm=5.0)}))  # fmt: skip
    seen = []

    class Probe:
        name, schema, gated, zero_fills = "probe", pa.schema([("x", pa.int8())]), False, True

        def reduce(self, batch):
            seen.append(1)
            _ladder_cells(batch, ctx)
            return self.schema.empty_table()

    with pytest.raises(ValueError, match="not the set's"):
        sweep(bundle, _plan(pmz), ladder_sweep_settings(), reducers=[Probe()])
    assert seen


@pytest.mark.parametrize("protocol", [4, 5])
def test_an_unpickled_set_is_rebuilt_frozen_and_checked(protocol):
    p = _random_params(np.random.default_rng(404))
    ps = ParameterSet({(MODE, ALL_FOLDS): p}, meta={"runs": {"1": {"x": [1, 2]}}})
    back = pickle.loads(pickle.dumps(ps, protocol=protocol))
    assert back.key() == ps.key()
    for mapping in (back.params, back.fallbacks, back.run_offsets, back.meta, back.meta["runs"]):
        assert isinstance(mapping, MappingProxyType)
    arr = back.params[(MODE, ALL_FOLDS)].a
    with pytest.raises(ValueError):
        arr.setflags(write=True)
    with pytest.raises(TypeError):
        back.meta["runs"]["1"]["y"] = 3


def test_provenance_cannot_change_under_the_key():
    p = _random_params(np.random.default_rng(405))
    ps = ParameterSet({(MODE, ALL_FOLDS): p}, meta={"skipped": [["m", 0]]})
    def put(mapping, key, value):
        mapping[key] = value

    for mapping, key in ((ps.meta, "skipped"), (p.extra, "x"), (ps.run_offsets, "r"), (ps.fallbacks, "*")):
        with pytest.raises(TypeError):
            put(mapping, key, {})


def test_the_key_is_taken_once(monkeypatch):
    """The per-batch recheck took the whole key again: 113 ms for 60 groups
    (boundaries finding 4). A set's key is now taken once."""
    from constellation.massspec.search.ladder import parameters as mod

    rng = np.random.default_rng(406)
    p = _random_params(rng)
    ps = ParameterSet({(f"FTMS/HCD/{20 + i}", f): p for i in range(10) for f in (ALL_FOLDS, 0, 1, 2, 3, 4)})
    calls = []
    real = mod._rows_digest
    monkeypatch.setattr(mod, "_rows_digest", lambda t: calls.append(1) or real(t))
    first = ps.key()
    for _ in range(5):
        assert ps.key() == first
    assert len(calls) <= 1


# ── D41: a canonical key ───────────────────────────────────────────────


def test_a_signed_zero_in_the_arrays_or_the_provenance_is_the_one_zero():
    p = _random_params(np.random.default_rng(407))
    a = ParameterSet({(MODE, ALL_FOLDS): replace(p, beta=np.zeros(6))}, meta={"x": 0.0, "y": [0.0]})
    b = ParameterSet({(MODE, ALL_FOLDS): replace(p, beta=-np.zeros(6))}, meta={"x": -0.0, "y": [-0.0]})
    assert a.key() == b.key()
    c = ParameterSet({(MODE, ALL_FOLDS): replace(p, extra={"z": -0.0})})
    d = ParameterSet({(MODE, ALL_FOLDS): replace(p, extra={"z": 0.0})})
    assert c.key() == d.key()


def test_a_long_array_in_the_provenance_is_keyed_whole():
    """``default=str`` printed a NumPy array of more than 1,000 values with
    an ellipsis, so two different arrays gave one key."""
    p = _random_params(np.random.default_rng(408))
    x = np.zeros(2000)
    y = x.copy()
    y[1000] = 1.0
    a = ParameterSet({(MODE, ALL_FOLDS): p}, meta={"arr": x})
    b = ParameterSet({(MODE, ALL_FOLDS): p}, meta={"arr": y})
    assert a.key() != b.key()
    assert ParameterSet.from_table(b.table()).key() == b.key()


@pytest.mark.parametrize("meta", [{1: "a", "b": 2}, {"p": Path("/x")}, {"o": object()}])
def test_provenance_that_is_not_json_is_refused_when_made(meta):
    p = _random_params(np.random.default_rng(409))
    with pytest.raises(ValueError, match="key must be a string|not JSON data"):
        ParameterSet({(MODE, ALL_FOLDS): p}, meta=meta)


def test_signed_zero_offsets_give_one_key():
    """Pins K (the execution reviewer's L1: the earlier test compared the
    objects, which are equal on any code since 0.0 == -0.0); passes on
    926333d, and fails if a normalisation is removed."""
    p = _random_params(np.random.default_rng(410), objective="parity")
    ka = ParameterSet({(MODE, ALL_FOLDS): replace(p, mu=0.0)}).key()
    kb = ParameterSet({(MODE, ALL_FOLDS): replace(p, mu=-0.0)}).key()
    assert ka == kb
    ps = ParameterSet({(MODE, ALL_FOLDS): replace(p, mu=0.0)})
    ca = LadderContext(parameters=ps, configuration="parity", parity_offset=ParityOffset((0.0,), (-0.0,)))
    cb = LadderContext(parameters=ps, configuration="parity", parity_offset=ParityOffset((-0.0,), (0.0,)))
    assert json.dumps(ca.describe(), sort_keys=True) == json.dumps(cb.describe(), sort_keys=True)
    pr = _random_params(np.random.default_rng(410))
    ma = LadderContext(parameters=ParameterSet({(MODE, ALL_FOLDS): pr}), mu_run=-0.0)
    mb = LadderContext(parameters=ParameterSet({(MODE, ALL_FOLDS): pr}), mu_run=0.0)
    assert json.dumps(ma.describe(), sort_keys=True) == json.dumps(mb.describe(), sort_keys=True)


# ── D42: one regime per acquisition, named in the engine ───────────────


@pytest.fixture(scope="module")
def two_folds(run):
    bundle, _, pmz = run
    rng = np.random.default_rng(411)
    p = _random_params(rng)
    ps = ParameterSet({(MODE, 0): p, (MODE, ALL_FOLDS): replace(p, a=np.full(360, 5.0))})
    held = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, fold=0).table(E)
    pooled = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0).table(E)
    return held, pooled


@pytest.mark.parametrize("order", [0, 1])
def test_targets_and_decoys_of_one_acquisition_are_of_one_regime(two_folds, order):
    """A target held out of fold 0 and its decoy scored pooled, in one
    acquisition, were reduced together (S2; boundaries 1a): different keys,
    so the per-key rule never saw them."""
    held, pooled = two_folds
    target = held.filter(pa.compute.invert(held.column("is_decoy")))
    decoy = pooled.filter(pooled.column("is_decoy"))
    assert target.num_rows and decoy.num_rows
    parts = [target, decoy] if order == 0 else [decoy, target]
    with pytest.raises(ValueError, match="several folds or feature versions"):
        ladder_precursor_scores(pa.concat_tables(parts), max_rows=1)


def test_scores_of_two_regimes_are_never_under_one_engine(two_folds):
    """Reduced apart, as D35 asked, fold-0 and pooled scores came out with
    identical keys, engine included (S3): joined later, they mixed."""
    held, pooled = two_folds
    a = set(ladder_precursor_scores(held).column("engine").to_pylist())
    b = set(ladder_precursor_scores(pooled).column("engine").to_pylist())
    assert a.isdisjoint(b)
    key = held.column("parameters")[0].as_py()
    from constellation.massspec.search.ladder import ladder_engine

    assert a == {ladder_engine(key, 0, 3)} and b == {ladder_engine(key, ALL_FOLDS, 3)}
    assert "held-out" in next(iter(a)) and "pooled" in next(iter(b))


def test_held_out_scores_of_different_folds_share_their_engine(run):
    """Cross-fitting scores each acquisition held out of its own fold: their
    scores pool under one engine, as cross-validation needs. A permission
    kept (passes on 926333d): the regime check is per acquisition."""
    bundle, _, pmz = run
    p = _random_params(np.random.default_rng(412))
    ps = ParameterSet({(MODE, 0): p, (MODE, 1): p})
    a = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, fold=0, acquisition_id=1).table(E)
    b = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, fold=1, acquisition_id=2).table(E)
    out = ladder_precursor_scores(pa.concat_tables([a, b]), max_rows=1)
    assert len(set(out.column("engine").to_pylist())) == 1
    assert sorted(set(out.column("acquisition_id").to_pylist())) == [1, 2]


def test_a_given_engine_never_names_two_parameter_sets(run):
    """``engine=`` relabelled two sets as one and took the max across them
    (S4; boundaries 1b)."""
    bundle, _, pmz = run
    rng = np.random.default_rng(413)
    a = score_ladder(bundle, _targets(pmz), _ps(_random_params(rng)), layout="scan_major", mu_run=0.0).table(E)
    b = score_ladder(bundle, _targets(pmz), _ps(_random_params(rng)), layout="scan_major", mu_run=0.0).table(E)
    with pytest.raises(ValueError, match="parameter sets"):
        ladder_precursor_scores(pa.concat_tables([a, b]), engine="ladder", max_rows=1)
    assert ladder_precursor_scores(a, engine="ladder").num_rows == 2


def test_ion_rows_carry_their_regime(run):
    """The ion rows a fit and competition read named neither their
    parameters nor their feature version, and their fold was nullable (S7;
    boundaries finding 8)."""
    from constellation.massspec.search.ladder import FEATURE_SET
    from constellation.massspec.search.ladder.schemas import LADDER_ION_TABLE
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    assert LADDER_ION_TABLE.metadata[b"schema_version"] == b"4"
    assert not LADDER_ION_TABLE.field("fold").nullable and not LADDER_ION_TABLE.field("feature_version").nullable
    ps = _ps(_random_params(np.random.default_rng(414)))
    res = score_ladder(bundle, _targets(pmz), ps, layout="scan_major", mu_run=0.0, per_ion=True)
    ions = res.table(I)
    assert ions.num_rows
    assert set(ions.column("parameters").to_pylist()) == {res.table(E).column("parameters")[0].as_py()}
    assert set(ions.column("feature_version").to_pylist()) == {FEATURE_SET["version"]}
    bare = LadderIonReducer(LadderContext(window=20.0, supply="scan"))
    rows = sweep(bundle, _plan(pmz), _settings("ions"), reducers=[bare]).table(I)
    assert rows.num_rows and rows.column("parameters").null_count == rows.num_rows


@pytest.mark.parametrize("field,value", [("role", ""), ("feature_version", 0)])
def test_the_roll_up_refuses_an_empty_role_and_a_zero_feature_version(two_folds, field, value):
    """Pins F (execution L3): these refusals had no test; passes on 926333d,
    and fails if either check is removed."""
    held, _ = two_folds
    one = held.slice(0, 1)
    i = one.schema.get_field_index(field)
    bad = one.set_column(i, one.schema.field(field), pa.array([value], one.schema.field(field).type))
    with pytest.raises(ValueError):
        ladder_precursor_scores(bad)


# ── D43: scalars exactly ───────────────────────────────────────────────


def test_bools_and_strings_are_not_numbers():
    p = _random_params(np.random.default_rng(415))
    ps = _ps(p)
    for bad in (True, "5"):
        with pytest.raises(ValueError, match="mu_run"):
            LadderContext(parameters=ps, mu_run=bad)
        with pytest.raises(ValueError, match="offset"):
            ParameterSet({(MODE, ALL_FOLDS): p}, run_offsets={"r": {"FTMS": bad}})
        with pytest.raises(ValueError, match="window_ppm"):
            replace(p, window_ppm=bad)
        with pytest.raises(ValueError, match="mu"):
            replace(p, mu=bad)
    with pytest.raises(ValueError, match="knot"):
        ParityOffset((True,), (0.0,))
    with pytest.raises(ValueError, match="knot"):
        ParityOffset((0.0,), ("2",))


def test_a_sweep_needs_an_acquisition_id(run):
    from constellation.massspec.sweep.engine import sweep

    bundle, _, pmz = run
    with pytest.raises(ValueError, match="acquisition_id"):
        ladder_sweep_settings(acquisition_id=None)
    st = replace(ladder_sweep_settings(), acquisition_id=None)
    red = LadderScorer(LadderContext(parameters=_ps(_random_params(np.random.default_rng(416))), mu_run=0.0))
    with pytest.raises(ValueError, match="acquisition_id"):
        sweep(bundle, _plan(pmz), st, reducers=[red])


# ── D44: a purity g is bound to its MS1 tolerance ──────────────────────


@pytest.fixture(scope="module")
def purity_run(tmp_path_factory):
    from constellation.massspec.search.ladder.scorer import ladder_plan

    bundle, t, _ = _envelope_run(tmp_path_factory.mktemp("purity"), PEPTIDE, 2, "tol")
    return bundle, t, ladder_plan(bundle, t, supply="purity")


def test_a_purity_set_records_its_ms1_tolerance():
    p = _purity_params(np.random.default_rng(417))
    ten = ParameterSet({(MODE, ALL_FOLDS): p})
    assert ten.ms1_tolerance == (10.0, "ppm")
    thirty = ParameterSet({(MODE, ALL_FOLDS): p}, ms1_tolerance=(30, "ppm"))
    assert thirty.ms1_tolerance == (30.0, "ppm") and thirty.key() != ten.key()
    assert ParameterSet.from_table(thirty.table()).ms1_tolerance == (30.0, "ppm")
    with pytest.raises(ValueError, match="MS1 tolerance"):
        ParameterSet({(MODE, ALL_FOLDS): _random_params(np.random.default_rng(417))}, ms1_tolerance=(10.0, "ppm"))


@pytest.mark.parametrize("entry", ["scorer", "ions", "cells"])
def test_a_sweep_at_another_ms1_tolerance_is_refused(purity_run, entry):
    """10 and 30 ppm gave purity bins 0 and 2 and E 36.0 and 39.0 under one
    parameters key, merged by the roll-up (boundaries finding 3)."""
    from constellation.massspec.search.ladder import ladder_cells
    from constellation.massspec.sweep.engine import sweep

    bundle, t, lp = purity_run
    ps = ParameterSet({(MODE, ALL_FOLDS): _purity_params(np.random.default_rng(418))})
    ctx = LadderContext(parameters=ps, mu_run=0.0)
    st = ladder_sweep_settings(purity=True, ms1_tolerance=(30.0, "ppm"),
                               shadow_cells="eligible" if entry == "ions" else "matched")  # fmt: skip
    if entry == "cells":
        seen = []

        class Probe:
            name, schema, gated, zero_fills = "probe", pa.schema([("x", pa.int8())]), False, True

            def reduce(self, batch):
                seen.append(1)
                ladder_cells(batch, ctx)
                return self.schema.empty_table()

        red = Probe()
    else:
        red = (LadderScorer if entry == "scorer" else LadderIonReducer)(ctx, lp.totals)
    with pytest.raises(ValueError, match="MS1 tolerance"):
        sweep(bundle, lp.plan, st, reducers=[red])
    ok = ladder_sweep_settings(purity=True, shadow_cells="eligible" if entry == "ions" else "matched")
    if entry != "cells":
        sweep(bundle, lp.plan, ok, reducers=[(LadderScorer if entry == "scorer" else LadderIonReducer)(ctx, lp.totals)])


def test_score_ladder_sweeps_ms1_at_the_parameters_tolerance(purity_run):
    bundle, t, _ = purity_run
    ps = ParameterSet({(MODE, ALL_FOLDS): _purity_params(np.random.default_rng(419))}, ms1_tolerance=(30.0, "ppm"))
    res = score_ladder(bundle, t, ps, layout="scan_major", mu_run=0.0)
    record = json.loads(res.metadata[E][b"x.massspec.ladder"])
    assert record["ms1_tolerance"] == [30.0, "ppm"]
    with pytest.raises(ValueError, match="MS1 tolerance"):
        score_ladder(bundle, t, ps, layout="scan_major", mu_run=0.0, ms1_tolerance=(10.0, "ppm"))


# ── D45: E is marked a ranking statistic ───────────────────────────────


def test_every_output_says_e_is_uncalibrated(run):
    from constellation.massspec.search.ladder import FEATURE_SET

    bundle, _, pmz = run
    assert FEATURE_SET["calibrated"] is False
    res = score_ladder(bundle, _targets(pmz), _ps(_random_params(np.random.default_rng(420))), layout="scan_major",
                       mu_run=0.0, per_ion=True)  # fmt: skip
    for name in (E, I):
        assert json.loads(res.metadata[name][b"x.massspec.feature_set"])["calibrated"] is False
