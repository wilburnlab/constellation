"""The Claude review of PR B after the PR A merge (D55–D61): a set fitted
before D54 refused wherever it would score, a labelled fit's parameters
marking their scores, marks in one order and checked, a stamped file's mark
read from its stamp too, rows of no recorded feature version giving a set
of none, and low exposure judged against what each cell could expose."""

from __future__ import annotations

import dataclasses
import json
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from _ladder_own import own_shifts
from test_massspec_search_ladder import PEPTIDE, _ladder
from test_massspec_search_ladder_fit import SETTINGS, _record, _synthetic
from test_massspec_search_ladder_rereview import _edge_scan, _flat, _ion
from test_massspec_search_ladder_review import _ps, _sc, _target

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.search.ladder import ParityOffset
from constellation.massspec.search.ladder import fit as F
from constellation.massspec.search.ladder.evidence import LadderContext
from constellation.massspec.search.ladder.model import thaw_json
from constellation.massspec.search.ladder.parameters import ParameterSet
from constellation.massspec.search.ladder.schemas import LADDER_PARAMETER_TABLE
from constellation.massspec.search.ladder.scorer import (
    FEATURE_SET,
    LadderIonReducer,
    LadderScorer,
    _experimental_paths,
    check_feature_set,
)
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

_fit_ladder = partial(F.fit_ladder, unverified=True)
PATHS = ["the purity floor", "the lighter forms of labelled ions"]  # not sorted
DATA = Path(__file__).parent / "data" / "ladder_pilot"


def _with(table: pa.Table, *, version=True, exposable=None) -> pa.Table:
    """``table`` with the columns ``ladder_ion_rows`` writes: the feature
    version, and ``exposable`` (a column of each row's) as
    ``shadow_exposable``."""
    if version:
        table = table.append_column("feature_version", pa.array([FEATURE_SET["version"]] * table.num_rows, pa.int16()))
    if exposable is not None:
        table = table.append_column("shadow_exposable", pa.array(np.asarray(exposable), pa.int16()))
    return table


def _mark(table: pa.Table, raw: bytes | None) -> pa.Table:
    if raw is None:
        return table
    return table.replace_schema_metadata({**(table.schema.metadata or {}), EXPERIMENTAL_KEY: raw})


def _exposable(ions: pa.Table) -> np.ndarray:
    """Even queries' cells could expose only what their scan acquired, odd
    queries' all 40: the latter are the cells with positions unacquired."""
    n = ions.column("shadow_exposed").to_numpy()
    return np.where(ions.column("query").to_numpy() % 2 == 0, n, 40)


def _split(ions: pa.Table, tmp: Path, order: tuple[str, str]) -> list[Path]:
    """The rows as two files, the first two runs' marked ``["x"]``, the
    other two's ``["y", "w"]``, named in ``order``."""
    acq = ions.column("acquisition_id")
    lo = pc.less(acq, 102)
    files = {"a": _mark(ions.filter(lo), json.dumps(["x"]).encode()),
             "b": _mark(ions.filter(pc.invert(lo)), json.dumps(["y", "w"]).encode())}  # fmt: skip
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for name in order:
        pq.write_table(files[name], tmp / f"{name}.parquet")
        out.append(tmp / f"{name}.parquet")
    return out


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


@pytest.fixture(scope="module")
def rows():
    ions, pairs, runs = _synthetic()
    return _with(ions, exposable=_exposable(ions)), pairs, runs


@pytest.fixture(scope="module")
def fits(rows, tmp_path_factory):
    ions, pairs, runs = rows
    d = tmp_path_factory.mktemp("order")
    ab = _quiet(_fit_ladder, _split(ions, d / "ab", ("a", "b")), pairs, runs, settings=SETTINGS, work_dir=d / "w1")
    ba = _quiet(_fit_ladder, _split(ions, d / "ba", ("b", "a")), pairs, runs, settings=SETTINGS, work_dir=d / "w2")
    return ab, ba


@pytest.fixture(scope="module")
def versionless(rows, tmp_path_factory):
    ions, pairs, runs = rows
    d = tmp_path_factory.mktemp("versionless")
    # Rows before LADDER_ION_TABLE v5 have no shadow_exposable either.
    pq.write_table(ions.drop_columns(["feature_version", "shadow_exposable"]), d / "part-0.parquet")
    return _quiet(_fit_ladder, d / "part-0.parquet", pairs, runs, settings=SETTINGS, work_dir=d / "w").parameters


# ── F1 (boundaries, Medium), D55: a set fitted before D54 ──────────────


def test_a_set_fitted_before_d54_is_refused_by_the_context(fits):
    ps = fits[0].parameters
    LadderContext(parameters=ps, configuration="production")  # this version's: accepted
    meta = thaw_json(ps.meta)
    for version in (3, 4):
        old = dataclasses.replace(ps, meta={**meta, "feature_set": {**FEATURE_SET, "version": version}},
                                  feature_version=None)  # fmt: skip
        # As a2912b0 saved it: no feature_version, feature set 3. The context
        # (and so ladder_cells, which takes one) accepted it.
        with pytest.raises(ValueError, match="older version"):
            LadderContext(parameters=old, configuration="production")


def test_a_production_table_of_schema_version_3_is_refused(fits):
    ps = fits[0].parameters
    t = ps.table()
    assert t.schema.metadata[b"schema_version"] == b"4" == LADDER_PARAMETER_TABLE.metadata[b"schema_version"]
    assert ParameterSet.from_table(t).key() == ps.key()
    v3 = t.replace_schema_metadata({**t.schema.metadata, b"schema_version": b"3"})
    with pytest.raises(ValueError, match="schema version 3 was fitted before"):
        ParameterSet.from_table(v3)
    # A v3 table of a set that is not a production fit's is read as before:
    # the pilot's, and a hand-built set's.
    pilot = pq.read_table(DATA / "parameters.parquet")
    assert pilot.schema.metadata[b"schema_version"] == b"3"
    ParameterSet.load(DATA / "parameters.parquet")
    meta = thaw_json(ps.meta)
    hand = dataclasses.replace(ps, meta={**meta, "fit": "by hand"}).table()
    hand = hand.replace_schema_metadata({**hand.schema.metadata, b"schema_version": b"3"})
    assert ParameterSet.from_table(hand).meta["fit"] == "by hand"


# ── F5 (boundaries), D59: rows that record no feature version ──────────


def test_rows_without_a_feature_version_give_a_set_of_none_that_does_not_score(fits, versionless, tmp_path):
    assert fits[0].parameters.feature_version == FEATURE_SET["version"]
    assert versionless.feature_version is None  # was the code's version, unconditionally
    # Rows that do not say what a cell could expose are counted apart (D61).
    diags = [p.extra["chance"] for p in versionless.params.values() if "chance" in p.extra]
    assert diags and all(d["exposable_unknown"] == d["null_cells"] > 0 and d["exposure_below_exposable"] == 0
                         for d in diags)  # fmt: skip
    with pytest.raises(ValueError, match="record no feature version"):
        LadderContext(parameters=versionless, configuration="production")
    with pytest.raises(ValueError, match="record no feature version"):
        check_feature_set(versionless)
    check_feature_set(versionless, scoring=False)  # fit_offsets gives it offsets
    ctx = LadderContext(parameters=fits[0].parameters, configuration="production")
    object.__setattr__(ctx, "parameters", versionless)
    with pytest.raises(ValueError, match="record no feature version"):
        LadderScorer(context=ctx, totals=object())
    with pytest.raises(ValueError, match="record no feature version"):
        LadderIonReducer(context=ctx, totals=object())


def test_stamps_count_files_without_a_feature_version(rows, tmp_path):
    ions = rows[0].slice(0, 10)
    pq.write_table(ions, tmp_path / "a.parquet")
    pq.write_table(ions.drop_columns(["feature_version"]), tmp_path / "b.parquet")
    assert F._stamps([tmp_path / "a.parquet"], SETTINGS, True)[5] == 0
    assert F._stamps([tmp_path / "a.parquet", tmp_path / "b.parquet"], SETTINGS, True)[5] == 1


# ── F2 (boundaries) / F5 (science), D56: one order ─────────────────────


def test_the_order_the_files_are_named_in_does_not_change_the_key(fits):
    ab, ba = fits[0].parameters, fits[1].parameters
    assert list(ab.meta["experimental"]) == list(ba.meta["experimental"]) == ["w", "x", "y"]
    assert ab.key() == ba.key()
    assert json.loads(fits[0].trace.schema.metadata[EXPERIMENTAL_KEY]) == ["w", "x", "y"]


def test_the_scorer_reads_marks_in_one_order():
    t = pa.table({"x": [1]})
    a, b = _mark(t, json.dumps(["y", "w"]).encode()), _mark(t, json.dumps(["x"]).encode())
    assert _experimental_paths([a, b]) == _experimental_paths([b, a]) == ["w", "x", "y"]
    assert _experimental_paths([t], [json.dumps(["y"]), json.dumps(["x", "y"])]) == ["x", "y"]


# ── F3 (boundaries), D57: a mark is checked ────────────────────────────

BAD = [b'"abc"', b"[1, null]", b"{}", b"null", b"not json", b'["x", "x"]', b'[""]', b"3"]


@pytest.mark.parametrize("raw", BAD)
def test_a_malformed_mark_is_refused_naming_its_file(rows, tmp_path, raw):
    path = tmp_path / "bad.parquet"
    pq.write_table(_mark(rows[0].slice(0, 10), raw), path)
    with pytest.raises(ValueError, match="bad.parquet"):
        F._stamps([path], SETTINGS, True)


@pytest.mark.parametrize("raw", BAD)
def test_the_scorer_refuses_a_malformed_mark(raw):
    with pytest.raises(ValueError, match="experimental mark"):
        _experimental_paths([_mark(pa.table({"x": [1]}), raw)])
    with pytest.raises(ValueError, match="experimental mark"):
        _experimental_paths([pa.table({"x": [1]})], [raw.decode()])


# ── F4 (boundaries) / F4 (science), D58: a stamped file's mark ─────────


def _stamped_file(rows, path, top, inner):
    rec = _record(100, "run0", SETTINGS.supply, SETTINGS.raw_ppm, SETTINGS.window_ppm)
    if inner is not None:
        rec["sweep"] = {"stamps": {EXPERIMENTAL_KEY.decode(): json.dumps(inner)}}
    meta = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": b"k"}
    if top is not None:
        meta[EXPERIMENTAL_KEY] = json.dumps(top).encode()
    ions = rows[0].slice(0, 10)
    ions = ions.filter(pc.equal(ions.column("acquisition_id"), 100))
    pq.write_table(ions.replace_schema_metadata(meta), path)
    return path


def test_a_stamped_files_mark_is_read_from_the_file_and_its_stamp(rows, tmp_path):
    path = _stamped_file(rows, tmp_path / "s.parquet", PATHS, PATHS)
    assert F._stamps([path], SETTINGS, False)[4] == sorted(PATHS)  # the production path (science mutant L)
    with pytest.raises(ValueError, match="ladder stamp"):
        F._stamps([_stamped_file(rows, tmp_path / "inner.parquet", None, PATHS)], SETTINGS, False)
    with pytest.raises(ValueError, match="ladder stamp"):
        F._stamps([_stamped_file(rows, tmp_path / "top.parquet", PATHS, None)], SETTINGS, False)
    with pytest.raises(ValueError, match="ladder stamp"):
        F._stamps([_stamped_file(rows, tmp_path / "other.parquet", PATHS, PATHS[:1])], SETTINGS, False)
    assert F._stamps([_stamped_file(rows, tmp_path / "none.parquet", None, None)], SETTINGS, False)[4] == []


def test_a_fit_of_stamped_marked_rows_is_marked(rows, tmp_path):
    ions, pairs, runs = rows
    d = tmp_path / "rows"
    d.mkdir()
    for acq in pc.unique(ions.column("acquisition_id")).to_pylist():
        rec = _record(acq, f"run{acq - 100}", SETTINGS.supply, SETTINGS.raw_ppm, SETTINGS.window_ppm,
                      sweep={"stamps": {EXPERIMENTAL_KEY.decode(): json.dumps(PATHS)}})  # fmt: skip
        meta = {b"x.massspec.ladder": json.dumps(rec).encode(), b"x.massspec.ladder.key": str(acq).encode(),
                EXPERIMENTAL_KEY: json.dumps(PATHS).encode()}  # fmt: skip
        part = ions.filter(pc.equal(ions.column("acquisition_id"), acq))
        pq.write_table(part.replace_schema_metadata(meta), d / f"acq-{acq}.parquet")
    with pytest.warns(ExperimentalWarning):
        fit = F.fit_ladder(d, pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")
    assert list(fit.parameters.meta["experimental"]) == sorted(PATHS)
    assert fit.parameters.feature_version == FEATURE_SET["version"]


# ── F6 (boundaries) / F3 (science), D61: low exposure ──────────────────


def test_low_exposure_is_judged_against_what_each_cell_could_expose(rows, fits):
    ions, pairs, _ = rows
    # The null cells, once each, and those of them with positions unacquired.
    null = pairs.filter(pc.equal(pairs.column("role"), "null")).select(["acquisition_id", "query", "scan"])
    cells = ions.group_by(["acquisition_id", "query", "scan", "channel"]).aggregate(
        [("shadow_exposed", "min"), ("shadow_exposable", "min")])  # fmt: skip
    cells = cells.join(null, keys=["acquisition_id", "query", "scan"], join_type="inner")
    short = int(pc.sum(pc.less(cells.column("shadow_exposed_min"), cells.column("shadow_exposable_min"))).as_py())
    below_40 = int(pc.sum(pc.less(cells.column("shadow_exposed_min"), 40)).as_py())
    assert 0 < short < below_40  # even queries' cells are short of 40 but not of what they could expose
    ps = fits[0].parameters
    diags = [p.extra["chance"] for p in ps.params.values() if "chance" in p.extra]
    assert sum(d["null_cells"] for d in diags) == cells.num_rows
    assert sum(d["exposure_below_exposable"] for d in diags) == short
    assert all(d["exposable_unknown"] == 0 and "exposure_below_40" not in d for d in diags)
    gate = ps.meta["chance_model"]["deployment_gates"][0]
    assert "n_a < 40" not in gate and "exposable" in gate


def test_rows_that_could_expose_less_than_they_did_are_refused(rows, tmp_path):
    ions, pairs, runs = rows
    bad = ions.set_column(ions.schema.get_field_index("shadow_exposable"), "shadow_exposable",
                          pc.subtract(ions.column("shadow_exposed"), pa.scalar(1, pa.int16())))  # fmt: skip
    pq.write_table(bad, tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="shadow_exposable outside"):
        _quiet(_fit_ladder, tmp_path / "bad.parquet", pairs, runs, settings=SETTINGS, work_dir=tmp_path / "w")


def test_ion_rows_say_what_each_cell_could_expose(tmp_path):
    rng = np.random.default_rng(611)
    full, a, pmz = _edge_scan(tmp_path, "full")
    half, _, _ = _edge_scan(tmp_path, "half", hi=_ladder(PEPTIDE)[-1][6])
    t = _target(PEPTIDE, precursor_mz=pmz)
    it, _, num, fz, theo = _ladder(PEPTIDE)
    n_own = len(own_shifts(PEPTIDE, int(it[6]), int(num[6]), int(fz[6]), float(theo[6])))
    assert 0 < n_own < 20
    ps = _ps(_flat(rng))
    r_full, r_half = _ion(_sc(full, t, ps, mu_run=0.0), a), _ion(_sc(half, t, ps, mu_run=0.0), a)
    # Every position acquired in the first, half in the second: both could
    # expose the 40 less the ion's own isotopes'.
    assert (r_full["shadow_exposed"], r_full["shadow_exposable"]) == (40 - n_own, 40 - n_own)
    assert (r_half["shadow_exposed"], r_half["shadow_exposable"]) == (20, 40 - n_own)
    # Parity excludes no own isotope.
    par = _ps(_flat(rng, objective="parity"))
    r_par = _ion(_sc(full, t, par, parity_offset=ParityOffset((0.0,), (0.0,))), a)
    assert r_par["shadow_exposable"] == 40


# ── F2 (science, Medium), D60: a labelled fit's parameters mark their scores ──


def test_scores_made_with_a_marked_set_are_marked(tmp_path):
    rng = np.random.default_rng(612)
    full, a, pmz = _edge_scan(tmp_path, "full")
    t = _target(PEPTIDE, precursor_mz=pmz)
    p = _flat(rng)
    plain = _sc(full, t, _ps(p), mu_run=0.0)
    assert plain.table("ladder_evidence").column("experimental").null_count == plain.table("ladder_evidence").num_rows
    assert EXPERIMENTAL_KEY not in plain.metadata["ladder_evidence"]
    with pytest.warns(ExperimentalWarning, match="these parameters were fitted on labelled rows"):
        res = _sc(full, t, _ps(p, meta={"experimental": sorted(PATHS)}), mu_run=0.0)
    ev = res.table("ladder_evidence")
    assert ev.num_rows and set(ev.column("experimental").to_pylist()) == {json.dumps(sorted(PATHS))}
    assert json.loads(res.metadata["ladder_evidence"][EXPERIMENTAL_KEY]) == sorted(PATHS)
    assert json.loads(res.metadata["ladder_ions"][EXPERIMENTAL_KEY]) == sorted(PATHS)
    assert set(res.table("ladder_ions").column("parameters").to_pylist()) == {_ps(p, meta={
        "experimental": sorted(PATHS)}).key()}  # fmt: skip


def test_a_reducer_of_a_marked_set_names_its_paths_in_its_schemas(fits):
    ps = fits[0].parameters
    ctx = LadderContext(parameters=ps, configuration="production")
    with pytest.warns(ExperimentalWarning):
        scorer = LadderScorer(context=ctx, totals=object(), per_ion=True)
    for schema in scorer.outputs.values():
        assert json.loads(schema.metadata[EXPERIMENTAL_KEY]) == ["w", "x", "y"]
    with pytest.warns(ExperimentalWarning):
        given = LadderScorer(context=ctx, totals=object(), experimental=("z",))
    assert json.loads(given.outputs["ladder_evidence"].metadata[EXPERIMENTAL_KEY]) == ["z", "w", "x", "y"]
    with pytest.warns(ExperimentalWarning):
        reducer = LadderIonReducer(context=ctx, totals=object())
    assert json.loads(reducer.outputs["ladder_ions"].metadata[EXPERIMENTAL_KEY]) == ["w", "x", "y"]


def test_offsets_for_a_marked_set_warn_for_its_paths_on_unmarked_rows(fits, tmp_path):
    ions, pairs, runs = _synthetic(seed=5, n_train=150, n_null=0, offsets=(-4.0, 6.0, 1.5, -0.5), prefix="new",
                                   acq0=200)  # fmt: skip
    pq.write_table(_with(ions), tmp_path / "part-0.parquet")
    with pytest.warns(ExperimentalWarning):
        ps, _ = F.fit_offsets(tmp_path / "part-0.parquet", pairs, runs, fits[0].parameters, settings=SETTINGS,
                              work_dir=tmp_path / "w", unverified=True)  # fmt: skip
    assert list(ps.meta["experimental"]) == ["w", "x", "y"]
