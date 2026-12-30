"""The Claude review of PR A after the §1.3 merge (ladder-evidence plan,
"PR A after the §1.3 merge: the Claude review", D49–D53). Each test fails on
9ba7866: fragment isotopes and every other channel setting the ladder was
not built on are refused by every entry point (F1, D49); a sweep's MS2
shadows are held to the ladder's field by field (F2, D49); parity counts all
40 shadow positions as the pilot did (science F2, D50, feature version 5);
the precursor scores keep the experimental mark from the rows and from every
table, child and file (F3, D51); a sweep's part files carry the mark and the
feature set (F4, D52); a parameter set records the feature version it was
fitted on and is refused under another (F6, D53)."""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from _ladder_own import own_shifts
from constellation.massspec.search.ladder import ladder_precursor_scores
from test_massspec_search_ladder import ALL_FOLDS, MODE, PEPTIDE, _bundle, _ladder, _ms2, _pmz
from test_massspec_search_ladder_merge_f13 import EXPERIMENTAL, LABELLED, SP, _scan, score_ladder_at
from test_massspec_search_ladder_rereview import _flat, _ion
from test_massspec_search_ladder_review import _ps, _sc, _target

E, I = "ladder_evidence", "ladder_ions"
FEATURE_SET_KEY = b"x.massspec.feature_set"


def _ladder_channels(**kw):
    from constellation.massspec.peptide.channels import ChannelSettings

    return replace(ChannelSettings.for_ladder(), **kw)


def _sweep(bundle, plan, reducer, *, configuration="production", cells="matched", shadows=None):
    from constellation.massspec.search.ladder.scorer import ladder_sweep_settings
    from constellation.massspec.sweep.engine import sweep

    settings = ladder_sweep_settings(shadow_cells=cells, configuration=configuration)
    if shadows is not None:
        settings = replace(settings, shadows={2: shadows})
    return sweep(bundle, plan, settings, reducers=[reducer], layout="scan_major")


def _reducer(kind, ps=None):
    from constellation.massspec.search.ladder import LadderContext
    from constellation.massspec.search.ladder.scorer import LadderIonReducer, LadderScorer

    if kind == "scorer":
        return LadderScorer(context=LadderContext(parameters=ps or _ps(_flat(np.random.default_rng(1))),
                                                  mu_run=0.0))  # fmt: skip
    return LadderIonReducer(context=LadderContext(window=20.0, supply="scan"))


# ── F1: the ladder's channels, field by field ──────────────────────────


@pytest.mark.parametrize("n", [2, 3])
def test_ladder_plan_refuses_fragment_isotopes(tmp_path, n):
    from constellation.massspec.search.ladder.scorer import ladder_plan

    bundle, pmz = _scan(tmp_path, "p", PEPTIDE)
    with pytest.raises(ValueError, match="fragment_isotopes"):
        ladder_plan(bundle, _target(PEPTIDE, precursor_mz=pmz), channels=_ladder_channels(fragment_isotopes=n))


@pytest.mark.parametrize("n", [2, 3])
def test_score_ladder_refuses_fragment_isotopes(tmp_path, n):
    bundle, pmz = _scan(tmp_path, "s", PEPTIDE)
    with pytest.raises(ValueError, match="fragment_isotopes"):
        _sc(bundle, _target(PEPTIDE, precursor_mz=pmz), _ps(_flat(np.random.default_rng(2))), mu_run=0.0,
            channels=_ladder_channels(fragment_isotopes=n))  # fmt: skip


@pytest.mark.parametrize("kind", ["scorer", "ions"])
@pytest.mark.parametrize("n", [2, 3])
def test_the_reducers_refuse_a_plan_of_fragment_isotopes(tmp_path, kind, n):
    """A plan compiled outside ``ladder_plan`` reaches the reducers through
    the sweep's own check (``check_sweep``)."""
    from constellation.massspec.sweep import compile_queries

    bundle, pmz = _scan(tmp_path, "r", PEPTIDE)
    plan = compile_queries(_target(PEPTIDE, precursor_mz=pmz), levels=[2],
                           channels=_ladder_channels(fragment_isotopes=n))  # fmt: skip
    with pytest.raises(ValueError, match="fragment_isotopes"):
        _sweep(bundle, plan, _reducer(kind), cells="matched" if kind == "scorer" else "eligible")


def test_isotope_channels_are_refused_whatever_the_settings_say(tmp_path):
    """The channels themselves are read, not only the settings: a plan whose
    settings were replaced by the ladder's keeps its M+1 channels."""
    from constellation.massspec.peptide.channels import ChannelSettings
    from constellation.massspec.search.ladder.evidence import _check_channels
    from constellation.massspec.sweep import compile_queries

    plan = compile_queries(_target(PEPTIDE, precursor_mz=_pmz(PEPTIDE, 2)), levels=[2],
                           channels=_ladder_channels(fragment_isotopes=2))  # fmt: skip
    object.__setattr__(plan, "settings", ChannelSettings.for_ladder())
    with pytest.raises(ValueError, match="monoisotopic"):
        _check_channels(plan)


@pytest.mark.parametrize("field, value", [("fragment_isotopes", 2), ("max_fragment_charge", 3),
                                          ("min_fragment_mz", 200.0)])  # fmt: skip
def test_every_fragment_field_is_compared_by_attribute(field, value):
    """By the settings' attributes, not ``to_dict()`` (which leaves out
    ``fragment_isotopes`` at 1); the MS1 fields alone are free."""
    from constellation.massspec.search.ladder.evidence import _check_channels
    from constellation.massspec.sweep import compile_queries

    from constellation.massspec.peptide.ions import IonType

    t = _target(PEPTIDE, precursor_mz=_pmz(PEPTIDE, 2))
    _check_channels(compile_queries(t, levels=[2], channels=_ladder_channels(n_isotopes=3, top_isotopes=None)))
    # The series as a set: y and b in either order are the ladder.
    _check_channels(compile_queries(t, levels=[2], channels=_ladder_channels(ion_types=(IonType.Y, IonType.B))))
    plan = compile_queries(t, levels=[2], channels=_ladder_channels(**{field: value}))
    with pytest.raises(ValueError, match=field):
        _check_channels(plan, channels=False)


# ── F2: the shadows, field by field ────────────────────────────────────


@pytest.mark.parametrize("kind", ["scorer", "ions"])
@pytest.mark.parametrize("field, value", [("own_floor", 1e-4), ("enrichment", 0.95),
                                          ("label_enrichment", {"15N": 0.97}), ("cap", 10),
                                          ("exclude_own", False), ("own_losses", ("H2O", "NH3"))])  # fmt: skip
def test_the_reducers_refuse_shadows_of_another_floor_or_enrichment(tmp_path, kind, field, value):
    """A fit and a score cannot count chance under different own-isotope
    rules: every field but ``cells`` is the ladder's."""
    from constellation.massspec.search.ladder.evidence import ladder_shadows
    from constellation.massspec.sweep import compile_queries

    bundle, pmz = _scan(tmp_path, "sh", PEPTIDE)
    plan = compile_queries(_target(PEPTIDE, precursor_mz=pmz), levels=[2], channels=_ladder_channels())
    cells = "matched" if kind == "scorer" else "eligible"
    shadows = replace(ladder_shadows("production", cells=cells), **{field: value})
    with pytest.raises(ValueError, match=field):
        _sweep(bundle, plan, _reducer(kind), cells=cells, shadows=shadows)
    # The ladder's own are taken (a pin).
    _sweep(bundle, plan, _reducer(kind), cells=cells)


def test_parity_refuses_shadows_that_exclude_own_isotopes(tmp_path):
    from constellation.massspec.search.ladder import LadderContext, ParityOffset
    from constellation.massspec.search.ladder.evidence import ladder_shadows
    from constellation.massspec.search.ladder.scorer import LadderScorer, ladder_sweep_settings
    from constellation.massspec.sweep import compile_queries

    assert ladder_sweep_settings(configuration="parity").shadows_for(2).exclude_own is False
    assert ladder_sweep_settings().shadows_for(2).exclude_own is True
    bundle, pmz = _scan(tmp_path, "par", PEPTIDE)
    plan = compile_queries(_target(PEPTIDE, precursor_mz=pmz), levels=[2], channels=_ladder_channels())
    par = _ps(_flat(np.random.default_rng(3), objective="parity"))
    scorer = LadderScorer(context=LadderContext(parameters=par, configuration="parity",
                                                parity_offset=ParityOffset((0.0,), (0.0,))))  # fmt: skip
    with pytest.raises(ValueError, match="exclude_own"):
        _sweep(bundle, plan, scorer, configuration="parity", shadows=ladder_shadows("production"))


# ── science F2: parity's h is out of all 40 positions ──────────────────


@pytest.mark.parametrize("k", [6, 8])
def test_parity_counts_every_one_of_the_40_positions(tmp_path, k):
    """Every one of the ion's 40 shadow positions holds a point, some of
    them on its own isotopes (the independent oracle's): parity's h is 40,
    as the pilot counted it, and its LLR is the model's at (40 + ½)/41;
    production's leaves its own out of both h and the exposure (a pin).
    Before, parity's h was 40 less its own over 41."""
    from constellation.massspec.search.ladder import ParityOffset
    from constellation.massspec.search.ladder.model import chance_rate, q_prob

    it, _, num, fz, theo = _ladder(PEPTIDE)
    a = float(theo[k])
    mine = own_shifts(PEPTIDE, int(it[k]), int(num[k]), int(fz[k]), a)
    assert mine
    shifts = [s for s in range(-23, 24) if abs(s) >= 4]
    mz = [a] + [a + s * SP / int(fz[k]) for s in shifts]
    pmz = _pmz(PEPTIDE, 2)
    s = _ms2(2, 600.0, np.asarray(mz), np.asarray([1e5] + [1e4] * 40, np.float64), pmz, lo=50.0, hi=2000.0)
    s["tic"] = 1e6
    bundle = _bundle(tmp_path, [s], f"par{k}")
    t = _target(PEPTIDE, precursor_mz=pmz)
    rng = np.random.default_rng(4)
    par = _ion(_sc(bundle, t, _ps(_flat(rng, objective="parity")), parity_offset=ParityOffset((0.0,), (0.0,))), a)
    assert par["chance_count"] == 40
    q = float(q_prob(chance_rate(np.array([40]), 20.0), np.array([1.0]))[0])
    assert np.isclose(np.exp(par["llr"]), (0.5 * np.exp(-0.5 * (par["error"] / 2.0) ** 2) / (np.sqrt(2 * np.pi) * 2.0)
                                           + 0.5 * q / 40) / (q / 40), rtol=1e-9)  # fmt: skip
    prod = _ion(_sc(bundle, t, _ps(_flat(rng)), mu_run=0.0), a)
    n = 40 - len(mine)
    assert (prod["chance_count"], prod["shadow_exposed"]) == (n, n)


def test_own_positions_are_none_where_the_sweep_counts_them():
    from constellation.massspec.search.ladder.evidence import ladder_shadows
    from constellation.massspec.sweep import compile_queries
    from constellation.massspec.sweep.shadows import ShadowSettings

    plan = compile_queries(_target(PEPTIDE, precursor_mz=_pmz(PEPTIDE, 2)), levels=[2], channels=_ladder_channels())
    at = np.arange(plan.fragments.n)
    assert plan.own_positions_at(2, at, ladder_shadows("production")).any()
    assert not plan.own_positions_at(2, at, ladder_shadows("parity")).any()
    # A bool, and named in the description only when off (so every key
    # made of the description before is as it was).
    with pytest.raises(ValueError, match="exclude_own"):
        ShadowSettings(exclude_own=1)
    assert "exclude_own" not in ShadowSettings().describe()
    assert ShadowSettings(exclude_own=False).describe()["exclude_own"] is False


def test_the_feature_set_is_version_5_on_every_row(tmp_path):
    from constellation.massspec.search.ladder.schemas import LADDER_EVIDENCE_TABLE
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    assert FEATURE_SET["version"] == 5 and LADDER_EVIDENCE_TABLE.metadata[b"schema_version"] == b"4"
    bundle, pmz = _scan(tmp_path, "v5", PEPTIDE)
    r = _sc(bundle, _target(PEPTIDE, precursor_mz=pmz), _ps(_flat(np.random.default_rng(5))), mu_run=0.0)
    for name in (E, I):
        assert set(r.table(name).column("feature_version").to_pylist()) == {5}
    assert r.table(E).column("experimental").null_count == r.table(E).num_rows


# ── F3: the precursor scores keep the mark, whatever the input ─────────


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mark")
    ps = _ps(_flat(np.random.default_rng(6)))
    lab_bundle, lab_pmz = _scan(tmp, "lab", LABELLED)
    plain_bundle, plain_pmz = _scan(tmp, "plain", PEPTIDE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lab = score_ladder_at(lab_bundle, LABELLED, lab_pmz, ps).table(E)
    plain = score_ladder_at(plain_bundle, PEPTIDE, plain_pmz, ps).table(E)
    pq.write_table(plain, tmp / "plain.parquet")
    pq.write_table(lab, tmp / "lab.parquet")
    return tmp, plain, lab, lab.schema.metadata[EXPERIMENTAL]


@pytest.mark.parametrize("kind", ["union", "in_memory", "concat", "files", "tables"])
def test_the_precursor_scores_keep_the_mark_of_every_input_kind(evidence, kind):
    """The unlabelled rows first, whose metadata Arrow keeps (a union's,
    an in-memory dataset's and a concatenation's are their first table's):
    before, the mark was lost from all but the directory."""
    tmp, plain, lab, want = evidence
    given = {
        "union": lambda: ds.dataset([ds.dataset(tmp / "plain.parquet"), ds.dataset(tmp / "lab.parquet")]),
        "in_memory": lambda: ds.dataset([plain, lab]),
        "concat": lambda: pa.concat_tables([plain, lab]),
        "files": lambda: [tmp / "plain.parquet", tmp / "lab.parquet"],
        "tables": lambda: [plain, lab],
    }[kind]()
    out = ladder_precursor_scores(given)
    assert out.num_rows == 2 and out.schema.metadata[EXPERIMENTAL] == want


def test_the_rows_name_the_mark(evidence):
    _, plain, lab, want = evidence
    assert set(lab.column("experimental").to_pylist()) == {want.decode()}
    assert plain.column("experimental").null_count == plain.num_rows


def test_an_empty_result_keeps_the_mark(evidence, tmp_path):
    """No row to name it: an empty labelled file in a union, read by its
    metadata."""
    _, plain, lab, want = evidence
    pq.write_table(plain.slice(0, 0), tmp_path / "plain.parquet")
    pq.write_table(lab.slice(0, 0), tmp_path / "lab.parquet")
    union = ds.dataset([ds.dataset(tmp_path / "plain.parquet"), ds.dataset(tmp_path / "lab.parquet")])
    out = ladder_precursor_scores(union)
    assert out.num_rows == 0 and out.schema.metadata[EXPERIMENTAL] == want
    assert EXPERIMENTAL not in (ladder_precursor_scores([plain.slice(0, 0)]).schema.metadata or {})


# ── F4: the parts the sweep writes carry the mark and the feature set ──


@pytest.mark.parametrize("layout, workers", [("scan_major", 1), ("precursor_major", 2)])
def test_a_sweeps_part_files_carry_the_mark_and_the_feature_set(tmp_path, layout, workers):
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    bundle, pmz = _scan(tmp_path, "parts", LABELLED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = score_ladder_at(bundle, LABELLED, pmz, _ps(_flat(np.random.default_rng(7))), layout=layout,
                            workers=workers, work_dir=tmp_path / "w")  # fmt: skip
    want = r.metadata[E][EXPERIMENTAL]
    for name in (E, I):
        assert r.parts[name]
        for part in r.parts[name]:
            meta = pq.read_schema(part).metadata
            assert meta[EXPERIMENTAL] == want and json.loads(meta[FEATURE_SET_KEY]) == FEATURE_SET
    assert ladder_precursor_scores(list(r.parts[E])).schema.metadata[EXPERIMENTAL] == want


# ── F6: the feature version a parameter set was fitted on ──────────────


def test_a_parameter_set_records_its_feature_version():
    from constellation.massspec.search.ladder import ParameterSet

    p = _flat(np.random.default_rng(8))
    none, v5 = _ps(p), _ps(p, feature_version=5)
    assert none.feature_version is None and "feature_version" not in none.describe()
    assert v5.describe()["feature_version"] == 5 and v5.key() != none.key()
    for copy in (ParameterSet.from_table(v5.table()), pickle.loads(pickle.dumps(v5)), v5.snapshot()):
        assert copy.feature_version == 5 and copy.key() == v5.key()
    for bad in (True, 0, -1, "5", 5.0):
        with pytest.raises(ValueError, match="feature_version"):
            ParameterSet({(MODE, ALL_FOLDS): p}, feature_version=bad)


def test_scoring_refuses_parameters_of_another_feature_version(tmp_path):
    from constellation.massspec.search.ladder import LadderContext
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    p = _flat(np.random.default_rng(9))
    with pytest.raises(ValueError, match="version 4"):
        LadderContext(parameters=_ps(p, feature_version=4), mu_run=0.0)
    bundle, pmz = _scan(tmp_path, "fv", PEPTIDE)
    t = _target(PEPTIDE, precursor_mz=pmz)
    with pytest.raises(ValueError, match="fit them again"):
        _sc(bundle, t, _ps(p, feature_version=FEATURE_SET["version"] - 1), mu_run=0.0)
    for ps in (_ps(p, feature_version=FEATURE_SET["version"]), _ps(p)):
        assert _sc(bundle, t, ps, mu_run=0.0).table(E).num_rows > 0


def test_a_sweep_that_counts_own_isotopes_names_no_own_isotope_path(tmp_path):
    """A labelled plan swept with ``exclude_own=False`` (parity) takes no
    path among its own isotopes' lighter forms, so neither the sweep's mark
    nor the rows' name one; its envelopes' path is still named."""
    from constellation.massspec.search.ladder import LadderContext, ParityOffset
    from constellation.massspec.search.ladder.scorer import LadderScorer
    from constellation.massspec.sweep import compile_queries

    bundle, pmz = _scan(tmp_path, "parlab", LABELLED)
    plan = compile_queries(_target(LABELLED, precursor_mz=pmz), levels=[2], channels=_ladder_channels())
    par = _ps(_flat(np.random.default_rng(10), objective="parity"))
    scorer = LadderScorer(context=LadderContext(parameters=par, configuration="parity",
                                                parity_offset=ParityOffset((0.0,), (0.0,))))  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _sweep(bundle, plan, scorer, configuration="parity")
    paths = json.loads(r.metadata[E][EXPERIMENTAL])
    assert paths and not any("shadow" in p for p in paths)
    rows = r.table(E).column("experimental").to_pylist()
    assert rows and all(json.loads(x) == paths for x in rows)


# ── The merge of §1.3's own_losses (decision 89) ───────────────────────


def test_own_losses_need_own_positions_left_out():
    """A loss form is the ion's own only where own positions are left out:
    own_losses beside exclude_own=False is a contradiction, refused."""
    from constellation.massspec.sweep.shadows import ShadowSettings

    with pytest.raises(ValueError, match="own_losses"):
        ShadowSettings(own_losses=("H2O",), exclude_own=False)
    assert ShadowSettings(own_losses=("H2O",)).own_losses == ("H2O",)
    assert ShadowSettings(exclude_own=False).own_losses == ()


def test_the_ladders_shadows_leave_own_losses_off():
    """The ladder's shadows are decision 89's default: no loss forms."""
    from constellation.massspec.search.ladder.evidence import ladder_shadows

    for configuration in ("production", "parity"):
        sh = ladder_shadows(configuration)
        assert sh.own_losses == ()
        assert "own_losses" not in sh.describe()
