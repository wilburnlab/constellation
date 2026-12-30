"""Competition on the merged stack (§2, §1.3, PR A, PR B under PR C;
ladder-evidence §3.10, C29): experimental marks carried from the scores
into the competition's rows and stamps, and PR B's version refusals."""

from __future__ import annotations

import dataclasses
import json
import warnings

import numpy as np
import pyarrow as pa
import pytest
from test_massspec_search_ladder_compete import _POPULATION, _merge, _pass2, _row, _tab, run  # noqa: F401

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.library.families import stamp_families
from constellation.massspec.search.ladder import compete as C
from constellation.massspec.search.ladder.model import thaw_json
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

_KW = dict(mu_run=0.0, layout="scan_major", k=2)


def _marks(t: pa.Table) -> set:
    return set(t.column("experimental").to_pylist())


def test_an_unlabelled_competition_is_not_marked(run):  # noqa: F811
    bundle, targets, families, ps, _ = run
    comp = C.compete_ladder(bundle, targets, families, ps, **_KW)
    assert comp.candidates.num_rows and _marks(comp.candidates) == {None}
    assert EXPERIMENTAL_KEY not in comp.candidates.schema.metadata


def test_parameters_fitted_on_labelled_rows_mark_and_warn(run):  # noqa: F811
    """D60 in competition: parameters whose fit took an experimental path
    make every score experimental, so the scorer marks and warns; the
    competition reducers did neither, and their candidates and leader ions
    carried no mark."""
    bundle, targets, families, ps, _ = run
    path = "labelled precursor and fragment envelopes (isolation, fragment isotope shares)"
    marked = dataclasses.replace(ps, meta={**thaw_json(ps.meta), "experimental": [path]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comp = C.compete_ladder(bundle, targets, families, marked, **_KW)
    assert any(issubclass(w.category, ExperimentalWarning) and "fitted on labelled rows" in str(w.message)
               for w in caught)  # fmt: skip
    assert _marks(comp.candidates) == {json.dumps([path])}
    for table in (comp.candidates, comp.leader_ions):
        assert json.loads(table.schema.metadata[EXPERIMENTAL_KEY]) == [path]
    assert json.loads(comp.first.metadata["ladder_partials"][EXPERIMENTAL_KEY]) == [path]


def test_a_labelled_plan_marks_every_candidate(run):  # noqa: F811
    """D51 in competition: a labelled target makes the sweep's whole plan
    experimental; the evidence rows named it and the competition's did not."""
    bundle, targets, families, ps, _ = run
    row = targets.slice(0, 1).to_pylist()[0]
    row.update(target_id=4, precursor_id=14, peptide_id=24, modified_sequence="LVNELTEFAK[Label:13C(6)15N(2)]",
               precursor_mz=None, is_decoy=False, decoy_set=None)  # fmt: skip
    labelled = pa.concat_tables([targets, pa.Table.from_pylist([row], schema=targets.schema)])
    fam = families.to_pylist() + [{"peptide_id": 24, "is_deletion": False, "identity_family": 3,
                                   "localization_family": 33}]  # fmt: skip
    fam = stamp_families(pa.Table.from_pylist([{k: r[k] for k in ("peptide_id", "is_deletion", "identity_family",
                                                                    "localization_family")} for r in fam]),
                         _POPULATION)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        comp = C.compete_ladder(bundle, labelled, fam, ps, **_KW)
    (mark,) = _marks(comp.candidates)
    assert mark is not None and json.loads(mark)
    assert json.loads(comp.candidates.schema.metadata[EXPERIMENTAL_KEY])


def test_the_merge_marks_every_candidate_with_the_competition_s_union():
    """A margin is a difference of two scores: a candidate ranked against
    an experimental row is as experimental, so the candidates carry the
    sorted union of every partial row's mark (C29)."""
    a = _tab([_row(query=1, target_id=1, evidence=3.0, identity_family=1, experimental=json.dumps(["b", "a"]))])
    b = _tab([_row(query=2, target_id=2, evidence=1.0, identity_family=2, experimental=None)])
    got = _merge([a, b], 2)
    assert _marks(got) == {json.dumps(["a", "b"])}
    plain = _merge([_tab([_row(query=2, target_id=2, evidence=1.0)])], 1)
    assert _marks(plain) == {None}


def test_localize_adds_pass_two_s_marks():
    """Pass 2's rows are localization competitors: their marks join the
    candidates' (C29)."""
    first = _tab([_row(query=1, target_id=1, evidence=3.0, identity_family=1, localization_family=10),
                  _row(query=2, target_id=2, evidence=2.0, identity_family=1, localization_family=11)])  # fmt: skip
    cands = _merge([first], 2)
    assert _marks(cands) == {None}
    second = _pass2(first)
    i = second.schema.get_field_index("experimental")
    second = second.set_column(i, second.schema.field(i), pa.array([json.dumps(["p"])] * 2, pa.string()))
    assert _marks(C.localize(cands, second)) == {json.dumps(["p"])}


def test_a_malformed_mark_is_refused_by_the_merge():
    bad = _tab([_row(query=1, target_id=1, evidence=3.0, experimental="not json")])
    with pytest.raises(ValueError, match="not JSON"):
        _merge([bad], 1)


def test_production_parameters_without_a_feature_version_do_not_compete(run):  # noqa: F811
    """PR B's D59 reaches competition: a production set that records no
    feature version (fitted on rows that recorded none) is refused for
    scoring, and so for competing, as is one of another version."""
    from constellation.massspec.search.ladder.evidence import LadderContext
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    bundle, targets, families, ps, _ = run
    prod = dataclasses.replace(ps, meta={**thaw_json(ps.meta), "fit": "production", "feature_set": dict(FEATURE_SET)},
                               feature_version=None)  # fmt: skip
    with pytest.raises(ValueError, match="record no feature version"):
        C.compete_ladder(bundle, targets, families, prod, **_KW)
    other = dataclasses.replace(prod, feature_version=FEATURE_SET["version"] - 1)
    with pytest.raises(ValueError):
        LadderContext(parameters=other, configuration=other.objective, mu_run=0.0)
    np.testing.assert_equal(FEATURE_SET["version"], 5)
