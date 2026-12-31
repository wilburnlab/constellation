"""The Claude review of PR C after the merges (ladder-evidence §3.10, C30):
a competition read back is of this version, marks held only in an input's
metadata reach the candidates, and every route a mark takes through the
competition is held by a test (mutants of C29 that survived)."""

from __future__ import annotations

import dataclasses
import json
import warnings

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_compete import _POPULATION, _merge, _pass2, _row, _tab, run  # noqa: F401

from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.library.families import stamp_families
from constellation.massspec.search.ladder import compete as C
from constellation.massspec.search.ladder.model import thaw_json
from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

_KW = dict(mu_run=0.0, layout="scan_major", k=2)
_PATH = "labelled precursor and fragment envelopes (isolation, fragment isotope shares)"


def _marks(t: pa.Table) -> set:
    return set(t.column("experimental").to_pylist())


def _stamped(t: pa.Table, paths) -> pa.Table:
    return t.replace_schema_metadata({**(t.schema.metadata or {}), EXPERIMENTAL_KEY: json.dumps(paths).encode()})


def _fitted(ps):
    return dataclasses.replace(ps, meta={**thaw_json(ps.meta), "experimental": [_PATH]})


def _labelled(targets, families):
    row = targets.slice(0, 1).to_pylist()[0]
    row.update(target_id=4, precursor_id=14, peptide_id=24, modified_sequence="LVNELTEFAK[Label:13C(6)15N(2)]",
               precursor_mz=None, is_decoy=False, decoy_set=None)  # fmt: skip
    labelled = pa.concat_tables([targets, pa.Table.from_pylist([row], schema=targets.schema)])
    fam = families.to_pylist() + [{"peptide_id": 24, "is_deletion": False, "identity_family": 3,
                                   "localization_family": 33}]  # fmt: skip
    keys = ("peptide_id", "is_deletion", "identity_family", "localization_family")
    return labelled, stamp_families(pa.Table.from_pylist([{k: r[k] for k in keys} for r in fam]), _POPULATION)


# ── F1: read_competition refuses another version ──────────────────────


@pytest.mark.parametrize("name", ["candidates", "leader_ions"])
def test_read_competition_refuses_a_file_of_another_version(run, tmp_path, name):  # noqa: F811
    bundle, targets, families, ps, _ = run
    out = C.compete_ladder(bundle, targets, families, ps, **_KW).write(tmp_path / "c")
    C.read_competition(out)  # this version's: read
    f = out / f"{name}.parquet"
    t = pq.read_table(f)
    pq.write_table(t.replace_schema_metadata({**t.schema.metadata, b"schema_version": b"4"}), f)
    with pytest.raises(ValueError, match="make the competition again"):
        C.read_competition(out)


def test_read_competition_refuses_a_file_that_names_no_schema(run, tmp_path):  # noqa: F811
    bundle, targets, families, ps, _ = run
    out = C.compete_ladder(bundle, targets, families, ps, **_KW).write(tmp_path / "c")
    f = out / "candidates.parquet"
    t = pq.read_table(f)
    md = {k: v for k, v in t.schema.metadata.items() if k not in (b"schema_name", b"schema_version")}
    pq.write_table(t.replace_schema_metadata(md), f)
    with pytest.raises(ValueError, match="make the competition again"):
        C.read_competition(out)


# ── F2: marks held in an input's metadata ─────────────────────────────


@pytest.mark.parametrize("which", ["partials", "counts", "queries"])
def test_merge_partials_keeps_a_mark_held_only_in_metadata(which):
    p = _tab([_row(query=1, target_id=1, evidence=3.0, identity_family=1, localization_family=10),
              _row(query=2, target_id=2, evidence=2.0, identity_family=1, localization_family=11)])  # fmt: skip
    parts = {"partials": C._keep(p, 2), "counts": C._counts(p), "queries": C._scored_queries(p)}
    parts[which] = _stamped(parts[which], [_PATH])
    got = C.merge_partials(parts["partials"], parts["counts"], parts["queries"], k=2)
    assert _marks(got) == {json.dumps([_PATH])}
    assert json.loads(got.schema.metadata[EXPERIMENTAL_KEY]) == [_PATH]


def test_merge_partials_stamps_its_rows_marks():
    p = _tab([_row(query=1, target_id=1, evidence=3.0, experimental=json.dumps(["x"]))])
    got = C.merge_partials(C._keep(p, 1), C._counts(p), C._scored_queries(p), k=1)
    assert json.loads(got.schema.metadata[EXPERIMENTAL_KEY]) == ["x"]
    plain = _tab([_row(query=1, target_id=1, evidence=3.0)])
    got = C.merge_partials(C._keep(plain, 1), C._counts(plain), C._scored_queries(plain), k=1)
    assert EXPERIMENTAL_KEY not in (got.schema.metadata or {})


def test_localize_keeps_a_mark_held_only_in_pass_two_s_metadata():
    p = _tab([_row(query=1, target_id=1, evidence=3.0, identity_family=1, localization_family=10),
              _row(query=2, target_id=2, evidence=2.0, identity_family=1, localization_family=11)])  # fmt: skip
    cands = _merge([p], 2)
    got = C.localize(cands, _stamped(_pass2(p), [_PATH]))
    assert _marks(got) == {json.dumps([_PATH])}
    assert json.loads(got.schema.metadata[EXPERIMENTAL_KEY]) == [_PATH]
    got = C.localize(_stamped(cands, ["c"]), _pass2(p))
    assert _marks(got) == {json.dumps(["c"])}


# ── Mutants of C29 that survived ──────────────────────────────────────


def test_localize_keeps_the_candidates_own_marks_beside_an_unmarked_pass_two():
    first = _tab([_row(query=1, target_id=1, evidence=3.0, identity_family=1, localization_family=10,
                       experimental=json.dumps(["c"])),
                  _row(query=2, target_id=2, evidence=2.0, identity_family=1, localization_family=11)])  # fmt: skip
    cands = _merge([first], 2)
    # The rows alone hold the mark (a table rebuilt without its metadata).
    cands = cands.replace_schema_metadata({k: v for k, v in cands.schema.metadata.items() if k != EXPERIMENTAL_KEY})
    second = _pass2(first)
    i = second.schema.get_field_index("experimental")
    second = second.set_column(i, second.schema.field(i), pa.nulls(2, pa.string()))
    assert _marks(C.localize(cands, second)) == {json.dumps(["c"])}


def test_a_marked_row_the_merge_keeps_outside_the_top_k_marks_the_candidate():
    """The best of another identity family is kept (the identity competitor)
    but not a top-K candidate at k=1: its mark is the competition's."""
    a = _row(query=1, target_id=1, evidence=3.0, identity_family=1, localization_family=10)
    b = _row(query=2, target_id=2, evidence=1.0, identity_family=2, localization_family=20,
             experimental=json.dumps(["m"]))  # fmt: skip
    got = _merge([_tab([a, b])], 1)
    assert got.num_rows == 1 and got.column("target_id")[0].as_py() == 1
    assert got.column("identity_competitor_target_id")[0].as_py() == 2
    assert _marks(got) == {json.dumps(["m"])}


def test_a_competition_without_localization_marks_its_candidates(run):  # noqa: F811
    """The competitor's rows carry the mark (pass 2's union hid an unmarked
    competitor wherever localization ran)."""
    bundle, targets, families, ps, _ = run
    lt, lf = _labelled(targets, families)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        comp = C.compete_ladder(bundle, lt, lf, ps, localization=False, **_KW)
    (mark,) = _marks(comp.candidates)
    assert mark is not None and json.loads(mark)
    assert {r for r in C._stream(comp.first, "ladder_partials") for r in r.column("experimental").to_pylist()} \
        == {mark}  # fmt: skip


@pytest.mark.parametrize("layout, workers", [("scan_major", 1), ("precursor_major", 2)])
def test_the_competition_reducers_stamp_their_part_files(run, tmp_path, layout, workers):  # noqa: F811
    """Parameters fitted on labelled rows mark the reducers' outputs
    (D52, C29): the sweep knows only the plan's paths, so the fit's reach
    the part files only through the reducers' own schemas."""
    bundle, targets, families, ps, _ = run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        comp = C.compete_ladder(bundle, targets, families, _fitted(ps), layout=layout, workers=workers,
                                work_dir=tmp_path, spill_dir=tmp_path, mu_run=0.0, k=2)  # fmt: skip
    seen = 0
    for res, names in ((comp.first, ("ladder_partials", "ladder_scan_counts", "ladder_scored_queries")),
                       (comp.second, ("ladder_localization", "ladder_leader_ions"))):  # fmt: skip
        for name in names:
            for f in res.parts.get(name, []):
                assert json.loads(pq.read_schema(f).metadata[EXPERIMENTAL_KEY]) == [_PATH], (name, f)
                seen += 1
    assert seen


# ── C31 (D63 in PR A): the competition reducers used directly ─────────


def _direct(run, tmp_path, layout, workers, kw):  # noqa: F811
    """LadderCompetitor and LadderLocalizer swept directly with
    ``experimental=None`` on a plan holding a labelled target no window
    transmits (it scores no row), as compete_ladder sweeps them."""
    import pyarrow.compute as pc

    from constellation.massspec.search.ladder import scorer as SC
    from constellation.massspec.sweep.engine import sweep

    bundle, targets, families, ps, _ = run
    lt, lf = _labelled(targets, families)
    lt = C._competing(lt, 0)
    setup = SC._ladder_setup(bundle, lt, ps, configuration=None, acquisition_id=0, raw_ppm=30.0, channels=None,
                             rt_window=None, isolation=None, mu_run=0.0, mu_source="given", parity_offset=None,
                             fold=None, ms1_tolerance=(10.0, "ppm"))  # fmt: skip
    index = C.FamilyIndex.of(lt, lf)
    settings = dataclasses.replace(setup.settings, **kw)
    red = C.LadderCompetitor(context=setup.context, families=index, totals=setup.totals, acquisition_id=0, k=2)
    first = sweep(bundle, setup.plan, settings, reducers=[red], layout=layout, workers=workers,
                  work_dir=tmp_path / "first")  # fmt: skip
    part = first.table("ladder_partials")
    cands = C.merge_partials(part, first.table("ladder_scan_counts"), first.table("ladder_scored_queries"), k=2)
    lead = cands.filter(pc.equal(cands.column("rank"), 1))
    loc = C.LadderLocalizer(context=setup.context, families=index, totals=setup.totals, acquisition_id=0,
                            group_scan=cands.column("scan").to_numpy(),
                            group_family=cands.column("identity_family").to_numpy(),
                            leader_scan=lead.column("scan").to_numpy(),
                            leader_target=lead.column("target_id").to_numpy())  # fmt: skip
    second = sweep(bundle, setup.plan, settings, reducers=[loc], layout=layout, workers=workers,
                   work_dir=tmp_path / "second")  # fmt: skip
    order = [("scan", "ascending"), ("query", "ascending")]
    return (part.sort_by(order), second.table("ladder_localization").sort_by(order), cands, setup.experimental)


def test_the_competition_reducers_used_directly_mark_alike_in_every_layout(run, tmp_path):  # noqa: F811
    """Each row names the sweep's whole plan's paths, in every layout and
    at every worker count (D63, C31): under precursor-major a unit without
    the labelled target had marked its rows by its own plan, i.e. not."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        got = [_direct(run, tmp_path / f"{i}", layout, workers, kw) for i, (layout, workers, kw) in enumerate([
            ("scan_major", 1, {}), ("precursor_major", 1, {"unit_cells": 1, "reduce_rows": 1}),
            ("precursor_major", 2, {"unit_cells": 1, "reduce_rows": 1})])]  # fmt: skip
    part, loc, cands, whole = got[0]
    assert whole and part.num_rows and loc.num_rows
    mark = json.dumps(list(whole))
    assert _marks(part) == _marks(loc) == _marks(cands) == {mark}
    # The partitions' own keeps differ by layout (each keeps its top K); the
    # merged candidates, and every row's mark, do not.
    for p, lo, c, _ in got[1:]:
        assert c.equals(cands)
        assert _marks(p) == _marks(lo) == {mark}
