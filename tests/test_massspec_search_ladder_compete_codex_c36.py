"""Codex's review of PR C at d84c3cc (``docs/plans/ladder-evidence.md``
§3.10, C36): each finding with a test that fails on the code before."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from test_massspec_search_ladder_compete import (  # noqa: F401  (fixtures)
    C,
    _merge,
    _pass2,
    _row,
    _tab,
    _with,
    library_run,
    run,
)
from test_massspec_search_ladder_compete_stale import _from_stale

from constellation.massspec.search.ladder.schemas import LADDER_ION_TABLE


def _r(q, e, f, loc, **kw):
    return _row(query=q, target_id=q, peptide_id=q, evidence=float(e), identity_family=f, localization_family=loc,
                **kw)  # fmt: skip


_A = _r(1, 10, 1, 11)
_B = _r(2, 8, 1, 12)
_D = _r(3, 7, 3, 31, is_decoy=True, decoy_set=0)


def _compete(library_run, targets, families=None, **kw):  # noqa: F811
    bundle, _, f, ps, lib = library_run
    kw = {"library": lib, "k": 1, "layout": "scan_major", "mu_run": 0.0, **kw}
    return C.compete_ladder(bundle, targets, f if families is None else families, ps, **kw)


# ── H1: targets against the library ───────────────────────────────────


def test_h1_competing_targets_are_the_librarys_precursors(library_run):  # noqa: F811
    """A target given another peptide's id, or its is_decoy flipped, was
    competed in that peptide's family; a precursor the library does not
    hold was taken. A subset and a retention time of the caller's are
    allowed."""
    _, t, _, _, _ = library_run
    i = t.schema.get_field_index("peptide_id")
    a, b = t.column("peptide_id").unique().to_pylist()[:2]
    moved = t.set_column(i, t.schema.field(i), pc.if_else(pc.equal(t["peptide_id"], b), pa.scalar(a, pa.int64()),
                                                          t["peptide_id"]))  # fmt: skip
    with pytest.raises(ValueError, match="another peptide_id"):
        _compete(library_run, moved, localization=False)
    j = t.schema.get_field_index("is_decoy")
    with pytest.raises(ValueError, match="another is_decoy"):
        _compete(library_run, t.set_column(j, t.schema.field(j), pc.invert(t["is_decoy"])), localization=False)
    p = t.schema.get_field_index("precursor_id")
    foreign = t.set_column(p, t.schema.field(p), pc.add(t["precursor_id"], pa.scalar(1, pa.int64())))
    with pytest.raises(ValueError, match="not the library's"):
        _compete(library_run, foreign, localization=False)
    # A subset (every decoy, every other target) and a time of the caller's.
    keep = pc.or_(t["is_decoy"], pa.array(np.arange(t.num_rows) % 2 == 0))
    sub = t.filter(keep)
    rt = next(n for n in ("rt_center", "rt_library") if n in sub.column_names)
    k = sub.schema.get_field_index(rt)
    sub = sub.set_column(k, sub.schema.field(k), pc.fill_null(sub[rt], 600.0))
    assert _compete(library_run, sub, localization=False).candidates.num_rows > 0


# ── H2: one context, pass and role ─────────────────────────────────────


def test_h2_rows_of_another_pass_role_or_context_are_not_merged():
    """A calibrant's pass-2 row ranked with a search's; rows of two scoring
    contexts (two offsets, two sweeps' settings) ranked together."""
    other = dict(_D, role="calibrant", evidence=12.0, **{"pass": 2})
    with pytest.raises(ValueError, match="pass"):
        _merge([_tab([_A]), _tab([other])], 1)
    with pytest.raises(ValueError, match="role"):
        _merge([_tab([_A]), _tab([dict(_D, role="calibrant")])], 1)
    with pytest.raises(ValueError, match="regime"):
        _merge([_tab([dict(_A, context="x")]), _tab([dict(_D, context="y")])], 1)


def test_h2_partials_at_two_offsets_are_not_merged(library_run):  # noqa: F811
    """Codex's probe: one query's rows from a sweep at mu_run 9 ppm merged
    into a sweep at 0 gave a margin neither had."""
    _, t, _, _, _ = library_run

    def parts(mu):
        c = _compete(library_run, t, k=t.num_rows, mu_run=mu, localization=False)
        return c.first.table("ladder_partials"), c.candidates

    a, x = parts(0.0)
    b, _ = parts(9.0)
    who = x.column("query")[0].as_py()
    with pytest.raises(ValueError, match="regime"):
        _merge([a.filter(pc.not_equal(a["query"], who)), b.filter(pc.equal(b["query"], who))], 1)
    assert a.column("context").null_count == 0 and len(set(a.column("context").to_pylist())) == 1
    assert set(a.column("context").to_pylist()) != set(b.column("context").to_pylist())


def test_h2_a_streamed_merge_judges_every_part_before_it_is_pruned(tmp_path):
    """Pass 1's parts merged as a stream were pruned to K before the merge
    looked at them: a part of another role, ranking below K, vanished."""
    p1 = _tab([_A, _r(2, 8, 2, 21)])
    p2 = _tab([dict(_r(3, 1, 3, 31), role="calibrant")])
    whole = pa.concat_tables([p1, p2])
    files = {}
    for name, tables in (("ladder_partials", [C._keep(p1, 1), C._keep(p2, 1)]),
                         ("ladder_scan_counts", [C._counts(whole)]),
                         ("ladder_scored_queries", [C._scored_queries(whole)])):  # fmt: skip
        files[name] = []
        for i, t in enumerate(tables):
            path = tmp_path / f"{name}-{i}.parquet"
            pq.write_table(t, path)
            files[name].append(path)
    schemas = {"ladder_partials": C.LADDER_PARTIAL_TABLE, "ladder_scan_counts": C.LADDER_SCAN_COUNT_TABLE,
               "ladder_scored_queries": C.LADDER_SCORED_QUERY_TABLE}  # fmt: skip
    first = SimpleNamespace(tables={}, parts=files, schemas=schemas, metadata={})
    with pytest.raises(ValueError, match="another pass, role or regime|role"):
        C._merge_result(first, 1, 4)


# ── H3: pass 2 bound to pass 1 ─────────────────────────────────────────


def test_h3_pass_two_is_a_sufficient_statistic_of_pass_one():
    """Codex's probes: an unknown pass-2 competitor (E 13) above the leader
    (E 10) was taken as its localization competitor; a pass 2 that lost a
    localization family pass 1 knew (b, E 8) gave the leader no competitor
    and b a margin against a alone."""
    p = _merge([_tab([_A, _B, _D])], 1)
    with pytest.raises(ValueError, match="did not rank among its candidates"):
        C.localize(p, _pass2(_tab([_A, _r(4, 13, 1, 14)])))
    with pytest.raises(ValueError, match="lost a family"):
        C.localize(_merge([_tab([_A, _B])], 2), _pass2(_tab([_A])))
    # A pass 2 of the same rows, and one below the candidates, still localize.
    assert C.localize(p, _pass2(_tab([_A, _B]))).column("localization_margin").to_pylist() == [2.0]
    assert C.localize(p, _pass2(_tab([_A, _B, _r(5, 1, 1, 15)]))).num_rows == 1


def test_h3_pass_two_names_pass_ones_queries():
    """A pass-2 row whose query is a candidate's under another target (a
    pass 2 of another plan) is refused."""
    p = _merge([_tab([_A, _B, _D])], 1)
    with pytest.raises(ValueError, match="another plan|another target"):
        C.localize(p, _pass2(_tab([_A, dict(_B, query=3)])))


def test_h3_pass_two_of_another_plan_is_refused(library_run):  # noqa: F811
    """Codex's probe: pass 2 of the targets permuted (query numbers moved)
    gave a localization competitor whose query, in pass 1, was another
    target; its context now holds pass 1's plan."""
    _, t, _, _, _ = library_run
    one = _compete(library_run, t)
    loc = one.candidates["localization_competitor_query"].drop_null()
    assert len(loc), "the fixture needs a localization competitor"
    q = loc[-1].as_py()
    perm = list(range(t.num_rows))
    perm[q], perm[0] = perm[0], perm[q]
    two = _compete(library_run, t.take(perm))
    with pytest.raises(ValueError, match="regime|another plan|another target"):
        C.localize(one.candidates, two.second.table("ladder_localization"))
    assert C.localize(one.candidates, one.second.table("ladder_localization")).equals(one.candidates)


# ── H4: the direct reducer competes one set ────────────────────────────


def test_h4_the_reducer_refuses_a_decoy_of_another_set(run):  # noqa: F811
    """Codex's probe: three decoys of sets 0, 0 and 1 swept by a
    LadderCompetitor at k=1 kept set 1's decoy or not by the partitions;
    now it is refused before any row is kept, whatever the partitions."""
    from constellation.massspec.sweep.engine import sweep

    bundle, t, _, ps, _ = run
    dec = next(r for r in t.to_pylist() if r["is_decoy"])
    rows = [dict(dec, target_id=i, peptide_id=i, precursor_id=i, decoy_set=int(i == 3)) for i in (1, 2, 3)]
    tt = pa.Table.from_pylist(rows, schema=t.schema)
    fam = pa.table({c: [1, 2, 3] for c in ("peptide_id", "identity_family", "localization_family")})
    s = C._ladder_setup(bundle, tt, ps, configuration=None, acquisition_id=0, raw_ppm=30, channels=None,
                        rt_window=None, isolation=None, mu_run=0.0, mu_source="given", parity_offset=None, fold=None,
                        ms1_tolerance=(10.0, "ppm"))  # fmt: skip
    reducer = C.LadderCompetitor(s.context, C.FamilyIndex.of(tt, fam), totals=s.totals, k=1)
    for settings in (s.settings, dataclasses.replace(s.settings, unit_cells=1, reduce_rows=1)):
        with pytest.raises(ValueError, match="decoy of set 1 where set 0 competes"):
            sweep(bundle, s.plan, settings, reducers=[reducer], layout="precursor_major", workers=1)
    assert reducer.decoy_set == 0
    with pytest.raises(ValueError, match="decoy_set must be"):
        C.LadderCompetitor(s.context, C.FamilyIndex.of(tt, fam), totals=s.totals, k=1, decoy_set=-1)


# ── M1: every part's provenance ────────────────────────────────────────


@pytest.mark.parametrize("stale_first", [False, True])
def test_m1_a_dataset_of_two_spaces_is_refused_in_any_order(library_run, tmp_path, stale_first):  # noqa: F811
    """A family dataset of a current partition and a stale one passed or
    failed by file order; targets likewise."""
    import pyarrow.dataset as ds

    _, t, f, _, _ = library_run
    parts = [f.slice(0, 10), _from_stale(f.slice(10))]
    paths = [tmp_path / f"f{i}.parquet" for i in (0, 1)]
    for part, path in zip(parts[::-1] if stale_first else parts, paths, strict=True):
        pq.write_table(part, path)
    with pytest.raises(ValueError, match="more than one search space|stale|layout"):
        _compete(library_run, t, ds.dataset(paths, format="parquet"), localization=False)
    tparts = [t.slice(0, 3), _from_stale(t.slice(3))]
    tpaths = [tmp_path / f"t{i}.parquet" for i in (0, 1)]
    for part, path in zip(tparts[::-1] if stale_first else tparts, tpaths, strict=True):
        pq.write_table(part, path)
    with pytest.raises(ValueError, match="more than one search space"):
        C._check_provenance(ds.dataset(tpaths, format="parquet"), "targets")


# ── M2: the index, its population, and C10 at every entry ──────────────


def test_m2_the_family_index_refuses_a_stale_space(library_run):  # noqa: F811
    _, t, f, _, _ = library_run
    with pytest.raises(ValueError, match="layout|stale|older"):
        C.FamilyIndex.of(_from_stale(t), _from_stale(f))
    hand = pa.table({"target_id": [1], "peptide_id": [1], "is_decoy": [False]})
    fam = pa.table({"peptide_id": [1], "identity_family": [1], "localization_family": [1]})
    assert C.FamilyIndex.of(hand, fam).identity.tolist() == [1]


def test_m2_the_reducer_checks_the_scored_population_against_the_index(run):  # noqa: F811
    """An index made of a population with a family's is_decoy flipped
    scored the real population's decoys as targets."""
    from constellation.massspec.sweep.engine import sweep

    bundle, t, f, ps, _ = run
    s = C._ladder_setup(bundle, t, ps, configuration=None, acquisition_id=0, raw_ppm=30, channels=None,
                        rt_window=None, isolation=None, mu_run=0.0, mu_source="given", parity_offset=None, fold=None,
                        ms1_tolerance=(10.0, "ppm"))  # fmt: skip
    i = t.schema.get_field_index("is_decoy")
    flipped = t.set_column(i, t.schema.field(i), pc.invert(t["is_decoy"]))
    reducer = C.LadderCompetitor(s.context, C.FamilyIndex.of(flipped, f), totals=s.totals, k=1)
    with pytest.raises(ValueError, match="is not the family index's"):
        sweep(bundle, s.plan, s.settings, reducers=[reducer], layout="scan_major", workers=1)


def test_m2_merge_and_localize_check_the_families():
    """A family of a target and a decoy was merged and localized."""
    with pytest.raises(ValueError, match="targets and decoys alike"):
        _merge([_tab([_A]), _tab([dict(_B, is_decoy=True)])], 1)
    p = _merge([_tab([_A, _B])], 1)
    with pytest.raises(ValueError, match="targets and decoys alike"):
        C.localize(p, _pass2(_tab([_A, dict(_B, is_decoy=True, evidence=1.0)])))
    with pytest.raises(ValueError, match="two identity families"):
        _merge([_tab([_A, _r(4, 1, 2, 11)])], 1)


# ── M3: what a scan's partials must hold ───────────────────────────────


def test_m3_lost_partials_are_refused():
    """Codex's probe: one row of three, kept at K=3, merged as a scan of
    three candidates; a decoy counted and none kept; more targets kept than
    the scan's targets."""
    t = _tab([_A, _B, _D])
    with pytest.raises(ValueError, match="partials lost"):
        C.merge_partials(C._keep(t, 3).slice(0, 1), C._counts(t), C._scored_queries(t), k=3)
    targets_only = C._keep(t, 2).filter(pc.invert(C._keep(t, 2)["is_decoy"]))
    with pytest.raises(ValueError, match="partials lost"):
        C.merge_partials(targets_only, C._counts(t), C._scored_queries(t), k=2)
    two = _tab([_A, _r(5, 6, 5, 51)])
    counts = _with(C._counts(two), "n_decoys", [1], pa.int64())
    with pytest.raises(ValueError, match="partials lost"):
        C.merge_partials(C._keep(two, 2), counts, C._scored_queries(two), k=2)
    assert C.merge_partials(C._keep(t, 3), C._counts(t), C._scored_queries(t), k=3).num_rows == 3


# ── M4: a merge of more runs than may be open ──────────────────────────


def _ion_run(path: Path, rng, n: int) -> list[tuple]:
    cols = {}
    for f in LADDER_ION_TABLE:
        if f.name in ("scan", "query", "channel"):
            cols[f.name] = pa.array(rng.integers(0, 50, n), f.type)
        elif pa.types.is_string(f.type):
            cols[f.name] = pa.array(["x"] * n, f.type)
        elif pa.types.is_boolean(f.type):
            cols[f.name] = pa.array([False] * n, f.type)
        else:
            cols[f.name] = pa.array(np.zeros(n), f.type) if pa.types.is_floating(f.type) else pa.array(
                np.zeros(n, np.int64), f.type)  # fmt: skip
    t = pa.table(cols, schema=LADDER_ION_TABLE).sort_by(C._ION_ORDER)
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, LADDER_ION_TABLE) as w:
        for b in t.to_batches(max_chunksize=7):
            w.write_batch(b)
    return list(zip(*(t[c].to_pylist() for c in ("scan", "query", "channel")), strict=True))


@pytest.mark.parametrize(("n_runs", "fan_in"), [(70, None), (20, 4)])
def test_m4_the_leader_ion_merge_holds_a_bounded_number_of_runs_open(tmp_path, monkeypatch, n_runs, fan_in):
    """Every run was opened at once (65 past a limit of 64 open files): at
    most the fan-in are open now, intermediate runs merged first, and the
    stream is every row in order."""
    rng = np.random.default_rng(3)
    want = []
    runs = []
    for i in range(n_runs):
        path = tmp_path / f"run-{i:03d}.arrow"
        want += _ion_run(path, rng, int(rng.integers(0, 30)))
        runs.append(path)
    if fan_in is not None:
        monkeypatch.setattr(C, "_ION_FAN_IN", fan_in, raising=False)
    limit = fan_in or 64
    real = pa.OSFile
    opened = []
    peak = [0]

    def tracked(path, mode="r", **kw):
        f = real(path, mode, **kw)
        if "r" in mode:
            opened.append(f)
            peak[0] = max(peak[0], sum(not x.closed for x in opened))
        return f

    monkeypatch.setattr(C.pa, "OSFile", tracked)
    got = []
    for piece in C._merge_runs(runs):
        got += list(zip(*(piece[c].to_pylist() for c in ("scan", "query", "channel")), strict=True))
    assert peak[0] <= limit
    assert got == sorted(want)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in runs)  # intermediates removed


# ── L1: a decoy's set in its range ─────────────────────────────────────


def test_l1_a_negative_decoy_set_is_refused_and_localize_counts_recorded_sets():
    """A decoy of set −1 was taken for a target's sentinel and passed the
    one-set check; localize ignored the sets the candidates record of
    their competitors and best decoys."""
    with pytest.raises(ValueError, match="0..32767"):
        _merge([_tab([_A, dict(_D, decoy_set=-1), _r(4, 5, 4, 41, is_decoy=True, decoy_set=1)])], 1)
    p = _merge([_tab([_A, _B, _D])], 1)
    assert p.column("best_decoy_set").to_pylist() == [0]
    with pytest.raises(ValueError, match="decoys of sets"):
        C.localize(p, _pass2(_tab([_A, _B, _r(5, 1, 5, 51, is_decoy=True, decoy_set=1)])))


# ── L2: the revision pin and the crowded fixture ───────────────────────


def test_l2_a_revision_7_plan_with_a_valid_digest_is_refused(tmp_path):
    """Codex's probe: the revision tests passed with the revision set back
    to 7 (they asserted ≥ 7 and refused only revision 6). A revision-7
    plan whose digest is its own is refused on this branch, whose
    chemistry is revision 8 (C34)."""
    import test_massspec_fragment_envelope as F

    import constellation.massspec.sweep.queries as Q

    assert Q.CHEMISTRY_REVISION >= 8
    p = tmp_path / "p"
    F._one("PEPTIDEK").write(p)
    path = p / "channels.parquet"
    t = pq.read_table(path)
    md = {**t.schema.metadata, F._CHEMISTRY: b"7"}
    md[Q._DIGEST_KEY] = Q._plan_digest(pq.read_table(p / "queries.parquet"), t.replace_schema_metadata(md),
                                       md).encode()  # fmt: skip
    pq.write_table(t.replace_schema_metadata(md), path)
    with pytest.raises(ValueError, match="revision"):
        F.QueryPlan.read(p)


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc to count open files")
def test_m4_the_merge_runs_under_the_process_open_file_limit(tmp_path):
    """Codex's probe: 65 runs under a limit of 64 open files failed with
    EMFILE; the fan-in now also keeps within what the process may open."""
    import os
    import resource

    rng = np.random.default_rng(4)
    runs, want = [], []
    for i in range(65):
        path = tmp_path / f"run-{i:03d}.arrow"
        want += _ion_run(path, rng, 5)
        runs.append(path)
    old = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) + 40, old[1]))
        got = []
        for piece in C._merge_runs(runs):
            got += list(zip(*(piece[c].to_pylist() for c in ("scan", "query", "channel")), strict=True))
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, old)
    assert got == sorted(want)
