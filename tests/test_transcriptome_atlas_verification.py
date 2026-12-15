"""§6 of the 2026-12-07 review of the atlas
(docs/reviews/transcriptome-atlas-2026-12-07.md): what PR1 had not tested
(PR1.1 P6). These are coverage, not regression tests: they hold on the
code before them.

- A fold. The panel folds nothing on its own, so :func:`fold_run` finalizes
  a copy of the run with two clusters reported the same. The EM's own
  closing fold does the rest.
- An independent oracle on a built store:
  - ``n_match``, ``aln_len``, ``score`` and ``aln_identity`` re-derived
    from the stored rows;
  - an edit distance no greater than the stored one;
  - mutations put into the corpus found where they were put.
- Departures against replay, where both place a read over the same span
  at the same edit distance.
- A two-round run, whose round-2 template ids (``2 << 40``) are the
  numbers a one-round run gives its nodes.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _atlas_fixtures import atlas_run, fold_run  # noqa: E402

pytest.importorskip("edlib")

ROUND_UNIT = 1 << 40


def _build(run_dir: Path, dest: Path):
    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    build_atlas(run_dir, dest, block_rows=16)
    return open_atlas(dest)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return atlas_run(tmp_path_factory.mktemp("verify_run"))


@pytest.fixture(scope="module")
def atlas(run):
    _demux, run_dir = run
    return run_dir, _build(run_dir, run_dir.parent / "atlas")


@pytest.fixture(scope="module")
def folded(run, tmp_path_factory):
    """``(run_dir, (absorbed, survivor), atlas)``: a copy of the run whose
    split template's two nodes (gene C's haplotypes) are one cluster by the
    closing fold."""
    demux, run_dir = run
    cn = pq.read_table(run_dir / "cluster_nodes.parquet")
    parents = cn.column("parent_template_id").to_pylist()
    split = [p for p in set(parents) if parents.count(p) == 2]
    assert len(split) == 1, "the panel's split template"
    pair = [
        t
        for t, p in zip(cn.column("node_template_id").to_pylist(), parents)
        if p == split[0]
    ]
    base = tmp_path_factory.mktemp("folded")
    dest = fold_run(demux, run_dir, base / "em", (pair[1], pair[0]))
    rd = dest / "rounds" / "r01"
    f = pq.read_table(rd / "folded_final.parquet")
    assert f.num_rows == 1
    absorbed = f.column("absorbed_template_id")[0].as_py()
    survivor = f.column("survivor_template_id")[0].as_py()
    assert {absorbed, survivor} == set(pair)
    return dest, (absorbed, survivor), _build(dest, base / "atlas")


@pytest.fixture(scope="module")
def two_rounds(tmp_path_factory):
    demux, run_dir = atlas_run(tmp_path_factory.mktemp("two_rounds"), rounds=2)
    assert (run_dir / "rounds" / "r02" / "_SUCCESS").exists()
    return run_dir, _build(run_dir, run_dir.parent / "atlas")


def _cluster_of_node(run_dir: Path, node: int) -> int:
    cn = pq.read_table(run_dir / "cluster_nodes.parquet")
    t = cn.filter(pc.equal(cn.column("node_template_id"), node))
    return int(t.column("cluster_id")[0].as_py())


def _n_reads(run_dir: Path) -> dict[int, int]:
    cl = pq.read_table(run_dir / "clusters.parquet", columns=["cluster_id", "n_reads"])
    return dict(
        zip(cl.column("cluster_id").to_pylist(), cl.column("n_reads").to_pylist())
    )


# ── a fold ───────────────────────────────────────────────────────────


def test_the_fold_is_the_runs_own(run, folded):
    """One fold, made by the closing fold: one cluster fewer, the survivor
    holding both nodes' reads, its consensus unchanged."""
    _demux, run_dir = run
    dest, (absorbed, survivor), _atlas = folded
    final = json.loads((dest / "rounds" / "r01" / "final.json").read_text())
    assert final["same_fold"] == "ok"
    assert (final["n_same_folded"], final["n_same_refused_extent"]) == (1, 0)

    before, after = _n_reads(run_dir), _n_reads(dest)
    assert len(after) == len(before) - 1
    cid = _cluster_of_node(dest, survivor)
    both = (
        before[_cluster_of_node(run_dir, absorbed)]
        + before[_cluster_of_node(run_dir, survivor)]
    )
    assert after[cid] == both

    cn = pq.read_table(dest / "cluster_nodes.parquet")
    row = cn.filter(pc.equal(cn.column("cluster_id"), cid)).to_pylist()[0]
    assert row["folded_node_template_ids"] == [absorbed] and row["n_folded"] == 1

    def consensus(d: Path, c: int) -> str:
        cl = pq.read_table(d / "clusters.parquet")
        t = cl.filter(pc.equal(cl.column("cluster_id"), c))
        return t.column("consensus_sequence")[0].as_py()

    assert consensus(dest, cid) == consensus(
        run_dir, _cluster_of_node(run_dir, survivor)
    )


def test_a_folded_nodes_reads_are_kept_marked_and_counted(folded):
    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.read import atlas_support_tables

    dest, (absorbed, survivor), atlas = folded
    cid = _cluster_of_node(dest, survivor)
    store = atlas.store

    # Every member once, as the run's membership has it.
    keys = [("cluster_id", "ascending"), ("read_id", "ascending")]
    mine = store.reads.select(["cluster_id", "read_id"]).sort_by(keys)
    theirs = pq.read_table(
        dest / "cluster_membership.parquet", columns=["cluster_id", "read_id"]
    )
    assert mine.equals(theirs.sort_by(keys))

    reads = store.cluster_slice(cid).reads
    role = reads.column("role").to_pylist()
    source = reads.column("source_node").to_pylist()
    n_folded = role.count(wire.ROLE_FOLDED)
    f = pq.read_table(dest / "rounds" / "r01" / "folded_final.parquet")
    assert n_folded == f.column("absorbed_n_reads")[0].as_py() > 0
    assert {s for s, r in zip(source, role) if r == wire.ROLE_FOLDED} == {absorbed}
    assert {s for s, r in zip(source, role) if r == wire.ROLE_OWN} == {survivor}
    # Aligned afresh to the survivor's consensus like any member: the two
    # are one gene's haplotypes, so every folded read is placed.
    placement = reads.column("placement").to_pylist()
    assert all(
        p & wire.PLACED for p, r in zip(placement, role) if r == wire.ROLE_FOLDED
    )

    idx = atlas.index
    row = idx.filter(pc.equal(idx.column("cluster_id"), cid)).to_pylist()[0]
    assert (row["n_folded"], row["n_folded_reads"]) == (1, n_folded)
    assert row["n_reads"] == reads.num_rows

    nodes = pq.read_table(atlas.path / "tables" / "nodes.parquet")
    n = nodes.filter(pc.equal(nodes.column("node_template_id"), absorbed)).to_pylist()
    assert n[0]["cluster_id"] == cid and n[0]["role"] == wire.ROLE_FOLDED
    assert n[0]["n_reads"] == n_folded

    tables, _meta = atlas_support_tables(atlas, cid)
    wire_reads = tables["reads"]
    got = dict(
        zip(
            wire_reads.column("read_row").to_pylist(),
            wire_reads.column("role").to_pylist(),
        )
    )
    want = dict(zip(reads.column("read_row").to_pylist(), role))
    assert got == want


def test_replay_lists_a_folded_nodes_reads_beside_the_cluster(folded):
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as RR

    dest, (_absorbed, survivor), atlas = folded
    cid = _cluster_of_node(dest, survivor)
    st = RR.support_tables(RR.replay_cluster(dest, cid), space="consensus")
    want = sorted(st.reads.column("read_row").to_pylist())
    got = sorted(atlas.store.cluster_slice(cid).reads.column("read_row").to_pylist())
    assert got == want


# ── an oracle on a built store ───────────────────────────────────────


_A, _B, _O, _E, _O2, _E2 = 2, 4, 4, 2, 24, 1  # minimap2 map-ont, written out


def _runs(lo: int, hi: int, deps: dict[int, int], ins: dict[int, int]) -> list:
    """The alignment the stored rows describe, as ``[length, op]`` runs,
    from the rows alone: a departure is a mismatch or (``-``) a deletion,
    an interior insertion sits before its column."""
    runs: list[list] = []

    def push(op: str, n: int = 1) -> None:
        if runs and runs[-1][1] == op:
            runs[-1][0] += n
        else:
            runs.append([n, op])

    for col in range(lo, hi):
        if col in ins:
            push("I", ins[col])
        base = deps.get(col)
        push("=" if base is None else ("D" if base == ord("-") else "X"))
    if hi in ins:
        push("I", ins[hi])
    return runs


def _score(runs) -> int:
    total = 0
    for n, op in runs:
        if op == "=":
            total += _A * n
        elif op == "X":
            total -= _B * n
        else:
            total -= min(_O + n * _E, _O2 + n * _E2)
    return total


def _store_reads(atlas, cid: int):
    """``(read_row, span, q, n_match, aln_len, score, identity, deps, ins)``
    of a cluster's placed reads, from the store."""
    from constellation.sequencing.transcriptome.atlas import wire

    sl = atlas.store.cluster_slice(cid)
    r = sl.reads.to_pydict()
    d = sl.departures.to_pydict()
    i = sl.insertions.to_pydict()
    for k, row in enumerate(r["read_row"]):
        if r["span_lo"][k] is None:
            continue
        d0, d1 = int(sl.dep_start[k]), int(sl.dep_start[k + 1])
        i0, i1 = int(sl.ins_start[k]), int(sl.ins_start[k + 1])
        deps = dict(zip(d["col"][d0:d1], d["base"][d0:d1]))
        ins: dict[int, int] = {}
        for col, kind, b in zip(
            i["before_col"][i0:i1], i["kind"][i0:i1], i["bases"][i0:i1]
        ):
            if kind == wire.INSERT_INTERIOR:
                ins[col] = ins.get(col, 0) + len(b)
        yield (
            row,
            (r["span_lo"][k], r["span_hi"][k]),
            (r["q_start"][k], r["q_end"][k]),
            r["n_match"][k],
            r["aln_len"][k],
            r["score"][k],
            r["aln_identity"][k],
            deps,
            ins,
        )


def _consensus(atlas) -> dict[int, str]:
    seqs = pq.read_table(atlas.path / "tables" / "sequences.parquet")
    return dict(
        zip(seqs.column("cluster_id").to_pylist(), seqs.column("consensus").to_pylist())
    )


def _windows(run_dir: Path, rows: list[int]) -> dict[int, str]:
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
    )

    rs = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:
        return dict(zip(rows, rs.take_sequences(np.asarray(rows, dtype=np.int64))))
    finally:
        rs.close()


def test_the_stored_counts_and_score_are_the_stored_rows(atlas):
    """On a built store, every placed read's counts and map-ont score are
    what its departure and insertion rows describe, and no global
    alignment of the same two stretches needs more edits than they do."""
    import edlib

    run_dir, at = atlas
    cons = _consensus(at)
    n = 0
    for cid in at.store.cluster_ids.tolist():
        placed = list(_store_reads(at, cid))
        windows = _windows(run_dir, [p[0] for p in placed])
        for row, (lo, hi), (
            qs,
            qe,
        ), n_match, aln_len, score, ident, deps, ins in placed:
            runs = _runs(lo, hi, deps, ins)
            assert n_match == sum(k for k, op in runs if op == "=")
            assert aln_len == sum(k for k, _op in runs)
            assert score == _score(runs)
            assert ident == pytest.approx(n_match / aln_len, rel=1e-6)
            edits = len(deps) + sum(ins.values())
            q, t = windows[row][qs:qe], cons[cid][lo:hi]
            assert edlib.align(q, t, mode="NW")["editDistance"] <= edits
            n += 1
    assert n > 100


def _mutate(cons: str, k: int) -> tuple[str, dict, int, str]:
    """``cons`` with a substitution, a deletion and an insertion at columns
    that depend on ``k``, each where no other placement is as cheap (a
    deleted or inserted base unlike its neighbours). Returns the read, the
    expected departures, the insertion's column and its base."""
    rng = np.random.default_rng(1000 + k)
    n = len(cons)
    lo, hi = 60, n - 60
    while True:
        sub, dele, ins = sorted(rng.choice(np.arange(lo, hi), 3, replace=False))
        if min(dele - sub, ins - dele) < 15:
            continue
        if cons[dele] in (cons[dele - 1], cons[dele + 1]):
            continue
        new = next(b for b in "ACGT" if b not in (cons[ins - 1], cons[ins]))
        old = cons[sub]
        to = next(b for b in "ACGT" if b != old)
        read = (
            cons[:sub]
            + to
            + cons[sub + 1 : dele]
            + cons[dele + 1 : ins]
            + new
            + cons[ins:]
        )
        return read, {int(sub): ord(to), int(dele): ord("-")}, int(ins), new


def test_mutations_put_into_the_corpus_are_found_where_they_were_put(run, tmp_path):
    """Each member of one cluster replaced in the corpus by its consensus
    with a substitution, a deletion and an insertion: the store built from
    it holds exactly those, at their columns."""
    from constellation.sequencing.transcriptome.atlas import wire
    from constellation.sequencing.transcriptome.atlas.store import SupportStore
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        build_support,
    )

    _demux, run_dir = run
    copy = tmp_path / "em"
    shutil.copytree(run_dir, copy, symlinks=True)
    cl = pq.read_table(copy / "clusters.parquet").sort_by([("n_reads", "descending")])
    cid = cl.column("cluster_id")[0].as_py()
    cons = cl.column("consensus_sequence")[0].as_py()
    mem = pq.read_table(copy / "cluster_membership.parquet")
    ids = set(
        mem.filter(pc.equal(mem.column("cluster_id"), cid))
        .column("read_id")
        .to_pylist()
    )

    path = copy / "corpus" / "reads.arrow"
    with pa.memory_map(str(path), "r") as mm:
        corpus = pa.ipc.open_file(mm).read_all()
    seq = corpus.column("sequence").to_pylist()
    read_ids = corpus.column("read_id").to_pylist()
    # A read with two windows (the concatemer) has one in another cluster.
    ids -= {rid for rid in ids if read_ids.count(rid) > 1}
    expect: dict[int, tuple] = {}
    for row, rid in enumerate(read_ids):
        if rid in ids:
            read, deps, ins_col, ins_base = _mutate(cons, row)
            seq[row] = read
            expect[row] = (read, deps, ins_col, ins_base)
    assert len(expect) == len(ids) > 10
    corpus = corpus.set_column(
        corpus.schema.get_field_index("sequence"),
        corpus.schema.field("sequence"),
        pa.array(seq, corpus.schema.field("sequence").type),
    )
    path.unlink()
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, corpus.schema) as w:
        w.write_table(corpus)

    b = build_support(copy, tmp_path / "support", work_dir=tmp_path / "work")
    store = SupportStore.open(b.store_dir)
    sl = store.cluster_slice(cid)
    r = sl.reads.to_pydict()
    dep, ins = sl.departures.to_pydict(), sl.insertions.to_pydict()
    checked = 0
    for k, row in enumerate(r["read_row"]):
        if row not in expect:
            continue
        read, deps, ins_col, ins_base = expect[row]
        assert (r["span_lo"][k], r["span_hi"][k]) == (0, len(cons))
        assert (r["q_start"][k], r["q_end"][k]) == (0, len(read))
        d0, d1 = int(sl.dep_start[k]), int(sl.dep_start[k + 1])
        assert dict(zip(dep["col"][d0:d1], dep["base"][d0:d1])) == deps
        i0, i1 = int(sl.ins_start[k]), int(sl.ins_start[k + 1])
        got = [
            (c, kind, bytes(x))
            for c, kind, x in zip(
                ins["before_col"][i0:i1], ins["kind"][i0:i1], ins["bases"][i0:i1]
            )
        ]
        assert got == [(ins_col, wire.INSERT_INTERIOR, ins_base.encode())]
        assert r["n_match"][k] == len(cons) - 2
        assert r["aln_len"][k] == len(cons) + 1
        checked += 1
    assert checked == len(expect)


# ── departures against replay ────────────────────────────────────────


def test_departures_are_replays_where_both_place_a_read_alike(atlas):
    """Where the store's fresh alignment and the replay's projection place
    a read over the same span at the same edit distance, they name the
    same departures and insertions. (Replay projects only the reads its
    M-step sampled, so only those are compared.)"""
    from constellation.sequencing.transcriptome.cluster.denovo.em import results as RR

    run_dir, at = atlas
    compared = fewer = 0
    for cid in at.store.cluster_ids.tolist():
        st = RR.support_tables(RR.replay_cluster(run_dir, cid), space="consensus")
        t = st.reads.to_pydict()
        td, ti = st.departures.to_pydict(), st.insertions.to_pydict()
        deps: dict[int, dict] = {}
        for idx, col, base in zip(td["read_idx"], td["col"], td["base"]):
            deps.setdefault(idx, {})[col] = base
        inserted: dict[int, dict] = {}
        for idx, col, n, kind in zip(
            ti["read_idx"], ti["before_col"], ti["length"], ti["kind"]
        ):
            if kind == 0:
                inserted.setdefault(idx, {})
                inserted[idx][col] = inserted[idx].get(col, 0) + n
        theirs = {
            row: (lo, hi, deps.get(idx, {}), inserted.get(idx, {}))
            for idx, row, lo, hi in zip(
                t["idx"], t["read_row"], t["span_lo"], t["span_hi"]
            )
            if lo is not None
        }
        for row, span, _q, _m, _l, _s, _i, mine_d, mine_i in _store_reads(at, cid):
            if row not in theirs:
                continue
            lo, hi, their_d, their_i = theirs[row]
            mine = len(mine_d) + sum(mine_i.values())
            other = len(their_d) + sum(their_i.values())
            fewer += mine < other
            if span != (lo, hi) or mine != other:
                continue
            assert (mine_d, mine_i) == (their_d, their_i), (cid, row)
            compared += 1
    assert compared > 20
    assert fewer <= 2  # a fresh alignment may find a cheaper one, rarely


# ── two rounds: the id space ─────────────────────────────────────────


def test_a_two_round_atlas_keeps_round_twos_templates_and_nodes_apart(two_rounds):
    from constellation.sequencing.transcriptome.atlas import wire

    run_dir, at = two_rounds
    assert at.manifest.estep.get("round") == 2

    # The clusters are round 2's nodes (3 << 40), made from round 2's
    # templates (2 << 40): the numbers a one-round run gives its nodes.
    idx = at.index
    assert set(idx.column("round").to_pylist()) == {2}
    assert all(t >> 40 == 3 for t in idx.column("node_template_id").to_pylist())
    assert all(t >> 40 == 2 for t in idx.column("parent_template_id").to_pylist())
    nodes = pq.read_table(at.path / "tables" / "nodes.parquet")
    assert all(t >> 40 == 3 for t in nodes.column("node_template_id").to_pylist())
    assert all(t >> 40 == 2 for t in nodes.column("parent_template_id").to_pylist())
    assert nodes.column("cluster_id").null_count == 0

    reads = at.store.reads
    own = pc.equal(reads.column("role"), wire.ROLE_OWN)
    src = reads.filter(own).column("source_node").to_pylist()
    assert src and all(t >> 40 == 3 for t in src)
    est = [t for t in reads.column("estep_template_id").to_pylist() if t is not None]
    assert est and all(t >> 40 == 2 for t in est)
    runner = [
        t for t in reads.column("runner_up_template_id").to_pylist() if t is not None
    ]
    assert all(t >> 40 == 2 for t in runner)
    # Each read's own node is a node of the cluster it is in.
    by_node = dict(
        zip(
            nodes.column("node_template_id").to_pylist(),
            nodes.column("cluster_id").to_pylist(),
        )
    )
    for c, s in zip(reads.filter(own).column("cluster_id").to_pylist(), src):
        assert by_node[s] == c

    # The evidence is round 2's, of the template each cluster was refined
    # from, replayed and verified there.
    from constellation.sequencing.transcriptome.atlas.schemas import (
        EVIDENCE_CLUSTERS_FILE,
    )

    with pa.memory_map(str(at.path / "evidence" / EVIDENCE_CLUSTERS_FILE), "r") as mm:
        ev = pa.ipc.open_file(mm).read_all()
    parent = dict(
        zip(
            idx.column("cluster_id").to_pylist(),
            idx.column("parent_template_id").to_pylist(),
        )
    )
    for c, r, t, ok in zip(
        ev.column("cluster_id").to_pylist(),
        ev.column("source_round").to_pylist(),
        ev.column("source_template_id").to_pylist(),
        ev.column("replay_verified").to_pylist(),
    ):
        assert (r, t) == (2, parent[c])
        assert ok
