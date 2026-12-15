"""The ``same_protein`` and ``protein_homology`` layers (PR3a P5, plan §6)."""

from __future__ import annotations

import json
import random
import shutil

import numpy as np
import pyarrow as pa
import pytest

from constellation.annotation.keys import protein_key
from constellation.annotation.run import distinct_proteins
from constellation.sequencing.transcriptome.annotate import protein_homology as ph
from constellation.sequencing.transcriptome.annotate.layers import (
    PROTEIN_HOMOLOGY,
    protein_homology_layer,
    same_protein_layer,
)

AA = "ACDEFGHIKLMNPQRSTVWY"


class FakeAtlas:
    """An atlas index of ``(cluster_id, n_reads, protein or None)``."""

    def __init__(self, rows):
        rows = sorted(rows)
        keys = [protein_key(p) if p else (None, None) for _, _, p in rows]
        self.proteins = {c: p for c, _, p in rows}
        self.index = pa.table(
            {
                "cluster_id": pa.array([c for c, _, _ in rows], pa.int64()),
                "n_reads": pa.array([n for _, n, _ in rows], pa.int64()),
                "protein_length": pa.array(
                    [len(p) if p else 0 for _, _, p in rows], pa.int32()
                ),
                "protein_content_id": pa.array([k[0] for k in keys], pa.int64()),
                "protein_digest": pa.array([k[1] for k in keys], pa.binary(16)),
            }
        )

    def scope(self):
        return self.index.column("cluster_id").to_numpy()

    def in_scope_proteins(self, scope):
        return distinct_proteins([self.proteins[c] for c in scope if self.proteins[c]])


def _rand(rng, n):
    return "M" + "".join(rng.choice(AA) for _ in range(n - 1))


def _mutate(rng, seq, frac):
    s = list(seq)
    for i in rng.sample(range(1, len(s)), int(frac * len(s))):
        s[i] = rng.choice([a for a in AA if a != s[i]])
    return "".join(s)


# ── same_protein ───────────────────────────────────────────────────────


def test_same_protein_is_a_star_on_each_proteins_deepest_cluster():
    rng = random.Random(1)
    a, b, c = (_rand(rng, 80) for _ in range(3))
    atlas = FakeAtlas(
        [
            (1, 5, a),
            (2, 40, a),
            (3, 40, a),  # ties with 2 at 40: the lower id (2) is the centre
            (4, 3, b),  # alone: no edge
            (5, 9, None),  # no protein: counted, no edge
            (6, 2, c),
            (9, 2, c),  # ties with 6: 6 leads
            (11, 100, a),  # out of scope below
        ]
    )
    scope = np.array([1, 2, 3, 4, 5, 6, 9])
    layer = same_protein_layer(atlas, scope)
    got = [
        (r["src_cluster_id"], r["dst_cluster_id"], r["weight"])
        for r in layer.table.to_pylist()
    ]
    assert got == [(1, 2, 1.0), (3, 2, 1.0), (9, 6, 1.0)]
    assert layer.table.column("protein_content_id").to_pylist()[2] == protein_key(c)[0]
    r = layer.report
    assert (r["edges"], r["proteins"], r["proteins_with_several_clusters"]) == (3, 3, 2)
    assert (r["out_of_scope"], r["without_protein"], r["with_protein"]) == (1, 1, 6)
    # Cluster 11 (deepest of all for protein a) is out of scope and leads nothing.
    assert 11 not in layer.table.column("dst_cluster_id").to_pylist()


def test_same_protein_on_an_empty_and_a_singleton_scope():
    atlas = FakeAtlas([(1, 3, "MKV"), (2, 3, "MKV")])
    for scope in (np.array([], np.int64), np.array([1])):
        layer = same_protein_layer(atlas, scope)
        assert layer.table.num_rows == 0
    assert same_protein_layer(atlas, np.array([1, 2])).table.num_rows == 1


def test_same_protein_is_unchanged_by_the_order_of_its_input():
    rng = random.Random(2)
    prots = [_rand(rng, 50) for _ in range(5)]
    rows = [(i, rng.randint(1, 9), prots[i % 5]) for i in range(1, 30)]
    atlas = FakeAtlas(rows)
    scope = atlas.scope()
    want = same_protein_layer(atlas, scope).table
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(scope)
        assert same_protein_layer(atlas, perm).table.equals(want)


# ── protein_homology, from an entry ────────────────────────────────────


def _entry(tmp_path, proteins: pa.Table, hits):
    """A hand-made cache entry, whole and consistent: ``hits`` as
    ``(query, target, bits)`` by index into ``proteins`` in key order."""
    import pyarrow.parquet as pq

    t = ph.distinct_keys(proteins)
    n = t.num_rows
    d = tmp_path / "entry"
    d.mkdir(parents=True)
    hits = sorted(hits)
    n_qual = np.bincount(np.array([q for q, _, _ in hits], np.int64), minlength=n)
    params = ph.SearchParams()
    prot = pa.table(
        {
            "content_id": t.column("content_id"),
            "seq_digest": t.column("seq_digest"),
            "n_prefilter": pa.array(n_qual + 1, pa.int32()),
            "n_qualifying": pa.array(n_qual, pa.int32()),
            "saturated": pa.array(n_qual + 1 >= params.max_seqs),
            "capped": pa.array(n_qual >= params.max_hits),
        }
    ).cast(ph.PROTEINS_SCHEMA)
    h = pa.table(
        {
            "query": pa.array([q for q, _, _ in hits], pa.int32()),
            "target": pa.array([s for _, s, _ in hits], pa.int32()),
            "identity": pa.array([0.9] * len(hits)),
            "q_cov": pa.array([0.95] * len(hits)),
            "t_cov": pa.array([0.9] * len(hits)),
            "evalue": pa.array([1e-30] * len(hits)),
            "bits": pa.array([float(b) for _, _, b in hits]),
        }
    ).cast(ph.HITS_SCHEMA)
    pq.write_table(prot, d / "proteins.parquet")
    pq.write_table(h, d / "hits.parquet")
    rec = {
        "version": ph.SEARCH_VERSION,
        "key": "k" * 64,
        "proteins_digest": ph.proteins_digest(t),
        "n_proteins": n,
        "params": params.to_dict(),
        "mmseqs": {"version": "x", "sha256": None},
        "hits": h.num_rows,
        "saturated": int(prot.column("saturated").to_numpy().sum()),
        "capped": int(prot.column("capped").to_numpy().sum()),
    }
    (d / "layer.json").write_text(json.dumps(rec))
    return ph.Entry(d, rec)


def _rewrite(entry, name, table):
    import pyarrow.parquet as pq

    pq.write_table(table, entry.path / name)


def _damaged_entries():
    """``(what, mutate)``: each makes a whole hand-made entry wrong in one
    way that its footers and schemas do not show."""

    def drop(field):
        return lambda e: e.record.pop(field)

    def prot_col(name, fn):
        def f(e):
            p = pa.Table.from_pydict(
                {c: e_tables(e)[0].column(c) for c in ph.PROTEINS_SCHEMA.names}
            )
            i = p.schema.get_field_index(name)
            _rewrite(e, "proteins.parquet", p.set_column(i, name, fn(p.column(name))))
        return f

    def hits_of(fn):
        def f(e):
            _rewrite(e, "hits.parquet", fn(e_tables(e)[1]).cast(ph.HITS_SCHEMA))
        return f

    def flip(col):
        return pa.array([not v for v in col.to_pylist()])

    return {
        # The reviewer's case: no hits count, an empty hits table, proteins
        # saying they have qualifying hits.
        "no_hits_count_and_empty_hits": lambda e: (
            e.record.pop("hits"),
            _rewrite(e, "hits.parquet", ph.HITS_SCHEMA.empty_table()),
        ),
        "no_n_proteins": drop("n_proteins"),
        "no_proteins_digest": drop("proteins_digest"),
        "no_params": drop("params"),
        "no_version": drop("version"),
        "other_version": lambda e: e.record.update(version=ph.SEARCH_VERSION + 1),
        "bad_params": lambda e: e.record.update(params={"evalue": -1}),
        "count_a_string": lambda e: e.record.update(hits=str(e.record["hits"])),
        "hits_count_wrong": lambda e: e.record.update(hits=e.record["hits"] + 1),
        "hits_emptied": hits_of(lambda h: h.slice(0, 0)),
        "a_hit_dropped": hits_of(lambda h: h.slice(0, h.num_rows - 1)),
        "proteins_of_another_entry": prot_col(
            "content_id", lambda c: pa.array([v + 1 for v in c.to_pylist()], pa.int64())
        ),
        "proteins_reordered": lambda e: _rewrite(
            e, "proteins.parquet", e_tables(e)[0].take(pa.array([1, 0, 2, 3]))
        ),
        "qualifying_without_hits": prot_col(
            "n_qualifying", lambda c: pa.array([v + 1 for v in c.to_pylist()], pa.int32())
        ),
        "flags_flipped": prot_col("saturated", flip),
        "hit_out_of_range": hits_of(
            lambda h: h.set_column(1, "target", pa.array([99] * h.num_rows, pa.int32()))
        ),
        "self_hit": hits_of(lambda h: h.set_column(1, "target", h.column("query"))),
        "duplicate_pair": hits_of(lambda h: pa.concat_tables([h, h.slice(0, 1)]).sort_by(
            [("query", "ascending"), ("target", "ascending")]
        )),
        "a_hit_the_thresholds_refuse": hits_of(
            lambda h: h.set_column(
                3, "q_cov", pa.array([0.1] * h.num_rows, pa.float64())
            )
        ),
        "hits_of_another_entry_same_schema": hits_of(
            lambda h: h.set_column(
                0, "query", pa.array([(q + 1) % 4 for q in h.column("query").to_pylist()], pa.int32())
            ).sort_by([("query", "ascending"), ("target", "ascending")])
        ),
    }


def e_tables(e):
    import pyarrow.parquet as pq

    return pq.read_table(e.path / "proteins.parquet"), pq.read_table(e.path / "hits.parquet")


def _four_proteins():
    rng = random.Random(8)
    prots = distinct_proteins([_rand(rng, 50) for _ in range(4)])
    hits = [(0, 1, 90.0), (0, 2, 80.0), (1, 0, 90.0), (3, 2, 70.0)]
    return prots, hits


@pytest.mark.parametrize("damage", sorted(_damaged_entries()))
def test_an_entry_inconsistent_with_itself_is_refused(tmp_path, damage):
    """Review of PR3a, 2026-12-13: the preflight read footers, schemas and
    optional counts, and publication trusted positions into tables nothing
    had held to the entry's record."""
    prots, hits = _four_proteins()
    entry = _entry(tmp_path, prots, hits)
    assert entry.damage() == []
    entry.check()
    _damaged_entries()[damage](entry)
    assert entry.damage()
    with pytest.raises(ph.LayerUnavailable, match="damaged"):
        entry.check()
    with pytest.raises(ph.LayerUnavailable, match="damaged"):
        entry.tables()


def test_publication_reads_through_the_same_contract(tmp_path):
    rng = random.Random(9)
    p = [_rand(rng, 60) for _ in range(3)]
    atlas = FakeAtlas([(10, 5, p[0]), (20, 4, p[1]), (30, 1, p[2])])
    scope = atlas.scope()
    prots = atlas.in_scope_proteins(scope)
    entry = _entry(tmp_path, prots, [(0, 1, 50.0), (1, 0, 60.0)])
    assert protein_homology_layer(atlas, scope, entry).table.num_rows == 1
    _rewrite(entry, "hits.parquet", ph.HITS_SCHEMA.empty_table())
    with pytest.raises(ph.LayerUnavailable, match="damaged"):
        protein_homology_layer(atlas, scope, entry)


def test_a_copied_entry_with_damage_is_refused_by_find_entry(tmp_path, monkeypatch):
    from constellation.core.stages import mark_done

    prots, hits = _four_proteins()
    entry = _entry(tmp_path / "made", prots, hits)
    root = tmp_path / "cache"
    copy = ph.cache_dir(root) / "entry"
    shutil.copytree(entry.path, copy)
    mark_done(copy, entry.record["key"])
    digest = ph.proteins_digest(prots)
    assert ph.find_entry(root, digest, ph.SearchParams(), None).path == copy
    rec = json.loads((copy / "layer.json").read_text())
    del rec["hits"]
    (copy / "layer.json").write_text(json.dumps(rec))
    _rewrite(ph.Entry(copy, rec), "hits.parquet", ph.HITS_SCHEMA.empty_table())
    with pytest.raises(ph.LayerUnavailable, match="damaged"):
        ph.find_entry(root, digest, ph.SearchParams(), None)


def test_one_edge_per_pair_with_both_directions_or_one():
    rng = random.Random(3)
    p = [_rand(rng, 60) for _ in range(3)]
    atlas = FakeAtlas(
        [(10, 5, p[0]), (11, 9, p[0]), (20, 4, p[1]), (30, 1, p[2]), (40, 2, None)]
    )
    scope = atlas.scope()
    prots = atlas.in_scope_proteins(scope)
    order = ph.distinct_keys(prots).column("content_id").to_pylist()
    pi = [order.index(protein_key(s)[0]) for s in p]
    hits = [
        (pi[0], pi[1], 100.0),  # both directions: one edge, both attribute sets
        (pi[1], pi[0], 120.0),
        (pi[2], pi[1], 50.0),  # one direction only
    ]
    layer = protein_homology_layer(atlas, scope, _entry(_tmp(), prots, hits))
    rows = {(r["src_cluster_id"], r["dst_cluster_id"]): r for r in layer.table.to_pylist()}
    # p0's deepest cluster is 11; edges sit on the deepest clusters, src the lower id.
    assert set(rows) == {(11, 20), (20, 30)}
    e = rows[(11, 20)]
    assert e["weight"] == 120.0
    assert (e["src_bits"], e["dst_bits"]) == (100.0, 120.0)
    e = rows[(20, 30)]
    assert e["dst_bits"] == 50.0 and e["src_bits"] is None and e["src_identity"] is None
    assert e["weight"] == 50.0
    assert all(r["src_cluster_id"] != r["dst_cluster_id"] for r in rows.values())
    assert layer.table.column_names[6:] == [a.name for a in PROTEIN_HOMOLOGY.attrs]
    assert layer.report["without_protein"] == 1


def _tmp():
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp(prefix="ph_entry_"))


def test_an_entry_of_other_proteins_is_refused():
    rng = random.Random(4)
    atlas = FakeAtlas([(1, 1, _rand(rng, 40)), (2, 1, _rand(rng, 40))])
    other = distinct_proteins([_rand(rng, 40), _rand(rng, 40)])
    with pytest.raises(ValueError, match="other proteins"):
        protein_homology_layer(atlas, atlas.scope(), _entry(_tmp(), other, []))


def test_fewer_than_two_proteins_need_no_search():
    atlas = FakeAtlas([(1, 1, "MKVL"), (2, 4, "MKVL")])
    layer = protein_homology_layer(atlas, atlas.scope(), None)
    assert layer.table.num_rows == 0
    assert layer.report["proteins"] == 1 and layer.report["cache_entry"] is None


# ── protein_homology, searched (mmseqs) ────────────────────────────────


def _need_mmseqs():
    if ph.mmseqs_for_layer() is None:
        pytest.skip("mmseqs not available")


def _family(seed=5, n_family=8, n_other=4, length=220):
    rng = random.Random(seed)
    root = _rand(rng, length)
    fam = [root] + [_mutate(rng, root, 0.12) for _ in range(n_family - 1)]
    other = [_rand(rng, length) for _ in range(n_other)]
    return fam, other


def test_the_search_finds_every_family_pair_and_nothing_else(tmp_path):
    _need_mmseqs()
    fam, other = _family()
    rows = [(i + 1, 10 - (i % 3), s) for i, s in enumerate(fam + other)]
    atlas = FakeAtlas(rows)
    scope = atlas.scope()
    prots = atlas.in_scope_proteins(scope)
    entry, reused = ph.search(prots, ph.SearchParams(), root=tmp_path, threads=2)
    assert not reused
    layer = protein_homology_layer(atlas, scope, entry)
    pairs = {(r["src_cluster_id"], r["dst_cluster_id"]) for r in layer.table.to_pylist()}
    fam_ids = range(1, len(fam) + 1)
    # Every family pair, including each member's sixth and later hits.
    assert pairs == {(a, b) for a in fam_ids for b in fam_ids if a < b}
    assert layer.report["saturated"] == 0 and layer.report["capped"] == 0
    bench = layer.report["recall_benchmark"]
    if entry.record["mmseqs"]["version"] == ph.MEASURED_RECALL["mmseqs_version"]:
        assert bench == ph.MEASURED_RECALL and "not a measurement" in bench["kind"]
    else:
        assert bench is None
    # Both directions qualify for every family pair.
    assert all(
        r["src_bits"] is not None and r["dst_bits"] is not None
        for r in layer.table.to_pylist()
    )
    # The same edges, bit for bit, under a permutation of the input.
    shuffled = prots.take(pa.array(np.random.default_rng(0).permutation(prots.num_rows)))
    again, reused = ph.search(shuffled, ph.SearchParams(), root=tmp_path, threads=2)
    assert reused and again.path == entry.path
    perm = np.random.default_rng(1).permutation(scope)
    assert protein_homology_layer(atlas, perm, again).table.equals(layer.table)


def test_the_cache_is_rebuilt_on_a_changed_scope_or_parameter(tmp_path):
    _need_mmseqs()
    fam, other = _family(n_family=4, n_other=2, length=120)
    prots = distinct_proteins(fam + other)
    e1, _ = ph.search(prots, ph.SearchParams(), root=tmp_path, threads=2)
    e2, r2 = ph.search(prots.slice(0, 5), ph.SearchParams(), root=tmp_path, threads=2)
    e3, r3 = ph.search(prots, ph.SearchParams(coverage=0.5), root=tmp_path, threads=2)
    assert not r2 and not r3
    assert len({e1.path, e2.path, e3.path}) == 3


def test_a_build_that_dies_leaves_no_entry(tmp_path, monkeypatch):
    _need_mmseqs()
    fam, _ = _family(n_family=3, n_other=0, length=100)
    prots = distinct_proteins(fam)

    def die(*a, **k):
        raise KeyboardInterrupt("killed")

    monkeypatch.setattr(ph, "_run_search", die)
    with pytest.raises(KeyboardInterrupt):
        ph.search(prots, ph.SearchParams(), root=tmp_path)
    digest = ph.proteins_digest(prots)
    assert ph.find_entry(tmp_path, digest, ph.SearchParams(), ph.mmseqs_for_layer()) is None
    assert ph.find_entry(tmp_path, digest, ph.SearchParams(), None) is None
    assert not [p for p in ph.cache_dir(tmp_path).iterdir() if not p.name.startswith(".")]


@pytest.mark.parametrize(
    "fault",
    [
        "no_stats",
        "no_aln",
        "aln_cut",
        "aln_cut_after_every_self_hit",
        "aln_stats_missing",
        "aln_stats_cut",
        "stats_cut",
        "stats_empty",
    ],
)
def test_a_search_missing_an_output_leaves_no_entry(tmp_path, monkeypatch, fault):
    """mmseqs exiting 0 without whole outputs fails the build: never an
    empty graph, never an unsaturated one (review of PR3a, 2026-12-12)."""
    _need_mmseqs()
    fam, other = _family(n_family=3, n_other=1, length=100)
    prots = distinct_proteins(fam + other)
    real = ph._run_search

    def damaged(work, fasta, params, threads):
        real(work, fasta, params, threads)
        stats, aln = work / "pref_stats.tsv", work / "aln.tsv"
        if fault == "no_stats":
            stats.unlink()
        elif fault == "no_aln":
            aln.unlink()
        elif fault == "aln_cut":
            lines = aln.read_text().splitlines(keepends=True)
            aln.write_text("".join(lines[: len(lines) // 2]))
        elif fault == "aln_cut_after_every_self_hit":
            # Review of PR3a, 2026-12-13: the last non-self alignment lost,
            # every self-hit still there.
            lines = aln.read_text().splitlines(keepends=True)
            last = max(
                i for i, x in enumerate(lines) if x.split("\t")[0] != x.split("\t")[1]
            )
            kept = lines[:last] + lines[last + 1 :]
            names = {x.split("\t")[0] for x in lines}
            assert {x.split("\t")[0] for x in kept if x.split("\t")[0] == x.split("\t")[1]} == names
            aln.write_text("".join(kept))
        elif fault == "aln_stats_missing":
            (work / "aln_stats.tsv").unlink()
        elif fault == "aln_stats_cut":
            p = work / "aln_stats.tsv"
            p.write_text("".join(p.read_text().splitlines(keepends=True)[:-1]))
        elif fault == "stats_cut":
            stats.write_text("".join(stats.read_text().splitlines(keepends=True)[:-1]))
        else:
            stats.write_text("")

    monkeypatch.setattr(ph, "_run_search", damaged)
    with pytest.raises(ph.LayerSearchError):
        ph.search(prots, ph.SearchParams(), root=tmp_path, threads=2)
    digest = ph.proteins_digest(prots)
    assert ph.find_entry(tmp_path, digest, ph.SearchParams(), ph.mmseqs_for_layer()) is None
    assert ph.find_entry(tmp_path, digest, ph.SearchParams(), None) is None


@pytest.mark.parametrize("damage", ["hits_missing", "proteins_missing", "hits_truncated", "record_missing"])
def test_a_damaged_entry_is_refused_not_used_or_rebuilt(tmp_path, monkeypatch, damage):
    _need_mmseqs()
    fam, other = _family(n_family=3, n_other=1, length=100)
    prots = distinct_proteins(fam + other)
    entry, _ = ph.search(prots, ph.SearchParams(), root=tmp_path / "a", threads=2)
    root = tmp_path / "b"
    copy = ph.cache_dir(root) / entry.path.name
    shutil.copytree(entry.path, copy)
    if damage == "hits_missing":
        (copy / "hits.parquet").unlink()
    elif damage == "proteins_missing":
        (copy / "proteins.parquet").unlink()
    elif damage == "hits_truncated":
        data = (copy / "hits.parquet").read_bytes()
        (copy / "hits.parquet").write_bytes(data[: len(data) // 2])
    else:
        (copy / "layer.json").unlink()
    digest = ph.proteins_digest(prots)
    mm = ph.mmseqs_for_layer()
    if damage != "record_missing":  # without a record it is no entry at all
        with pytest.raises(ph.LayerUnavailable, match="damaged"):
            ph.find_entry(root, digest, ph.SearchParams(), None)
        with pytest.raises(ph.LayerUnavailable, match="damaged"):
            ph.find_entry(root, digest, ph.SearchParams(), mm)
    # With mmseqs, the stamped entry is neither read nor built over.
    before = sorted(p.name for p in copy.iterdir())
    with pytest.raises(ph.LayerUnavailable, match="damaged"):
        ph.search(prots, ph.SearchParams(), root=root, threads=2)
    assert sorted(p.name for p in copy.iterdir()) == before


def test_the_recall_benchmark_is_offered_only_for_its_own_search():
    p = dict(ph.MEASURED_RECALL["params"])
    mm = {"version": ph.MEASURED_RECALL["mmseqs_version"], "sha256": "0" * 64}
    assert ph.recall_benchmark_for(p, mm)["recall"] == ph.MEASURED_RECALL["recall"]
    assert ph.recall_benchmark_for(p, {"version": "15.6f452"}) is None
    assert ph.recall_benchmark_for({**p, "coverage": 0.5}, mm) is None
    assert ph.recall_benchmark_for(p, None) is None
    # Frozen values, not SearchParams' defaults read at import.
    import ast
    import inspect

    src = inspect.getsource(ph)
    tree = ast.parse(src)
    assigned = next(
        n.value for n in ast.walk(tree)
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "MEASURED_RECALL"
    )
    assert "SearchParams" not in ast.unparse(assigned)


def test_saturated_and_capped_are_reported(tmp_path):
    _need_mmseqs()
    fam, other = _family(n_family=6, n_other=2, length=150)
    prots = distinct_proteins(fam + other)
    params = ph.SearchParams(max_seqs=3, max_hits=2)
    entry, _ = ph.search(prots, params, root=tmp_path, threads=2)
    p = entry.proteins()
    keys = ph.distinct_keys(prots).column("content_id").to_pylist()
    fam_rows = [keys.index(protein_key(s)[0]) for s in fam]
    sat = p.column("saturated").to_pylist()
    cap = p.column("capped").to_pylist()
    assert all(sat[i] for i in fam_rows)  # the prefilter returned 3 (the limit)
    assert all(cap[i] for i in fam_rows)  # 2 qualifying hits reached max_hits
    assert p.column("n_prefilter").to_pylist()[fam_rows[0]] == 3
    hits = entry.hits()
    q = hits.column("query").to_numpy()
    assert np.bincount(q).max() <= 2
    assert entry.record["saturated"] == sum(sat)


def test_a_copied_entry_serves_without_mmseqs(tmp_path, monkeypatch):
    _need_mmseqs()
    fam, other = _family(n_family=3, n_other=1, length=100)
    prots = distinct_proteins(fam + other)
    entry, _ = ph.search(prots, ph.SearchParams(), root=tmp_path / "a", threads=2)
    copy = tmp_path / "b"
    shutil.copytree(entry.path, ph.cache_dir(copy) / entry.path.name)
    monkeypatch.setattr(ph, "mmseqs_for_layer", lambda: None)
    got, reused = ph.search(prots, ph.SearchParams(), root=copy)
    assert reused and got.key == entry.key
    with pytest.raises(ph.LayerUnavailable):
        ph.search(prots.slice(0, 2), ph.SearchParams(), root=copy)
    # Two entries of the same proteins by different mmseqs: refused, not picked.
    twin = ph.cache_dir(copy) / "twin"
    shutil.copytree(entry.path, twin)
    rec = json.loads((twin / "layer.json").read_text())
    rec["key"] = "f" * 64
    rec["mmseqs"] = {"version": "other", "sha256": "0" * 64}
    (twin / "layer.json").write_text(json.dumps(rec))
    from constellation.core.stages import mark_done

    mark_done(twin, rec["key"])
    with pytest.raises(ph.LayerUnavailable, match="2 cache entries"):
        ph.search(prots, ph.SearchParams(), root=copy)


# ── revisions with and without the new layers ──────────────────────────


def test_a_revision_without_the_new_layers_reads_as_before(tmp_path):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.annotate.export import (
        read_layer,
        read_layer_descriptors,
        read_record,
    )
    from constellation.sequencing.transcriptome.annotate.workflow import annotate_atlas
    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    _demux, run = atlas_run(tmp_path / "a")
    build_atlas(run, block_rows=16)
    before = open_atlas(run / "atlas")
    # An unannotated revision: no layer, and asking for one says so.
    assert read_layer_descriptors(before) == {}
    with pytest.raises(FileNotFoundError, match="no layer 'same_protein'"):
        read_layer(before, "same_protein")

    annotate_atlas(
        run / "atlas", annotators=["orf_features"], min_reads=1, cache_root=tmp_path / "c"
    )
    after = open_atlas(run / "atlas")
    names = set(read_layer_descriptors(after))
    assert "same_protein" in names and "protein_homology" not in names
    assert read_record(after)["layers"]["protein_homology"] == "not asked"
    with pytest.raises(FileNotFoundError, match="no layer 'protein_homology'"):
        read_layer(after, "protein_homology")
    # The earlier revision is unchanged by the later one.
    assert read_layer_descriptors(open_atlas(before.path)) == {}
