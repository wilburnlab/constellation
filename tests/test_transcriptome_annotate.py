"""The cluster-keyed annotators (docs/plans/transcriptome-atlas.md §7, PR2 P4):
``orf_features`` and ``read_vote``, and the table contract they share."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from constellation.annotation.schemas import HIT, NO_HIT, REFUSED  # noqa: E402
from constellation.sequencing.transcriptome.annotate.base import (  # noqa: E402
    ClusterFeatures,
    ClusterTableError,
    Descriptor,
    check_cluster_table,
    finish_table,
)
from constellation.sequencing.transcriptome.annotate.orf_features import (  # noqa: E402
    DESCRIPTORS as ORF_DESCRIPTORS,
)
from constellation.sequencing.transcriptome.annotate.orf_features import (  # noqa: E402
    REASON_BOUNDS,
    REASON_CODE,
    REASON_STRAND,
    compute_orf_features,
    orf_features,
)
from constellation.sequencing.transcriptome.annotate.read_vote import (  # noqa: E402
    ReadVoteRefused,
    compute_read_vote,
    gene_names,
    read_vote,
)

STOPS = {"TAA", "TAG", "TGA"}


# ── the table contract ─────────────────────────────────────────────────


_D = (Descriptor("x", "int32", "count", "a count", "test"),)


def _table(xs, states, reasons):
    return pa.table(
        {
            "cluster_id": pa.array(range(len(xs)), pa.int64()),
            "x": pa.array(xs, pa.int32()),
            "state": pa.array(states, pa.string()),
            "reason": pa.array(reasons, pa.string()),
        }
    )


def test_a_cluster_table_holds_values_only_on_hits_and_reasons_only_on_refusals():
    check_cluster_table(
        _table([1, None, None], [HIT, NO_HIT, REFUSED], [None, None, "why"]), _D
    )
    with pytest.raises(ClusterTableError, match="not a hit"):
        check_cluster_table(_table([1, 2], [HIT, NO_HIT], [None, None]), _D)
    with pytest.raises(ClusterTableError, match="reason"):
        check_cluster_table(_table([None], [REFUSED], [None]), _D)
    with pytest.raises(ClusterTableError, match="reason"):
        check_cluster_table(_table([1], [HIT], ["why"]), _D)
    with pytest.raises(ClusterTableError, match="states"):
        check_cluster_table(_table([None], ["failed"], ["x"]), _D)
    dup = _table([1, 1], [HIT, HIT], [None, None]).set_column(
        0, "cluster_id", pa.array([3, 3], pa.int64())
    )
    with pytest.raises(ClusterTableError, match="increasing"):
        check_cluster_table(dup, _D)


def test_finish_table_nulls_values_off_hits_and_sorts():
    t = finish_table(
        pa.array([5, 2], pa.int64()),
        {"x": pa.array([7, 9])},
        pa.array([NO_HIT, HIT]),
        pa.nulls(2, pa.string()),
        _D,
    )
    assert t.to_pylist() == [
        {"cluster_id": 2, "x": 9, "state": HIT, "reason": None},
        {"cluster_id": 5, "x": None, "state": NO_HIT, "reason": None},
    ]
    assert t.schema.field("x").type == pa.int32()
    ClusterFeatures("t", t, _D, {"name": "t"})


# ── orf_features ───────────────────────────────────────────────────────


def _oracle(seq: str, s: int, e: int) -> dict:
    """The features, by plain loops over one consensus."""
    seq = seq.upper()

    def stop_end_after(p):
        q = p + 3
        while q + 3 <= len(seq):
            if seq[q : q + 3] in STOPS:
                return q + 3
            q += 3
        return None

    bounded = any(seq[q : q + 3] in STOPS for q in range(s % 3, s - 2, 3))
    uatg = [p for p in range(0, s - 2) if seq[p : p + 3] == "ATG"]
    n_uorf = 0
    for p in uatg:
        end = stop_end_after(p)
        if end is not None and end <= s:
            n_uorf += 1
    stop = e - s >= 3 and seq[e - 3 : e] in STOPS
    m3 = seq[s - 3] if s >= 3 else None
    p4 = seq[s + 3] if s + 3 < len(seq) else None
    if m3 is None:
        kozak = "unknown"
    else:
        hits = (m3 in "AG") + (p4 == "G")
        kozak = ("weak", "adequate", "strong")[hits]
    return {
        "cds_length": e - s,
        "utr5_length": s,
        "utr3_length": len(seq) - e,
        "start_atg": seq[s : s + 3] == "ATG",
        "stop_codon": stop,
        "start_bounded": bounded,
        "completeness": {
            (True, True): "complete",
            (False, True): "5p_open",
            (True, False): "3p_open",
            (False, False): "open",
        }[(bounded, stop)],
        "n_uatg": len(uatg),
        "n_uorf": n_uorf,
        "n_overlapping_uorf": len(uatg) - n_uorf,
        "kozak_minus3": m3,
        "kozak_plus4": p4,
        "kozak": kozak,
    }


def _features(seqs, starts, ends, strands=None, tables=None):
    n = len(seqs)
    return compute_orf_features(
        list(range(n)),
        seqs,
        starts,
        ends,
        strands if strands is not None else ["+"] * n,
        tables if tables is not None else [1] * n,
    ).to_pylist()


def test_orf_features_agree_with_plain_loops_on_random_consensuses():
    from constellation.sequencing.transcriptome.cluster.denovo.orf import best_sense_orf

    rng = random.Random(7)
    seqs, starts, ends = [], [], []
    while len(seqs) < 400:
        seq = "".join(rng.choice("ACGT") for _ in range(rng.randrange(30, 600)))
        if rng.random() < 0.3:
            seq = seq.lower()
        call = best_sense_orf(seq.upper(), min_aa_length=5)
        if call is not None:
            _p, s, e = call
        else:  # a call this caller would not make: read as recorded all the same
            s = rng.randrange(0, len(seq) - 6)
            e = s + 3 * rng.randrange(2, (len(seq) - s) // 3 + 1)
        seqs.append(seq)
        starts.append(s)
        ends.append(e)
    got = _features(seqs, starts, ends)
    for row, seq, s, e in zip(got, seqs, starts, ends):
        assert row["state"] == HIT
        want = _oracle(seq, s, e)
        assert {k: row[k] for k in want} == want, (seq, s, e)


def test_a_hand_made_consensus_reads_as_designed():
    # The start codon at 27 (frame 0). In the 5′ UTR: a stop in frame 0
    # (TGA at 0); a uORF in frame 1 that ends before the start (ATG at 4,
    # TAG at 7); a uATG in frame 2 at 20 whose frame has no stop to the end
    # (overlapping); G at −3 (24) and G at +4 (30): Kozak strong.
    utr5 = "TGA" + "C" + "ATG" + "TAG" + "C" * 10 + "ATG" + "CGCC"
    assert len(utr5) == 27 and utr5[24] == "G"
    cds = "ATG" + "GCT" * 5 + "TAA"
    seq = utr5 + cds + "CCCAAA"
    s = len(utr5)
    e = s + len(cds)
    row = _features([seq], [s], [e])[0]
    assert row == {"cluster_id": 0, **_oracle(seq, s, e), "state": HIT, "reason": None}
    assert row["kozak"] == "strong" and row["completeness"] == "complete"
    assert row["n_uatg"] == 2 and row["n_uorf"] == 1 and row["n_overlapping_uorf"] == 1
    assert (row["cds_length"], row["utr5_length"], row["utr3_length"]) == (21, 27, 6)


def test_an_orf_from_the_first_base_is_open_at_5p_with_an_unknown_kozak():
    seq = "ATGGCTGCTTAACC"
    row = _features([seq], [0], [12])[0]
    assert row["completeness"] == "5p_open"
    assert row["kozak"] == "unknown" and row["kozak_minus3"] is None
    assert row["kozak_plus4"] == "G"


def test_no_call_is_no_hit_and_uninterpretable_calls_are_refused():
    seq = "CCATGGCTTAACC"
    rows = _features(
        [seq, seq, seq, seq, None, seq],
        [None, 2, 2, 2, None, 2],
        [None, 11, 11, 50, None, 2],
        strands=["+", "-", "+", "+", None, "+"],
        tables=[None, 1, 2, 1, None, 1],
    )
    assert [r["state"] for r in rows] == [
        NO_HIT,
        REFUSED,
        REFUSED,
        REFUSED,
        NO_HIT,
        NO_HIT,
    ]
    assert [r["reason"] for r in rows] == [
        None,
        REASON_STRAND,
        REASON_CODE,
        REASON_BOUNDS,
        None,
        None,
    ]
    for r in rows:
        assert all(r[d.name] is None for d in ORF_DESCRIPTORS)


def test_a_null_codon_table_is_the_standard_code():
    row = _features(["CCATGGCTTAACC"], [2], [11], tables=[None])[0]
    assert row["state"] == HIT and row["stop_codon"]


def test_an_empty_batch_gives_an_empty_table():
    t = compute_orf_features([], [], [], [], [], [])
    assert t.num_rows == 0
    assert t.column_names == [
        "cluster_id",
        *[d.name for d in ORF_DESCRIPTORS],
        "state",
        "reason",
    ]


# ── read_vote ──────────────────────────────────────────────────────────


def _members(rows):
    return pa.table(
        {
            "cluster_id": pa.array([r[0] for r in rows], pa.int64()),
            "read_id": pa.array([r[1] for r in rows], pa.string()),
            "window_start": pa.array([r[2] for r in rows], pa.int32()),
        }
    )


def _assignments(rows):
    return pa.table(
        {
            "read_id": pa.array([r[0] for r in rows], pa.string()),
            "gene_id": pa.array([r[1] for r in rows], pa.int64()),
        }
    )


GENES = pa.table(
    {
        "gene_id": pa.array([10, 20, 30], pa.int64()),
        "name": ["Aaa", "Bbb", "Ccc"],
        "biotype": ["protein_coding", "lncRNA", None],
    }
)


def test_the_vote_gives_the_leader_its_share_and_the_runner_up():
    members = _members(
        [
            (1, "a", None), (1, "b", None), (1, "c", None), (1, "d", None),
            (2, "e", None), (2, "f", None),
            (3, "g", None),
            # read h has two windows of unknown start: ambiguous.
            (4, "h", None), (4, "h", None), (4, "i", None),
        ]
    )  # fmt: skip
    assignments = _assignments(
        [("a", 10), ("b", 10), ("c", 20), ("e", 30), ("f", 20), ("h", 10), ("i", 30)]
    )
    table, report = compute_read_vote(
        members, assignments, genes=GENES, min_found_fraction=0
    )
    rows = {r["cluster_id"]: r for r in table.to_pylist()}
    one = rows[1]
    assert (
        one["n_members"],
        one["n_found"],
        one["n_unmatched"],
        one["n_ambiguous"],
    ) == (4, 3, 1, 0)
    assert (one["leading_gene_id"], one["leading_gene"], one["leading_count"]) == (
        10,
        "Aaa",
        2,
    )
    assert one["leading_share"] == pytest.approx(2 / 3)
    assert one["leading_gene_biotype"] == "protein_coding"
    assert (
        one["runner_up_gene_id"],
        one["runner_up_gene"],
        one["runner_up_count"],
    ) == (20, "Bbb", 1)
    assert one["n_genes"] == 2 and not one["leading_tied"]
    # A tie goes to the lower gene id, and says so.
    two = rows[2]
    assert (two["leading_gene_id"], two["runner_up_gene_id"], two["leading_tied"]) == (
        20,
        30,
        True,
    )
    assert two["leading_share"] == pytest.approx(0.5)
    # No read found: no_hit, and no values.
    three = rows[3]
    assert three["state"] == NO_HIT and three["n_members"] is None
    # h's two windows are ambiguous; i alone votes.
    four = rows[4]
    assert (four["n_members"], four["n_found"], four["n_ambiguous"]) == (3, 1, 2)
    assert four["leading_gene_id"] == 30 and four["runner_up_gene_id"] is None
    assert report["n_members"] == 10 and report["n_found"] == 6
    assert report["n_left_ambiguous"] == 2 and report["keyed_by"] == "read_id"


def test_windows_named_on_both_sides_are_joined_on_the_window():
    members = _members([(1, "a", 0), (1, "a", 400), (2, "b", 0)])
    assignments = pa.table(
        {
            "read_id": ["a", "a", "b"],
            "gene_id": pa.array([10, 20, 30], pa.int64()),
            "window_start": pa.array([0, 400, 5], pa.int32()),
        }
    )
    table, report = compute_read_vote(members, assignments, min_found_fraction=0)
    rows = {r["cluster_id"]: r for r in table.to_pylist()}
    assert rows[1]["n_found"] == 2 and rows[1]["n_genes"] == 2
    assert rows[2]["state"] == NO_HIT  # b's windows do not match
    assert report["keyed_by"] == "window" and report["n_by_window"] == 2


def test_a_vote_of_other_reads_is_refused_with_its_accounting():
    members = _members([(1, f"r{i}", None) for i in range(10)])
    assignments = _assignments([("r0", 10), ("x", 20)])
    with pytest.raises(ReadVoteRefused, match=r"10\.0%") as err:
        compute_read_vote(members, assignments)
    assert (
        err.value.report["n_found"] == 1 and err.value.report["found_fraction"] == 0.1
    )


def test_gene_names_come_from_gene_features():
    features = pa.table(
        {
            "feature_id": pa.array([1, 2, 3], pa.int64()),
            "type": ["gene", "mRNA", "gene"],
            "name": ["Xkr4", "XM_1", "Gm1"],
            "attributes_json": [
                json.dumps({"gene_biotype": "protein_coding"}),
                json.dumps({"gbkey": "mRNA"}),
                None,
            ],
        }
    )
    assert gene_names(features).to_pylist() == [
        {"gene_id": 1, "name": "Xkr4", "biotype": "protein_coding"},
        {"gene_id": 3, "name": "Gm1", "biotype": None},
    ]


# ── on a built atlas ───────────────────────────────────────────────────


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("annotate_atlas")
    _demux, run = atlas_run(base)
    samples = base / "demux_with_samples"
    (samples / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": [0, 1, 2], "sample_name": ["s0", "s1", "s2"]}),
        samples / "samples" / "samples.parquet",
    )
    build_atlas(run, demux_dir=samples, block_rows=16)
    return open_atlas(run / "atlas")


def test_orf_features_on_an_atlas_read_its_recorded_calls(atlas):
    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    out = orf_features(atlas, batch_rows=2)
    index = atlas.index
    assert (
        out.table.column("cluster_id").to_pylist()
        == index.column("cluster_id").to_pylist()
    )
    seqs = {
        r["cluster_id"]: r["consensus"]
        for r in atlas_sequences(
            atlas, index.column("cluster_id").to_pylist()
        ).to_pylist()
    }
    n_hit = 0
    for row, call in zip(out.table.to_pylist(), index.to_pylist()):
        if call["orf_end"] is None or call["orf_end"] <= (call["orf_start"] or 0):
            assert row["state"] == NO_HIT
            continue
        n_hit += 1
        want = _oracle(seqs[row["cluster_id"]], call["orf_start"], call["orf_end"])
        assert {k: row[k] for k in want} == want
        # The caller's calls: ATG, a stop, the earliest ATG of its stop.
        assert row["start_atg"] and row["stop_codon"]
    assert n_hit > 0 and out.report["states"][HIT] == n_hit
    some = index.column("cluster_id").to_pylist()[:2]
    assert orf_features(atlas, some).table.column("cluster_id").to_pylist() == some


def test_read_vote_on_an_atlas(atlas, tmp_path):
    from collections import Counter

    reads = atlas.store.reads.select(["cluster_id", "read_id"]).to_pylist()
    ids = sorted({r["cluster_id"] for r in reads})
    windows = Counter(r["read_id"] for r in reads)
    # The panel's concatemer: one read, a window in each of two clusters, of
    # unknown start (an old corpus). The align has one row for it: ambiguous.
    concat = [rid for rid, n in windows.items() if n > 1]
    assert concat, "the fixture's concatemer is what this test checks"
    # Each cluster's reads on its own gene; in the first, one read on
    # another gene and one not aligned at all.
    first = [
        r for r in reads if r["cluster_id"] == ids[0] and windows[r["read_id"]] == 1
    ]
    assert len(first) > 2
    other, missing = first[0]["read_id"], first[-1]["read_id"]
    rows = []
    for r in reads:
        if r["read_id"] == missing:
            continue
        gene = 999 if r["read_id"] == other else 100 + ids.index(r["cluster_id"])
        rows.append(
            {
                "alignment_id": len(rows),
                "read_id": r["read_id"],
                "gene_id": gene,
                "overlap_fraction": 1.0,
            }
        )
    # The align saw each read once.
    seen, unique_rows = set(), []
    for row in rows:
        if row["read_id"] not in seen:
            seen.add(row["read_id"])
            unique_rows.append(row)
    rows = unique_rows
    align = tmp_path / "align"
    (align / "gene_assignments").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows), align / "gene_assignments" / "part-00000.parquet"
    )
    (align / "manifest.json").write_text(
        json.dumps({"kind": "align", "demux_dir": "/elsewhere/demux"})
    )
    features = tmp_path / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "feature_id": pa.array(
                    [100 + i for i in range(len(ids))] + [999], pa.int64()
                ),
                "type": ["gene"] * (len(ids) + 1),
                "name": [f"G{i}" for i in range(len(ids))] + ["Other"],
                "attributes_json": [None] * (len(ids) + 1),
            }
        ),
        features,
    )
    with pytest.warns(UserWarning, match="demux directory"):
        out = read_vote(atlas, align, features=features)
    t = {r["cluster_id"]: r for r in out.table.to_pylist()}
    assert sorted(t) == ids
    for i, cid in enumerate(ids):
        assert t[cid]["state"] == HIT
        assert (
            t[cid]["leading_gene_id"] == 100 + i and t[cid]["leading_gene"] == f"G{i}"
        )
    assert t[ids[0]]["n_unmatched"] == 1 and t[ids[0]]["runner_up_gene"] == "Other"
    assert out.report["n_members"] == len(reads)
    assert out.report["n_ambiguous"] == sum(windows[c] for c in concat)
    assert out.report["n_found"] == len(reads) - 1 - out.report["n_ambiguous"]
    assert out.identity["inputs"]["gene_assignments"].endswith("gene_assignments")
    # A scope is honoured, and a cluster with no reads in it is not dropped silently.
    assert read_vote(atlas, align, cluster_ids=ids[:1]).table.num_rows == 1
    with pytest.raises(ValueError, match="no reads"):
        read_vote(atlas, align, cluster_ids=[ids[0], 10**15])
    with pytest.raises(FileNotFoundError, match="gene_assignments"):
        read_vote(atlas, tmp_path / "not_an_align")
