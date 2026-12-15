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


def test_an_upstream_atg_in_a_batch_without_stops_is_an_overlapping_uatg():
    # Codex, 2026-12-10: with no stop codon anywhere in the batch, an
    # upstream ATG indexed an empty array before where() could mask it.
    seq = "CATGCC" + "ATG" + "GCT" * 4
    assert not any(seq[i : i + 3] in STOPS for i in range(len(seq) - 2))
    row = _features([seq], [6], [len(seq)])[0]
    assert row == {
        "cluster_id": 0,
        **_oracle(seq, 6, len(seq)),
        "state": HIT,
        "reason": None,
    }
    assert row["n_uatg"] == 1 and row["n_overlapping_uorf"] == 1
    assert row["completeness"] == "open"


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


def _balanced(report):
    return (
        report["n_found"] + report["n_unmatched"] + report["n_ambiguous"]
        == report["n_members"]
    )


@pytest.mark.parametrize("windowed", [True, False])
def test_a_member_has_one_vote_however_many_assignments_name_its_gene(windowed):
    # Codex, 2026-12-09: a primary and a supplementary alignment of one read
    # window in one gene counted twice (n_found 2 of 1 member, ambiguous -1)
    # when windowed, and made the read ambiguous when not.
    ws = 0 if windowed else None
    members = _members([(1, "a", ws), (1, "b", ws)])
    assignments = pa.table(
        {
            "read_id": ["a", "a", "b"],
            "gene_id": pa.array([10, 10, 10], pa.int64()),
            "window_start": pa.array([ws, ws, ws], pa.int32()),
        }
    )
    table, report = compute_read_vote(members, assignments, min_found_fraction=0)
    row = table.to_pylist()[0]
    assert (row["n_members"], row["n_found"], row["n_ambiguous"]) == (2, 2, 0)
    assert row["leading_count"] == 2 and row["leading_share"] == pytest.approx(1.0)
    assert report["found_fraction"] == 1.0 and report["n_assignments_repeated"] == 1
    assert _balanced(report)


@pytest.mark.parametrize("windowed", [True, False])
def test_a_member_paired_with_two_genes_is_ambiguous_not_two_votes(windowed):
    ws = 0 if windowed else None
    members = _members([(1, "a", ws), (1, "b", ws)])
    assignments = pa.table(
        {
            "read_id": ["a", "a", "b"],
            "gene_id": pa.array([10, 20, 10], pa.int64()),
            "window_start": pa.array([ws, ws, ws], pa.int32()),
        }
    )
    table, report = compute_read_vote(members, assignments, min_found_fraction=0)
    row = table.to_pylist()[0]
    assert (row["n_members"], row["n_found"], row["n_ambiguous"]) == (2, 1, 1)
    assert row["leading_gene_id"] == 10 and row["n_genes"] == 1
    assert _balanced(report) and report["found_fraction"] == 0.5


def _align_with_supplementary(tmp_path, *, with_alignments=True):
    """An align as ``transcriptome align`` writes it: read ``a``'s primary
    alignment in gene 10, a supplementary one in gene 20 (one window)."""
    align = tmp_path / "align"
    (align / "gene_assignments").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "alignment_id": pa.array([1, 2, 3], pa.int64()),
                "read_id": ["a", "a", "b"],
                "gene_id": pa.array([10, 20, 10], pa.int64()),
                "overlap_fraction": pa.array([1.0, 1.0, 1.0], pa.float32()),
                "window_start": pa.array([0, 0, 0], pa.int32()),
            }
        ),
        align / "gene_assignments" / "part-00000.parquet",
    )
    if with_alignments:
        (align / "alignments").mkdir()
        pq.write_table(
            pa.table(
                {
                    "alignment_id": pa.array([1, 2, 3], pa.int64()),
                    "is_secondary": [False, False, False],
                    "is_supplementary": [False, True, False],
                }
            ),
            align / "alignments" / "part-00000.parquet",
        )
    return align


def test_only_primary_alignments_vote(tmp_path):
    from constellation.sequencing.transcriptome.annotate.read_vote import (
        primary_assignments,
    )

    align = _align_with_supplementary(tmp_path)
    assignments = pq.read_table(align / "gene_assignments")
    kept, primary = primary_assignments(assignments, align / "alignments")
    assert primary["n_dropped"] == 1 and primary["filtered_by"]
    assert "alignment_id" not in kept.column_names
    members = _members([(1, "a", 0), (1, "b", 0)])
    table, report = compute_read_vote(members, kept, min_found_fraction=0)
    row = table.to_pylist()[0]
    assert (row["n_found"], row["n_ambiguous"], row["n_genes"]) == (2, 0, 1)
    assert row["leading_gene_id"] == 10 and _balanced(report)


def test_an_align_without_alignments_cannot_filter_and_says_so(tmp_path):
    from constellation.sequencing.transcriptome.annotate.read_vote import (
        primary_assignments,
    )

    align = _align_with_supplementary(tmp_path, with_alignments=False)
    assignments = pq.read_table(align / "gene_assignments")
    kept, primary = primary_assignments(assignments, align / "alignments")
    assert primary["filtered_by"] is None and "alignments/" in primary["reason"]
    # Unfiltered, the read with genes 10 and 20 is ambiguous: no second vote.
    members = _members([(1, "a", 0), (1, "b", 0)])
    table, report = compute_read_vote(members, kept, min_found_fraction=0)
    row = table.to_pylist()[0]
    assert (row["n_found"], row["n_ambiguous"]) == (1, 1) and _balanced(report)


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


def _samples(base: Path) -> Path:
    samples = base / "demux_with_samples"
    (samples / "samples").mkdir(parents=True)
    pq.write_table(
        pa.table({"sample_id": [0, 1, 2], "sample_name": ["s0", "s1", "s2"]}),
        samples / "samples" / "samples.parquet",
    )
    return samples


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
    build_atlas(run, demux_dir=_samples(base), block_rows=16)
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


# ── layers ─────────────────────────────────────────────────────────────


def test_relation_layers_are_the_atlas_cluster_edges(atlas):
    from constellation.sequencing.transcriptome.annotate.layers import (
        LAYER_COLUMNS,
        relation_layers,
    )

    edges = pq.read_table(atlas.path / "tables" / "cluster_edges.parquet").to_pylist()
    layers = {layer.descriptor.name: layer for layer in relation_layers(atlas)}
    for name, directed in (("equivalent", False), ("contained", True)):
        t = layers[name].table
        assert t.column_names[:6] == LAYER_COLUMNS.names
        want = sorted(
            (e["src_cluster_id"], e["dst_cluster_id"], e["identity"], e["n_edits"])
            for e in edges
            if e["relation"] == name
        )
        got = sorted(
            (r["src_cluster_id"], r["dst_cluster_id"], r["weight"], r["n_edits"])
            for r in t.to_pylist()
        )
        assert got == want
        assert all(
            r["directed"] is directed and r["inferred"] is False for r in t.to_pylist()
        )


def _vote_of(rows):
    """A read-vote ClusterFeatures from ``(cluster, gene, share)``; gene None: no_hit."""
    from constellation.sequencing.transcriptome.annotate.read_vote import (
        DESCRIPTORS as VOTE,
    )

    n = len(rows)
    values = {d.name: pa.nulls(n, pa.type_for_alias(d.dtype)) for d in VOTE}
    values["leading_gene_id"] = pa.array([g for _, g, _ in rows], pa.int64())
    values["leading_gene"] = pa.array(
        [None if g is None else f"g{g}" for _, g, _ in rows]
    )
    values["leading_share"] = pa.array([s for _, _, s in rows], pa.float32())
    state = pa.array([NO_HIT if g is None else HIT for _, g, _ in rows])
    t = finish_table(
        pa.array([c for c, _, _ in rows], pa.int64()),
        values,
        state,
        pa.nulls(n, pa.string()),
        VOTE,
    )
    return ClusterFeatures("read_vote", t, VOTE, {"name": "read_vote"})


def test_same_gene_is_a_star_on_each_genes_deepest_cluster():
    from constellation.sequencing.transcriptome.annotate.layers import same_gene_layer

    vote = _vote_of(
        [
            (1, 7, 1.0),
            (2, 7, 0.9),
            (3, 7, 0.8),
            (4, 8, 1.0),
            (5, None, None),
            (6, 9, 1.0),
            (9, 9, 0.5),
        ]
    )
    depth = pa.table(
        {"cluster_id": [1, 2, 3, 4, 5, 6, 9], "n_reads": [5, 40, 40, 3, 9, 2, 2]}
    )
    layer = same_gene_layer(vote, depth)
    got = [
        (r["src_cluster_id"], r["dst_cluster_id"], r["gene_id"], r["weight"])
        for r in layer.table.to_pylist()
    ]
    # Gene 7: 2 and 3 tie at 40 reads, the lower id leads. Gene 9: a tie at 2, 6 leads.
    # Gene 8 has one cluster and no edge; 5 has no gene.
    assert sorted(got) == sorted(
        [(1, 2, 7, 1.0), (3, 2, 7, pytest.approx(0.8)), (9, 6, 9, 0.5)]
    )
    assert layer.report == {"edges": 3, "genes": 3, "genes_with_several_clusters": 2}


def _shared_oracle(atlas):
    """``{(src, dst): (reads, templates, split)}`` and counts, by plain loops."""
    nodes = pq.read_table(atlas.path / "tables" / "nodes.parquet").to_pylist()
    clusters_of: dict[int, set] = {}
    for n in nodes:
        if n["cluster_id"] is not None:
            clusters_of.setdefault(n["parent_template_id"], set()).add(n["cluster_id"])
    edges: dict = {}
    counts = {"no_rival": 0, "unresolved": 0, "own_cluster": 0}
    for r in atlas.store.reads.select(
        ["cluster_id", "runner_up_template_id"]
    ).to_pylist():
        t = r["runner_up_template_id"]
        if t is None:
            counts["no_rival"] += 1
            continue
        if t not in clusters_of:
            counts["unresolved"] += 1
            continue
        dsts = clusters_of[t] - {r["cluster_id"]}
        if not dsts:
            counts["own_cluster"] += 1
        for d in dsts:
            reads, tmpls, split = edges.get((r["cluster_id"], d), (0, set(), False))
            edges[(r["cluster_id"], d)] = (
                reads + 1,
                tmpls | {t},
                split or len(clusters_of[t]) > 1,
            )
    return {k: (v[0], len(v[1]), v[2]) for k, v in edges.items()}, counts


@pytest.fixture(scope="module")
def atlas2(tmp_path_factory):
    """The panel over two rounds: round 2 measures every read's runner-up
    (round 1's lazy walk does not)."""
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.atlas.read import open_atlas
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    base = tmp_path_factory.mktemp("annotate_atlas2")
    _demux, run = atlas_run(base, rounds=2)
    build_atlas(run, demux_dir=_samples(base), block_rows=16)
    return open_atlas(run / "atlas")


def test_the_one_round_fixture_measured_no_runner_up(atlas):
    from constellation.sequencing.transcriptome.annotate.layers import (
        shared_reads_layer,
    )

    assert atlas.manifest.estep.get("runner_up_measured") is False
    layer = shared_reads_layer(atlas)
    assert layer.table.num_rows == 0
    assert layer.report["unknown"] == atlas.store.reads.num_rows


def test_shared_reads_project_runner_ups_through_the_nodes(atlas2):
    from constellation.sequencing.transcriptome.annotate.layers import (
        shared_reads_layer,
    )

    atlas = atlas2
    assert atlas.manifest.estep.get("runner_up_measured") is True
    layer = shared_reads_layer(atlas)
    want, counts = _shared_oracle(atlas)
    got = {
        (r["src_cluster_id"], r["dst_cluster_id"]): (
            int(r["weight"]),
            r["n_templates"],
            r["split"],
        )
        for r in layer.table.to_pylist()
    }
    assert got == want and got, "the fixture's reads have rivals in other clusters"
    for k, v in counts.items():
        assert layer.report[k] == v
    assert all(r["directed"] and r["inferred"] for r in layer.table.to_pylist())


def test_runner_ups_a_round_did_not_measure_are_unknown(atlas2, monkeypatch):
    import dataclasses

    from constellation.sequencing.transcriptome.annotate.layers import (
        shared_reads_layer,
    )

    atlas = atlas2

    unmeasured = dataclasses.replace(
        atlas.manifest, estep={**atlas.manifest.estep, "runner_up_measured": False}
    )
    monkeypatch.setattr(atlas, "manifest", unmeasured)
    layer = shared_reads_layer(atlas)
    assert layer.table.num_rows == 0
    assert (
        layer.report["unknown"] == atlas.store.reads.num_rows
        and layer.report["no_rival"] == 0
    )


# ── the feature table ──────────────────────────────────────────────────


class Motif:
    """A sequence-keyed annotator in all three shapes: the count of K
    (scalars), each run of KK (regions), and a 'hit' to target T<n> where n
    is the protein's length mod 3, with made-up coverages (hits)."""

    name = "motif"
    ADAPTER_VERSION = 1

    def __init__(self):
        from constellation.annotation.base import Capabilities, FeatureSet

        self.capabilities = Capabilities(
            feature_sets=(
                FeatureSet("motif.k", "scalars", ("n_k",)),
                FeatureSet("motif.kk", "regions", ("kk",)),
                FeatureSet("motif.db", "hits", ("toy@1",)),
            ),
            batch_size=50,
        )

    def identity(self):
        return {"name": self.name, "adapter_version": self.ADAPTER_VERSION}

    def check(self, batch):
        from constellation.annotation.base import Refusals

        return Refusals.none(len(batch))

    def run(self, batch, work_dir):
        import re

        from constellation.annotation.base import BatchResult, statuses

        seqs = batch.sequences
        rows = batch.proteins
        cid = rows.column("content_id").to_pylist()
        dig = rows.column("seq_digest").to_pylist()
        scal, reg, hit = [], [], []
        for i, s in enumerate(seqs):
            key = {"content_id": cid[i], "seq_digest": dig[i]}
            scal.append(
                {
                    **key,
                    "feature_set": "motif.k",
                    "feature": "n_k",
                    "value": float(s.count("K")),
                    "text": None,
                }
            )
            for m in re.finditer("K{2,}", s):
                reg.append(
                    {
                        **key,
                        "feature_set": "motif.kk",
                        "feature": "kk",
                        "start": m.start(),
                        "end": m.end(),
                        "score": None,
                        "label": None,
                    }
                )
            hit.append(
                {
                    **key,
                    "feature_set": "motif.db",
                    "database": "toy@1",
                    "target": f"T{len(s) % 3}",
                    "rank": 0,
                    "identity": 0.9,
                    "aln_length": len(s),
                    "q_start": 0,
                    "q_end": len(s),
                    "q_len": len(s),
                    "t_start": 0,
                    "t_end": len(s),
                    "t_len": len(s),
                    "q_cov": 1.0,
                    "t_cov": 0.5 if len(s) % 2 else 1.0,
                    "evalue": 1e-9,
                    "bits": 99.0,
                    "description": "toy",
                }
            )
        from constellation.annotation.schemas import RESULT_SCHEMAS

        has_kk = [("KK" in s) for s in seqs]
        status = pa.concat_tables(
            [
                statuses(batch, "motif.k", [HIT] * len(seqs)),
                statuses(batch, "motif.kk", [HIT if h else NO_HIT for h in has_kk]),
                statuses(batch, "motif.db", [HIT] * len(seqs)),
            ]
        )
        results = {
            "scalars": pa.Table.from_pylist(scal, schema=RESULT_SCHEMAS["scalars"]),
            "regions": pa.Table.from_pylist(reg, schema=RESULT_SCHEMAS["regions"]),
            "hits": pa.Table.from_pylist(hit, schema=RESULT_SCHEMAS["hits"]),
        }
        return BatchResult(status, results)


def test_a_compaction_during_the_export_leaves_no_hit_without_values(
    atlas, tmp_path, monkeypatch
):
    # Codex, 2026-12-09: the exporter read states, then rows; a compaction
    # between the two removed the batches the states named, and the table
    # published hit states with null values.
    import threading
    import time

    import pyarrow.compute as pc

    from constellation.annotation import store as store_mod
    from constellation.annotation.run import annotate
    from constellation.annotation.store import Store
    from constellation.sequencing.transcriptome.annotate.features import (
        CacheSet,
        build_feature_table,
    )
    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    ids = atlas.index.column("cluster_id").to_pylist()
    proteins = [
        p for p in atlas_sequences(atlas, ids).column("protein").to_pylist() if p
    ]
    motif = Motif()
    cache = tmp_path / "cache"
    annotate(proteins, [motif], cache_root=cache, batch_size=2)
    store = Store(cache, motif.identity())
    assert len(store.batch_ids()) > 1
    real = store_mod.Store._dataset
    started = []

    def read_then_compact(self, ids_, filename, schema):
        out = real(self, ids_, filename, schema)
        if filename == store_mod.STATUS_FILE and not started:
            started.append(
                threading.Thread(target=Store(cache, motif.identity()).compact)
            )
            started[0].start()
            time.sleep(0.5)
        return out

    monkeypatch.setattr(store_mod.Store, "_dataset", read_then_compact)
    ft = build_feature_table(
        atlas,
        min_reads=1,
        cache_sets=[
            CacheSet.of(store, fs, "toy") for fs in motif.capabilities.feature_sets
        ],
    )
    monkeypatch.setattr(store_mod.Store, "_dataset", real)
    started[0].join(10)
    t = ft.table
    hit = pc.equal(t.column("motif.k__state"), "hit")
    assert pc.sum(hit).as_py() > 0
    assert t.column("motif.k__n_k").filter(hit).null_count == 0
    assert (
        t.column("motif.db__target")
        .filter(pc.equal(t.column("motif.db__state"), "hit"))
        .null_count
        == 0
    )


def test_the_feature_table_projects_the_cache_onto_every_cluster(atlas, tmp_path):
    import re

    from constellation.annotation.run import annotate
    from constellation.annotation.store import Store
    from constellation.sequencing.transcriptome.annotate.features import (
        CacheSet,
        build_feature_table,
    )
    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    index = atlas.index
    ids = index.column("cluster_id").to_pylist()
    n_reads = dict(zip(ids, index.column("n_reads").to_pylist()))
    min_reads = sorted(n_reads.values())[len(ids) // 2]  # about half in scope
    proteins = {
        r["cluster_id"]: r["protein"] for r in atlas_sequences(atlas, ids).to_pylist()
    }
    in_scope = [c for c in ids if n_reads[c] >= min_reads]
    with_protein = [c for c in in_scope if proteins[c]]
    assert with_protein and len(in_scope) < len(ids)
    motif = Motif()
    # Leave one protein out of the cache: it must read as failed.
    left_out = with_protein[-1]
    cached = [proteins[c] for c in with_protein if proteins[c] != proteins[left_out]]
    annotate(cached, [motif], cache_root=tmp_path / "cache")
    store = Store(tmp_path / "cache", motif.identity())
    orf = orf_features(atlas, in_scope)
    ft = build_feature_table(
        atlas,
        min_reads=min_reads,
        cluster_sets=[orf],
        cache_sets=[
            CacheSet.of(store, fs, "toy") for fs in motif.capabilities.feature_sets
        ],
    )
    t = ft.table
    assert t.column("cluster_id").to_pylist() == ids
    for name in ("orf", "motif.k", "motif.kk", "motif.db"):
        assert (
            f"{name}__state" in t.column_names and f"{name}__reason" in t.column_names
        )
    rows = t.to_pylist()
    for r in rows:
        c = r["cluster_id"]
        p = proteins[c]
        if n_reads[c] < min_reads:
            assert (
                r["motif.k__state"] == "not_in_scope"
                and r["motif.k__reason"] == "below_min_reads"
            )
            assert r["orf__state"] == "not_in_scope" and r["orf__cds_length"] is None
            continue
        if not p:
            assert r["motif.k__reason"] == "no_protein"
            continue
        if p == proteins[left_out]:
            assert (
                r["motif.db__state"] == "failed"
                and r["motif.db__reason"] == "not in the cache"
            )
            continue
        assert r["motif.k__state"] == HIT and r["motif.k__n_k"] == p.count("K")
        runs = [m.end() - m.start() for m in re.finditer("K{2,}", p)]
        if runs:
            assert r["motif.kk__state"] == HIT
            assert (
                r["motif.kk__kk_n"],
                r["motif.kk__kk_residues"],
                r["motif.kk__kk_longest"],
            ) == (len(runs), sum(runs), max(runs))
        else:
            assert r["motif.kk__state"] == NO_HIT and r["motif.kk__kk_n"] is None
        assert r["motif.db__target"] == f"T{len(p) % 3}" and r["motif.db__n_hits"] == 1
        assert r["motif.db__completeness"] == (
            "fragment" if len(p) % 2 else "full_length"
        )
    cols = {d["column"]: d for d in ft.descriptors}
    assert cols["motif.db__completeness"]["levels"] == [
        "full_length",
        "fragment",
        "extended",
        "partial",
    ]
    assert cols["orf__cds_length"]["feature_set"] == "orf"
    assert ft.report["sets"]["motif.k"]["not_in_scope"] == sum(
        1 for c in ids if n_reads[c] < min_reads or not proteins[c]
    )


def test_a_cluster_set_that_misses_clusters_in_scope_is_refused(atlas):
    from constellation.sequencing.transcriptome.annotate.features import (
        build_feature_table,
    )

    ids = atlas.index.column("cluster_id").to_pylist()
    with pytest.raises(ValueError, match="not computed"):
        build_feature_table(
            atlas, min_reads=1, cluster_sets=[orf_features(atlas, ids[:1])]
        )


# ── the export and the verb ────────────────────────────────────────────


def _fake_align(atlas, root: Path) -> Path:
    reads = atlas.store.reads.select(["cluster_id", "read_id"]).to_pylist()
    ids = sorted({r["cluster_id"] for r in reads})
    seen, rows = set(), []
    for r in reads:
        if r["read_id"] in seen:
            continue
        seen.add(r["read_id"])
        rows.append(
            {
                "alignment_id": len(rows),
                "read_id": r["read_id"],
                "gene_id": 100 + ids.index(r["cluster_id"]) // 2,
                "overlap_fraction": 1.0,
            }
        )
    align = root / "align"
    (align / "gene_assignments").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(rows), align / "gene_assignments" / "part-00000.parquet"
    )
    (align / "manifest.json").write_text(
        json.dumps({"kind": "align", "demux_dir": None})
    )
    return align


def test_annotate_publishes_a_revision_with_the_annotation_stage(atlas, tmp_path):
    import shutil

    from constellation.core import revisions as R
    from constellation.sequencing.transcriptome.annotate.export import (
        read_feature_descriptors,
        read_features,
        read_layer,
        read_layer_descriptors,
        read_record,
    )
    from constellation.sequencing.transcriptome.annotate.workflow import annotate_atlas
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    # A copy of the fixture atlas, so other tests keep theirs.
    src = Path(atlas.atlas_dir)
    copy = tmp_path / "atlas"
    shutil.copytree(src, copy, symlinks=True)
    before = open_atlas(copy)
    align = _fake_align(before, tmp_path)
    result = annotate_atlas(
        copy,
        annotators=["orf_features", "read_vote"],
        align_dir=align,
        min_reads=1,
        cache_root=tmp_path / "cache",
    )
    after = open_atlas(copy)
    assert after.revision == result.revision != before.revision
    assert "annotation" in after.manifest.contents
    # Every stage the revision had is carried, under the same key.
    for name, key in before.manifest.stages.items():
        assert after.manifest.stages[name] == key
    record = R.stage_record(after.path, "annotation")
    assert record["depends"] == {
        s: before.manifest.stages[s] for s in ("tables", "support")
    }
    ft = read_features(after)
    assert ft.num_rows == after.index.num_rows
    assert {"orf__state", "read_vote__state", "read_vote__leading_gene_id"} <= set(
        ft.column_names
    )
    assert set(read_layer_descriptors(after)) == {
        "equivalent",
        "contained",
        "same_gene",
        "shared_reads",
        "same_protein",
    }
    same = read_layer(after, "same_gene")
    assert same.num_rows > 0  # two clusters per fake gene
    assert read_record(after)["annotators"] == ["orf_features", "read_vote"]
    assert any(
        d["column"] == "orf__kozak"
        for d in read_feature_descriptors(after)["descriptors"]
    )
    # Annotating again replaces the stage; nothing else moves.
    again = annotate_atlas(
        copy, annotators=["orf_features"], min_reads=1, cache_root=tmp_path / "cache"
    )
    latest = open_atlas(copy)
    assert latest.revision == again.revision
    assert "read_vote__state" not in read_features(latest).column_names
    for name in before.manifest.stages:
        assert latest.manifest.stages[name] == before.manifest.stages[name]


def test_the_verb_annotates_and_maps_errors_to_messages(atlas, tmp_path, capsys):
    import shutil

    from constellation.cli.__main__ import main

    copy = tmp_path / "atlas"
    shutil.copytree(Path(atlas.atlas_dir), copy, symlinks=True)
    code = main(
        [
            "transcriptome", "annotate", "--atlas", str(copy), "--annotators", "orf_features",
            "--min-reads", "1", "--cache-dir", str(tmp_path / "cache"),
        ]
    )  # fmt: skip
    out = capsys.readouterr()
    assert code == 0, out.err
    assert "annotated: revision" in out.out and "orf:" in out.out
    assert (
        main(
            [
                "transcriptome",
                "annotate",
                "--atlas",
                str(copy),
                "--annotators",
                "read_vote",
            ]
        )
        == 1
    )
    assert "needs --align-dir" in capsys.readouterr().err
    assert (
        main(
            ["transcriptome", "annotate", "--atlas", str(copy), "--annotators", "nope"]
        )
        == 1
    )
    assert "unknown annotator" in capsys.readouterr().err


def test_a_reference_directory_is_labelled_by_the_handle_its_meta_records(
    tmp_path, monkeypatch
):
    """A copy of an install under another name is still that install: its
    label (in hit rows and the homology cache identity) is the recorded
    handle, so --reference-dir and --reference reuse one cache."""
    from constellation.annotation.homology import proteome_target
    from constellation.sequencing.transcriptome.annotate.workflow import (
        reference_from_dir,
    )

    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "dbs"))
    install = tmp_path / "copied" / "refseq-GCF_1"
    install.mkdir(parents=True)
    (install / "protein.faa").write_text(">p1\nMKV\n")
    (install / "meta.toml").write_text(
        'schema_version = 2\nhandle = "mus_musculus@refseq-GCF_1"\n'
        'organism = "mus_musculus"\n'
    )
    by_dir = reference_from_dir(install)
    assert by_dir.label == "mus_musculus@refseq-GCF_1"
    assert reference_from_dir(install, label="given").label == "given"
    by_handle = proteome_target(install / "protein.faa", "mus_musculus@refseq-GCF_1")
    assert proteome_target(by_dir.protein_fasta, by_dir.label).identity == (
        by_handle.identity
    )
    bare = tmp_path / "bare"
    bare.mkdir()
    assert reference_from_dir(bare).label == "bare"
    (bare / "meta.toml").write_text("schema_version = 99\n")
    assert reference_from_dir(bare).label == "bare"


def test_an_empty_selection_publishes_every_set_out_of_scope(atlas, tmp_path, capsys):
    # Codex, 2026-12-09: --min-reads above every cluster's depth raised
    # ClusterTableError (pc.all of nothing is null) and then formatted an
    # undefined found fraction as a percentage.
    import shutil

    from constellation.cli.__main__ import main
    from constellation.sequencing.transcriptome.annotate.export import read_features
    from constellation.sequencing.transcriptome.atlas.read import open_atlas

    copy = tmp_path / "atlas"
    shutil.copytree(Path(atlas.atlas_dir), copy, symlinks=True)
    before = open_atlas(copy)
    deepest = max(before.index.column("n_reads").to_pylist())
    align = _fake_align(before, tmp_path)
    code = main(
        [
            "transcriptome", "annotate", "--atlas", str(copy),
            "--annotators", "orf_features,read_vote", "--align-dir", str(align),
            "--min-reads", str(deepest + 1), "--cache-dir", str(tmp_path / "cache"),
        ]
    )  # fmt: skip
    out = capsys.readouterr()
    assert code == 0, out.err
    after = open_atlas(copy)
    assert after.revision != before.revision
    ft = read_features(after)
    assert ft.num_rows == after.index.num_rows
    for name in ("orf", "read_vote"):
        assert set(ft.column(f"{name}__state").to_pylist()) == {"not_in_scope"}
    assert "read_vote__leading_gene_id" in ft.column_names


def test_the_feature_table_schema_depends_on_the_request_alone(atlas, tmp_path):
    # Codex, 2026-12-09: columns were discovered from whatever the shared
    # cache held, so an unrelated protein cached by another run added one,
    # and an empty or all-refused scope lost the set's own columns.
    from constellation.annotation.run import annotate
    from constellation.annotation.store import Store
    from constellation.sequencing.transcriptome.annotate.features import (
        CacheSet,
        build_feature_table,
    )
    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    ids = atlas.index.column("cluster_id").to_pylist()
    proteins = [
        p for p in atlas_sequences(atlas, ids).column("protein").to_pylist() if p
    ]
    deepest = max(atlas.index.column("n_reads").to_pylist())

    class Wider(Motif):
        """Motif, writing one more scalar for proteins it alone sees."""

        def __init__(self):
            super().__init__()
            from constellation.annotation.base import Capabilities, FeatureSet

            self.capabilities = Capabilities(
                feature_sets=(
                    FeatureSet("motif.k", "scalars", ("n_k", "rare")),
                    FeatureSet("motif.kk", "regions", ("kk",)),
                    FeatureSet("motif.db", "hits", ("toy@1",)),
                )
            )

        def run(self, batch, work_dir):
            res = super().run(batch, work_dir)
            from constellation.annotation.base import BatchResult

            scal = res.results["scalars"]
            unrelated = [i for i, s in enumerate(batch.sequences) if s == "MWWKKWW"]
            if unrelated:
                extra = scal.slice(unrelated[0], 1)
                extra = extra.set_column(
                    extra.column_names.index("feature"), "feature", pa.array(["rare"])
                ).cast(scal.schema)
                scal = pa.concat_tables([scal, extra])
            return BatchResult(res.status, {**res.results, "scalars": scal})

    def table(cache, min_reads):
        motif = Wider()
        store = Store(cache, motif.identity())
        return build_feature_table(
            atlas,
            min_reads=min_reads,
            cache_sets=[
                CacheSet.of(store, fs, "toy") for fs in motif.capabilities.feature_sets
            ],
        ).table

    cold, warm = tmp_path / "cold", tmp_path / "warm"
    annotate(proteins, [Wider()], cache_root=cold)
    rep = annotate(proteins + ["MWWKKWW"], [Wider()], cache_root=warm)
    assert not rep["motif"].failed_batches
    assert table(cold, 1).schema == table(warm, 1).schema
    assert table(cold, 1).equals(table(warm, 1))
    # Nothing in scope, and a cold cache: the declared columns, typed, null.
    empty = table(tmp_path / "nothing", deepest + 1)
    assert empty.schema == table(warm, 1).schema
    assert {"motif.k__rare", "motif.kk__kk_n", "motif.db__target"} <= set(
        empty.column_names
    )


def test_read_vote_refuses_features_of_another_reference(tmp_path):
    """Gene ids are local to a reference: an align counted against one
    install, named from another's features, attaches unrelated names (review
    of PR #123, again of PR3.0, 2026-12-10). The same install, by directory
    or recorded handle, is accepted; an align recording none is refused."""
    from constellation.sequencing.transcriptome.annotate.workflow import (
        AnnotateError,
        Reference,
        annotate_atlas,
        check_vote_reference,
        reference_from_dir,
    )

    def install(name: str, handle: str) -> Reference:
        d = tmp_path / name
        (d / "annotation").mkdir(parents=True)
        (d / "annotation" / "features.parquet").write_bytes(b"")
        (d / "meta.toml").write_text(f'schema_version = 2\nhandle = "{handle}"\n')
        return reference_from_dir(d)

    a = install("a", "mus_musculus@ensembl-110")
    b = install("b", "mus_musculus@ensembl-111")

    def align(name: str, **recorded) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"kind": "align", **recorded}))
        return d

    by_handle = align("al1", reference_handle=a.label, reference_path="/gone/a")
    by_path = align("al2", reference_handle=None, reference_path=str(a.directory))
    silent = align("al3", demux_dir=None)

    check_vote_reference(a, by_handle)
    check_vote_reference(a, by_path)
    copy = install("copy_of_a", a.label)  # a copy keeps its meta.toml
    check_vote_reference(copy, by_handle)
    with pytest.raises(AnnotateError, match="aligned against mus_musculus@ensembl-110"):
        check_vote_reference(b, by_handle)
    with pytest.raises(AnnotateError, match="--reference-dir"):
        check_vote_reference(b, by_path)
    with pytest.raises(AnnotateError, match="does not record the reference"):
        check_vote_reference(a, silent)
    # The workflow checks before it opens anything.
    with pytest.raises(AnnotateError, match="aligned against"):
        annotate_atlas(
            tmp_path / "no_atlas_needed",
            annotators=["read_vote"],
            align_dir=by_handle,
            reference=b,
            cache_root=tmp_path / "cache",
        )
    # A reference with no gene features names nothing, and is not checked.
    proteome_only = Reference("other@x", tmp_path / "b", None, None)
    with pytest.raises(Exception) as caught:
        annotate_atlas(
            tmp_path / "no_atlas_needed",
            annotators=["read_vote"],
            align_dir=by_handle,
            reference=proteome_only,
            cache_root=tmp_path / "cache",
        )
    assert "aligned against" not in str(caught.value)
