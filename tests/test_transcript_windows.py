"""Transcript-window identity (docs/plans/transcriptome-atlas.md, C1).

A read whose demux record has several windows has several corpus rows and
several alignments under one ``read_id``; ``(read_id, window_start)`` names
each. The case that matters: a concatemer whose two windows belong to
different clusters and different genes. Joined on ``read_id`` it gives four
rows and both clusters both labels; joined on the window it gives one label
per window.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from constellation.sequencing.schemas.reads import READ_TABLE
from constellation.sequencing.schemas.transcriptome import READ_DEMUX_TABLE
from constellation.sequencing.transcriptome.windows import (
    KEYED_BY_READ_ID,
    KEYED_BY_WINDOW,
    has_window_key,
    join_on_windows,
)

_TOOLS = bool(shutil.which("minimap2") and shutil.which("samtools"))


def _members() -> pa.Table:
    # r1 is a concatemer: window 0 in cluster A, window 330 in cluster B.
    return pa.table(
        {
            "read_id": ["r1", "r1", "r2"],
            "window_start": pa.array([0, 330, 5], pa.int32()),
            "cluster_id": [10, 20, 10],
        }
    )


def _genes() -> pa.Table:
    return pa.table(
        {
            "read_id": ["r1", "r1", "r2"],
            "window_start": pa.array([0, 330, 5], pa.int32()),
            "gene_id": [100, 200, 100],
        }
    )


def test_a_read_id_join_crosses_the_windows_of_a_concatemer():
    # What a join on read_id alone does (the defect C1 exists for).
    crossed = _members().drop_columns(["window_start"]).join(
        _genes().drop_columns(["window_start"]), keys="read_id"
    )
    r1 = crossed.filter(pc.equal(crossed.column("read_id"), "r1"))
    assert r1.num_rows == 4


def test_a_window_join_gives_one_label_per_window():
    got = join_on_windows(_members(), _genes())
    assert got.keyed_by == KEYED_BY_WINDOW
    assert (got.n_left_ambiguous, got.n_right_ambiguous) == (0, 0)
    pairs = sorted(
        zip(got.table.column("cluster_id").to_pylist(), got.table.column("gene_id").to_pylist())
    )
    assert pairs == [(10, 100), (10, 100), (20, 200)]


def test_legacy_tables_join_only_unambiguous_reads_and_count_the_rest():
    legacy_members = _members().drop_columns(["window_start"])
    legacy_genes = _genes().drop_columns(["window_start"])
    got = join_on_windows(legacy_members, legacy_genes)
    assert got.keyed_by == KEYED_BY_READ_ID
    assert got.table.column("read_id").to_pylist() == ["r2"]
    assert (got.n_left_ambiguous, got.n_right_ambiguous) == (2, 2)

    # A left outer join drops the ambiguous rows too: a read whose windows
    # cannot be told apart is not a read without a gene.
    outer = join_on_windows(legacy_members, legacy_genes, join_type="left outer")
    assert sorted(outer.table.column("read_id").to_pylist()) == ["r2"]
    assert outer.n_left_ambiguous == 2


def test_a_column_on_one_side_only_falls_back_to_read_id():
    got = join_on_windows(_members(), _genes().drop_columns(["window_start"]))
    assert got.keyed_by == KEYED_BY_READ_ID
    assert got.table.column("read_id").to_pylist() == ["r2"]
    # The left side's window_start survives.
    assert got.table.column("window_start").to_pylist() == [5]


def test_a_null_elsewhere_never_matches_two_known_different_starts():
    # Codex, 2026-12-01: one legacy row anywhere used to send the whole join
    # to read_id, and (r1, 0) then matched (r1, 330) — a gene moved between
    # windows, with no ambiguity counted.
    left = pa.table(
        {
            "read_id": ["r1", "r9", "r2"],
            "window_start": pa.array([0, None, None], pa.int32()),
            "cluster_id": [10, 99, 30],
        }
    )
    right = pa.table(
        {
            "read_id": ["r1", "r2"],
            "window_start": pa.array([330, 5], pa.int32()),
            "gene_id": [200, 300],
        }
    )
    got = join_on_windows(left, right)
    assert "r1" not in got.table.column("read_id").to_pylist()
    # A single pair one side of which names its window is one window: it
    # joins, keeping the start that was known.
    r2 = got.table.filter(pc.equal(got.table.column("read_id"), "r2")).to_pylist()
    assert r2 == [{"read_id": "r2", "window_start": 5, "cluster_id": 30, "gene_id": 300}]
    assert (got.n_by_window, got.n_by_read_id) == (0, 1)


def test_a_read_keyed_on_windows_is_never_decided_by_another_reads_nulls():
    left = pa.table(
        {
            "read_id": ["r1", "r1", "r9"],
            "window_start": pa.array([0, 330, None], pa.int32()),
            "cluster_id": [10, 20, 99],
        }
    )
    got = join_on_windows(left, _genes())
    assert got.keyed_by == KEYED_BY_WINDOW  # r9 is on one side only
    pairs = sorted(
        zip(got.table.column("cluster_id").to_pylist(), got.table.column("gene_id").to_pylist())
    )
    assert pairs == [(10, 100), (20, 200)]


def test_left_outer_keeps_unmatched_left_rows_and_drops_ambiguous_ones():
    left = pa.table(
        {
            "read_id": ["r1", "left_only", "r3", "r3"],
            "window_start": pa.array([0, 7, None, None], pa.int32()),
            "cluster_id": [10, 11, 12, 13],
        }
    )
    right = pa.table(
        {
            "read_id": ["r1", "right_only", "r3"],
            "window_start": pa.array([330, 9, 0], pa.int32()),
            "gene_id": [200, 201, 202],
        }
    )
    got = join_on_windows(left, right, join_type="left outer")
    rows = got.table.to_pylist()
    # r1's two known, different windows do not match: kept unmatched.
    assert {"read_id": "r1", "window_start": 0, "cluster_id": 10, "gene_id": None} in rows
    assert {"read_id": "left_only", "window_start": 7, "cluster_id": 11, "gene_id": None} in rows
    # r3 has two unnamed rows on the left: ambiguous, dropped and counted.
    assert all(r["read_id"] != "r3" for r in rows)
    assert got.n_left_ambiguous == 2 and got.n_right_ambiguous == 1


def test_left_outer_keeps_a_left_side_whose_fields_are_not_null():
    # An atlas's reads are declared not-null; the join's output is not, and
    # the unmatched rows taken from the left side could not be appended to it.
    left = pa.table(
        {"cluster_id": [1, 2], "read_id": ["r1", "r2"]},
        schema=pa.schema(
            [
                pa.field("cluster_id", pa.int64(), nullable=False),
                pa.field("read_id", pa.string(), nullable=False),
            ]
        ),
    )
    right = pa.table({"read_id": ["r1"], "gene_id": [7]})
    got = join_on_windows(left, right, join_type="left outer")
    assert sorted(got.table.to_pylist(), key=lambda r: r["read_id"]) == [
        {"cluster_id": 1, "read_id": "r1", "gene_id": 7},
        {"cluster_id": 2, "read_id": "r2", "gene_id": None},
    ]


@pytest.mark.parametrize("join_type", ["right outer", "full outer", "left anti", "right anti"])
def test_join_types_it_cannot_honour_are_refused(join_type):
    # Codex, 2026-12-01: these silently lost the unmatched right rows.
    with pytest.raises(ValueError, match="join_type"):
        join_on_windows(_members(), _genes(), join_type=join_type)


def test_a_null_window_start_is_not_a_window_key():
    t = _members().set_column(1, "window_start", pa.array([0, None, 5], pa.int32()))
    assert not has_window_key(t)
    assert has_window_key(_members())


def _main_join(left: pa.Table, right: pa.Table, join_type: str):
    """``join_on_windows`` as it was on ``main`` before the integer codes
    (90b6100), kept as the oracle for null read ids: set logic by ``is_in``
    on the ids themselves."""
    from constellation.sequencing.transcriptome import windows as W

    def ids(t):
        return pc.unique(t.column("read_id"))

    def unknown_ids(t):
        return ids(t.filter(pc.is_null(t.column("window_start"))))

    def single_ids(t):
        c = t.select(["read_id"]).group_by("read_id").aggregate([("read_id", "count")])
        return c.column("read_id").filter(pc.equal(c.column("read_id_count"), 1)).combine_chunks()

    def is_in(t, v):
        return pc.is_in(t.column("read_id"), value_set=v)

    L = W._with_window_start(left)
    L = L.append_column(W._ROW, pa.array(np.arange(L.num_rows, dtype=np.int64)))
    R = W._with_window_start(right)
    unknown = pc.unique(pa.concat_arrays([unknown_ids(L), unknown_ids(R)]))
    L_unk, R_unk = is_in(L, unknown), is_in(R, unknown)
    by_window = L.filter(pc.invert(L_unk)).join(
        R.filter(pc.invert(R_unk)), keys=list(W.WINDOW_KEY), join_type="inner"
    )
    L_rest, R_rest = L.filter(L_unk), R.filter(R_unk)
    single = single_ids(L_rest)
    single = single.filter(pc.is_in(single, value_set=single_ids(R_rest)))
    R_named = R_rest.rename_columns(
        [W._RIGHT_START if c == "window_start" else c for c in R_rest.column_names]
    )
    by_read = L_rest.filter(is_in(L_rest, single)).join(
        R_named.filter(is_in(R_named, single)), keys="read_id", join_type="inner"
    )
    start = pc.coalesce(by_read.column("window_start"), by_read.column(W._RIGHT_START))
    by_read = by_read.set_column(
        by_read.column_names.index("window_start"), "window_start", start
    ).drop_columns([W._RIGHT_START])
    shared = ids(L_rest)
    shared = shared.filter(pc.is_in(shared, value_set=ids(R_rest)))
    ambiguous = shared.filter(pc.invert(pc.is_in(shared, value_set=single)))
    left_amb = is_in(L_rest, ambiguous)
    columns = by_window.column_names
    matched = pa.concat_tables([by_window, by_read.select(columns)])
    if join_type == "left outer":
        dropped = pc.unique(
            pa.concat_arrays(
                [
                    matched.column(W._ROW).combine_chunks(),
                    L_rest.filter(left_amb).column(W._ROW).combine_chunks(),
                ]
            )
        )
        unmatched = L.filter(pc.invert(pc.is_in(L.column(W._ROW), value_set=dropped)))
        for name in [c for c in columns if c not in unmatched.column_names]:
            unmatched = unmatched.append_column(
                name, pa.nulls(unmatched.num_rows, matched.schema.field(name).type)
            )
        matched = pa.concat_tables([matched, unmatched.select(columns)])
    matched = matched.sort_by(W._ROW).drop_columns([W._ROW])
    return (
        matched.to_pylist(),
        by_window.num_rows,
        by_read.num_rows,
        int(pc.sum(left_amb).as_py() or 0),
        int(pc.sum(is_in(R_rest, ambiguous)).as_py() or 0),
    )


def _random_side(rng, n: int, column: str, null_ids: bool) -> pa.Table:
    reads = rng.integers(0, 6, n)
    read_id = [f"r{r}" for r in reads]
    if null_ids:
        for i in rng.choice(n, size=max(1, n // 4), replace=False):
            read_id[i] = None
    starts = rng.choice([0, 5, 330], n).astype(object)
    starts[rng.random(n) < 0.3] = None
    return pa.table(
        {
            "read_id": pa.array(read_id, pa.string()),
            "window_start": pa.array(list(starts), pa.int32()),
            column: pa.array(np.arange(n), pa.int64()),
        }
    )


@pytest.mark.parametrize("join_type", ["inner", "left outer"])
@pytest.mark.parametrize("nulls_on", ["left", "right"])
def test_null_read_ids_on_one_side_join_as_they_did_on_main(join_type, nulls_on):
    # Codex, 2026-12-09: a null read id became an invalid integer code and
    # raised IndexError. With nulls on one side, main's semantics hold:
    # a null id matches nothing and, in a left outer join, stays unmatched.
    rng = np.random.default_rng(7)
    for _ in range(200):
        left = _random_side(rng, int(rng.integers(1, 12)), "cluster_id", nulls_on == "left")
        right = _random_side(rng, int(rng.integers(1, 12)), "gene_id", nulls_on == "right")
        got = join_on_windows(left, right, join_type=join_type)
        rows, n_win, n_read, n_la, n_ra = _main_join(left, right, join_type)
        assert got.table.to_pylist() == rows
        assert (got.n_by_window, got.n_by_read_id) == (n_win, n_read)
        assert (got.n_left_ambiguous, got.n_right_ambiguous) == (n_la, n_ra)


def test_a_null_read_id_on_both_sides_names_no_read():
    # Where both sides have a null id, main counted the null "read" as
    # ambiguous and dropped the left rows from a left outer join; a null
    # names no read, so its rows are kept unmatched and counted nowhere.
    left = pa.table(
        {
            "read_id": pa.array(["r1", None], pa.string()),
            "window_start": pa.array([0, None], pa.int32()),
            "cluster_id": [1, 2],
        }
    )
    right = pa.table(
        {
            "read_id": pa.array(["r1", None], pa.string()),
            "window_start": pa.array([0, None], pa.int32()),
            "gene_id": [10, 20],
        }
    )
    inner = join_on_windows(left, right)
    assert inner.table.to_pylist() == [
        {"read_id": "r1", "window_start": 0, "cluster_id": 1, "gene_id": 10}
    ]
    outer = join_on_windows(left, right, join_type="left outer")
    assert outer.table.to_pylist() == [
        {"read_id": "r1", "window_start": 0, "cluster_id": 1, "gene_id": 10},
        {"read_id": None, "window_start": None, "cluster_id": 2, "gene_id": None},
    ]
    assert outer.n_left_ambiguous == outer.n_right_ambiguous == 0


# ── where window_start comes from ─────────────────────────────────────


def _read_row(read_id: str, sequence: str) -> dict:
    return {
        "read_id": read_id,
        "acquisition_id": 1,
        "sequence": sequence,
        "quality": "I" * len(sequence),
        "length": len(sequence),
        "mean_quality": 40.0,
        "channel": None,
        "start_time_s": None,
        "duration_s": None,
        "dorado_quality": 30.0,
        "read_group": None,
        "duplex_class": None,
    }


def _window_row(read_id: str, segment: int, start: int, end: int) -> dict:
    return {
        "read_id": read_id,
        "transcript_segment_index": segment,
        "sample_id": 1,
        "orientation": "+",
        "transcript_start": start,
        "transcript_end": end,
        "score": 0.0,
        "is_chimera": False,
        "status": "Complete",
        "is_fragment": False,
        "artifact": "none",
    }


def _genome_and_concatemer():
    rng = np.random.default_rng(20261201)
    genome = "".join(rng.choice(list("ACGT"), size=2_000))
    # Window A is genome[100:400], window B genome[1200:1500], joined by a
    # 30-nt linker that is in neither.
    read = genome[100:400] + "T" * 30 + genome[1200:1500]
    return genome, read


def _demux_dir(tmp_path: Path, read: str) -> Path:
    d = tmp_path / "demux"
    (d / "reads").mkdir(parents=True)
    (d / "read_demux").mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([_read_row("r1", read)], schema=READ_TABLE),
        d / "reads" / "part-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [_window_row("r1", 0, 0, 300), _window_row("r1", 1, 330, 630)],
            schema=READ_DEMUX_TABLE,
        ),
        d / "read_demux" / "part-00000.parquet",
    )
    return d


def test_the_corpus_records_each_windows_start(tmp_path: Path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
        write_corpus,
    )

    _genome, read = _genome_and_concatemer()
    corpus = write_corpus(_demux_dir(tmp_path, read), tmp_path / "corpus")
    store = ReadStore.open(corpus.directory / "reads.arrow")
    try:
        assert store.read_id.to_pylist() == ["r1", "r1"]
        assert store.window_start is not None
        by_start = dict(zip(store.window_start.to_pylist(), store.take_sequences(np.arange(2))))
        assert by_start == {0: read[0:300], 330: read[330:630]}
    finally:
        store.close()


def _write_arrow(path: Path, table: pa.Table) -> Path:
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table)
    return path


def test_two_windows_with_one_sequence_have_one_order(tmp_path: Path):
    """Codex, 2026-12-01: two windows of one read with the same sequence tied
    in (read_id, sequence, sample_id), so their rows followed the input."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
        corpus_digest,
        write_corpus,
    )

    window = "".join(np.random.default_rng(7).choice(list("ACGT"), size=300))
    read = window + "T" * 30 + window
    orders, digests = [], []
    for name, rows in (
        ("ab", [_window_row("r1", 0, 0, 300), _window_row("r1", 1, 330, 630)]),
        ("ba", [_window_row("r1", 1, 330, 630), _window_row("r1", 0, 0, 300)]),
    ):
        d = tmp_path / name / "demux"
        (d / "reads").mkdir(parents=True)
        (d / "read_demux").mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pylist([_read_row("r1", read)], schema=READ_TABLE),
            d / "reads" / "part-00000.parquet",
        )
        pq.write_table(
            pa.Table.from_pylist(rows, schema=READ_DEMUX_TABLE),
            d / "read_demux" / "part-00000.parquet",
        )
        corpus = write_corpus(d, tmp_path / name / "corpus")
        store = ReadStore.open(corpus.directory / "reads.arrow")
        try:
            orders.append(store.window_start.to_pylist())
        finally:
            store.close()
        digests.append(corpus_digest(corpus.directory / "reads.arrow"))
    assert orders == [[0, 330], [0, 330]]
    assert digests[0] == digests[1]


def test_the_digest_names_each_rows_window(tmp_path: Path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import corpus_digest

    def corpus(name: str, starts: list[int]) -> Path:
        return _write_arrow(
            tmp_path / f"{name}.arrow",
            pa.table(
                {
                    "read_id": ["r1", "r1"],
                    "sequence": pa.array(["ACGT", "ACGT"], pa.large_string()),
                    "sample_id": pa.array([1, 1], pa.int64()),
                    "dorado_quality": pa.array([30.0, 30.0], pa.float32()),
                    "window_start": pa.array(starts, pa.int32()),
                }
            ),
        )

    assert corpus_digest(corpus("a", [0, 100])) != corpus_digest(corpus("b", [100, 0]))


def test_a_corpus_without_window_start_digests_as_it_always_did(tmp_path: Path):
    """A run made on a corpus from before the column resumes as itself: the
    value below is what the code before window_start gave this corpus."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import corpus_digest

    legacy = _write_arrow(
        tmp_path / "reads.arrow",
        pa.table(
            {
                "read_id": ["r1", "r2", "r3"],
                "sequence": pa.array(["ACGT", "ACGTTT", "GG"], pa.large_string()),
                "sample_id": pa.array([1, 1, 2], pa.int64()),
                "dorado_quality": pa.array([30.0, 25.0, 20.0], pa.float32()),
            }
        ),
    )
    assert corpus_digest(legacy) == "66f7b4aabf3f3d7f4100f37ab4160a7e"


def test_a_corpus_written_before_the_column_has_no_window_start(tmp_path: Path):
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import ReadStore

    old = pa.table(
        {
            "read_id": ["r1"],
            "sequence": pa.array(["ACGT"], pa.large_string()),
            "sample_id": pa.array([1], pa.int64()),
            "dorado_quality": pa.array([30.0], pa.float32()),
        }
    )
    path = tmp_path / "reads.arrow"
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, old.schema) as w:
        w.write_table(old)
    store = ReadStore.open(path)
    try:
        assert store.window_start is None
    finally:
        store.close()


def test_a_bam_records_ws_tag_becomes_its_window_start():
    pysam = pytest.importorskip("pysam")
    from constellation.sequencing.readers.sam_bam import _bam_record_to_alignment_row

    header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "chr1", "LN": 1000}]})
    rec = pysam.AlignedSegment(header)
    rec.query_name = "r1"
    rec.query_sequence = "ACGT" * 5
    rec.flag = 0
    rec.reference_id = 0
    rec.reference_start = 10
    rec.mapping_quality = 60
    rec.cigarstring = "20M"
    rec.set_tag("ws", 330, "i")
    row, _tags = _bam_record_to_alignment_row(rec, alignment_id=1, acquisition_id=1)
    assert row["window_start"] == 330

    rec.set_tag("ws", None)  # remove it
    row, _tags = _bam_record_to_alignment_row(rec, alignment_id=2, acquisition_id=1)
    assert row["window_start"] is None


def test_gene_overlap_carries_the_window_start():
    from constellation.sequencing.quant._kernels import compute_gene_overlap

    alignments = pa.table(
        {
            "alignment_id": pa.array([1, 2], pa.int64()),
            "read_id": ["r1", "r1"],
            "ref_name": ["chr1", "chr1"],
            "ref_start": pa.array([100, 1200], pa.int64()),
            "ref_end": pa.array([400, 1500], pa.int64()),
            "strand": ["+", "+"],
            "window_start": pa.array([0, 330], pa.int32()),
        }
    )
    genes = pa.table(
        {
            "gene_id": pa.array([100, 200], pa.int64()),
            "contig_name": ["chr1", "chr1"],
            "start": pa.array([50, 1150], pa.int64()),
            "end": pa.array([450, 1550], pa.int64()),
            "strand": ["+", "+"],
        }
    )
    got = compute_gene_overlap(alignments, genes)
    assert sorted(zip(got.column("window_start").to_pylist(), got.column("gene_id").to_pylist())) == [
        (0, 100),
        (330, 200),
    ]


@pytest.mark.skipif(not _TOOLS, reason="minimap2 / samtools not available")
def test_a_concatemer_aligned_by_transcriptome_align_keeps_its_windows_apart(tmp_path: Path):
    """The whole path: demux → align FASTQ (ws tag) → minimap2 -y → BAM →
    alignments → gene overlap → a window join against the corpus."""
    from constellation.sequencing.align.map import map_to_genome
    from constellation.sequencing.io.sam_bam import read_bam
    from constellation.sequencing.quant._kernels import compute_gene_overlap
    from constellation.sequencing.reference.reference import GenomeReference
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
        write_corpus,
    )

    genome_seq, read = _genome_and_concatemer()
    genome = GenomeReference(
        contigs=pa.Table.from_pylist(
            [{"contig_id": 0, "name": "chr1", "length": len(genome_seq), "topology": None, "circular": None}]
        ),
        sequences=pa.Table.from_pylist([{"contig_id": 0, "sequence": genome_seq}]),
    )
    demux = _demux_dir(tmp_path, read)
    bam = map_to_genome(demux, genome, output_dir=tmp_path / "align", threads=1)
    alignments = read_bam(bam, genome=genome, acquisition_id=1).alignments
    primary = alignments.filter(
        pc.invert(
            pc.or_(alignments.column("is_secondary"), alignments.column("is_supplementary"))
        )
    )
    assert sorted(primary.column("window_start").to_pylist()) == [0, 330]

    genes = pa.table(
        {
            "gene_id": pa.array([100, 200], pa.int64()),
            "contig_name": ["chr1", "chr1"],
            "start": pa.array([50, 1150], pa.int64()),
            "end": pa.array([450, 1550], pa.int64()),
            "strand": ["+", "+"],
        }
    )
    assignments = compute_gene_overlap(primary, genes)

    corpus = write_corpus(demux, tmp_path / "corpus")
    store = ReadStore.open(corpus.directory / "reads.arrow")
    try:
        members = pa.table(
            {
                "read_id": store.read_id.combine_chunks(),
                "window_start": store.window_start.combine_chunks(),
                "cluster_id": [10, 20],  # as if each window were its own cluster
            }
        )
    finally:
        store.close()
    got = join_on_windows(members, assignments.select(["read_id", "window_start", "gene_id"]))
    assert got.keyed_by == KEYED_BY_WINDOW
    labels = sorted(zip(got.table.column("cluster_id").to_pylist(), got.table.column("gene_id").to_pylist()))
    assert labels == [(10, 100), (20, 200)]
