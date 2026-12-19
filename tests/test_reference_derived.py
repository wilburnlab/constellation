"""PR3b P1: what is built from an installed reference (genome-frame.md §2.1, §6).

The content digest, the ``derived/`` entries (FASTA, minimap2 index, intron
chains), the release lock, ``reference import --install``, and what
``validate`` / ``summary`` / ``list`` say about them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.core import stages
from constellation.core.io.faidx import FastaIndex
from constellation.core.locks import LockHeld
from constellation.sequencing.readers.fastx import read_fasta_genome
from constellation.sequencing.readers.gff import read_gff3
from constellation.sequencing.reference import derived
from constellation.sequencing.reference.fetch import (
    install_local_release,
    install_release_copy,
)
from constellation.sequencing.reference.handle import (
    list_installed,
    parse_handle,
    read_meta_toml,
    release_lock,
    release_lock_path,
    remove_release,
)
from constellation.sequencing.reference.installed import Reference

HANDLE = "testus_organismus@local_import-20261219"

_CONTIGS = {
    "chr1": "ACGT" * 1500 + "acgtnnACGT" * 30,
    "chr2": "GGGCCCAAATTT" * 400,
    "chrM": "ATGCATGC" * 100,
}

# A gene with two transcripts on chr1 (+), a miRNA under a primary transcript
# under a gene, a pseudogene that is its own transcript, a gene with no
# GeneID, and an exon whose parent has no gene-like ancestor.
_GFF3 = """##gff-version 3
chr1\tt\tgene\t101\t2000\t.\t+\t.\tID=gene-A;Name=A;Dbxref=GeneID:11,MGI:MGI:1;gene=A
chr1\tt\tmRNA\t101\t2000\t.\t+\t.\tID=rna-A1;Parent=gene-A;transcript_id=NM_1.1;gene=A
chr1\tt\texon\t101\t300\t.\t+\t.\tID=e1;Parent=rna-A1
chr1\tt\texon\t1001\t1200\t.\t+\t.\tID=e2;Parent=rna-A1
chr1\tt\texon\t1801\t2000\t.\t+\t.\tID=e3;Parent=rna-A1
chr1\tt\tmRNA\t101\t2000\t.\t+\t.\tID=rna-A2;Parent=gene-A;transcript_id=NM_2.1;gene=A
chr1\tt\texon\t1801\t2000\t.\t+\t.\tID=e5;Parent=rna-A2
chr1\tt\texon\t101\t300\t.\t+\t.\tID=e4;Parent=rna-A2
chr2\tt\tgene\t101\t900\t.\t-\t.\tID=gene-B;Name=B;Dbxref=GeneID:22;gene=B
chr2\tt\tprimary_transcript\t101\t900\t.\t-\t.\tID=rna-Bp;Parent=gene-B;gene=B
chr2\tt\tmiRNA\t201\t260\t.\t-\t.\tID=rna-Bm;Parent=rna-Bp;transcript_id=MIR_1;gene=B
chr2\tt\texon\t201\t260\t.\t-\t.\tID=e6;Parent=rna-Bm
chr2\tt\texon\t101\t900\t.\t-\t.\tID=e7;Parent=rna-Bp
chr2\tt\tpseudogene\t2001\t2300\t.\t+\t.\tID=gene-P;Name=P;Dbxref=GeneID:33;gene=P
chr2\tt\texon\t2001\t2300\t.\t+\t.\tID=e8;Parent=gene-P
chr2\tt\tgene\t3001\t3300\t.\t+\t.\tID=gene-N;Name=N;gene=N
chr2\tt\ttranscript\t3001\t3300\t.\t+\t.\tID=rna-N;Parent=gene-N
chr2\tt\texon\t3001\t3300\t.\t+\t.\tID=e9;Parent=rna-N
chrM\tt\tregion\t1\t800\t.\t+\t.\tID=reg-M
chrM\tt\ttranscript\t1\t800\t.\t+\t.\tID=rna-M;Parent=reg-M
chrM\tt\texon\t1\t400\t.\t+\t.\tID=e10;Parent=rna-M
chrM\tt\texon\t11\t20\t.\t+\t.\tID=e11
"""


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "refs"
    root.mkdir()
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(root))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return root


def _install(tmp_path: Path, handle: str = HANDLE, contigs: dict[str, str] | None = None) -> Path:
    contigs = contigs or _CONTIGS
    fasta = tmp_path / f"in-{handle.replace('@', '_')}.fa"
    fasta.write_text("".join(f">{k}\n{v}\n" for k, v in contigs.items()))
    gff = tmp_path / "in.gff3"
    gff.write_text(_GFF3)
    genome = read_fasta_genome(fasta)
    ids = {r["name"]: r["contig_id"] for r in genome.contigs.to_pylist()}
    annotation = read_gff3(gff, contig_name_to_id=ids)
    return install_local_release(parse_handle(handle), genome=genome, annotation=annotation)


def _have_minimap2() -> bool:
    return shutil.which("minimap2") is not None


# ── The content digest ─────────────────────────────────────────────────────────────


def test_an_install_records_its_content_digest(cache, tmp_path):
    release = _install(tmp_path)
    recorded = read_meta_toml(release)["sha256"][derived.GENOME_CONTENT_KEY]
    assert recorded == derived.genome_content_digest(release / "genome")
    # Seeded at install, so the first read does not hash the genome again.
    assert derived._read_identities(release)[derived.GENOME_CONTENT_KEY]["sha256"] == recorded


def test_the_digest_survives_a_rewrite_with_other_row_groups(cache, tmp_path):
    release = _install(tmp_path)
    genome = release / "genome"
    before = derived.genome_content_digest(genome)
    seqs = pq.read_table(genome / "sequences.parquet")
    other = tmp_path / "other_genome"
    shutil.copytree(genome, other)
    pq.write_table(seqs, other / "sequences.parquet", row_group_size=2)
    assert pq.ParquetFile(other / "sequences.parquet").num_row_groups == 2
    assert derived.genome_content_digest(other) == before


def test_the_digest_names_names_lengths_and_bases(cache, tmp_path):
    a = _install(tmp_path, "aaa@local_import-20261219")
    changed = dict(_CONTIGS, chr2=_CONTIGS["chr2"][:-1] + "A")
    b = _install(tmp_path, "bbb@local_import-20261219", contigs=changed)
    renamed = {("chrX" if k == "chrM" else k): v for k, v in _CONTIGS.items()}
    c = _install(tmp_path, "ccc@local_import-20261219", contigs=renamed)
    digests = {derived.genome_content_digest(r / "genome") for r in (a, b, c)}
    assert len(digests) == 3


def test_a_genome_changed_in_place_is_refused(cache, tmp_path):
    release = _install(tmp_path)
    assert derived.content_digest(Reference.open(HANDLE)) == read_meta_toml(release)["sha256"]["genome_content"]
    seqs = pq.read_table(release / "genome" / "sequences.parquet")
    edited = seqs.column("sequence").to_pylist()
    edited[1] = "T" + edited[1][1:]
    pq.write_table(seqs.set_column(1, "sequence", pa.array(edited)), release / "genome" / "sequences.parquet")
    with pytest.raises(derived.GenomeContentMismatch):
        derived.content_digest(Reference.open(HANDLE))


def test_an_install_from_before_the_digest_gets_one_without_its_meta_changing(cache, tmp_path):
    release = _install(tmp_path)
    meta = release / "meta.toml"
    text = "".join(ln for ln in meta.read_text().splitlines(keepends=True) if not ln.startswith("genome_content"))
    meta.write_text(text)
    shutil.rmtree(release / "derived")
    before = meta.read_bytes()
    digest = derived.content_digest(Reference.open(HANDLE))
    assert digest == derived.genome_content_digest(release / "genome")
    assert meta.read_bytes() == before
    assert derived._read_identities(release)["genome_content"]["sha256"] == digest


# ── derived/ entries ───────────────────────────────────────────────────────────────


def test_the_fasta_entry_is_built_once_and_fetchable(cache, tmp_path):
    _install(tmp_path)
    ref = Reference.open(HANDLE)
    fasta = derived.genome_fasta(ref)
    assert fasta.parent.name.startswith("genome_fasta-")
    mtime = fasta.stat().st_mtime_ns
    assert derived.genome_fasta(ref) == fasta
    assert fasta.stat().st_mtime_ns == mtime
    index = FastaIndex(fasta)
    assert index.names.to_pylist() == list(_CONTIGS)
    assert index.fetch("chr1")[5990:6010] == _CONTIGS["chr1"][5990:6010]
    assert index.fetch("chrM") == _CONTIGS["chrM"]
    if shutil.which("samtools"):
        out = subprocess.run(["samtools", "faidx", str(fasta), "chr2:11-20"], capture_output=True, text=True, check=True)
        assert out.stdout.split("\n", 1)[1].replace("\n", "") == _CONTIGS["chr2"][10:20]


def test_a_killed_build_is_listed_by_validate_and_left_in_place(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)

    def dies(*_a, **_k):
        raise KeyboardInterrupt

    monkeypatch.setattr(derived, "_iter_contig_bytes", lambda *_a, **_k: dies())
    monkeypatch.setattr(derived, "content_digest_locked", lambda _r: "0" * 64)
    with pytest.raises(KeyboardInterrupt):
        derived.genome_fasta(release)
    monkeypatch.undo()
    building = [p for p in (release / "derived").iterdir() if ".building-" in p.name]
    assert len(building) == 1
    failures, notes = derived.validate_derived(release)
    assert failures == [] and len(notes) == 1 and "unfinished" in notes[0]
    assert building[0].exists()


def test_a_damaged_entry_fails_validate(cache, tmp_path):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    (fasta.parent / "_SUCCESS").write_text("not-the-key")
    failures, _ = derived.validate_derived(release)
    assert len(failures) == 1 and "record.json" in failures[0]


@pytest.mark.skipif(not _have_minimap2(), reason="minimap2 not on PATH")
def test_the_index_is_built_once_and_a_changed_flag_makes_a_second(cache, tmp_path):
    release = _install(tmp_path)
    ref = Reference.open(HANDLE)
    mmi = derived.minimap2_index(ref, preset="splice", threads=1)
    assert mmi.is_file() and mmi.parent.name.startswith("minimap2-")
    record = stages.read_json(mmi.parent / "record.json")
    genome_len = sum(len(v) for v in _CONTIGS.values())
    assert record["flags"] == ["-I", str(genome_len + 1)]
    assert record["minimap2_sha256"] and record["preset"] == "splice"
    mtime = mmi.stat().st_mtime_ns
    assert derived.minimap2_index(ref, preset="splice", threads=4) == mmi
    assert mmi.stat().st_mtime_ns == mtime
    other = derived.minimap2_index(ref, preset="map-ont", threads=1)
    assert other != mmi and mmi.is_file() and other.is_file()
    names = sorted(e.name for e in derived.list_derived(release))
    assert names == ["genome_fasta", "minimap2", "minimap2"]


@pytest.mark.skipif(not _have_minimap2(), reason="minimap2 not on PATH")
def test_map_to_genome_reuses_the_installed_index(cache, tmp_path, monkeypatch):
    from constellation.sequencing.align import map as align_map

    _install(tmp_path)
    ref = Reference.open(HANDLE)
    seen: list[Path] = []
    locked: list[bool] = []

    def fake_map(_demux, mmi, **_kw):
        seen.append(mmi)
        # Is the release lock held (shared) for the whole mapping?
        try:
            with release_lock(ref.release_dir, shared=False, wait=False):
                locked.append(False)
        except LockHeld:
            locked.append(True)
        return mmi

    monkeypatch.setattr(align_map, "_map_streaming", fake_map)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    align_map.map_to_genome(tmp_path, ref.load_genome(), output_dir=out1, threads=1, reference=ref)
    align_map.map_to_genome(tmp_path, ref.load_genome(), output_dir=out2, threads=1, reference=ref)
    assert seen[0] == seen[1] == derived.minimap2_index(ref)
    assert not (out1 / "genome.mmi").exists() and not (out2 / "genome.fa").exists()
    # Without an installed reference it builds one in the output directory.
    align_map.map_to_genome(tmp_path, ref.load_genome(), output_dir=tmp_path / "o3", threads=1)
    assert seen[2] == tmp_path / "o3" / "genome.mmi"
    assert locked == [True, True, False]


@pytest.mark.skipif(not _have_minimap2(), reason="minimap2 not on PATH")
def test_a_read_only_install_maps_with_an_output_local_index(cache, tmp_path, monkeypatch):
    from constellation.sequencing.align import map as align_map

    _install(tmp_path)
    ref = Reference.open(HANDLE)

    def refuses(*_a, **_k):
        raise derived.ReadOnlyReference(30, "read-only file system")

    monkeypatch.setattr(derived, "minimap2_index_locked", refuses)
    monkeypatch.setattr(align_map, "_map_streaming", lambda _d, mmi, **_k: mmi)
    mmi = align_map.map_to_genome(tmp_path, ref.load_genome(), output_dir=tmp_path / "o", threads=1, reference=ref)
    assert mmi == tmp_path / "o" / "genome.mmi"


# ── Intron chains ──────────────────────────────────────────────────────────────────


def test_intron_chains_follow_ref1(cache, tmp_path):
    _install(tmp_path)
    path = derived.intron_chains(Reference.open(HANDLE))
    table = pq.read_table(path)
    rows = {r["transcript_id"]: r for r in table.to_pylist()}
    by_name = {r["transcript_name"]: r for r in table.to_pylist()}
    a1 = rows["NM_1.1"]
    assert a1["transcript_id_source"] == "transcript_id" and a1["transcript_name"] is not None
    assert (a1["exon_starts"], a1["exon_ends"]) == ([100, 1000, 1800], [300, 1200, 2000])
    assert (a1["start"], a1["end"], a1["n_exons"], a1["strand"]) == (100, 2000, 3, "+")
    assert (a1["gene_id"], a1["gene"], a1["gene_status"]) == ("11", "A", "gene_id")
    # Exons listed out of order are sorted.
    assert rows["NM_2.1"]["exon_starts"] == [100, 1800]
    # Two levels up: miRNA -> primary_transcript -> gene; and the primary
    # transcript, a parent of exons too, is a transcript of its own.
    assert rows["MIR_1"]["gene_id"] == "22" and rows["MIR_1"]["strand"] == "-"
    assert by_name["rna-Bp"]["gene_id"] == "22"
    # No transcript_id: an id from its feature, never its display name.
    p = by_name["P"]
    assert p["transcript_id"] == f"feature:{p['transcript_feature_id']}"
    assert p["transcript_id_source"] == "feature_id"
    # A gene-like parent is a transcript and its own gene.
    assert p["transcript_type"] == "pseudogene" and p["gene_feature_id"] == p["transcript_feature_id"]
    assert p["gene_key"] == p["transcript_feature_id"]
    # No GeneID: no gene_id (a feature id is not one), grouped by its feature.
    n = by_name["rna-N"]
    assert n["gene_status"] == "feature_id" and n["gene_id"] is None
    assert n["gene_key"] == n["gene_feature_id"]
    # No gene-like ancestor: unresolved, still a transcript, a gene of its own.
    m = by_name["rna-M"]
    assert m["gene_status"] == "unresolved" and m["gene_id"] is None and m["gene_feature_id"] is None
    assert m["gene_key"] == m["transcript_feature_id"]
    assert set(table["chain_status"].to_pylist()) == {"ok"}
    stats = stages.read_json(path.parent / "stats.json")
    assert stats["n_orphan_exons"] == 1 and stats["n_transcripts"] == 7
    # Rows are in genomic order.
    keys = [(r["contig_id"], r["start"]) for r in pq.read_table(path).to_pylist()]
    assert keys == sorted(keys)


def test_intron_chains_flag_exons_that_do_not_make_a_chain():
    features = pa.table(
        {
            "feature_id": pa.array([1, 2, 3, 4, 5, 6], pa.int64()),
            "contig_id": pa.array([0, 0, 0, 1, 0, 0], pa.int64()),
            "start": pa.array([0, 0, 10, 50, 0, 15], pa.int64()),
            "end": pa.array([100, 20, 30, 80, 100, 40], pa.int64()),
            "strand": ["+", "+", "+", "+", "+", "+"],
            "type": ["mRNA", "exon", "exon", "exon", "mRNA", "exon"],
            "name": [None] * 6,
            "parent_id": pa.array([None, 1, 1, 1, None, 5], pa.int64()),
            "attributes_json": [None] * 6,
        }
    )
    table, stats = derived.build_intron_chains(features)
    status = dict(zip(table["transcript_feature_id"].to_pylist(), table["chain_status"].to_pylist()))
    assert status == {1: "mixed_contig", 5: "ok"}
    assert stats["n_mixed_contig"] == 1


def test_a_changed_annotation_builds_new_chains_beside_the_old(cache, tmp_path):
    release = _install(tmp_path)
    first = derived.intron_chains(release)
    features = pq.read_table(release / "annotation" / "features.parquet")
    pq.write_table(features.slice(0, features.num_rows - 2), release / "annotation" / "features.parquet")
    second = derived.intron_chains(release)
    assert second != first and first.is_file() and second.is_file()


# ── The release lock ───────────────────────────────────────────────────────────────


def test_remove_waits_for_a_shared_holder_and_takes_only_the_release(cache, tmp_path):
    release = _install(tmp_path)
    other = _install(tmp_path, "testus_organismus@local_import-20261220")
    derived.genome_fasta(release)
    beside = release.parent / "unrelated.txt"
    beside.write_text("keep")
    with release_lock(release, shared=True):
        with pytest.raises(LockHeld):
            remove_release(parse_handle(HANDLE), wait=False)
        done = threading.Event()
        worker = threading.Thread(target=lambda: (remove_release(parse_handle(HANDLE)), done.set()))
        worker.start()
        time.sleep(0.3)
        assert not done.is_set() and release.is_dir()
    worker.join(10)
    assert done.is_set()
    assert not release.exists() and other.is_dir() and beside.read_text() == "keep"
    # Its lock file stays while the organism has other releases.
    assert release_lock_path(release).exists()
    beside.unlink()
    remove_release(parse_handle("testus_organismus@local_import-20261220"))
    assert not release.parent.exists()


def test_list_installed_counts_derived_apart(cache, tmp_path):
    release = _install(tmp_path)
    (entry,) = list_installed()
    assert entry.derived_bytes > 0  # identities.json, seeded at install
    own = entry.size_bytes
    derived.genome_fasta(release)
    (entry,) = list_installed()
    assert entry.size_bytes == own
    assert entry.derived_bytes >= sum(len(v) for v in _CONTIGS.values())


# ── reference import --install ─────────────────────────────────────────────────────


def _snapshot(root: Path) -> dict[str, tuple[int, int, str]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, stages.file_sha256(p))
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_import_install_copies_checks_and_leaves_the_source(cache, tmp_path, monkeypatch):
    source = _install(tmp_path)
    derived.genome_fasta(source)
    # The source as an install elsewhere, from before the content digest.
    elsewhere = tmp_path / "elsewhere" / "testus_organismus"
    elsewhere.mkdir(parents=True)
    src = elsewhere / source.name
    shutil.copytree(source, src)
    meta = src / "meta.toml"
    meta.write_text(
        "".join(ln for ln in meta.read_text().splitlines(keepends=True) if not ln.startswith("genome_content"))
        .replace('handle = "', 'assembly_accession = "GCF_TEST.1"\nhandle = "', 1)
    )
    before = _snapshot(src)
    new_cache = tmp_path / "refs2"
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(new_cache))
    release, report = install_release_copy(src)
    assert _snapshot(src) == before
    assert release == new_cache / "testus_organismus" / source.name
    assert not (release / "derived" / "genome_fasta").exists()
    assert not any(p.name.startswith("genome_fasta-") for p in (release / "derived").iterdir())
    assert report["skipped"] == ["derived"]
    copied = _snapshot(release)
    for rel, (size, mtime, sha) in before.items():
        if rel.startswith("derived/"):
            continue
        if rel == "meta.toml":
            continue
        assert copied[rel] == (size, mtime, sha)
    m = read_meta_toml(release)
    assert m["handle"] == HANDLE and m["assembly_accession"] == "GCF_TEST.1"
    assert m["sha256"]["genome_content"] == derived.genome_content_digest(release / "genome")
    assert Reference.open(HANDLE).release_dir == release
    with pytest.raises(FileExistsError):
        install_release_copy(src)


def test_import_install_refuses_a_stored_fasta_that_does_not_match(cache, tmp_path, monkeypatch):
    source = tmp_path / "elsewhere" / "testus_organismus" / "local_import-20261219"
    prot = tmp_path / "p.faa"
    prot.write_text(">p1\nMKV\n")
    release = install_local_release(parse_handle(HANDLE), protein_fasta=prot)
    shutil.copytree(release, source)
    (source / "protein.faa").write_text(">p1\nMKW\n")
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs2"))
    with pytest.raises(ValueError, match="digest"):
        install_release_copy(source)
    assert not (tmp_path / "refs2" / "testus_organismus" / "local_import-20261219").exists()
    assert not (tmp_path / "refs2" / "testus_organismus" / "local_import-20261219.partial").exists()


def test_reference_cli_import_install_validate_and_summary(cache, tmp_path, monkeypatch, capsys):
    from constellation.cli.__main__ import main

    source = _install(tmp_path)
    derived.genome_fasta(source)
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs2"))
    assert main(["reference", "import", "--install", str(source), "--fasta", "x.fa"]) == 2
    assert main(["reference", "import", "--install", str(source)]) == 0
    out = capsys.readouterr().out
    assert "each checked against its source" in out and "not copied: derived" in out
    assert main(["reference", "validate", HANDLE]) == 0
    assert "genome content digest ok" in capsys.readouterr().out
    derived.genome_fasta(Reference.open(HANDLE))
    assert main(["reference", "summary", HANDLE]) == 0
    out = capsys.readouterr().out
    assert "genome content digest:" in out and "genome_fasta-" in out
    assert main(["reference", "import", "--install", str(source)]) == 1
