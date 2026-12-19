"""PR3b P1, the review of #129: a reference's lifetime and what is built from it.

Each test here fails on the code the review was of (27737dd) and passes on its
fix: a forced refresh under the release lock and recoverable; nested release
locks on the lock without ``fcntl``; locks that outlive what they guard;
removal of an organism coordinated with an install; ``derived/`` entries
whose files are checked; an import refused unless whole; a mapping refused
for a genome not the install's; intron chains that agree with their parents
and keep their ids.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pyarrow as pa
import pytest

from constellation.core import locks
from constellation.core.locks import LockHeld
from constellation.sequencing.readers.fastx import read_fasta_genome
from constellation.sequencing.readers.gff import read_gff3
from constellation.sequencing.reference import derived
from constellation.sequencing.reference import fetch as ref_fetch
from constellation.sequencing.reference import handle as ref_handle
from constellation.sequencing.reference.fetch import install_local_release, install_release_copy
from constellation.sequencing.reference.handle import (
    ReferenceNotInstalledError,
    acquire_fetch_lock,
    parse_handle,
    read_defaults,
    read_meta_toml,
    release_lock,
    release_lock_path,
    remove_organism_all_releases,
    remove_release,
)
from constellation.sequencing.reference.installed import Reference

from test_reference_derived import _CONTIGS, _GFF3, HANDLE  # noqa: E402

OTHER = "testus_organismus@local_import-20261220"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "refs"
    root.mkdir()
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(root))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return root


def _genome_and_annotation(tmp_path: Path, contigs: dict[str, str], tag: str):
    fasta = tmp_path / f"in-{tag}.fa"
    fasta.write_text("".join(f">{k}\n{v}\n" for k, v in contigs.items()))
    gff = tmp_path / f"in-{tag}.gff3"
    gff.write_text(_GFF3)
    genome = read_fasta_genome(fasta)
    ids = {r["name"]: r["contig_id"] for r in genome.contigs.to_pylist()}
    return genome, read_gff3(gff, contig_name_to_id=ids)


def _install(tmp_path: Path, handle: str = HANDLE, contigs: dict[str, str] | None = None) -> Path:
    genome, annotation = _genome_and_annotation(tmp_path, contigs or _CONTIGS, handle.replace("@", "_"))
    return install_local_release(parse_handle(handle), genome=genome, annotation=annotation)


def _changed() -> dict[str, str]:
    c = dict(_CONTIGS)
    c["chr2"] = "T" + c["chr2"][1:]
    return c


def _force_replace(tmp_path: Path, handle: str, contigs: dict[str, str]) -> None:
    """A forced refresh of an install: the path ``fetch --force`` takes."""
    h = parse_handle(handle)
    genome, annotation = _genome_and_annotation(tmp_path, contigs, "replacement")
    resolved = ref_fetch._ResolvedSpec(
        handle=h, fasta_url="", gff_url="", checksums_url=None, checksums_kind=None,
        assembly_name=None, annotation_release=None, assembly_accession=None,
    )
    release_dir = ref_handle.cache_root() / h.organism / h.release_slug()
    with acquire_fetch_lock(h):
        ref_fetch._write_into_cache(
            release_dir, genome=genome, annotation=annotation, handle=h, urls_meta={},
            sha256_map={}, source_checksum_verified=False, resolved=resolved, force=True,
        )


def _have_minimap2() -> bool:
    return shutil.which("minimap2") is not None


def _hidden(organism_dir: Path) -> list[str]:
    return sorted(p.name for p in organism_dir.iterdir() if p.name.startswith(".") or p.name.endswith(".partial"))


# ── A forced refresh ───────────────────────────────────────────────────────────────


def test_a_forced_refresh_waits_for_readers_and_swaps_whole(cache, tmp_path):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    old = derived.content_digest(release)
    done = threading.Event()
    errors: list[BaseException] = []

    def refresh():
        try:
            _force_replace(tmp_path, HANDLE, _changed())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            done.set()

    with release_lock(release, shared=True):
        worker = threading.Thread(target=refresh)
        worker.start()
        time.sleep(0.5)
        # Nothing the reader holds is gone while it holds the lock.
        assert not done.is_set()
        assert fasta.is_file() and derived.content_digest_locked(release) == old
    worker.join(30)
    assert done.is_set() and not errors, errors
    assert derived.content_digest(release) != old
    assert not (release / "derived" / fasta.parent.name).exists()
    assert _hidden(release.parent) == []


def test_a_failed_forced_refresh_keeps_the_install(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    old = derived.content_digest(release)

    def fails(_release_dir):
        raise RuntimeError("injected failure at publication")

    monkeypatch.setattr(ref_fetch, "promote_partial", fails)
    with pytest.raises(RuntimeError, match="injected"):
        _force_replace(tmp_path, HANDLE, _changed())
    assert fasta.is_file() and derived.content_digest(release) == old
    assert _hidden(release.parent) == []


def test_a_forced_refresh_that_fails_while_staging_keeps_the_install(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)
    old = derived.content_digest(release)

    def fails(*_a, **_k):
        raise OSError("injected failure while writing the annotation")

    monkeypatch.setattr(ref_fetch, "save_annotation", fails)
    with pytest.raises(OSError, match="injected"):
        _force_replace(tmp_path, HANDLE, _changed())
    assert derived.content_digest(release) == old and (release / "annotation").is_dir()
    assert _hidden(release.parent) == []


# ── The lock without fcntl ─────────────────────────────────────────────────────────


def _within(seconds: float, fn) -> object:
    out: list = []
    worker = threading.Thread(target=lambda: out.append(fn()), daemon=True)
    worker.start()
    worker.join(seconds)
    assert out, f"{fn} did not return within {seconds} s (a deadlock?)"
    return out[0]


def test_nested_release_locks_do_not_deadlock_without_fcntl(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)
    monkeypatch.setattr(locks, "_fcntl", None)
    assert _within(20, lambda: derived.intron_chains(release)).is_file()
    assert _within(20, lambda: derived.genome_fasta(release)).is_file()

    def nested():
        with release_lock(release, shared=True):
            with release_lock(release, shared=True):
                return derived.content_digest(release)

    assert _within(20, nested) == derived.content_digest(release)


def test_the_fallback_lock_is_a_readers_writer_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(locks, "_fcntl", None)
    path = tmp_path / "x.lock"
    with locks.file_lock(path, shared=True):
        with locks.file_lock(path, shared=True, wait=False):
            pass
        with pytest.raises(LockHeld):
            with locks.file_lock(path, shared=False, wait=False):
                pass
    with locks.file_lock(path, shared=False):
        with pytest.raises(LockHeld):
            with locks.file_lock(path, shared=True, wait=False):
                pass


@pytest.mark.skipif(not _have_minimap2(), reason="minimap2 not on PATH")
def test_an_index_builds_without_fcntl(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)
    monkeypatch.setattr(locks, "_fcntl", None)
    assert _within(60, lambda: derived.minimap2_index(release, threads=1)).is_file()


# ── Locks outlive what they guard ──────────────────────────────────────────────────


def test_locks_live_outside_the_releases_and_survive_their_removal(cache, tmp_path):
    release = _install(tmp_path)
    lock = release_lock_path(release)
    assert release.parent not in lock.parents and lock.parent.parent.name == ".locks"
    with release_lock(release, shared=True):
        pass
    inode = lock.stat().st_ino
    remove_release(parse_handle(HANDLE))
    assert not release.parent.exists()
    assert lock.is_file() and lock.stat().st_ino == inode


def test_a_reader_that_waited_out_a_removal_is_told(cache, tmp_path):
    release = _install(tmp_path)
    seen: list[BaseException] = []
    with release_lock(release, shared=False):

        def reader():
            try:
                with release_lock(release, shared=True):
                    pass
            except BaseException as exc:  # noqa: BLE001
                seen.append(exc)

        worker = threading.Thread(target=reader)
        worker.start()
        time.sleep(0.2)
        shutil.rmtree(release)
    worker.join(10)
    assert seen and isinstance(seen[0], ReferenceNotInstalledError)


def test_removing_an_organism_waits_for_an_install_and_removes_it_too(cache, tmp_path):
    _install(tmp_path)
    started = threading.Event()
    removed: list = []
    new = parse_handle(OTHER)
    with acquire_fetch_lock(new):
        worker = threading.Thread(
            target=lambda: (started.set(), removed.append(remove_organism_all_releases("testus_organismus")))
        )
        worker.start()
        started.wait(5)
        time.sleep(0.5)
        # The removal waits for the install in progress...
        assert not removed
        (cache / "testus_organismus" / new.release_slug()).mkdir()
    worker.join(20)
    # ...and lists the releases only once it holds the organism, so the
    # install it waited for is removed with the rest.
    assert removed and {r.handle for r in removed[0]} == {HANDLE, OTHER}
    assert not (cache / "testus_organismus").exists()


# ── derived/ entries are checked ───────────────────────────────────────────────────


def _flip_base(path: Path, *, keep_mtime: bool) -> None:
    st = path.stat()
    data = bytearray(path.read_bytes())
    at = data.index(b"\n") + 5
    data[at] = ord("G") if data[at] != ord("G") else ord("C")
    path.write_bytes(bytes(data))
    if keep_mtime:
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def test_a_damaged_fasta_is_refused_and_validate_names_it(cache, tmp_path):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    _flip_base(fasta, keep_mtime=False)
    with pytest.raises(derived.DerivedEntryDamaged, match="genome.fa"):
        derived.genome_fasta(release)
    with pytest.raises(derived.DerivedEntryDamaged):
        derived.minimap2_index(release, threads=1)
    failures, _ = derived.validate_derived(release)
    assert any("genome.fa" in f for f in failures)


def test_validate_finds_an_edit_that_kept_its_mtime(cache, tmp_path):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    _flip_base(fasta, keep_mtime=True)
    failures, _ = derived.validate_derived(release)
    assert any("genome.fa" in f and "bytes" in f for f in failures)


@pytest.mark.parametrize("victim", ["genome.fa.fai", "genome.fa"])
def test_a_missing_payload_is_refused(cache, tmp_path, victim):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    (fasta.parent / victim).unlink()
    with pytest.raises(derived.DerivedEntryDamaged, match="missing"):
        derived.genome_fasta(release)
    assert derived.validate_derived(release)[0]


def test_an_unchanged_copy_is_trusted_after_one_full_check(cache, tmp_path):
    release = _install(tmp_path)
    fasta = derived.genome_fasta(release)
    os.utime(fasta, ns=(fasta.stat().st_atime_ns, fasta.stat().st_mtime_ns + 10**9))
    assert derived.genome_fasta(release) == fasta  # same bytes: hashed once, accepted
    held = derived._read_identities(release)
    assert any(k.startswith("entry:genome_fasta-") for k in held)


def test_the_fasta_is_checked_as_written(cache, tmp_path, monkeypatch):
    """A writer that diverges from the genome is caught by reading back the
    FASTA it wrote, not by hashing the source again."""
    release = _install(tmp_path)
    real = derived._iter_contig_bytes
    calls = {"n": 0}

    def wrong_once(genome_dir):
        calls["n"] += 1
        for name, length, seq in real(genome_dir):
            if calls["n"] == 1 and name == "chr2":
                seq = b"T" + bytes(seq[1:])
            yield name, length, seq

    monkeypatch.setattr(derived, "_iter_contig_bytes", wrong_once)
    with pytest.raises(derived.GenomeContentMismatch, match="FASTA written"):
        derived.genome_fasta(release)
    assert not any(e.finished for e in derived.list_derived(release))


@pytest.mark.skipif(not _have_minimap2(), reason="minimap2 not on PATH")
def test_a_substituted_two_part_index_is_refused(cache, tmp_path):
    release = _install(tmp_path)
    mmi = derived.minimap2_index(release, threads=1)
    record = derived.stages.read_json(mmi.parent / "record.json")
    assert record["n_parts"] == 1
    fasta = derived.genome_fasta(release)
    two = tmp_path / "two.mmi"
    done = subprocess.run(
        ["minimap2", "-x", "splice", "-I", "5k", "-d", str(two), str(fasta)],
        capture_output=True, text=True, check=True,
    )
    assert derived.minimap2_index_parts(done.stderr) >= 2
    shutil.copyfile(two, mmi)
    with pytest.raises(derived.DerivedEntryDamaged, match="genome.mmi"):
        derived.minimap2_index(release, threads=1)
    assert any("genome.mmi" in f for f in derived.validate_derived(release)[0])


def test_an_index_of_several_parts_is_not_published(cache, tmp_path, monkeypatch):
    release = _install(tmp_path)
    monkeypatch.setattr(derived, "minimap2_index_flags", lambda _n: ("-I", "5k"))
    if not _have_minimap2():
        pytest.skip("minimap2 not on PATH")
    with pytest.raises(RuntimeError, match="parts"):
        derived.minimap2_index(release, threads=1)
    assert not any(e.name == "minimap2" and e.finished for e in derived.list_derived(release))


# ── An import is whole or refused ──────────────────────────────────────────────────


def _pointers(root: Path) -> tuple:
    org = root / "testus_organismus"
    current = org / "current"
    return (
        read_defaults(root).get("testus_organismus"),
        os.readlink(current) if current.is_symlink() else None,
    )


def _copy_elsewhere(release: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "elsewhere" / "testus_organismus" / release.name
    shutil.copytree(release, dst, ignore=shutil.ignore_patterns("derived"))
    return dst


def test_an_import_missing_its_declared_protein_is_refused(cache, tmp_path, monkeypatch):
    prot = tmp_path / "p.faa"
    prot.write_text(">p1\nMKV\n")
    release = install_local_release(parse_handle(HANDLE), protein_fasta=prot)
    src = _copy_elsewhere(release, tmp_path)
    (src / "protein.faa").unlink()
    target = tmp_path / "refs2"
    _install_target(target, monkeypatch)
    before = _pointers(target)
    with pytest.raises(ValueError, match="proteome"):
        install_release_copy(src)
    assert not (target / "testus_organismus" / release.name).exists()
    assert _pointers(target) == before


def _install_target(target: Path, monkeypatch) -> None:
    """A second cache holding another release of the organism, as default."""
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(target))
    prot = target.parent / "q.faa"
    prot.write_text(">q1\nMKVL\n")
    install_local_release(parse_handle(OTHER), protein_fasta=prot)
    assert _pointers(target)[0] is not None


@pytest.mark.parametrize("victim", ["genome/contigs.parquet", "genome/sequences.parquet", "annotation/features.parquet"])
def test_an_import_missing_a_genome_or_annotation_file_is_refused(cache, tmp_path, monkeypatch, victim):
    release = _install(tmp_path)
    src = _copy_elsewhere(release, tmp_path)
    (src / victim).unlink()
    target = tmp_path / "refs2"
    _install_target(target, monkeypatch)
    before = _pointers(target)
    with pytest.raises(ValueError, match="not a whole install"):
        install_release_copy(src)
    assert not (target / "testus_organismus" / release.name).exists()
    assert _pointers(target) == before


def test_an_import_of_metadata_alone_is_refused(cache, tmp_path, monkeypatch):
    prot = tmp_path / "p.faa"
    prot.write_text(">p1\nMKV\n")
    release = install_local_release(parse_handle(HANDLE), protein_fasta=prot)
    src = _copy_elsewhere(release, tmp_path)
    (src / "protein.faa").unlink()
    meta = src / "meta.toml"
    meta.write_text(meta.read_text().replace("has_proteome = true", "has_proteome = false"))
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs2"))
    with pytest.raises(ValueError, match="metadata alone|digest"):
        install_release_copy(src)


def test_an_import_whose_annotation_does_not_close_into_its_genome_is_refused(cache, tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    release = _install(tmp_path)
    src = _copy_elsewhere(release, tmp_path)
    features = pq.read_table(src / "annotation" / "features.parquet")
    i = features.schema.get_field_index("contig_id")
    features = features.set_column(i, "contig_id", pa.array([99] * features.num_rows, features.schema.field(i).type))
    pq.write_table(features, src / "annotation" / "features.parquet")
    monkeypatch.setenv("CONSTELLATION_REFERENCES_HOME", str(tmp_path / "refs2"))
    with pytest.raises(ValueError, match="annotation"):
        install_release_copy(src)


# ── A mapping binds its genome to the install ──────────────────────────────────────


def test_map_refuses_a_genome_of_another_install(cache, tmp_path, monkeypatch):
    from constellation.sequencing.align import map as align_map

    _install(tmp_path)
    _install(tmp_path, OTHER, _changed())
    monkeypatch.setattr(align_map, "_map_streaming", lambda _d, mmi, **_k: mmi)
    other_genome = Reference.open(OTHER).load_genome()
    with pytest.raises(derived.GenomeContentMismatch):
        align_map.map_to_genome(
            tmp_path, other_genome, output_dir=tmp_path / "o", threads=1, reference=Reference.open(HANDLE)
        )


def test_map_refuses_a_genome_loaded_before_its_install_was_replaced(cache, tmp_path, monkeypatch):
    from constellation.sequencing.align import map as align_map

    _install(tmp_path)
    ref = Reference.open(HANDLE)
    genome = ref.load_genome()
    _force_replace(tmp_path, HANDLE, _changed())
    monkeypatch.setattr(align_map, "_map_streaming", lambda _d, mmi, **_k: mmi)
    with pytest.raises(derived.GenomeContentMismatch):
        align_map.map_to_genome(tmp_path, genome, output_dir=tmp_path / "o", threads=1, reference=ref)


def test_an_in_memory_genome_has_the_install_digest(cache, tmp_path):
    release = _install(tmp_path)
    genome = Reference.open(HANDLE).load_genome()
    assert derived.genome_reference_digest(genome) == read_meta_toml(release)["sha256"]["genome_content"]


# ── Intron chains ──────────────────────────────────────────────────────────────────


def _features(rows: list[dict]) -> pa.Table:
    cols = {k: [r.get(k) for r in rows] for k in
            ("feature_id", "contig_id", "start", "end", "strand", "type", "name", "parent_id", "attributes_json")}
    return pa.table(
        {
            "feature_id": pa.array(cols["feature_id"], pa.int64()),
            "contig_id": pa.array(cols["contig_id"], pa.int64()),
            "start": pa.array(cols["start"], pa.int64()),
            "end": pa.array(cols["end"], pa.int64()),
            "strand": pa.array(cols["strand"], pa.string()),
            "type": pa.array(cols["type"], pa.string()),
            "name": pa.array(cols["name"], pa.string()),
            "parent_id": pa.array(cols["parent_id"], pa.int64()),
            "attributes_json": pa.array(cols["attributes_json"], pa.string()),
        }
    )


def test_exons_on_another_contig_or_strand_than_their_transcript_are_flagged():
    t = _features(
        [
            {"feature_id": 1, "contig_id": 0, "start": 0, "end": 500, "strand": "+", "type": "mRNA"},
            {"feature_id": 2, "contig_id": 1, "start": 10, "end": 50, "strand": "-", "type": "exon", "parent_id": 1},
            {"feature_id": 3, "contig_id": 1, "start": 90, "end": 120, "strand": "-", "type": "exon", "parent_id": 1},
            {"feature_id": 4, "contig_id": 0, "start": 0, "end": 500, "strand": "+", "type": "mRNA"},
            {"feature_id": 5, "contig_id": 0, "start": 10, "end": 50, "strand": "-", "type": "exon", "parent_id": 4},
        ]
    )
    table, stats = derived.build_intron_chains(t)
    status = dict(zip(table["transcript_feature_id"].to_pylist(), table["chain_status"].to_pylist()))
    assert status == {1: "parent_mismatch", 4: "parent_mismatch"}
    assert stats["n_parent_mismatch"] == 2


def test_touching_and_empty_exons_are_flagged():
    t = _features(
        [
            {"feature_id": 1, "contig_id": 0, "start": 0, "end": 500, "strand": "+", "type": "mRNA"},
            {"feature_id": 2, "contig_id": 0, "start": 10, "end": 50, "strand": "+", "type": "exon", "parent_id": 1},
            {"feature_id": 3, "contig_id": 0, "start": 50, "end": 90, "strand": "+", "type": "exon", "parent_id": 1},
            {"feature_id": 4, "contig_id": 0, "start": 0, "end": 500, "strand": "+", "type": "mRNA"},
            {"feature_id": 5, "contig_id": 0, "start": 10, "end": 10, "strand": "+", "type": "exon", "parent_id": 4},
            {"feature_id": 6, "contig_id": 0, "start": 0, "end": 500, "strand": "+", "type": "mRNA"},
            {"feature_id": 7, "contig_id": 0, "start": 10, "end": 50, "strand": "+", "type": "exon", "parent_id": 6},
            {"feature_id": 8, "contig_id": 0, "start": 51, "end": 90, "strand": "+", "type": "exon", "parent_id": 6},
        ]
    )
    table, _ = derived.build_intron_chains(t)
    status = dict(zip(table["transcript_feature_id"].to_pylist(), table["chain_status"].to_pylist()))
    assert status == {1: "touching_exons", 4: "empty_exon", 6: "ok"}


def test_attributes_are_decoded_and_ids_never_collapse_to_a_shared_name():
    import json

    t = _features(
        [
            {"feature_id": 1, "contig_id": 0, "start": 0, "end": 900, "strand": "+", "type": "gene", "name": "g",
             "attributes_json": json.dumps({"Dbxref": ["GeneID:7"], "gene": "β-\"quoted\""})},
            {"feature_id": 2, "contig_id": 0, "start": 0, "end": 900, "strand": "+", "type": "mRNA", "name": "common",
             "parent_id": 1, "attributes_json": json.dumps({"ID": "rna-x"})},
            {"feature_id": 3, "contig_id": 0, "start": 0, "end": 100, "strand": "+", "type": "exon", "parent_id": 2},
            {"feature_id": 4, "contig_id": 0, "start": 0, "end": 900, "strand": "+", "type": "mRNA", "name": "common",
             "parent_id": 1},
            {"feature_id": 5, "contig_id": 0, "start": 0, "end": 200, "strand": "+", "type": "exon", "parent_id": 4},
            {"feature_id": 6, "contig_id": 0, "start": 0, "end": 900, "strand": "+", "type": "gene", "name": "h"},
            {"feature_id": 7, "contig_id": 0, "start": 0, "end": 900, "strand": "+", "type": "mRNA", "name": "common",
             "parent_id": 6, "attributes_json": json.dumps({"transcript_id": "NM_9.1"})},
            {"feature_id": 8, "contig_id": 0, "start": 0, "end": 300, "strand": "+", "type": "exon", "parent_id": 7},
        ]
    )
    table, stats = derived.build_intron_chains(t)
    rows = {r["transcript_feature_id"]: r for r in table.to_pylist()}
    assert rows[2]["transcript_id"] == "rna-x" and rows[2]["transcript_id_source"] == "ID"
    assert rows[4]["transcript_id"] == "feature:4" and rows[4]["transcript_id_source"] == "feature_id"
    assert rows[7]["transcript_id"] == "NM_9.1"
    assert {rows[k]["transcript_name"] for k in rows} == {"common"}
    assert len({rows[k]["transcript_id"] for k in rows}) == 3
    assert rows[2]["gene"] == 'β-"quoted"' and rows[2]["gene_id"] == "7"
    # A gene without a GeneID has no gene_id, and is grouped by its feature.
    assert rows[7]["gene_id"] is None and rows[7]["gene_key"] == 6 and rows[7]["gene_status"] == "feature_id"
    assert rows[2]["gene_key"] == rows[4]["gene_key"] == 1
    assert stats["n_transcript_id_from_feature"] == 1
