"""What is built from an installed reference, kept beside it.

An install gains ``<release>/derived/<name>-<key16>/``, one directory per
thing built from it, each made by :func:`core.stages.stamped_build` under a
key of everything it depends on (genome-frame.md §2.1):

``genome_fasta-<key>``
    ``genome.fa`` and ``genome.fa.fai``: the genome as plain FASTA, one line a
    contig, in the order of ``genome/contigs.parquet``. Keyed by the genome's
    content digest and this writer's version; the digest is computed again
    from the FASTA as written (through its ``.fai``) before it is published.
``minimap2-<key>``
    ``genome.mmi``: one whole-reference index (``-I`` above the genome's
    length, so never a multi-part one, §2.3; the parts minimap2 reports
    building are counted, and anything but one is refused). Keyed by the FASTA
    entry's key, minimap2's version and the SHA-256 of its binary, the preset
    and every indexing flag.
``intron_chains-<key>``
    ``intron_chains.parquet``: the annotation's transcripts as exon and intron
    chains (the decision table's REF1). Keyed by the annotation's SHA-256 and
    this builder's version.

The key is in the name because ``stamped_build`` refuses a second key at one
path: a changed parameter makes a new entry beside the old one, and nothing
here removes one.

**An entry's files are recorded.** Its ``record.json`` holds every file it
was published with: SHA-256, size and mtime. Reusing an entry checks each
file's size and mtime against that record (or a later identity a full check
confirmed, kept in ``identities.json``); a file whose identity changed is
hashed in full and compared. A missing or altered file makes the entry
damaged (:class:`DerivedEntryDamaged`): it is refused, never reused and never
rebuilt in place (nothing here removes what readers may hold), and
``reference validate`` names it, hashing every file.

**The content digest** (:func:`genome_content_digest`) is SHA-256 over each
contig's name, length and sequence, in stored order. It identifies the
sequence, not a file's formatting, so a genome re-written with other row
groups keeps it, and an in-memory :class:`GenomeReference` gives the same
digest (:func:`genome_reference_digest`). It is computed when a genome is
installed and kept in ``meta.toml`` (``[sha256] genome_content``). Reading it
back is checked against a fast identity of the genome's files (size and mtime,
kept in ``derived/identities.json``): while the identity holds the recorded
digest is trusted, and once it changes the content is hashed again and
compared. An install from before the digest gets it computed once and kept in
``identities.json``; its ``meta.toml`` is never rewritten.

**Locks.** Each public function here takes the release lock shared
(:func:`handle.release_lock`) once, at its boundary, so the release cannot be
removed or replaced while it reads; what it calls underneath are the
``*_locked`` forms, which assume it held and take nothing. A caller that
already holds the lock across several steps (a mapping) calls the ``*_locked``
forms itself.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core import stages
from constellation.core.locks import file_lock
from constellation.sequencing.reference.handle import read_meta_toml, release_lock

__all__ = [
    "DERIVED_DIRNAME",
    "GENE_LIKE_TYPES",
    "GENOME_CONTENT_KEY",
    "INTRON_CHAIN_TABLE",
    "DerivedEntry",
    "DerivedEntryDamaged",
    "GenomeContentMismatch",
    "ReadOnlyReference",
    "annotation_digest",
    "content_digest",
    "derived_bytes",
    "genome_content_digest",
    "genome_fasta",
    "genome_reference_digest",
    "intron_chains",
    "list_derived",
    "minimap2_index",
    "minimap2_index_flags",
    "minimap2_index_locked",
    "validate_derived",
    "verify_entry",
    "CHAIN_STATUSES",
    "annotation_digest_locked",
    "content_digest_locked",
    "genome_fasta_locked",
    "intron_chains_locked",
    "minimap2_index_parts",
]

DERIVED_DIRNAME = "derived"
GENOME_CONTENT_KEY = "genome_content"
_IDENTITIES = "identities.json"
_RECORD = "record.json"

#: Versions of what each entry's builder writes. A change to a builder's
#: output bumps its version, so the entry is built again under a new key.
GENOME_FASTA_VERSION = 1
MINIMAP2_INDEX_VERSION = 1
INTRON_CHAINS_VERSION = 2

_DIGEST_TAG = b"constellation.genome_content.v1\x00"


class GenomeContentMismatch(RuntimeError):
    """The genome's content is not the content its install recorded."""


class DerivedEntryDamaged(RuntimeError):
    """A ``derived/`` entry's files are not the ones it was published with."""


class ReadOnlyReference(OSError):
    """``derived/`` cannot be written (or its lock taken) in this install."""


def _release_dir(reference) -> Path:
    return Path(getattr(reference, "release_dir", reference))


def _derived_root(release_dir: Path) -> Path:
    return release_dir / DERIVED_DIRNAME


def _read_only(exc: OSError) -> bool:
    return exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM)


def _sha256_file(path: Path) -> str:
    return stages.file_sha256(path)


# ──────────────────────────────────────────────────────────────────────
# The genome's content
# ──────────────────────────────────────────────────────────────────────


def _string_view(array: pa.Array, row: int) -> memoryview:
    """Row ``row`` of a string array as bytes, without a Python string."""
    offsets_dtype = np.int64 if pa.types.is_large_string(array.type) else np.int32
    _validity, offsets_buf, data_buf = array.buffers()
    offsets = np.frombuffer(offsets_buf, dtype=offsets_dtype)
    lo = int(offsets[array.offset + row])
    hi = int(offsets[array.offset + row + 1])
    return memoryview(data_buf)[lo:hi] if data_buf is not None else memoryview(b"")


def _iter_contig_bytes(genome_dir: Path) -> Iterator[tuple[str, int, memoryview]]:
    """``(name, length, sequence bytes)`` per contig, in the order of
    ``contigs.parquet``, reading ``sequences.parquet`` a row group at a time
    (the writer puts one contig in each) without decoding a sequence into a
    Python string."""
    contigs = pq.read_table(genome_dir / "contigs.parquet", columns=["contig_id", "name", "length"])
    seq_file = pq.ParquetFile(genome_dir / "sequences.parquet")
    where: dict[int, tuple[int, int]] = {}
    for rg in range(seq_file.num_row_groups):
        ids = seq_file.read_row_group(rg, columns=["contig_id"]).column(0).to_numpy()
        for row, cid in enumerate(ids.tolist()):
            if cid in where:
                raise ValueError(f"{genome_dir}: contig_id {cid} has two sequences")
            where[cid] = (rg, row)
    held_rg, held = -1, None
    for cid, name, length in zip(
        contigs.column("contig_id").to_pylist(),
        contigs.column("name").to_pylist(),
        contigs.column("length").to_pylist(),
        strict=True,
    ):
        if cid not in where:
            raise ValueError(f"{genome_dir}: contig {name!r} (id {cid}) has no sequence")
        rg, row = where[cid]
        if rg != held_rg:
            column = seq_file.read_row_group(rg, columns=["sequence"]).column(0)
            held = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
            held_rg = rg
        assert held is not None
        seq = _string_view(held, row)
        if len(seq) != int(length):
            raise ValueError(
                f"{genome_dir}: contig {name!r} records length {length} but holds {len(seq)} bases"
            )
        yield name, int(length), seq


def _iter_genome_bytes(genome) -> Iterator[tuple[str, int, memoryview]]:
    """The same as :func:`_iter_contig_bytes` for an in-memory
    :class:`GenomeReference`: its contigs in their table's order."""
    contigs = genome.contigs
    sequences = genome.sequences
    where: dict[int, tuple[int, int]] = {}
    chunks = sequences.column("sequence").chunks
    ids = pc.cast(sequences.column("contig_id"), pa.int64()).to_numpy() if sequences.num_rows else np.zeros(0, np.int64)
    # Each contig's (chunk, row) in the sequence column.
    bounds = np.cumsum([0] + [len(c) for c in chunks])
    for i, cid in enumerate(ids.tolist()):
        if cid in where:
            raise ValueError(f"contig_id {cid} has two sequences")
        k = int(np.searchsorted(bounds, i, side="right") - 1)
        where[cid] = (k, i - int(bounds[k]))
    for cid, name, length in zip(
        contigs.column("contig_id").to_pylist(),
        contigs.column("name").to_pylist(),
        contigs.column("length").to_pylist(),
        strict=True,
    ):
        if cid not in where:
            raise ValueError(f"contig {name!r} (id {cid}) has no sequence")
        k, row = where[cid]
        seq = _string_view(chunks[k], row)
        if len(seq) != int(length):
            raise ValueError(f"contig {name!r} records length {length} but holds {len(seq)} bases")
        yield name, int(length), seq


def _digest_of(contigs: Iterable[tuple[str, int, memoryview | bytes]]) -> str:
    h = hashlib.sha256(_DIGEST_TAG)
    for name, length, seq in contigs:
        raw = name.encode("utf-8")
        h.update(struct.pack("<Q", len(raw)))
        h.update(raw)
        h.update(struct.pack("<Q", length))
        h.update(seq)
    return h.hexdigest()


def genome_content_digest(genome_dir: Path | str) -> str:
    """SHA-256 over each contig's name, length and sequence, in stored order.

    Each contig contributes its name's UTF-8 length and bytes, then its
    length, then its bases, the lengths as 8-byte little-endian integers, so
    no two genomes give the same byte stream. The bases are hashed as stored
    (soft-masking kept). One pass, one contig in memory at a time."""
    return _digest_of(_iter_contig_bytes(Path(genome_dir)))


def genome_reference_digest(genome) -> str:
    """:func:`genome_content_digest` of an in-memory
    :class:`GenomeReference`, by the same encoding: a genome loaded from an
    install gives the install's digest."""
    return _digest_of(_iter_genome_bytes(genome))


def _fasta_content_digest(fasta: Path, fai: Path) -> tuple[str, int]:
    """``(content digest, n_contigs)`` of a one-line-a-contig FASTA read
    through its ``.fai``: each record's header and newline checked where the
    index places them, and nothing in the file outside its records."""
    entries = []
    for line in fai.read_text(encoding="utf-8").splitlines():
        name, length, offset, linebases, linewidth = line.split("\t")
        entries.append((name, int(length), int(offset), int(linebases), int(linewidth)))
    size = fasta.stat().st_size

    def records() -> Iterator[tuple[str, int, bytes]]:
        end = 0
        with open(fasta, "rb") as fh:
            for name, length, offset, linebases, linewidth in entries:
                head = f">{name}\n".encode("utf-8")
                if offset - len(head) != end:
                    raise ValueError(f"{fasta}: record {name!r} does not follow the one before it")
                if linebases != max(length, 1) or linewidth != linebases + 1:
                    raise ValueError(f"{fasta}.fai: {name!r} is not one line")
                fh.seek(offset - len(head))
                if fh.read(len(head)) != head:
                    raise ValueError(f"{fasta}: no header {head!r} where its index places it")
                seq = fh.read(length)
                if len(seq) != length or fh.read(1) != b"\n":
                    raise ValueError(f"{fasta}: record {name!r} is not {length} bases and a newline")
                end = offset + length + 1
                yield name, length, seq
        if end != size:
            raise ValueError(f"{fasta}: {size - end} bytes after its last indexed record")

    return _digest_of(records()), len(entries)


def _relative_identity(root: Path, paths: list[Path]) -> list[str]:
    """``relpath:size:mtime_ns`` per file: an identity that survives the
    rename of the release directory into place."""
    out = []
    for path in sorted(paths):
        rel = path.relative_to(root).as_posix()
        try:
            st = path.stat()
        except OSError:
            out.append(f"{rel}:missing")
        else:
            out.append(f"{rel}:{st.st_size}:{st.st_mtime_ns}")
    return out


def _genome_files(release_dir: Path) -> list[Path]:
    genome = release_dir / "genome"
    return [genome / "contigs.parquet", genome / "sequences.parquet"]


def _annotation_files(release_dir: Path) -> list[Path]:
    annotation = release_dir / "annotation"
    return sorted(p for p in annotation.iterdir() if p.is_file()) if annotation.is_dir() else []


def _read_identities(release_dir: Path) -> dict:
    rec = stages.read_json(_derived_root(release_dir) / _IDENTITIES)
    return rec if isinstance(rec, dict) else {}


def _record_identity(release_dir: Path, name: str, identity: list[str], digest: str) -> None:
    root = _derived_root(release_dir)
    root.mkdir(parents=True, exist_ok=True)
    with file_lock(root / f".{_IDENTITIES}.lock"):
        rec = _read_identities(release_dir)
        rec[name] = {"identity": identity, "sha256": digest}
        stages.write_json(root / _IDENTITIES, rec, indent=2, sort_keys=True)


def _try_record_identity(release_dir: Path, name: str, identity: list[str], digest: str) -> None:
    try:
        _record_identity(release_dir, name, identity, digest)
    except OSError as exc:
        if not _read_only(exc):
            raise


def seed_identities(release_dir: Path, *, genome_content: str | None) -> None:
    """Record the digests an install just computed, so its first use does not
    hash them again (called on a staged install before it is renamed into
    place; the identities are relative, so they survive the rename)."""
    if genome_content is not None:
        _record_identity(
            release_dir,
            GENOME_CONTENT_KEY,
            _relative_identity(release_dir, _genome_files(release_dir)),
            genome_content,
        )


def _cached_digest(release_dir: Path, name: str, files: list[Path], compute) -> tuple[str, bool]:
    """``(digest, computed_now)``: the digest recorded for ``files`` while
    their identity holds, else ``compute()``, recorded when ``derived/`` can be
    written."""
    identity = _relative_identity(release_dir, files)
    held = _read_identities(release_dir).get(name)
    if isinstance(held, dict) and held.get("identity") == identity and held.get("sha256"):
        return str(held["sha256"]), False
    digest = compute()
    _try_record_identity(release_dir, name, identity, digest)
    return digest, True


def content_digest(reference) -> str:
    """The genome's content digest, checked against what the install recorded.

    Trusted without hashing while the genome's files keep the identity they
    had when it was last hashed. A digest in ``meta.toml`` that the content
    no longer matches raises :class:`GenomeContentMismatch`: the genome was
    changed in place, and nothing built from it can be trusted."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return content_digest_locked(release_dir)


def content_digest_locked(release_dir: Path) -> str:
    """:func:`content_digest` with the release lock held by the caller."""
    release_dir = Path(release_dir)
    recorded = ((read_meta_toml(release_dir) or {}).get("sha256") or {}).get(GENOME_CONTENT_KEY)
    digest, _ = _cached_digest(
        release_dir,
        GENOME_CONTENT_KEY,
        _genome_files(release_dir),
        lambda: genome_content_digest(release_dir / "genome"),
    )
    if recorded is not None and recorded != digest:
        raise GenomeContentMismatch(
            f"{release_dir}: the genome's content digest is {digest}, but meta.toml records "
            f"{recorded}; the genome was changed after it was installed"
        )
    return digest


def annotation_digest(reference) -> str:
    """SHA-256 of the annotation bundle's files (names and bytes, in name
    order), cached by their identity like the content digest."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return annotation_digest_locked(release_dir)


def annotation_digest_locked(release_dir: Path) -> str:
    """:func:`annotation_digest` with the release lock held by the caller."""
    release_dir = Path(release_dir)

    def compute() -> str:
        h = hashlib.sha256(b"constellation.annotation_files.v1\x00")
        for path in _annotation_files(release_dir):
            h.update(path.name.encode("utf-8") + b"\x00")
            h.update(stages.file_sha256(path).encode("ascii"))
        return h.hexdigest()

    if not _annotation_files(release_dir):
        raise FileNotFoundError(f"{release_dir}: no annotation")
    digest, _ = _cached_digest(release_dir, "annotation", _annotation_files(release_dir), compute)
    return digest


# ──────────────────────────────────────────────────────────────────────
# Entries
# ──────────────────────────────────────────────────────────────────────


def _entry_dir(release_dir: Path, name: str, key: str) -> Path:
    return _derived_root(release_dir) / f"{name}-{key[:16]}"


def _payload(directory: Path) -> list[Path]:
    """An entry's files, but its record and marker."""
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.name not in (_RECORD, stages.SUCCESS_MARKER)
    )


def _artifacts(directory: Path) -> dict[str, dict]:
    out = {}
    for path in _payload(directory):
        st = path.stat()
        out[path.relative_to(directory).as_posix()] = {
            "sha256": _sha256_file(path),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    return out


def verify_entry(entry: Path, *, full: bool = False) -> list[str]:
    """What is wrong with a finished entry's files: missing, unexpected,
    another size, or (hashed when its identity changed, or always with
    ``full``) other bytes than the record holds. Empty when it is whole."""
    entry = Path(entry)
    record = stages.read_json(entry / _RECORD)
    if not isinstance(record, dict) or not isinstance(record.get("artifacts"), dict):
        return ["record.json lists no files (an entry from before its files were recorded)"]
    artifacts: dict = record["artifacts"]
    problems = []
    release_dir = entry.parent.parent
    confirmed = _read_identities(release_dir)
    have = {p.relative_to(entry).as_posix() for p in _payload(entry)}
    for extra in sorted(have - set(artifacts)):
        problems.append(f"{extra}: not one of the files it was published with")
    for rel, want in sorted(artifacts.items()):
        path = entry / rel
        try:
            st = path.stat()
        except OSError:
            problems.append(f"{rel}: missing")
            continue
        if st.st_size != want.get("size"):
            problems.append(f"{rel}: {st.st_size} bytes, published with {want.get('size')}")
            continue
        identity = [f"{rel}:{st.st_size}:{st.st_mtime_ns}"]
        held = confirmed.get(f"entry:{entry.name}/{rel}")
        trusted = st.st_mtime_ns == want.get("mtime_ns") or (
            isinstance(held, dict) and held.get("identity") == identity and held.get("sha256") == want.get("sha256")
        )
        if trusted and not full:
            continue
        if _sha256_file(path) != want.get("sha256"):
            problems.append(f"{rel}: its bytes are not the ones it was published with")
        elif not trusted:
            # Same bytes under a new identity (copied, touched): remembered,
            # so the next use need not hash it again.
            _try_record_identity(release_dir, f"entry:{entry.name}/{rel}", identity, want["sha256"])
    return problems


def _checked(entry: Path) -> Path:
    problems = verify_entry(entry)
    if problems:
        raise DerivedEntryDamaged(
            f"{entry} is damaged ({'; '.join(problems)}); it is not used. Remove the directory "
            "and run again to build it afresh (`constellation reference validate` lists damaged entries)"
        )
    return entry


def _build(release_dir: Path, name: str, key: str, record: dict, build) -> Path:
    """``stamped_build`` of one entry, with a ``record.json`` beside its
    files saying what it was built from and what it holds; a finished entry is
    checked against that record before it is returned."""
    final = _entry_dir(release_dir, name, key)

    def run(tmp: Path) -> None:
        extra = build(tmp) or {}
        stages.write_json(
            tmp / _RECORD,
            {"name": name, "key": key, **record, **extra, "artifacts": _artifacts(tmp)},
            indent=2,
            sort_keys=True,
        )

    try:
        entry = stages.stamped_build(final, key, run)
    except OSError as exc:
        if _read_only(exc):
            raise ReadOnlyReference(exc.errno, f"cannot build {final.name} in {release_dir}: {exc.strerror}") from exc
        raise
    return _checked(entry)


def _genome_fasta_key(digest: str) -> str:
    return stages.stage_key(entry="genome_fasta", genome_content=digest, version=GENOME_FASTA_VERSION)


def genome_fasta(reference) -> Path:
    """``derived/genome_fasta-<key>/genome.fa``, built once per genome content.

    One line a contig, with a samtools-compatible ``.fai`` written beside it
    in the same pass, so :class:`core.io.faidx.FastaIndex` (and samtools) can
    fetch from it."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return genome_fasta_locked(release_dir)


def genome_fasta_locked(release_dir: Path) -> Path:
    """:func:`genome_fasta` with the release lock held by the caller."""
    release_dir = Path(release_dir)
    digest = content_digest_locked(release_dir)
    key = _genome_fasta_key(digest)

    def build(tmp: Path) -> dict:
        fasta, fai = tmp / "genome.fa", tmp / "genome.fa.fai"
        offset = 0
        with open(fasta, "wb") as fa, open(fai, "w", encoding="utf-8") as idx:
            for name, length, seq in _iter_contig_bytes(release_dir / "genome"):
                head = f">{name}\n".encode("utf-8")
                fa.write(head)
                offset += len(head)
                fa.write(seq)
                fa.write(b"\n")
                linebases = max(length, 1)
                idx.write(f"{name}\t{length}\t{offset}\t{linebases}\t{linebases + 1}\n")
                offset += length + 1
            fa.flush()
            os.fsync(fa.fileno())
        # What was written, read back through its index, must be the genome
        # asked for: the FASTA's own digest, not the source's again.
        written, n = _fasta_content_digest(fasta, fai)
        if written != digest:
            raise GenomeContentMismatch(
                f"{release_dir}: the FASTA written holds content {written}, not the genome's {digest}"
            )
        stages.write_json(tmp / "contigs.json", {"n_contigs": n}, indent=2)
        return {"fasta_content": written}

    entry = _build(
        release_dir,
        "genome_fasta",
        key,
        {"genome_content": digest, "version": GENOME_FASTA_VERSION},
        build,
    )
    return entry / "genome.fa"


def _genome_length(release_dir: Path) -> int:
    lengths = pq.read_table(release_dir / "genome" / "contigs.parquet", columns=["length"]).column(0)
    return int(pc.sum(lengths).as_py() or 0)


def minimap2_index_flags(genome_length: int) -> tuple[str, ...]:
    """The indexing flags of the one-part index: ``-I`` above the genome's
    length, so minimap2 loads the whole reference as one part (a multi-part
    index changes which alignments are primary, genome-frame.md §2.3)."""
    return ("-I", str(int(genome_length) + 1))


_INDEX_PART_RE = re.compile(r"loaded/built the index for \d+ target sequence")


def minimap2_index_parts(log_text: str) -> int:
    """How many index parts a minimap2 run reports building (one
    ``loaded/built the index`` line each)."""
    return len(_INDEX_PART_RE.findall(log_text))


def minimap2_index(reference, *, preset: str = "splice", threads: int = 4) -> Path:
    """``derived/minimap2-<key>/genome.mmi``: one whole-reference index.

    Keyed by the FASTA entry's key, minimap2's version and the SHA-256 of
    its binary, the preset and the indexing flags; ``threads`` changes how
    fast it is built, not what, and is not in the key. Published only when
    minimap2 reports one part, and its record holds the count; an entry that
    records any other count, or none, is refused."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return minimap2_index_locked(release_dir, preset=preset, threads=threads)


def minimap2_index_locked(release_dir: Path, *, preset: str = "splice", threads: int = 4) -> Path:
    """:func:`minimap2_index` with the release lock held by the caller."""
    from constellation.thirdparty.minimap2 import minimap2_identity

    release_dir = Path(release_dir)
    fasta = genome_fasta_locked(release_dir)
    fasta_key = stages.read_json(fasta.parent / _RECORD)["key"]
    tool = minimap2_identity()
    flags = minimap2_index_flags(_genome_length(release_dir))
    key = stages.stage_key(
        entry="minimap2",
        fasta=fasta_key,
        minimap2_version=tool.version,
        minimap2_sha256=tool.sha256,
        preset=preset,
        flags=list(flags),
        version=MINIMAP2_INDEX_VERSION,
    )

    def build(tmp: Path) -> dict:
        import subprocess

        cmd = [str(tool.path), *(("-x", preset) if preset else ()), *flags,
               "-t", str(int(threads)), "-d", str(tmp / "genome.mmi"), str(fasta)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        (tmp / "minimap2.log").write_text(done.stderr or "", encoding="utf-8")
        if done.returncode != 0:
            raise RuntimeError(f"minimap2 index build failed ({done.returncode}): {done.stderr[-2000:]}")
        parts = minimap2_index_parts(done.stderr or "")
        if parts != 1:
            raise RuntimeError(
                f"minimap2 built an index of {parts} parts from {fasta} (flags {' '.join(flags)}); "
                "only a one-part index is published (genome-frame.md §2.3)"
            )
        return {"n_parts": parts}

    entry = _build(
        release_dir,
        "minimap2",
        key,
        {
            "fasta_key": fasta_key,
            "minimap2_version": tool.version,
            "minimap2_sha256": tool.sha256,
            "preset": preset,
            "flags": list(flags),
            "version": MINIMAP2_INDEX_VERSION,
        },
        build,
    )
    n_parts = stages.read_json(entry / _RECORD).get("n_parts")
    if n_parts != 1:
        raise DerivedEntryDamaged(f"{entry} records an index of {n_parts!r} parts, not one; it is not used")
    return entry / "genome.mmi"


# ──────────────────────────────────────────────────────────────────────
# Intron chains (the decision table's REF1)
# ──────────────────────────────────────────────────────────────────────


#: Feature types that are genes for REF1: a transcript of one of these is a
#: gene of its own, and the nearest such ancestor is a transcript's gene.
GENE_LIKE_TYPES = frozenset(
    {
        "gene",
        "pseudogene",
        "ncRNA_gene",
        "V_gene_segment",
        "D_gene_segment",
        "J_gene_segment",
        "C_gene_segment",
    }
)

INTRON_CHAIN_TABLE = pa.schema(
    [
        pa.field("transcript_feature_id", pa.int64(), nullable=False),
        # The transcript's source id: its attributes' transcript_id, else an
        # ID a reader kept, else ``feature:<feature id>``; never its display
        # name, which transcripts may share. Not unique where the source
        # repeats one (a PAR copy): ties are broken by the feature id.
        pa.field("transcript_id", pa.string(), nullable=False),
        # 'transcript_id' | 'ID' | 'feature_id': where transcript_id came from.
        pa.field("transcript_id_source", pa.string(), nullable=False),
        # The display name (FEATURE_TABLE.name).
        pa.field("transcript_name", pa.string(), nullable=True),
        pa.field("transcript_type", pa.string(), nullable=False),
        # The gene to group by: its gene feature, or for a transcript with no
        # gene-like ancestor its own feature id (a gene of its own). Feature
        # ids are unique within an annotation, so the two never collide.
        pa.field("gene_key", pa.int64(), nullable=False),
        # The gene feature (joinable with the read vote's gene_id, which is a
        # gene feature id); null when the transcript has no gene-like ancestor.
        pa.field("gene_feature_id", pa.int64(), nullable=True),
        # The gene's source id: NCBI GeneID (Dbxref), else a gene_id
        # attribute; null when it has neither, or no gene.
        pa.field("gene_id", pa.string(), nullable=True),
        pa.field("gene", pa.string(), nullable=True),
        # 'gene_id' | 'feature_id' | 'unresolved' (REF1)
        pa.field("gene_status", pa.string(), nullable=False),
        pa.field("contig_id", pa.int64(), nullable=False),
        pa.field("strand", pa.string(), nullable=False),
        # The span of its blocks, 0-based half-open.
        pa.field("start", pa.int64(), nullable=False),
        pa.field("end", pa.int64(), nullable=False),
        pa.field("n_exons", pa.int32(), nullable=False),
        # Its exons sorted by start: the blocks.
        pa.field("exon_starts", pa.list_(pa.int64()), nullable=False),
        pa.field("exon_ends", pa.list_(pa.int64()), nullable=False),
        # 'ok', or why its exons do not make one chain on its own contig and
        # strand (first that applies): 'mixed_contig' / 'mixed_strand' (exons
        # on several), 'parent_mismatch' (exons on another contig or strand
        # than the transcript), 'empty_exon' (a block of no length),
        # 'overlapping_exons', 'touching_exons' (an intron of no length).
        # Only 'ok' chains are classified against (decision table REF1).
        pa.field("chain_status", pa.string(), nullable=False),
    ],
    metadata={b"schema_name": b"IntronChainTable"},
)

#: ``chain_status`` values, in the order they are decided.
CHAIN_STATUSES = (
    "mixed_contig",
    "mixed_strand",
    "parent_mismatch",
    "empty_exon",
    "overlapping_exons",
    "touching_exons",
    "ok",
)


def _decoded(values: list[str | None]) -> list[dict]:
    """Each row's ``attributes_json`` as a dict (``{}`` where null or not an
    object): decoded as JSON, so escapes and any serialization read right."""
    out = []
    for v in values:
        if not v:
            out.append({})
            continue
        try:
            d = json.loads(v)
        except ValueError:
            d = {}
        out.append(d if isinstance(d, dict) else {})
    return out


def _first_str(value) -> str | None:
    if isinstance(value, list):
        value = value[0] if value else None
    return value if isinstance(value, str) and value != "" else None


def _gene_source_id(attrs: dict) -> str | None:
    dbxref = attrs.get("Dbxref")
    items = dbxref if isinstance(dbxref, list) else (dbxref.split(",") if isinstance(dbxref, str) else [])
    for item in items:
        if isinstance(item, str) and item.startswith("GeneID:") and len(item) > 7:
            return item[7:]
    return _first_str(attrs.get("gene_id"))


def build_intron_chains(features: pa.Table, attributes: pa.Table | None = None) -> tuple[pa.Table, dict]:
    """A ``FEATURE_TABLE``'s transcripts as ``INTRON_CHAIN_TABLE`` rows, and
    counts of what was set aside.

    A transcript is every feature that is the parent of exon features (REF1);
    an exon with no parent belongs to none and is counted. Its gene is itself
    when it is gene-like, else its nearest gene-like ancestor, else none
    (``gene_status = 'unresolved'``, and its ``gene_key`` its own feature id).

    ``attributes`` (``feature_id, attributes_json``) supplies the attributes
    when ``features`` was read without them; it need hold only the rows that
    can be transcripts or genes (never exons), which is how
    :func:`intron_chains` keeps an annotation's exon attributes out of
    memory."""
    cols = ["feature_id", "contig_id", "start", "end", "strand", "type", "name", "parent_id"]
    if attributes is None:
        attributes = features.select(["feature_id", "attributes_json"])
    features = features.select(cols)
    if attributes.schema.field("attributes_json").type != pa.string():
        attributes = attributes.set_column(1, "attributes_json", pc.cast(attributes["attributes_json"], pa.string()))
    for name, typ in (("name", pa.string()), ("strand", pa.string()),
                      ("type", pa.string()), ("parent_id", pa.int64())):
        i = features.schema.get_field_index(name)
        if features.schema.field(i).type != typ:
            features = features.set_column(i, name, pc.cast(features[name], typ))
    is_exon = pc.equal(features["type"], "exon")
    exons = features.filter(is_exon).select(["parent_id", "contig_id", "start", "end", "strand"])
    n_orphan = int(pc.sum(pc.is_null(exons["parent_id"])).as_py() or 0)
    exons = exons.filter(pc.is_valid(exons["parent_id"]))
    exons = exons.sort_by([("parent_id", "ascending"), ("start", "ascending"), ("end", "ascending")])
    parent = exons["parent_id"].to_numpy()
    if len(parent) == 0:
        return INTRON_CHAIN_TABLE.empty_table(), {"n_transcripts": 0, "n_orphan_exons": n_orphan}
    bounds = np.flatnonzero(np.diff(parent)) + 1
    first = np.concatenate([[0], bounds])
    offsets = np.concatenate([first, [len(parent)]]).astype(np.int32)
    tx_ids = parent[first]
    starts = exons["start"].to_numpy()
    ends = exons["end"].to_numpy()
    contig = exons["contig_id"].to_numpy()
    strand_vocab = pa.array(["+", "-", "."])
    strand_codes = pc.fill_null(pc.index_in(exons["strand"], strand_vocab), -1).to_numpy(zero_copy_only=False)
    seg = np.repeat(np.arange(len(first)), np.diff(offsets))

    # The transcripts' own rows.
    fid = features["feature_id"].to_numpy()
    order = np.argsort(fid, kind="stable")
    sorted_fid = fid[order]

    def rows_for(ids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(sorted_fid, ids)
        pos = np.clip(pos, 0, len(sorted_fid) - 1)
        found = sorted_fid[pos] == ids
        return np.where(found, order[pos], -1)

    tx_rows = rows_for(tx_ids)
    missing = tx_rows < 0
    if missing.any():
        raise ValueError(f"{int(missing.sum())} exon parent(s) are not features of the annotation")
    all_contig = features["contig_id"].to_numpy()
    all_strand = pc.fill_null(pc.index_in(features["strand"], strand_vocab), -1).to_numpy(zero_copy_only=False)
    tx_contig = all_contig[tx_rows]
    tx_strand = all_strand[tx_rows]

    # Per transcript: one contig and strand, its own; blocks of some length,
    # neither overlapping nor touching (an intron has a length too).
    def any_per(mask_pairs: np.ndarray) -> np.ndarray:
        out = np.zeros(len(first), bool)
        np.logical_or.at(out, seg[1:][same], mask_pairs)
        return out

    same = seg[1:] == seg[:-1]
    mixed_contig = any_per(contig[1:][same] != contig[:-1][same])
    mixed_strand = any_per(strand_codes[1:][same] != strand_codes[:-1][same])
    parent_mismatch = np.zeros(len(first), bool)
    np.logical_or.at(parent_mismatch, seg, (contig != tx_contig[seg]) | (strand_codes != tx_strand[seg]))
    empty = np.zeros(len(first), bool)
    np.logical_or.at(empty, seg, ends <= starts)
    overlapping = any_per(starts[1:][same] < ends[:-1][same])
    touching = any_per(starts[1:][same] == ends[:-1][same])
    span_start = np.minimum.reduceat(starts, first)
    span_end = np.maximum.reduceat(ends, first)

    types = features["type"].combine_chunks() if isinstance(features["type"], pa.ChunkedArray) else features["type"]
    gene_like = pc.is_in(types, pa.array(sorted(GENE_LIKE_TYPES))).to_numpy(zero_copy_only=False)
    parent_all = features["parent_id"].to_numpy(zero_copy_only=False)
    parent_all = np.where(pc.is_null(features["parent_id"]).to_numpy(zero_copy_only=False), -1, parent_all)
    parent_rows = np.full(len(fid), -1, np.int64)
    has_parent = parent_all >= 0
    if has_parent.any():
        parent_rows[has_parent] = rows_for(parent_all[has_parent].astype(fid.dtype))

    # Walk up from each transcript to its nearest gene-like ancestor (itself
    # first). Depth is bounded by the annotation's; a cycle is refused.
    gene_row = np.full(len(tx_rows), -1, np.int64)
    current = tx_rows.copy()
    for _ in range(64):
        live = (gene_row < 0) & (current >= 0)
        if not live.any():
            break
        hit = live & gene_like[np.where(current >= 0, current, 0)]
        gene_row[hit] = current[hit]
        step = live & ~hit
        current[step] = parent_rows[current[step]]
        current[~step] = -1
    else:
        raise ValueError("the annotation's parent links do not end (a cycle?)")

    att_fid = attributes["feature_id"].to_numpy()
    att_order = np.argsort(att_fid, kind="stable")
    att_sorted = att_fid[att_order]
    att_values = attributes["attributes_json"].combine_chunks()

    def attrs_of(rows: np.ndarray) -> list[dict]:
        if not len(att_sorted):
            return [{} for _ in rows]
        ids = fid[rows]
        pos = np.clip(np.searchsorted(att_sorted, ids), 0, len(att_sorted) - 1)
        found = att_sorted[pos] == ids
        taken = att_values.take(pa.array(att_order[pos])).to_pylist()
        return _decoded([v if ok else None for v, ok in zip(taken, found.tolist())])

    names = features["name"].combine_chunks()
    tx_take = pa.array(tx_rows)
    tx_attrs = attrs_of(tx_rows)
    transcript_id, id_source = [], []
    for f, attrs in zip(tx_ids.tolist(), tx_attrs):
        tid = _first_str(attrs.get("transcript_id"))
        if tid is not None:
            transcript_id.append(tid)
            id_source.append("transcript_id")
            continue
        tid = _first_str(attrs.get("ID"))
        if tid is not None:
            transcript_id.append(tid)
            id_source.append("ID")
            continue
        transcript_id.append(f"feature:{f}")
        id_source.append("feature_id")

    resolved = gene_row >= 0
    g_rows = np.where(resolved, gene_row, 0)
    g_attrs = attrs_of(g_rows)
    g_names = names.take(pa.array(g_rows)).to_pylist()
    gene_id, gene_name, gene_status = [], [], []
    for ok, attrs, display in zip(resolved.tolist(), g_attrs, g_names):
        if not ok:
            gene_id.append(None)
            gene_name.append(None)
            gene_status.append("unresolved")
            continue
        gid = _gene_source_id(attrs)
        gene_id.append(gid)
        gene_name.append(_first_str(attrs.get("gene")) or display)
        gene_status.append("gene_id" if gid is not None else "feature_id")
    gene_fid = fid[g_rows]
    gene_feature_id = pa.array(np.where(resolved, gene_fid, 0), pa.int64(), mask=~resolved)
    gene_key = np.where(resolved, gene_fid, tx_ids)

    chain_status = np.full(len(first), "ok", dtype=object)
    for flag, label in reversed(
        [
            (mixed_contig, "mixed_contig"),
            (mixed_strand, "mixed_strand"),
            (parent_mismatch, "parent_mismatch"),
            (empty, "empty_exon"),
            (overlapping, "overlapping_exons"),
            (touching, "touching_exons"),
        ]
    ):
        chain_status[flag] = label
    offs = pa.array(offsets)
    table = pa.table(
        {
            "transcript_feature_id": pa.array(tx_ids, pa.int64()),
            "transcript_id": pa.array(transcript_id, pa.string()),
            "transcript_id_source": pa.array(id_source, pa.string()),
            "transcript_name": names.take(tx_take),
            "transcript_type": types.take(tx_take),
            "gene_key": pa.array(gene_key, pa.int64()),
            "gene_feature_id": gene_feature_id,
            "gene_id": pa.array(gene_id, pa.string()),
            "gene": pa.array(gene_name, pa.string()),
            "gene_status": pa.array(gene_status, pa.string()),
            # A transcript's contig and strand are its own row's.
            "contig_id": pa.array(tx_contig, pa.int64()),
            "strand": features["strand"].combine_chunks().take(tx_take),
            "start": pa.array(span_start, pa.int64()),
            "end": pa.array(span_end, pa.int64()),
            "n_exons": pa.array(np.diff(offsets), pa.int32()),
            "exon_starts": pa.ListArray.from_arrays(offs, pa.array(starts, pa.int64())),
            "exon_ends": pa.ListArray.from_arrays(offs, pa.array(ends, pa.int64())),
            "chain_status": pa.array(chain_status.tolist(), pa.string()),
        },
        schema=INTRON_CHAIN_TABLE,
    )
    table = table.sort_by(
        [("contig_id", "ascending"), ("start", "ascending"), ("end", "ascending"), ("transcript_feature_id", "ascending")]
    )
    counts = {label: int(np.sum(chain_status == label)) for label in CHAIN_STATUSES}
    stats = {
        "n_transcripts": table.num_rows,
        "n_multi_exon": int(np.sum(np.diff(offsets) > 1)),
        "n_orphan_exons": n_orphan,
        "n_unresolved_gene": int((~resolved).sum()),
        "n_transcript_id_from_feature": int(sum(1 for x in id_source if x == "feature_id")),
        "n_duplicate_transcript_id": int(len(transcript_id) - len(set(transcript_id))),
        **{f"n_{label}": n for label, n in counts.items() if label != "ok"},
    }
    return table, stats


def intron_chains(reference) -> Path:
    """``derived/intron_chains-<key>/intron_chains.parquet``, built once per
    annotation (by its files' SHA-256) and builder version."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return intron_chains_locked(release_dir)


def intron_chains_locked(release_dir: Path) -> Path:
    """:func:`intron_chains` with the release lock held by the caller."""
    release_dir = Path(release_dir)
    digest = annotation_digest_locked(release_dir)
    key = stages.stage_key(entry="intron_chains", annotation=digest, version=INTRON_CHAINS_VERSION)

    def build(tmp: Path) -> None:
        import pyarrow.dataset as ds

        path = release_dir / "annotation" / "features.parquet"
        features = pq.read_table(
            path, columns=["feature_id", "contig_id", "start", "end", "strand", "type", "name", "parent_id"]
        )
        # Attributes only of what can be a transcript or a gene: an
        # annotation's exons and CDSs are most of its rows and of its bytes.
        attributes = ds.dataset(path).to_table(
            columns=["feature_id", "attributes_json"],
            filter=~ds.field("type").isin(["exon", "CDS"]),
        )
        table, stats = build_intron_chains(features, attributes)
        del features, attributes
        pq.write_table(table, tmp / "intron_chains.parquet", row_group_size=65_536)
        stages.write_json(tmp / "stats.json", stats, indent=2, sort_keys=True)

    entry = _build(
        release_dir,
        "intron_chains",
        key,
        {"annotation_sha256": digest, "version": INTRON_CHAINS_VERSION},
        build,
    )
    return entry / "intron_chains.parquet"


# ──────────────────────────────────────────────────────────────────────
# Listing and checking
# ──────────────────────────────────────────────────────────────────────


_ENTRY_RE = re.compile(r"^(?P<name>[a-z0-9_]+)-(?P<key>[0-9a-f]{16})$")


@dataclass(frozen=True)
class DerivedEntry:
    """One directory under ``derived/``: a finished entry, or an unfinished
    build (``.<entry>.building-*``) left by a build that died."""

    path: Path
    name: str
    finished: bool
    size_bytes: int
    key: str | None = None
    problem: str | None = None


def _size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def derived_bytes(release_dir: Path | str) -> int:
    """Bytes under the release's ``derived/``."""
    root = _derived_root(Path(release_dir))
    return _size(root) if root.is_dir() else 0


def list_derived(release_dir: Path | str) -> list[DerivedEntry]:
    """Every entry and unfinished build under ``derived/``, checked: a
    finished entry's ``_SUCCESS`` key must be its ``record.json`` key and
    begin with the 16 characters in its name."""
    root = _derived_root(Path(release_dir))
    if not root.is_dir():
        return []
    out = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        if path.name.startswith(".") and ".building-" in path.name:
            out.append(DerivedEntry(path, path.name[1:].split(".building-")[0], False, _size(path)))
            continue
        m = _ENTRY_RE.match(path.name)
        if m is None:
            out.append(DerivedEntry(path, path.name, False, _size(path), problem="not an entry name"))
            continue
        key = stages.recorded_key(path)
        record = stages.read_json(path / "record.json")
        problem = None
        if key is None:
            problem = "no _SUCCESS"
        elif not isinstance(record, dict) or record.get("key") != key:
            problem = "record.json does not match _SUCCESS"
        elif not key.startswith(m["key"]):
            problem = "_SUCCESS key does not match the directory name"
        out.append(DerivedEntry(path, m["name"], problem is None, _size(path), key, problem))
    return out


def validate_derived(release_dir: Path | str) -> tuple[list[str], list[str]]:
    """``(failures, notes)`` for ``derived/``: a damaged entry is a failure
    (its marker, record or name disagreeing, or any of its files missing,
    unexpected or other than published, every file hashed); an unfinished
    build is a note, listed and left in place."""
    failures, notes = [], []
    for entry in list_derived(release_dir):
        if entry.problem is not None:
            failures.append(f"derived/{entry.path.name}: {entry.problem}")
        elif not entry.finished:
            notes.append(f"derived/{entry.path.name}: an unfinished build (left in place)")
        else:
            for problem in verify_entry(entry.path, full=True):
                failures.append(f"derived/{entry.path.name}: {problem}")
    return failures, notes


def recorded_genome_content(release_dir: Path | str) -> str | None:
    """The content digest ``meta.toml`` records, if any."""
    meta = read_meta_toml(Path(release_dir)) or {}
    return (meta.get("sha256") or {}).get(GENOME_CONTENT_KEY)


def dump_record(entry: DerivedEntry) -> dict:
    """An entry's ``record.json``, or ``{}``."""
    rec = stages.read_json(entry.path / "record.json")
    return rec if isinstance(rec, dict) else {}
