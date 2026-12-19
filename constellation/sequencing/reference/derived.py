"""What is built from an installed reference, kept beside it.

An install gains ``<release>/derived/<name>-<key16>/``, one directory per
thing built from it, each made by :func:`core.stages.stamped_build` under a
key of everything it depends on (genome-frame.md §2.1):

``genome_fasta-<key>``
    ``genome.fa`` and ``genome.fa.fai``: the genome as plain FASTA, one line a
    contig, in the order of ``genome/contigs.parquet``. Keyed by the genome's
    content digest and this writer's version.
``minimap2-<key>``
    ``genome.mmi``: one whole-reference index (``-I`` above the genome's
    length, so never a multi-part one, §2.3). Keyed by the FASTA entry's key,
    minimap2's version and the SHA-256 of its binary, the preset and every
    indexing flag.
``intron_chains-<key>``
    ``intron_chains.parquet``: the annotation's transcripts as exon and intron
    chains (the decision table's REF1). Keyed by the annotation's SHA-256 and
    this builder's version.

The key is in the name because ``stamped_build`` refuses a second key at one
path: a changed parameter makes a new entry beside the old one, and nothing
here removes one.

**The content digest** (:func:`genome_content_digest`) is SHA-256 over each
contig's name, length and sequence, in stored order. It identifies the
sequence, not a file's formatting, so a genome re-written with other row
groups keeps it. It is computed when a genome is installed and kept in
``meta.toml`` (``[sha256] genome_content``). Reading it back is checked
against a fast identity of the genome's files (size and mtime, kept in
``derived/identities.json``): while the identity holds the recorded digest is
trusted, and once it changes the content is hashed again and compared. An
install from before the digest gets it computed once and kept in
``identities.json``; its ``meta.toml`` is never rewritten.

**Locks.** Every function here that reads the release's files holds the
release lock shared (:func:`handle.release_lock`), so the release cannot be
removed or replaced while it reads; a caller holding it across several calls
(a mapping) may take it again, since shared locks do not exclude each other.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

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
    "GenomeContentMismatch",
    "ReadOnlyReference",
    "annotation_digest",
    "content_digest",
    "derived_bytes",
    "genome_content_digest",
    "genome_fasta",
    "intron_chains",
    "list_derived",
    "minimap2_index",
    "minimap2_index_flags",
    "validate_derived",
]

DERIVED_DIRNAME = "derived"
GENOME_CONTENT_KEY = "genome_content"
_IDENTITIES = "identities.json"

#: Versions of what each entry's builder writes. A change to a builder's
#: output bumps its version, so the entry is built again under a new key.
GENOME_FASTA_VERSION = 1
MINIMAP2_INDEX_VERSION = 1
INTRON_CHAINS_VERSION = 1

_DIGEST_TAG = b"constellation.genome_content.v1\x00"


class GenomeContentMismatch(RuntimeError):
    """The genome's content is not the content its install recorded."""


class ReadOnlyReference(OSError):
    """``derived/`` cannot be written (or its lock taken) in this install."""


def _release_dir(reference) -> Path:
    return Path(getattr(reference, "release_dir", reference))


def _derived_root(release_dir: Path) -> Path:
    return release_dir / DERIVED_DIRNAME


def _read_only(exc: OSError) -> bool:
    return exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM)


# ──────────────────────────────────────────────────────────────────────
# The genome's content
# ──────────────────────────────────────────────────────────────────────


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
            if pa.types.is_large_string(held.type):
                offsets_dtype = np.int64
            else:
                offsets_dtype = np.int32
            held_rg = rg
        assert held is not None
        _validity, offsets_buf, data_buf = held.buffers()
        offsets = np.frombuffer(offsets_buf, dtype=offsets_dtype)
        lo = int(offsets[held.offset + row])
        hi = int(offsets[held.offset + row + 1])
        seq = memoryview(data_buf)[lo:hi]
        if hi - lo != int(length):
            raise ValueError(
                f"{genome_dir}: contig {name!r} records length {length} but holds {hi - lo} bases"
            )
        yield name, int(length), seq


def genome_content_digest(genome_dir: Path | str) -> str:
    """SHA-256 over each contig's name, length and sequence, in stored order.

    Each contig contributes its name's UTF-8 length and bytes, then its
    length, then its bases, the lengths as 8-byte little-endian integers, so
    no two genomes give the same byte stream. The bases are hashed as stored
    (soft-masking kept). One pass, one contig in memory at a time."""
    h = hashlib.sha256(_DIGEST_TAG)
    for name, length, seq in _iter_contig_bytes(Path(genome_dir)):
        raw = name.encode("utf-8")
        h.update(struct.pack("<Q", len(raw)))
        h.update(raw)
        h.update(struct.pack("<Q", length))
        h.update(seq)
    return h.hexdigest()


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
    try:
        _record_identity(release_dir, name, identity, digest)
    except OSError as exc:
        if not _read_only(exc):
            raise
    return digest, True


def content_digest(reference) -> str:
    """The genome's content digest, checked against what the install recorded.

    Trusted without hashing while the genome's files keep the identity they
    had when it was last hashed. A digest in ``meta.toml`` that the content
    no longer matches raises :class:`GenomeContentMismatch`: the genome was
    changed in place, and nothing built from it can be trusted."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        return _content_digest_locked(release_dir)


def _content_digest_locked(release_dir: Path) -> str:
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

    def compute() -> str:
        h = hashlib.sha256(b"constellation.annotation_files.v1\x00")
        for path in _annotation_files(release_dir):
            h.update(path.name.encode("utf-8") + b"\x00")
            h.update(stages.file_sha256(path).encode("ascii"))
        return h.hexdigest()

    with release_lock(release_dir, shared=True):
        if not _annotation_files(release_dir):
            raise FileNotFoundError(f"{release_dir}: no annotation")
        digest, _ = _cached_digest(release_dir, "annotation", _annotation_files(release_dir), compute)
        return digest


# ──────────────────────────────────────────────────────────────────────
# Entries
# ──────────────────────────────────────────────────────────────────────


def _entry_dir(release_dir: Path, name: str, key: str) -> Path:
    return _derived_root(release_dir) / f"{name}-{key[:16]}"


def _build(release_dir: Path, name: str, key: str, record: dict, build) -> Path:
    """``stamped_build`` of one entry, with a ``record.json`` beside its
    files saying what it was built from."""
    final = _entry_dir(release_dir, name, key)

    def run(tmp: Path) -> None:
        build(tmp)
        stages.write_json(tmp / "record.json", {"name": name, "key": key, **record}, indent=2, sort_keys=True)

    try:
        return stages.stamped_build(final, key, run)
    except OSError as exc:
        if _read_only(exc):
            raise ReadOnlyReference(exc.errno, f"cannot build {final.name} in {release_dir}: {exc.strerror}") from exc
        raise


def _genome_fasta_key(digest: str) -> str:
    return stages.stage_key(entry="genome_fasta", genome_content=digest, version=GENOME_FASTA_VERSION)


def genome_fasta(reference) -> Path:
    """``derived/genome_fasta-<key>/genome.fa``, built once per genome content.

    One line a contig, with a samtools-compatible ``.fai`` written beside it
    in the same pass, so :class:`core.io.faidx.FastaIndex` (and samtools) can
    fetch from it."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        digest = _content_digest_locked(release_dir)
        key = _genome_fasta_key(digest)

        def build(tmp: Path) -> None:
            fasta, fai = tmp / "genome.fa", tmp / "genome.fa.fai"
            offset = 0
            n = 0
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
                    n += 1
                fa.flush()
                os.fsync(fa.fileno())
            # The digest of what was written is checked against the one asked
            # for: a writer that diverged from the reader would show here.
            if genome_content_digest(release_dir / "genome") != digest:
                raise GenomeContentMismatch(f"{release_dir}: the genome changed while its FASTA was written")
            stages.write_json(tmp / "contigs.json", {"n_contigs": n}, indent=2)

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


def minimap2_index(reference, *, preset: str = "splice", threads: int = 4) -> Path:
    """``derived/minimap2-<key>/genome.mmi``: one whole-reference index.

    Keyed by the FASTA entry's key, minimap2's version and the SHA-256 of
    its binary, the preset and the indexing flags; ``threads`` changes how
    fast it is built, not what, and is not in the key."""
    from constellation.thirdparty.minimap2 import minimap2_identity

    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        fasta = genome_fasta(release_dir)
        fasta_key = stages.read_json(fasta.parent / "record.json")["key"]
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

        def build(tmp: Path) -> None:
            import subprocess

            cmd = [str(tool.path), *(("-x", preset) if preset else ()), *flags,
                   "-t", str(int(threads)), "-d", str(tmp / "genome.mmi"), str(fasta)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            (tmp / "minimap2.log").write_text(done.stderr or "", encoding="utf-8")
            if done.returncode != 0:
                raise RuntimeError(f"minimap2 index build failed ({done.returncode}): {done.stderr[-2000:]}")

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
        # The transcript's own id: its attributes' transcript_id, else its ID,
        # else its name, else its feature id.
        pa.field("transcript_id", pa.string(), nullable=False),
        pa.field("transcript_type", pa.string(), nullable=False),
        # The gene feature (joinable with the read vote's gene_id, which is a
        # gene feature id); null when the transcript has no gene-like ancestor.
        pa.field("gene_feature_id", pa.int64(), nullable=True),
        # The gene's NCBI GeneID where it has one, else its feature id.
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
        # 'ok', or why its exons do not make one chain: 'mixed_contig' /
        # 'mixed_strand' (exons on several), 'overlapping_exons'.
        pa.field("chain_status", pa.string(), nullable=False),
    ],
    metadata={b"schema_name": b"IntronChainTable"},
)

_TRANSCRIPT_ID_RE = r'"transcript_id": "(?P<v>[^"]*)"'
_ID_RE = r'"ID": "(?P<v>[^"]*)"'
_GENEID_RE = r'"GeneID:(?P<v>[^"]*)"'
_GENE_NAME_RE = r'"gene": "(?P<v>[^"]*)"'


def _extract(attrs: pa.ChunkedArray | pa.Array, pattern: str) -> pa.Array:
    """The first capture of ``pattern`` per row, null where it does not match."""
    attrs = pc.fill_null(attrs, "")
    out = pc.extract_regex(attrs, pattern)
    field = pc.struct_field(out, [0])
    return pc.if_else(pc.is_valid(out), field, pa.scalar(None, pa.string()))


def build_intron_chains(features: pa.Table, attributes: pa.Table | None = None) -> tuple[pa.Table, dict]:
    """A ``FEATURE_TABLE``'s transcripts as ``INTRON_CHAIN_TABLE`` rows, and
    counts of what was set aside.

    A transcript is every feature that is the parent of exon features (REF1);
    an exon with no parent belongs to none and is counted. Its gene is itself
    when it is gene-like, else its nearest gene-like ancestor, else none
    (``gene_status = 'unresolved'``).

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
    strand_codes = pc.index_in(exons["strand"], pa.array(["+", "-", "."])).to_numpy(zero_copy_only=False)
    seg = np.repeat(np.arange(len(first)), np.diff(offsets))
    # Per transcript: one contig and strand, exons not overlapping each other.
    mixed_contig = np.zeros(len(first), bool)
    mixed_strand = np.zeros(len(first), bool)
    overlapping = np.zeros(len(first), bool)
    same = seg[1:] == seg[:-1]
    np.logical_or.at(mixed_contig, seg[1:][same], contig[1:][same] != contig[:-1][same])
    np.logical_or.at(mixed_strand, seg[1:][same], strand_codes[1:][same] != strand_codes[:-1][same])
    np.logical_or.at(overlapping, seg[1:][same], starts[1:][same] < ends[:-1][same])
    span_start = np.minimum.reduceat(starts, first)
    span_end = np.maximum.reduceat(ends, first)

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

    def attrs_of(rows: np.ndarray) -> pa.Array:
        ids = fid[rows]
        pos = np.clip(np.searchsorted(att_sorted, ids), 0, max(len(att_sorted) - 1, 0))
        found = (att_sorted[pos] == ids) if len(att_sorted) else np.zeros(len(ids), bool)
        taken = att_values.take(pa.array(att_order[pos] if len(att_sorted) else np.zeros(len(ids), np.int64)))
        return pc.if_else(pa.array(found), taken, pa.scalar(None, pa.string())) if len(att_sorted) else pa.nulls(len(ids), pa.string())

    names = features["name"].combine_chunks()
    tx_take = pa.array(tx_rows)
    tx_attrs = attrs_of(tx_rows)
    transcript_id = pc.coalesce(
        _extract(tx_attrs, _TRANSCRIPT_ID_RE),
        _extract(tx_attrs, _ID_RE),
        names.take(tx_take),
        pc.cast(pa.array(tx_ids), pa.string()),
    )
    resolved = gene_row >= 0
    g_take = pa.array(np.where(resolved, gene_row, 0))
    g_attrs = attrs_of(np.where(resolved, gene_row, 0))
    geneid = _extract(g_attrs, _GENEID_RE)
    gene_fid = pa.array(fid[np.where(resolved, gene_row, 0)])
    mask = pa.array(~resolved)
    gene_feature_id = pc.if_else(mask, pa.scalar(None, pa.int64()), gene_fid)
    gene_id = pc.if_else(
        mask,
        pa.scalar(None, pa.string()),
        pc.coalesce(geneid, pc.cast(gene_fid, pa.string())),
    )
    gene_name = pc.if_else(
        mask,
        pa.scalar(None, pa.string()),
        pc.coalesce(_extract(g_attrs, _GENE_NAME_RE), names.take(g_take)),
    )
    gene_status = pc.if_else(
        mask,
        pa.scalar("unresolved"),
        pc.if_else(pc.is_valid(geneid), pa.scalar("gene_id"), pa.scalar("feature_id")),
    )
    chain_status = np.where(
        mixed_contig, "mixed_contig", np.where(mixed_strand, "mixed_strand", np.where(overlapping, "overlapping_exons", "ok"))
    )
    offs = pa.array(offsets)
    table = pa.table(
        {
            "transcript_feature_id": pa.array(tx_ids, pa.int64()),
            "transcript_id": transcript_id,
            "transcript_type": types.take(tx_take),
            "gene_feature_id": gene_feature_id,
            "gene_id": gene_id,
            "gene": gene_name,
            "gene_status": gene_status,
            # A transcript's contig and strand are its own row's.
            "contig_id": pa.array(features["contig_id"].to_numpy()[tx_rows], pa.int64()),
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
    stats = {
        "n_transcripts": table.num_rows,
        "n_multi_exon": int(np.sum(np.diff(offsets) > 1)),
        "n_orphan_exons": n_orphan,
        "n_unresolved_gene": int((~resolved).sum()),
        "n_mixed_contig": int(mixed_contig.sum()),
        "n_mixed_strand": int(mixed_strand.sum()),
        "n_overlapping_exons": int(overlapping.sum()),
    }
    return table, stats


def intron_chains(reference) -> Path:
    """``derived/intron_chains-<key>/intron_chains.parquet``, built once per
    annotation (by its files' SHA-256) and builder version."""
    release_dir = _release_dir(reference)
    with release_lock(release_dir, shared=True):
        digest = annotation_digest(release_dir)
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
    """``(failures, notes)`` for ``derived/``: a damaged entry is a failure;
    an unfinished build is a note, listed and left in place."""
    failures, notes = [], []
    for entry in list_derived(release_dir):
        if entry.problem is not None:
            failures.append(f"derived/{entry.path.name}: {entry.problem}")
        elif not entry.finished:
            notes.append(f"derived/{entry.path.name}: an unfinished build (left in place)")
    return failures, notes


def recorded_genome_content(release_dir: Path | str) -> str | None:
    """The content digest ``meta.toml`` records, if any."""
    meta = read_meta_toml(Path(release_dir)) or {}
    return (meta.get("sha256") or {}).get(GENOME_CONTENT_KEY)


def dump_record(entry: DerivedEntry) -> dict:
    """An entry's ``record.json``, or ``{}``."""
    rec = stages.read_json(entry.path / "record.json")
    return rec if isinstance(rec, dict) else {}
