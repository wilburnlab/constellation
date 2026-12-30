"""``Library`` Reader/Writer Protocols + native Parquet round-trip.

The Reader/Writer pair is the extension point for new library formats
(.dlib for EncyclopeDIA, BiblioSpec .blib, NIST .msp, ...). Each format
adapter registers itself by name; ``Library.save(path, format=...)``
dispatches by name (and falls back to suffix-matching when one writer
owns the extension).

This session ships only ``ParquetDirReader`` / ``ParquetDirWriter`` —
the lossless native form. ``DlibReader`` / ``DlibWriter`` are stubbed
with ``NotImplementedError`` so the registry slot exists; full
implementation lands with the EncyclopeDIA reader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import pyarrow as pa
import pyarrow.parquet as pq

from constellation.massspec.library.library import Library

# ──────────────────────────────────────────────────────────────────────
# Protocols + registries
# ──────────────────────────────────────────────────────────────────────


@runtime_checkable
class LibraryWriter(Protocol):
    extension: ClassVar[str]
    format_name: ClassVar[str]
    lossy: ClassVar[bool]

    def write(self, library: Library, path: Path, **opts: Any) -> None: ...


@runtime_checkable
class LibraryReader(Protocol):
    extension: ClassVar[str]
    format_name: ClassVar[str]

    def read(self, path: Path, **opts: Any) -> Library: ...


LIBRARY_WRITERS: dict[str, LibraryWriter] = {}
LIBRARY_READERS: dict[str, LibraryReader] = {}


def register_writer(writer: LibraryWriter) -> None:
    if writer.format_name in LIBRARY_WRITERS:
        raise ValueError(f"writer already registered: {writer.format_name!r}")
    LIBRARY_WRITERS[writer.format_name] = writer


def register_reader(reader: LibraryReader) -> None:
    if reader.format_name in LIBRARY_READERS:
        raise ValueError(f"reader already registered: {reader.format_name!r}")
    LIBRARY_READERS[reader.format_name] = reader


def _resolve_writer(format: str | None, path: Path) -> LibraryWriter:
    if format is not None:
        if format not in LIBRARY_WRITERS:
            raise KeyError(f"no writer registered for format {format!r}")
        return LIBRARY_WRITERS[format]
    suffix = path.suffix.lower() or ("/" if path.is_dir() else "")
    matches = [w for w in LIBRARY_WRITERS.values() if w.extension == suffix]
    if not matches:
        raise KeyError(
            f"no writer for path {path!s}; "
            f"specify format= explicitly. registered: {sorted(LIBRARY_WRITERS)}"
        )
    if len(matches) > 1:
        raise KeyError(
            f"multiple writers claim suffix {suffix!r}; "
            f"specify format= explicitly: {[w.format_name for w in matches]}"
        )
    return matches[0]


def _resolve_reader(format: str | None, path: Path) -> LibraryReader:
    if format is not None:
        if format not in LIBRARY_READERS:
            raise KeyError(f"no reader registered for format {format!r}")
        return LIBRARY_READERS[format]
    suffix = path.suffix.lower() or ("/" if path.is_dir() else "")
    matches = [r for r in LIBRARY_READERS.values() if r.extension == suffix]
    if not matches:
        raise KeyError(
            f"no reader for path {path!s}; "
            f"specify format= explicitly. registered: {sorted(LIBRARY_READERS)}"
        )
    if len(matches) > 1:
        raise KeyError(
            f"multiple readers claim suffix {suffix!r}; "
            f"specify format= explicitly: {[r.format_name for r in matches]}"
        )
    return matches[0]


def save_library(
    library: Library, path: str | Path, *, format: str | None = None, **opts: Any
) -> None:
    """Write ``library`` to ``path``. A stale search space is refused
    (decision 124): it would be written as current-looking files."""
    from constellation.massspec.library.search_space import check_search_space_layout

    check_search_space_layout(library)
    p = Path(path)
    writer = _resolve_writer(format, p)
    writer.write(library, p, **opts)


def load_library(
    path: str | Path, *, format: str | None = None, allow_stale: bool = False, **opts: Any
) -> Library:
    """Read the library at ``path``. A search space made by older code is
    refused (PI, 2026-12-28, ladder-evidence §2 decision 124:
    ``search_space.StaleSearchSpaceError``); ``allow_stale=True`` reads it
    with a warning, for tooling that only inspects one (every other use of
    it refuses it again). ``massspec search-space --resume`` never reads the
    old space: its stage key holds the layout, so a stale one is rebuilt."""
    from constellation.massspec.library.search_space import check_search_space_layout

    p = Path(path)
    reader = _resolve_reader(format, p)
    library = reader.read(p, **opts)
    check_search_space_layout(library, refuse=not allow_stale)
    _refuse_a_space_without_its_record(p, library, refuse=not allow_stale)
    return library


def _refuse_a_space_without_its_record(path: Path, library: Library, *, refuse: bool) -> None:
    """A directory holding what only a search space makes (its spans,
    their edges or its deletion rows) but not the record its staleness is
    judged by (``manifest.json``, and in it the search space's metadata)
    is refused as a stale one is: it cannot say it is current (Codex's
    review of §2 at 21b0705, M4: such a bundle was read as no search
    space, and compiled to queries; until decision 126, the Claude review
    of decision 125, L-3, only a missing ``manifest.json`` was, and one
    whose record had been deleted or whose metadata emptied passed). A
    library in memory without the record is not judged (it was made by
    hand)."""
    import warnings

    from constellation.massspec.library.search_space import (
        SEARCH_SPACE_METADATA_KEY,
        StaleSearchSpaceError,
        search_space_staleness,
    )

    if not path.is_dir():
        return
    if not any(getattr(library, name).num_rows for name in ("peptide_spans", "span_peptide", "peptide_deletions")):
        return
    if not (path / "manifest.json").exists():
        what = "no manifest.json"
    elif not isinstance(library.metadata_extras.get(SEARCH_SPACE_METADATA_KEY), dict):
        what = f"no search-space record ({SEARCH_SPACE_METADATA_KEY}) in its manifest.json"
    else:
        return
    message = (f"{path} holds a search space's spans but {what}: "
               + search_space_staleness({"layout": None, "revisions": {}, "modes": []}))  # fmt: skip
    if refuse:
        raise StaleSearchSpaceError(message)
    warnings.warn(message, UserWarning, stacklevel=3)


# ──────────────────────────────────────────────────────────────────────
# ParquetDir — native, lossless
# ──────────────────────────────────────────────────────────────────────


_PARQUET_TABLES = (
    "proteins",
    "peptides",
    "precursors",
    "fragments",
    "protein_peptide",
)

#: How a library built from a FASTA records how each peptide was made.
#: Written only when not empty, and read as empty when absent, so a
#: directory from before 2026-11-05 (or of a library read from a file)
#: is what it was.
_OPTIONAL_TABLES = (
    "peptide_spans",
    "span_peptide",
    "peptide_modifications",
    # Single-residue deletions (2026-12-24): only when a search space was
    # asked for them.
    "peptide_deletions",
)


# Sentinel embedded into manifest.json in place of a pa.Table value —
# the reader recognises this shape and rehydrates the table from the
# sidecar parquet file referenced by ``__pa_table__``.
_TABLE_REF_KEY = "__pa_table__"


def _safe_sidecar_name(key: str) -> str:
    """Map a metadata_extras key (e.g. ``x.msp.precursor_comments``)
    to a filesystem-safe parquet filename stem."""
    return "_metadata_" + "".join(c if c.isalnum() else "_" for c in key)


def _encode_metadata_for_manifest(
    metadata: dict[str, Any], path: Path
) -> dict[str, Any]:
    """Replace ``pa.Table`` values with a sidecar reference, writing
    each table to ``path/_metadata_<key>.parquet``. All other values
    must be JSON-serialisable as today.
    """
    encoded: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, pa.Table):
            sidecar = _safe_sidecar_name(key) + ".parquet"
            pq.write_table(value, path / sidecar)
            encoded[key] = {_TABLE_REF_KEY: sidecar}
        else:
            encoded[key] = value
    return encoded


def _decode_metadata_from_manifest(
    encoded: dict[str, Any], path: Path
) -> dict[str, Any]:
    """Inverse of ``_encode_metadata_for_manifest``."""
    decoded: dict[str, Any] = {}
    for key, value in encoded.items():
        if isinstance(value, dict) and _TABLE_REF_KEY in value:
            decoded[key] = pq.read_table(path / value[_TABLE_REF_KEY])
        else:
            decoded[key] = value
    return decoded


class ParquetDirWriter:
    """Write a ``Library`` to a directory of one Parquet file per table.

    Library-level metadata round-trips through ``manifest.json``. Values
    in ``metadata_extras`` that are ``pa.Table`` instances are written
    out as sidecar parquet files (``_metadata_<key>.parquet``) and the
    manifest carries a reference object in their place; this lets
    readers (e.g. NIST .msp) attach per-precursor side-tables that
    survive a ParquetDir round-trip.
    """

    extension: ClassVar[str] = "/"
    format_name: ClassVar[str] = "parquet_dir"
    lossy: ClassVar[bool] = False

    def write(self, library: Library, path: Path, **opts: Any) -> None:
        from constellation.core.stages import invalidate

        path.mkdir(parents=True, exist_ok=True)
        # A stage's marker says the directory holds what its stage made; a
        # library written over it is something else until that stage marks
        # it again (Codex's review of §2 at 21b0705, M2: a subset saved over
        # a finished search space kept its marker, and ``--resume`` took
        # the subset as the space).
        invalidate(path)
        written = list(_PARQUET_TABLES)
        for name in _PARQUET_TABLES:
            pq.write_table(getattr(library, name), path / f"{name}.parquet")
        for name in _OPTIONAL_TABLES:
            table = getattr(library, name)
            target = path / f"{name}.parquet"
            if table.num_rows:
                pq.write_table(table, target)
                written.append(name)
            else:
                target.unlink(missing_ok=True)  # not a stale one from a rewrite
        manifest = {
            "format": self.format_name,
            "tables": written,
            "metadata": _encode_metadata_for_manifest(
                library.metadata_extras, path
            ),
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))


class ParquetDirReader:
    extension: ClassVar[str] = "/"
    format_name: ClassVar[str] = "parquet_dir"

    def read(self, path: Path, *, fragments: bool = True, **opts: Any) -> Library:
        """The library in ``path``. With ``fragments=False`` its fragment
        table is left empty: what a reader of precursors needs (extraction
        targets), without the bulk of a predicted proteome (about 24 rows a
        precursor), which ``library.fragment_abundance`` streams instead."""
        from constellation.massspec.library.schemas import LIBRARY_FRAGMENT_TABLE

        manifest_path = path / "manifest.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
        tables: dict[str, pa.Table] = {
            name: pq.read_table(path / f"{name}.parquet")
            for name in _PARQUET_TABLES
            if fragments or name != "fragments"
        }
        if not fragments:
            tables["fragments"] = LIBRARY_FRAGMENT_TABLE.empty_table()
        # A table the manifest lists is part of the library: one missing is a
        # broken directory, not a library without it (until 2026-12-25 a
        # missing peptide_deletions.parquet read as a library of no
        # deletions, and its deletions as plain peptides; Codex's review of
        # §2, M6).
        missing = [
            name for name in manifest.get("tables", ())
            if name in _OPTIONAL_TABLES and not (path / f"{name}.parquet").exists()
        ]  # fmt: skip
        if missing:
            raise FileNotFoundError(
                f"{path}: its manifest lists {', '.join(missing)}, which "
                f"{'is' if len(missing) == 1 else 'are'} not there"
            )
        optional = {
            name: pq.read_table(path / f"{name}.parquet")
            for name in _OPTIONAL_TABLES
            if (path / f"{name}.parquet").exists()
        }
        return Library(
            proteins=tables["proteins"],
            peptides=tables["peptides"],
            precursors=tables["precursors"],
            fragments=tables["fragments"],
            protein_peptide=tables["protein_peptide"],
            **optional,
            metadata_extras=_decode_metadata_from_manifest(
                manifest.get("metadata", {}), path
            ),
        )


register_writer(ParquetDirWriter())
register_reader(ParquetDirReader())


__all__ = [
    "LibraryWriter",
    "LibraryReader",
    "LIBRARY_WRITERS",
    "LIBRARY_READERS",
    "register_writer",
    "register_reader",
    "save_library",
    "load_library",
    "ParquetDirWriter",
    "ParquetDirReader",
]
