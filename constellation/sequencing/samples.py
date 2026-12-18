"""Samples — first-class M:N resolver between acquisitions and barcodes.

A *sample* is the unit of biological identity downstream code keys on
(per-feature counts, per-feature TPM, differential abundance). Samples
do not always correspond 1:1 with acquisitions:

    1 sample × N flowcells   genomic ultra-HMW (>60× coverage for
                             eukaryote genomes; the lab routinely runs
                             multi-flowcell aggregations); barcode null

    M samples × 1 flowcell   multiplexed cDNA / direct-RNA — M barcodes
                             discriminate samples on a single flow cell

    M:N mixed                multi-flowcell + multiplexed in any
                             combination

The ``SAMPLE_ACQUISITION_EDGE`` table encodes the resolver as a tiny
Arrow table; ``Samples`` wraps both with PK uniqueness + FK closure.
``barcode_id`` may be null (= "use all reads from this acquisition")
to handle the genomic case without bifurcating the schema.

A ParquetDir Reader/Writer pair (``save_samples`` / ``load_samples``)
persists the container as a sibling artifact in the demux output dir
so downstream stages (``transcriptome align``, ``transcriptome
cluster``) read the resolved samples back without re-parsing the TSV.

**Sample metadata** (docs/plans/explore-v2.md §3.2, D8 of the atlas plan):
typed columns per sample (a genotype, an age), read from a TSV whose header
declares each column's type (:func:`read_sample_metadata`) and kept in the
bundle as ``metadata.parquet`` (``sample_id`` and the columns) beside
``metadata.json`` (the types, a category's levels, the TSV's path and
SHA-256, and the digest of the samples it was checked against,
:func:`samples_digest`). A bundle whose metadata names other samples than
its own is refused on load.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core.io.schemas import (
    cast_to_schema,
    register_schema,
)


# ──────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────


SAMPLE_TABLE: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("sample_name", pa.string(), nullable=False),
        pa.field("description", pa.string(), nullable=True),
    ],
    metadata={b"schema_name": b"SampleTable"},
)


SAMPLE_ACQUISITION_EDGE: pa.Schema = pa.schema(
    [
        pa.field("sample_id", pa.int64(), nullable=False),
        pa.field("acquisition_id", pa.int64(), nullable=False),
        # null = "all reads from this acquisition" (no barcoding); int64
        # otherwise FKs into a barcode registry resolved at demux time.
        pa.field("barcode_id", pa.int64(), nullable=True),
    ],
    metadata={b"schema_name": b"SampleAcquisitionEdge"},
)


register_schema("SampleTable", SAMPLE_TABLE)
register_schema("SampleAcquisitionEdge", SAMPLE_ACQUISITION_EDGE)


# ──────────────────────────────────────────────────────────────────────
# Container
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Samples:
    """Bundles a ``SAMPLE_TABLE`` with its ``SAMPLE_ACQUISITION_EDGE``.

    Validation on construction: ``sample_id`` PK uniqueness, edge-table
    cast, and edge-side FK closure (every ``edges.sample_id`` exists in
    ``samples.sample_id``). ``acquisition_id`` FK closure across an
    external :class:`Acquisitions` is left to ``validate_acquisitions``
    at the call site so the container itself doesn't need an
    ``Acquisitions`` reference.
    """

    samples: pa.Table
    edges: pa.Table
    #: Typed columns per sample, when given (:func:`read_sample_metadata`).
    metadata: SampleMetadata | None = None

    def __post_init__(self) -> None:
        samples_cast = cast_to_schema(self.samples, SAMPLE_TABLE)
        edges_cast = cast_to_schema(self.edges, SAMPLE_ACQUISITION_EDGE)
        object.__setattr__(self, "samples", samples_cast)
        object.__setattr__(self, "edges", edges_cast)

        ids = samples_cast.column("sample_id").to_pylist()
        if len(set(ids)) != len(ids):
            duplicates = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(
                f"sample_id contains duplicates: {duplicates[:5]}"
                f"{'...' if len(duplicates) > 5 else ''}"
            )

        # sample_name is the user-facing identity. SAMPLE_TABLE carries
        # one row per biological sample; multi-barcode / multi-flowcell
        # membership lives in SAMPLE_ACQUISITION_EDGE under a shared
        # sample_id. Two SAMPLE_TABLE rows with the same sample_name
        # would mean "two distinct samples happen to share a name" —
        # downstream code that uses sample_name as a column / file-name
        # key (gene matrix headers, fastq filenames) silently corrupts
        # in that state.
        names = samples_cast.column("sample_name").to_pylist()
        if len(set(names)) != len(names):
            counts = Counter(names)
            duplicates = sorted(n for n, c in counts.items() if c > 1)
            raise ValueError(
                f"sample_name appears on multiple sample rows: "
                f"{duplicates[:5]}{'...' if len(duplicates) > 5 else ''} "
                f"— each biological sample is one SAMPLE_TABLE row; "
                f"reads from the same sample via multiple barcodes or "
                f"flowcells should share that row's sample_id and "
                f"contribute additional SAMPLE_ACQUISITION_EDGE rows, "
                f"not additional sample rows"
            )

        known = set(ids)
        edge_sample_ids = edges_cast.column("sample_id").to_pylist()
        unknown = {sid for sid in edge_sample_ids if sid not in known}
        if unknown:
            sample = sorted(unknown)[:5]
            raise ValueError(
                f"edges reference unknown sample_ids: "
                f"{sample}{'...' if len(unknown) > 5 else ''}"
            )
        if self.metadata is not None:
            digest = samples_digest(self)
            if self.metadata.base_digest != digest:
                raise SampleMetadataError(
                    f"the sample metadata was checked against other samples "
                    f"(digest {self.metadata.base_digest[:12]}, these are "
                    f"{digest[:12]})"
                )

    def with_metadata(self, metadata: SampleMetadata | None) -> Samples:
        """These samples with ``metadata`` (None: without)."""
        return Samples(self.samples, self.edges, metadata)

    @classmethod
    def empty(cls) -> Samples:
        return cls(SAMPLE_TABLE.empty_table(), SAMPLE_ACQUISITION_EDGE.empty_table())

    @classmethod
    def from_records(
        cls,
        samples: Iterable[dict[str, object]],
        edges: Iterable[dict[str, object]],
    ) -> Samples:
        sample_rows = list(samples)
        edge_rows = list(edges)
        s_table = (
            pa.Table.from_pylist(sample_rows, schema=SAMPLE_TABLE)
            if sample_rows
            else SAMPLE_TABLE.empty_table()
        )
        e_table = (
            pa.Table.from_pylist(edge_rows, schema=SAMPLE_ACQUISITION_EDGE)
            if edge_rows
            else SAMPLE_ACQUISITION_EDGE.empty_table()
        )
        return cls(s_table, e_table)

    @property
    def ids(self) -> list[int]:
        return self.samples.column("sample_id").to_pylist()

    def acquisitions_for(self, sample_id: int) -> list[int]:
        """All acquisition_ids that contribute to ``sample_id``."""
        mask = pc.equal(self.edges.column("sample_id"), sample_id)
        filtered = self.edges.filter(mask)
        return filtered.column("acquisition_id").to_pylist()

    def samples_for(
        self,
        acquisition_id: int,
        barcode_id: int | None = None,
    ) -> list[int]:
        """All sample_ids that draw from ``(acquisition_id, barcode_id)``.

        If ``barcode_id`` is None, returns the sample(s) for un-barcoded
        rows (genomic). If barcode_id is supplied, returns the sample
        for that specific barcode within the acquisition.
        """
        acq_match = pc.equal(self.edges.column("acquisition_id"), acquisition_id)
        if barcode_id is None:
            bc_match = pc.is_null(self.edges.column("barcode_id"))
        else:
            bc_match = pc.equal(self.edges.column("barcode_id"), barcode_id)
        mask = pc.and_(acq_match, bc_match)
        return self.edges.filter(mask).column("sample_id").to_pylist()

    def __len__(self) -> int:
        return self.samples.num_rows


# ──────────────────────────────────────────────────────────────────────
# Sample metadata
# ──────────────────────────────────────────────────────────────────────

#: The types a metadata column may declare, and how each is held.
METADATA_TYPES: dict[str, pa.DataType] = {
    "string": pa.string(),
    "int": pa.int64(),
    "float": pa.float64(),
    "bool": pa.bool_(),
    "category": pa.string(),
}
METADATA_VERSION = 1
MAX_METADATA_COLUMNS = 64
_COLUMN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_RESERVED = frozenset({"sample_id", "sample_name"})
_TRUE = frozenset({"true", "yes", "1", "t", "y"})
_FALSE = frozenset({"false", "no", "0", "f", "n"})


class SampleMetadataError(ValueError):
    """A sample-metadata TSV (or bundle) that cannot be used as it is."""


@dataclass(frozen=True)
class SampleMetadata:
    """``table`` (``sample_id`` then one column per declared column, in the
    TSV's order and in ``sample_id`` order) and what it was made from."""

    table: pa.Table
    #: column -> declared type (a key of :data:`METADATA_TYPES`)
    types: dict[str, str]
    #: a category column's levels, in the order of first appearance
    levels: dict[str, list[str]] = field(default_factory=dict)
    #: where it was read: ``{"path", "sha256"}``
    source: dict = field(default_factory=dict)
    #: :func:`samples_digest` of the samples it was checked against
    base_digest: str = ""

    def record(self) -> dict:
        return {
            "version": METADATA_VERSION,
            "columns": [
                {"name": c, "type": t, **({"levels": self.levels[c]} if c in self.levels else {})}
                for c, t in self.types.items()
            ],
            "source": dict(self.source),
            "base_digest": self.base_digest,
        }

    @classmethod
    def from_record(cls, table: pa.Table, record: dict) -> SampleMetadata:
        if int(record.get("version", -1)) != METADATA_VERSION:
            raise SampleMetadataError(
                f"sample metadata of version {record.get('version')!r}; this "
                f"Constellation reads version {METADATA_VERSION}"
            )
        cols = record.get("columns") or []
        types = {str(c["name"]): str(c["type"]) for c in cols}
        levels = {str(c["name"]): list(c["levels"]) for c in cols if "levels" in c}
        if table.column_names != ["sample_id", *types]:
            raise SampleMetadataError(
                f"metadata.parquet holds {table.column_names}, its record names "
                f"{['sample_id', *types]}"
            )
        return cls(
            table=table,
            types=types,
            levels=levels,
            source=dict(record.get("source") or {}),
            base_digest=str(record.get("base_digest") or ""),
        )


def samples_digest(samples: Samples) -> str:
    """SHA-256 of what the samples are: each sample's id and name, and every
    edge, in sorted order (not the files' bytes, which a writer may change).
    Metadata attached to samples records it, so a rebuild can tell whether
    the samples are still the ones it was attached to (§3.2)."""
    rows = sorted(
        zip(
            samples.samples.column("sample_id").to_pylist(),
            samples.samples.column("sample_name").to_pylist(),
        )
    )
    edges = sorted(
        zip(
            samples.edges.column("sample_id").to_pylist(),
            samples.edges.column("acquisition_id").to_pylist(),
            samples.edges.column("barcode_id").to_pylist(),
        ),
        key=lambda e: (e[0], e[1], -1 if e[2] is None else e[2]),
    )
    payload = json.dumps({"samples": rows, "edges": edges}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_value(text: str, typ: str, where: str):
    if typ in ("string", "category"):
        return text
    if typ == "int":
        try:
            return int(text)
        except ValueError:
            raise SampleMetadataError(f"{where}: {text!r} is not an int") from None
    if typ == "float":
        try:
            value = float(text)
        except ValueError:
            raise SampleMetadataError(f"{where}: {text!r} is not a float") from None
        if not math.isfinite(value):
            raise SampleMetadataError(f"{where}: {text!r} is not a finite float")
        return value
    low = text.strip().lower()
    if low in _TRUE:
        return True
    if low in _FALSE:
        return False
    raise SampleMetadataError(
        f"{where}: {text!r} is not a bool (true / false, yes / no, 1 / 0)"
    )


def read_sample_metadata(path: str | Path, samples: Samples) -> SampleMetadata:
    """Read a sample-metadata TSV against ``samples``.

    The first column is ``sample_name``; every other column is ``name`` or
    ``name:type`` with a type of :data:`METADATA_TYPES` (an undeclared
    column is a string, never guessed from its values). One row per sample,
    every sample present; an empty cell is null. Refused, naming the row and
    column: a value that does not parse as its type, a name not among the
    samples or given twice, a sample missing, a reserved or malformed column
    name, more than :data:`MAX_METADATA_COLUMNS` columns.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise SampleMetadataError(f"cannot read {path}: {exc}") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SampleMetadataError(f"{path} is not UTF-8 ({exc})") from None
    rows = [r for r in csv.reader(text.splitlines(), delimiter="\t") if any(c.strip() for c in r)]
    if not rows:
        raise SampleMetadataError(f"{path} is empty")
    header = [h.strip() for h in rows[0]]
    if not header or header[0] != "sample_name":
        raise SampleMetadataError(
            f"{path}: the first column must be sample_name (found {header[0] if header else ''!r})"
        )
    columns: list[tuple[str, str]] = []
    for h in header[1:]:
        name, _, typ = h.partition(":")
        name, typ = name.strip(), (typ.strip().lower() or "string")
        if name in _RESERVED:
            raise SampleMetadataError(f"{path}: {name!r} is reserved")
        if not _COLUMN_NAME.fullmatch(name):
            raise SampleMetadataError(
                f"{path}: column {name!r}: names are letters, digits and _ "
                f"(not starting with a digit), at most 64"
            )
        if typ not in METADATA_TYPES:
            raise SampleMetadataError(
                f"{path}: column {name!r}: type {typ!r} is not one of {sorted(METADATA_TYPES)}"
            )
        if name in dict(columns):
            raise SampleMetadataError(f"{path}: column {name!r} is given twice")
        columns.append((name, typ))
    if len(columns) > MAX_METADATA_COLUMNS:
        raise SampleMetadataError(
            f"{path}: {len(columns)} columns; at most {MAX_METADATA_COLUMNS}"
        )
    by_name = dict(
        zip(
            samples.samples.column("sample_name").to_pylist(),
            samples.samples.column("sample_id").to_pylist(),
        )
    )
    values: dict[int, list] = {}
    levels: dict[str, list[str]] = {c: [] for c, t in columns if t == "category"}
    for n, row in enumerate(rows[1:], start=2):
        if len(row) > len(header):
            raise SampleMetadataError(f"{path} row {n}: {len(row)} cells, the header has {len(header)}")
        row = row + [""] * (len(header) - len(row))
        name = row[0].strip()
        if name not in by_name:
            raise SampleMetadataError(f"{path} row {n}: {name!r} is not a sample")
        sid = int(by_name[name])
        if sid in values:
            raise SampleMetadataError(f"{path} row {n}: {name!r} is given twice")
        got = []
        for (col, typ), cell in zip(columns, row[1:]):
            cell = cell.strip()
            if cell == "":
                got.append(None)
                continue
            v = _parse_value(cell, typ, f"{path} row {n}, column {col!r}")
            if typ == "category" and v not in levels[col]:
                levels[col].append(v)
            got.append(v)
        values[sid] = got
    missing = sorted(set(by_name) - {n for n, i in by_name.items() if int(i) in values})
    if missing:
        raise SampleMetadataError(
            f"{path}: no row for {len(missing)} sample(s): {missing[:5]}"
            f"{'...' if len(missing) > 5 else ''}"
        )
    ids = sorted(values)
    table = pa.table(
        {
            "sample_id": pa.array(ids, pa.int64()),
            **{
                col: pa.array([values[i][k] for i in ids], METADATA_TYPES[typ])
                for k, (col, typ) in enumerate(columns)
            },
        }
    )
    return SampleMetadata(
        table=table,
        types=dict(columns),
        levels=levels,
        source={"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()},
        base_digest=samples_digest(samples),
    )


# ──────────────────────────────────────────────────────────────────────
# ParquetDir persistence
# ──────────────────────────────────────────────────────────────────────
#
# Mirrors ``constellation.sequencing.reference.annotation_io``'s ParquetDir
# Reader/Writer. Demux writes ``<demux-dir>/samples/`` so align +
# cluster can ``load_samples`` it back without re-parsing the TSV.

_SAMPLES_SCHEMA_VERSION = 1
_SAMPLES_FORMAT_NAME = "parquet_dir"


def save_samples(samples: Samples, path: str | Path, **opts: Any) -> None:
    """Write a :class:`Samples` to a ParquetDir bundle at ``path``.

    Layout::

        <path>/samples.parquet
        <path>/edges.parquet
        <path>/manifest.json
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    pq.write_table(samples.samples, p / "samples.parquet")
    pq.write_table(samples.edges, p / "edges.parquet")
    tables = ["samples", "edges"]
    if samples.metadata is not None:
        save_metadata(samples.metadata, p)
        tables.append("metadata")
    else:
        for name in (METADATA_FILE, METADATA_RECORD):
            (p / name).unlink(missing_ok=True)
    manifest = {
        "format": _SAMPLES_FORMAT_NAME,
        "tables": tables,
        "container": "Samples",
        "schema_version": _SAMPLES_SCHEMA_VERSION,
    }
    (p / "manifest.json").write_text(json.dumps(manifest, indent=2))


METADATA_FILE = "metadata.parquet"
METADATA_RECORD = "metadata.json"


def save_metadata(metadata: SampleMetadata, path: str | Path) -> None:
    """``metadata.parquet`` and ``metadata.json`` in the bundle at ``path``."""
    p = Path(path)
    pq.write_table(metadata.table, p / METADATA_FILE)
    (p / METADATA_RECORD).write_text(
        json.dumps(metadata.record(), indent=1, sort_keys=True) + "\n"
    )


def load_metadata(path: str | Path) -> SampleMetadata | None:
    """The bundle's metadata, or None where it has none."""
    p = Path(path)
    if not (p / METADATA_RECORD).is_file():
        return None
    try:
        record = json.loads((p / METADATA_RECORD).read_text())
    except (OSError, ValueError) as exc:
        raise SampleMetadataError(f"{p / METADATA_RECORD}: unreadable ({exc})") from None
    return SampleMetadata.from_record(pq.read_table(p / METADATA_FILE), record)


def load_samples(path: str | Path, **opts: Any) -> Samples:
    """Read a :class:`Samples` from a ParquetDir bundle written by
    :func:`save_samples`."""
    p = Path(path)
    samples_table = pq.read_table(p / "samples.parquet")
    edges_table = pq.read_table(p / "edges.parquet")
    return Samples(samples=samples_table, edges=edges_table, metadata=load_metadata(p))


__all__ = [
    "METADATA_FILE",
    "METADATA_RECORD",
    "METADATA_TYPES",
    "SAMPLE_TABLE",
    "SAMPLE_ACQUISITION_EDGE",
    "SampleMetadata",
    "SampleMetadataError",
    "Samples",
    "load_metadata",
    "read_sample_metadata",
    "samples_digest",
    "save_metadata",
    "save_samples",
    "load_samples",
]
