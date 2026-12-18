"""Selections (docs/plans/explore-v2.md §3.6): every selection a snapshot.

A selection is a set of row ids (cluster ids) under one population, with a
**membership digest** (xxh3-128 of the population digest and the sorted
ids, as 8-byte little-endian integers), its count and a provenance: what
made it (a query, an upload by hand, an operation on other selections
named by their digests, a reconciliation). It is never re-evaluated by
itself; refreshing it is an explicit action that makes another snapshot.

The digest is the handle: a selection is uploaded (or made) once and named
by it in any number of queries. The handle names a **membership**, not
how it was made: two operations giving the same ids (``cluster_id < 5``
and ``cluster_id <= 4``, a hand selection equal to a query's) share one
held entry, which keeps no provenance, and each operation's answer carries
its own; the client keeps it (Codex, 2026-12-17: the second snapshot had
taken the first's query, and would have refreshed it). Held selections live in the process's
byte-bounded budget like anything else Explore derives, keyed
``("selection", digest)``; one evicted is answered with
:class:`SelectionUnknown` (409), and the client, which keeps every
selection's ids, uploads it again.

Nothing here knows a modality: ids are int64, a population is a string.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa

from constellation.viz.explore.budget import Lease, MemoryBudget

#: A selection's name in a query (``in set <name>``).
SELECTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")
#: A membership digest, as the handle is written.
DIGEST = re.compile(r"[0-9a-f]{32}")
#: A provenance's JSON, at most.
MAX_PROVENANCE = 64 * 1024
OPERATIONS = ("union", "intersection", "difference")
#: The schema metadata key an uploaded or returned selection carries.
META_KEY = "constellation.selection"


class SelectionError(ValueError):
    """A selection that cannot be made or used as asked (422 unless
    ``status`` says otherwise), naming the field."""

    status = 422

    def __init__(self, message: str, field: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.field = field

    def to_json(self) -> dict:
        return {"error": self.message, "field": self.field}


class SelectionUnknown(SelectionError):
    """A handle the server does not hold (never uploaded, or evicted)."""

    status = 409

    def __init__(self, digest: str, field: str = "") -> None:
        super().__init__(
            f"selection {digest} is not held here: upload its ids again", field
        )
        self.digest = digest

    def to_json(self) -> dict:
        return {"error": "selection_unknown", "handle": self.digest,
                "detail": self.message, "field": self.field}


class SelectionPopulation(SelectionError):
    """A selection of another population than the revision asked (§3.1)."""

    status = 409


def membership_digest(ids: np.ndarray, population: str) -> str:
    """The membership digest of ``ids`` (sorted, unique) under ``population``."""
    import xxhash

    h = xxhash.xxh3_128()
    h.update(population.encode("ascii"))
    h.update(b"\x00")
    h.update(np.ascontiguousarray(ids, dtype="<i8").tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Selection:
    """A snapshot: sorted unique ids, their population and provenance."""

    ids: np.ndarray
    population: str
    provenance: Mapping = field(default_factory=dict)
    digest: str = ""

    @classmethod
    def make(cls, ids, population: str, provenance: Mapping | None = None) -> Selection:
        arr = np.unique(np.asarray(ids, dtype=np.int64))
        arr.setflags(write=False)
        prov = dict(provenance or {})
        if len(json.dumps(prov, default=str)) > MAX_PROVENANCE:
            raise SelectionError(f"a provenance is at most {MAX_PROVENANCE} bytes of JSON", "provenance")
        return cls(arr, population, prov, membership_digest(arr, population))

    @property
    def count(self) -> int:
        return int(self.ids.size)

    @property
    def nbytes(self) -> int:
        return int(self.ids.nbytes) + 256

    def describe(self) -> dict:
        return {
            "selection": self.digest,
            "count": self.count,
            "population": self.population,
            "provenance": dict(self.provenance),
        }

    def to_arrow(self, extra: Mapping | None = None) -> pa.Table:
        """The ids as one int64 column, the description in the schema's
        metadata (``constellation.selection``)."""
        meta = {**self.describe(), **dict(extra or {})}
        t = pa.table({"cluster_id": pa.array(self.ids, pa.int64())})
        return t.replace_schema_metadata({META_KEY: json.dumps(meta, default=str)})


def from_arrow(table: pa.Table) -> tuple[np.ndarray, str | None, dict]:
    """The ids, population and provenance an uploaded table carries: one
    integer column; its metadata's ``constellation.selection`` (or a bare
    ``population`` key) gives the population."""
    if table.num_columns != 1:
        raise SelectionError(f"a selection is one column of ids ({table.num_columns} given)", "ids")
    col = table.column(0)
    if not pa.types.is_integer(col.type):
        raise SelectionError(f"a selection's ids are integers ({col.type} given)", "ids")
    if col.null_count:
        raise SelectionError("a selection's ids are never null", "ids")
    meta = table.schema.metadata or {}
    info: dict = {}
    raw = meta.get(META_KEY.encode())
    if raw is not None:
        try:
            info = json.loads(raw)
        except ValueError:
            raise SelectionError(f"{META_KEY} is not JSON", "metadata") from None
        if not isinstance(info, dict):
            raise SelectionError(f"{META_KEY} is a JSON object", "metadata")
    population = info.get("population")
    if population is None and b"population" in meta:
        population = meta[b"population"].decode()
    if population is not None and not isinstance(population, str):
        raise SelectionError("a selection's population is a string", "population")
    prov = info.get("provenance") or {"kind": "hand"}
    if not isinstance(prov, dict):
        raise SelectionError("a selection's provenance is a JSON object", "provenance")
    ids = col.to_numpy() if isinstance(col, pa.Array) else col.combine_chunks().to_numpy(zero_copy_only=False)
    return np.asarray(ids, dtype=np.int64), population, prov


# ── held selections ───────────────────────────────────────────────────


def key(digest: str) -> tuple:
    return ("selection", digest)


def hold(budget: MemoryBudget, sel: Selection) -> Selection:
    """Keep ``sel``'s membership (evictable; the ids already held under its
    digest are reused) and return ``sel`` with its own provenance."""
    from dataclasses import replace

    bare = replace(sel, provenance={})
    got = budget.put(key(sel.digest), bare, sel.nbytes, what=f"selection {sel.digest}")
    return replace(got, provenance=dict(sel.provenance))


def held(budget: MemoryBudget, digest: str, lease: Lease, *, field: str = "") -> Selection:
    """The membership ``digest`` names, held by ``lease`` (no provenance:
    that is each operation's)."""
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise SelectionError(f"{digest!r} is no selection handle (32 hex digits)", field)
    got = budget.acquire(key(digest), lease)
    if got is None:
        raise SelectionUnknown(digest, field)
    return got


@dataclass(frozen=True)
class SelectionRef:
    """A query's reference to a selection: its handle, and what the client
    believes of it (checked, never trusted)."""

    digest: str
    population: str | None = None
    count: int | None = None


def parse_ref(name: str, raw) -> SelectionRef:
    where = f"selections.{name}"
    if not SELECTION_NAME.fullmatch(name):
        raise SelectionError(f"{name!r} is no selection name ([A-Za-z_][A-Za-z0-9_]{{0,31}})", where)
    if isinstance(raw, str):
        raw = {"digest": raw}
    if not isinstance(raw, Mapping):
        raise SelectionError("a selection is its handle, or {digest, population, count}", where)
    unknown = sorted(set(raw) - {"digest", "population", "count"})
    if unknown:
        raise SelectionError(f"unknown field(s) {', '.join(unknown)}", where)
    digest = raw.get("digest")
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise SelectionError(f"{digest!r} is no selection handle (32 hex digits)", where)
    pop = raw.get("population")
    if pop is not None and not isinstance(pop, str):
        raise SelectionError("population is a string", where)
    count = raw.get("count")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise SelectionError("count is a non-negative integer", where)
    return SelectionRef(digest, pop, count)


def check_ref(ref: SelectionRef, sel: Selection, population: str, *, field: str = "") -> None:
    """A held selection against what the query says of it and the revision
    answering it."""
    if sel.population != population:
        raise SelectionPopulation(
            f"selection {sel.digest} is of population {sel.population}; this revision "
            f"holds population {population}: reconcile it by consensus first",
            field,
        )
    if ref.population is not None and ref.population != sel.population:
        raise SelectionPopulation(
            f"the query says selection {sel.digest} is of population {ref.population}; "
            f"it is of {sel.population}",
            field,
        )
    if ref.count is not None and ref.count != sel.count:
        raise SelectionError(
            f"the query says selection {sel.digest} holds {ref.count} ids; it holds {sel.count}",
            field,
        )


# ── operations ────────────────────────────────────────────────────────


def combine(op: str, operands: Sequence[Selection]) -> Selection:
    """``union``, ``intersection`` or ``difference`` (the first less every
    other) of selections of one population: a new snapshot naming its
    operands."""
    if op not in OPERATIONS:
        raise SelectionError(f"an operation is one of {', '.join(OPERATIONS)}", "op")
    if not operands:
        raise SelectionError("an operation takes at least one selection", "operands")
    pops = {s.population for s in operands}
    if len(pops) > 1:
        raise SelectionPopulation(
            "the selections are of different populations: reconcile them first", "operands"
        )
    ids = operands[0].ids
    for s in operands[1:]:
        if op == "union":
            ids = np.union1d(ids, s.ids)
        elif op == "intersection":
            ids = np.intersect1d(ids, s.ids, assume_unique=True)
        else:
            ids = np.setdiff1d(ids, s.ids, assume_unique=True)
    prov = {"kind": "operation", "op": op, "operands": [s.digest for s in operands]}
    return Selection.make(ids, operands[0].population, prov)


def members(ids: np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    """A boolean per row: whether its id is among ``ids`` (sorted)."""
    if ids.size == 0:
        return np.zeros(row_ids.size, np.bool_)
    pos = np.searchsorted(ids, row_ids)
    pos[pos >= ids.size] = 0
    return ids[pos] == row_ids


def diff(old: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ids added and removed going from ``old`` to ``new`` (both sorted)."""
    return (
        np.setdiff1d(new, old, assume_unique=True),
        np.setdiff1d(old, new, assume_unique=True),
    )


def map_by_key(
    old_ids: np.ndarray,
    old_keys: np.ndarray,
    new_ids: np.ndarray,
    new_keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Map ``old_ids`` onto the new population through a key both carry
    (the consensus digest, as fixed-width bytes or any comparable values):
    the new ids whose key some old id has, the old ids whose key no new id
    has, and how many old keys name more than one new id (all kept)."""
    if old_ids.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), 0
    found = np.isin(old_keys, new_keys)
    unmatched = np.sort(old_ids[~found])
    wanted = np.isin(new_keys, old_keys[found])
    mapped = np.unique(new_ids[wanted])
    # an old key held by several new ids
    _vals, counts = np.unique(new_keys[wanted], return_counts=True)
    return mapped, unmatched, int((counts > 1).sum())


__all__ = [
    "DIGEST",
    "META_KEY",
    "OPERATIONS",
    "SELECTION_NAME",
    "Selection",
    "SelectionError",
    "SelectionPopulation",
    "SelectionRef",
    "SelectionUnknown",
    "check_ref",
    "combine",
    "diff",
    "from_arrow",
    "held",
    "hold",
    "map_by_key",
    "members",
    "membership_digest",
    "parse_ref",
]
