"""The column catalogue (docs/plans/explore-v2.md §3.3.1).

Every column a query may name, with what it is: a stable ``id`` built from
structured parts (never from user text), a ``label`` for display, a
``role`` that decides how the filter treats it (§3.4's truth table), an
``owner``, its provenance and licence, its logical type, kind, levels and
units. A modality builds its catalogue; nothing here knows what a column
holds or where it is read from (``source`` is the modality's own key).

Names a user writes are resolved by id first, then by alias (a column's
bare name, ``n_reads`` or ``homology.swissprot__identity``) where the alias
is unique; the canonical form of a filter always names the id.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import pyarrow as pa

#: The semantics of a query: the truth table and the column-id rules. A
#: change to either is a new version, and a query names the one it is of.
SEMANTICS_VERSION = 1

INDEX = "index"
FEATURE_VALUE = "feature_value"
FEATURE_STATE = "feature_state"
FEATURE_REASON = "feature_reason"
QUANTITY = "quantity"
GROUPING = "grouping"
ROLES = (INDEX, FEATURE_VALUE, FEATURE_STATE, FEATURE_REASON, QUANTITY, GROUPING)

#: C7's states, in the order a state column sorts.
STATES = ("hit", "no_hit", "refused", "failed", "not_in_scope")

#: Logical types a column has (what the grammar checks literals against).
INT, FLOAT, STRING, BOOL, BINARY = "int", "float", "string", "bool", "binary"
TYPES = (INT, FLOAT, STRING, BOOL, BINARY)

#: One part of a column id: a name made of these.
ID_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
#: A grouping's name (§3.3.1).
GROUPING_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")


class CatalogueError(KeyError):
    """A name that is no column, or names several."""

    def __str__(self) -> str:  # KeyError quotes its message otherwise
        return str(self.args[0]) if self.args else ""


def logical_type(typ: pa.DataType) -> str:
    """The logical type of an Arrow type."""
    if pa.types.is_dictionary(typ):
        typ = typ.value_type
    if pa.types.is_integer(typ):
        return INT
    if pa.types.is_floating(typ):
        return FLOAT
    if pa.types.is_string(typ) or pa.types.is_large_string(typ):
        return STRING
    if pa.types.is_boolean(typ):
        return BOOL
    if pa.types.is_binary(typ) or pa.types.is_fixed_size_binary(typ) or pa.types.is_large_binary(typ):
        return BINARY
    raise TypeError(f"no logical type for {typ}")


_DTYPES = {
    "int8": INT, "int16": INT, "int32": INT, "int64": INT,
    "uint8": INT, "uint16": INT, "uint32": INT, "uint64": INT,
    "float": FLOAT, "float32": FLOAT, "double": FLOAT, "float64": FLOAT, "halffloat": FLOAT,
    "string": STRING, "large_string": STRING, "utf8": STRING,
    "bool": BOOL, "boolean": BOOL,
    "binary": BINARY, "large_binary": BINARY,
}


def logical_of_alias(dtype: str) -> str:
    """The logical type of a descriptor's ``dtype`` (an Arrow type alias)."""
    try:
        return _DTYPES[dtype]
    except KeyError:
        if dtype.startswith("fixed_size_binary"):
            return BINARY
        raise TypeError(f"no logical type for dtype {dtype!r}") from None


def column_id(*parts: str | int) -> str:
    """A column id from structured parts, each checked; never user text."""
    out = []
    for p in parts:
        p = str(p)
        if not ID_PART.fullmatch(p):
            raise ValueError(f"{p!r} cannot be part of a column id")
        out.append(p)
    return ".".join(out)


@dataclass(frozen=True)
class Column:
    """One column of the catalogue."""

    id: str
    label: str
    role: str
    owner: str
    type: str
    kind: str = ""
    description: str = ""
    provenance: str | None = None
    licence: str | None = None
    levels: tuple[str, ...] | None = None
    units: str | None = None
    feature_set: str | None = None
    #: the id of the state column that gates a feature value (§3.4)
    state_column: str | None = None
    reducer: str | None = None
    aliases: tuple[str, ...] = ()
    #: the modality's key for reading it (opaque here)
    source: tuple = ()
    extra: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"{self.id}: role {self.role!r} is not one of {ROLES}")
        if self.type not in TYPES:
            raise ValueError(f"{self.id}: type {self.type!r} is not one of {TYPES}")
        if self.role == FEATURE_VALUE and not self.state_column:
            raise ValueError(f"{self.id}: a feature value names its state column")

    @property
    def filterable(self) -> bool:
        return True

    @property
    def sortable(self) -> bool:
        """Binary columns are filtered by equality only and never sorted."""
        return self.type != BINARY

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "role": self.role,
            "owner": self.owner,
            "provenance": self.provenance,
            "licence": self.licence,
            "type": self.type,
            "kind": self.kind,
            "levels": list(self.levels) if self.levels is not None else None,
            "units": self.units,
            "description": self.description,
            "feature_set": self.feature_set,
            "state_column": self.state_column,
            "reducer": self.reducer,
            "aliases": list(self.aliases),
            "filterable": self.filterable,
            "sortable": self.sortable,
            **dict(self.extra),
        }


class Catalogue:
    """Columns by id, with alias resolution and the feature sets' state
    columns (for ``<set> is <state>``)."""

    def __init__(self, columns: Iterable[Column]) -> None:
        self.columns: dict[str, Column] = {}
        self._aliases: dict[str, list[str]] = {}
        self.sets: dict[str, str] = {}
        for c in columns:
            if c.id in self.columns:
                raise ValueError(f"column id {c.id!r} given twice")
            self.columns[c.id] = c
        for c in self.columns.values():
            for a in c.aliases:
                if a in self.columns:
                    continue  # an id is never shadowed by an alias
                self._aliases.setdefault(a, []).append(c.id)
            if c.role == FEATURE_STATE and c.feature_set:
                self.sets[c.feature_set] = c.id

    def __contains__(self, cid: str) -> bool:
        return cid in self.columns

    def __getitem__(self, cid: str) -> Column:
        return self.columns[cid]

    def __iter__(self):
        return iter(self.columns.values())

    def __len__(self) -> int:
        return len(self.columns)

    def resolve(self, name: str) -> Column:
        """The column ``name`` is: an id, else a unique alias."""
        if name in self.columns:
            return self.columns[name]
        ids = self._aliases.get(name, [])
        if len(ids) == 1:
            return self.columns[ids[0]]
        if len(ids) > 1:
            raise CatalogueError(f"{name!r} names several columns: {sorted(ids)}; give its id")
        raise CatalogueError(f"no column {name!r}")

    def state_of_set(self, name: str) -> Column:
        if name in self.sets:
            return self.columns[self.sets[name]]
        raise CatalogueError(f"no feature set {name!r}")

    def with_columns(self, extra: Iterable[Column]) -> "Catalogue":
        return Catalogue([*self.columns.values(), *extra])

    def to_json(self) -> list[dict]:
        return [c.to_json() for c in self.columns.values()]


__all__ = [
    "BINARY",
    "BOOL",
    "Catalogue",
    "CatalogueError",
    "Column",
    "FEATURE_REASON",
    "FEATURE_STATE",
    "FEATURE_VALUE",
    "FLOAT",
    "GROUPING",
    "GROUPING_NAME",
    "INDEX",
    "INT",
    "QUANTITY",
    "ROLES",
    "SEMANTICS_VERSION",
    "STATES",
    "STRING",
    "TYPES",
    "column_id",
    "logical_of_alias",
    "logical_type",
]
