"""An annotator's own feature-table summary (PR3a §2.4).

The feature table gives each feature set its shape's default summary
(counts, a best hit, ...). An annotator class may give its own, for all of
its sets together, when the default cannot say what a reader needs (Pfam's
architecture after clan competition, say). The contract:

- ``summary_columns(identity) -> tuple[SummaryColumn, ...]`` (classmethod):
  the columns, declared from the identity alone, so the table's schema
  depends on the request and never on what is cached. Each column belongs
  to one of the identity's feature sets.
- ``feature_summary(ctx: SummaryContext) -> pa.Table`` (classmethod): one
  row per key of ``ctx.keys``, the key columns and then exactly the
  declared columns, of their declared types.
- ``SUMMARY_VERSION`` (class attribute, int): enters the published
  feature table's report and descriptors, so a change publishes a new
  stage on the next export without recomputing the store.

A summary reads only its own identity's feature sets (``ctx.rows``) and
the store's auxiliary files (``ctx.auxiliary``): never another
annotator's results, a database or a tool, so it runs where the store was
copied with nothing installed (§2.2).

Nulls: a column is null for every key whose feature set is not ``hit``.
For a ``hit`` key it is not null, unless the column is declared
``nullable_when_hit`` (a value the hit may lack: a COG letter, say).

A summary that raises, or answers with another schema, another set of
keys or nulls against the rule, is an :class:`AnnotatorContractError`;
the export publishes nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.base import AnnotatorContractError
from constellation.annotation.schemas import HIT

__all__ = [
    "SummaryColumn",
    "SummaryContext",
    "has_summary",
    "run_summary",
]

_KEY = ["content_id", "seq_digest"]
_DTYPES = ("int32", "int64", "float64", "string", "bool")


@dataclass(frozen=True)
class SummaryColumn:
    """One column of an annotator's summary."""

    feature_set: str
    name: str
    dtype: str
    kind: str
    description: str
    reducer: str | None = None
    levels: tuple[str, ...] = ()
    nullable_when_hit: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPES:
            raise ValueError(f"summary column {self.name}: dtype {self.dtype!r} not in {_DTYPES}")

    @property
    def arrow_type(self) -> pa.DataType:
        return pa.type_for_alias(self.dtype)


@dataclass(frozen=True)
class SummaryContext:
    """What a summary is given."""

    identity: dict[str, Any]
    #: The in-scope protein keys (``content_id``, ``seq_digest``), each once.
    keys: pa.Table
    #: Each key's chosen state per feature set of this identity
    #: (``content_id, seq_digest, feature_set, state``); a key absent for a
    #: set has no state there (not cached).
    states: pa.Table
    #: Feature set → its result rows for the keys in scope.
    rows: Mapping[str, pa.Table]
    #: The store's copy of an auxiliary file, by name.
    auxiliary: Callable[[str], Path] = field(default=lambda name: Path(name))


def has_summary(cls: type) -> bool:
    return callable(getattr(cls, "feature_summary", None))


def run_summary(cls: type, ctx: SummaryContext) -> tuple[pa.Table, tuple[SummaryColumn, ...]]:
    """``cls``'s summary of ``ctx``, checked against the contract, in the
    order of ``ctx.keys``."""
    name = getattr(cls, "name", cls.__name__)
    version = getattr(cls, "SUMMARY_VERSION", None)
    if not isinstance(version, int):
        raise AnnotatorContractError(f"{name}: a summarizing annotator needs an int SUMMARY_VERSION")
    columns = tuple(cls.summary_columns(ctx.identity))
    names = [c.name for c in columns]
    if len(set(names)) != len(names) or set(names) & set(_KEY):
        raise AnnotatorContractError(f"{name}: summary columns named twice or as a key: {names}")
    from constellation.annotation.store import CacheError

    try:
        table = cls.feature_summary(ctx)
    except (AnnotatorContractError, CacheError):
        raise  # a damaged store is the store's fault, not the annotator's
    except Exception as exc:
        raise AnnotatorContractError(
            f"{name}: its summary raised {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(table, pa.Table):
        raise AnnotatorContractError(f"{name}: its summary is a {type(table).__name__}, not a table")
    want = [*_KEY, *names]
    if table.column_names != want:
        raise AnnotatorContractError(
            f"{name}: summary columns {table.column_names}, not {want}"
        )
    for c in columns:
        if table.schema.field(c.name).type != c.arrow_type:
            raise AnnotatorContractError(
                f"{name}: summary column {c.name} is {table.schema.field(c.name).type}, not {c.dtype}"
            )
    n = ctx.keys.num_rows
    order = ctx.keys.select(_KEY).append_column("_i", pa.array(range(n), pa.int64()))
    if table.num_rows != n:
        raise AnnotatorContractError(f"{name}: summary of {table.num_rows} rows for {n} keys")
    joined = order.join(table, _KEY, join_type="inner", use_threads=False)
    if joined.num_rows != n or pc.count_distinct(joined.column("_i")).as_py() != n:
        raise AnnotatorContractError(f"{name}: summary rows are not the keys given, each once")
    joined = joined.sort_by("_i").drop_columns(["_i"]).select(want)

    # The null rule, per column and its feature set's state.
    for fs in sorted({c.feature_set for c in columns}):
        st = ctx.states.filter(pc.equal(ctx.states.column("feature_set"), fs))
        hit = (
            order.join(
                st.select([*_KEY, "state"]), _KEY, join_type="left outer", use_threads=False
            )
            .sort_by("_i")
            .column("state")
        )
        is_hit = pc.fill_null(pc.equal(hit, HIT), False)
        for c in (c for c in columns if c.feature_set == fs):
            valid = pc.is_valid(joined.column(c.name))
            if pc.any(pc.and_(pc.invert(is_hit), valid)).as_py():
                raise AnnotatorContractError(
                    f"{name}: summary column {c.name} has a value where {fs} is not hit"
                )
            if not c.nullable_when_hit and pc.any(pc.and_(is_hit, pc.invert(valid))).as_py():
                raise AnnotatorContractError(
                    f"{name}: summary column {c.name} is null where {fs} is hit"
                )
    return joined, columns
