"""The query model (docs/plans/explore-v2.md §3.3): one immutable
specification behind the list, the groups and (later) selections, pages
and saved views.

:func:`parse_query` reads the request's JSON and checks its shape;
:func:`resolve` checks it against a catalogue and gives a :class:`Plan`,
with every reference resolved and the query's identity: a digest of its
canonical form. A refusal is :class:`QueryError` (422), or a
:class:`~constellation.viz.explore.grammar.FilterError` with the position
in the filter's text; nothing is computed before resolution succeeds.

What the identities cover:

- ``id`` (the query): revision, population, the canonical filter, the
  ordered sort keys, the grouping by, the group's key, the columns, the
  window and the semantics version;
- ``rows_id`` (the permutation a list or a group's members reads): the
  same less columns and window, so every page of a query and every column
  choice share one permutation;
- ``groups_id`` (the group table): revision, population, filter, the
  grouping by, the group order and the aggregated columns.

Each also covers what its parts reference, resolved (§3.3): the definition
digest of every grouping (§3.5) whose columns it reads, and the membership
digest of every selection (§3.6) its filter or those groupings' scopes
name. A grouping or selection defined but not referenced changes nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from constellation.viz.explore import catalogue as K
from constellation.viz.explore import grouping as G
from constellation.viz.explore import selections as S
from constellation.viz.explore.filter import compile_filter, needed, selections_used
from constellation.viz.explore.grammar import Node

MAX_SORT = 3
MAX_COLUMNS = 256
MAX_LIMIT = 5000
#: Group-level fields a group order may name, beside aggregated columns.
GROUP_FIELDS = ("key", "size", "reads")
DIRECTIONS = ("ascending", "descending")


class QueryError(ValueError):
    """A query that cannot be answered as asked (422, or ``status``),
    naming the field."""

    def __init__(self, message: str, field: str = "", status: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.status = status

    def to_json(self) -> dict:
        return {"error": self.message, "field": self.field}


_UNSET = object()


@dataclass(frozen=True)
class ExploreQuery:
    revision: str | None = None
    population: str | None = None
    columns: tuple[str, ...] = ()
    filter: str = ""
    sort: tuple[tuple[str, str], ...] = ()
    group_by: str | None = None
    group_sort: tuple[tuple[str, str], ...] = ()
    #: present: the members of this group (``None`` is the null group)
    group_key: object = _UNSET
    offset: int = 0
    limit: int = 200
    semantics: int = K.SEMANTICS_VERSION
    groupings: Mapping = field(default_factory=dict)
    selections: Mapping = field(default_factory=dict)

    @property
    def members(self) -> bool:
        return self.group_key is not _UNSET


def _keys(raw, name: str) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise QueryError(f"{name} is a list of [column, direction]", name)
    out = []
    for i, k in enumerate(raw):
        if isinstance(k, str):
            k = [k, "ascending"]
        if isinstance(k, dict):
            k = [k.get("column"), k.get("direction", "ascending")]
        if not (isinstance(k, list) and len(k) == 2 and isinstance(k[0], str)):
            raise QueryError(f"{name}[{i}] is [column, direction]", f"{name}[{i}]")
        if k[1] not in DIRECTIONS:
            raise QueryError(f"{name}[{i}]: a direction is ascending or descending", f"{name}[{i}]")
        out.append((k[0], k[1]))
    if len(out) > MAX_SORT:
        raise QueryError(f"at most {MAX_SORT} sort keys", name)
    return tuple(out)


def _int(raw, name: str, lo: int, hi: int, default: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or not lo <= raw <= hi:
        raise QueryError(f"{name} is an integer in [{lo}, {hi}]", name)
    return raw


_FIELDS = {
    "revision", "population", "columns", "filter", "sort", "group_by", "group_sort",
    "group_key", "offset", "limit", "window", "semantics", "groupings", "selections",
}


def parse_query(body: Mapping) -> ExploreQuery:
    """An :class:`ExploreQuery` from the request's JSON, its shape checked."""
    if not isinstance(body, Mapping):
        raise QueryError("a query is a JSON object")
    unknown = sorted(set(body) - _FIELDS)
    if unknown:
        raise QueryError(f"unknown field(s): {', '.join(unknown)}", unknown[0])
    for name in ("revision", "population", "filter", "group_by"):
        if body.get(name) is not None and not isinstance(body[name], str):
            raise QueryError(f"{name} is a string", name)
    cols = body.get("columns") or []
    if not isinstance(cols, list) or not all(isinstance(c, str) for c in cols):
        raise QueryError("columns is a list of column ids", "columns")
    if len(cols) > MAX_COLUMNS:
        raise QueryError(f"at most {MAX_COLUMNS} columns", "columns")
    window = body.get("window") or {}
    if not isinstance(window, Mapping):
        raise QueryError("window is {offset, limit}", "window")
    offset = _int(window.get("offset", body.get("offset")), "offset", 0, 2**62, 0)
    limit = _int(window.get("limit", body.get("limit")), "limit", 0, MAX_LIMIT, 200)
    semantics = _int(body.get("semantics"), "semantics", 0, 2**31, K.SEMANTICS_VERSION)
    if semantics != K.SEMANTICS_VERSION:
        raise QueryError(
            f"this server answers semantics {K.SEMANTICS_VERSION}; the query is of {semantics}",
            "semantics",
        )
    for name in ("groupings", "selections"):
        got = body.get(name) or {}
        if not isinstance(got, Mapping):
            raise QueryError(f"{name} is an object by name", name)
    if len(body.get("groupings") or {}) > G.MAX_GROUPINGS:
        raise QueryError(f"at most {G.MAX_GROUPINGS} groupings", "groupings")
    refs = {}
    for name, raw in (body.get("selections") or {}).items():
        try:
            refs[name] = S.parse_ref(name, raw)
        except S.SelectionError as exc:
            raise QueryError(exc.message, exc.field) from None
    extra = {}
    if "group_key" in body:
        extra["group_key"] = body["group_key"]
    return ExploreQuery(
        revision=body.get("revision"),
        population=body.get("population"),
        columns=tuple(dict.fromkeys(cols)),
        filter=body.get("filter") or "",
        sort=_keys(body.get("sort"), "sort"),
        group_by=body.get("group_by"),
        group_sort=_keys(body.get("group_sort"), "group_sort"),
        offset=offset,
        limit=limit,
        semantics=semantics,
        groupings=dict(body.get("groupings") or {}),
        selections=refs,
        **extra,
    )


#: What decides which rows a query keeps: a snapshot's provenance is its
#: query in these fields only (§3.6).
MEMBERSHIP_FIELDS = ("semantics", "filter", "groupings", "selections", "group_by", "group_key")


def membership(raw: Mapping, *, digests: bool = True) -> dict:
    """The part of a query (raw or canonical) that decides which rows it
    keeps: its filter, groupings and selections, and the grouping by only
    with a group's key. Its columns, sorts, group order and window are
    presentation, and a snapshot never records them (Codex, 2026-12-17: a
    snapshot ordered by an aggregate kept the order without the column it
    sorted by, and could not be refreshed). Without ``digests``, a
    grouping's recorded digest is left out, as a definition takes none (a
    provenance recorded before is read the same way)."""
    if not isinstance(raw, Mapping):
        raise QueryError("a query is a JSON object")
    out = {k: raw[k] for k in MEMBERSHIP_FIELDS if k in raw}
    if "group_key" not in out:
        out.pop("group_by", None)
    if not digests and isinstance(out.get("groupings"), Mapping):
        out["groupings"] = {
            n: ({k: v for k, v in g.items() if k != "digest"} if isinstance(g, Mapping) else g)
            for n, g in out["groupings"].items()
        }
    return out


@dataclass(frozen=True)
class Plan:
    """A query resolved against one revision's catalogue."""

    query: ExploreQuery
    revision: str
    population: str
    columns: tuple[str, ...]
    filter: Node | None
    filter_text: str
    sort: tuple[tuple[str, str], ...]
    group_by: str | None
    group_sort: tuple[tuple[str, str], ...]
    group_key: object
    #: the aggregated columns of a group table (those declaring a reducer)
    aggregates: tuple[str, ...]
    #: every column the filter reads (state columns included)
    filter_columns: tuple[str, ...]
    id: str
    rows_id: str
    groups_id: str
    #: the catalogue the plan was resolved against: the revision's, with the
    #: columns of the query's groupings
    catalogue: K.Catalogue = field(default=None, compare=False, repr=False)
    #: the groupings the query references, by name
    groupings: Mapping[str, G.ResolvedGrouping] = field(default_factory=dict)
    #: the selections the query references (its filter, those groupings'
    #: scopes), by name
    selections: Mapping[str, S.SelectionRef] = field(default_factory=dict)

    @property
    def members(self) -> bool:
        return self.group_key is not _UNSET

    def canonical(self) -> dict:
        out = {
            "revision": self.revision,
            "population": self.population,
            "semantics": K.SEMANTICS_VERSION,
            "columns": list(self.columns),
            "filter": self.filter_text,
            "sort": [list(k) for k in self.sort],
            "group_by": self.group_by,
            "group_sort": [list(k) for k in self.group_sort],
            "window": {"offset": self.query.offset, "limit": self.query.limit},
        }
        if self.groupings:
            out["groupings"] = {
                n: {**g.canonical(), "digest": g.digest} for n, g in self.groupings.items()
            }
        if self.selections:
            out["selections"] = {n: r.digest for n, r in self.selections.items()}
        if self.members:
            out["group_key"] = _key_json(self.group_key)
        return out


def _key_json(v):
    if isinstance(v, bytes):
        return v.hex()
    if isinstance(v, int) and not isinstance(v, bool):
        return str(v)  # exact past 2^53
    return v


def _digest(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def group_key_value(col: K.Column, raw):
    """A group's key from JSON: ints may be strings (exact past 2^53),
    binary is hex, ``None`` is the null group."""
    if raw is None:
        return None
    try:
        if col.type == K.INT:
            if isinstance(raw, bool):
                raise ValueError
            v = int(raw)
            if isinstance(raw, float) and raw != v:
                raise ValueError
            return v
        if col.type == K.FLOAT:
            if isinstance(raw, bool):
                raise ValueError
            v = float(raw)
            if math.isnan(v) and not (isinstance(raw, str) and raw.lower() == "nan"):
                raise ValueError
            return v
        if col.type == K.STRING:
            if not isinstance(raw, str):
                raise ValueError
            return raw
        if col.type == K.BOOL:
            if not isinstance(raw, bool):
                raise ValueError
            return raw
        if col.type == K.BINARY:
            return bytes.fromhex(raw)
    except (TypeError, ValueError):
        pass
    raise QueryError(f"group_key {raw!r} is no {col.type} value of {col.id}", "group_key")


def _resolve_column(cat: K.Catalogue, name: str, where: str) -> K.Column:
    try:
        return cat.resolve(name)
    except K.CatalogueError as e:
        raise QueryError(str(e), where) from None


def _grouping_of(cat: K.Catalogue, cid: str) -> str | None:
    col = cat[cid]
    return col.source[1] if col.role == K.GROUPING and col.source[:1] == ("grouping",) else None


def resolve(
    query: ExploreQuery,
    catalogue: K.Catalogue,
    *,
    revision: str,
    population: str,
    layers: Mapping[str, Mapping] | None = None,
) -> Plan:
    """The query's plan on a revision (whose name and population the caller
    gives: the revision answering, its population; ``layers``, its layer
    descriptors by name, which groupings are built from)."""
    if query.population is not None and query.population != population:
        raise QueryError(
            f"the query is of population {query.population}; revision {revision} holds "
            f"population {population}",
            "population",
            409,
        )
    sel_digests = {n: r.digest for n, r in query.selections.items()}
    resolved: dict[str, G.ResolvedGrouping] = {}
    for name, raw in query.groupings.items():
        try:
            resolved[name] = G.resolve_grouping(
                name, raw, layers=layers or {}, catalogue=catalogue, selections=sel_digests
            )
        except G.GroupingError as exc:
            raise QueryError(exc.message, exc.field or f"groupings.{name}") from None
    cat = catalogue.with_columns([c for g in resolved.values() for c in g.columns()]) if resolved else catalogue
    columns = tuple(
        _resolve_column(cat, c, f"columns[{i}]").id for i, c in enumerate(query.columns)
    )
    node, text = compile_filter(query.filter, cat, selections=set(query.selections))
    sort = []
    for i, (name, d) in enumerate(query.sort):
        col = _resolve_column(cat, name, f"sort[{i}]")
        if not col.sortable:
            raise QueryError(f"{col.id} is {col.type}: it does not sort", f"sort[{i}]")
        if any(col.id == s for s, _ in sort):
            raise QueryError(f"{col.id} is sorted twice", f"sort[{i}]")
        sort.append((col.id, d))
    group_by = None
    aggregates: tuple[str, ...] = ()
    group_sort = []
    key = _UNSET
    if query.group_by is not None:
        gcol = _resolve_column(cat, query.group_by, "group_by")
        group_by = gcol.id
        aggregates = tuple(c for c in columns if cat[c].reducer and c != group_by)
        for i, (name, d) in enumerate(query.group_sort):
            if name in GROUP_FIELDS:
                group_sort.append((name, d))
                continue
            col = _resolve_column(cat, name, f"group_sort[{i}]")
            if col.id not in aggregates:
                raise QueryError(
                    f"{col.id} is no aggregate of this query's groups: a group sorts by "
                    f"{', '.join(GROUP_FIELDS)} or a column it aggregates",
                    f"group_sort[{i}]",
                )
            group_sort.append((col.id, d))
        if query.members:
            key = group_key_value(gcol, query.group_key)
    elif query.group_sort or query.members:
        raise QueryError("group_sort and group_key need group_by", "group_by")

    filter_columns = tuple(needed(node, cat))
    filter_sels = selections_used(node)

    def refs(cids) -> tuple[dict, dict]:
        """The groupings (name -> digest) and selections (name -> digest)
        the columns ``cids`` and the filter reference."""
        gs = {}
        for cid in cids:
            g = _grouping_of(cat, cid)
            if g is not None:
                gs[g] = resolved[g].digest
        ss = {s: sel_digests[s] for s in filter_sels}
        for g in gs:
            ss.update(resolved[g].selections)
        return dict(sorted(gs.items())), dict(sorted(ss.items()))

    rows_g, rows_s = refs([*filter_columns, *(c for c, _ in sort), *([group_by] if group_by else [])])
    groups_g, groups_s = refs([*filter_columns, *([group_by] if group_by else []), *aggregates])
    all_g, all_s = refs([*filter_columns, *(c for c, _ in sort), *([group_by] if group_by else []),
                         *aggregates, *columns])

    base = {
        "revision": revision,
        "population": population,
        "semantics": K.SEMANTICS_VERSION,
        "filter": text,
    }
    rows_part = {
        **base,
        "sort": sort,
        "group_by": group_by,
        "group_key": _key_json(key) if key is not _UNSET else "-",
        "members": key is not _UNSET,
        "groupings": rows_g,
        "selections": rows_s,
    }
    groups_part = {
        **base,
        "group_by": group_by,
        "group_sort": group_sort,
        "aggregates": aggregates,
        "groupings": groups_g,
        "selections": groups_s,
    }
    whole = {
        **rows_part,
        "group_sort": group_sort,
        "columns": columns,
        "window": [query.offset, query.limit],
        "groupings": all_g,
        "selections": all_s,
    }
    return Plan(
        query=query,
        revision=revision,
        population=population,
        columns=columns,
        filter=node,
        filter_text=text,
        sort=tuple(sort),
        group_by=group_by,
        group_sort=tuple(group_sort),
        group_key=key,
        aggregates=aggregates,
        filter_columns=filter_columns,
        id=_digest(whole),
        rows_id=_digest(rows_part),
        groups_id=_digest(groups_part),
        catalogue=cat,
        groupings={n: resolved[n] for n in all_g},
        selections={n: query.selections[n] for n in all_s},
    )


__all__ = [
    "DIRECTIONS",
    "ExploreQuery",
    "GROUP_FIELDS",
    "MAX_COLUMNS",
    "MAX_LIMIT",
    "MAX_SORT",
    "Plan",
    "QueryError",
    "MEMBERSHIP_FIELDS",
    "group_key_value",
    "membership",
    "parse_query",
    "resolve",
]
