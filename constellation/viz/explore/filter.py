"""The filter: names resolved and types checked against a catalogue, and
evaluated over Arrow by §3.4's truth table (docs/plans/explore-v2.md).

:func:`check` turns a parsed tree into a resolved one: every column named
by its id, every ``<set> is <state>`` by its state column's id, every
literal checked against its column's type (and a category's levels), a
selection against the names the query holds. Errors are
:class:`~constellation.viz.explore.grammar.FilterError` with the position
of what is wrong, which the endpoint answers with 422.

:func:`evaluate` gives a boolean array with no nulls. Every atom is true or
false on every row:

- on a **feature value** an atom is false unless the row's set is ``hit``
  (``is null`` and ``is not null`` included); with the set ``hit``, a null
  value makes ``is null`` true and every other atom false;
- on any other role (a state, a reason, an index column, a quantity, a
  grouping) a null value makes ``is null`` true and every other atom false.

Atoms then combine by ordinary ``and``, ``or`` and ``not``, so
``x != "a"`` and ``not (x = "a")`` differ on a row where ``x`` is null or
its set is not ``hit``. A float NaN is a value, compared as IEEE does.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Container
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.viz.explore import catalogue as K
from constellation.viz.explore import columns as C
from constellation.viz.explore.grammar import (
    And,
    Binary,
    Compare,
    FilterError,
    MAX_CANONICAL,
    MAX_LENGTH,
    InList,
    Member,
    Name,
    Node,
    Not,
    Or,
    Present,
    StateIs,
    Text,
    canonical,
    parse,
)

_ORDER_OPS = ("<", "<=", ">", ">=")


# ── checking ──────────────────────────────────────────────────────────


def _column(cat: K.Catalogue, name: Name) -> K.Column:
    try:
        return cat.resolve(name.text)
    except K.CatalogueError as e:
        raise FilterError(str(e), name.pos, len(name.text)) from None


def _literal_error(col: K.Column, v, pos: int, what: str) -> FilterError:
    return FilterError(f"{col.id} is {col.type}: {what}", pos)


def _check_literal(col: K.Column, v, pos: int, op: str) -> None:
    t = col.type
    if t in (K.INT, K.FLOAT):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _literal_error(col, v, pos, "compare it with a number")
    elif t == K.STRING:
        if not isinstance(v, str):
            raise _literal_error(col, v, pos, "compare it with a string")
        if col.levels is not None and v not in col.levels:
            raise FilterError(
                f"{v!r} is not a level of {col.id} (its levels: {', '.join(col.levels)})", pos
            )
    elif t == K.BOOL:
        if not isinstance(v, bool):
            raise _literal_error(col, v, pos, "compare it with true or false")
        if op in _ORDER_OPS:
            raise FilterError(f"{col.id} is bool: only = and != compare it", pos)
    elif t == K.BINARY:
        if not isinstance(v, Binary):
            raise _literal_error(col, v, pos, 'compare it with x"<hex>"')
        if op in _ORDER_OPS:
            raise FilterError(f"{col.id} is binary: only = and != compare it", pos)
        width = col.extra.get("byte_width") if col.extra else None
        if width and len(v.value) != width:
            raise FilterError(f"a {col.id} value is {width} bytes ({len(v.value)} given)", pos)


def check(
    node: Node | None,
    catalogue: K.Catalogue,
    *,
    selections: Container[str] | None = None,
) -> Node | None:
    """The tree with every name resolved and every literal checked.

    ``selections`` holds the selection names the query defines; ``in set``
    naming any other is refused."""
    if node is None:
        return None

    def walk(n: Node) -> Node:
        if isinstance(n, (And, Or)):
            return type(n)(n.pos, tuple(walk(i) for i in n.items))
        if isinstance(n, Not):
            return Not(n.pos, walk(n.item))
        if isinstance(n, Compare):
            col = _column(catalogue, n.column)
            _check_literal(col, n.value, n.pos, n.op)
            return replace(n, column=col.id)
        if isinstance(n, InList):
            col = _column(catalogue, n.column)
            for v in n.values:
                _check_literal(col, v, n.pos, "=")
            return replace(n, column=col.id)
        if isinstance(n, Text):
            col = _column(catalogue, n.column)
            if col.type != K.STRING:
                raise FilterError(f"{col.id} is {col.type}: '{n.op}' takes a string column", n.pos)
            return replace(n, column=col.id)
        if isinstance(n, StateIs):
            name = n.set
            if name.text in catalogue.sets:
                return replace(n, set=catalogue.sets[name.text])
            try:
                col = catalogue.resolve(name.text)
            except K.CatalogueError:
                raise FilterError(f"no feature set {name.text!r}", name.pos, len(name.text)) from None
            if col.role != K.FEATURE_STATE:
                raise FilterError(
                    f"{col.id} is no feature set's state: 'is {n.state}' takes a set",
                    name.pos,
                    len(name.text),
                )
            return replace(n, set=col.id)
        if isinstance(n, Present):
            return replace(n, column=_column(catalogue, n.column).id)
        if isinstance(n, Member):
            name = n.name.text
            if selections is None or name not in selections:
                raise FilterError(f"no selection {name!r} in this query", n.name.pos, len(name))
            return replace(n, name=name)
        raise TypeError(f"not a node: {n!r}")

    return walk(node)


def compile_filter(
    text: str | None, catalogue: K.Catalogue, *, selections: Container[str] | None = None
) -> tuple[Node | None, str]:
    """Parse and check ``text``: the resolved tree and its canonical text.

    What is written is at most :data:`MAX_LENGTH` characters; a canonical
    text (what a snapshot records and a view saves, ids for aliases and
    every parenthesis) may be up to :data:`MAX_CANONICAL`, and is accepted
    back at that length only when it is its own canonical form. Every
    filter this accepts records a text it accepts again (Codex,
    2026-12-17: a 1,686-character filter recorded 2,488 characters, and
    the snapshot could not be refreshed)."""
    text = text or ""
    node = check(parse(text, max_length=MAX_CANONICAL), catalogue, selections=selections)
    out = canonical(node)
    if len(text) > MAX_LENGTH and text != out:
        raise FilterError(f"a filter is at most {MAX_LENGTH} characters ({len(text)})", MAX_LENGTH)
    if len(out) > MAX_CANONICAL:
        raise FilterError(
            f"the filter's canonical form is {len(out)} characters, past {MAX_CANONICAL}: use a selection",
            0,
        )
    return node, out


def needed(node: Node | None, catalogue: K.Catalogue) -> list[str]:
    """The column ids evaluating ``node`` reads, the state columns gating
    its feature values included, in first-use order."""
    out: dict[str, None] = {}

    def add(cid: str) -> None:
        col = catalogue[cid]
        if col.role == K.FEATURE_VALUE:
            out.setdefault(col.state_column, None)
        out.setdefault(cid, None)

    def walk(n: Node) -> None:
        if isinstance(n, (And, Or)):
            for i in n.items:
                walk(i)
        elif isinstance(n, Not):
            walk(n.item)
        elif isinstance(n, (Compare, InList, Text, Present)):
            add(n.column)
        elif isinstance(n, StateIs):
            add(n.set)

    if node is not None:
        walk(node)
    return list(out)


def selections_used(node: Node | None) -> list[str]:
    out: dict[str, None] = {}

    def walk(n: Node) -> None:
        if isinstance(n, (And, Or)):
            for i in n.items:
                walk(i)
        elif isinstance(n, Not):
            walk(n.item)
        elif isinstance(n, Member):
            out.setdefault(n.name, None)

    if node is not None:
        walk(node)
    return list(out)


# ── evaluation ────────────────────────────────────────────────────────


def _const(n: int, value: bool) -> pa.Array:
    return pa.array(np.full(n, value, np.bool_))


def _int_bounds(typ: pa.DataType) -> tuple[int, int]:
    info = np.iinfo(typ.to_pandas_dtype())
    return int(info.min), int(info.max)


def _int_compare(arr: pa.Array, op: str, v) -> pa.Array:
    """An integer column against a number, exactly: a float literal is not
    cast into the column (nor the column into floats, which would round
    values past 2^53)."""
    n = len(arr)
    valid = pc.is_valid(arr)
    lo, hi = _int_bounds(arr.type)
    if isinstance(v, float):
        if math.isnan(v):
            return valid if op == "!=" else _const(n, False)
        if math.isinf(v):
            v = hi + 1 if v > 0 else lo - 1
        elif v != math.floor(v):
            f = math.floor(v)
            # x < 2.5 is x <= 2; x > 2.5 is x >= 3; = never; != always
            if op in ("<", "<="):
                op, v = "<=", f
            elif op in (">", ">="):
                op, v = ">=", f + 1
            elif op == "=":
                return _const(n, False)
            else:
                return valid
        else:
            v = int(v)
    if v < lo or v > hi:
        below = v < lo  # every value is above v
        truth = {
            "=": False,
            "!=": True,
            "<": not below,
            "<=": not below,
            ">": below,
            ">=": below,
        }[op]
        return valid if truth else _const(n, False)
    return C.compare(arr, op, v)


def _float_compare(arr: pa.Array, op: str, v) -> pa.Array:
    """A float column against a number, exactly: an integer literal no float
    holds (past 2^53, or past the float range) is not rounded into one."""
    if isinstance(v, int):
        try:
            f = float(v)
        except OverflowError:
            f = math.inf if v > 0 else -math.inf
        if math.isinf(f) or int(f) != v:
            # no float equals v; between f and v lies no float
            if op == "=":
                return _const(len(arr), False)
            if op == "!=":
                return pc.is_valid(arr)
            if f > v:
                op = {"<": "<", "<=": "<", ">": ">=", ">=": ">="}[op]
            else:
                op = {"<": "<=", "<=": "<=", ">": ">", ">=": ">"}[op]
        v = f
    return C.compare(arr, op, float(v))


def _float_values(values) -> list[float]:
    """The literals a float column can equal: none of NaN (= is never true
    of it), none no float holds, and both zeros for either (``is_in``
    hashes -0.0 apart from 0.0; = does not)."""
    out = []
    for v in values:
        if isinstance(v, int):
            try:
                f = float(v)
            except OverflowError:
                continue
            if int(f) != v:
                continue
            v = f
        if math.isnan(v):
            continue
        out.append(float(v))
    if any(v == 0.0 for v in out):
        out += [0.0, -0.0]
    return out


def _int_values(arr: pa.Array, values) -> list[int]:
    lo, hi = _int_bounds(arr.type)
    out = []
    for v in values:
        if isinstance(v, float):
            if not math.isfinite(v) or v != math.floor(v):
                continue
            v = int(v)
        if lo <= v <= hi:
            out.append(v)
    return out


def _value(v):
    return v.value if isinstance(v, Binary) else v


def _fits(typ: pa.DataType, v) -> bool:
    """Whether a literal can be a value of ``typ`` (a fixed-width binary
    column's values are all that many bytes)."""
    return not (pa.types.is_fixed_size_binary(typ) and len(v) != typ.byte_width)


def _atom(n: Node, arr: pa.Array) -> pa.Array:
    """``n`` on its column, as written; a null value false (``is null``
    aside)."""
    typ = arr.type.value_type if pa.types.is_dictionary(arr.type) else arr.type
    if pa.types.is_floating(typ) and typ != pa.float64():
        arr, typ = arr.cast(pa.float64()), pa.float64()  # exact; literals are not narrowed
    if isinstance(n, Present):
        return pc.is_valid(arr) if n.negate else pc.is_null(arr)
    if isinstance(n, Compare):
        if pa.types.is_integer(typ):
            return _int_compare(arr, n.op, n.value)
        if pa.types.is_floating(typ):
            return _float_compare(arr, n.op, n.value)
        v = _value(n.value)
        if not _fits(typ, v):
            return pc.is_valid(arr) if n.op == "!=" else _const(len(arr), False)
        return C.compare(arr, n.op, v)
    if isinstance(n, InList):
        if pa.types.is_integer(typ):
            vals = _int_values(arr, n.values)
            return C.isin(arr, vals) if vals else _const(len(arr), False)
        if pa.types.is_floating(typ):
            vals = _float_values(n.values)
        else:
            vals = [_value(v) for v in n.values if _fits(typ, _value(v))]
        if not vals:
            return _const(len(arr), False)
        return C.isin(arr, vals)
    if isinstance(n, Text):
        return C.contains(arr, n.value) if n.op == "contains" else C.startswith(arr, n.value)
    raise TypeError(f"not an atom: {n!r}")


def evaluate(
    node: Node | None,
    catalogue: K.Catalogue,
    read: Callable[[str], pa.Array],
    n_rows: int,
    *,
    members: Callable[[str], pa.Array] | None = None,
) -> pa.Array:
    """A boolean array (no nulls) of the rows ``node`` keeps.

    ``read(column_id)`` gives a column as Explore holds it (one chunk,
    strings perhaps dictionary-encoded); ``members(name)`` a selection as a
    boolean array over the same rows."""
    if node is None:
        return _const(n_rows, True)
    hits: dict[str, pa.Array] = {}

    def hit(state_id: str) -> pa.Array:
        if state_id not in hits:
            hits[state_id] = C.equal(C.single(read(state_id)), "hit")
        return hits[state_id]

    def column_atom(n: Node, cid: str) -> pa.Array:
        col = catalogue[cid]
        arr = C.single(read(cid))
        out = _atom(n, arr)
        if col.role == K.FEATURE_VALUE:
            out = pc.and_(out, hit(col.state_column))
        return out

    def walk(n: Node) -> pa.Array:
        if isinstance(n, And):
            out = walk(n.items[0])
            for i in n.items[1:]:
                out = pc.and_(out, walk(i))
            return out
        if isinstance(n, Or):
            out = walk(n.items[0])
            for i in n.items[1:]:
                out = pc.or_(out, walk(i))
            return out
        if isinstance(n, Not):
            return pc.invert(walk(n.item))
        if isinstance(n, StateIs):
            return C.equal(C.single(read(n.set)), n.state)
        if isinstance(n, Member):
            if members is None:
                raise FilterError(f"no selection {n.name!r} in this query", n.pos)
            return C.single(members(n.name))
        return column_atom(n, n.column)

    out = walk(node)
    if out.null_count:
        raise AssertionError("a filter evaluated to null")  # every atom is filled
    return out


__all__ = [
    "check",
    "compile_filter",
    "evaluate",
    "needed",
    "selections_used",
]
