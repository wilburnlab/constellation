"""The filter grammar: lexer, parser and canonical form (docs/plans/explore-v2.md §3.4).

::

    expr     := or
    or       := and ("or" and)*
    and      := not ("and" not)*
    not      := "not" not | atom
    atom     := "(" expr ")" | compare | listin | text | stateis | present | member
    compare  := column op literal              op: = != < <= > >=
    listin   := column "in" "[" literal ("," literal)* "]"
    text     := column ("contains" | "startswith") string
    stateis  := set "is" state
    present  := column "is" ["not"] "null"
    member   := "in" "set" name

Lexical rules: an identifier is bare (a letter or ``_``, then letters,
digits, ``_``, ``.`` and ``-``) or backtick-quoted with a backtick doubled
inside; strings are double-quoted UTF-8 with ``\\"``, ``\\\\``, ``\\n``,
``\\t`` and ``\\uXXXX``; numbers are JSON numbers; ``x"<hex>"`` is binary.
Keywords are reserved and case-insensitive.

The parser knows no columns: names stay as written (``Name``) until
:func:`constellation.viz.explore.filter.check` resolves them. The canonical
form is fully parenthesized, keywords lower case, identifiers bare where
they can be, strings escaped minimally, numbers as JSON writes them; it is
what is saved, echoed and hashed.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

MAX_LENGTH = 2000
MAX_NODES = 256
MAX_DEPTH = 16
MAX_LIST = 1000
#: A canonical text names ids, not aliases, and is fully parenthesized, so it
#: may be longer than what was written; this bounds it (and what is parsed
#: back from a saved view).
MAX_CANONICAL = 8000

STATES = ("hit", "no_hit", "refused", "failed", "not_in_scope")
KEYWORDS = frozenset(
    {"and", "or", "not", "in", "is", "null", "set", "contains", "startswith", "true", "false", *STATES}
)
OPS = ("=", "!=", "<", "<=", ">", ">=")
_BARE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")


class FilterError(ValueError):
    """A filter that cannot be used: where (``position``, a character offset
    into the text; ``length`` characters) and why."""

    def __init__(self, message: str, position: int = 0, length: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.position = position
        self.length = max(1, length)

    def to_json(self) -> dict:
        return {"error": self.message, "position": self.position, "length": self.length}


# ── the tree ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Name:
    """A name as written (a column, a feature set or a selection), with
    where it was written."""

    text: str
    pos: int = 0

    def __eq__(self, other) -> bool:  # position is not part of meaning
        return isinstance(other, Name) and other.text == self.text

    def __hash__(self) -> int:
        return hash(("Name", self.text))


@dataclass(frozen=True)
class Binary:
    """A binary literal."""

    value: bytes


@dataclass(frozen=True)
class Node:
    pos: int = 0

    def __eq__(self, other) -> bool:
        return type(self) is type(other) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._key()))

    def _key(self):
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class And(Node):
    items: tuple = ()

    def _key(self):
        return self.items


@dataclass(frozen=True, eq=False)
class Or(Node):
    items: tuple = ()

    def _key(self):
        return self.items


@dataclass(frozen=True, eq=False)
class Not(Node):
    item: Node | None = None

    def _key(self):
        return (self.item,)


@dataclass(frozen=True, eq=False)
class Compare(Node):
    column: object = None  # Name, or a column id once resolved
    op: str = "="
    value: object = None

    def _key(self):
        return (self.column, self.op, _lit_key(self.value))


@dataclass(frozen=True, eq=False)
class InList(Node):
    column: object = None
    values: tuple = ()

    def _key(self):
        return (self.column, tuple(_lit_key(v) for v in self.values))


@dataclass(frozen=True, eq=False)
class Text(Node):
    column: object = None
    op: str = "contains"  # or startswith
    value: str = ""

    def _key(self):
        return (self.column, self.op, self.value)


@dataclass(frozen=True, eq=False)
class StateIs(Node):
    set: object = None  # Name, or the state column's id once resolved
    state: str = "hit"

    def _key(self):
        return (self.set, self.state)


@dataclass(frozen=True, eq=False)
class Present(Node):
    column: object = None
    negate: bool = False  # True: "is not null"

    def _key(self):
        return (self.column, self.negate)


@dataclass(frozen=True, eq=False)
class Member(Node):
    name: object = None  # Name, or a selection handle once resolved

    def _key(self):
        return (self.name,)


def _lit_key(v):
    # 1 and 1.0 and True are different literals.
    return (type(v).__name__, v)


# ── the lexer ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Token:
    kind: str  # name, kw, str, num, bin, op, punct, end
    value: object
    pos: int
    end: int
    quoted: bool = False


_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def tokenize(text: str, *, max_length: int = MAX_LENGTH) -> list[Token]:
    if len(text) > max_length:
        raise FilterError(f"a filter is at most {max_length} characters ({len(text)})", max_length)
    out: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c in "()[],":
            out.append(Token("punct", c, i, i + 1))
            i += 1
            continue
        if c in "=!<>":
            two = text[i : i + 2]
            if two in ("!=", "<=", ">="):
                out.append(Token("op", two, i, i + 2))
                i += 2
                continue
            if c == "!":
                raise FilterError("'!' is only part of '!='", i)
            out.append(Token("op", c, i, i + 1))
            i += 1
            continue
        if c == '"':
            value, j = _string(text, i)
            out.append(Token("str", value, i, j))
            i = j
            continue
        if c in "xX" and i + 1 < n and text[i + 1] == '"':
            value, j = _string(text, i + 1)
            if not re.fullmatch(r"(?:[0-9A-Fa-f]{2})*", value):
                raise FilterError("a binary literal is an even number of hex digits", i, j - i)
            out.append(Token("bin", bytes.fromhex(value), i, j))
            i = j
            continue
        if c == "`":
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise FilterError("a backtick-quoted name is not closed", i, n - i)
                if text[j] == "`":
                    if j + 1 < n and text[j + 1] == "`":
                        buf.append("`")
                        j += 2
                        continue
                    j += 1
                    break
                buf.append(text[j])
                j += 1
            if not buf:
                raise FilterError("an empty name", i, j - i)
            out.append(Token("name", "".join(buf), i, j, quoted=True))
            i = j
            continue
        m = _NUMBER.match(text, i)
        if m and (c.isdigit() or c == "-"):
            raw = m.group(0)
            if m.end() < n and (text[m.end()].isalnum() or text[m.end()] in "_."):
                raise FilterError(f"{text[i : m.end() + 1]!r} is not a number", i, m.end() + 1 - i)
            is_float = any(ch in raw for ch in ".eE")
            value = float(raw) if is_float else int(raw)
            if is_float and not math.isfinite(value):
                raise FilterError(f"{raw} is not a finite number", i, len(raw))
            out.append(Token("num", value, i, m.end()))
            i = m.end()
            continue
        m = _BARE.match(text, i)
        if m:
            word = m.group(0)
            if word.lower() in KEYWORDS:
                out.append(Token("kw", word.lower(), i, m.end()))
            else:
                out.append(Token("name", word, i, m.end()))
            i = m.end()
            continue
        raise FilterError(f"unexpected {c!r}", i)
    out.append(Token("end", None, n, n))
    return out


def _string(text: str, i: int) -> tuple[str, int]:
    """The string literal opening at ``text[i] == '"'``, and the offset past it."""
    j = i + 1
    buf = []
    n = len(text)
    while True:
        if j >= n:
            raise FilterError("a string is not closed", i, n - i)
        c = text[j]
        if c == '"':
            return "".join(buf), j + 1
        if c == "\\":
            if j + 1 >= n:
                raise FilterError("a string ends in a backslash", j)
            e = text[j + 1]
            if e in '"\\':
                buf.append(e)
                j += 2
            elif e == "n":
                buf.append("\n")
                j += 2
            elif e == "t":
                buf.append("\t")
                j += 2
            elif e == "u":
                code = _hex4(text, j)
                j += 6
                if 0xD800 <= code <= 0xDBFF:  # a surrogate pair, as JSON writes one
                    low = _hex4(text, j) if text[j : j + 2] == "\\u" else -1
                    if not 0xDC00 <= low <= 0xDFFF:
                        raise FilterError("a \\u surrogate must be a pair", j - 6, 6)
                    code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                    j += 6
                elif 0xDC00 <= code <= 0xDFFF:
                    raise FilterError("a \\u surrogate must be a pair", j - 6, 6)
                buf.append(chr(code))
            else:
                raise FilterError(f"unknown escape \\{e}", j, 2)
            continue
        buf.append(c)
        j += 1


def _hex4(text: str, j: int) -> int:
    """The four hex digits of the ``\\u`` escape at ``text[j]``."""
    hexd = text[j + 2 : j + 6]
    if not re.fullmatch(r"[0-9A-Fa-f]{4}", hexd):
        raise FilterError("\\u takes four hex digits", j, 6)
    return int(hexd, 16)


# ── the parser ────────────────────────────────────────────────────────


class _Parser:
    def __init__(self, text: str, max_length: int) -> None:
        self.text = text
        self.toks = tokenize(text, max_length=max_length)
        self.i = 0

    @property
    def tok(self) -> Token:
        return self.toks[self.i]

    def take(self) -> Token:
        t = self.toks[self.i]
        self.i += 1
        return t

    def is_kw(self, word: str) -> bool:
        return self.tok.kind == "kw" and self.tok.value == word

    def expect_kw(self, word: str) -> Token:
        if not self.is_kw(word):
            raise self.error(f"expected '{word}'")
        return self.take()

    def expect_punct(self, p: str) -> Token:
        if not (self.tok.kind == "punct" and self.tok.value == p):
            raise self.error(f"expected '{p}'")
        return self.take()

    def error(self, msg: str) -> FilterError:
        t = self.tok
        found = "the end" if t.kind == "end" else repr(self.text[t.pos : t.end])
        return FilterError(f"{msg}, found {found}", t.pos, max(1, t.end - t.pos))

    def parse(self) -> Node:
        node = self.or_()
        if self.tok.kind != "end":
            raise self.error("expected 'and', 'or' or the end")
        return node

    def or_(self) -> Node:
        pos = self.tok.pos
        items = [self.and_()]
        while self.is_kw("or"):
            self.take()
            items.append(self.and_())
        return items[0] if len(items) == 1 else Or(pos, tuple(items))

    def and_(self) -> Node:
        pos = self.tok.pos
        items = [self.not_()]
        while self.is_kw("and"):
            self.take()
            items.append(self.not_())
        return items[0] if len(items) == 1 else And(pos, tuple(items))

    def not_(self) -> Node:
        if self.is_kw("not"):
            t = self.take()
            return Not(t.pos, self.not_())
        return self.atom()

    def atom(self) -> Node:
        t = self.tok
        if t.kind == "punct" and t.value == "(":
            self.take()
            node = self.or_()
            self.expect_punct(")")
            return node
        if self.is_kw("in"):
            self.take()
            self.expect_kw("set")
            name = self.tok
            if name.kind != "name":
                raise self.error("expected a selection's name")
            self.take()
            return Member(t.pos, Name(name.value, name.pos))
        if t.kind != "name":
            raise self.error("expected a column, a set, 'not', 'in set' or '('")
        self.take()
        col = Name(t.value, t.pos)
        nxt = self.tok
        if nxt.kind == "op":
            self.take()
            return Compare(t.pos, col, nxt.value, self.literal())
        if self.is_kw("in"):
            self.take()
            self.expect_punct("[")
            values = [self.literal()]
            while self.tok.kind == "punct" and self.tok.value == ",":
                self.take()
                values.append(self.literal())
                if len(values) > MAX_LIST:
                    raise FilterError(
                        f"at most {MAX_LIST} values in one 'in [...]': use a selection",
                        t.pos,
                        self.tok.pos - t.pos,
                    )
            self.expect_punct("]")
            return InList(t.pos, col, tuple(values))
        if self.is_kw("contains") or self.is_kw("startswith"):
            op = self.take().value
            s = self.tok
            if s.kind != "str":
                raise self.error(f"'{op}' takes a string")
            self.take()
            return Text(t.pos, col, op, s.value)
        if self.is_kw("is"):
            self.take()
            if self.is_kw("not"):
                self.take()
                self.expect_kw("null")
                return Present(t.pos, col, True)
            if self.is_kw("null"):
                self.take()
                return Present(t.pos, col, False)
            if self.tok.kind == "kw" and self.tok.value in STATES:
                return StateIs(t.pos, col, self.take().value)
            raise self.error("expected 'null', 'not null' or a state after 'is'")
        raise self.error("expected an operator, 'in', 'contains', 'startswith' or 'is'")

    def literal(self):
        t = self.tok
        if t.kind in ("str", "num", "bin"):
            self.take()
            return Binary(t.value) if t.kind == "bin" else t.value
        if self.is_kw("true") or self.is_kw("false"):
            self.take()
            return t.value == "true"
        raise self.error("expected a literal (a string, number, true, false or x\"…\")")


def parse(text: str, *, max_length: int = MAX_LENGTH) -> Node | None:
    """The filter's tree, or None for an empty filter; ``FilterError`` with
    where otherwise. The tree is flattened (``a and (b and c)`` is one
    ``And``) and checked against the bounds. A canonical text read back is
    parsed with ``max_length=MAX_CANONICAL``."""
    if not text or not text.strip():
        return None
    node = _flatten(_Parser(text, max_length).parse())
    check_bounds(node)
    return node


def _flatten(node: Node) -> Node:
    if isinstance(node, (And, Or)):
        items = []
        for it in node.items:
            it = _flatten(it)
            if type(it) is type(node):
                items.extend(it.items)
            else:
                items.append(it)
        return type(node)(node.pos, tuple(items))
    if isinstance(node, Not):
        return Not(node.pos, _flatten(node.item))
    return node


def check_bounds(node: Node) -> None:
    count = 0

    def walk(n: Node, depth: int) -> None:
        nonlocal count
        count += 1
        if count > MAX_NODES:
            raise FilterError(f"a filter has at most {MAX_NODES} terms", n.pos)
        if depth > MAX_DEPTH:
            raise FilterError(f"a filter nests at most {MAX_DEPTH} deep", n.pos)
        if isinstance(n, (And, Or)):
            for it in n.items:
                walk(it, depth + 1)
        elif isinstance(n, Not):
            walk(n.item, depth + 1)

    walk(node, 1)


# ── the canonical form ────────────────────────────────────────────────


def quote_name(name: str) -> str:
    if _BARE.fullmatch(name) and name.lower() not in KEYWORDS:
        return name
    return "`" + name.replace("`", "``") + "`"


def quote_string(s: str) -> str:
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ch in "\u2028\u2029":
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def format_literal(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, Binary):
        return 'x"' + v.value.hex() + '"'
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"{v} is no literal: numbers are finite")
        return json.dumps(v)
    if isinstance(v, str):
        return quote_string(v)
    raise TypeError(f"not a literal: {v!r}")


def _name(x) -> str:
    return quote_name(x.text if isinstance(x, Name) else str(x))


def canonical(node: Node | None) -> str:
    """The canonical text (empty for no filter)."""
    if node is None:
        return ""
    if isinstance(node, And):
        return "(" + " and ".join(canonical(i) for i in node.items) + ")"
    if isinstance(node, Or):
        return "(" + " or ".join(canonical(i) for i in node.items) + ")"
    if isinstance(node, Not):
        return "(not " + canonical(node.item) + ")"
    if isinstance(node, Compare):
        return f"{_name(node.column)} {node.op} {format_literal(node.value)}"
    if isinstance(node, InList):
        return f"{_name(node.column)} in [" + ", ".join(format_literal(v) for v in node.values) + "]"
    if isinstance(node, Text):
        return f"{_name(node.column)} {node.op} {quote_string(node.value)}"
    if isinstance(node, StateIs):
        return f"{_name(node.set)} is {node.state}"
    if isinstance(node, Present):
        return f"{_name(node.column)} is {'not null' if node.negate else 'null'}"
    if isinstance(node, Member):
        return f"in set {_name(node.name)}"
    raise TypeError(f"not a node: {node!r}")


__all__ = [
    "And",
    "Binary",
    "Compare",
    "FilterError",
    "InList",
    "KEYWORDS",
    "MAX_CANONICAL",
    "MAX_DEPTH",
    "MAX_LENGTH",
    "MAX_LIST",
    "MAX_NODES",
    "Member",
    "Name",
    "Node",
    "Not",
    "OPS",
    "Or",
    "Present",
    "STATES",
    "StateIs",
    "Text",
    "canonical",
    "check_bounds",
    "format_literal",
    "parse",
    "quote_name",
    "quote_string",
    "tokenize",
]
