"""The filter grammar (docs/plans/explore-v2.md §3.4): lexing, parsing,
bounds and the canonical form."""

from __future__ import annotations

import random

import pytest

from constellation.viz.explore import grammar as G
from constellation.viz.explore.grammar import (
    And,
    Binary,
    Compare,
    FilterError,
    InList,
    Member,
    Name,
    Not,
    Or,
    Present,
    StateIs,
    Text,
    canonical,
    parse,
)


def N(s):
    return Name(s)


def test_precedence_and_flattening():
    t = parse("a = 1 or b = 2 and not c = 3")
    assert t == Or(0, (Compare(0, N("a"), "=", 1), And(0, (Compare(0, N("b"), "=", 2), Not(0, Compare(0, N("c"), "=", 3))))))
    assert parse("a = 1 and (b = 2 and c = 3)") == And(
        0, (Compare(0, N("a"), "=", 1), Compare(0, N("b"), "=", 2), Compare(0, N("c"), "=", 3))
    )
    assert canonical(t) == "(a = 1 or (b = 2 and (not c = 3)))"


def test_every_atom():
    assert parse('x in ["a", "b"]') == InList(0, N("x"), ("a", "b"))
    assert parse('x contains "ab"') == Text(0, N("x"), "contains", "ab")
    assert parse('x STARTSWITH "ab"') == Text(0, N("x"), "startswith", "ab")
    assert parse("homology.swissprot is NO_HIT") == StateIs(0, N("homology.swissprot"), "no_hit")
    assert parse("x is null") == Present(0, N("x"), False)
    assert parse("x IS NOT NULL") == Present(0, N("x"), True)
    assert parse("in set mine") == Member(0, N("mine"))
    assert parse("x = true") == Compare(0, N("x"), "=", True)
    assert parse('x = x"00ff"') == Compare(0, N("x"), "=", Binary(b"\x00\xff"))
    assert parse("") is None and parse("   ") is None


def test_literals_keep_their_type():
    assert parse("x = 1") != parse("x = 1.0")
    assert parse("x = 1").value == 1 and isinstance(parse("x = 1.0").value, float)
    assert parse("x = -2.5e3").value == -2500.0
    assert parse("x = 1E+2").value == 100.0
    assert parse(f"x = {2**70}").value == 2**70
    assert canonical(parse("x = 1e20")) == "x = 1e+20"
    assert canonical(parse("x = 100.0")) == "x = 100.0"


def test_strings_and_escapes():
    t = parse(r'x = "a\"b\\c\nd\te\u00e9\ud83d\ude00"')
    assert t.value == 'a"b\\c\nd\te\u00e9\U0001f600'
    assert canonical(t) == 'x = "a\\"b\\\\c\\nd\\te\u00e9\U0001f600"'
    assert parse(canonical(t)) == t
    assert canonical(parse(r'x = "\u0001"')) == r'x = "\u0001"'
    for bad, pos in [(r'x = "\q"', 5), (r'x = "\u12"', 5), (r'x = "\ud83d"', 5), ('x = "abc', 4)]:
        with pytest.raises(FilterError) as e:
            parse(bad)
        assert e.value.position == pos, bad


def test_backticked_names():
    t = parse("`and` = 1 and `we``ird name` = 2 and `in` is null")
    assert t.items[0].column == N("and")
    assert t.items[1].column == N("we`ird name")
    assert canonical(t) == "(`and` = 1 and `we``ird name` = 2 and `in` is null)"
    assert parse(canonical(t)) == t
    assert G.quote_name("feature.annotation.homology.swissprot__identity") == (
        "feature.annotation.homology.swissprot__identity"
    )
    assert G.quote_name("quant.sample.0.cpm") == "quant.sample.0.cpm"
    assert G.quote_name("HIT") == "`HIT`"
    assert G.quote_name("1abc") == "`1abc`"


@pytest.mark.parametrize(
    "text,pos",
    [
        ("x = ", 4),
        ("x == 1", 3),
        ("x 1", 2),
        ("(x = 1", 6),
        ("x = 1)", 5),
        ("x = 1 x = 2", 6),
        ("x is maybe", 5),
        ("x in []", 6),
        ("x in [1,]", 8),
        ("x contains 1", 11),
        ("in x", 3),
        ("in set 1", 7),
        ("and = 1", 0),
        ("x = 1abc", 4),
        ("x ! 1", 2),
        ("x = y", 4),
        ('x = x"abc"', 4),
        ("x = @", 4),
        ("x = 1e999", 4),
        ("`` = 1", 0),
    ],
)
def test_errors_say_where(text, pos):
    with pytest.raises(FilterError) as e:
        parse(text)
    assert e.value.position == pos, (text, e.value.message)
    assert e.value.to_json()["position"] == pos


def test_bounds():
    with pytest.raises(FilterError, match="2000 characters"):
        parse("x = " + "1" * 2000)
    # a written filter cannot reach the list bound; a canonical one can
    parse("x in [" + ", ".join(["1"] * 1000) + "]", max_length=G.MAX_CANONICAL)
    with pytest.raises(FilterError, match="1000 values"):
        parse("x in [" + ",".join(["1"] * 1001) + "]", max_length=G.MAX_CANONICAL)
    deep = "not " * 15 + "x = 1"
    parse(deep)
    with pytest.raises(FilterError, match="16 deep"):
        parse("not " * 16 + "x = 1")
    # alternating and / or, so nothing flattens: 15 operators over an atom
    nested = "x = 1"
    for i in range(15):
        nested = f"({nested} {'and' if i % 2 else 'or'} y{i} = 1)"
    parse(nested)
    with pytest.raises(FilterError, match="16 deep"):
        parse(f"not {nested}")
    wide = " or ".join("a=1" for i in range(255))
    parse(wide)  # 256 nodes: the or and its 255 atoms
    with pytest.raises(FilterError, match="256 terms"):
        parse(wide + " or b=1")


def test_canonical_text_reparses_past_the_input_bound():
    written = " or ".join("a=1" for i in range(255))
    t = parse(written)
    long = canonical(t)
    assert len(written) <= G.MAX_LENGTH < len(long)
    with pytest.raises(FilterError):
        parse(long)
    assert parse(long, max_length=G.MAX_CANONICAL) == t


# ── random trees: canonical(parse(canonical(t))) == canonical(t) ─────


def _random_literal(rng):
    k = rng.randrange(6)
    if k == 0:
        return rng.randint(-(2**64), 2**64)
    if k == 1:
        return rng.choice([0.0, -0.0, 1.5, -3.25e-7, 1e300, 2.0**60])
    if k == 2:
        return "".join(rng.choice('ab"\\\n\t é😀`\u2028\x01') for _ in range(rng.randrange(5)))
    if k == 3:
        return rng.choice([True, False])
    return Binary(bytes(rng.randrange(256) for _ in range(rng.randrange(4))))


def _random_name(rng):
    return Name(rng.choice(["a", "b.c", "x-1", "and", "hit", "we`ird", "é", "a b", "_9", "Q"]))


def _random_tree(rng, depth=0):
    if depth < 4 and rng.random() < 0.45:
        k = rng.randrange(3)
        if k == 2:
            return Not(0, _random_tree(rng, depth + 1))
        items = tuple(_random_tree(rng, depth + 1) for _ in range(rng.randint(2, 3)))
        return (And if k else Or)(0, items)
    k = rng.randrange(6)
    if k == 0:
        return Compare(0, _random_name(rng), rng.choice(G.OPS), _random_literal(rng))
    if k == 1:
        return InList(0, _random_name(rng), tuple(_random_literal(rng) for _ in range(rng.randint(1, 3))))
    if k == 2:
        return Text(0, _random_name(rng), rng.choice(["contains", "startswith"]), str(_random_literal(rng)))
    if k == 3:
        return StateIs(0, _random_name(rng), rng.choice(G.STATES))
    if k == 4:
        return Present(0, _random_name(rng), rng.random() < 0.5)
    return Member(0, _random_name(rng))


def test_canonical_round_trips_random_trees():
    rng = random.Random(20261214)
    for _ in range(2000):
        t = _random_tree(rng)
        text = canonical(t)
        back = parse(text, max_length=G.MAX_CANONICAL)
        assert back == G._flatten(t)
        text = canonical(back)
        assert canonical(parse(text, max_length=G.MAX_CANONICAL)) == text
        # case and spacing are not part of the canonical form
        shouted = text.replace(" and ", " AND ").replace(" is ", "  IS ")
        if "`" not in text and '"' not in text:
            assert canonical(parse(shouted, max_length=G.MAX_CANONICAL)) == text


def test_random_text_never_crashes_the_lexer():
    rng = random.Random(7)
    alphabet = 'ab1 .-_`"\\()[],=!<>xX\nnot and or is null in set é'
    for _ in range(5000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(30)))
        try:
            t = parse(text)
        except FilterError as e:
            assert 0 <= e.position <= len(text)
            continue
        if t is not None:
            assert parse(canonical(t), max_length=G.MAX_CANONICAL) == t
