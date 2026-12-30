"""The isoform-category decision table is well formed (PR3b P0a).

`constellation/data/isoform_categories.toml` is the classifier's specification
(docs/plans/genome-frame.md §2.4, §10). These tests check only its structure:
every case is a valid query against the table's own reference, every rule,
departure and open choice it names exists, and every expected value is in the
table's vocabulary. The classifier's tests (P3) are generated from the same
cases.
"""

from __future__ import annotations

import tomllib
from importlib import resources

import pytest

TABLE = resources.files("constellation.data") / "isoform_categories.toml"


@pytest.fixture(scope="module")
def table() -> dict:
    with TABLE.open("rb") as fh:
        return tomllib.load(fh)


def _check_blocks(blocks, where):
    for s, e in blocks:
        assert 0 <= s < e, f"{where}: empty or negative block {s, e}"
    for (_, e0), (s1, _) in zip(blocks, blocks[1:]):
        assert e0 < s1, f"{where}: blocks overlap, touch or are unsorted"


def test_the_table_names_its_sources(table):
    src = table["source"]
    assert len(src["sqanti3_commit"]) == 40
    assert len(src["sqanti3_wiki_commit"]) == 40
    assert table["version"] >= 1


def test_ids_are_unique(table):
    for kind in ("rule", "departure", "case", "priming", "open"):
        ids = [x["id"] for x in table[kind]]
        assert len(ids) == len(set(ids)), kind
    tx = [t["id"] for t in table["reference"]["transcript"]]
    assert len(tx) == len(set(tx))


def test_every_rule_says_where_it_comes_from(table):
    for rule in table["rule"]:
        assert rule["text"].strip(), rule["id"]
        assert rule["source"].strip(), rule["id"]


def test_the_reference_is_well_formed(table):
    for t in table["reference"]["transcript"]:
        assert t["strand"] in ("+", "-")
        _check_blocks(t["exons"], t["id"])


def test_cases_name_what_exists(table):
    rules = {r["id"] for r in table["rule"]}
    departures = {d["id"] for d in table["departure"]}
    opens = {o["id"] for o in table["open"]}
    transcripts = {t["id"]: t for t in table["reference"]["transcript"]}
    genes = {t["gene"] for t in transcripts.values()}
    out = table["output"]
    categories = set(out["categories"]) | set(out["admission"])
    subcategories = set(out["subcategories"])

    for rule in table["rule"]:
        named = rule.get("departure", [])
        for d in [named] if isinstance(named, str) else named:
            assert d in departures, (rule["id"], d)

    for case in table["case"]:
        where = case["id"]
        q = case["query"]
        exp = case["expect"]
        assert exp["category"] in categories, where
        assert set(case["rules"]) <= rules, where
        assert set(case.get("departures", [])) <= departures, where
        if "open" in case:
            assert case["open"] in opens, where
        if exp["category"] == "no_hit":
            assert q["blocks"] == []
            continue
        assert q["strand"] in ("+", "-"), where
        _check_blocks(q["blocks"], where)
        if exp["category"] in out["admission"]:
            continue
        assert exp["subcategory"] in subcategories, where
        if exp["transcript"]:
            assert exp["transcript"] in transcripts, where
            assert transcripts[exp["transcript"]]["gene"] in exp["genes"], where
        assert set(exp["genes"]) <= genes, where
        assert set(exp.get("antisense", [])) <= genes, where


def test_every_category_and_boundary_has_a_case(table):
    seen = {c["expect"]["category"] for c in table["case"]}
    assert set(table["output"]["categories"]) <= seen
    assert {"no_hit", "refused"} <= seen
    subs = {c["expect"].get("subcategory") for c in table["case"]}
    # Every subcategory but none is exercised.
    assert set(table["output"]["subcategories"]) <= subs


def test_priming_windows_match_their_expectations(table):
    """The window strings and the expected fractions agree (the arithmetic only).
    An empty window (a query ending at the contig's end) has no fraction."""
    comp = str.maketrans("ACGT", "TGCA")
    for p in table["priming"]:
        if p["strand"] == "+":
            window = p["downstream"]
        else:
            window = p["genome_before_start"][-20:].translate(comp)[::-1]
        exp = p["expect"]
        assert len(window) == exp["window"], p["id"]
        if len(window) == 0:
            assert exp["a_fraction"] == "null" and exp["flag"] == "null", p["id"]
            continue
        assert window.count("A") / len(window) == pytest.approx(
            exp["a_fraction"], abs=1e-6
        )
        if len(window) < 20:
            assert exp["flag"] == "null", p["id"]
        else:
            assert exp["flag"] == (window.count("A") / 20 > 0.6), p["id"]


def test_the_priming_boundaries_have_cases(table):
    windows = {p["expect"]["window"] for p in table["priming"]}
    assert {0, 20} <= windows and any(0 < w < 20 for w in windows)


def _admission_cases(table) -> list[dict]:
    return [c for c in table["case"] if "ADM1" in c.get("rules", [])]


def test_a_set_admission_threshold_has_its_boundary_cases(table):
    """ADM1's gate before P3: a threshold still pending P0b says so; once it
    is a number the table holds a case at exactly it (admitted), one just
    below (refused, naming it) and one failing both thresholds."""
    (adm,) = [r for r in table["rule"] if r["id"] == "ADM1"]
    cases = _admission_cases(table)
    field = {"min_identity": "identity", "min_aligned_fraction": "aligned_fraction"}
    set_ = {}
    for key, name in field.items():
        value = adm[key]
        if isinstance(value, str):
            assert value.startswith("pending P0b"), key
            continue
        set_[name] = float(value)
        at = [c for c in cases if c["query"].get(name) == value]
        assert any(c["expect"]["category"] != "refused" for c in at), f"no admitted case at {key}"
        below = [
            c for c in cases
            if isinstance(c["query"].get(name), (int, float)) and c["query"][name] < value
            and c["expect"]["category"] == "refused"
        ]
        assert any(name in c["expect"]["reason"].split(",") for c in below), f"no refused case below {key}"
    if len(set_) == 2:
        assert any(
            c["expect"].get("reason") == "identity,aligned_fraction" for c in cases
        ), "no case failing both thresholds"
    for c in cases:
        if c["expect"]["category"] == "refused":
            reasons = c["expect"]["reason"].split(",")
            assert reasons == [r for r in ("identity", "aligned_fraction") if r in reasons], c["id"]
