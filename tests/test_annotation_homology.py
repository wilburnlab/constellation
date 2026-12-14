"""The homology annotator (``annotation.homology``): its parser on the
survey's captured mmseqs output (no tool needed), and a real search of the
fixture against itself where mmseqs is installed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import constellation.data
from constellation.annotation.base import Batch, check_batch_result
from constellation.annotation.homology import (
    Homology,
    HomologyOutputError,
    check_complete,
    parse_convertalis,
    proteome_target,
)
from constellation.annotation.keys import canonical_protein, protein_keys
from constellation.annotation.run import annotate
from constellation.annotation.schemas import FAILED, HIT, NO_HIT
from constellation.annotation.store import Store

RAW = Path(constellation.data.__file__).parent / "_raw" / "annotation"
SURVEY = sorted((RAW / "mmseqs2").glob("*/outputs/self_search.tsv"))[-1]


def _fixture() -> list[tuple[str, str]]:
    out, head, seq = [], None, []
    for line in (RAW / "fixture_proteins.fasta").read_text().splitlines():
        if line.startswith(">"):
            if head:
                out.append((head, "".join(seq)))
            head, seq = line[1:], []
        else:
            seq.append(line.strip())
    out.append((head, "".join(seq)))
    return out


def test_parse_the_captured_output():
    text = SURVEY.read_text()
    n = len(_fixture())
    rows = parse_convertalis(text, list(range(n)), max_hits=5)
    assert rows, "the survey found hits"
    by_q: dict[int, list[dict]] = {}
    for r in rows:
        by_q.setdefault(r["query"], []).append(r)
    for q, hits in by_q.items():
        assert [h["rank"] for h in hits] == list(range(len(hits)))
        best = hits[0]
        # 0-based half-open: a whole self hit spans [0, len).
        if best["target"] == f"q{q}":
            assert (best["q_start"], best["q_end"]) == (0, best["q_len"])
            assert best["identity"] == 1.0 and best["description"] == f"q{q}"
    # The single residue has no hit at all (the survey's finding).
    survey = json.loads((SURVEY.parent.parent / "survey.json").read_text())
    single = [k for k, v in survey["proteins"].items() if v["length"] == 1]
    assert single and all(int(k[1:]) not in by_q for k in single)


def test_max_hits_and_a_bad_row():
    text = SURVEY.read_text()
    rows = parse_convertalis(text, list(range(len(_fixture()))), max_hits=1)
    assert all(r["rank"] == 0 for r in rows)
    with pytest.raises(ValueError, match="columns"):
        parse_convertalis("q0\tq1\t1.0\n", [0], max_hits=1)


def _mmseqs_or_skip():
    import constellation.thirdparty.mmseqs2  # noqa: F401
    from constellation.thirdparty.registry import try_find

    if try_find("mmseqs2") is None:
        pytest.skip("mmseqs2 is not installed")


def test_a_real_search_of_the_fixture_against_itself(tmp_path, monkeypatch):
    _mmseqs_or_skip()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    seqs = sorted({canonical_protein(s) for _, s in _fixture()})
    target = tmp_path / "proteome.faa"
    target.write_text("".join(f">t{i} protein {i}\n{s}\n" for i, s in enumerate(seqs)))
    h = Homology(target=proteome_target(target, "fixture@test"), threads=1, index=False)
    rep = annotate(seqs, [h], cache_root=tmp_path / "cache")
    counts = rep["homology.proteome"].states["homology.proteome"]
    assert counts[HIT] == len(seqs) - 1 and counts[NO_HIT] == 1  # "M" alone
    st = Store(tmp_path / "cache", h.identity())
    hits = st.results("hits")
    best = hits.filter(hits.column("rank").to_numpy() == 0) if hits.num_rows else hits
    keys = protein_keys(seqs)
    names = {c: f"t{i}" for i, c in enumerate(keys.column("content_id").to_pylist())}
    # Every protein finds itself, whole, and nothing scores above it (an X
    # scores alike against any residue, so calmodulin with and without one
    # tie for either query).
    rows = list(
        zip(
            *(
                hits.column(n).to_pylist()
                for n in (
                    "content_id",
                    "target",
                    "q_start",
                    "q_end",
                    "q_len",
                    "bits",
                    "database",
                )
            )
        )
    )
    best_bits = {
        c: b
        for c, b in zip(
            best.column("content_id").to_pylist(), best.column("bits").to_pylist()
        )
    }
    for c in best_bits:
        own = [r for r in rows if r[0] == c and r[1] == names[c]]
        assert own, f"{names[c]} did not find itself"
        _, _, qs, qe, ql, bits, db = own[0]
        assert (qs, qe) == (0, ql) and bits == best_bits[c] and db == "proteome"
    assert st.provenance["label"] == "fixture@test"
    # The index was built once, under the databases cache, and is reused.
    built = list((tmp_path / "db" / "_proteomes").glob("*/derived/mmseqs2-*"))
    assert len(built) == 1
    again = Homology(target=proteome_target(target, "fixture@test"), threads=1, index=False)
    assert again.identity() == h.identity()
    assert (
        annotate(seqs, [again], cache_root=tmp_path / "cache")["homology.proteome"].attempted
        == 0
    )


def test_an_output_is_held_to_mmseqs_own_counts():
    """Review of PR3a, 2026-12-13: a query absent from the output became a
    terminal no_hit whether or not the output was whole."""
    counts = {"q0": 2, "q1": 1, "q2": 0}
    whole = "q0\ta\nq0\tb\nq1\tc\n"
    check_complete(whole, counts, 3, "x.tsv")
    # Cut after every query with a result has already appeared.
    with pytest.raises(HomologyOutputError, match="cut short"):
        check_complete("q0\ta\nq1\tc\n", counts, 3, "x.tsv")
    with pytest.raises(HomologyOutputError, match="cut short"):
        check_complete("", counts, 3, "x.tsv")
    with pytest.raises(HomologyOutputError, match="2 of 3"):
        check_complete(whole, {"q0": 2, "q1": 1}, 3, "x.tsv")
    with pytest.raises(HomologyOutputError, match="not given"):
        check_complete(whole, {**counts, "q9": 0}, 3, "x.tsv")
    check_complete("", {"q0": 0}, 1, "x.tsv")  # a whole output of no results


def test_a_search_output_cut_short_fails_the_batch(tmp_path, monkeypatch):
    _mmseqs_or_skip()
    import constellation.thirdparty.mmseqs2_run as mr

    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    seqs = sorted({canonical_protein(s) for _, s in _fixture()})
    target = tmp_path / "proteome.faa"
    target.write_text("".join(f">t{i} protein {i}\n{s}\n" for i, s in enumerate(seqs)))
    real = mr.run_mmseqs

    def cut(args, **kw):
        res = real(args, **kw)
        if args[0] == "convertalis":
            out = Path(args[4])
            lines = out.read_text().splitlines(keepends=True)
            out.write_text("".join(lines[:-1]))  # its last line lost
        return res

    monkeypatch.setattr(mr, "run_mmseqs", cut)
    h = Homology(target=proteome_target(target, "fixture@test"), threads=1, index=False)
    rep = annotate(seqs, [h], cache_root=tmp_path / "cache")
    counts = rep["homology.proteome"].states["homology.proteome"]
    assert counts.get(NO_HIT, 0) == 0 and counts.get(HIT, 0) == 0
    assert counts[FAILED] == len(seqs)
    monkeypatch.setattr(mr, "run_mmseqs", real)
    rep = annotate(seqs, [h], cache_root=tmp_path / "cache")
    counts = rep["homology.proteome"].states["homology.proteome"]
    assert counts[HIT] == len(seqs) - 1 and counts[NO_HIT] == 1


def test_check_takes_every_canonical_protein(tmp_path, monkeypatch):
    _mmseqs_or_skip()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    target = tmp_path / "p.faa"
    target.write_text(">a\nMKV\n")
    h = Homology(target=proteome_target(target, "x@y"), threads=1, index=False)
    b = Batch("b", protein_keys(["MXUBZ", "M"]))
    assert h.check(b).taken == [0, 1]
    out = check_batch_result(h, b, h.run(b, tmp_path))
    assert out.status.column("state").to_pylist() == [NO_HIT, NO_HIT]


def test_one_proteome_under_two_labels_shares_its_index(tmp_path, monkeypatch):
    # Codex, 2026-12-09: the index was stamped with the label, so the same
    # bytes under a second label met StageConflict and every batch failed.
    _mmseqs_or_skip()
    monkeypatch.setenv("CONSTELLATION_DATABASES_HOME", str(tmp_path / "db"))
    target = tmp_path / "p.faa"
    target.write_text(">a\nMKVLAAGIVALLLAAGCSS\n>b\nMSTNPKPQRKTKRNTNRRPQDVKFPGG\n")
    a = Homology(target=proteome_target(target, "one@label"), threads=1, index=False)
    b = Homology(target=proteome_target(target, "other-dir-name"), threads=1, index=False)
    built = a.index(a.target)
    assert b.index(b.target) == built
    # Since the split by target (PR3a), the label is provenance: one
    # identity, and hit rows name the target.
    assert a.identity() == b.identity()
    batch = Batch("b", protein_keys(["MKVLAAGIVALLLAAGCSS"]))
    work = tmp_path / "w"
    work.mkdir()
    out = check_batch_result(b, batch, b.run(batch, work))
    assert set(out.results["hits"].column("database").to_pylist()) == {"proteome"}
