"""The disorder annotator (``annotation.disorder``) against the survey's
record of metapredict on the fixture (skipped where metapredict is not
installed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import constellation.data
from constellation.annotation.base import Batch, check_batch_result
from constellation.annotation.keys import protein_key, protein_keys
from constellation.annotation.run import annotate
from constellation.annotation.schemas import HIT, NO_HIT, REFUSED
from constellation.annotation.store import Store

pytest.importorskip("metapredict")

from constellation.annotation.disorder import Disorder  # noqa: E402

RAW = Path(constellation.data.__file__).parent / "_raw" / "annotation"
SURVEY = sorted((RAW / "metapredict").glob("*/outputs/disorder.json"))[-1]


def _fixture() -> list[str]:
    seqs, cur = [], []
    for line in (RAW / "fixture_proteins.fasta").read_text().splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.append(line.strip())
    seqs.append("".join(cur))
    return seqs


def test_agrees_with_the_survey_and_refuses_what_metapredict_cannot_take(tmp_path):
    raw = _fixture()
    survey = json.loads(SURVEY.read_text())
    d = Disorder()
    rep = annotate(raw, [d], cache_root=tmp_path)["disorder"]
    st = Store(tmp_path, d.identity())
    status = st.status()
    state = {
        (c, f): (s, r)
        for c, f, s, r in zip(
            *(
                status.column(n).to_pylist()
                for n in ("content_id", "feature_set", "state", "reason")
            )
        )
    }
    scal = st.results("scalars")
    frac = {
        c: v
        for c, f, v in zip(
            *(scal.column(n).to_pylist() for n in ("content_id", "feature", "value"))
        )
        if f == "fraction_disordered"
    }
    regs = st.results("regions")
    by_protein: dict[int, list] = {}
    for c, a, b in zip(
        *(regs.column(n).to_pylist() for n in ("content_id", "start", "end"))
    ):
        by_protein.setdefault(c, []).append([a, b])

    checked = 0
    for i, seq in enumerate(raw):
        entry = survey[f"q{i}"]
        cid, _ = protein_key(seq)
        if "error" in entry:
            # X, U and * (the last is dropped by canonical form, so its
            # protein is the canonical insulin-2 and is scored).
            if "*" in seq:
                continue
            s, reason = state[(cid, "disorder.summary")]
            assert s == REFUSED and reason.startswith("residue_not_accepted")
            continue
        if seq != seq.upper():
            continue  # the lower-case copy is the same protein as its upper-case one
        assert frac[cid] == pytest.approx(entry["fraction_disordered"], abs=1e-4)
        assert sorted(by_protein.get(cid, [])) == sorted(entry["disordered_domains"])
        rs, _ = state[(cid, "disorder.regions")]
        assert rs == (HIT if entry["disordered_domains"] else NO_HIT)
        checked += 1
    assert checked >= 12
    assert (
        rep.states["disorder.summary"][REFUSED] == 2
    )  # GPX1 (U) and calmodulin with X


def test_a_batch_answer_meets_the_contract(tmp_path):
    d = Disorder()
    b = Batch(
        "b", protein_keys(["M", "MSSSSPRSKKRRSRSRSRS" * 4, "MKVLAAGIVGLLLAQPAMA" * 3])
    )
    out = check_batch_result(d, b, d.run(b, tmp_path))
    import pyarrow.compute as pc

    regions = out.status.filter(
        pc.equal(out.status.column("feature_set"), "disorder.regions")
    )
    assert regions.column("state").to_pylist() == [HIT, HIT, NO_HIT]
    assert d.identity()["metapredict"].startswith("3.")
