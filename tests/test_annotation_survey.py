"""The captured tool survey (``scripts/survey-annotation.py``) is of the
fixture as it stands, and says what the engine's rules rest on."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import constellation.data

RAW = Path(constellation.data.__file__).parent / "_raw" / "annotation"
FIXTURE = RAW / "fixture_proteins.fasta"
SURVEYS = sorted(RAW.glob("*/*/survey.json"))


def test_both_tools_surveyed():
    assert {p.parent.parent.name for p in SURVEYS} == {"mmseqs2", "metapredict"}


@pytest.mark.parametrize("path", SURVEYS, ids=lambda p: f"{p.parent.parent.name}")
def test_survey_is_of_the_current_fixture(path):
    survey = json.loads(path.read_text())
    digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert survey["fixture_sha256"] == digest, "re-run scripts/survey-annotation.py"
    n = FIXTURE.read_text().count(">")
    assert len(survey["proteins"]) == n


def _survey(tool):
    (path,) = [p for p in SURVEYS if p.parent.parent.name == tool]
    return json.loads(path.read_text())["proteins"]


def test_metapredict_refuses_what_canonical_keys_keep():
    # X and U are canonical residues, so the engine must record them as
    # refused for disorder; * never reaches a tool (canonical_protein drops it).
    by_case = {v["header"].split()[0]: v for v in _survey("metapredict").values()}
    assert by_case["edge:x"]["outcome"] == "error"
    assert by_case["uniprot:P11352"]["outcome"] == "error"  # selenocysteine
    assert by_case["edge:terminal_stop"]["outcome"] == "error"


def test_mmseqs_keeps_a_stop_as_a_residue():
    by_case = {v["header"].split()[0]: v for v in _survey("mmseqs2").values()}
    stop = by_case["edge:terminal_stop"]
    assert stop["stored"] == "same" and stop["length"] == 111
    assert by_case["edge:length1"]["n_hits"] == 0
