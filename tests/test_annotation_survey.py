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


def test_every_tool_surveyed():
    assert {p.parent.parent.name for p in SURVEYS} == {
        "mmseqs2",
        "metapredict",
        "pyhmmer",
        "eggnog-mapper",
    }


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


def _whole(tool):
    (path,) = [p for p in SURVEYS if p.parent.parent.name == tool]
    return json.loads(path.read_text())


def test_eggnog_mapper_reports_a_git_repository_it_sits_in():
    # The adapter runs it with GIT_DIR=/dev/null and reads the version from
    # its package (docs/plans/annotation-field-mapping.md).
    v = _whole("eggnog-mapper")["version_string"]
    assert v["with_GIT_DIR_dev_null"].startswith("emapper-2.1.15 ")
    assert v["inside_this_repository"].startswith(
        "emapper-<the enclosing repository's tag> "
    )


def test_eggnog_mapper_seed_without_annotation_and_seed_detail():
    s = _whole("eggnog-mapper")
    assert s["columns"]["fixture.emapper.seed_orthologs"] == [
        "#qseqid",
        "sseqid",
        "evalue",
        "bitscore",
        "qstart",
        "qend",
        "sstart",
        "send",
        "pident",
        "qcov",
        "scov",
    ]
    assert s["columns"]["upstream.emapper.annotations"][:9] == [
        "#query",
        "seed_ortholog",
        "evalue",
        "score",
        "eggNOG_OGs",
        "max_annot_lvl",
        "COG_category",
        "Description",
        "Preferred_name",
    ]
    by_case = {v["header"].split()[0]: v for v in s["proteins"].values()}
    hras = by_case["uniprot:Q61411"]
    assert hras["seed"] and not hras["annotated"]


def test_pyhmmer_scans_without_the_batch_and_searches_with_it():
    # Why pfam scans (docs/plans/annotation-field-mapping.md): under
    # hmmscan nothing moves with the batch; under hmmsearch the c-E-value
    # does, and nothing else.
    s = _whole("pyhmmer")
    assert s["pfam_release"] == "39.0" and s["n_models"] == 53275
    assert s["hmmscan_fields_moved_by_batch"] == {"q3": [], "q13": []}
    moved = s["hmmsearch_fields_moved_by_batch"]
    assert moved and {f for v in moved.values() for d in v for f in d} == {"c_evalue"}


def test_pyhmmer_takes_every_residue_the_engine_keeps():
    by_case = {
        v["header"].split()[0]: v for v in _whole("pyhmmer")["proteins"].values()
    }
    for case in ("edge:x", "uniprot:P11352", "edge:terminal_stop", "edge:lowercase"):
        assert by_case[case]["digitized"] == "same" and "error" not in by_case[case]
    assert by_case["edge:lowercase"]["models"] == by_case["uniprot:Q61411"]["models"]
    assert by_case["edge:length1"]["models"] == []


def test_the_pfam_subset_holds_every_model_that_hit():
    import gzip

    s = _whole("pyhmmer")
    hit = {m for p in s["proteins"].values() for m in p.get("models", [])}
    path = (
        RAW
        / "pyhmmer"
        / s["version"]
        / "outputs"
        / f"pfam-{s['pfam_release']}-subset.hmm.gz"
    )
    with gzip.open(path, "rt") as fh:
        held = {line.split()[1] for line in fh if line.startswith("ACC ")}
    assert held == hit


@pytest.mark.parametrize(
    "argv, says",
    [
        (["--only", "pyhmmer"], "needs --pfam-dir"),
        (["--only", "eggnog"], "needs --emapper-prefix"),
        (["--only", "eggnog", "--emapper-prefix", "/x"], "together"),
        (["--emapper-fixtures", "/x"], "together"),
    ],
)
def test_the_survey_refuses_a_run_it_cannot_do(argv, says, capsys):
    """Review of PR3.0, 2026-12-10: ``--only pyhmmer`` without its Pfam exited
    0 having surveyed nothing, and a prefix without fixtures reached
    ``None.resolve()``. Refused before any survey runs."""
    import importlib.util

    script = Path(__file__).parents[1] / "scripts" / "survey-annotation.py"
    spec = importlib.util.spec_from_file_location("survey_annotation", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit) as exc:
        mod.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert says in err and "fixture proteins" not in err
