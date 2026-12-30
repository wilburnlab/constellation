"""scripts/review/mutate_fails_before.py (coding rule R13): its controls, guards and mutation texts.

Kept apart from tests/test_review_fails_before.py because the mutants run that file: a test that reads
the mutation texts would fail on every mutant and make every mutation read as caught (fc142d.I1).
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MUTATE = ROOT / "scripts" / "review" / "mutate_fails_before.py"
SCRIPT = ROOT / "scripts" / "review" / "fails_before.py"


def _load():
    spec = importlib.util.spec_from_file_location("mutate_under_test", MUTATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_mutation_still_applies():
    mutate = _load()
    original = SCRIPT.read_text()
    for name in mutate.MUTATIONS:
        assert mutate._apply(original, name) != original, name


@pytest.mark.parametrize(
    "run, status",
    [
        ("control-fails", 3),
        ("noop-caught", 3),
        ("crash", 3),
        ("all-caught", 0),
        ("one-missed", 1),
    ],
)
def test_the_mutation_check_needs_a_passing_control(
    monkeypatch: pytest.MonkeyPatch, run: str, status: int
):
    mutate = _load()

    def fake(name, src, scratch):
        if run == "crash":
            raise RuntimeError("pytest exited 4")
        if name == "_control":
            return name, run == "control-fails", "test_x"
        if name == "_noop":
            return name, run == "noop-caught", "test_x"
        return name, not (run == "one-missed" and name == "where_off"), "test_x"

    monkeypatch.setattr(mutate, "_run", fake)
    try:
        got = mutate.main(["where_off", "crash_exits_1"])
    except Exception as e:  # a crash must be an exit status, never an exception
        got = repr(e)
    assert got == status
    assert mutate.main(["where_off", "where_off"]) == 2
    assert mutate.main(["no_such_mutation"]) == 2


def _fake_pytest(monkeypatch: pytest.MonkeyPatch, mutate, returncode: int, stdout: str):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")

    monkeypatch.setattr(mutate.subprocess, "run", run)


def test_a_pytest_failure_is_no_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mutate = _load()
    _fake_pytest(monkeypatch, mutate, 4, "ERROR: usage\n")
    with pytest.raises(RuntimeError, match="pytest exited 4"):
        mutate._run("where_off", "src", tmp_path)


def test_an_error_counts_as_caught(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    mutate = _load()
    _fake_pytest(monkeypatch, mutate, 1, "ERROR tests/t.py::test_a - boom\n")
    assert mutate._run("where_off", "src", tmp_path)[1] is True


def test_a_mutation_that_no_longer_applies_exits_2(monkeypatch: pytest.MonkeyPatch):
    mutate = _load()
    monkeypatch.setitem(mutate.MUTATIONS, "where_off", [("text that is not there", "")])
    assert mutate.main(["where_off"]) == 2


def test_the_noop_still_applies():
    mutate = _load()
    assert mutate._apply(SCRIPT.read_text(), "_noop") != SCRIPT.read_text()
