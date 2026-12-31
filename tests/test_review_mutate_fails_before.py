"""scripts/review/mutate_fails_before.py (coding rule R13): its controls, guards and mutation texts.

Kept apart from tests/test_review_fails_before.py because the mutants run that file: a test that reads
the mutation texts would fail on every mutant and make every mutation read as caught (fc142d.I1).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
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
    assert mutate._apply(SCRIPT.read_text(), mutate.NOOP) != SCRIPT.read_text()


def test_the_judged_tests_never_read_the_script_or_the_mutations():
    # A judged test that reads the text being mutated fails on every mutant (fc142d.I1). The no-op
    # catches tests that read the mutation table; this catches one that greps the script itself.
    judged = (ROOT / "tests" / "test_review_fails_before.py").read_text()
    for marker in (
        "mutate_fails_before",
        "MUTATIONS",
        "SCRIPT.read_text",
        "SCRIPT.open",
    ):
        assert marker not in judged, marker


def test_the_negative_control_is_never_run_as_a_mutation():
    mutate = _load()
    assert mutate.main([mutate.NOOP]) == 2


def test_the_negative_control_refuses_fc142d_i1(tmp_path: Path):
    # Re-create I1 in a scratch copy: the mutation script copied into each mutant, and a judged test
    # that reads the mutation table. The no-op must make the run refuse itself (exit 3), not report
    # every mutation as caught.
    review = tmp_path / "scripts" / "review"
    review.mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    (review / "fails_before.py").write_text(SCRIPT.read_text())
    copy_line = '    shutil.copy(TESTS, d / "tests")\n'
    text = MUTATE.read_text()
    assert text.count(copy_line) == 1
    text = text.replace(
        copy_line,
        copy_line
        + '    shutil.copy(Path(__file__).resolve(), d / "scripts" / "review")\n',
    )
    (review / "mutate_fails_before.py").write_text(text)
    (tmp_path / "tests" / "test_review_fails_before.py").write_text(
        "import importlib.util\nfrom pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[1]\n"
        "def test_drift():\n"
        "    p = ROOT / 'scripts' / 'review' / 'mutate_fails_before.py'\n"
        "    spec = importlib.util.spec_from_file_location('m', p)\n"
        "    m = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(m)\n"
        "    src = (ROOT / 'scripts' / 'review' / 'fails_before.py').read_text()\n"
        "    for name in m.MUTATIONS:\n"
        "        m._apply(src, name)\n"
    )
    out = subprocess.run(
        [sys.executable, str(review / "mutate_fails_before.py"), "where_off"],
        cwd=tmp_path,
        env=dict(os.environ, TMPDIR=str(tmp_path)),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 3, out.stdout + out.stderr
    assert "changes only a comment reads as caught" in out.stderr
