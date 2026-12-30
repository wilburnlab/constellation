"""scripts/review/fails_before.py (coding rule R13) on hostile cases.

Each case builds a throwaway git repository, makes a change, and checks the verdicts, the exit status,
and that the caller's checkout and git registrations are untouched. The cases are the ones Codex's
review of PR #142 reproduced against the first version of the script.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

VERDICTS = {
    "fails-before",
    "missing-api",
    "error-before",
    "passes-before",
    "skipped-before",
    "not-run-before",
    "fails-now",
    "skipped-now",
}
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review" / "fails_before.py"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path) -> str:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo with space"
    (root / "tests").mkdir(parents=True)
    _git(root, "init", "-q")
    (tmp_path / "scratch").mkdir()
    return root


def _run(repo: Path, *args: str, base: str = "HEAD~", head: str | None = "HEAD"):
    cmd = [sys.executable, str(SCRIPT), "--base", base]
    if head is not None:
        cmd += ["--head", head]
    env = dict(os.environ, TMPDIR=str(repo.parent / "scratch"))
    out = subprocess.run(
        cmd + list(args), cwd=repo, env=env, capture_output=True, text=True, timeout=300
    )
    verdicts = {}
    for line in out.stdout.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0] in VERDICTS and "(base " not in parts[1]:
            verdicts[parts[1]] = parts[0]
    return out, verdicts


def _no_leftovers(repo: Path) -> None:
    assert _git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    assert list((repo.parent / "scratch").iterdir()) == []


def test_verdicts_follow_the_failure_not_its_text(repo: Path):
    (repo / "app.py").write_text("new = False\ndef result():\n    return None\n")
    _commit(repo)
    (repo / "app.py").write_text('new = True\ndef result():\n    return "abc"\n')
    (repo / "tests" / "test_cases.py").write_text(
        """import pytest
from app import new, result

class TestDemo:
    @pytest.mark.parametrize("n", [0, 1], ids=["a b", "x::y"])
    def test_p(self, n):
        assert n or new

@pytest.mark.xfail
def test_always():
    assert False

def test_attr():
    assert result().upper() == "ABC"

def test_text():
    assert new, "NameError"

def test_api():
    if not new:
        from app import absent  # noqa: F401

@pytest.fixture
def setup():
    if not new:
        raise RuntimeError("broken fixture")

@pytest.fixture
def teardown():
    yield
    if not new:
        raise RuntimeError("cleanup")

def test_setup(setup):
    pass

def test_teardown(teardown):
    pass

def test_unrelated_error():
    if not new:
        raise RuntimeError("boom")

def test_skip_now():
    if new:
        pytest.skip()

def test_skip_before():
    if not new:
        pytest.skip()

def test_fails_now():
    assert not new
"""
    )
    _commit(repo)
    out, v = _run(repo)
    t = "tests/test_cases.py::"
    assert v.get(t + "TestDemo::test_p[a b]") == "fails-before"
    assert v.get(t + "TestDemo::test_p[x::y]") == "passes-before"
    assert v.get(t + "test_always") == "skipped-now"
    assert (
        v.get(t + "test_attr") == "error-before"
    )  # a None returned, not a missing API
    assert (
        v.get(t + "test_text") == "fails-before"
    )  # the message names NameError; the type does not
    assert v.get(t + "test_api") == "missing-api"
    assert v.get(t + "test_setup") == "error-before"
    assert v.get(t + "test_teardown") == "error-before"
    assert v.get(t + "test_unrelated_error") == "error-before"
    assert v.get(t + "test_skip_now") == "skipped-now"
    assert v.get(t + "test_skip_before") == "skipped-before"
    assert v.get(t + "test_fails_now") == "fails-now"
    assert out.returncode == 0
    assert (
        _run(repo, "--strict")[0].returncode == 1
    )  # anything but evidence fails strict
    _no_leftovers(repo)


@pytest.mark.parametrize(
    ("code", "verdict"),
    [
        (
            'if not new:\n    pytest.skip("old", allow_module_level=True)\n',
            "skipped-before",
        ),
        ('if not new:\n    raise RuntimeError("collection")\n', "error-before"),
        ("if not new:\n    from app import absent  # noqa: F401\n", "missing-api"),
    ],
)
def test_module_level_outcomes_on_the_parent(repo: Path, code: str, verdict: str):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_m.py").write_text(
        "import pytest\nfrom app import new\n"
        + code
        + "def test_me():\n    assert new\n"
    )
    _commit(repo)
    out, v = _run(repo, "--strict")
    assert v.get("tests/test_m.py::test_me") == verdict
    assert out.returncode == 1  # none of these is evidence


def test_strict_needs_evidence(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_ok.py").write_text(
        "from app import new\ndef test_me():\n    assert new\n"
    )
    _commit(repo)
    out, v = _run(repo, "--strict")
    assert v == {"tests/test_ok.py::test_me": "fails-before"} and out.returncode == 0


@pytest.mark.parametrize(
    "extra",
    [["--pytest-arg=--no-such-option"], ["--pytest-arg=-k", "--pytest-arg=nothing"]],
)
def test_a_failed_or_empty_pytest_run_aborts(repo: Path, extra: list[str]):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "tests" / "test_ok.py").write_text("def test_me():\n    pass\n")
    _commit(repo)
    out, _ = _run(repo, "--strict", *extra)
    assert out.returncode == 3, out.stdout + out.stderr


def test_a_broken_conftest_aborts(repo: Path):
    (repo / "README").write_text("x")
    _commit(repo)
    (repo / "tests" / "conftest.py").write_text('raise ValueError("broken")\n')
    (repo / "tests" / "test_ok.py").write_text("def test_me():\n    pass\n")
    _commit(repo)
    out, _ = _run(repo, "--strict")
    assert out.returncode == 3, out.stdout + out.stderr


def test_the_working_tree_is_never_run_in_place(repo: Path):
    (repo / "tracked").write_text("original")
    _commit(repo)
    (repo / "tests" / "test_write.py").write_text(
        'from pathlib import Path\ndef test_write():\n    Path("tracked").write_text("changed")\n'
    )
    out, v = _run(repo, head=None, base="HEAD")
    assert v.get("tests/test_write.py::test_write") == "passes-before", (
        out.stdout + out.stderr
    )
    assert (repo / "tracked").read_text() == "original"
    assert not list(repo.rglob("__pycache__"))
    _no_leftovers(repo)


def test_a_symlink_in_the_parent_is_never_written_through(repo: Path):
    target = repo / "tracked"
    target.write_text("clean")
    (repo / "tests" / "data").symlink_to(target)
    _commit(repo)
    (repo / "tests" / "data").unlink()
    (repo / "tests" / "data").symlink_to("changed-link")
    (repo / "tests" / "test_t.py").write_text("def test_one():\n    pass\n")
    _commit(repo)
    _run(repo)
    assert target.read_text() == "clean"
    _no_leftovers(repo)


def test_renames_deletions_and_spaces(repo: Path):
    (repo / "tests" / "test_old.py").write_text(
        "def test_old():\n    pass\n" + "# pad\n" * 30
    )
    (repo / "tests" / "test_gone.py").write_text("def test_gone():\n    pass\n")
    _commit(repo)
    (repo / "tests" / "test_old.py").rename(repo / "tests" / "test_renamed.py")
    (repo / "tests" / "test_gone.py").unlink()
    (repo / "tests" / "test_a space.py").write_text("def test_space():\n    pass\n")
    (repo / "tests" / "test space.py").write_text("def test_explicit():\n    pass\n")
    _commit(repo)
    out, v = _run(repo)
    assert v.get("tests/test_renamed.py::test_old") == "passes-before"
    assert v.get("tests/test_a space.py::test_space") == "passes-before"
    # Not a test_*.py name, so not discovered; named explicitly, it runs (never split on spaces).
    assert "tests/test space.py::test_explicit" not in v
    assert _run(repo, "tests/test space.py")[1] == {
        "tests/test space.py::test_explicit": "passes-before"
    }
    assert "removed         tests/test_gone.py" in out.stdout
    assert (
        "tests/test_old.py" in out.stdout
    )  # listed as removed, never run on the parent


def test_the_harness_is_held_at_the_change(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    (repo / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef flag():\n    return False\n"
    )
    (repo / "pytest.ini").write_text("[pytest]\npython_functions = check_*\n")
    _commit(repo)
    (repo / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef flag():\n    return True\n"
    )
    (repo / "pytest.ini").write_text("[pytest]\npython_functions = test_* check_*\n")
    (repo / "tests" / "test_c.py").write_text(
        "def check_fixture(flag):\n    assert flag\ndef test_config():\n    pass\n"
    )
    _commit(repo)
    out, v = _run(repo, "--strict")
    # Only conftest and configuration changed: nothing under test did, so there is no evidence.
    assert set(v.values()) == {"passes-before"}, out.stdout
    assert out.returncode == 1
    assert "conftest.py" in out.stdout and "pytest.ini" in out.stdout


def test_an_unrelated_base_is_refused(repo: Path):
    (repo / "app.py").write_text("new = True\n")
    root = _commit(repo)
    (repo / "app.py").write_text("new = False\n")
    side = _commit(repo)
    _git(repo, "checkout", "-q", "--detach", root)
    (repo / "tests" / "test_t.py").write_text(
        "from app import new\ndef test_one():\n    assert new\n"
    )
    _commit(repo)
    out, _ = _run(repo, base=side)
    assert out.returncode == 2 and "not an ancestor" in out.stderr
    assert _run(repo)[1] == {"tests/test_t.py::test_one": "passes-before"}


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_an_interrupt_leaves_nothing_behind(repo: Path, sig: int):
    (repo / "README").write_text("x")
    _commit(repo)
    started = repo.parent / "started"
    (repo / "tests" / "test_slow.py").write_text(
        "from pathlib import Path\nimport time\n"
        f"def test_slow():\n    Path({str(started)!r}).touch()\n    time.sleep(60)\n"
    )
    _commit(repo)
    env = dict(os.environ, TMPDIR=str(repo.parent / "scratch"))
    proc = subprocess.Popen(
        [sys.executable, str(SCRIPT), "--base", "HEAD~", "--head", "HEAD"],
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    for _ in range(600):
        if started.exists():
            break
        time.sleep(0.05)
    assert started.exists()
    proc.send_signal(sig)
    proc.communicate(timeout=60)
    _no_leftovers(repo)
