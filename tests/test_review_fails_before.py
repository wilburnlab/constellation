"""scripts/review/fails_before.py (coding rule R13) on hostile cases.

Each case builds a throwaway git repository, makes a change, and checks the verdicts, the exit status,
and that the caller's checkout and git registrations are untouched. The cases are the ones Codex's
review of PR #142 reproduced against the first version of the script.
"""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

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


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fb():
    return _load(SCRIPT, "fails_before_under_test")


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


def _run(
    repo: Path,
    *args: str,
    base: str = "HEAD~",
    head: str | None = "HEAD",
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
):
    cmd = [sys.executable, str(SCRIPT), "--base", base]
    if head is not None:
        cmd += ["--head", head]
    env = dict(os.environ, **(env or {}), TMPDIR=str(repo.parent / "scratch"))
    out = subprocess.run(
        cmd + list(args),
        cwd=cwd or repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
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
    # Where the parent failed, so a reviewer can check it is the fix's assertion.
    assert "AssertionError at tests/test_ok.py:3" in out.stdout


def test_a_module_broken_on_the_change_is_reported(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "tests" / "test_broken.py").write_text(
        "from app import not_there\ndef test_b():\n    pass\n"
    )
    _commit(repo)
    out, v = _run(repo, "--strict")
    assert v == {"tests/test_broken.py": "fails-now"}, out.stdout + out.stderr
    assert out.returncode == 1


@pytest.mark.parametrize(
    "old, message",
    [
        ("import pytest\n    pytest.exit('the old code ends the session')", "exited 2"),
        ("import os\n    os._exit(0)", "wrote no report"),
    ],
    ids=["pytest-exit", "no-report"],
)
def test_the_parent_ending_pytest_aborts(repo: Path, old: str, message: str):
    (repo / "app.py").write_text(f"def check():\n    {old}\n")
    _commit(repo)
    (repo / "app.py").write_text("def check():\n    return True\n")
    (repo / "tests" / "test_ok.py").write_text(
        "from app import check\ndef test_me():\n    assert check()\n"
    )
    _commit(repo)
    out, _ = _run(repo)
    assert out.returncode == 3 and message in out.stderr, out.stdout + out.stderr
    _no_leftovers(repo)


def test_credentials_are_not_passed_to_the_tests(repo: Path):
    (repo / "README").write_text("x")
    _commit(repo)
    (repo / "tests" / "test_env.py").write_text(
        "import os\ndef test_env():\n"
        "    assert 'FAILS_BEFORE_PROBE_TOKEN' not in os.environ\n"
        "    assert os.environ['FAILS_BEFORE_PROBE_PLAIN'] == '1'\n"
    )
    _commit(repo)
    env = {"FAILS_BEFORE_PROBE_TOKEN": "secret", "FAILS_BEFORE_PROBE_PLAIN": "1"}
    out, v = _run(repo, env=env)
    assert v == {"tests/test_env.py::test_env": "passes-before"}, out.stdout


def test_test_paths_are_relative_to_the_current_directory(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_b.py").write_text(
        "from app import new\ndef test_b():\n    assert new\n"
    )
    _commit(repo)
    out, v = _run(repo, "test_b.py::test_b", cwd=repo / "tests")
    assert v == {"tests/test_b.py::test_b": "fails-before"}, out.stdout + out.stderr


@pytest.mark.parametrize(
    "args, message",
    [
        (["tests/test_nope.py"], "does not exist in the change"),
        (["../outside.py"], "is outside the repository"),
        (["."], "is the repository root"),
        (["--base", "no-such-ref"], "is not a commit"),
        (["--base", "HEAD"], "no test file added or modified"),
    ],
    ids=["missing", "outside", "root", "bad-ref", "no-tests"],
)
def test_usage_errors_exit_2(repo: Path, args: list[str], message: str):
    (repo / "README").write_text("x")
    _commit(repo)
    (repo / "tests" / "test_ok.py").write_text("def test_me():\n    pass\n")
    _commit(repo)
    out, _ = _run(repo, *args)  # a later --base overrides the default one
    assert out.returncode == 2 and message in out.stderr, out.stdout + out.stderr
    _no_leftovers(repo)


def test_a_crash_never_reads_as_no_evidence(
    repo: Path, fb, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
):
    module = fb

    def crash(*args, **kwargs):
        raise RuntimeError("unexpected")

    (repo / "README").write_text("x")
    _commit(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(module, "_changed_tests", crash)
    assert module.main(["--base", "HEAD", "--head", "HEAD", "--strict"]) == 3
    assert "failed unexpectedly" in capsys.readouterr().err


def test_the_failing_line_is_the_innermost_in_the_test_file(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_n.py").write_text(
        "from app import new\n"
        "def test_n():\n"
        "    def inner():\n"
        "        assert new\n"
        "    inner()\n"
    )
    _commit(repo)
    out, v = _run(repo)
    assert v == {"tests/test_n.py::test_n": "fails-before"}, out.stdout
    assert "AssertionError at tests/test_n.py:4" in out.stdout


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
    # The parent's tests/data is a link to a tracked directory; the change makes it a real directory.
    # Holding the harness copies the change's tests/data over the parent's: it must replace the link,
    # never write into what it points at.
    (repo / "shared").mkdir()
    shared = repo / "shared" / "x"
    shared.write_text("clean")
    (repo / "tests" / "data").symlink_to("../shared")
    _commit(repo)
    (repo / "tests" / "data").unlink()
    (repo / "tests" / "data").mkdir()
    (repo / "tests" / "data" / "x").write_text("changed")
    (repo / "tests" / "test_t.py").write_text(
        "from pathlib import Path\n"
        "def test_one():\n"
        "    assert Path('tests/data/x').read_text() == 'changed'\n"
        "    assert Path('shared/x').read_text() == 'clean'\n"
    )
    _commit(repo)
    out, v = _run(repo)
    assert out.returncode == 0, out.stdout + out.stderr
    assert v == {"tests/test_t.py::test_one": "passes-before"}
    assert shared.read_text() == "clean"
    _no_leftovers(repo)


@pytest.mark.parametrize("target", ["/usr", "../../outside"])
def test_a_symlink_leaving_the_repository_aborts(repo: Path, target: str):
    (repo / "app.py").write_text("new = False\n")
    (repo / "vendor").symlink_to(target)
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_t.py").write_text(
        "from app import new\ndef test_one():\n    assert new\n"
    )
    _commit(repo)
    out, _ = _run(repo, "--strict")
    assert out.returncode == 3, out.stdout + out.stderr
    assert "cannot be extracted safely" in out.stderr and "Traceback" not in out.stderr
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


@pytest.mark.parametrize(
    "name, body",
    [
        ("pytest.toml", '[pytest]\npython_functions = ["test_*", "check_*"]\n'),
        (".pytest.toml", '[pytest]\npython_functions = ["test_*", "check_*"]\n'),
        (".pytest.ini", "[pytest]\npython_functions = test_* check_*\n"),
    ],
)
def test_every_pytest_config_name_is_held(repo: Path, name: str, body: str):
    if name.endswith(".toml") and int(pytest.__version__.split(".")[0]) < 9:
        pytest.skip("pytest reads pytest.toml from version 9")
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / name).write_text(body)
    (repo / "tests" / "test_c.py").write_text(
        "from app import new\ndef check_new():\n    assert new\n"
    )
    _commit(repo)
    out, v = _run(repo)
    assert v == {"tests/test_c.py::check_new": "fails-before"}, out.stdout
    assert name in out.stdout  # listed as differing from the base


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


def test_outside_a_git_repository_exits_2(tmp_path: Path):
    plain = tmp_path / "plain"
    plain.mkdir()
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp_path), TMPDIR=str(tmp_path))
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--base", "HEAD"],
        cwd=plain,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 2 and "not inside a git repository" in out.stderr


def test_a_path_through_a_symlink_to_the_repository(repo: Path):
    (repo / "app.py").write_text("new = False\n")
    _commit(repo)
    (repo / "app.py").write_text("new = True\n")
    (repo / "tests" / "test_b.py").write_text(
        "from app import new\ndef test_b():\n    assert new\n"
    )
    _commit(repo)
    link = repo.parent / "link"
    link.symlink_to(repo)
    out, v = _run(repo, str(link / "tests" / "test_b.py"), cwd=link)
    assert v == {"tests/test_b.py::test_b": "fails-before"}, out.stdout + out.stderr


def test_a_failed_archive_aborts(repo: Path, fb, monkeypatch: pytest.MonkeyPatch):
    (repo / "README").write_text("x")
    _commit(repo)
    monkeypatch.chdir(repo)
    with pytest.raises(Exception) as caught:
        fb._extract("0" * 40, repo.parent / "scratch" / "x")
    assert isinstance(caught.value, fb.Abort) and "git archive" in str(caught.value)


@pytest.mark.parametrize("path", ["../x", "a/../../b", "/abs", ""])
def test_unsafe_paths_are_refused(fb, path: str):
    with pytest.raises(fb.Abort, match="unsafe path"):
        fb._safe_relpath(path)


def test_a_non_regular_file_is_never_copied(fb, tmp_path: Path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(fb.Abort, match="non-regular"):
        fb._copy_entry(fifo, tmp_path / "dst", PurePosixPath("fifo"))


def test_the_repository_through_a_symlink_is_the_root(fb, tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(fb.Usage, match="repository root"):
        fb._from_repo_root(str(link), tmp_path, real)


@pytest.mark.parametrize("target", ["tests", "tests/test_a.py", ""])
def test_a_link_from_outside_into_the_repository(fb, tmp_path: Path, target: str):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_a.py").write_text("")
    outside = tmp_path / "outside"
    outside.mkdir()
    link = outside / "link"
    link.symlink_to(repo / target if target else repo)

    def resolve(test: str) -> str:
        try:
            return fb._from_repo_root(test, outside, repo)
        except fb.Usage as e:
            return f"Usage: {e}"

    if target:
        assert resolve(f"{link}::test_x") == f"{target}::test_x"
    else:
        assert resolve(str(link)).endswith(
            "is the repository root; name test files or directories"
        )
    assert resolve(str(tmp_path)).endswith("is outside the repository")


def test_a_test_file_that_is_a_link_keeps_its_name(fb, tmp_path: Path):
    # Reached through a symlinked directory, a test file that is itself a link is named as given.
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_a.py").write_text("")
    (repo / "tests" / "test_alias.py").symlink_to("test_a.py")
    via = tmp_path / "via"
    via.symlink_to(repo)
    assert fb._from_repo_root("tests/test_alias.py", via, repo) == "tests/test_alias.py"
