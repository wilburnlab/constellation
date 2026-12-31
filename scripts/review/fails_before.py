#!/usr/bin/env python3
"""Prove by machine that new tests fail on the code before a change (coding rule R13).

The change's test files are run twice: on the change itself, and on the parent's code. Both trees are
snapshots extracted from git into a private scratch directory, so the caller's checkout is never run,
written or registered against (no git worktrees are made). The test harness is held fixed at the
change: the whole ``tests/`` tree and the root pytest configuration (``conftest.py``, ``pytest.toml``,
``.pytest.toml``, ``pytest.ini``, ``.pytest.ini``, ``pyproject.toml``, ``setup.cfg``, ``tox.ini``) come
from the change on both sides, so the only thing that differs is the code under test (and anything
else outside ``tests/``, such as data files the tests read).

Each selected test gets one verdict:

    fails-before      passes now; on the parent its test body fails with an assertion (or pytest's
                      ``Failed``, e.g. DID NOT RAISE): the evidence a fix needs
    missing-api       passes now; on the parent it fails only because a module, name, attribute of a
                      module or keyword does not exist yet; the API is new, not the behaviour wrong
    error-before      passes now; on the parent it errors some other way (a fixture, a teardown, an
                      unexpected exception, a module that could not be collected): read it, it is not
                      evidence by itself
    passes-before     passes on the parent too: not evidence for a fix (fine for a regression guard)
    skipped-before    skipped or xfailed on the parent: not evidence
    not-run-before    the parent collected its module but not this test (e.g. a different
                      parametrization): not evidence
    fails-now         fails or errors on the change: fix that first
    skipped-now       skipped or xfailed on the change: not run, so not evidence

A fails-before line also gives where the parent failed (``at tests/test_x.py:42``, the last line of the
test file in the traceback). Check that it is the assertion that names the fix, not one a changed
output format or an unrelated helper tripped.

Usage, from anywhere inside the repository (test paths are relative to the current directory):

    python scripts/review/fails_before.py --base main --head HEAD
    python scripts/review/fails_before.py --base 3c4eee2~1 --head 3c4eee2 tests/test_search_space_d126.py
    python scripts/review/fails_before.py --base HEAD        # the working tree's uncommitted tests

Without test arguments, every ``tests/**/test_*.py`` the change adds or modifies is run; removed tests
are listed. Without ``--head`` the change is the working tree: tracked modifications and untracked
(not ignored) files are copied into the snapshot, never run in place. ``--base`` must be an ancestor
of the change (``--allow-unrelated-base`` to override). Scratch goes under ``$TMPDIR`` (default
``/var/tmp``) and is removed afterwards unless ``--keep``.

Exit status: 0 on success; 1 with ``--strict`` unless at least one test is fails-before and every
other test is fails-before or missing-api; 2 on a usage error (a bad ref, an unrelated base, a test
path that is not in the change, no test to run); 3 when no evidence could be gathered: pytest failed
on either side (usage error, internal error, interruption, nothing collected), a commit holds a
symlink that leaves the repository, or the script itself failed.

Environment variables whose names look like credentials (TOKEN, SECRET, PASSWORD, CREDENTIAL,
API_KEY, ACCESS_KEY) are removed from the tests' environment. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import traceback
from pathlib import Path, PurePosixPath

# Every file pytest reads its root configuration from (pytest 9: the first four take precedence).
HARNESS_FILES = (
    "conftest.py",
    "pytest.toml",
    ".pytest.toml",
    "pytest.ini",
    ".pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "tox.ini",
)
EVIDENCE = "fails-before"
ACCEPTED_WITH_EVIDENCE = {"fails-before", "missing-api"}
_CREDENTIAL = re.compile(r"TOKEN|SECRET|PASSWORD|CREDENTIAL|API_KEY|ACCESS_KEY", re.I)
_MISSING_TYPEERROR = re.compile(
    r"unexpected keyword argument|positional argument|missing \d+ required"
)

# A pytest plugin, loaded into both runs, that records every phase of every test and every collector
# that did not pass, with the exception's type (never text found in a traceback or an assertion message).
_PLUGIN = r"""
import json, os
import pytest

_REC = {"tests": {}, "collect": {}, "selected": [], "exitstatus": None}

def _exc(call):
    if call is None or call.excinfo is None:
        return None, ""
    return call.excinfo.type.__name__, str(call.excinfo.value)[:400]

def _where(item, call):
    # The last traceback line inside the test's own file: the assertion that failed.
    if call is None or call.excinfo is None:
        return None
    for entry in reversed(call.excinfo.traceback):
        if str(entry.path) == str(item.path):
            rel = os.path.relpath(str(item.path), str(item.config.rootpath))
            return f"{rel}:{entry.lineno + 1}"
    return None

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    exc, msg = _exc(call)
    _REC["tests"].setdefault(rep.nodeid, {})[rep.when] = {
        "outcome": rep.outcome, "exc": exc, "msg": msg, "xfail": hasattr(rep, "wasxfail"),
        "where": _where(item, call),
    }

@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    rep = outcome.get_result()
    if rep.outcome != "passed":
        exc, msg = _exc(getattr(rep, "call", None))
        text = str(rep.longrepr)
        if exc == "CollectError":  # pytest wraps an import failure; recover the real type
            import re
            head = re.match(r"(\w+) while importing test module", text)
            last = re.findall(r"^E\s+(\w+): (.*)$", text, re.M)
            if head:
                exc = head.group(1)
            elif last:
                exc = last[-1][0]
            msg = last[-1][1] if last else text[-400:]
        _REC["collect"][rep.nodeid] = {
            "outcome": rep.outcome, "exc": exc, "msg": msg or text[-400:],
        }

def pytest_collection_finish(session):
    _REC["selected"] = [item.nodeid for item in session.items]

def pytest_sessionfinish(session, exitstatus):
    _REC["exitstatus"] = int(exitstatus)
    with open(os.environ["FAILS_BEFORE_REPORT"], "w") as f:
        json.dump(_REC, f)
"""


class Abort(Exception):
    """A run that cannot give evidence; exit status 3."""


class Usage(Exception):
    """A usage error; exit status 2."""


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], check=True, capture_output=True)
    return out.stdout.decode()


def _commit(ref: str) -> str:
    try:
        return _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").strip()
    except subprocess.CalledProcessError:
        raise Usage(f"{ref!r} is not a commit") from None


def _safe_relpath(path: str) -> PurePosixPath:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise Abort(f"refusing an unsafe path: {path!r}")
    return p


def _extract(commit: str, dest: Path) -> None:
    """The commit's tree, extracted without following or creating links outside ``dest``."""
    dest.mkdir(parents=True)
    proc = subprocess.Popen(
        ["git", "archive", "--format=tar", commit],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            tar.extractall(dest, filter="data")
    except tarfile.ReadError as e:  # git archive wrote nothing, or stopped part way
        proc.kill()
        raise Abort(f"git archive {commit} failed (exit {proc.wait()}): {e}") from None
    except tarfile.FilterError as e:
        proc.kill()
        proc.wait()
        raise Abort(
            f"commit {commit[:10]} holds a path that cannot be extracted safely "
            f"(a symlink leaving the repository?): {e}"
        ) from None
    if proc.wait() != 0:
        raise Abort(f"git archive {commit} failed")


def _ensure_dir(root: Path, rel: PurePosixPath) -> Path:
    """``root/rel`` as a real directory, refusing any symlinked component."""
    cur = root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise Abort(f"refusing to write under a symlinked directory: {cur}")
        cur.mkdir(exist_ok=True)
    return cur


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _copy_entry(src: Path, root: Path, rel: PurePosixPath) -> None:
    """Copy one file or symlink to ``root/rel`` without following links at either end."""
    dest = _ensure_dir(root, rel.parent) / rel.name
    _remove(dest)
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        os.symlink(os.readlink(src), dest)
    elif stat.S_ISREG(st.st_mode):
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(dest, flags, st.st_mode & 0o777)
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out)
    else:
        raise Abort(f"refusing to copy a non-regular file: {src}")


def _copy_tree(src: Path, dst: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        here = Path(dirpath)
        rel_dir = PurePosixPath(here.relative_to(src).as_posix())
        links = [d for d in dirnames if (here / d).is_symlink()]
        for name in filenames + links:
            _copy_entry(here / name, dst, rel_dir / name)


def _working_tree_snapshot(repo: Path, dest: Path) -> None:
    """HEAD, plus the working tree's tracked modifications and untracked (not ignored) files."""
    _extract(_commit("HEAD"), dest)
    fields = _git("diff", "--name-status", "-z", "--no-renames", "HEAD").split("\0")
    for status, path in zip(fields[0::2], fields[1::2]):
        rel = _safe_relpath(path)
        if status == "D":
            _remove(dest / rel)
        else:
            _copy_entry(repo / rel, dest, rel)
    for path in _git("ls-files", "--others", "--exclude-standard", "-z").split("\0"):
        if path:
            rel = _safe_relpath(path)
            _copy_entry(repo / rel, dest, rel)


def _is_test(path: str) -> bool:
    name = PurePosixPath(path).name
    return name.startswith("test_") and name.endswith(".py")


def _changed_tests(base: str, head: str | None) -> tuple[list[str], list[str]]:
    """(test files added or modified, test files removed) under ``tests/``."""
    spec = [base] if head is None else [base, head]
    fields = _git(
        "diff", "--name-status", "-z", "--no-renames", *spec, "--", "tests"
    ).split("\0")
    pairs = list(zip(fields[0::2], fields[1::2]))
    if head is None:
        others = _git("ls-files", "--others", "--exclude-standard", "-z", "--", "tests")
        pairs += [("A", p) for p in others.split("\0") if p]
    added = sorted({p for s, p in pairs if s != "D" and _is_test(p)})
    removed = sorted({p for s, p in pairs if s == "D" and _is_test(p)} - set(added))
    return added, removed


def _hold_harness(now: Path, before: Path) -> list[str]:
    """Make the parent's test harness the change's: its ``tests/`` tree and root pytest files."""
    differs = []
    _remove(before / "tests")
    if (now / "tests").exists():
        (before / "tests").mkdir()
        _copy_tree(now / "tests", before / "tests")
    for name in HARNESS_FILES:
        a, b = now / name, before / name
        if a.exists() or b.exists():
            same = a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
            if not same:
                differs.append(name)
            _remove(b)
            if a.exists():
                _copy_entry(a, before, PurePosixPath(name))
    return differs


def _run_pytest(
    root: Path,
    tests: list[str],
    plugin_dir: Path,
    report: Path,
    python: str,
    extra: list[str],
    procs: list[subprocess.Popen],
) -> dict:
    env = {k: v for k, v in os.environ.items() if not _CREDENTIAL.search(k)}
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), str(root / "tests"), str(plugin_dir)]
    )
    env["FAILS_BEFORE_REPORT"] = str(report)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        python,
        "-m",
        "pytest",
        "-p",
        "fails_before_plugin",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "-q",
        "--continue-on-collection-errors",
        *extra,
        *tests,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    procs.append(proc)
    output = proc.communicate()[0].decode(errors="replace")
    procs.remove(proc)
    if not report.exists():
        raise Abort(
            f"pytest wrote no report on the {root.name} side (exit {proc.returncode}):\n"
            f"{output[-3000:]}"
        )
    rec = json.loads(report.read_text())
    rec["output"] = output
    return rec


def _now_verdict(phases: dict) -> str | None:
    """None when the test passed on the change, else fails-now or skipped-now."""
    if any(p["outcome"] == "failed" for p in phases.values()):
        return "fails-now"
    call = phases.get("call")
    if call is None or call["outcome"] == "skipped" or call["xfail"]:
        return "skipped-now"
    return None


def _missing_api(exc: str | None, msg: str) -> bool:
    if exc in ("ImportError", "ModuleNotFoundError", "NameError"):
        return True
    if (
        exc == "AttributeError"
    ):  # an attribute of a module or class, not of a returned value
        return msg.startswith(("module ", "type object "))
    if exc == "TypeError":
        return bool(_MISSING_TYPEERROR.search(msg))
    return False


def _owning_collector(nodeid: str, collect: dict) -> dict | None:
    module = nodeid.split("::")[0]
    for cid, c in collect.items():
        if cid in (module, "") or nodeid.startswith(cid + "::"):
            return c
        if module.startswith(cid.rstrip("/") + "/"):
            return c
    return None


def _before_verdict(nodeid: str, rec: dict) -> tuple[str, str]:
    phases = rec["tests"].get(nodeid)
    if phases is None:
        c = _owning_collector(nodeid, rec["collect"])
        if c is None:
            return "not-run-before", "the parent did not collect this test"
        if c["outcome"] == "skipped":
            return "skipped-before", c["msg"]
        if _missing_api(c["exc"], c["msg"]):
            return "missing-api", f"collection: {c['exc']}: {c['msg']}"
        return "error-before", f"collection: {c['exc']}: {c['msg']}"
    setup, call, teardown = (phases.get(k) for k in ("setup", "call", "teardown"))
    if setup and setup["outcome"] == "skipped":
        return "skipped-before", setup["msg"]
    if call and (call["outcome"] == "skipped" or call["xfail"]):
        return "skipped-before", call["msg"]
    if setup and setup["outcome"] == "failed":
        return "error-before", f"setup: {setup['exc']}: {setup['msg']}"
    if call and call["outcome"] == "failed":
        if call["exc"] in ("AssertionError", "Failed"):
            at = f" at {call['where']}" if call.get("where") else ""
            return "fails-before", f"{call['exc']}{at}: {call['msg']}"
        if _missing_api(call["exc"], call["msg"]):
            return "missing-api", f"{call['exc']}: {call['msg']}"
        return "error-before", f"{call['exc']}: {call['msg']}"
    if teardown and teardown["outcome"] == "failed":
        return "error-before", f"teardown: {teardown['exc']}: {teardown['msg']}"
    return "passes-before", ""


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:160]
    return ""


def _parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "tests",
        nargs="*",
        help="test files or node ids (default: tests/ files the change adds or modifies)",
    )
    ap.add_argument(
        "--base", required=True, help="the parent: an ancestor of the change"
    )
    ap.add_argument("--head", help="the change's commit (default: the working tree)")
    ap.add_argument(
        "--allow-unrelated-base",
        action="store_true",
        help="allow a base that is not an ancestor of the change",
    )
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument(
        "--pytest-arg", action="append", default=[], help="extra pytest argument"
    )
    ap.add_argument("--keep", action="store_true", help="keep the scratch snapshots")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 unless a test is fails-before and all are fails-before or missing-api",
    )
    return ap.parse_args(argv)


def _from_repo_root(test: str, cwd: Path, repo: Path) -> str:
    """A test path or node id given relative to ``cwd``, made relative to the repository root."""
    path, sep, rest = test.partition("::")
    real_repo = os.path.realpath(repo)

    def inside(p: str) -> str | None:
        r = os.path.relpath(p, real_repo)
        return None if r == ".." or r.startswith(".." + os.sep) else r

    # Resolve the directories (a path may reach the repository through a symlink), not the file, so
    # a test file that is itself a link keeps its own name.
    head, name = os.path.split(os.path.normpath(os.path.join(cwd, path)))
    full = (
        os.path.join(os.path.realpath(head), name) if name else os.path.realpath(head)
    )
    rel = inside(full)
    if rel is None:  # the last component may itself be a link into the repository
        rel = inside(os.path.realpath(full))
    if rel is None:
        raise Usage(f"{test} is outside the repository")
    if rel == ".":
        raise Usage(f"{test} is the repository root; name test files or directories")
    return Path(rel).as_posix() + sep + rest


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        return _main(args)
    except Usage as e:
        print(f"fails_before: {e}", file=sys.stderr)
        return 2
    except Abort as e:
        print(f"fails_before: {e}", file=sys.stderr)
        return 3
    except Exception:  # never let a crash read as exit 1, "--strict: no evidence"
        traceback.print_exc()
        print(
            "fails_before: failed unexpectedly; no evidence gathered", file=sys.stderr
        )
        return 3


def _main(args: argparse.Namespace) -> int:
    try:
        repo = Path(_git("rev-parse", "--show-toplevel").strip())
    except subprocess.CalledProcessError:
        raise Usage("not inside a git repository") from None
    cwd = Path.cwd()
    tests = [_from_repo_root(t, cwd, repo) for t in args.tests]
    os.chdir(repo)
    base = _commit(args.base)
    head = _commit(args.head) if args.head is not None else None
    tip = head or _commit("HEAD")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", base, tip])
    if ancestor.returncode != 0 and not args.allow_unrelated_base:
        raise Usage(
            f"{args.base} is not an ancestor of {args.head or 'HEAD'}; "
            "compare against the change's real parent, or pass --allow-unrelated-base"
        )

    added, removed = _changed_tests(base, head)
    selected = tests or added
    if not selected:
        for p in removed:
            print(f"removed         {p}", file=sys.stderr)
        raise Usage("no test file added or modified by the change")

    scratch = Path(
        tempfile.mkdtemp(
            prefix="fails-before-", dir=os.environ.get("TMPDIR", "/var/tmp")
        )
    )
    procs: list[subprocess.Popen] = []

    def _on_signal(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    previous = {
        s: signal.signal(s, _on_signal) for s in (signal.SIGTERM, signal.SIGHUP)
    }
    try:
        now_root, before_root = scratch / "now", scratch / "before"
        plugin_dir = scratch / "plugin"
        plugin_dir.mkdir()
        (plugin_dir / "fails_before_plugin.py").write_text(_PLUGIN)
        if head is not None:
            _extract(head, now_root)
        else:
            _working_tree_snapshot(repo, now_root)
        _extract(base, before_root)
        harness = _hold_harness(now_root, before_root)
        for t in selected:
            path = t.split("::")[0]
            _safe_relpath(path)
            if not (now_root / path).exists():
                raise Usage(f"{path} does not exist in the change")
        results = {}
        for label, root in (("now", now_root), ("before", before_root)):
            rec = _run_pytest(
                root,
                selected,
                plugin_dir,
                scratch / f"{label}.json",
                args.python,
                args.pytest_arg,
                procs,
            )
            allowed = (0, 1) if label == "now" else (0, 1, 5)
            if rec["exitstatus"] not in allowed:
                raise Abort(
                    f"pytest on the {label} side exited {rec['exitstatus']}:\n"
                    f"{rec['output'][-3000:]}"
                )
            results[label] = rec
        now = results["now"]
    finally:
        for p in list(
            procs
        ):  # interrupted while pytest ran: stop its whole process group
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        for s, h in previous.items():
            signal.signal(s, h)
        if args.keep:
            print(f"kept {scratch}", file=sys.stderr)
        else:
            shutil.rmtree(scratch, ignore_errors=True)

    rows: list[tuple[str, str, str]] = []
    for cid, c in now["collect"].items():  # modules not even collected on the change
        verdict = "skipped-now" if c["outcome"] == "skipped" else "fails-now"
        rows.append((verdict, cid, f"collection: {c['exc']}: {c['msg']}"))
    for nodeid in now["selected"]:
        phases = now["tests"].get(nodeid, {})
        verdict = _now_verdict(phases)
        if verdict is not None:
            bad = [p for p in phases.values() if p["outcome"] != "passed"]
            why = f"{bad[0]['exc']}: {bad[0]['msg']}" if bad else ""
        else:
            verdict, why = _before_verdict(nodeid, results["before"])
        rows.append((verdict, nodeid, why))

    counts: dict[str, int] = {}
    for verdict, nodeid, why in rows:
        counts[verdict] = counts.get(verdict, 0) + 1
        print(f"{verdict:15s} {nodeid}")
        if why and verdict != "passes-before":
            print(f"{'':15s}   {_first_line(why)}")
    for p in removed:
        print(f"{'removed':15s} {p}")
    summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    print(f"\n{summary}  (base {base[:10]}, change {(head or 'working tree')[:12]})")
    if harness:
        print(
            f"test harness held at the change; differs from the base in: {', '.join(harness)}"
        )
    if args.strict and (
        not counts.get(EVIDENCE) or set(counts) - ACCEPTED_WITH_EVIDENCE
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
