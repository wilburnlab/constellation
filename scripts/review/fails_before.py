#!/usr/bin/env python3
"""Prove by machine that new tests fail on the code before a change (rule R13).

The test files a change adds or modifies are copied onto the parent commit, in a scratch git worktree,
and run there and on the current tree. Each test is classified:

    fails-before   it passes now and fails on the parent with an assertion or a missing raise: the
                   evidence a fix needs
    missing-api    it fails on the parent only because a name, module or keyword does not exist yet;
                   it shows the API is new, not that the behaviour was wrong
    passes-before  it passes on the parent too: it does not test the fix (fine for a regression guard,
                   but never evidence for one)
    skipped-before it is skipped on the parent (an importorskip of a new module, say): not evidence
    fails-now      it fails on the current tree: fix that first
    skipped-now    it is skipped on the current tree: not run, so not evidence either

Usage (from the repository root):

    python scripts/review/fails_before.py --base main
    python scripts/review/fails_before.py --base 3c4eee2~1 --head 3c4eee2 tests/test_search_space_d126.py

With no test files given, every ``tests/`` file changed between ``--base`` and ``--head`` (the working
tree by default) is used: ``test_*.py`` files are run, other changed files under ``tests/`` (helpers,
fixtures) are copied beside them. The scratch worktree is made under ``$TMPDIR`` (default
``/var/tmp``) and removed afterwards unless ``--keep``. Exit status is 1 with ``--strict`` when any test
passes before, is skipped, or fails now.

Without ``--head`` the current tree is the caller's working tree (the run leaves ``__pycache__`` there).
A reviewer working in a review worktree passes ``--head`` so that the developer's checkout is never
run.

Standard library only, so it runs under any interpreter that can run pytest.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

# A failure on the parent caused only by the API not existing yet.
_MISSING_API = re.compile(
    r"\b(ImportError|ModuleNotFoundError|NameError)\b"
    r"|AttributeError: .*(has no attribute|object has no attribute)"
    r"|TypeError: .*(unexpected keyword argument|positional argument|missing \d+ required)"
)


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _changed_tests(base: str, head: str | None) -> list[str]:
    """Every file under ``tests/`` the change adds or modifies: tests, helpers and fixtures alike.
    Against the working tree, untracked (not ignored) files count too."""
    spec = [base] if head is None else [base, head]
    out = _git("diff", "--name-only", "--diff-filter=AM", *spec, "--", "tests").split()
    if head is None:
        out += _git("ls-files", "--others", "--exclude-standard", "--", "tests").split()
    return sorted(set(out))


def _read_at(path: str, head: str | None) -> bytes:
    if head is None:
        return Path(path).read_bytes()
    return subprocess.run(
        ["git", "show", f"{head}:{path}"], check=True, capture_output=True
    ).stdout


def _run_pytest(
    root: Path, tests: list[str], junit: Path, python: str, extra: list[str]
) -> None:
    env = dict(os.environ, PYTHONPATH=str(root))
    cmd = [
        python,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        "-q",
        f"--junitxml={junit}",
        *extra,
        *tests,
    ]
    subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)


def _outcomes(junit: Path) -> dict[str, tuple[str, str]]:
    """``{test id: (passed|failed|skipped, message)}``; a collection error is keyed by its file."""
    if not junit.exists():
        return {}
    result: dict[str, tuple[str, str]] = {}
    for case in ET.parse(junit).getroot().iter("testcase"):
        cls, name = case.get("classname", ""), case.get("name", "")
        tid = f"{cls}::{name}" if name else cls
        status, message = "passed", ""
        for tag in ("failure", "error"):
            el = case.find(tag)
            if el is not None:
                status = "failed"
                message = f"{el.get('message', '')}\n{el.text or ''}"
        if case.find("skipped") is not None:
            status = "skipped"
        result[tid] = (status, message)
    return result


def _first_line(message: str) -> str:
    for line in message.splitlines():
        line = line.strip()
        if line:
            return line[:140]
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "tests",
        nargs="*",
        help="test files (default: tests/ files changed since --base)",
    )
    ap.add_argument(
        "--base", required=True, help="the parent: a commit, branch or merge base"
    )
    ap.add_argument("--head", help="the change's commit (default: the working tree)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument(
        "--pytest-arg", action="append", default=[], help="extra pytest argument"
    )
    ap.add_argument("--keep", action="store_true", help="keep the scratch worktree")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 on any verdict but fails-before and missing-api",
    )
    args = ap.parse_args(argv)

    repo = Path(_git("rev-parse", "--show-toplevel").strip())
    os.chdir(repo)
    base = _git("rev-parse", "--verify", f"{args.base}^{{commit}}").strip()
    changed_files = _changed_tests(base, args.head)
    runnable = args.tests or [
        p
        for p in changed_files
        if Path(p).name.startswith("test_") and p.endswith(".py")
    ]
    changed = sorted(set(runnable) | set(changed_files))
    if not runnable:
        print("no test files changed between base and head", file=sys.stderr)
        return 2

    scratch = Path(
        tempfile.mkdtemp(
            prefix="fails-before-", dir=os.environ.get("TMPDIR", "/var/tmp")
        )
    )
    trees = {"before": scratch / "before"}
    _git("worktree", "add", "--detach", str(trees["before"]), base)
    if args.head is not None:
        trees["now"] = scratch / "now"
        _git("worktree", "add", "--detach", str(trees["now"]), args.head)
    else:
        trees["now"] = repo
    try:
        for path in changed:  # the change's tests and their helpers, onto the parent
            dest = trees["before"] / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(_read_at(path, args.head))
        results = {}
        for label, root in trees.items():
            junit = scratch / f"{label}.xml"
            _run_pytest(root, runnable, junit, args.python, args.pytest_arg)
            results[label] = _outcomes(junit)
    finally:
        for label, root in trees.items():
            if root != repo and not args.keep:
                _git("worktree", "remove", "--force", str(root))
        if not args.keep:
            shutil.rmtree(scratch, ignore_errors=True)
        else:
            print(f"kept {scratch}", file=sys.stderr)

    # A file pytest could not collect is one entry with an empty class and the module as its name.
    collect_errors = {
        label: {
            tid[2:]: results[label].pop(tid)[1]
            for tid in [k for k in results[label] if k.startswith("::")]
        }
        for label in ("before", "now")
    }
    rows: list[tuple[str, str, str]] = []
    for tid in sorted(set(results["now"]) | set(results["before"])):
        now, _ = results["now"].get(tid, ("absent", ""))
        before, message = results["before"].get(tid, ("absent", ""))
        if now == "skipped":
            verdict = "skipped-now"
            message = results["now"][tid][1]
        elif now != "passed":
            verdict = "fails-now"
            message = results["now"].get(tid, ("", ""))[1]
        elif before == "passed":
            verdict = "passes-before"
        elif before == "skipped":
            verdict = "skipped-before"
        elif before == "absent":
            # The parent could not collect the file: its collection error stands for all its tests.
            module = tid.split("::")[0]
            message = next(
                (
                    m
                    for k, m in collect_errors["before"].items()
                    if module.startswith(k)
                ),
                "not collected",
            )
            verdict = "missing-api"
        elif _MISSING_API.search(message):
            verdict = "missing-api"
        else:
            verdict = "fails-before"
        rows.append((verdict, tid, _first_line(message)))

    for module, message in collect_errors["now"].items():
        if not any(tid.startswith(module) for _, tid, _ in rows):
            rows.append(
                ("fails-now", module, _first_line(message))
            )  # not even collected now
    counts: dict[str, int] = {}
    for verdict, tid, why in rows:
        counts[verdict] = counts.get(verdict, 0) + 1
        print(
            f"{verdict:14s} {tid}"
            + (f"\n{'':14s}   {why}" if why and verdict != "passes-before" else "")
        )
    print(
        "\n"
        + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        + f"  (base {base[:10]})"
    )
    weak = ("passes-before", "skipped-before", "fails-now", "skipped-now")
    if args.strict and any(counts.get(k) for k in weak):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
