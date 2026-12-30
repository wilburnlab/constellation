#!/usr/bin/env python3
"""Mutation check of ``fails_before.py`` (coding rule R13): every guard has a test that only it fails.

Each mutation removes one guard or fix from a copy of ``scripts/review/fails_before.py`` and runs
``tests/test_review_fails_before.py`` against the copy. A mutation the tests do not catch is a guard
with no test of its own. Run it after changing either file, and add a mutation for every new guard:

    python scripts/review/mutate_fails_before.py            # all mutations, 4 at a time
    python scripts/review/mutate_fails_before.py -j 8 crash_exits_1 where_off

Exit status: 0 when every mutation is caught; 1 when one is not; 2 when a mutation no longer applies
(its text is not found exactly once: update it with the script). Scratch goes under ``$TMPDIR`` and is
removed. Standard library only. (From the final checks of PR #142, findings fc142.F3 and fc142b.G1.)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "review" / "fails_before.py"
TESTS = ROOT / "tests" / "test_review_fails_before.py"

# name -> [(text in fails_before.py, replacement)], each text found exactly once.
MUTATIONS: dict[str, list[tuple[str, str]]] = {
    # verdicts
    "setup_error_is_evidence": [
        ('return "error-before", f"setup:', 'return "fails-before", f"setup:')
    ],
    "teardown_ignored": [
        ('if teardown and teardown["outcome"] == "failed":', "if False:")
    ],
    "any_attributeerror_missing_api": [
        ('return msg.startswith(("module ", "type object "))', "return True")
    ],
    "collect_skip_not_skipped": [
        (
            'if c["outcome"] == "skipped":\n            return "skipped-before"',
            'if False:\n            return "skipped-before"',
        )
    ],
    "now_collect_rows_dropped": [
        ('for cid, c in now["collect"].items():', "for cid, c in {}.items():")
    ],
    "where_off": [
        (
            "    # The last traceback line inside the test's own file: the assertion that failed.\n",
            "    return None\n",
        )
    ],
    "where_off_by_one": [
        ('return f"{rel}:{entry.lineno + 1}"', 'return f"{rel}:{entry.lineno}"')
    ],
    "where_first_not_last": [
        (
            "for entry in reversed(call.excinfo.traceback):",
            "for entry in call.excinfo.traceback:",
        )
    ],
    # pytest runs that cannot give evidence
    "exitstatus_guard_off": [
        (
            'allowed = (0, 1) if label == "now" else (0, 1, 5)',
            "allowed = range(-999, 999)",
        )
    ],
    "no_report_returns_empty": [
        (
            'raise Abort(\n            f"pytest wrote no report',
            'return {"tests": {}, "collect": {}, "selected": [], "exitstatus": 0, "output": ""}\n'
            '        raise Abort(\n            f"pytest wrote no report',
        )
    ],
    "credential_scrub_off": [("if not _CREDENTIAL.search(k)", "if True")],
    # the harness and the snapshots
    "harness_root_files_not_held": [("for name in HARNESS_FILES:", "for name in ():")],
    "new_config_names_not_held": [
        ('    "pytest.toml",\n    ".pytest.toml",\n', ""),
        ('    ".pytest.ini",\n', ""),
    ],
    "filtererror_uncaught": [
        ("except tarfile.FilterError as e:", "except ZeroDivisionError as e:")
    ],
    "parent_link_written_through": [
        (
            '    _remove(before / "tests")\n    if (now / "tests").exists():\n'
            '        (before / "tests").mkdir()',
            '    if (now / "tests").exists():\n        (before / "tests").mkdir(exist_ok=True)',
        ),
        (
            "        if cur.is_symlink():\n            raise Abort",
            "        if False:\n            raise Abort",
        ),
        ("    _remove(dest)\n    st = os.lstat(src)", "    st = os.lstat(src)"),
        (
            "flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW",
            "flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC",
        ),
    ],
    "no_signal_handlers": [("for s in (signal.SIGTERM, signal.SIGHUP)", "for s in ()")],
    # exit statuses and usage errors
    "crash_exits_1": [
        (
            '"fails_before: failed unexpectedly; no evidence gathered", file=sys.stderr\n'
            "        )\n        return 3",
            '"fails_before: failed unexpectedly; no evidence gathered", file=sys.stderr\n'
            "        )\n        return 1",
        )
    ],
    "usage_exits_3": [
        (
            '        print(f"fails_before: {e}", file=sys.stderr)\n        return 2',
            '        print(f"fails_before: {e}", file=sys.stderr)\n        return 3',
        )
    ],
    "ancestry_off": [
        (
            "if ancestor.returncode != 0 and not args.allow_unrelated_base:",
            "if False:",
        )
    ],
    "missing_path_is_abort": [
        (
            'raise Usage(f"{path} does not exist in the change")',
            'raise Abort(f"{path} does not exist in the change")',
        )
    ],
    "bad_ref_is_abort": [
        (
            'raise Usage(f"{ref!r} is not a commit")',
            'raise Abort(f"{ref!r} is not a commit")',
        )
    ],
    "no_tests_is_abort": [
        (
            'raise Usage("no test file added or modified by the change")',
            'raise Abort("no test file added or modified by the change")',
        )
    ],
    "outside_repo_not_refused": [
        (
            '    if rel == ".." or rel.startswith(".." + os.sep):\n        raise Usage',
            "    if False:\n        raise Usage",
        )
    ],
    "root_not_refused": [
        (
            '    if rel == ".":\n        raise Usage',
            "    if False:\n        raise Usage",
        )
    ],
    "cwd_relative_off": [
        (
            "tests = [_from_repo_root(t, cwd, repo) for t in args.tests]",
            "tests = list(args.tests)",
        )
    ],
}


def _apply(src: str, name: str) -> str:
    for old, new in MUTATIONS[name]:
        if src.count(old) != 1:
            raise LookupError(
                f"{name}: text found {src.count(old)} times: {old[:60]!r}"
            )
        src = src.replace(old, new)
    return src


def _run(name: str, src: str, scratch: Path) -> tuple[str, bool, str]:
    d = scratch / name
    (d / "scripts" / "review").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "scripts" / "review" / "fails_before.py").write_text(src)
    shutil.copy(TESTS, d / "tests")
    env = dict(os.environ, TMPDIR=str(d))
    p = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "-q",
            f"--basetemp={d / 'pt'}",
            "tests/test_review_fails_before.py",
        ],
        cwd=d,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    failed = [
        line.split()[1].split("::")[-1]
        for line in p.stdout.splitlines()
        if line.startswith("FAILED")
    ]
    return name, p.returncode == 1 and bool(failed), ", ".join(failed[:3])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="mutations to run (default: all)")
    ap.add_argument("-j", "--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    unknown = set(args.names) - set(MUTATIONS)
    if unknown:
        print(f"unknown mutations: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    names = args.names or list(MUTATIONS)
    original = SCRIPT.read_text()
    try:
        mutants = {name: _apply(original, name) for name in names}
    except LookupError as e:
        print(f"mutate_fails_before: {e}", file=sys.stderr)
        return 2
    scratch = Path(
        tempfile.mkdtemp(prefix="mutate-fails-before-", dir=os.environ.get("TMPDIR"))
    )
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            results = list(pool.map(lambda n: _run(n, mutants[n], scratch), names))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    missed = 0
    for name, caught, failed in results:
        missed += not caught
        print(f"{'caught' if caught else 'NOT CAUGHT':10s} {name:32s} {failed}")
    print(f"\n{len(results) - missed} of {len(results)} mutations caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
