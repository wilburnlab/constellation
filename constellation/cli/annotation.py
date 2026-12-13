"""``constellation annotation`` — the annotation cache.

::

    constellation annotation list [--name NAME] [--json] [--cache-dir DIR]
    constellation annotation migrate-homology --from KEY [--report PATH] [--cache-dir DIR]

lists every store of the cache (one per annotator identity): its key, the
annotator and adapter version its ``identity.json`` names, whether this
code can read it (``annotation.registry``), its batches, and the count of
each state per feature set. A store is published by its key with
``transcriptome annotate --use NAME=KEY``. Nothing here constructs an
annotator or runs a tool.

``migrate-homology`` copies a homology store made before the split by
target (adapter 1, one store over every target) into one store per target
(``annotation.migrate``); the source is never written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["build_parser"]


def build_parser(subs: argparse._SubParsersAction) -> None:
    p = subs.add_parser(
        "annotation",
        help="The annotation cache: list its stores, migrate old ones",
        description=(
            "The annotation engine's cache, one store per annotator identity, "
            "under $CONSTELLATION_ANNOTATION_CACHE (default ~/.constellation/annotation)."
        ),
    )
    asubs = p.add_subparsers(dest="annotation_cmd", required=True)
    ls = asubs.add_parser(
        "list", help="List the stores, with their identities and counts"
    )
    ls.add_argument("--name", default=None, help="only this annotator's stores")
    ls.add_argument(
        "--cache-dir",
        default=None,
        help="the cache (default $CONSTELLATION_ANNOTATION_CACHE or ~/.constellation/annotation)",
    )
    ls.add_argument(
        "--json", action="store_true", help="print JSON, one object per store"
    )
    ls.set_defaults(func=_cmd_list)

    mg = asubs.add_parser(
        "migrate-homology",
        help="Copy a homology store of before the split by target into one store per target",
    )
    mg.add_argument("--from", dest="source", required=True, help="the old store's key")
    mg.add_argument(
        "--report",
        default=None,
        help="write the migration's report (counts, every conflict) as JSON here",
    )
    mg.add_argument(
        "--chunk-proteins",
        type=int,
        default=20_000,
        help="proteins per committed batch (default 20000)",
    )
    mg.add_argument(
        "--cache-dir",
        default=None,
        help="the cache (default $CONSTELLATION_ANNOTATION_CACHE or ~/.constellation/annotation)",
    )
    mg.set_defaults(func=_cmd_migrate_homology)


def _cmd_migrate_homology(args: argparse.Namespace) -> int:
    from constellation.annotation.migrate import (
        MigrationError,
        check_report_path,
        migrate_homology,
        write_report,
    )
    from constellation.annotation.store import CacheError, default_cache_root
    from constellation.thirdparty.registry import ToolNotFoundError

    root = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_root()
    try:
        if args.report:
            check_report_path(args.report, root)  # before anything is migrated
        report = migrate_homology(
            root,
            args.source,
            chunk_proteins=args.chunk_proteins,
            say=lambda m: print(m, file=sys.stderr),
        )
    except (CacheError, MigrationError, ToolNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.report:
        try:
            write_report(report, args.report, cache_root=root)
        except MigrationError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    for t in report.targets:
        print(
            f"{t.feature_set} -> {t.destination}: {t.source_terminal:,} source pairs, "
            f"{t.committed:,} committed, {t.present:,} already present, "
            f"{t.conflicts:,} conflicts"
            + ("" if t.source_equivalent else "  (NOT every source pair is in the destination)")
        )
    if not report.ok:
        print(
            f"error: {len(report.conflicts)} conflict(s); none applied"
            + (f" (see {args.report})" if args.report else "; rerun with --report PATH"),
            file=sys.stderr,
        )
        return 1
    print(f"the source store {args.source} is unchanged")
    return 0


def _readable(identity: dict | None) -> tuple[bool, str | None]:
    from constellation.annotation.registry import UnknownIdentity, declared_feature_sets

    if identity is None:
        return False, None
    try:
        declared_feature_sets(identity)
    except UnknownIdentity as exc:
        return False, str(exc)
    return True, None


def _cmd_list(args: argparse.Namespace) -> int:
    from constellation.annotation.store import default_cache_root, list_stores

    root = Path(args.cache_dir).expanduser() if args.cache_dir else default_cache_root()
    stores = [s for s in list_stores(root) if args.name is None or s.name == args.name]
    if args.json:
        for s in stores:
            readable, why = _readable(s.identity)
            print(
                json.dumps(
                    {
                        "key": s.key,
                        "directory": str(s.directory),
                        "name": s.name,
                        "identity": s.identity,
                        "readable": readable,
                        "unreadable_because": why or s.problem,
                        "batches": s.batches,
                        "states": s.states,
                    },
                    sort_keys=True,
                )
            )
        return 0
    if not stores:
        print(f"no annotation stores under {root}", file=sys.stderr)
        return 0
    print(f"annotation stores under {root}")
    for s in stores:
        if s.identity is None:
            print(f"\n{s.key}  (not a store: {s.problem})")
            continue
        readable, why = _readable(s.identity)
        version = s.identity.get("adapter_version")
        note = "" if readable else f"  (not readable here: {why})"
        print(f"\n{s.key}  {s.name} v{version}, {s.batches} batches{note}")
        for detail in _identity_lines(s.identity):
            print(f"    {detail}")
        for fs, counts in (s.states or {}).items():
            print(f"  {fs}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
    return 0


def _identity_lines(identity: dict) -> list[str]:
    """What tells two stores of one annotator apart, one line each."""
    out = []
    for k, v in sorted(identity.items()):
        if k in ("name", "adapter_version"):
            continue
        text = json.dumps(v, sort_keys=True)
        out.append(f"{k}: {text if len(text) <= 160 else text[:157] + '...'}")
    return out
