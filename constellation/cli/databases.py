"""``constellation databases`` — the databases annotators search.

::

    constellation databases fetch swissprot      the current release, unless installed
    constellation databases list                 every install, with its derived indexes
    constellation databases where swissprot      the data file of the latest (or --release)
    constellation databases remove swissprot --release 2026_05 [-y]

The cache and its rules are ``annotation.databases``'s.
"""

from __future__ import annotations

import argparse
import sys

__all__ = ["build_parser"]


def build_parser(subs: argparse._SubParsersAction) -> None:
    from constellation.annotation.databases import DATABASES

    names = sorted(DATABASES)
    p = subs.add_parser(
        "databases",
        help="Fetch and list the databases annotators search (SwissProt)",
        description=(
            "Databases the annotation engine searches, cached per release under "
            "$CONSTELLATION_DATABASES_HOME (default ~/.constellation/databases)."
        ),
    )
    dsubs = p.add_subparsers(dest="databases_cmd", required=True)

    f = dsubs.add_parser(
        "fetch", help="Fetch a database's current release unless it is installed"
    )
    f.add_argument("name", choices=names)
    f.add_argument(
        "--release",
        default=None,
        help="refuse unless this is the release served now (or installed)",
    )
    f.add_argument(
        "--timeout", type=int, default=600, help="HTTP timeout in seconds (default 600)"
    )
    f.set_defaults(func=_cmd_fetch)

    ls = dsubs.add_parser(
        "list", help="List installed databases and their derived indexes"
    )
    ls.add_argument("name", nargs="?", choices=names)
    ls.set_defaults(func=_cmd_list)

    w = dsubs.add_parser("where", help="Print the data file of an installed database")
    w.add_argument("name", choices=names)
    w.add_argument("--release", default=None)
    w.set_defaults(func=_cmd_where)

    ix = dsubs.add_parser(
        "index",
        help="Build a database's search index for an annotator now, not at its first search",
    )
    ix.add_argument("name", choices=names)
    ix.add_argument("--release", default=None)
    ix.add_argument(
        "--tool", choices=("mmseqs2",), default="mmseqs2", help="(default mmseqs2)"
    )
    ix.add_argument(
        "--sensitivity",
        type=float,
        default=7.5,
        help="the search sensitivity it is for (mmseqs -s; default 7.5, homology's)",
    )
    ix.add_argument(
        "--no-kmer-index",
        action="store_true",
        help="the mmseqs database only, no precomputed k-mer index",
    )
    ix.add_argument("--threads", type=int, default=4)
    ix.set_defaults(func=_cmd_index)

    r = dsubs.add_parser(
        "remove", help="Remove one installed release and its derived indexes"
    )
    r.add_argument("name", choices=names)
    r.add_argument("--release", required=True)
    r.add_argument(
        "-y", "--yes", action="store_true", help="do not ask for confirmation"
    )
    r.set_defaults(func=_cmd_remove)


def _say(msg: str) -> None:
    print(msg, file=sys.stderr)


def _cmd_fetch(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import DatabaseError, fetch

    try:
        db = fetch(args.name, release=args.release, timeout=args.timeout, say=_say)
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    print(f"{db.name} {db.release}: {db.sequences} sequences, sha256 {db.sha256}")
    print(db.data_path)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import databases_root, installed

    found = installed(args.name)
    if not found:
        print(f"no databases installed under {databases_root()}")
        return 0
    for db in found:
        tag = " (legacy reference install, read only)" if db.legacy else ""
        n = f"{db.sequences} sequences, " if db.sequences is not None else ""
        print(
            f"{db.name} {db.release}{tag}: {n}sha256 {db.sha256[:16]}…  {db.data_path}"
        )
        derived = db.derived_dir("x", "x", {}).parent
        for d in sorted(derived.iterdir()) if derived.is_dir() else []:
            if d.is_dir() and not d.name.startswith("."):
                print(f"    derived: {d.name}")
    return 0


def _cmd_where(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import DatabaseError, open_database

    try:
        print(open_database(args.name, args.release).data_path)
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import DatabaseError, open_database
    from constellation.annotation.homology import Homology, database_target
    from constellation.thirdparty.mmseqs2_run import MmseqsRunError
    from constellation.thirdparty.registry import ToolNotFoundError

    try:
        target = database_target(open_database(args.name, args.release))
        homology = Homology(
            targets=[target],
            sensitivity=args.sensitivity,
            threads=args.threads,
            index=not args.no_kmer_index,
        )
        path = homology.index(target)
    except (DatabaseError, MmseqsRunError, ToolNotFoundError) as exc:
        _say(f"error: {exc}")
        return 2
    print(path.parent)
    return 0


def _cmd_remove(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import (
        DatabaseError,
        removal_target,
        remove,
    )

    try:
        target = removal_target(args.name, args.release)
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    if not args.yes:
        reply = input(f"remove {target} and its derived indexes? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            _say("not removed")
            return 1
    try:
        print(f"removed {remove(args.name, args.release)}")
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    return 0
