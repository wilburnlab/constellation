"""``constellation databases`` — the databases annotators search.

::

    constellation databases fetch swissprot      the current release, unless installed
                                                 (swissprot, pfam or eggnog)
    constellation databases list [--verify]      every install, with its derived indexes
                                                 (--verify: re-hash every file, and say
                                                 what its download was checked against)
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
        help="Fetch and list the databases annotators search (SwissProt, Pfam, eggNOG)",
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
    ls.add_argument(
        "--verify",
        action="store_true",
        help="re-hash every data file against the checksum recorded when it was fetched",
    )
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
        "--tool",
        choices=("mmseqs2", "pyhmmer"),
        default=None,
        help="mmseqs2 (a protein database, for homology) or pyhmmer (pfam's pressed "
        "models); default: the database's own",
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
    except OSError as exc:  # the network: refused, dropped, cut short
        _say(f"error: {args.name}: the download failed ({exc}); nothing was installed")
        return 1
    n = f"{db.sequences} sequences, " if db.sequences is not None else ""
    files = f"{len(db.files)} files, " if db.files else ""
    print(f"{db.name} {db.release}: {n}{files}sha256 {db.sha256}")
    print(db.data_path if not db.files else db.dir / "data")
    return 0


def _size(nbytes: int | None) -> str:
    if nbytes is None:
        return ""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1000 or unit == "TB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1000
    return ""


def _cmd_list(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import (
        DatabaseError,
        databases_root,
        installed,
        verify,
    )

    damaged: list[str] = []
    try:
        found = installed(args.name, faults=damaged)
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    status = 0
    for fault in damaged:  # each damaged install on its own; the rest listed
        print(f"DAMAGED {fault}")
        status = 1
    if not found:
        if not damaged:
            print(f"no databases installed under {databases_root()}")
        return status
    for db in found:
        tag = " (legacy reference install, read only)" if db.legacy else ""
        n = f"{db.sequences} sequences, " if db.sequences is not None else ""
        files = f"{len(db.files)} files, " if db.files else ""
        size = _size(db.total_bytes)
        size = f"{size}, " if size else ""
        where = db.dir / "data" if db.files else db.data_path
        print(
            f"{db.name} {db.release}{tag}: {n}{files}{size}sha256 {db.sha256[:16]}…  {where}"
        )
        if args.verify:
            faults = verify(db)
            for fault in faults:
                print(f"    FAULT {fault}")
                status = 1
            if not faults:
                print(
                    "    local integrity: every file matches the sha256 recorded "
                    "when it was fetched"
                )
            # Where the download was checked against, which the local
            # checksums cannot say (review of PR3a, 2026-12-12).
            check = db.meta.get("archive_check")
            if check:
                print(f"    origin: {check}")
            elif db.meta.get("archives"):
                print("    origin: the archives were not checked against pinned checksums")
        derived = db.derived_dir("x", "x", {}).parent
        for d in sorted(derived.iterdir()) if derived.is_dir() else []:
            if d.is_dir() and not d.name.startswith("."):
                print(f"    derived: {d.name}")
    return status


def _cmd_where(args: argparse.Namespace) -> int:
    from constellation.annotation.databases import DatabaseError, open_database

    try:
        print(open_database(args.name, args.release).data_path)
    except DatabaseError as exc:
        _say(f"error: {exc}")
        return 2
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from constellation.annotation.base import AnnotatorUnavailable
    from constellation.annotation.databases import DatabaseError, open_database
    from constellation.annotation.homology import Homology, database_target
    from constellation.thirdparty.mmseqs2_run import MmseqsRunError
    from constellation.thirdparty.registry import ToolNotFoundError

    from constellation.annotation.databases import DATABASES

    # What each database is indexed with is declared on its spec, and
    # refused here before anything is opened (review of PR3a, 2026-12-12:
    # eggnog's eggnog.db was handed to mmseqs as a protein FASTA).
    indexers = DATABASES[args.name].indexers
    if not indexers:
        _say(f"error: {args.name} is used as it is installed; it has no index to build")
        return 2
    tool = args.tool or indexers[0]
    if tool not in indexers:
        _say(f"error: {args.name} is not indexed by {tool} (only {', '.join(indexers)})")
        return 2
    if tool == "pyhmmer":
        from constellation.annotation.pfam import Pfam

        try:
            path = Pfam(database=open_database(args.name, args.release)).pressed()
        except (DatabaseError, AnnotatorUnavailable, ValueError) as exc:
            _say(f"error: {exc}")
            return 2
        print(path.parent)
        return 0
    try:
        target = database_target(open_database(args.name, args.release))
        homology = Homology(
            target=target,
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
