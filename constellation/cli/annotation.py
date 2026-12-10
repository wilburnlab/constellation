"""``constellation annotation`` — the annotation cache.

::

    constellation annotation list [--name NAME] [--json] [--cache-dir DIR]

lists every store of the cache (one per annotator identity): its key, the
annotator and adapter version its ``identity.json`` names, whether this
code can read it (``annotation.registry``), its batches, and the count of
each state per feature set. A store is published by its key with
``transcriptome annotate --use NAME=KEY``. Nothing here constructs an
annotator or runs a tool.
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
        help="The annotation cache: list its stores",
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
