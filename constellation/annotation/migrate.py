"""A homology store of adapter 1 copied into adapter 2's, one per target
(PR3a, docs/plans/protein-annotation.md §3).

Before the split by target, one homology identity covered every target
searched together (SwissProt and the organism's proteome) and labelled its
hit rows ``<db>@<release>`` or the proteome's handle. Adapter 2 keys each
target by its content alone, writes the target's name in hit rows and
keeps the label as provenance. mmseqs ranks a query against one target
independently of the other queries and of the other target, so a store of
adapter 1 holds exactly the rows each adapter-2 store would; this copies
them rather than searching again.

- **What is copied** is the source's logical snapshot (``Store.snapshot``:
  each pair's chosen state, terminal over failed and then the latest, and
  each hit's rows), never its batches. A pair only ``failed`` is not
  copied; a run retries it.
- **The destination identity** is made from each target of the source's
  (``homology.identity_v2`` on ``homology.target_from_v1``), with the mmseqs
  checked against the binary here, so the store names a tool that runs.
- **Commits** are chunks of proteins, each a new batch; ``Store.commit``
  drops a pair already terminal in the destination, whatever batch holds
  it. So a rerun after a kill at any point, a compaction, or another run
  filling the destination meanwhile, commits only what is missing.
- **A pair the destination already holds** with the same state and rows
  (the database label apart) is *present*; otherwise it is a *conflict*,
  reported and never applied.
- **Checked after the last commit:** every pair terminal in the source is
  present and equal in the destination, or a conflict. Nothing is claimed
  of the rest of the destination.
- **The source is never written.**
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from constellation.annotation.base import ANNOTATOR_STATUS_TABLE, BatchResult
from constellation.annotation.schemas import HIT, RESULT_SCHEMAS, TERMINAL_STATES
from constellation.annotation.store import Store, new_batch_id

__all__ = [
    "MigrationError",
    "MigrationReport",
    "TargetMigration",
    "check_report_path",
    "migrate_homology",
    "write_report",
]

_KEY = ["content_id", "seq_digest"]
_PAIR = [*_KEY, "feature_set"]
#: Hit columns compared between source and destination (``database``, the
#: label, is what the migration changes).
_COMPARED = [c for c in RESULT_SCHEMAS["hits"].names if c not in ("database",)]


class MigrationError(RuntimeError):
    """A store that cannot be migrated here (not a homology store of
    adapter 1, or an mmseqs other than the one it names)."""


@dataclass
class TargetMigration:
    """One target of the source, copied to its own store."""

    feature_set: str
    destination: str
    label: str
    source_terminal: int = 0
    committed: int = 0
    present: int = 0
    conflicts: int = 0
    batches: list[str] = field(default_factory=list)
    #: After the last commit: every source pair is in the destination
    #: (equal, or a conflict).
    source_covered: bool = False
    #: After the last commit: every source pair is in the destination and
    #: equal to it (covered, and no conflict). Covered alone had been called
    #: equivalent (review of PR3a, 2026-12-13).
    source_equivalent: bool = False


@dataclass
class MigrationReport:
    source: str
    targets: list[TargetMigration]
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(t.source_equivalent for t in self.targets) and not self.conflicts

    def to_json(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "ok": self.ok,
            "targets": [asdict(t) for t in self.targets],
            "conflicts": self.conflicts,
        }


def _chosen_terminal(status: pa.Table, feature_set: str) -> pa.Table:
    st = status.filter(
        pc.and_(
            pc.equal(status.column("feature_set"), feature_set),
            pc.is_in(status.column("state"), pa.array(sorted(TERMINAL_STATES))),
        )
    )
    return st.select([*_PAIR, "state", "reason"])


def _hits(results: pa.Table, feature_set: str, database: str) -> pa.Table:
    t = results.filter(pc.equal(results.column("feature_set"), feature_set))
    t = t.set_column(
        t.schema.get_field_index("database"),
        "database",
        pa.array([database] * t.num_rows, pa.string()),
    )
    return t.select(RESULT_SCHEMAS["hits"].names).cast(RESULT_SCHEMAS["hits"])


def _differing_pairs(src_hits: pa.Table, dst_hits: pa.Table, pairs: pa.Table) -> pa.Table:
    """Of ``pairs`` (both sides ``hit``), those whose hit rows differ in any
    compared column, or in how many there are."""
    if not pairs.num_rows:
        return pairs.select(_KEY)
    mark = pairs.select(_KEY).append_column("_p", pa.array([True] * pairs.num_rows))
    a = src_hits.join(mark, _KEY, join_type="inner").drop_columns(["_p"]).select(_COMPARED)
    b = dst_hits.join(mark, _KEY, join_type="inner").drop_columns(["_p"]).select(_COMPARED)
    on = [*_PAIR, "rank"]
    j = a.join(b, on, join_type="full outer", left_suffix="_s", right_suffix="_d")
    bad = pa.array([False] * j.num_rows)
    for c in _COMPARED:
        if c in on:
            continue
        x, y = j.column(f"{c}_s"), j.column(f"{c}_d")
        same = pc.or_kleene(
            pc.equal(x, y), pc.and_(pc.is_null(x), pc.is_null(y))
        )
        bad = pc.or_(bad, pc.invert(pc.fill_null(same, False)))
    return j.filter(bad).select(_KEY).group_by(_KEY).aggregate([])


def _rows_by_key(hits: pa.Table, keys: pa.Table) -> dict[tuple, list[dict[str, Any]]]:
    """``hits`` of the proteins ``keys``, by ``(content_id, seq_digest)``,
    each protein's rows by rank: one join, not a filter per protein (review
    of PR3a, 2026-12-12)."""
    mark = keys.select(_KEY).append_column("_k", pa.array([True] * keys.num_rows))
    t = hits.join(mark, _KEY, join_type="inner").drop_columns(["_k"]).select(hits.column_names)
    t = t.sort_by([("content_id", "ascending"), ("seq_digest", "ascending"), ("rank", "ascending")])
    out: dict[tuple, list[dict[str, Any]]] = {}
    for r in t.to_pylist():
        out.setdefault((r["content_id"], r.pop("seq_digest")), []).append(r)
    return out


def _conflict_records(
    fs: str, bad: pa.Table, both: pa.Table, src_hits: pa.Table, dst_hits: pa.Table
) -> list[dict[str, Any]]:
    """One record per conflicting protein, in ``bad``'s order."""
    if bad.num_rows == 0:
        return []
    order = bad.select(_KEY).append_column("_ord", pa.array(range(bad.num_rows), pa.int64()))
    states = (
        order.join(both.select([*_KEY, "state", "state_d"]), _KEY, join_type="left outer")
        .sort_by("_ord")
        .to_pylist()
    )
    src, dst = _rows_by_key(src_hits, bad), _rows_by_key(dst_hits, bad)
    return [
        {
            "feature_set": fs,
            "content_id": r["content_id"],
            "seq_digest": r["seq_digest"].hex(),
            "source_state": r["state"],
            "destination_state": r["state_d"],
            "source_rows": src.get((r["content_id"], r["seq_digest"]), []),
            "destination_rows": dst.get((r["content_id"], r["seq_digest"]), []),
        }
        for r in states
    ]


def _check_mmseqs(identity: Mapping[str, Any], mmseqs: Mapping[str, Any]) -> None:
    want = identity["mmseqs2"]
    if (mmseqs.get("version"), mmseqs.get("sha256")) != (want["version"], want["sha256"]):
        raise MigrationError(
            f"the store was made by mmseqs {want['version']} (sha256 {want['sha256'][:16]}…); "
            f"the mmseqs here is {mmseqs.get('version')} (sha256 {str(mmseqs.get('sha256'))[:16]}…). "
            "A migrated store must name a tool that can still run"
        )


def migrate_homology(
    root: Path | str,
    key: str,
    *,
    chunk_proteins: int = 20_000,
    mmseqs: Mapping[str, Any] | None = None,
    say: Callable[[str], None] | None = None,
) -> MigrationReport:
    """Copy the adapter-1 homology store ``key`` under ``root`` into one
    adapter-2 store per target, under the same root; see the module."""
    from constellation.annotation.databases import DATABASES
    from constellation.annotation.homology import identity_v2, target_from_v1

    say = say or (lambda _m: None)
    if chunk_proteins < 1:
        raise ValueError("chunk_proteins must be at least 1")
    source = Store.open(root, key)
    ident = source.identity
    if ident.get("name") != "homology" or ident.get("adapter_version") != 1:
        raise MigrationError(
            f"store {key} is {ident.get('name')!r} adapter {ident.get('adapter_version')!r}, "
            "not homology adapter 1"
        )
    if mmseqs is None:
        from constellation.thirdparty.mmseqs2_run import mmseqs_identity

        mmseqs = mmseqs_identity()
    _check_mmseqs(ident, mmseqs)

    snap = source.snapshot(["hits"])
    report = MigrationReport(source=key, targets=[])
    for entry in ident["targets"]:
        target, label = target_from_v1(entry)
        fs = f"homology.{target['name']}"
        new_ident = identity_v2(
            target,
            mmseqs=ident["mmseqs2"],
            search=ident["search"],
            max_hits=ident["max_hits"],
            fmt=ident["format"],
        )
        dest = Store(root, new_ident)
        if "proteome" in entry:
            dest.record_provenance(
                {
                    "label": label,
                    "source": f"migrated from homology store {key}",
                    "licence": None,
                    "attribution": None,
                }
            )
        else:
            spec = DATABASES.get(str(entry["database"]))
            dest.record_provenance(
                {
                    "label": label,
                    "source": f"migrated from homology store {key}",
                    "licence": spec.licence if spec else None,
                    "attribution": spec.attribution if spec else None,
                }
            )
        tm = TargetMigration(feature_set=fs, destination=dest.key, label=label)
        report.targets.append(tm)

        src_status = _chosen_terminal(snap.status, fs)
        src_hits = _hits(snap.results["hits"], fs, target["name"])
        tm.source_terminal = src_status.num_rows

        def compare() -> tuple[pa.Table, list[dict[str, Any]], int]:
            """The source pairs not yet terminal in the destination, the
            conflicts, and the count present and equal."""
            dsnap = dest.snapshot(["hits"])
            dst_status = _chosen_terminal(dsnap.status, fs)
            dst_hits = dsnap.results["hits"].filter(
                pc.equal(dsnap.results["hits"].column("feature_set"), fs)
            )
            j = src_status.join(
                dst_status.rename_columns([*_PAIR, "state_d", "reason_d"]),
                _PAIR,
                join_type="left outer",
            )
            missing = j.filter(pc.is_null(j.column("state_d"))).select(
                [*_PAIR, "state", "reason"]
            )
            both = j.filter(pc.is_valid(j.column("state_d")))
            state_differs = pc.or_(
                pc.not_equal(both.column("state"), both.column("state_d")),
                pc.invert(
                    pc.fill_null(
                        pc.or_kleene(
                            pc.equal(both.column("reason"), both.column("reason_d")),
                            pc.and_(
                                pc.is_null(both.column("reason")),
                                pc.is_null(both.column("reason_d")),
                            ),
                        ),
                        False,
                    )
                ),
            )
            hit_pairs = both.filter(
                pc.and_(
                    pc.invert(state_differs),
                    pc.equal(both.column("state"), HIT),
                )
            )
            rows_differ = _differing_pairs(src_hits, dst_hits, hit_pairs)
            bad = pa.concat_tables(
                [both.filter(state_differs).select(_KEY), rows_differ.select(_KEY)]
            )
            conflicts = _conflict_records(fs, bad, both, src_hits, dst_hits)
            return missing, conflicts, both.num_rows - bad.num_rows

        missing, conflicts, present = compare()
        tm.present = present
        say(
            f"{fs}: {tm.source_terminal:,} pairs in the source; {present:,} already in "
            f"{dest.key}, {len(conflicts):,} in conflict, {missing.num_rows:,} to copy"
        )
        for start in range(0, missing.num_rows, chunk_proteins):
            part = missing.slice(start, chunk_proteins)
            status = part.select(ANNOTATOR_STATUS_TABLE.names).cast(ANNOTATOR_STATUS_TABLE)
            keep = part.select(_KEY).append_column("_k", pa.array([True] * part.num_rows))
            rows = src_hits.join(keep, _KEY, join_type="inner").drop_columns(["_k"])
            commit = dest.commit(new_batch_id(), BatchResult(status, {"hits": rows}))
            tm.committed += commit.states
            tm.batches.append(commit.batch)
            say(f"{fs}: batch {commit.batch}, {commit.states:,} pairs")

        # Coverage and equivalence, on the destination as it now is.
        missing, conflicts, _present = compare()
        tm.conflicts = len(conflicts)
        tm.source_covered = missing.num_rows == 0
        tm.source_equivalent = tm.source_covered and not conflicts
        report.conflicts.extend(conflicts)
    return report


def check_report_path(path: Path | str, cache_root: Path | str) -> Path:
    """``path`` if a report may be written there: not inside the annotation
    cache (whatever links it passes through), and no file there already.
    Checked before a migration starts (review of PR3a, 2026-12-12: a report
    path naming a source store's file overwrote it)."""
    path = Path(path).expanduser()
    if path.is_symlink() or path.exists():
        raise MigrationError(f"--report {path}: something is there already; give a new path")
    target = path.resolve()  # through any link in its parents
    root = Path(cache_root).expanduser().resolve()
    if target == root or root in target.parents:
        raise MigrationError(f"--report {path}: inside the annotation cache {root}")
    return path


def write_report(
    report: MigrationReport, path: Path | str, *, cache_root: Path | str | None = None
) -> Path:
    """Write ``report`` as JSON at ``path``, which must not exist: written to
    a temporary file beside it, then linked into place, so neither a file
    already there nor one that appears meanwhile is replaced."""
    path = Path(path).expanduser()
    if cache_root is not None:
        check_report_path(path, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(
            json.dumps(report.to_json(), indent=1, sort_keys=True, default=str) + "\n"
        )
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise MigrationError(f"--report {path}: appeared while migrating; not replaced") from None
    finally:
        if tmp.exists():
            tmp.unlink()  # our own temporary file, never the report
    return path
