"""Reading a finished EM run: the notebook API, and the transcriptome browser's.

Pure functions over a run directory (``transcriptome cluster --mode em-*``'s
output), the way ``massspec.{scans, results}`` serve the mass-spec browser:
whatever a kernel shows, a notebook can get the same way. Nothing here runs
the pipeline except :func:`replay_template` / :func:`replay_cluster`, which
re-create one template's M-step to show its evidence (:mod:`.replay`).

Round directories are read through :mod:`.round_io`, which knows which M-step
shards are a round's; a run from before a table existed returns ``None`` for
it rather than an empty table.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
    ReplayError,
    assignment_locator,
    cluster_node_map,
    replay_cluster,
    replay_template,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
    read_round_columns,
    read_round_covariance,
    read_round_disagreements,
    read_round_membership,
    read_round_nodes,
    read_round_reads,
    read_round_sample_sites,
    read_round_templates,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.support import (
    node_differences,
    replay_summary,
    support_tables,
)


def _round_dir(run_dir: Path, r: int) -> Path:
    return Path(run_dir) / "rounds" / f"r{int(r):02d}"


def finished_rounds(run_dir: Path) -> list[int]:
    """Rounds with a ``_SUCCESS``, ascending."""
    rounds = Path(run_dir) / "rounds"
    if not rounds.exists():
        return []
    return sorted(
        int(d.name[1:])
        for d in rounds.glob("r*")
        if d.name[1:].isdigit() and (d / "_SUCCESS").exists()
    )


def run_info(run_dir: Path) -> dict:
    """What the run is: parameters, rounds, sizes, and which evidence it has."""
    run_dir = Path(run_dir)
    manifest = (
        json.loads((run_dir / "manifest.json").read_text())
        if (run_dir / "manifest.json").exists()
        else {}
    )
    rounds = finished_rounds(run_dir)
    last = _round_dir(run_dir, rounds[-1]) if rounds else None
    n_clusters = (
        pq.read_metadata(run_dir / "clusters.parquet").num_rows
        if (run_dir / "clusters.parquet").exists()
        else 0
    )
    return {
        "run_dir": str(run_dir),
        "finished": (run_dir / "clusters.parquet").exists(),
        "rounds": rounds,
        "n_clusters": int(n_clusters),
        "n_reads": _corpus_rows(run_dir),
        "parameters": manifest.get("parameters", {}),
        "demux_dir": manifest.get("demux_dir"),
        "has_cluster_nodes": (run_dir / "cluster_nodes.parquet").exists(),
        "has_mstep_record": bool(last and (last / "mstep" / "templates").exists()),
        "has_compact_evidence": bool(last and (last / "mstep" / "columns").exists()),
        "has_round_params": bool(last and (last / "params.json").exists()),
    }


def _corpus_rows(run_dir: Path) -> int:
    path = Path(run_dir) / "corpus" / "reads.arrow"
    if not path.exists():
        return 0
    with pa.memory_map(str(path), "r") as mm:
        reader = pa.ipc.open_file(mm)
        return int(sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches)))


def round_summaries(run_dir: Path) -> pa.Table:
    """One row per finished round: templates, nodes, churn, E-step and M-step
    counters (``round.json``)."""
    rows = []
    for r in finished_rounds(run_dir):
        path = _round_dir(run_dir, r) / "round.json"
        j = json.loads(path.read_text()) if path.exists() else {}
        est, churn, ms = j.get("estep", {}), j.get("churn", {}), j.get("mstep", {})
        rows.append(
            {
                "round": r,
                "n_templates": j.get("n_templates"),
                "n_nodes": j.get("n_nodes"),
                "n_assigned": est.get("n_assigned"),
                "n_unassigned": est.get("n_unassigned"),
                "frac_unsettled": churn.get("frac_unsettled"),
                "n_moved_genuine": churn.get("n_moved_genuine"),
                "n_split": ms.get("n_split"),
                "n_failed": ms.get("n_failed"),
                "estep_s": (j.get("seconds") or {}).get("estep"),
                "mstep_s": (j.get("seconds") or {}).get("mstep"),
            }
        )
    return pa.Table.from_pylist(rows) if rows else pa.table({"round": pa.array([], pa.int64())})


def clusters(run_dir: Path) -> pa.Table:
    """``clusters.parquet`` with each cluster's round node and content ids."""
    run_dir = Path(run_dir)
    table = pq.read_table(run_dir / "clusters.parquet")
    try:
        nodes = cluster_node_map(run_dir)
    except ReplayError:
        return table
    extra = nodes.select(
        [c for c in nodes.column_names if c != "cluster_id"]
    )
    for name in extra.column_names:
        table = table.append_column(name, extra.column(name))
    return table


def cluster_nodes(run_dir: Path) -> pa.Table:
    """Each final cluster's round node (``cluster_nodes.parquet``, or derived
    for a run from before it)."""
    return cluster_node_map(run_dir)


def nodes(run_dir: Path, round_index: int, columns: list[str] | None = None) -> pa.Table:
    """A round's M-step nodes, in node order; ``columns`` reads only those
    (a query for ids need not hold every consensus)."""
    return read_round_nodes(_round_dir(run_dir, round_index), columns=columns)


def node_membership(run_dir: Path, round_index: int) -> pa.Table:
    return read_round_membership(_round_dir(run_dir, round_index))


def mstep_record(run_dir: Path, round_index: int, what: str = "templates"):
    """One of a round's M-step tables: ``templates``, ``disagreements``,
    ``columns``, ``covariance``, ``reads`` or ``sample_sites``; ``None`` if the
    round predates it."""
    readers = {
        "templates": read_round_templates,
        "disagreements": read_round_disagreements,
        "columns": read_round_columns,
        "covariance": read_round_covariance,
        "reads": read_round_reads,
        "sample_sites": read_round_sample_sites,
    }
    if what not in readers:
        raise ValueError(f"unknown M-step table {what!r}; one of {sorted(readers)}")
    return readers[what](_round_dir(run_dir, round_index))


def lineage(run_dir: Path) -> pa.Table:
    """Every round's lineage rows (``carry`` / ``split`` / ``unrecruited`` /
    ``merge``), concatenated."""
    files = [
        _round_dir(run_dir, r) / "lineage.parquet"
        for r in finished_rounds(run_dir)
        if (_round_dir(run_dir, r) / "lineage.parquet").exists()
    ]
    if not files:
        from constellation.sequencing.transcriptome.cluster.denovo.em.refine import (
            LINEAGE_TABLE,
        )

        return LINEAGE_TABLE.empty_table()
    return pa.concat_tables([pq.read_table(f) for f in files])


def split_history(run_dir: Path, cluster_id: int) -> pa.Table:
    """The splits a final cluster descends from: one row per ancestor
    template, newest first — its ``round``, ``template_id``,
    ``n_nodes_emitted`` and ``split_kinds`` (the kinds of signature it split
    on, ``mstep.SIGNATURE_KINDS``; null where it emitted one node, and in
    rounds recorded before 2026-11-28).

    From every round node that contributed reads to the cluster — its own,
    and each the final merge absorbed or the closing fold folded into it —
    back through the lineage (every parent of a between-round merge survivor
    too). A ``sample`` among the kinds means a split was made because an
    allele's share differed between samples: a later test of that difference
    on the cluster is selection-biased, whichever of its nodes the split was
    an ancestor of.
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.refine import (
        _ROUND_SHIFT,
    )

    run_dir = Path(run_dir)
    cn = cluster_nodes(run_dir)
    hit = cn.filter(pc.equal(cn.column("cluster_id"), int(cluster_id))).to_pylist()
    if not hit:
        raise ValueError(f"no cluster {cluster_id} in {run_dir}")
    row = hit[0]
    contributing = [
        int(t)
        for key in ("absorbed_node_template_ids", "folded_node_template_ids")
        for t in (row.get(key) or [])
    ]
    starts = [(int(row["round"]), int(row["parent_template_id"]))]
    parent_of_node: dict[int, np.ndarray] = {}
    for node_tid in contributing:
        # A node's template id is template_id_for(node_round + 1, node row),
        # its row in the round's node order.
        r = (node_tid >> _ROUND_SHIFT) - 1
        if r not in parent_of_node:
            parent_of_node[r] = (
                nodes(run_dir, r, columns=["parent_template_id"])
                .column("parent_template_id")
                .to_numpy(zero_copy_only=False)
            )
        at = node_tid & ((1 << _ROUND_SHIFT) - 1)
        if 0 <= at < parent_of_node[r].size:
            starts.append((r, int(parent_of_node[r][at])))
    lin = lineage(run_dir)
    parents: dict[tuple[int, int], list[int]] = {}
    # A lineage row's `round` is its CHILD's round: the refine of round r
    # writes r + 1 into r's lineage.parquet, with r's templates as parents.
    for r, child, parent in zip(
        lin.column("round").to_pylist(),
        lin.column("child_template_id").to_pylist(),
        lin.column("parent_template_id").to_pylist(),
    ):
        parents.setdefault((int(r), int(child)), []).append(int(parent))
    records: dict[int, dict] = {}

    def record(r: int) -> dict:
        if r not in records:
            t = read_round_templates(_round_dir(run_dir, r))
            if t is None or not t.num_rows:
                records[r] = {}
            else:
                kinds = (
                    t.column("split_kinds").to_pylist()
                    if "split_kinds" in t.column_names
                    else [None] * t.num_rows
                )
                records[r] = dict(
                    zip(
                        t.column("template_id").to_pylist(),
                        zip(t.column("n_nodes_emitted").to_pylist(), kinds),
                    )
                )
        return records[r]

    rows: list[tuple] = []
    seen: set[tuple[int, int]] = set()
    frontier = list(starts)
    while frontier:
        r, tid = frontier.pop()
        if (r, tid) in seen or r < 1:
            continue
        seen.add((r, tid))
        n_nodes, kinds = record(r).get(tid, (None, None))
        rows.append((r, tid, n_nodes, kinds))
        for p in parents.get((r, tid), []):
            if p >= 0:
                frontier.append((r - 1, p))
    rows.sort(key=lambda x: (-x[0], x[1]))
    return pa.table(
        {
            "round": pa.array([x[0] for x in rows], pa.int32()),
            "template_id": pa.array([x[1] for x in rows], pa.int64()),
            "n_nodes_emitted": pa.array([x[2] for x in rows], pa.int32()),
            "split_kinds": pa.array([x[3] for x in rows], pa.string()),
        }
    )


def assignments(run_dir: Path, round_index: int, columns: list[str] | None = None):
    """A round's E-step assignment table (one row per corpus read)."""
    files = sorted((_round_dir(run_dir, round_index) / "assignments").glob("part-*.parquet"))
    if not files:
        return None
    return pa_ds.dataset(files).to_table(columns=columns)


def _corpus_in_read_id_order(run_dir: Path) -> bool:
    """Whether the corpus records that its rows are in ``read_id`` order
    (``corpus/settings.json`` ``row_order``, written since 2026-10-01)."""
    try:
        settings = json.loads((Path(run_dir) / "corpus" / "settings.json").read_text())
    except (OSError, ValueError):
        return False
    order = settings.get("row_order") if isinstance(settings, dict) else None
    return bool(order) and order[0] == "read_id"


class _SortedIds:
    """The corpus's ``read_id`` column as a sequence ``bisect`` can search,
    touching only the values a search compares (log2 of the corpus each)."""

    def __init__(self, column: pa.ChunkedArray) -> None:
        self._chunks = column.chunks
        lengths = [len(c) for c in self._chunks]
        self._starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self._starts[-1])

    def __getitem__(self, i: int) -> str:
        c = int(np.searchsorted(self._starts, i, side="right")) - 1
        return self._chunks[c][i - int(self._starts[c])].as_py()


def read_rows_for_ids(run_dir: Path, read_ids: list[str]) -> pa.Table:
    """``(read_id, read_row)`` for the ids found in the corpus, in corpus
    order. An id names every window of its read, so it can have several
    rows (``sequencing.transcriptome.windows``).

    A corpus in ``read_id`` order (``corpus/settings.json``) is searched by
    bisection, a few dozen values an id; any other is scanned whole.
    """
    import bisect

    path = Path(run_dir) / "corpus" / "reads.arrow"
    if not _corpus_in_read_id_order(run_dir):
        return _scan_rows_for_ids(path, read_ids)
    rows: list[int] = []
    with pa.memory_map(str(path), "r") as mm:
        ids = _SortedIds(pa.ipc.open_file(mm).read_all().column("read_id"))
        for rid in sorted(set(read_ids)):
            lo = bisect.bisect_left(ids, rid)
            hi = bisect.bisect_right(ids, rid, lo=lo)
            rows.extend(range(lo, hi))
        out_ids = [ids[r] for r in rows]
    return pa.table(
        {"read_id": pa.array(out_ids, pa.string()), "read_row": pa.array(rows, pa.int64())}
    )


def _scan_rows_for_ids(path: Path, read_ids: list[str]) -> pa.Table:
    """:func:`read_rows_for_ids` by a scan of every batch, for a corpus
    that does not record its order."""
    want = pa.array(list(read_ids), pa.string())
    out_ids, out_rows = [], []
    with pa.memory_map(str(path), "r") as mm:
        reader = pa.ipc.open_file(mm)
        base = 0
        for b in range(reader.num_record_batches):
            batch = reader.get_batch(b)
            ids = batch.column("read_id").cast(pa.string())
            hit = np.flatnonzero(
                pc.is_in(ids, value_set=want).to_numpy(zero_copy_only=False)
            )
            out_ids += ids.take(pa.array(hit)).to_pylist()
            out_rows += (hit + base).tolist()
            base += batch.num_rows
    return pa.table(
        {"read_id": pa.array(out_ids, pa.string()), "read_row": pa.array(out_rows, pa.int64())}
    )


def read_history(run_dir: Path, read_rows) -> pa.Table:
    """Where each read sat, round by round: the template it was assigned to
    (``-1`` unassigned) and the node it ended in."""
    rows = np.asarray(read_rows, dtype=np.int64)
    want = pa.array(rows.astype(np.int32))
    out = []
    for r in finished_rounds(run_dir):
        a = assignments(run_dir, r, columns=["read_row", "template_id"])
        if a is None:
            continue
        a = a.filter(pc.is_in(a.column("read_row"), value_set=want))
        mem = node_membership(run_dir, r)
        mem = mem.filter(pc.is_in(mem.column("read_row"), value_set=want))
        node_of = dict(
            zip(
                mem.column("read_row").to_pylist(),
                zip(
                    mem.column("parent_template_id").to_pylist(),
                    mem.column("haplotype_id").to_pylist(),
                ),
            )
        )
        for row, tid in zip(a.column("read_row").to_pylist(), a.column("template_id").to_pylist()):
            parent, hap = node_of.get(row, (None, None))
            out.append(
                {
                    "read_row": row,
                    "round": r,
                    "template_id": tid,
                    "node_parent_template_id": parent,
                    "node_haplotype_id": hap,
                }
            )
    if not out:
        return pa.table(
            {
                "read_row": pa.array([], pa.int32()),
                "round": pa.array([], pa.int64()),
                "template_id": pa.array([], pa.int64()),
                "node_parent_template_id": pa.array([], pa.int64()),
                "node_haplotype_id": pa.array([], pa.int32()),
            }
        )
    return pa.Table.from_pylist(out).sort_by([("read_row", "ascending"), ("round", "ascending")])


def cluster_index(run_dir: Path) -> pa.Table:
    """One narrow row per final cluster — its size, lengths, round node and
    content ids, and no sequence.

    ``clusters.parquet`` holds every consensus (~2.7 GB at 9.4M reads), so
    a listing that read it to sort a million clusters by size would read the
    sequences to find their lengths. Here the sequence columns are streamed
    a batch at a time, kept only as lengths, and joined to
    ``cluster_nodes.parquet`` (or its derivation for an older run).
    """
    run_dir = Path(run_dir)
    pf = pq.ParquetFile(run_dir / "clusters.parquet")
    base = pf.read(
        columns=["cluster_id", "n_reads", "n_unique_sequences", "orf_start", "orf_end"]
    )
    lengths, protein = [], []
    for batch in pf.iter_batches(
        columns=["consensus_sequence", "predicted_protein"], batch_size=65_536
    ):
        lengths.append(pc.binary_length(batch.column(0)).cast(pa.int32()))
        protein.append(
            pc.fill_null(pc.binary_length(batch.column(1)), 0).cast(pa.int32())
        )
    table = base.append_column(
        "length", pa.chunked_array(lengths, pa.int32())
    ).append_column("protein_length", pa.chunked_array(protein, pa.int32()))
    try:
        nodes = cluster_node_map(run_dir)
    except ReplayError:
        return table
    keep = [
        "cluster_id",
        "round",
        "parent_template_id",
        "haplotype_id",
        "node_template_id",
        "rebuilt",
        "n_absorbed",
        "consensus_content_id",
        "protein_content_id",
    ]
    nodes = nodes.select([c for c in keep if c in nodes.column_names])
    return (
        table.join(nodes, "cluster_id", join_type="left outer")
        .sort_by("cluster_id")
        .combine_chunks()
    )


def find_clusters(
    run_dir: Path, query: str, *, limit: int = 200, index: pa.Table | None = None
) -> pa.Table:
    """Clusters matching ``query``, as :func:`cluster_index` rows: a cluster
    id or a content id, a protein substring (>= 4 upper-case residues), or a
    read id (the cluster that holds it). Each reads only the columns it
    searches; pass ``index`` to reuse one already built."""
    run_dir = Path(run_dir)
    table = cluster_index(run_dir) if index is None else index
    q = query.strip()
    ids = table.column("cluster_id").to_numpy(zero_copy_only=False)
    hits = np.zeros(table.num_rows, dtype=bool)
    # ASCII digits only (``"²".isdigit()`` is true and ``int`` refuses it),
    # and only a value an int64 id can hold (at most 19 digits, which also
    # keeps ``int`` under Python's digit limit): a larger one matches nothing.
    n = int(q) if q.isascii() and q.isdigit() and len(q) <= 19 else None
    if n is not None and n < 2**63:
        hits |= ids == n
        for name in ("consensus_content_id", "protein_content_id"):
            if name in table.column_names:
                hits |= pc.fill_null(pc.equal(table.column(name), n), False).to_numpy(
                    zero_copy_only=False
                )
    found: list[np.ndarray] = []
    if len(q) >= 4 and q.isalpha() and q.upper() == q:
        prot = pq.read_table(
            run_dir / "clusters.parquet", columns=["cluster_id", "predicted_protein"]
        )
        match = pc.fill_null(pc.match_substring(prot.column("predicted_protein"), q), False)
        found.append(prot.column("cluster_id").filter(match).to_numpy(zero_copy_only=False))
    member = pq.read_table(
        run_dir / "cluster_membership.parquet",
        columns=["cluster_id"],
        filters=[("read_id", "==", q)],
    )
    if member.num_rows:
        found.append(member.column("cluster_id").to_numpy(zero_copy_only=False))
    if found:
        hits |= np.isin(ids, np.concatenate(found))
    return table.filter(pa.array(hits)).slice(0, limit)


__all__ = [
    "ReplayError",
    "assignment_locator",
    "assignments",
    "cluster_index",
    "cluster_node_map",
    "cluster_nodes",
    "clusters",
    "find_clusters",
    "finished_rounds",
    "lineage",
    "mstep_record",
    "node_membership",
    "node_differences",
    "nodes",
    "read_history",
    "read_rows_for_ids",
    "replay_cluster",
    "replay_summary",
    "replay_template",
    "round_summaries",
    "run_info",
    "split_history",
    "support_tables",
]
