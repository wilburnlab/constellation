"""Build the atlas's support store from a finished EM run
(docs/plans/transcriptome-atlas.md, PR1 P4).

Every member read of every final cluster is aligned afresh to its cluster's
final consensus by the final rebuild's own aligner
(:func:`.realign.align_finalist`) and judged by its own rules
(:func:`.rebuild.judge_placement`). No member is dropped: a read the rules
refuse is kept with the rules that refused it, and a read with no alignment
is kept whole (C3). The stages, each bounded (C5):

1. **membership** — each member's cluster and how it got there, from the
   last round's node membership and ``cluster_nodes``, checked against
   ``clusters.parquet`` (counts) and ``cluster_membership.parquet`` (pairs);
2. **facts** — what the run recorded of each member, one row per member in
   corpus order (``work/facts.arrow``);
3. **consensus** — each cluster's consensus, memory-mapped by the workers
   (``work/consensus.arrow``);
4. **blocks** — members in corpus order, ``block_rows`` at a time on a fork
   pool; each read's bytes rebuilt from its encoded rows and checked
   against the read before anything is written; each block's rows written
   in cluster-id buckets, its stamp last;
5. **reduction** — one bucket at a time, sorted by ``(cluster_id,
   read_row)``, into the store (:class:`~..atlas.store.SupportStoreWriter`);
6. **verification** — every read (or a sample) rebuilt from the finished
   store and compared with the corpus.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core.stages import (
    file_sha256,
    input_identity,
    read_json,
    stage_key,
    write_json,
)
from constellation.sequencing.transcriptome.atlas.schemas import (
    ATLAS_READ_TABLE,
    SUPPORT_FORMAT,
)
from constellation.sequencing.transcriptome.atlas.store import (
    StoreError,
    SupportStore,
    SupportStoreWriter,
    check_store_dir,
    clear_store_dir,
    rebuild_window,
)
from constellation.sequencing.transcriptome.atlas.wire import (
    BELOW_FLOOR,
    EXTENT_REFUSED,
    EXTENT_UNJUDGED,
    INSERT_CLIP_3P,
    INSERT_CLIP_5P,
    INSERT_INTERIOR,
    INSERT_UNPLACED,
    PLACED,
    ROLE_ABSORBED,
    ROLE_FOLDED,
    ROLE_OWN,
    UNDER_PLACED,
)

#: Members per alignment block (corpus order).
BLOCK_ROWS = 65_536
#: The reduction's bound: one bucket's rows in memory at once (C5).
BUCKET_BYTES = 256 << 20
#: Store bytes per read, for sizing the buckets (P0 measured ~150 on
#: em_261116: a read row, ~5 B a departure, insertions and clips).
BYTES_PER_READ = 200
#: Rows handed to the store's writer at once.
BATCH_ROWS = 1 << 20
#: The builder's own version: bump when the walk, the facts or the block
#: files change, so a block from before is never taken for one from after.
BUILD_VERSION = 2  # 2: the floor judged at full precision (a float32 floor refused reads at exactly it)

_GAP = ord("-")
_FACTS = "facts.arrow"
_CONSENSUS = "consensus.arrow"
_BLOCKS = "blocks"
_STAMP = "stamp.json"
_PREP = "prep.json"
#: Marks a directory as a support build's work, the only kind
#: :func:`build_support` removes.
_WORK_MARK = ".atlas-support-work"
#: What a support build's work directory holds (one from before the mark
#: is recognised by these alone).
_WORK_ENTRIES = frozenset(
    {_WORK_MARK, _FACTS, f"{_FACTS}.tmp", _CONSENSUS, f"{_CONSENSUS}.tmp", _BLOCKS, _PREP}
)


class AtlasBuildError(RuntimeError):
    """The run cannot be made into an atlas as it stands, or a check of the
    atlas being built failed; nothing is published."""


# ── 1. membership ─────────────────────────────────────────────────────


def last_round(run_dir: Path) -> int:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import (
        finished_rounds,
    )

    run_dir = Path(run_dir)
    rounds = finished_rounds(run_dir)
    if not rounds:
        raise AtlasBuildError(f"{run_dir}: no finished round")
    if not (run_dir / "clusters.parquet").exists():
        raise AtlasBuildError(
            f"{run_dir}: no clusters.parquet — the run did not finish"
        )
    # The round the final clusters were made from, as cluster_nodes records
    # it: a later round that finished without a final stage is not it
    # (review of 2026-12-07, R6).
    path = run_dir / "cluster_nodes.parquet"
    if path.exists() and "round" in pq.read_schema(path).names:
        recorded = pc.unique(pq.read_table(path, columns=["round"]).column(0))
        recorded = [int(x) for x in recorded.to_pylist() if x is not None]
        if len(recorded) > 1:
            raise AtlasBuildError(
                f"{path} names rounds {sorted(recorded)}; a run's final clusters "
                f"come from one"
            )
        if recorded:
            if recorded[0] not in {int(x) for x in rounds}:
                raise AtlasBuildError(
                    f"{path} names round {recorded[0]}, which did not finish"
                )
            return recorded[0]
    return int(rounds[-1])


def _membership_nodes(rd: Path, index) -> tuple[pa.Table, np.ndarray]:
    """Round ``rd``'s membership, and each row's node, as its row in node
    order (``(parent_template_id, haplotype_id)`` ascending)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_membership,
    )

    if index.node_hap.size and int(index.node_hap.max()) >= 1 << 16:
        raise AtlasBuildError("a haplotype id over 2**16; widen the packed node key")
    node_keys = (index.node_parent << 16) | index.node_hap
    mem = read_round_membership(rd)
    m_parent = mem.column("parent_template_id").to_numpy().astype(np.int64)
    m_hap = mem.column("haplotype_id").to_numpy().astype(np.int64)
    m_keys = (m_parent << 16) | m_hap
    node_row = np.searchsorted(node_keys, m_keys)
    if m_keys.size and (
        node_keys.size == 0
        or not np.array_equal(
            node_keys[np.minimum(node_row, node_keys.size - 1)], m_keys
        )
    ):
        raise AtlasBuildError(
            f"{Path(rd).name}: a membership row names a node the round did not emit"
        )
    return mem, node_row


def node_clusters(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every round node a final cluster names, by node template id
    (ascending): the cluster, and how the node is the cluster's — its own
    (``ROLE_OWN``), absorbed by the final merge (``ROLE_ABSORBED``) or folded
    in by the closing fold (``ROLE_FOLDED``), as ``cluster_nodes`` says."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        cluster_node_map,
    )

    cn = cluster_node_map(run_dir)
    cid_all = cn.column("cluster_id").to_numpy().astype(np.int64)
    tids = [cn.column("node_template_id").to_numpy().astype(np.int64)]
    cids = [cid_all]
    roles = [np.full(cn.num_rows, ROLE_OWN, np.int8)]
    for role, column in (
        (ROLE_ABSORBED, "absorbed_node_template_ids"),
        (ROLE_FOLDED, "folded_node_template_ids"),
    ):
        if column not in cn.column_names:
            continue
        lists = cn.column(column).combine_chunks()
        lengths = pc.fill_null(pc.list_value_length(lists), 0).to_numpy()
        flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False).astype(np.int64)
        tids.append(flat)
        cids.append(np.repeat(cid_all, lengths))
        roles.append(np.full(flat.size, role, np.int8))
    tid = np.concatenate(tids)
    order = np.argsort(tid, kind="stable")
    tid, cid, role = (
        tid[order],
        np.concatenate(cids)[order],
        np.concatenate(roles)[order],
    )
    if np.any(np.diff(tid) == 0):
        raise AtlasBuildError("a round node belongs to two clusters")
    return tid, cid, role


def _lookup(sorted_ids: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where each of ``ids`` sits in ``sorted_ids``, and whether it is there."""
    at = np.minimum(np.searchsorted(sorted_ids, ids), max(sorted_ids.size - 1, 0))
    found = sorted_ids[at] == ids if sorted_ids.size else np.zeros(ids.size, dtype=bool)
    return at, found


def round_nodes(run_dir: Path, round_index: int | None = None) -> pa.Table:
    """``ATLAS_NODE_TABLE``: every node of the run's last round, in node
    order (its ``node_template_id``, ``template_id_for(r + 1, row)``,
    ascending), with its parent template, its haplotype, the reads its
    membership holds, and the final cluster it ended in and how (own,
    absorbed, folded; null for a node no final cluster names). A read's
    runner-up template is a round-r template: its clusters are the rows of
    its ``parent_template_id`` here (review of 2026-12-07, P3)."""
    from constellation.sequencing.transcriptome.atlas.schemas import ATLAS_NODE_TABLE
    from constellation.sequencing.transcriptome.cluster.denovo.em.refine import (
        template_id_for,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        index_round,
    )

    run_dir = Path(run_dir)
    r = last_round(run_dir) if round_index is None else int(round_index)
    rd = run_dir / "rounds" / f"r{r:02d}"
    index = index_round(rd)
    n = int(index.node_parent.size)
    _mem, node_row = _membership_nodes(rd, index)
    node_tid = template_id_for(r + 1, np.arange(n, dtype=np.int64)).astype(np.int64)
    tid, cid, role = node_clusters(run_dir)
    at, found = _lookup(tid, node_tid)
    return pa.table(
        {
            "node_template_id": pa.array(node_tid),
            "parent_template_id": pa.array(index.node_parent.astype(np.int64)),
            "haplotype_id": pa.array(index.node_hap.astype(np.int32)),
            "n_reads": pa.array(np.bincount(node_row, minlength=n).astype(np.int32)),
            "cluster_id": pa.array(
                cid[at] if tid.size else np.zeros(n, np.int64), mask=~found
            ),
            "role": pa.array(
                role[at] if tid.size else np.zeros(n, np.int8), mask=~found
            ),
        },
        schema=ATLAS_NODE_TABLE,
    )


def recover_membership(run_dir: Path, round_index: int | None = None) -> pa.Table:
    """``(read_row, cluster_id, role, source_node, parent_template_id)`` for
    every member read, sorted by ``read_row``.

    The last round's node membership carries ``read_row``; a node's row in
    node order (``(parent_template_id, haplotype_id)`` ascending) gives its
    id, ``template_id_for(r + 1, row)``, which ``cluster_nodes`` names as a
    cluster's own node (``ROLE_OWN``), one the final merge absorbed
    (``ROLE_ABSORBED``) or one the closing fold folded in (``ROLE_FOLDED``).
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.refine import (
        template_id_for,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        index_round,
    )

    run_dir = Path(run_dir)
    r = last_round(run_dir) if round_index is None else int(round_index)
    rd = run_dir / "rounds" / f"r{r:02d}"
    index = index_round(rd)
    mem, node_row = _membership_nodes(rd, index)
    m_parent = mem.column("parent_template_id").to_numpy().astype(np.int64)
    node_tid = template_id_for(r + 1, node_row).astype(np.int64)

    tid, cid, role = node_clusters(run_dir)
    at, found = _lookup(tid, node_tid)
    if not np.all(found):
        n = int((~np.asarray(found)).sum())
        raise AtlasBuildError(
            f"{n} member rows sit in round nodes no final cluster names "
            f"(cluster_nodes.parquet)"
        )
    read_row = mem.column("read_row").to_numpy().astype(np.int64)
    by_row = np.argsort(read_row, kind="stable")
    read_row = read_row[by_row]
    if np.any(np.diff(read_row) == 0):
        raise AtlasBuildError(f"{rd.name}: a read sits in two nodes")
    return pa.table(
        {
            "read_row": pa.array(read_row),
            "cluster_id": pa.array(cid[at][by_row]),
            "role": pa.array(role[at][by_row]),
            "source_node": pa.array(node_tid[by_row]),
            "parent_template_id": pa.array(m_parent[by_row]),
        }
    )


def _check_counts(run_dir: Path, membership: pa.Table) -> None:
    """Each cluster's member count is its ``n_reads``."""
    counts = membership.group_by("cluster_id").aggregate([("read_row", "count")])
    cl = pq.read_table(run_dir / "clusters.parquet", columns=["cluster_id", "n_reads"])
    joined = cl.join(counts, "cluster_id", join_type="full outer")
    differ = pc.not_equal(
        pc.fill_null(joined.column("n_reads").cast(pa.int64()), -1),
        pc.fill_null(joined.column("read_row_count").cast(pa.int64()), -1),
    )
    n = int(pc.sum(differ).as_py() or 0)
    if n:
        raise AtlasBuildError(
            f"{n} clusters' member counts differ from clusters.parquet's n_reads"
        )


def _check_pairs(run_dir: Path, facts: pa.Table) -> None:
    """The members, as ``(cluster_id, read_id)`` pairs, are
    ``cluster_membership.parquet``'s (as multisets: a read's two windows in
    one cluster are two pairs)."""
    path = run_dir / "cluster_membership.parquet"
    if not path.exists():
        return
    keys = [("cluster_id", "ascending"), ("read_id", "ascending")]
    mine = facts.select(["cluster_id", "read_id"]).sort_by(keys)
    theirs = pq.read_table(path, columns=["cluster_id", "read_id"]).sort_by(keys)
    if mine.num_rows != theirs.num_rows or not all(
        mine.column(c).equals(theirs.column(c).cast(mine.schema.field(c).type))
        for c in ("cluster_id", "read_id")
    ):
        raise AtlasBuildError(
            f"the members ({mine.num_rows} pairs) are not cluster_membership.parquet's "
            f"({theirs.num_rows} pairs)"
        )


# ── 2. what the run recorded of each member ───────────────────────────


@dataclass(frozen=True)
class RunRules:
    """What the final stage judged its reads by, and where that was read."""

    p_floor: float
    quality_scale: float | None
    end_tolerance: int | None
    #: ``final`` (final_params.json), ``round`` (params.json) or ``manifest``.
    source: str
    eps_floor: float
    error_model: dict
    error_model_source: str
    #: The ORF caller's floor the final stage ran under (C8).
    min_aa_length: int | None = None


def run_rules(run_dir: Path, round_index: int) -> RunRules:
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        ReplayError,
        final_params,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.variants import (
        ErrorModel,
    )

    try:
        mparams, em, source = final_params(run_dir, round_index)
    except ReplayError as exc:
        raise AtlasBuildError(str(exc)) from None
    rd = Path(run_dir) / "rounds" / f"r{int(round_index):02d}"
    record = (
        json.loads((rd / "params.json").read_text())
        if (rd / "params.json").exists()
        else {}
    )
    model, model_source = record.get("error_model"), "round"
    if not model:
        from dataclasses import asdict

        model, model_source = {"refit": False, **asdict(ErrorModel())}, "default"
    scale = em.get("p_floor_quality_scale")
    tol = em.get("end_tolerance")
    return RunRules(
        p_floor=float(em.get("p_floor", 0.97)),
        quality_scale=None if scale is None else float(scale),
        end_tolerance=None if tol is None else int(tol),
        source=str(source),
        eps_floor=float(getattr(mparams, "eps_floor", 0.0)),
        error_model=dict(model),
        error_model_source=model_source,
        min_aa_length=getattr(mparams, "min_aa_length", None),
    )


_ASSIGNMENT_FACTS = (
    "read_row",
    "template_row",
    "template_id",
    "identity",
    "logl_delta",
    "runner_up_template_id",
    "runner_up_identity",
    "runner_up_logl_gap",
)


def _assignment_facts(rd: Path) -> pa.Table:
    """The round's assigned rows, narrow, sorted by ``read_row``."""
    files = sorted((rd / "assignments").glob("part-*.parquet"))
    if not files:
        raise AtlasBuildError(f"{rd.name}: no assignments")
    parts = []
    for f in files:
        names = set(pq.read_schema(f).names)
        t = pq.read_table(f, columns=[c for c in _ASSIGNMENT_FACTS if c in names])
        for c in _ASSIGNMENT_FACTS:
            if c not in t.column_names:
                # Null-typed, so shards with and without the column concatenate.
                t = t.append_column(c, pa.nulls(t.num_rows))
        t = t.select(list(_ASSIGNMENT_FACTS))
        parts.append(t.filter(pc.greater_equal(t.column("template_row"), 0)))
    table = pa.concat_tables(parts, promote_options="default").combine_chunks()
    table = table.sort_by("read_row")
    rows = table.column("read_row").to_numpy().astype(np.int64)
    if np.any(np.diff(rows) == 0):
        raise AtlasBuildError(f"{rd.name}: a read assigned twice in one round")
    return table


def _gather(
    table: pa.Table,
    keys: np.ndarray,
    at: np.ndarray,
    found: np.ndarray,
    column: str,
    typ,
):
    """``table[column][at]`` where ``found``, null elsewhere."""
    if table.num_rows == 0:
        return pa.nulls(keys.size, typ)
    values = table.column(column).take(pa.array(np.where(found, at, 0))).cast(typ)
    return pc.if_else(pa.array(found), values, pa.nulls(keys.size, typ))


def member_facts(
    run_dir: Path, round_index: int, membership: pa.Table, rules: RunRules
) -> pa.Table:
    """One row per member, in ``read_row`` order: the corpus's columns, the
    floor it is judged under, the E-step's account of it in the last round
    and the M-step's record of it."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
        ReadStore,
        chunked_take,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        mstep_read_record,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
        floor_per_read,
    )

    run_dir = Path(run_dir)
    rd = run_dir / "rounds" / f"r{int(round_index):02d}"
    rows = membership.column("read_row").to_numpy().astype(np.int64)
    n = rows.size

    store = ReadStore.open(run_dir / "corpus" / "reads.arrow")
    try:

        def take(name: str, typ) -> pa.Array:
            if name not in store.table.column_names:
                return pa.nulls(n, typ)
            return chunked_take(
                store.table.column(name), rows, store.chunk_starts
            ).cast(typ)

        read_id = take("read_id", pa.string())
        window_start = take("window_start", pa.int32())
        sample_id = take("sample_id", pa.int64())
        quality = take("dorado_quality", pa.float32())
    finally:
        store.close()
    q = quality.to_numpy(zero_copy_only=False).astype(np.float64)
    if rules.quality_scale is None:
        floor = np.full(n, rules.p_floor)
    else:
        floor = floor_per_read(
            q, p_floor=rules.p_floor, quality_scale=rules.quality_scale
        )

    a = _assignment_facts(rd)
    a_rows = a.column("read_row").to_numpy().astype(np.int64)
    at = np.minimum(np.searchsorted(a_rows, rows), max(a_rows.size - 1, 0))
    found = (
        (a_rows.size > 0) & (a_rows[at] == rows) if a_rows.size else np.zeros(n, bool)
    )
    # The assignment's template: the id it recorded (round 1's seeds are
    # numbered by row, later rounds' templates by the round that made them).
    parent = membership.column("parent_template_id").to_numpy().astype(np.int64)
    recorded = _gather(a, rows, at, found, "template_id", pa.int64())
    known = found & pc.is_valid(recorded).to_numpy(zero_copy_only=False)
    estep_tid = np.where(
        known, pc.fill_null(recorded, -1).to_numpy(zero_copy_only=False), parent
    )
    estep_tid = np.where(found, estep_tid, -1)
    if np.any(known & (estep_tid != parent)):
        raise AtlasBuildError(
            f"{rd.name}: a member's assignment names another template than its "
            f"node's parent"
        )

    # The M-step's record of each read, under the template it refined it in.
    sampled, folded, margin = mstep_read_record(rd, rows, parent)

    return pa.table(
        {
            "read_row": pa.array(rows),
            "cluster_id": membership.column("cluster_id"),
            "role": membership.column("role"),
            "source_node": membership.column("source_node"),
            "read_id": read_id,
            "window_start": window_start,
            "sample_id": sample_id,
            "dorado_quality": quality,
            # Full precision: the admission rule compares identity to it, and
            # 0.97 as a float32 is 0.9700000286 (a read of exactly 97/100
            # would be refused). Only the stored display value is narrowed.
            "floor": pa.array(floor.astype(np.float64)),
            "estep_template_id": pa.array(estep_tid, mask=~found),
            "estep_identity": _gather(a, rows, at, found, "identity", pa.float32()),
            "logl_delta": _gather(a, rows, at, found, "logl_delta", pa.float32()),
            "runner_up_template_id": _gather(
                a, rows, at, found, "runner_up_template_id", pa.int64()
            ),
            "runner_up_identity": _gather(
                a, rows, at, found, "runner_up_identity", pa.float32()
            ),
            "runner_up_logl_gap": _gather(
                a, rows, at, found, "runner_up_logl_gap", pa.float32()
            ),
            "mstep_sampled": pa.array(sampled == 1, mask=sampled < 0),
            "mstep_folded": folded,
            "mstep_margin": margin,
        }
    )


# ── 3. the consensus, memory-mapped ───────────────────────────────────

_CONSENSUS_SCHEMA = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("consensus", pa.large_string()),
    ]
)


def write_consensus(run_dir: Path, path: Path) -> int:
    """``clusters.parquet``'s consensus by ``cluster_id``, as one Arrow file
    the workers map (streamed when the clusters are in id order)."""
    pf = pq.ParquetFile(Path(run_dir) / "clusters.parquet")
    ids = pf.read(columns=["cluster_id"]).column(0).to_numpy().astype(np.int64)
    if ids.size > 1 and np.any(np.diff(np.sort(ids)) == 0):
        raise AtlasBuildError("clusters.parquet names a cluster twice")
    tmp = path.with_suffix(".tmp")
    with (
        pa.OSFile(str(tmp), "wb") as sink,
        pa.ipc.new_file(sink, _CONSENSUS_SCHEMA) as w,
    ):
        if ids.size < 2 or np.all(np.diff(ids) > 0):
            for batch in pf.iter_batches(
                batch_size=BLOCK_ROWS, columns=["cluster_id", "consensus_sequence"]
            ):
                w.write_table(_as_consensus(pa.Table.from_batches([batch])))
        else:
            t = pf.read(columns=["cluster_id", "consensus_sequence"]).sort_by(
                "cluster_id"
            )
            w.write_table(_as_consensus(t), max_chunksize=BLOCK_ROWS)
    tmp.replace(path)
    return int(ids.size)


def _as_consensus(t: pa.Table) -> pa.Table:
    return pa.table(
        {
            "cluster_id": t.column("cluster_id").cast(pa.int64()),
            "consensus": t.column("consensus_sequence").cast(pa.large_string()),
        },
        schema=_CONSENSUS_SCHEMA,
    )


class _Consensus:
    """A worker's view of ``consensus.arrow``."""

    def __init__(self, path: Path) -> None:
        self._mm = pa.memory_map(str(path), "r")
        table = pa.ipc.open_file(self._mm).read_all()
        self._col = table.column("consensus")
        self._ids = table.column("cluster_id").to_numpy().astype(np.int64)
        self._starts = np.concatenate(
            [[0], np.cumsum([len(c) for c in self._col.chunks])]
        ).astype(np.int64)
        self._last: tuple[int, bytes] | None = None

    def get(self, cluster_id: int) -> bytes:
        if self._last is not None and self._last[0] == cluster_id:
            return self._last[1]
        i = int(np.searchsorted(self._ids, cluster_id))
        if i >= self._ids.size or int(self._ids[i]) != int(cluster_id):
            raise AtlasBuildError(f"no consensus for cluster {cluster_id}")
        c = int(np.searchsorted(self._starts, i, side="right")) - 1
        value = self._col.chunk(c)[i - int(self._starts[c])].as_py() or ""
        got = value.encode("ascii")
        self._last = (int(cluster_id), got)
        return got


# ── 4. alignment ──────────────────────────────────────────────────────


@dataclass
class AlignedReads:
    """A run of reads aligned to their consensus, as the store's columns:
    per read the alignment's fields, the placement bits and how many
    departures and insertions it has; the departures and insertions of all
    the reads, read after read."""

    read_length: np.ndarray
    placement: np.ndarray
    q_start: list = field(default_factory=list)
    q_end: list = field(default_factory=list)
    span_lo: list = field(default_factory=list)
    span_hi: list = field(default_factory=list)
    n_match: list = field(default_factory=list)
    aln_len: list = field(default_factory=list)
    score: list = field(default_factory=list)
    n_dep: np.ndarray | None = None
    n_ins: np.ndarray | None = None
    dep_col: list = field(default_factory=list)
    dep_base: list = field(default_factory=list)
    ins_before: list = field(default_factory=list)
    ins_kind: list = field(default_factory=list)
    ins_bases: list = field(default_factory=list)


def walk(cigar: str, read: bytes, consensus: bytes, t_start: int, q_start: int):
    """Departures ``(col, byte)`` and interior insertions ``(before_col,
    bytes)`` of an ``=XIDM`` CIGAR, with where it ends. A departure is any
    aligned byte that differs from the consensus's (bytes, not the CIGAR's
    ``=`` / ``X``, so an IUPAC code or lower case is kept whatever the
    aligner made of it) and ``-`` for each deleted column."""
    from constellation.sequencing.transcriptome.cluster.denovo._cigar import parse_cigar

    dep_col: list[int] = []
    dep_base: list[int] = []
    ins_before: list[int] = []
    ins_bases: list[bytes] = []
    t, q = int(t_start), int(q_start)
    for n, op in parse_cigar(cigar):
        if op in "=XM":
            a, b = read[q : q + n], consensus[t : t + n]
            if a != b:
                av = np.frombuffer(a, dtype=np.uint8)
                diff = np.flatnonzero(av != np.frombuffer(b, dtype=np.uint8))
                dep_col.extend((diff + t).tolist())
                dep_base.extend(av[diff].tolist())
            t += n
            q += n
        elif op == "D":
            dep_col.extend(range(t, t + n))
            dep_base.extend([_GAP] * n)
            t += n
        elif op == "I":
            ins_before.append(t)
            ins_bases.append(read[q : q + n])
            q += n
    return dep_col, dep_base, ins_before, ins_bases, t, q


def align_members(
    reads: list[bytes],
    consensus: list[bytes],
    floors: np.ndarray,
    *,
    end_tolerance: int | None,
    row_ids: np.ndarray | None = None,
) -> AlignedReads:
    """Each read aligned to its consensus as the final rebuild aligns it,
    every rule judged, and its bytes rebuilt from what is kept and checked
    against it (C3) — an ``AtlasBuildError`` names the first that differs."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
        align_finalist,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.rebuild import (
        judge_placement,
    )

    n = len(reads)
    out = AlignedReads(
        read_length=np.zeros(n, np.int32),
        placement=np.zeros(n, np.uint8),
        n_dep=np.zeros(n, np.int64),
        n_ins=np.zeros(n, np.int64),
    )
    for i in range(n):
        read, cons = reads[i], consensus[i]
        out.read_length[i] = len(read)
        text = read.decode("ascii")
        hit = align_finalist(
            text,
            cons.decode("ascii"),
            q_start=0,
            q_end=len(read),
            t_start=0,
            t_end=len(cons),
        )
        if hit is None or hit.aln_len <= 0:
            for column in (out.q_start, out.q_end, out.span_lo, out.span_hi):
                column.append(None)
            for column in (out.n_match, out.aln_len, out.score):
                column.append(None)
            out.ins_before.append(0)
            out.ins_kind.append(INSERT_UNPLACED)
            out.ins_bases.append(read)
            out.n_ins[i] = 1
            kinds, before, bases = [INSERT_UNPLACED], [0], [read]
            got = rebuild_window(cons, None, None, [], [], before, kinds, bases)
        else:
            verdict = judge_placement(
                hit,
                len(read),
                len(cons),
                identity_floor=float(floors[i]),
                end_tolerance=end_tolerance,
            )
            bits = PLACED
            bits |= BELOW_FLOOR if verdict.below_floor else 0
            bits |= UNDER_PLACED if verdict.under_placed else 0
            if verdict.extent_refused is None:
                bits |= EXTENT_UNJUDGED
            elif verdict.extent_refused:
                bits |= EXTENT_REFUSED
            out.placement[i] = bits
            dc, db, ib, ix, t_end, q_end = walk(
                hit.cigar, read, cons, hit.t_start, hit.q_start
            )
            if t_end != hit.t_end or q_end != hit.q_end:
                raise AtlasBuildError(
                    f"read row {_name(row_ids, i)}: its CIGAR ends at ({q_end}, {t_end}), "
                    f"the alignment at ({hit.q_end}, {hit.t_end})"
                )
            before, kinds, bases = [], [], []
            if hit.q_start > 0:
                before.append(hit.t_start)
                kinds.append(INSERT_CLIP_5P)
                bases.append(read[: hit.q_start])
            before.extend(ib)
            kinds.extend([INSERT_INTERIOR] * len(ib))
            bases.extend(ix)
            if hit.q_end < len(read):
                before.append(hit.t_end)
                kinds.append(INSERT_CLIP_3P)
                bases.append(read[hit.q_end :])
            out.q_start.append(hit.q_start)
            out.q_end.append(hit.q_end)
            out.span_lo.append(hit.t_start)
            out.span_hi.append(hit.t_end)
            out.n_match.append(hit.n_match)
            out.aln_len.append(hit.aln_len)
            out.score.append(hit.score)
            out.dep_col.extend(dc)
            out.dep_base.extend(db)
            out.ins_before.extend(before)
            out.ins_kind.extend(kinds)
            out.ins_bases.extend(bases)
            out.n_dep[i] = len(dc)
            out.n_ins[i] = len(kinds)
            got = rebuild_window(
                cons, hit.t_start, hit.t_end, dc, db, before, kinds, bases
            )
        if got != read:
            raise AtlasBuildError(
                f"read row {_name(row_ids, i)}: the stored rows do not rebuild the read "
                f"({len(got)} bytes against {len(read)})"
            )
    return out


def _name(row_ids, i: int) -> str:
    return str(int(row_ids[i])) if row_ids is not None else f"#{i}"


def aligned_tables(
    facts: pa.Table, a: AlignedReads
) -> tuple[pa.Table, pa.Table, pa.Table]:
    """The store's three tables for a run of reads: the read rows (with
    ``n_dep`` / ``n_ins``), the departures and the insertions."""
    n_match = pa.array(a.n_match, pa.int32())
    aln_len = pa.array(a.aln_len, pa.int32())
    identity = pc.divide(n_match.cast(pa.float64()), aln_len.cast(pa.float64())).cast(
        pa.float32()
    )
    cols = {
        "cluster_id": facts.column("cluster_id"),
        "read_row": facts.column("read_row"),
        "read_id": facts.column("read_id"),
        "window_start": facts.column("window_start"),
        "sample_id": facts.column("sample_id"),
        "dorado_quality": facts.column("dorado_quality"),
        "read_length": pa.array(a.read_length),
        "role": facts.column("role"),
        "source_node": facts.column("source_node"),
        "placement": pa.array(a.placement),
        "floor": facts.column("floor"),
        "q_start": pa.array(a.q_start, pa.int32()),
        "q_end": pa.array(a.q_end, pa.int32()),
        "span_lo": pa.array(a.span_lo, pa.int32()),
        "span_hi": pa.array(a.span_hi, pa.int32()),
        "n_match": n_match,
        "aln_len": aln_len,
        "score": pa.array(a.score, pa.int32()),
        "aln_identity": identity,
    }
    for name in (
        "estep_template_id",
        "estep_identity",
        "logl_delta",
        "runner_up_template_id",
        "runner_up_identity",
        "runner_up_logl_gap",
        "mstep_sampled",
        "mstep_folded",
        "mstep_margin",
    ):
        cols[name] = facts.column(name)
    reads = pa.table(cols).cast(ATLAS_READ_TABLE)
    reads = reads.append_column("n_dep", pa.array(a.n_dep.astype(np.int32)))
    reads = reads.append_column("n_ins", pa.array(a.n_ins.astype(np.int32)))
    deps = pa.table(
        {
            "col": pa.array(a.dep_col, pa.int32()),
            "base": pa.array(a.dep_base, pa.uint8()),
        }
    )
    ins = pa.table(
        {
            "before_col": pa.array(a.ins_before, pa.int32()),
            "kind": pa.array(a.ins_kind, pa.int8()),
            "bases": pa.array(a.ins_bases, pa.large_binary()),
        }
    )
    return reads, deps, ins


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """``concat(arange(s, s + n) for s, n in zip(starts, lengths))``."""
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    before = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return np.repeat(np.asarray(starts, np.int64) - before, lengths) + np.arange(total)


def _starts(lengths: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(np.asarray(lengths, np.int64))[:-1]]).astype(
        np.int64
    )


# Per-process handles (a forked worker opens each file once), keyed by the
# file's identity so a file rewritten in this process is opened afresh.
_HANDLES: dict = {}
_MAX_HANDLES = 8


def _identity(kind: str, path: Path) -> tuple:
    """A file's identity; a store's is every file of it (a verification must
    read the bytes on disk, never a map of a file replaced since)."""
    from constellation.sequencing.transcriptome.atlas.schemas import STAMP_FILE, STORE_FILES

    probes = (
        [Path(path) / name for name in (*STORE_FILES, STAMP_FILE)]
        if kind == "store"
        else [Path(path)]
    )
    stats = []
    for probe in probes:
        st = probe.stat()
        stats.append((st.st_mtime_ns, st.st_size, st.st_ino))
    return (kind, str(path), tuple(stats))


def _handle(kind: str, path: Path):
    key = _identity(kind, path)
    got = _HANDLES.get(key)
    if got is None:
        while len(_HANDLES) >= _MAX_HANDLES:
            _HANDLES.pop(next(iter(_HANDLES)))
        if kind == "reads":
            from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import (
                ReadStore,
            )

            got = ReadStore.open(path)
        elif kind == "consensus":
            got = _Consensus(path)
        elif kind == "facts":
            got = pa.ipc.open_file(pa.memory_map(str(path), "r")).read_all()
        elif kind == "store":
            got = SupportStore.open(path)
        else:
            raise ValueError(kind)
        _HANDLES[key] = got
    return got


def _write_ipc(path: Path, table: pa.Table) -> int:
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table)
    return path.stat().st_size


def _block_dir(work: Path, b: int) -> Path:
    return work / _BLOCKS / f"b{b:05d}"


def _ipc_rows(path: Path) -> int:
    reader = pa.ipc.open_file(pa.memory_map(str(path), "r"))
    return sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches))


def _block_valid(directory: Path, key: str, lo: int, hi: int) -> dict | None:
    """The block's stamp when it is whole and of this build, else None: the
    key, its range, each file's bytes and each bucket's row counts (C4)."""
    stamp = read_json(directory / _STAMP)
    if not isinstance(stamp, dict) or stamp.get("key") != key:
        return None
    if stamp.get("lo") != int(lo) or stamp.get("hi") != int(hi):
        return None
    sizes = stamp.get("bytes") or {}
    buckets = stamp.get("buckets") or {}
    try:
        for name, size in sizes.items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != int(size):
                return None
        n_reads = 0
        for p, (n_r, n_d, n_i) in buckets.items():
            for suffix, n in (("reads", n_r), ("deps", n_d), ("ins", n_i)):
                name = f"p{int(p):04d}-{suffix}.arrow"
                if name not in sizes or _ipc_rows(directory / name) != int(n):
                    return None
            n_reads += int(n_r)
    except (OSError, ValueError, TypeError, pa.ArrowInvalid):
        return None
    if n_reads != int(hi) - int(lo):
        return None
    return stamp


def align_block(
    work: str,
    b: int,
    lo: int,
    hi: int,
    edges: np.ndarray,
    corpus: str,
    end_tolerance: int | None,
    key: str,
) -> dict:
    """Align members ``[lo, hi)`` of ``facts.arrow`` and write their rows in
    cluster-id buckets (``edges``: each bucket's first cluster id), the
    stamp last. Module-level, for the fork pool."""
    work_p = Path(work)
    directory = _block_dir(work_p, b)
    stamp = _block_valid(directory, key, lo, hi)
    if stamp is not None:
        return {**stamp, "reused": True}
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    facts = _handle("facts", work_p / _FACTS).slice(lo, hi - lo)
    rows = facts.column("read_row").to_numpy().astype(np.int64)
    cids = facts.column("cluster_id").to_numpy().astype(np.int64)
    floors = facts.column("floor").to_numpy(zero_copy_only=False).astype(np.float64)
    store = _handle("reads", Path(corpus))
    reads = [s.encode("ascii") for s in store.take_sequences(rows)]
    cons_view = _handle("consensus", work_p / _CONSENSUS)
    conses = [cons_view.get(int(c)) for c in cids]
    a = align_members(reads, conses, floors, end_tolerance=end_tolerance, row_ids=rows)
    rt, dt, it = aligned_tables(facts, a)

    bucket = np.searchsorted(edges, cids, side="right") - 1
    dep_start, ins_start = _starts(a.n_dep), _starts(a.n_ins)
    sizes: dict[str, int] = {}
    buckets: dict[str, list[int]] = {}
    for p in np.unique(bucket).tolist():
        sel = np.flatnonzero(bucket == p)
        d_idx = _ranges(dep_start[sel], a.n_dep[sel])
        i_idx = _ranges(ins_start[sel], a.n_ins[sel])
        for suffix, table in (
            ("reads", rt.take(pa.array(sel))),
            ("deps", dt.take(pa.array(d_idx))),
            ("ins", it.take(pa.array(i_idx))),
        ):
            name = f"p{p:04d}-{suffix}.arrow"
            sizes[name] = _write_ipc(directory / name, table)
        buckets[str(p)] = [int(sel.size), int(d_idx.size), int(i_idx.size)]
    placement = a.placement
    stamp = {
        "key": key,
        "lo": int(lo),
        "hi": int(hi),
        "buckets": buckets,
        "bytes": sizes,
        "counts": _placement_counts(placement),
    }
    write_json(directory / _STAMP, stamp, sort_keys=True)
    return {**stamp, "reused": False}


def _placement_counts(placement: np.ndarray) -> dict[str, int]:
    p = np.asarray(placement, dtype=np.uint8)
    placed = (p & PLACED) > 0
    return {
        "unplaced": int((~placed).sum()),
        "placed": int(placed.sum()),
        "below_floor": int(((p & BELOW_FLOOR) > 0).sum()),
        "under_placed": int(((p & UNDER_PLACED) > 0).sum()),
        "extent_refused": int(((p & EXTENT_REFUSED) > 0).sum()),
        "extent_unjudged": int(((p & EXTENT_UNJUDGED) > 0).sum()),
        "admitted": int(
            (placed & ((p & (BELOW_FLOOR | UNDER_PLACED | EXTENT_REFUSED)) == 0)).sum()
        ),
    }


def bucket_edges(
    run_dir: Path,
    *,
    bucket_bytes: int = BUCKET_BYTES,
    bytes_per_read: int = BYTES_PER_READ,
) -> np.ndarray:
    """Each bucket's first cluster id: contiguous id ranges of about
    ``bucket_bytes`` of store each, by ``clusters.parquet``'s ``n_reads``."""
    cl = pq.read_table(
        Path(run_dir) / "clusters.parquet", columns=["cluster_id", "n_reads"]
    )
    cl = cl.sort_by("cluster_id")
    ids = cl.column("cluster_id").to_numpy().astype(np.int64)
    if ids.size == 0:
        return np.zeros(1, np.int64)
    counts = cl.column("n_reads").to_numpy().astype(np.int64)
    total = int(counts.sum()) * int(bytes_per_read)
    n = max(1, math.ceil(total / max(int(bucket_bytes), 1)))
    before = np.concatenate([[0], np.cumsum(counts)[:-1]]) * int(bytes_per_read)
    which = np.minimum((before * n) // max(total, 1), n - 1)
    _u, first = np.unique(which, return_index=True)
    return ids[np.sort(first)]


# ── 5. reduction ──────────────────────────────────────────────────────


def _read_ipc(path: Path) -> pa.Table:
    return pa.ipc.open_file(pa.memory_map(str(path), "r")).read_all()


def reduce_blocks(
    work: Path,
    out_dir: Path,
    n_blocks: int,
    n_buckets: int,
    *,
    extra: dict | None = None,
) -> dict:
    """The blocks' rows into the store: one bucket at a time, sorted by
    ``(cluster_id, read_row)``, handed to the writer ``BATCH_ROWS`` at a
    time; the departures and insertions of each read follow it by range.
    ``out_dir`` must be new, empty or a support store (D2: a directory of
    anything else is refused, never emptied)."""
    try:
        clear_store_dir(out_dir)
    except StoreError as exc:
        raise AtlasBuildError(str(exc)) from None
    writer = SupportStoreWriter(out_dir)
    for p in range(n_buckets):
        parts = []
        for b in range(n_blocks):
            d = _block_dir(work, b)
            if (d / f"p{p:04d}-reads.arrow").exists():
                parts.append(
                    [
                        _read_ipc(d / f"p{p:04d}-{s}.arrow")
                        for s in ("reads", "deps", "ins")
                    ]
                )
        if not parts:
            continue
        reads = pa.concat_tables([x[0] for x in parts]).combine_chunks()
        deps = pa.concat_tables([x[1] for x in parts]).combine_chunks()
        ins = pa.concat_tables([x[2] for x in parts]).combine_chunks()
        n_dep = reads.column("n_dep").to_numpy().astype(np.int64)
        n_ins = reads.column("n_ins").to_numpy().astype(np.int64)
        if int(n_dep.sum()) != deps.num_rows or int(n_ins.sum()) != ins.num_rows:
            raise AtlasBuildError(
                f"bucket {p}: the blocks' counts do not add up to their rows"
            )
        dep_start, ins_start = _starts(n_dep), _starts(n_ins)
        order = np.lexsort(
            (
                reads.column("read_row").to_numpy().astype(np.int64),
                reads.column("cluster_id").to_numpy().astype(np.int64),
            )
        )
        for a in range(0, order.size, BATCH_ROWS):
            sel = order[a : a + BATCH_ROWS]
            writer.add(
                reads.take(pa.array(sel)).select(ATLAS_READ_TABLE.names),
                n_dep[sel],
                deps.take(pa.array(_ranges(dep_start[sel], n_dep[sel]))),
                n_ins[sel],
                ins.take(pa.array(_ranges(ins_start[sel], n_ins[sel]))),
            )
        del reads, deps, ins, parts
    return writer.close(extra=extra)


# ── 6. verification ───────────────────────────────────────────────────


def verify_clusters(
    store_dir: str, consensus: str, corpus: str, cluster_ids: list[int]
) -> dict:
    """Rebuild every read of ``cluster_ids`` from the finished store and
    compare it with the corpus. Module-level, for the fork pool."""
    store = _handle("store", Path(store_dir))
    cons_view = _handle("consensus", Path(consensus))
    reads = _handle("reads", Path(corpus))
    n = 0
    bad: list[int] = []
    for cid in cluster_ids:
        cons = cons_view.get(int(cid)).decode("ascii")
        got = store.reconstruct(int(cid), cons)
        rows = (
            store.cluster_slice(int(cid))
            .reads.column("read_row")
            .to_numpy()
            .astype(np.int64)
        )
        want = reads.take_sequences(rows)
        for r, g, w in zip(rows.tolist(), got, want):
            n += 1
            if g != w.encode("ascii") and len(bad) < 5:
                bad.append(int(r))
    return {"n": n, "bad": bad}


def verify_store(
    store_dir: Path,
    consensus: Path,
    corpus: Path,
    *,
    sample: int | None = None,
    threads: int = 1,
    seed: int = 0,
) -> dict:
    """Every read (``sample=None``) or the reads of ``sample`` clusters
    chosen at random, rebuilt from the store and compared with the corpus;
    ``AtlasBuildError`` on any that differs."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.pool import imap_fork

    store = SupportStore.open(store_dir)
    ids = store.cluster_ids.astype(np.int64)
    if sample is not None and sample < ids.size:
        ids = np.sort(
            np.random.default_rng(seed).choice(ids, size=int(sample), replace=False)
        )
    at = np.searchsorted(store.cluster_ids, ids)
    lo, hi = store.cluster_read_ranges
    sizes = (hi[at] - lo[at]).astype(np.int64)
    groups, here, at = [], [], 0
    for c, s in zip(ids.tolist(), sizes.tolist()):
        here.append(c)
        at += s
        if at >= BLOCK_ROWS:
            groups.append(here)
            here, at = [], 0
    if here:
        groups.append(here)
    calls = [((str(store_dir), str(consensus), str(corpus), g), {}) for g in groups]
    n = 0
    bad: list[int] = []
    for got in imap_fork(verify_clusters, calls, threads):
        n += got["n"]
        bad.extend(got["bad"])
    if bad:
        raise AtlasBuildError(
            f"the store does not rebuild {len(bad)}+ reads (corpus rows {bad[:5]})"
        )
    return {
        "verified_reads": n,
        "verified_clusters": int(ids.size),
        "sampled": sample is not None,
    }


def consensus_from_sequences(sequences: Path, path: Path) -> int:
    """A revision's ``tables/sequences.parquet`` as the consensus file the
    verification maps (the run's own copy is gone once a revision is
    published)."""
    pf = pq.ParquetFile(Path(sequences))
    tmp = Path(path).with_suffix(".tmp")
    n = 0
    with (
        pa.OSFile(str(tmp), "wb") as sink,
        pa.ipc.new_file(sink, _CONSENSUS_SCHEMA) as w,
    ):
        for batch in pf.iter_batches(
            batch_size=BLOCK_ROWS, columns=["cluster_id", "consensus"]
        ):
            w.write_table(
                pa.table(
                    {
                        "cluster_id": batch.column(0).cast(pa.int64()),
                        "consensus": batch.column(1).cast(pa.large_string()),
                    },
                    schema=_CONSENSUS_SCHEMA,
                )
            )
            n += batch.num_rows
    tmp.replace(path)
    return n


def verify_revision(
    revision_dir: Path,
    run_dir: Path,
    *,
    work: Path,
    sample: int | None = None,
    seed: int = 0,
    threads: int = 1,
) -> dict:
    """Rebuild the reads of a published (or about to be published)
    revision's store from it and compare them with the run's corpus: every
    read (``sample=None``) or those of ``sample`` clusters drawn by
    ``seed``."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    cons = work / "verify-consensus.arrow"
    consensus_from_sequences(Path(revision_dir) / "tables" / "sequences.parquet", cons)
    try:
        return verify_store(
            Path(revision_dir) / "support",
            cons,
            Path(run_dir) / "corpus" / "reads.arrow",
            sample=sample,
            seed=seed,
            threads=threads,
        )
    finally:
        cons.unlink(missing_ok=True)


# ── the build ─────────────────────────────────────────────────────────


def support_inputs(run_dir: Path, round_index: int, rules: RunRules) -> dict:
    """Everything the support store depends on (C4's ``support`` stage)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
        DEFAULT_K_ANCHOR,
        DEFAULT_PAD,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
        MIN_PLACED_FRACTION,
    )

    run_dir = Path(run_dir)
    rd = run_dir / "rounds" / f"r{int(round_index):02d}"
    params = read_json(rd / "params.json") or {}
    # Identities relative to the run, so a moved run is the same run. The
    # digest covers read ids, sequences and windows; the builder also reads
    # each read's sample and quality, so the file itself is in the key too
    # (review of 2026-12-07, W4).
    corpus_file = [
        x.replace(str(run_dir), "<run>")
        for x in input_identity([run_dir / "corpus" / "reads.arrow"])
    ]
    corpus = params.get("corpus_digest") or corpus_file
    shard_dirs = [
        rd / "assignments",
        rd / "mstep" / "node_membership",
        rd / "mstep" / "nodes",
        rd / "mstep" / "reads",
        rd / "mstep" / "templates",
    ]
    shards = input_identity(
        p for d in shard_dirs if d.exists() for p in sorted(d.glob("*.parquet"))
    )
    files = {
        name: file_sha256(run_dir / name) if (run_dir / name).exists() else None
        for name in (
            "clusters.parquet",
            "cluster_nodes.parquet",
            "cluster_membership.parquet",
        )
    }
    records = {
        name: file_sha256(rd / name) if (rd / name).exists() else None
        for name in ("params.json", "final_params.json", "round.json")
    }
    return {
        "round": int(round_index),
        "corpus": corpus,
        "corpus_file": corpus_file,
        "shards": [s.replace(str(run_dir), "<run>") for s in shards],
        "files": files,
        "records": records,
        "rules": {
            "p_floor": rules.p_floor,
            "quality_scale": rules.quality_scale,
            "end_tolerance": rules.end_tolerance,
            "min_placed_fraction": MIN_PLACED_FRACTION,
        },
        "aligner": {"pad": DEFAULT_PAD, "k_anchor": DEFAULT_K_ANCHOR},
        "support_format": SUPPORT_FORMAT,
        "build_version": BUILD_VERSION,
    }


@dataclass
class SupportBuild:
    """What :func:`build_support` made, and what it found on the way."""

    store_dir: Path
    key: str
    inputs: dict
    stamp: dict
    report: dict


def _claim_work(work: Path) -> None:
    """Make ``work`` a support build's own: create and mark it, or accept it
    if it is marked or holds only what a build writes. Any other directory
    is refused (D2), since the build removes its work when it is done."""
    if work.is_symlink() or (work.exists() and not work.is_dir()):
        raise AtlasBuildError(f"{work} is not a directory")
    if work.exists():
        foreign = sorted(p.name for p in work.iterdir() if p.name not in _WORK_ENTRIES)
        if foreign and not (work / _WORK_MARK).is_file():
            shown = ", ".join(foreign[:5]) + (
                f" and {len(foreign) - 5} more" if len(foreign) > 5 else ""
            )
            raise AtlasBuildError(
                f"{work} holds {shown}, which a support build does not write: "
                f"give a new or empty work directory"
            )
    work.mkdir(parents=True, exist_ok=True)
    (work / _WORK_MARK).touch()


def build_support(
    run_dir: Path,
    out_dir: Path,
    *,
    work_dir: Path | None = None,
    threads: int = 1,
    block_rows: int = BLOCK_ROWS,
    bucket_bytes: int = BUCKET_BYTES,
    verify: int | None = None,
    verify_seed: int = 0,
    keep_work: bool = False,
    progress: Callable[[str], None] | None = None,
) -> SupportBuild:
    """Build ``out_dir`` (a support store) from the finished EM run at
    ``run_dir``. ``work_dir`` holds the intermediate files (beside
    ``out_dir`` by default) and is reused on a rerun where its stamps match;
    ``verify`` checks the reads of that many clusters (None: every read;
    0: none beyond the per-read check made while aligning)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.pool import imap_fork

    say = progress or (lambda _msg: None)
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    work = (
        Path(work_dir)
        if work_dir is not None
        else out_dir.parent / f".{out_dir.name}.work"
    )
    # Both directories are checked before any work (D2): neither is emptied
    # unless it holds only what this build writes.
    try:
        check_store_dir(out_dir)
    except StoreError as exc:
        raise AtlasBuildError(str(exc)) from None
    _claim_work(work)
    seconds: dict[str, float] = {}
    t = time.perf_counter()

    r = last_round(run_dir)
    rules = run_rules(run_dir, r)
    inputs = support_inputs(run_dir, r, rules)
    key = stage_key(**inputs)
    seconds["inputs"] = time.perf_counter() - t

    # Facts and consensus: reused when the work directory's stamp is this key.
    t = time.perf_counter()
    prep_stamp = work / _PREP
    prep = read_json(prep_stamp)
    prepared = (
        isinstance(prep, dict)
        and prep.get("key") == key
        and (work / _FACTS).exists()
        and (work / _CONSENSUS).exists()
    )
    if prepared:
        facts = _read_ipc(work / _FACTS)
        say(f"facts: reused ({facts.num_rows:,} members)")
    else:
        prep_stamp.unlink(missing_ok=True)
        say("membership: recovering each member's cluster")
        membership = recover_membership(run_dir, r)
        _check_counts(run_dir, membership)
        say(f"facts: {membership.num_rows:,} members")
        facts = member_facts(run_dir, r, membership, rules)
        _check_pairs(run_dir, facts)
        tmp = work / (_FACTS + ".tmp")
        with (
            pa.OSFile(str(tmp), "wb") as sink,
            pa.ipc.new_file(sink, facts.schema) as w,
        ):
            w.write_table(facts, max_chunksize=int(block_rows))
        tmp.replace(work / _FACTS)
        write_consensus(run_dir, work / _CONSENSUS)
        write_json(prep_stamp, {"key": key})
        facts = _read_ipc(work / _FACTS)
    seconds["prepare"] = time.perf_counter() - t
    n = facts.num_rows
    by_role = {
        int(k["role"]): int(k["role_count"])
        for k in facts.group_by("role").aggregate([("role", "count")]).to_pylist()
    }
    del facts

    # Blocks.
    t = time.perf_counter()
    edges = bucket_edges(run_dir, bucket_bytes=bucket_bytes)
    block_key = stage_key(support=key, edges=edges.tolist(), block_rows=int(block_rows))
    bounds = [(lo, min(lo + int(block_rows), n)) for lo in range(0, n, int(block_rows))]
    corpus = str(run_dir / "corpus" / "reads.arrow")
    calls = [
        ((str(work), b, lo, hi, edges, corpus, rules.end_tolerance, block_key), {})
        for b, (lo, hi) in enumerate(bounds)
    ]
    counts: dict[str, int] = {}
    reused = 0
    for b, stamp in enumerate(imap_fork(align_block, calls, threads)):
        reused += bool(stamp.get("reused"))
        for k_, v in stamp["counts"].items():
            counts[k_] = counts.get(k_, 0) + int(v)
        say(f"aligned block {b + 1}/{len(bounds)}")
    seconds["align"] = time.perf_counter() - t

    # Reduction.
    t = time.perf_counter()
    say(f"reduction: {len(bounds)} blocks into {edges.size} buckets")
    store_stamp = reduce_blocks(
        work,
        out_dir,
        len(bounds),
        int(edges.size),
        extra={
            "key": key,
            "round": r,
            "rules_source": rules.source,
            "end_tolerance": rules.end_tolerance,
            "error_model": rules.error_model,
            "error_model_source": rules.error_model_source,
            "eps_floor": rules.eps_floor,
        },
    )
    seconds["reduce"] = time.perf_counter() - t
    if store_stamp["n_reads"] != n:
        raise AtlasBuildError(
            f"the store holds {store_stamp['n_reads']} reads of {n} members"
        )

    # Verification against the corpus.
    t = time.perf_counter()
    checked = {"verified_reads": 0, "verified_clusters": 0, "sampled": True}
    if verify != 0:
        say("verification: rebuilding reads from the store")
        checked = verify_store(
            out_dir,
            work / _CONSENSUS,
            Path(corpus),
            sample=verify,
            seed=verify_seed,
            threads=threads,
        )
    seconds["verify"] = time.perf_counter() - t
    # The handles a one-worker build opened in this process map the work
    # files; closed here, so removing the work frees its disk (R5).
    _HANDLES.clear()
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    report = {
        "round": r,
        "members": n,
        "clusters": store_stamp["n_clusters"],
        "by_role": by_role,
        "placement": counts,
        "blocks": len(bounds),
        "blocks_reused": reused,
        "buckets": int(edges.size),
        "rules_source": rules.source,
        "end_tolerance": rules.end_tolerance,
        **checked,
        "seconds": {k_: round(v, 2) for k_, v in seconds.items()},
    }
    return SupportBuild(
        store_dir=out_dir, key=key, inputs=inputs, stamp=store_stamp, report=report
    )


__all__ = [
    "BLOCK_ROWS",
    "BUCKET_BYTES",
    "AlignedReads",
    "AtlasBuildError",
    "RunRules",
    "SupportBuild",
    "align_members",
    "build_support",
    "bucket_edges",
    "member_facts",
    "recover_membership",
    "run_rules",
    "support_inputs",
    "consensus_from_sequences",
    "verify_revision",
    "verify_store",
    "walk",
]
