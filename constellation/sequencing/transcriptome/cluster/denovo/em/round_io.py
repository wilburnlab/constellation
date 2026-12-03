"""Which of a round's M-step shards are the round's.

``run_batched`` writes ``rNN/mstep/<key>/part-NNNNN.parquet``, one shard per
unit, and never clears the directory; the number of units is the worker count
times ``units_per_worker``, capped by the live templates. So a round that ran
once with more units than its re-run leaves the extra shards behind, and
anything that GLOBS the directory reads them as the round's. The loop itself
never did (it reads the shard paths its own call returned), but the resume
that rebuilds a finished round's successor did — and extending a finished run
with ``--resume --rounds N+k`` always takes that path, because a final round
never writes its successor's templates — and so did the diagnostics. Stale
node rows become duplicate templates.

Since this module, ``_run_mstep`` clears ``mstep/`` before it writes and
records ``mstep.n_units`` and ``mstep.n_membership_rows`` in ``round.json``;
every reader goes through :func:`round_mstep_shards`, which takes exactly the
recorded shards. A round written before that has only ``n_nodes``: its shards
are the shortest prefix whose node rows add up to it with every
``(parent_template_id, haplotype_id)`` once — the attempt that finished wrote
its shards from index zero — and anything else is refused rather than
guessed. A directory with no ``round.json`` at all is not a round the loop
finished (resume reads only those); it is read as the contiguous run of
shards from ``part-00000``, the most that can be said of it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
    NODE_MEMBERSHIP_TABLE,
    REFINED_NODE_TABLE,
    in_membership_order,
    in_node_order,
)

MSTEP_DIR = "mstep"
NODES_KEY = "nodes"
MEMBERSHIP_KEY = "node_membership"


class StaleShardsError(ValueError):
    """The M-step shards on disk are not the ones the round recorded."""


def round_record(rd: Path) -> dict:
    """``rNN/round.json``, or ``{}``."""
    path = Path(rd) / "round.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _shard_index(path: Path) -> int:
    return int(path.stem.split("-", 1)[1])


def _all_shards(rd: Path, key: str) -> list[Path]:
    d = Path(rd) / MSTEP_DIR / key
    return sorted(d.glob("part-*.parquet"), key=_shard_index)


def _named(rd: Path, key: str, n: int) -> list[Path]:
    """Shards ``part-00000 .. part-{n-1}`` of ``key``, all required."""
    want = [Path(rd) / MSTEP_DIR / key / f"part-{i:05d}.parquet" for i in range(n)]
    missing = [p.name for p in want if not p.exists()]
    if missing:
        raise StaleShardsError(
            f"{Path(rd).name}: {n} M-step units, but {key}/ is missing {missing[:3]}"
        )
    return want


def _rows(paths: list[Path]) -> np.ndarray:
    return np.array([pq.read_metadata(p).num_rows for p in paths], dtype=np.int64)


def _keys_unique(paths: list[Path]) -> bool:
    if not paths:
        return True
    t = pa_ds.dataset(paths).to_table(columns=["parent_template_id", "haplotype_id"])
    key = (
        t.column("parent_template_id").to_numpy(zero_copy_only=False).astype(np.int64)
        << np.int64(16)
    ) | t.column("haplotype_id").to_numpy(zero_copy_only=False).astype(np.int64)
    return np.unique(key).size == key.size


def round_mstep_shards(rd: Path, key: str) -> list[Path]:
    """The shards of ``rd/mstep/<key>`` that the round wrote, in unit order.

    Raises :class:`StaleShardsError` when the directory does not hold what the
    round recorded, or (for a round written before the record) when no prefix
    of it is consistent with the round's node count.
    """
    rd = Path(rd)
    record = round_record(rd)
    mstep = record.get("mstep") or {}
    if "n_units" in mstep:
        return _named(rd, key, int(mstep["n_units"]))
    # Written before the record: find the prefix the finished attempt wrote.
    nodes = _all_shards(rd, NODES_KEY)
    if not nodes:
        return []
    # Only a run from part-00000 can be what one attempt wrote; whatever lies
    # past a gap is stale by construction.
    run = 0
    while run < len(nodes) and _shard_index(nodes[run]) == run:
        run += 1
    nodes = nodes[:run]
    if "n_nodes" not in record:
        # No round.json at all: not a round the loop finished (it writes the
        # record before _SUCCESS, and resume reads only finished rounds) —
        # a directory assembled by hand or by a tool. Nothing says which
        # shards are its, so the contiguous run is the whole of the answer.
        return _named(rd, key, run)
    want_nodes = int(record["n_nodes"])
    if want_nodes == 0:
        return []
    cum = np.cumsum(_rows(nodes))
    for k in (np.flatnonzero(cum == want_nodes) + 1).tolist():
        if _keys_unique(nodes[:k]):
            return _named(rd, key, k)
    raise StaleShardsError(
        f"{rd.name}: its M-step shards hold {int(cum[-1]) if cum.size else 0} "
        f"node rows in {len(nodes)} files and no prefix of them is the "
        f"{want_nodes} unique nodes round.json records — left by an earlier "
        f"attempt with more units. Remove {rd / MSTEP_DIR} and re-run the round."
    )


def read_round_nodes(rd: Path, columns: list[str] | None = None) -> pa.Table:
    """A finished round's M-step nodes, in node order, checked.

    The order is ``(parent_template_id, haplotype_id)``, the order the next
    round's template ids are assigned in. ``columns`` are read, with the two
    sort keys, and nothing else: projected after the read, a query for ids
    held every consensus string (~2.7 GB at 9.4M reads) through the sort.
    """
    rd = Path(rd)
    shards = round_mstep_shards(rd, NODES_KEY)
    if not shards:
        empty = REFINED_NODE_TABLE.empty_table()
        return empty.select(columns) if columns else empty
    read = None
    if columns:
        keys = ["parent_template_id", "haplotype_id"]
        read = list(columns) + [k for k in keys if k not in columns]
    table = in_node_order(
        pa_ds.dataset(shards, schema=REFINED_NODE_TABLE).to_table(columns=read)
    )
    record = round_record(rd)
    if "n_nodes" in record and table.num_rows != int(record["n_nodes"]):
        raise StaleShardsError(
            f"{rd.name}: {table.num_rows} node rows on disk, round.json "
            f"records {record['n_nodes']}"
        )
    if not _keys_unique(shards):
        raise StaleShardsError(f"{rd.name}: duplicate (parent, haplotype) nodes")
    return table.select(columns) if columns else table


def read_round_table(
    rd: Path, key: str, schema: pa.Schema, sort_by: list[str]
) -> pa.Table | None:
    """One of the round's other M-step tables (:mod:`.evidence`), sorted.

    ``None`` when the round predates the table: its directory never existed,
    which is not the same as an empty table.
    """
    rd = Path(rd)
    if not (rd / MSTEP_DIR / key).exists():
        return None
    shards = round_mstep_shards(rd, key)
    if not shards:
        return schema.empty_table()
    table = pa_ds.dataset(shards, schema=schema).to_table()
    if table.num_rows:
        table = table.sort_by([(c, "ascending") for c in sort_by])
    return table


def read_round_templates(rd: Path) -> pa.Table | None:
    """The round's per-template M-step record, by ``template_id``."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_TEMPLATE_TABLE,
    )

    return read_round_table(rd, "templates", MSTEP_TEMPLATE_TABLE, ["template_id"])


def read_round_disagreements(rd: Path) -> pa.Table | None:
    """The round's per-template disagreement statistics."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_DISAGREEMENT_TABLE,
    )

    return read_round_table(
        rd,
        "disagreements",
        MSTEP_DISAGREEMENT_TABLE,
        ["template_id", "class_code", "run_len"],
    )


def read_round_columns(rd: Path) -> pa.Table | None:
    """Candidate columns of the round's templates (compact evidence)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_COLUMN_TABLE,
    )

    return read_round_table(
        rd, "columns", MSTEP_COLUMN_TABLE, ["template_id", "frame_col"]
    )


def read_round_covariance(rd: Path) -> pa.Table | None:
    """Significant covariance edges of the round's templates."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_COVARIANCE_TABLE,
    )

    return read_round_table(
        rd,
        "covariance",
        MSTEP_COVARIANCE_TABLE,
        ["template_id", "u_frame_col", "v_frame_col"],
    )


def read_round_reads(rd: Path) -> pa.Table | None:
    """Per-read margins of the round's split templates."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_READ_TABLE,
    )

    return read_round_table(rd, "reads", MSTEP_READ_TABLE, ["template_id", "read_row"])


def read_round_sample_sites(rd: Path) -> pa.Table | None:
    """Lone sites the round's sample route tested, per sample (compact
    evidence, since 2026-11-28)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.evidence import (
        MSTEP_SAMPLE_SITE_TABLE,
    )

    return read_round_table(
        rd, "sample_sites", MSTEP_SAMPLE_SITE_TABLE, ["template_id", "site", "sample_id"]
    )


def read_round_membership(rd: Path) -> pa.Table:
    """A finished round's per-node read membership, in membership order."""
    rd = Path(rd)
    shards = round_mstep_shards(rd, MEMBERSHIP_KEY)
    if not shards:
        return NODE_MEMBERSHIP_TABLE.empty_table()
    table = in_membership_order(
        pa_ds.dataset(shards, schema=NODE_MEMBERSHIP_TABLE).to_table()
    )
    want = (round_record(rd).get("mstep") or {}).get("n_membership_rows")
    if want is not None and table.num_rows != int(want):
        raise StaleShardsError(
            f"{rd.name}: {table.num_rows} membership rows on disk, round.json "
            f"records {want}"
        )
    return table


def mstep_read_record(
    rd: Path, read_rows: np.ndarray, parent_template_ids: np.ndarray
) -> tuple[np.ndarray, pa.Array, pa.Array]:
    """What a round's M-step recorded of each read, given the template it
    refined the read under: ``(sampled, folded, margin)``.

    ``sampled`` is int8, 1 when the read voted in that template's PWM, 0 when
    it did not and -1 when the record does not say. Per read where the
    template had a multi-pattern signature (``mstep/reads``); else by the
    whole template (``mstep/templates``: every member voted, or none did);
    unknown for a capped template the per-read record does not cover. This is
    the historical record, never a later sample (a final rebuild's own cap).
    """
    rows = np.asarray(read_rows, dtype=np.int64)
    parent = np.asarray(parent_template_ids, dtype=np.int64)
    n = rows.size
    sampled = np.full(n, -1, dtype=np.int8)
    folded = pa.nulls(n, pa.bool_())
    margin = pa.nulls(n, pa.float32())
    rec = read_round_templates(rd)
    if rec is not None and rec.num_rows and n:
        rt = rec.column("template_id").to_numpy().astype(np.int64)
        order = np.argsort(rt)
        rt = rt[order]
        used = rec.column("n_members_used").to_numpy().astype(np.int64)[order]
        assigned = rec.column("n_assigned").to_numpy().astype(np.int64)[order]
        k = np.minimum(np.searchsorted(rt, parent), rt.size - 1)
        known = rt[k] == parent
        sampled[known & (used[k] >= assigned[k])] = 1
        sampled[known & (used[k] == 0)] = 0
    reads = read_round_reads(rd)
    if reads is not None and reads.num_rows and n:
        reads = reads.sort_by("read_row")
        rr = reads.column("read_row").to_numpy().astype(np.int64)
        k = np.minimum(np.searchsorted(rr, rows), rr.size - 1)
        hit = rr[k] == rows
        sampled[hit] = (
            reads.column("sampled")
            .to_numpy(zero_copy_only=False)[k[hit]]
            .astype(np.int8)
        )

        def gather(column: str, typ) -> pa.Array:
            values = reads.column(column).take(pa.array(np.where(hit, k, 0))).cast(typ)
            got = pc.if_else(pa.array(hit), values, pa.nulls(n, typ))
            return got.combine_chunks() if isinstance(got, pa.ChunkedArray) else got

        folded = gather("folded", pa.bool_())
        margin = gather("margin", pa.float32())
    return sampled, folded, margin


#: The final stage's parameters, written in the last round's directory when
#: that stage starts. ``--resume --rounds 0`` finalizes under the invoking
#: command's parameters, which need not be the last round's (a smaller member
#: cap, another admission floor), and a rebuilt survivor is replayed under
#: these.
FINAL_PARAMS = "final_params.json"


def round_runner_up_measured(rd: Path) -> bool:
    """Whether round ``rd``'s rule measured who came second.

    ``round.json`` says (``estep.runner_up_measured``); a round from before
    that record is judged by the run's E-step stamp (``rounds/estep.json``;
    a stampless run is minimap2's, which always measures).
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.assign import (
        runner_up_measured,
    )

    rd = Path(rd)
    said = (round_record(rd).get("estep") or {}).get("runner_up_measured")
    if said is not None:
        return bool(said)
    stamp_path = rd.parent / "estep.json"
    stamp = json.loads(stamp_path.read_text()) if stamp_path.exists() else {}
    try:
        round_index = int(rd.name[1:])
    except ValueError:
        return True
    return runner_up_measured(
        round_index,
        estep_aligner=stamp.get("estep_aligner", "minimap2"),
        round1_rule=stamp.get("round1_rule", "replication"),
    )


__all__ = [
    "FINAL_PARAMS",
    "MEMBERSHIP_KEY",
    "MSTEP_DIR",
    "NODES_KEY",
    "StaleShardsError",
    "read_round_columns",
    "read_round_covariance",
    "read_round_disagreements",
    "read_round_membership",
    "read_round_nodes",
    "read_round_reads",
    "read_round_sample_sites",
    "read_round_table",
    "read_round_templates",
    "round_mstep_shards",
    "round_record",
    "round_runner_up_measured",
]
