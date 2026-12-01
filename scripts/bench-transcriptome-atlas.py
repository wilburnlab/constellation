#!/usr/bin/env python
"""Measurements for the transcriptome atlas (docs/plans/transcriptome-atlas.md).

PR1 P0 needs three numbers before the builder is written, each a mode here:

  membership  recover every final cluster's member reads (corpus rows) from
              the last round's node membership, and check them against
              cluster_membership.parquet
  align       align one block of member reads, in corpus order, to their
              clusters' consensus with the final rebuild's aligner; report
              time, departures and insertions per read and bytes per read
  evidence    replay a sample of the last round's templates that have M-step
              candidate columns; report the time per template

Usage:
  python scripts/bench-transcriptome-atlas.py membership RUN_DIR
  python scripts/bench-transcriptome-atlas.py align RUN_DIR [--rows 100000] [--offset 0]
  python scripts/bench-transcriptome-atlas.py evidence RUN_DIR [--n 40] [--seed 1]

Each mode prints a JSON record; wall time and peak RSS are measured.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

EM = "constellation.sequencing.transcriptome.cluster.denovo.em"


def _peak_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _last_round(run: Path) -> int:
    from constellation.sequencing.transcriptome.cluster.denovo.em.results import finished_rounds

    return finished_rounds(run)[-1]


def recover_membership(run: Path) -> pa.Table:
    """``(read_row, cluster_id, role, source_node)`` for every member read.

    The last round's node membership carries ``read_row``; each node's row
    in node order (``(parent_template_id, haplotype_id)`` ascending) gives
    its id, ``template_id_for(r + 1, row)``, which ``cluster_nodes`` names
    as a cluster's own node (role 0), one the final merge absorbed (1) or
    one the closing fold folded in (2).
    """
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        cluster_node_map,
        index_round,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_membership,
    )

    r = _last_round(run)
    rd = run / "rounds" / f"r{r:02d}"
    index = index_round(rd)
    if index.node_hap.max() >= 1 << 16:
        raise ValueError("a haplotype id over 2**16; widen the packed key")
    node_keys = (index.node_parent << 16) | index.node_hap
    mem = read_round_membership(rd)
    m_parent = mem.column("parent_template_id").to_numpy().astype(np.int64)
    m_hap = mem.column("haplotype_id").to_numpy().astype(np.int64)
    m_keys = (m_parent << 16) | m_hap
    node_row = np.searchsorted(node_keys, m_keys)
    if not np.array_equal(node_keys[np.minimum(node_row, node_keys.size - 1)], m_keys):
        raise ValueError("a membership row names a node the round did not emit")
    node_tid = ((r + 1) << 40) | node_row

    cn = cluster_node_map(run)
    tids, cids, roles = [], [], []
    tids.append(cn.column("node_template_id").to_numpy().astype(np.int64))
    cids.append(cn.column("cluster_id").to_numpy().astype(np.int64))
    roles.append(np.zeros(cn.num_rows, np.int8))
    for role, column in ((1, "absorbed_node_template_ids"), (2, "folded_node_template_ids")):
        if column not in cn.column_names:
            continue
        lists = cn.column(column).combine_chunks()
        lengths = pc.fill_null(pc.list_value_length(lists), 0).to_numpy()
        flat = pc.list_flatten(lists).to_numpy(zero_copy_only=False).astype(np.int64)
        tids.append(flat)
        cids.append(np.repeat(cn.column("cluster_id").to_numpy().astype(np.int64), lengths))
        roles.append(np.full(flat.size, role, np.int8))
    tid = np.concatenate(tids)
    order = np.argsort(tid, kind="stable")
    tid, cid, role = tid[order], np.concatenate(cids)[order], np.concatenate(roles)[order]
    if np.any(np.diff(tid) == 0):
        raise ValueError("a node belongs to two clusters")
    at = np.searchsorted(tid, node_tid)
    found = (at < tid.size) & (tid[np.minimum(at, tid.size - 1)] == node_tid)
    return pa.table(
        {
            "read_row": mem.column("read_row").cast(pa.int64()),
            "cluster_id": pa.array(np.where(found, cid[np.minimum(at, tid.size - 1)], -1)),
            "role": pa.array(np.where(found, role[np.minimum(at, tid.size - 1)], -1).astype(np.int8)),
            "source_node": pa.array(node_tid),
        }
    )


def mode_membership(run: Path) -> dict:
    t0 = time.perf_counter()
    m = recover_membership(run)
    t1 = time.perf_counter()
    unmapped = int(pc.sum(pc.equal(m.column("cluster_id"), -1)).as_py() or 0)
    counts = m.group_by("cluster_id").aggregate([("read_row", "count")])
    cl = pq.read_table(run / "clusters.parquet", columns=["cluster_id", "n_reads"])
    joined = cl.join(counts, "cluster_id", join_type="full outer")
    mismatched = int(
        pc.sum(
            pc.not_equal(
                pc.fill_null(joined.column("n_reads").cast(pa.int64()), -1),
                pc.fill_null(joined.column("read_row_count"), -1),
            )
        ).as_py()
        or 0
    )
    # The pairs, against cluster_membership.parquet (read ids from the corpus).
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import ReadStore

    store = ReadStore.open(run / "corpus" / "reads.arrow")
    try:
        rows = m.column("read_row").to_numpy()
        order = np.argsort(rows, kind="stable")
        ids = store.take_read_ids(rows[order])
    finally:
        store.close()
    mine = pa.table({"cluster_id": m.column("cluster_id").take(pa.array(order)), "read_id": ids})
    theirs = pq.read_table(run / "cluster_membership.parquet", columns=["cluster_id", "read_id"])
    agree = mine.join(theirs, ["cluster_id", "read_id"], join_type="inner").num_rows
    roles = m.group_by("role").aggregate([("read_row", "count")]).to_pylist()
    return {
        "mode": "membership",
        "rows": m.num_rows,
        "seconds": round(t1 - t0, 2),
        "unmapped_rows": unmapped,
        "clusters_whose_count_differs": mismatched,
        "pairs_agreeing_with_cluster_membership": agree,
        "cluster_membership_rows": theirs.num_rows,
        "by_role": {int(r["role"]): int(r["read_row_count"]) for r in roles},
        "peak_gb": round(_peak_gb(), 2),
    }


def _walk(cigar: str, read: str, t_start: int, q_start: int, consensus: str):
    """Departures ``(col, base)`` and interior insertions ``(before_col,
    bases)`` of an ``=XID`` CIGAR; a prototype of the builder's walk."""
    from constellation.sequencing.transcriptome.cluster.denovo._cigar import parse_cigar

    deps, ins = [], []
    t, q = t_start, q_start
    for n, op in parse_cigar(cigar):
        if op == "=":
            t += n
            q += n
        elif op == "X" or op == "M":
            for k in range(n):
                if read[q + k] != consensus[t + k]:
                    deps.append((t + k, read[q + k]))
            t += n
            q += n
        elif op == "D":
            deps.extend((t + k, "-") for k in range(n))
            t += n
        elif op == "I":
            ins.append((t, read[q : q + n]))
            q += n
    return deps, ins


def mode_align(run: Path, rows: int, offset: int) -> dict:
    from constellation.sequencing.transcriptome.cluster.denovo.em.corpus import ReadStore
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import align_finalist

    t0 = time.perf_counter()
    m = recover_membership(run)
    m = m.sort_by("read_row").slice(offset, rows)
    t1 = time.perf_counter()
    cids = m.column("cluster_id").to_numpy()
    want = np.unique(cids)
    cons = pq.read_table(
        run / "clusters.parquet",
        columns=["cluster_id", "consensus_sequence"],
        filters=pc.field("cluster_id").isin(pa.array(want)),
    )
    by_id = dict(zip(cons.column("cluster_id").to_pylist(), cons.column("consensus_sequence").to_pylist()))
    t2 = time.perf_counter()
    store = ReadStore.open(run / "corpus" / "reads.arrow")
    try:
        seqs = store.take_sequences(m.column("read_row").to_numpy())
    finally:
        store.close()
    t3 = time.perf_counter()
    n_dep = n_ins = ins_bases = unplaced = 0
    clip_bases = 0
    for seq, cid in zip(seqs, cids):
        c = by_id[int(cid)]
        hit = align_finalist(seq, c, q_start=0, q_end=len(seq), t_start=0, t_end=len(c))
        if hit is None:
            unplaced += 1
            clip_bases += len(seq)
            continue
        d, i = _walk(hit.cigar, seq, hit.t_start, hit.q_start, c)
        n_dep += len(d)
        n_ins += len(i)
        ins_bases += sum(len(b) for _, b in i)
        clip_bases += hit.q_start + (len(seq) - hit.q_end)
    t4 = time.perf_counter()
    n = len(seqs)
    # Bytes per read in the store's layout: a reads row (~64 B of fixed
    # columns + the read id), 5 B per departure (i32 col + u8 base), 13 B
    # per insertion (i32 col, i8 kind, i64 offset) + its bases, and clips.
    rid_bytes = 37
    store_bytes = n * (64 + rid_bytes) + 5 * n_dep + 13 * n_ins + ins_bases + clip_bases
    return {
        "mode": "align",
        "reads": n,
        "clusters": int(want.size),
        "membership_seconds": round(t1 - t0, 2),
        "consensus_seconds": round(t2 - t1, 2),
        "sequences_seconds": round(t3 - t2, 2),
        "align_seconds": round(t4 - t3, 2),
        "ms_per_read": round(1000 * (t4 - t3) / max(n, 1), 3),
        "departures_per_read": round(n_dep / max(n, 1), 3),
        "insertions_per_read": round(n_ins / max(n, 1), 3),
        "inserted_bases_per_read": round(ins_bases / max(n, 1), 3),
        "clip_bases_per_read": round(clip_bases / max(n, 1), 3),
        "unplaced": unplaced,
        "store_bytes_per_read": round(store_bytes / max(n, 1), 1),
        "peak_gb": round(_peak_gb(), 2),
    }


def mode_evidence(run: Path, n: int, seed: int) -> dict:
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        index_round,
        replay_template,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_columns,
    )

    r = _last_round(run)
    rd = run / "rounds" / f"r{r:02d}"
    cols = read_round_columns(rd)
    tids = np.unique(cols.column("template_id").to_numpy())
    rng = np.random.default_rng(seed)
    sample = rng.choice(tids, size=min(n, tids.size), replace=False)
    index = index_round(rd)
    times, verified = [], 0
    for tid in sample:
        t = time.perf_counter()
        rep = replay_template(run, r, int(tid), index=index)
        times.append(time.perf_counter() - t)
        verified += int(rep.verified)
    times = np.array(times)
    return {
        "mode": "evidence",
        "templates_with_candidates": int(tids.size),
        "sampled": int(sample.size),
        "verified": verified,
        "seconds_median": round(float(np.median(times)), 3),
        "seconds_mean": round(float(times.mean()), 3),
        "seconds_p90": round(float(np.percentile(times, 90)), 3),
        "seconds_max": round(float(times.max()), 3),
        "projected_cpu_hours_all": round(float(times.mean()) * tids.size / 3600, 2),
        "peak_gb": round(_peak_gb(), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["membership", "align", "evidence"])
    ap.add_argument("run", type=Path)
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.mode == "membership":
        out = mode_membership(a.run)
    elif a.mode == "align":
        out = mode_align(a.run, a.rows, a.offset)
    else:
        out = mode_evidence(a.run, a.n, a.seed)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
