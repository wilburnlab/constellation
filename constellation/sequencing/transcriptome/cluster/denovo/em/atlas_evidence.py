"""The M-step's evidence, put on each final cluster's consensus
(docs/plans/transcriptome-atlas.md, PR1 P6; C6).

The compact evidence a round writes (``mstep/columns``, ``mstep/covariance``)
is in the frame of the template the M-step refined: the columns of the
template's pooled plan. A cluster is one node of that template (or a
survivor rebuilt from several), so to draw the evidence on the cluster's
consensus each frame column must be mapped to a consensus column. Only the
M-step's own state holds that mapping (each child's ``cons_of_frame`` and
node span), so the templates that left evidence and parented a final cluster
are replayed — a batch replay: the round's assignment rows read once and
sorted by template (bounded, by buckets), each template refined on a fork
pool unit by unit, and each replay verified against what the round stored
before its mapping is used. Where it does not verify (or raises), the stored
evidence is mapped by aligning the template's sequence to the cluster's
consensus instead, and every record says which mapping it got.

The evidence describes the parent template's sample — every read it had in
its last round, siblings included, its PWM built from ``n_members_used`` of
them — not the cluster's own reads; ``evidence/clusters.arrow`` says so for
each cluster, and the browser labels it "M-step evidence (round r, template
T, n reads)".
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.core.stages import input_identity, read_json, write_json
from constellation.sequencing.transcriptome.atlas.schemas import (
    ATLAS_EVIDENCE_ARC_TABLE,
    ATLAS_EVIDENCE_CLUSTER_TABLE,
    ATLAS_EVIDENCE_COLUMN_TABLE,
    EVIDENCE_ARCS_FILE,
    EVIDENCE_CLUSTERS_FILE,
    EVIDENCE_COLUMNS_FILE,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
    BUCKET_BYTES,
    AtlasBuildError,
)

#: Bump when what the evidence stage writes, or how it maps, changes.
#: 2: columns mapped by the anchored aligner (W1), the round's own values
#: kept (W5), a float-drift replay's own mapping, provenance per record.
EVIDENCE_VERSION = 2
#: Bytes of an assignment row's worker columns (a CIGAR is most of it), for
#: sizing the sort's buckets.
ASSIGNMENT_ROW_BYTES = 400

_STAMP = "stamp.json"

#: The covariance columns the mapping reads, for a unit that wrote none.
_EMPTY_COVARIANCE = pa.schema(
    [
        ("template_id", pa.int64()),
        ("u_frame_col", pa.int32()),
        ("v_frame_col", pa.int32()),
        ("self_edge", pa.bool_()),
        ("n11", pa.int64()),
        ("n", pa.int64()),
        ("phi", pa.float64()),
        ("log_odds", pa.float64()),
        ("p_value", pa.float64()),
    ]
).empty_table()


# ── mapping frame columns onto a consensus ────────────────────────────


def col_map(query: str, ref: str) -> np.ndarray:
    """Per column of ``ref``, the column of ``query`` it aligns to, or -1
    where ``query`` lacks it.

    The E-step's anchored aligner (``realign.align_finalist``), the shorter
    sequence placed infix into the longer, anchor-trimmed and its ends
    re-extended and score-trimmed: a consensus covering part of its template
    lands on its own span. A global unit-cost alignment spread matches into
    the overhangs and put the columns near a node's ends in the wrong place
    (review of 2026-12-07, W1)."""
    from constellation.sequencing.transcriptome.cluster.denovo._cigar import parse_cigar
    from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
        align_finalist,
    )

    out = np.full(len(ref), -1, dtype=np.int64)
    if not query or not ref:
        return out
    swap = len(query) > len(ref)
    short, long_ = (ref, query) if swap else (query, ref)
    hit = align_finalist(
        short, long_, q_start=0, q_end=len(short), t_start=0, t_end=len(long_)
    )
    if hit is None:
        return out
    q, t = hit.q_start, hit.t_start
    for n, op in parse_cigar(hit.cigar):
        if op in "=XM":
            s_cols = np.arange(q, q + n)
            l_cols = np.arange(t, t + n)
            if swap:  # short is ref, long is query
                out[s_cols] = l_cols
            else:
                out[l_cols] = s_cols
            q += n
            t += n
        elif op == "D":  # the long sequence's columns, absent from the short
            t += n
        elif op == "I":
            q += n
    return out


def _statuses(col: np.ndarray, insertion: np.ndarray) -> list[str]:
    return [
        "insertion" if ins else ("mapped" if c >= 0 else "outside")
        for c, ins in zip(col.tolist(), insertion.tolist())
    ]


def _frame_mapping(cres, lo: int, hi: int, frame_cols: np.ndarray):
    """``(col, insertion)`` per frame column from a node's own mapping."""
    cof = np.asarray(cres.cons_of_frame, dtype=np.int64)
    fc = np.asarray(frame_cols, dtype=np.int64)
    at = cof[np.clip(fc, 0, max(cof.size - 1, 0))] if cof.size else np.full(fc.size, -1)
    at = np.where((fc >= 0) & (fc < cof.size), at, -1)
    col = np.where((at >= lo) & (at < hi), at - lo, -1)
    return col, at < 0


def map_evidence(
    columns: pa.Table,
    arcs: pa.Table,
    *,
    cluster_consensus: str,
    child: tuple | None,
    template_sequence: str | None,
) -> tuple[pa.Table, pa.Table, str]:
    """One template's evidence put on one cluster's consensus: ``child`` is
    the replayed node ``(cres, lo, hi)`` (None when the replay is not to be
    used), else ``template_sequence`` is aligned to the consensus. Returns
    the column rows, the arc rows (without ``cluster_id``) and the mapping."""
    fc = columns.column("frame_col").to_numpy(zero_copy_only=False).astype(np.int64)
    tc = columns.column("template_col").to_numpy(zero_copy_only=False).astype(np.int64)
    u = arcs.column("u_frame_col").to_numpy(zero_copy_only=False).astype(np.int64)
    v = arcs.column("v_frame_col").to_numpy(zero_copy_only=False).astype(np.int64)
    # An arc's ends are candidate columns: their template columns are the
    # columns table's.
    t_of = dict(zip(fc.tolist(), tc.tolist()))
    u_t = np.array([t_of.get(int(x), -1) for x in u], np.int64)
    v_t = np.array([t_of.get(int(x), -1) for x in v], np.int64)
    if child is not None:
        cres, lo, hi = child
        node = str(cres.consensus)[lo:hi]
        compose = (
            None if node == cluster_consensus else col_map(cluster_consensus, node)
        )
        mapping = "replay" if compose is None else "replay+aligned"

        def place(frame: np.ndarray):
            col, ins = _frame_mapping(cres, lo, hi, frame)
            if compose is not None:
                col = np.where(
                    col >= 0, compose[np.clip(col, 0, max(compose.size - 1, 0))], -1
                )
            return col, ins

        col, ins = place(fc)
        u_col, u_ins = place(u)
        v_col, v_ins = place(v)
    else:
        mapping = "aligned"
        m = col_map(cluster_consensus, template_sequence or "")

        def by_template(t: np.ndarray):
            ok = (t >= 0) & (t < m.size)
            return np.where(ok, m[np.clip(t, 0, max(m.size - 1, 0))], -1), t < 0

        col, ins = by_template(tc)
        u_col, u_ins = by_template(u_t)
        v_col, v_ins = by_template(v_t)

    def opt(c: np.ndarray) -> pa.Array:
        return pa.array(c.astype(np.int32), mask=c < 0)

    out_cols = pa.table(
        {
            "col": opt(col),
            "status": pa.array(_statuses(col, ins), pa.string()),
            **{
                f.name: (
                    columns.column(f.name).cast(f.type)
                    if f.name in columns.column_names
                    else pa.nulls(
                        columns.num_rows, f.type
                    )  # a run from before the column
                )
                for f in ATLAS_EVIDENCE_COLUMN_TABLE
                if f.name not in ("cluster_id", "col", "status")
            },
        }
    )
    below = (
        arcs.column("below_linkage").cast(pa.bool_())
        if "below_linkage" in arcs.column_names
        else pa.nulls(arcs.num_rows, pa.bool_())
    )
    out_arcs = pa.table(
        {
            "u_col": opt(u_col),
            "v_col": opt(v_col),
            "u_status": pa.array(_statuses(u_col, u_ins), pa.string()),
            "v_status": pa.array(_statuses(v_col, v_ins), pa.string()),
            "u_frame_col": arcs.column("u_frame_col").cast(pa.int32()),
            "v_frame_col": arcs.column("v_frame_col").cast(pa.int32()),
            "u_template_col": opt(u_t),
            "v_template_col": opt(v_t),
            "self_edge": arcs.column("self_edge").cast(pa.bool_()),
            "n11": arcs.column("n11").cast(pa.int64()),
            "n": arcs.column("n").cast(pa.int64()),
            "phi": arcs.column("phi").cast(pa.float64()),
            "log_odds": arcs.column("log_odds").cast(pa.float64()),
            "p_value": arcs.column("p_value").cast(pa.float64()),
            "below_linkage": below,
        }
    )
    return out_cols, out_arcs, mapping


# ── what to replay ────────────────────────────────────────────────────


def evidence_templates(round_dir: Path) -> np.ndarray:
    """Ids of the templates that left compact column evidence, read from the
    shards the round recorded (``round_io.round_mstep_shards``), never a glob
    that would take an earlier attempt's (review of 2026-12-07, W3)."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        round_mstep_shards,
    )

    if not (Path(round_dir) / "mstep" / "columns").is_dir():
        return np.empty(0, np.int64)
    shards = round_mstep_shards(Path(round_dir), "columns")
    if not shards:
        return np.empty(0, np.int64)
    ids = [
        pq.read_table(f, columns=["template_id"]).column(0).to_numpy() for f in shards
    ]
    return np.unique(np.concatenate(ids).astype(np.int64))


def evidence_inputs(run_dir: Path, round_index: int) -> dict:
    """What the evidence stage depends on (C4)."""
    from constellation.core.stages import file_sha256

    run_dir = Path(run_dir)
    rd = run_dir / "rounds" / f"r{int(round_index):02d}"
    dirs = [
        rd / "assignments",
        *(
            rd / "mstep" / k
            for k in (
                "columns",
                "covariance",
                "templates",
                "nodes",
                "node_membership",
                "reads",
            )
        ),
    ]
    shards = input_identity(
        p for d in dirs if d.exists() for p in sorted(d.glob("*.parquet"))
    )
    params = read_json(rd / "params.json")
    params = params if isinstance(params, dict) else {}
    return {
        "round": int(round_index),
        "corpus": params.get("corpus_digest")
        or _within(input_identity([run_dir / "corpus" / "reads.arrow"]), run_dir),
        "templates": _within(
            input_identity([rd / "templates" / "templates.arrow"]), run_dir
        ),
        "shards": _within(shards, run_dir),
        "files": {
            name: file_sha256(run_dir / name) if (run_dir / name).exists() else None
            for name in ("clusters.parquet", "cluster_nodes.parquet")
        },
        "params": file_sha256(rd / "params.json")
        if (rd / "params.json").exists()
        else None,
        "version": EVIDENCE_VERSION,
    }


def _within(identities: list[str], run_dir: Path) -> list[str]:
    """File identities relative to the run, so a moved run is the same run."""
    return [x.replace(str(Path(run_dir)), "<run>") for x in identities]


def _targets(run_dir: Path, round_index: int):
    """The clusters whose node's parent template left evidence, with each
    template's record and unit."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        cluster_node_map,
        index_round,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.round_io import (
        read_round_templates,
    )

    rd = Path(run_dir) / "rounds" / f"r{int(round_index):02d}"
    tids = evidence_templates(rd)
    cn = cluster_node_map(run_dir).select(
        ["cluster_id", "parent_template_id", "haplotype_id", "rebuilt"]
    )
    cn = cn.filter(
        pc.is_in(cn.column("parent_template_id"), pa.array(tids, pa.int64()))
    )
    if cn.num_rows == 0:
        # No evidence to map (a run from before compact evidence, or one whose
        # templates split on nothing): an empty stage, whatever else the
        # round recorded.
        return cn, None, np.empty(0, np.int64)
    rec = read_round_templates(rd)
    if rec is None:
        raise AtlasBuildError(
            f"{rd.name}: compact evidence without an M-step template record"
        )
    rec = rec.filter(
        pc.is_in(
            rec.column("template_id"),
            pa.array(np.unique(cn.column("parent_template_id").to_numpy()), pa.int64()),
        )
    ).sort_by("template_row")
    index = index_round(rd)
    t_ids = rec.column("template_id").to_numpy().astype(np.int64)
    first = np.searchsorted(index.node_parent, t_ids)
    if t_ids.size and not np.array_equal(
        index.node_parent[np.minimum(first, index.node_parent.size - 1)], t_ids
    ):
        raise AtlasBuildError(f"{rd.name}: an evidence template emitted no node")
    units = index.node_unit[first].astype(np.int64)
    return cn.sort_by("cluster_id"), rec, units


def _consensus_of(run_dir: Path, ids: np.ndarray) -> dict[int, str]:
    """The consensus of each of ``ids`` (clusters.parquet streamed)."""
    want = set(int(i) for i in ids.tolist())
    out: dict[int, str] = {}
    pf = pq.ParquetFile(Path(run_dir) / "clusters.parquet")
    for batch in pf.iter_batches(
        batch_size=65_536, columns=["cluster_id", "consensus_sequence"]
    ):
        idb = batch.column(0).to_numpy()
        hit = np.flatnonzero(np.isin(idb, ids))
        if hit.size:
            seqs = batch.column(1).take(pa.array(hit)).to_pylist()
            for i, s in zip(idb[hit].tolist(), seqs):
                if i in want:
                    out[int(i)] = s or ""
    return out


# ── the round's assignments, sorted by template ───────────────────────


def sort_assignments(
    round_dir: Path,
    template_rows: np.ndarray,
    n_assigned: np.ndarray,
    work: Path,
    key: str,
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    """The assignment rows of ``template_rows`` (sorted), in the order the
    M-step met them — the shards in order, then a stable sort on
    ``template_row`` — as one memory-mapped file; returns it with each
    template row's ``[lo, hi)``. Bounded: rows go to template-row buckets of
    about ``BUCKET_BYTES`` as each shard is read, and a bucket at a time is
    sorted."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        MSTEP_WORKER_COLUMNS,
    )

    work.mkdir(parents=True, exist_ok=True)
    out = work / "assignments.arrow"
    stamp_path = work / _STAMP
    stamp = read_json(stamp_path) if out.exists() else None
    if isinstance(stamp, dict):
        if stamp.get("key") == key and stamp.get("bytes") == out.stat().st_size:
            got = (
                np.asarray(stamp["rows"], np.int64),
                np.asarray(stamp["lo"], np.int64),
                np.asarray(stamp["hi"], np.int64),
            )
            return out, *got
    stamp_path.unlink(missing_ok=True)
    rows = np.asarray(template_rows, np.int64)
    sizes = np.asarray(n_assigned, np.int64) * ASSIGNMENT_ROW_BYTES
    n_b = max(1, math.ceil(int(sizes.sum()) / BUCKET_BYTES))
    before = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    bucket_of = np.minimum((before * n_b) // max(int(sizes.sum()), 1), n_b - 1)
    buckets = work / "buckets"
    if buckets.exists():
        shutil.rmtree(buckets)
    files = sorted((Path(round_dir) / "assignments").glob("part-*.parquet"))
    wanted = pa.array(rows, pa.int64())
    for s, f in enumerate(files):
        names = set(pq.read_schema(f).names)
        t = pq.read_table(f, columns=[c for c in MSTEP_WORKER_COLUMNS if c in names])
        t = t.filter(pc.is_in(t.column("template_row").cast(pa.int64()), wanted))
        if t.num_rows == 0:
            continue
        tr = t.column("template_row").to_numpy().astype(np.int64)
        b_of = bucket_of[np.searchsorted(rows, tr)]
        for b in np.unique(b_of).tolist():
            d = buckets / f"b{b:04d}"
            d.mkdir(parents=True, exist_ok=True)
            part = t.filter(pa.array(b_of == b))
            with (
                pa.OSFile(str(d / f"s{s:05d}.arrow"), "wb") as sink,
                pa.ipc.new_file(sink, part.schema) as w,
            ):
                w.write_table(part)
    lo = np.zeros(rows.size, np.int64)
    hi = np.zeros(rows.size, np.int64)
    at = 0
    writer = None
    sink = None
    tmp = out.with_suffix(".tmp")
    try:
        for b in range(n_b):
            d = buckets / f"b{b:04d}"
            if not d.exists():
                continue
            parts = [
                pa.ipc.open_file(pa.memory_map(str(p), "r")).read_all()
                for p in sorted(d.glob("s*.arrow"))
            ]
            t = pa.concat_tables(parts, promote_options="default").combine_chunks()
            # Stable: within a template, the shards' order is kept.
            t = t.take(
                pc.sort_indices(
                    t.select(["template_row"]),
                    sort_keys=[("template_row", "ascending")],
                )
            )
            if writer is None:
                sink = pa.OSFile(str(tmp), "wb")
                writer = pa.ipc.new_file(sink, t.schema)
            writer.write_table(t)
            tr = t.column("template_row").to_numpy().astype(np.int64)
            starts = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1]])
            ends = np.r_[starts[1:], tr.size]
            k = np.searchsorted(rows, tr[starts])
            lo[k] = at + starts
            hi[k] = at + ends
            at += t.num_rows
            del t, parts
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()
    if writer is None:
        raise AtlasBuildError("no assignment rows for the evidence templates")
    tmp.replace(out)
    shutil.rmtree(buckets, ignore_errors=True)
    write_json(
        stamp_path,
        {
            "key": key,
            "bytes": out.stat().st_size,
            "rows": rows.tolist(),
            "lo": lo.tolist(),
            "hi": hi.tolist(),
        },
    )
    return out, rows, lo, hi


# ── the replay, unit by unit ──────────────────────────────────────────

_SORTED: dict = {}


def _sorted_table(path: str) -> pa.Table:
    st = Path(path).stat()
    key = (path, st.st_mtime_ns, st.st_size)
    got = _SORTED.get(key)
    if got is None:
        _SORTED.clear()
        got = _SORTED[key] = pa.ipc.open_file(pa.memory_map(path, "r")).read_all()
    return got


def replay_unit(
    run_dir: str,
    round_index: int,
    unit: int,
    assignments: str,
    templates: list[dict],
    out_dir: str,
    key: str,
) -> dict:
    """Replay the evidence templates of one M-step unit, verify each, and
    put its evidence on each of its final clusters. Writes the unit's rows
    (and a stamp, last) under ``out_dir``. Module-level, for the fork pool;
    no torch below here."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
        _reads,
        _templates,
        refine_one_template,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        index_round,
        round_params,
        verify_result,
    )

    out = Path(out_dir) / f"u{int(unit):05d}"
    stamp = read_json(out / _STAMP)
    if (
        isinstance(stamp, dict)
        and stamp.get("key") == key
        and all(
            (out / n).is_file()
            for n in ("columns.arrow", "arcs.arrow", "clusters.json")
        )
    ):
        return {**stamp, "reused": True}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    run = Path(run_dir)
    rd = run / "rounds" / f"r{int(round_index):02d}"
    index = index_round(rd)
    params, _em, _source = round_params(run, round_index)
    reads = _reads(str(run / "corpus" / "reads.arrow"))
    store = _templates(str(rd / "templates" / "templates.arrow"))
    table = _sorted_table(assignments)

    col_parts, arc_parts, cl_rows = [], [], []
    counts = {"verified": 0, "float_drift": 0, "unverified": 0, "raised": 0}
    unit_cols = index.unit_table("columns", unit)
    unit_cov = index.unit_table("covariance", unit)
    for t in templates:
        tid, row = int(t["template_id"]), int(t["template_row"])
        # Matched: the replay made the round's nodes, membership, record and
        # evidence (floats within FLOAT_RTOL, or beyond it and nothing else),
        # so its own frame-to-consensus mapping is the round's.
        result, matched, detail = None, False, None
        try:
            rows = table.slice(
                int(t["lo"]), int(t["hi"]) - int(t["lo"])
            ).combine_chunks()
            result = refine_one_template(
                rows,
                reads,
                store,
                row,
                params,
                round_index=int(round_index),
                evidence="full",
                on_error="raise",
            )
            notes: list[str] = []
            mismatch = verify_result(index, tid, result, notes)
            if not mismatch:
                matched = True
                detail = notes[0] if notes else None
                counts["verified"] += 1
            elif not verify_result(index, tid, result, [], float_rtol=math.inf):
                matched = True
                detail = "float_drift: " + "; ".join(mismatch[:3])
                counts["float_drift"] += 1
            else:
                detail = "; ".join(mismatch[:3])
                counts["unverified"] += 1
        except Exception as exc:  # a failed replay falls back; the record says why
            detail = f"{type(exc).__name__}: {exc}"[:500]
            counts["raised"] += 1
        children = {}
        if matched and result is not None and result.internals is not None:
            children = {
                int(h): (cres, int(lo), int(hi))
                for h, cres, lo, hi in result.internals.children
            }
        # The values are the round's, never the replay's recomputed ones (W5).
        ev_cols = unit_cols.filter(pc.equal(unit_cols.column("template_id"), tid))
        ev_arcs = (
            unit_cov.filter(pc.equal(unit_cov.column("template_id"), tid))
            if unit_cov is not None
            else _EMPTY_COVARIANCE
        )
        template_seq = None
        for c in t["clusters"]:
            child = children.get(int(c["haplotype_id"]))
            c_detail = detail
            if child is None:
                if matched:
                    c_detail = (
                        f"no node {c['haplotype_id']} in the replay"
                        if children
                        else "the replay kept no node mapping (the kernel fell back)"
                    )
                if template_seq is None:
                    template_seq = store.sequence(row)
            cols, arcs, mapping = map_evidence(
                ev_cols,
                ev_arcs,
                cluster_consensus=c["consensus"],
                child=child,
                template_sequence=template_seq if child is None else None,
            )
            cid = int(c["cluster_id"])
            col_parts.append(
                cols.add_column(
                    0, "cluster_id", pa.array(np.full(cols.num_rows, cid, np.int64))
                )
            )
            arc_parts.append(
                arcs.add_column(
                    0, "cluster_id", pa.array(np.full(arcs.num_rows, cid, np.int64))
                )
            )
            cl_rows.append(
                {
                    "cluster_id": cid,
                    "source_round": int(round_index),
                    "source_template_id": tid,
                    "haplotype_id": int(c["haplotype_id"]),
                    "n_assigned": int(t["n_assigned"]),
                    "n_members_used": int(t["n_members_used"]),
                    "subsample_fraction": float(t["subsample_fraction"]),
                    "replay_verified": child is not None,
                    "mapping": mapping,
                    "detail": c_detail,
                    "n_columns": cols.num_rows,
                    "n_arcs": arcs.num_rows,
                }
            )
    sizes = {}
    for name, parts, schema in (
        ("columns", col_parts, ATLAS_EVIDENCE_COLUMN_TABLE),
        ("arcs", arc_parts, ATLAS_EVIDENCE_ARC_TABLE),
    ):
        tab = (
            pa.concat_tables([p.select(schema.names).cast(schema) for p in parts])
            if parts
            else schema.empty_table()
        )
        with (
            pa.OSFile(str(out / f"{name}.arrow"), "wb") as sink,
            pa.ipc.new_file(sink, schema) as w,
        ):
            w.write_table(tab)
        sizes[name] = tab.num_rows
    write_json(out / "clusters.json", cl_rows)
    stamp = {"key": key, "counts": counts, "rows": sizes}
    write_json(out / _STAMP, stamp)
    return {**stamp, "reused": False}


# ── the stage ─────────────────────────────────────────────────────────


def build_evidence(
    run_dir: Path,
    out: Path,
    *,
    work: Path,
    key: str,
    threads: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """``evidence/`` of a revision: the columns, arcs and per-cluster
    provenance (C6), sorted by cluster id."""
    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas_build import (
        last_round,
    )
    from constellation.sequencing.transcriptome.cluster.denovo.em.pool import imap_fork
    from constellation.sequencing.transcriptome.cluster.denovo.em.replay import (
        index_round,
    )

    say = progress or (lambda _m: None)
    run_dir = Path(run_dir)
    r = last_round(run_dir)
    rd = run_dir / "rounds" / f"r{r:02d}"
    index_round(rd)  # built once here; the forked workers inherit it
    targets, rec, units = _targets(run_dir, r)
    directory = out / "evidence"
    directory.mkdir(parents=True, exist_ok=True)
    if targets.num_rows == 0:
        for name, schema in (
            (EVIDENCE_COLUMNS_FILE, ATLAS_EVIDENCE_COLUMN_TABLE),
            (EVIDENCE_ARCS_FILE, ATLAS_EVIDENCE_ARC_TABLE),
            (EVIDENCE_CLUSTERS_FILE, ATLAS_EVIDENCE_CLUSTER_TABLE),
        ):
            _write(directory / name, schema.empty_table())
        return {"clusters": 0, "templates": 0}
    say(f"evidence: {rec.num_rows:,} templates parent {targets.num_rows:,} clusters")
    cons = _consensus_of(run_dir, targets.column("cluster_id").to_numpy())
    t_rows = rec.column("template_row").to_numpy().astype(np.int64)
    sorted_path, rows, lo, hi = sort_assignments(
        rd, t_rows, rec.column("n_assigned").to_numpy(), work / "assignments", key
    )
    say("evidence: assignments sorted by template")
    by_parent: dict[int, list[dict]] = {}
    for c in targets.to_pylist():
        by_parent.setdefault(int(c["parent_template_id"]), []).append(
            {
                "cluster_id": int(c["cluster_id"]),
                "haplotype_id": int(c["haplotype_id"]),
                "consensus": cons.get(int(c["cluster_id"]), ""),
            }
        )
    per_unit: dict[int, list[dict]] = {}
    for i, t in enumerate(rec.to_pylist()):
        k = int(np.searchsorted(rows, int(t["template_row"])))
        per_unit.setdefault(int(units[i]), []).append(
            {
                "template_id": int(t["template_id"]),
                "template_row": int(t["template_row"]),
                "lo": int(lo[k]),
                "hi": int(hi[k]),
                "n_assigned": int(t["n_assigned"]),
                "n_members_used": int(t["n_members_used"]),
                "subsample_fraction": float(t["subsample_fraction"]),
                "clusters": by_parent.get(int(t["template_id"]), []),
            }
        )
    unit_dir = work / "units"
    calls = [
        ((str(run_dir), r, u, str(sorted_path), ts, str(unit_dir), key), {})
        for u, ts in sorted(per_unit.items())
    ]
    counts = {"verified": 0, "float_drift": 0, "unverified": 0, "raised": 0}
    for n, got in enumerate(imap_fork(replay_unit, calls, threads)):
        for k_, v in got["counts"].items():
            counts[k_] += int(v)
        if (n + 1) % 50 == 0 or n + 1 == len(calls):
            say(f"evidence: {n + 1}/{len(calls)} units replayed")

    # Gather, sort by cluster, and give each cluster its row ranges.
    cols = []
    arcs = []
    cl = []
    for u in sorted(per_unit):
        d = unit_dir / f"u{u:05d}"
        cols.append(
            pa.ipc.open_file(pa.memory_map(str(d / "columns.arrow"))).read_all()
        )
        arcs.append(pa.ipc.open_file(pa.memory_map(str(d / "arcs.arrow"))).read_all())
        cl.extend(json.loads((d / "clusters.json").read_text()))
    _SORTED.clear()  # the sorted assignments' map; the work is removed later
    col_t = pa.concat_tables(cols).sort_by(
        [("cluster_id", "ascending"), ("frame_col", "ascending")]
    )
    arc_t = pa.concat_tables(arcs).sort_by(
        [
            ("cluster_id", "ascending"),
            ("u_frame_col", "ascending"),
            ("v_frame_col", "ascending"),
        ]
    )
    cl.sort(key=lambda x: x["cluster_id"])
    ids = np.array([x["cluster_id"] for x in cl], np.int64)
    c_ids = col_t.column("cluster_id").to_numpy()
    a_ids = arc_t.column("cluster_id").to_numpy()
    for x, clo, chi, alo, ahi in zip(
        cl,
        np.searchsorted(c_ids, ids, "left"),
        np.searchsorted(c_ids, ids, "right"),
        np.searchsorted(a_ids, ids, "left"),
        np.searchsorted(a_ids, ids, "right"),
    ):
        x.update(col_lo=int(clo), col_hi=int(chi), arc_lo=int(alo), arc_hi=int(ahi))
        x.pop("n_columns", None)
        x.pop("n_arcs", None)
    _write(directory / EVIDENCE_COLUMNS_FILE, col_t)
    _write(directory / EVIDENCE_ARCS_FILE, arc_t)
    _write(
        directory / EVIDENCE_CLUSTERS_FILE,
        pa.Table.from_pylist(cl, schema=ATLAS_EVIDENCE_CLUSTER_TABLE),
    )
    mappings: dict[str, int] = {}
    for x in cl:
        mappings[x["mapping"]] = mappings.get(x["mapping"], 0) + 1
    return {
        "round": r,
        "templates": rec.num_rows,
        "clusters": len(cl),
        "columns": col_t.num_rows,
        "arcs": arc_t.num_rows,
        "replays": counts,
        "mappings": mappings,
    }


def _write(path: Path, table: pa.Table) -> None:
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
        w.write_table(table.combine_chunks())


__all__ = [
    "EVIDENCE_VERSION",
    "build_evidence",
    "col_map",
    "evidence_inputs",
    "evidence_templates",
    "map_evidence",
    "replay_unit",
    "sort_assignments",
]
