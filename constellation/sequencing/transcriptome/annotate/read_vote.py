"""Which gene a cluster's reads were aligned to (feature set ``read_vote``).

The atlas's member reads (every read of the cluster: its own node's, those
the final merge absorbed and those the closing fold folded in) joined to a
genome-guided ``transcriptome align`` of the same reads, through its
``gene_assignments/`` (one row per alignment the align's filters kept and
its overlap step assigned to a gene: supplementary ones too, since the
align's ``primary_only`` filter is off by default). Only primary alignments
vote: those the align's ``alignments/`` marks secondary or supplementary
are dropped by ``alignment_id`` before the join (an align copied without
``alignments/`` cannot be filtered, and the report says so). Assignments
repeating a read window's gene are one; a member still paired with two
genes is ambiguous, never two votes. The join is
:func:`~constellation.sequencing.transcriptome.windows.join_on_windows`: on
``(read_id, window_start)`` where both sides name the window, on
``read_id`` alone where a read has exactly one row on each side, and not
at all for a read with several windows of unknown start (counted as
ambiguous).

Per cluster: the members, those found with a gene, those not found
(unaligned, filtered, or between genes: the align does not say which),
those ambiguous; the leading gene, its count and share of the found reads,
whether it is tied, and the runner-up. Ties go to the lower gene id.

Its validity is the join's own accounting, reported whole; the vote is
refused (:class:`ReadVoteRefused`) when fewer than ``min_found_fraction``
of the members in scope are found, which is what an align of other reads
gives. The atlas's and the align's demux directories are compared, and a
difference only warns (the same demux may sit at another path).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from constellation.annotation.schemas import HIT, NO_HIT
from constellation.sequencing.transcriptome.annotate.base import (
    ClusterFeatures,
    Descriptor,
    finish_table,
)
from constellation.sequencing.transcriptome.windows import join_on_windows

FEATURE_SET = "read_vote"
ADAPTER_VERSION = 2

#: Below this fraction of members found, the vote is refused.
DEFAULT_MIN_FOUND_FRACTION = 0.5

_MEMBER = "__read_vote_member"

_SOURCE = "atlas members joined to the align's gene_assignments"
_GENES = "the reference annotation's gene features"

DESCRIPTORS = (
    Descriptor(
        "n_members",
        "int32",
        "count",
        "reads of the cluster in the atlas",
        _SOURCE,
        reducer="sum",
    ),
    Descriptor(
        "n_found",
        "int32",
        "count",
        "members the align assigned to a gene",
        _SOURCE,
        reducer="sum",
    ),
    Descriptor(
        "n_unmatched",
        "int32",
        "count",
        "members with no gene assignment (unaligned, filtered, or not in a gene)",
        _SOURCE,
        reducer="sum",
    ),
    Descriptor(
        "n_ambiguous",
        "int32",
        "count",
        "members the join could not pair with one window",
        _SOURCE,
        reducer="sum",
    ),
    Descriptor(
        "n_genes", "int32", "count", "distinct genes among the found members", _SOURCE
    ),
    Descriptor(
        "leading_gene_id",
        "int64",
        "id",
        "the gene most found members were assigned to",
        _SOURCE,
    ),
    Descriptor(
        "leading_gene",
        "string",
        "label",
        "its name",
        _GENES,
        licence="NCBI RefSeq (public domain)",
    ),
    Descriptor(
        "leading_gene_biotype",
        "string",
        "label",
        "its biotype",
        _GENES,
        licence="NCBI RefSeq (public domain)",
    ),
    Descriptor(
        "leading_count", "int32", "count", "found members assigned to it", _SOURCE
    ),
    Descriptor(
        "leading_share", "float32", "fraction", "leading_count / n_found", _SOURCE
    ),
    Descriptor(
        "leading_tied", "bool", "flag", "the runner-up has as many reads", _SOURCE
    ),
    Descriptor(
        "runner_up_gene_id", "int64", "id", "the gene with the next most", _SOURCE
    ),
    Descriptor(
        "runner_up_gene",
        "string",
        "label",
        "its name",
        _GENES,
        licence="NCBI RefSeq (public domain)",
    ),
    Descriptor(
        "runner_up_count", "int32", "count", "found members assigned to it", _SOURCE
    ),
)


class ReadVoteRefused(ValueError):
    """The join found too few of the atlas's reads in the align for a vote
    to describe them."""

    def __init__(self, message: str, report: dict) -> None:
        super().__init__(message)
        self.report = report


def identity(
    *,
    min_found_fraction: float = DEFAULT_MIN_FOUND_FRACTION,
    inputs: dict | None = None,
) -> dict:
    return {
        "name": FEATURE_SET,
        "adapter_version": ADAPTER_VERSION,
        "min_found_fraction": float(min_found_fraction),
        "inputs": dict(inputs or {}),
    }


def gene_names(features: pa.Table) -> pa.Table:
    """``gene_id, name, biotype`` of a ``FEATURE_TABLE``'s genes (biotype
    from ``attributes_json``'s ``gene_biotype``, null where absent)."""
    genes = features.filter(pc.equal(features.column("type"), "gene"))
    attrs = (
        genes.column("attributes_json")
        if "attributes_json" in genes.column_names
        else None
    )
    if attrs is not None:
        biotype = pc.struct_field(
            pc.extract_regex(
                pc.fill_null(attrs.cast(pa.string()), ""),
                r'"gene_biotype"\s*:\s*"(?P<b>[^"]*)"',
            ),
            "b",
        )
    else:
        biotype = pa.nulls(genes.num_rows, pa.string())
    return pa.table(
        {
            "gene_id": genes.column("feature_id").cast(pa.int64()),
            "name": genes.column("name").cast(pa.string()),
            "biotype": biotype,
        }
    )


def compute_read_vote(
    members: pa.Table,
    assignments: pa.Table,
    *,
    genes: pa.Table | None = None,
    min_found_fraction: float = DEFAULT_MIN_FOUND_FRACTION,
) -> tuple[pa.Table, dict]:
    """The vote of ``members`` (``cluster_id, read_id[, window_start]``, one
    row per member window) against ``assignments`` (``read_id, gene_id[,
    window_start]``), with names from ``genes`` (:func:`gene_names`).

    Each member has at most one vote: assignments repeating a read
    window's gene count once, and a member the join pairs with two genes is
    ambiguous. ``n_found + n_unmatched + n_ambiguous == n_members``.

    Returns the feature table (one row per cluster of ``members``) and the
    join's accounting; raises :class:`ReadVoteRefused` below
    ``min_found_fraction``."""
    has_ws = "window_start" in members.column_names
    left_cols = ["cluster_id", "read_id"] + (["window_start"] if has_ws else [])
    right_cols = ["read_id", "gene_id"] + (
        ["window_start"] if "window_start" in assignments.column_names else []
    )
    left = members.select(left_cols).append_column(
        _MEMBER, pa.array(np.arange(members.num_rows, dtype=np.int64))
    )
    right = assignments.select(right_cols)
    n_assignments = right.num_rows
    # A gene repeated for one read window (a primary and a supplementary
    # alignment in one gene, say) is one assignment.
    right = right.group_by(right_cols, use_threads=False).aggregate([])
    join = join_on_windows(left, right, join_type="left outer")
    t = join.table

    cid_all = left.column("cluster_id").to_numpy()
    clusters, n_members = np.unique(cid_all, return_counts=True)
    m = clusters.size

    def per_cluster(ids: np.ndarray) -> np.ndarray:
        if ids.size == 0:
            return np.zeros(m, np.int64)
        return np.bincount(np.searchsorted(clusters, ids), minlength=m)

    # Per member: the rows the join gave it and the distinct genes on them.
    j_member = t.column(_MEMBER).to_numpy()
    j_gene = t.column("gene_id")
    valid = np.asarray(j_gene.is_valid().to_numpy(zero_copy_only=False))
    gene_v = j_gene.fill_null(-1).to_numpy()
    nm = members.num_rows
    rows_of = np.bincount(j_member, minlength=nm)
    pairs = np.unique(
        np.stack([j_member[valid], gene_v[valid]], axis=1).reshape(-1, 2), axis=0
    )
    genes_of = (
        np.bincount(pairs[:, 0], minlength=nm) if pairs.size else np.zeros(nm, np.int64)
    )
    one = genes_of == 1
    member_gene = np.full(nm, -1, np.int64)
    if pairs.size:
        single_pairs = pairs[one[pairs[:, 0]]]
        member_gene[single_pairs[:, 0]] = single_pairs[:, 1]
    conflicting = genes_of > 1
    joined = rows_of > 0
    unmatched = joined & (genes_of == 0)
    ambiguous = ~joined | conflicting

    member_cid = cid_all
    n_found = per_cluster(member_cid[one])
    n_unmatched = per_cluster(member_cid[unmatched])
    n_ambiguous = per_cluster(member_cid[ambiguous])
    if not np.array_equal(n_found + n_unmatched + n_ambiguous, n_members):
        raise AssertionError("read_vote: the members' accounting does not balance")

    total = int(n_members.sum())
    total_found = int(n_found.sum())
    report = {
        "n_members": total,
        "n_found": total_found,
        "n_unmatched": int(n_unmatched.sum()),
        "n_ambiguous": int(n_ambiguous.sum()),
        "n_conflicting": int(conflicting.sum()),
        "n_assignments": int(n_assignments),
        "n_assignments_repeated": int(n_assignments - right.num_rows),
        "n_by_window": int(join.n_by_window),
        "n_by_read_id": int(join.n_by_read_id),
        "n_left_ambiguous": int(join.n_left_ambiguous),
        "n_right_ambiguous": int(join.n_right_ambiguous),
        "keyed_by": join.keyed_by,
        "found_fraction": (total_found / total) if total else None,
        "min_found_fraction": float(min_found_fraction),
    }
    if total and total_found / total < min_found_fraction:
        raise ReadVoteRefused(
            f"the align holds a gene for {total_found:,} of the atlas's {total:,} "
            f"member reads in scope ({total_found / total:.1%}), below "
            f"{min_found_fraction:.0%}: is it an align of these reads?",
            report,
        )

    # Count (cluster, gene), then rank genes within each cluster by count,
    # ties to the lower gene id.
    votes = (
        pa.table(
            {
                "cluster_id": pa.array(member_cid[one], pa.int64()),
                "gene_id": pa.array(member_gene[one], pa.int64()),
            }
        )
        .group_by(["cluster_id", "gene_id"])
        .aggregate([([], "count_all")])
        .rename_columns(["cluster_id", "gene_id", "n"])
    )
    v_cid = votes.column("cluster_id").to_numpy()
    v_gene = votes.column("gene_id").to_numpy()
    v_n = votes.column("n").to_numpy()
    order = np.lexsort((v_gene, -v_n, v_cid))
    v_cid, v_gene, v_n = v_cid[order], v_gene[order], v_n[order]
    first = np.ones(v_cid.size, bool)
    first[1:] = v_cid[1:] != v_cid[:-1]
    second = np.zeros(v_cid.size, bool)
    second[1:] = first[:-1] & ~first[1:]

    lead_gene = np.full(m, -1, np.int64)
    lead_n = np.zeros(m, np.int64)
    run_gene = np.full(m, -1, np.int64)
    run_n = np.zeros(m, np.int64)
    pos = np.searchsorted(clusters, v_cid)
    lead_gene[pos[first]] = v_gene[first]
    lead_n[pos[first]] = v_n[first]
    run_gene[pos[second]] = v_gene[second]
    run_n[pos[second]] = v_n[second]
    n_genes = per_cluster(v_cid)
    has_runner = run_gene >= 0

    def name_of(ids: np.ndarray, column: str) -> pa.Array:
        if genes is None:
            return pa.nulls(m, pa.string())
        g = genes.column("gene_id").to_numpy()
        names = genes.column(column)
        order = np.argsort(g, kind="stable")
        gs = g[order]
        i = np.searchsorted(gs, ids)
        ic = np.clip(i, 0, max(gs.size - 1, 0))
        ok = (
            (ids >= 0) & (i < gs.size) & (gs[ic] == ids)
            if gs.size
            else np.zeros(m, bool)
        )
        taken = names.take(pa.array(order[ic])) if gs.size else pa.nulls(m, pa.string())
        return pc.if_else(pa.array(ok), taken, pa.scalar(None, pa.string()))

    hit = n_found > 0
    share = np.where(hit, lead_n / np.maximum(n_found, 1), 0.0)
    values = {
        "n_members": pa.array(n_members, pa.int32()),
        "n_found": pa.array(n_found, pa.int32()),
        "n_unmatched": pa.array(n_unmatched, pa.int32()),
        "n_ambiguous": pa.array(n_ambiguous, pa.int32()),
        "n_genes": pa.array(n_genes, pa.int32()),
        "leading_gene_id": pa.array(lead_gene, pa.int64()),
        "leading_gene": name_of(lead_gene, "name"),
        "leading_gene_biotype": name_of(lead_gene, "biotype"),
        "leading_count": pa.array(lead_n, pa.int32()),
        "leading_share": pa.array(share, pa.float32()),
        "leading_tied": pa.array(has_runner & (run_n == lead_n)),
        "runner_up_gene_id": pc.if_else(
            pa.array(has_runner),
            pa.array(run_gene, pa.int64()),
            pa.scalar(None, pa.int64()),
        ),
        "runner_up_gene": name_of(run_gene, "name"),
        "runner_up_count": pc.if_else(
            pa.array(has_runner),
            pa.array(run_n, pa.int32()),
            pa.scalar(None, pa.int32()),
        ),
    }
    state = pa.array(np.where(hit, HIT, NO_HIT), pa.string())
    table = finish_table(
        pa.array(clusters, pa.int64()),
        values,
        state,
        pa.nulls(m, pa.string()),
        DESCRIPTORS,
    )
    return table, report


def primary_assignments(
    assignments: pa.Table, alignments_dir: Path
) -> tuple[pa.Table, dict]:
    """``assignments`` less those of alignments ``alignments_dir`` (an
    align's ``alignments/``) marks secondary or supplementary, joined by
    ``alignment_id``; and what was done. Unfiltered, with the reason, where
    either side lacks what the filter needs."""
    n = assignments.num_rows
    if "alignment_id" not in assignments.column_names:
        return assignments, {
            "filtered_by": None,
            "reason": "its gene_assignments carry no alignment_id",
            "n_dropped": 0,
        }
    if not alignments_dir.is_dir():
        return assignments.drop_columns(["alignment_id"]), {
            "filtered_by": None,
            "reason": f"no {alignments_dir.name}/ beside its gene_assignments",
            "n_dropped": 0,
        }
    al = ds.dataset(alignments_dir)
    need = {"alignment_id", "is_secondary", "is_supplementary"}
    if not need <= set(al.schema.names):
        return assignments.drop_columns(["alignment_id"]), {
            "filtered_by": None,
            "reason": f"its {alignments_dir.name}/ lacks {sorted(need - set(al.schema.names))}",
            "n_dropped": 0,
        }
    # Only the non-primary ids are read: a small set beside every alignment.
    other = al.to_table(
        columns=["alignment_id"],
        filter=pc.field("is_secondary") | pc.field("is_supplementary"),
    ).column("alignment_id")
    drop = pc.is_in(
        assignments.column("alignment_id"), value_set=other.combine_chunks()
    )
    out = assignments.filter(pc.invert(drop)).drop_columns(["alignment_id"])
    return out, {
        "filtered_by": str(alignments_dir),
        "reason": None,
        "n_dropped": n - out.num_rows,
    }


def _same_dir(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return True
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return a == b


def read_vote(
    atlas,
    align_dir: Path | str,
    *,
    cluster_ids=None,
    features: Path | str | None = None,
    gene_assignments: Path | str | None = None,
    min_found_fraction: float = DEFAULT_MIN_FOUND_FRACTION,
) -> ClusterFeatures:
    """The ``read_vote`` of an atlas's clusters (all, or ``cluster_ids``)
    against the align in ``align_dir`` (its ``gene_assignments/``, or
    ``gene_assignments`` given), naming genes from ``features`` (a reference
    install's ``annotation/features.parquet``) when given."""
    align_dir = Path(align_dir)
    ga = Path(gene_assignments) if gene_assignments else align_dir / "gene_assignments"
    if not ga.exists():
        raise FileNotFoundError(
            f"{ga}: no gene_assignments (is {align_dir} a genome-guided align?)"
        )
    manifest_path = align_dir / "manifest.json"
    align_manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    )
    align_demux = align_manifest.get("demux_dir")
    atlas_demux = getattr(atlas.manifest, "demux_dir", None)
    if not _same_dir(atlas_demux, align_demux):
        warnings.warn(
            f"the atlas's demux directory ({atlas_demux}) is not the align's "
            f"({align_demux}); the join's accounting says whether they hold the same reads",
            stacklevel=2,
        )

    reads = atlas.store.reads
    cols = ["cluster_id", "read_id"] + (
        ["window_start"] if "window_start" in reads.column_names else []
    )
    members = reads.select(cols)
    if cluster_ids is not None:
        wanted = pa.array(np.unique(np.asarray(cluster_ids, dtype=np.int64)))
        members = members.filter(
            pc.is_in(members.column("cluster_id"), value_set=wanted)
        )
    dataset = ds.dataset(ga)
    want = [
        c
        for c in ("alignment_id", "read_id", "gene_id", "window_start")
        if c in dataset.schema.names
    ]
    assignments = dataset.to_table(columns=want)
    assignments, primary = primary_assignments(assignments, align_dir / "alignments")
    if primary["filtered_by"] is None:
        warnings.warn(
            f"{align_dir}: {primary['reason']}; supplementary alignments, if any, "
            "vote beside primary ones (a read window paired with two genes is "
            "counted ambiguous)",
            stacklevel=2,
        )
    genes = gene_names(pq.read_table(features)) if features else None
    table, report = compute_read_vote(
        members, assignments, genes=genes, min_found_fraction=min_found_fraction
    )
    report["primary"] = primary
    if cluster_ids is not None:
        # A cluster asked for with no member in the store is not silently dropped.
        missing = np.setdiff1d(
            np.asarray(wanted), table.column("cluster_id").to_numpy()
        )
        if missing.size:
            raise ValueError(
                f"{missing.size} cluster(s) asked for have no reads in the atlas, "
                f"e.g. {missing[:5].tolist()}"
            )
    inputs = {
        "align_dir": str(align_dir),
        "gene_assignments": str(ga),
        "align_created_at": align_manifest.get("created_at"),
        "reference_handle": align_manifest.get("reference_handle"),
        "features": str(features) if features else None,
    }
    report["demux_dirs"] = {"atlas": atlas_demux, "align": align_demux}
    out = ClusterFeatures(
        FEATURE_SET,
        table,
        DESCRIPTORS,
        identity(min_found_fraction=min_found_fraction, inputs=inputs),
        report,
    )
    report["states"] = out.state_counts()
    return out


__all__ = [
    "DEFAULT_MIN_FOUND_FRACTION",
    "DESCRIPTORS",
    "FEATURE_SET",
    "ReadVoteRefused",
    "compute_read_vote",
    "gene_names",
    "identity",
    "primary_assignments",
    "read_vote",
]
