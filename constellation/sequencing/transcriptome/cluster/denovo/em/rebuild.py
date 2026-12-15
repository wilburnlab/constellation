"""The final merge's consensus rebuild: one pooled PWM per survivor.

Between rounds a merge keeps the deepest member and the next M-step rebuilds
its consensus from the union of the reads. The final merge has no M-step
after it, so for a while it was held to EXACT pairs and kept the longest
member's own consensus and ORF. Measured at 9.4M reads that left 7-13k
round-6 splits unmerged, and the longest member was the wrong form more
often than the deepest (its start overshot the annotated TSS in 41% of 914
groups against 24%; ledger #52, #55). So the final merge now follows the
run's edit cap, keeps the deepest member, and does here what the next
M-step would have done: every read of every node in the group is aligned to
the survivor's consensus and one consensus is built from the pool — the
M-step's own kernel, without the split — with the ORF called on that.

The reads are RE-ALIGNED rather than carried over by offset. Over the shared
span the members agree to within ``merge_max_edits``, so an absorbed node's
alignments would transfer to the survivor almost everywhere; "almost" is an
alignment that is wrong at exactly the columns the merge tolerated, and the
E-step's edlib aligner (:func:`~.realign.align_finalist`) gives the exact
answer at the cost of one infix alignment per read, over a few thousand
groups.

Workers open the corpus themselves by path, as the M-step's do; what crosses
the fork is one survivor's consensus and its read rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.sequencing.transcriptome.cluster.denovo.consensus import (
    MemberSpec,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep import (
    pooled_node,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.mstep_pool import (
    MStepParams,
    _reads,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.pool import imap_fork
from constellation.sequencing.transcriptome.cluster.denovo.em.realign import (
    align_finalist,
)
from constellation.sequencing.transcriptome.cluster.denovo.em.scheduler import (
    MIN_PLACED_FRACTION,
    extent_ok,
    floor_per_read,
    placed_enough,
)

#: The node columns a rebuild rewrites. ``n_reads`` and ``node_weight`` are
#: the merge's (summed over the group) and are not touched.
REBUILT_COLUMNS: tuple[str, ...] = (
    "consensus",
    "protein",
    "orf_start",
    "orf_end",
    "n_inserted_columns",
    "n_extended_5p",
    "n_extended_3p",
    "n_trimmed_5p",
    "n_trimmed_3p",
    "n_members_used",
    "subsample_fraction",
)

#: Rebuilds submitted and not yet collected, per worker.
_IN_FLIGHT = 4

#: A placement must cover this fraction of whichever is shorter, the read or
#: the survivor: the whole read is placed infix with no chain, and a read
#: from the wrong group can place a handful of bases somewhere by chance at
#: identity 1.0. The E-step's two-pass reducer applies the same guard
#: (:data:`~.scheduler.MIN_PLACED_FRACTION`), so a read the rebuild pools is
#: one the E-step could have admitted.
_MIN_PLACED_FRACTION = MIN_PLACED_FRACTION


@dataclass(frozen=True, slots=True)
class Verdict:
    """What the final rebuild's admission rules say of one alignment of a
    read to a consensus: each rule judged on its own, so a caller that keeps
    a refused read (the atlas) can say which rules refused it."""

    #: ``n_match / aln_len`` under the read's floor.
    below_floor: bool
    #: Placed over less than half of the shorter of read and consensus.
    under_placed: bool
    #: An end beyond the tolerance; ``None`` when no tolerance was given (a
    #: run from before the extent rule), so extent was not judged.
    extent_refused: bool | None

    @property
    def admitted(self) -> bool:
        return not (self.below_floor or self.under_placed or self.extent_refused)


def judge_placement(
    hit,
    read_len: int,
    cons_len: int,
    *,
    identity_floor: float,
    end_tolerance: int | None,
) -> Verdict:
    """:class:`Verdict` of ``hit`` (a :class:`~.realign.Finalist` with
    ``aln_len > 0``) of a read of ``read_len`` on a consensus of
    ``cons_len``: the identity floor, the placement guard
    (``scheduler.placed_enough``) and the E-step's extent rule
    (``scheduler.extent_ok``)."""
    return Verdict(
        below_floor=hit.n_match / hit.aln_len < identity_floor,
        under_placed=not placed_enough(
            hit.q_start,
            hit.q_end,
            hit.t_start,
            hit.t_end,
            read_len,
            cons_len,
            fraction=_MIN_PLACED_FRACTION,
        ),
        extent_refused=(
            None
            if end_tolerance is None
            else not extent_ok(
                hit.q_start,
                hit.q_end,
                read_len,
                hit.t_start,
                hit.t_end,
                cons_len,
                tolerance=end_tolerance,
            )
        ),
    )


def align_to_survivor(
    read: str,
    consensus: str,
    *,
    identity_floor: float,
    end_tolerance: int | None = None,
    why: list | None = None,
):
    """``(cigar, t_start, q_start)`` of ``read`` on ``consensus``, or ``None``
    below the floor, placed over less than half of the shorter of the two,
    or not placed at all. The E-step's aligner, run with no chain to guide
    it: the whole read is placed infix, anchor-trimmed, extended at both
    ends and score-trimmed, exactly as a shortlisted read is in a
    ``--estep-aligner edlib`` round. ``why`` (a list) is given ``"extent"``
    when the read placed within the floor but its ends are not within
    ``end_tolerance`` of the survivor's."""
    hit = align_finalist(
        read,
        consensus,
        q_start=0,
        q_end=len(read),
        t_start=0,
        t_end=len(consensus),
    )
    if hit is None or hit.aln_len <= 0:
        return None
    verdict = judge_placement(
        hit,
        len(read),
        len(consensus),
        identity_floor=identity_floor,
        end_tolerance=end_tolerance,
    )
    if verdict.below_floor or verdict.under_placed:
        return None
    # The E-step's extent rule: a read of another extent was never one of
    # the survivor's reads (`scheduler.extent_ok`).
    if verdict.extent_refused:
        if why is not None:
            why.append("extent")
        return None
    return hit.cigar, int(hit.t_start), int(hit.q_start)


#: One quality column per worker process: the property materialises the
#: whole column, and a survivor is one of thousands.
_QUALITY: dict[str, np.ndarray] = {}


def _quality(reads, corpus_path: str) -> np.ndarray:
    got = _QUALITY.get(corpus_path)
    if got is None:
        got = _QUALITY[corpus_path] = np.asarray(reads.dorado_quality, dtype=np.float64)
    return got


def rebuild_one(
    row: int,
    consensus: str,
    read_rows: np.ndarray,
    *,
    template_id: int,
    corpus_path: str,
    params: MStepParams,
    identity_floor: float,
    quality_scale: float | None = None,
    end_tolerance: int | None = None,
    refused_out: list | None = None,
) -> tuple[int, dict | None, int, float]:
    """One survivor. Returns ``(row, rebuilt or None, n_skipped, fraction)``.

    ``rebuilt`` is the new value of every :data:`REBUILT_COLUMNS` column;
    ``None`` when no read could be placed. Module-level so it pickles by
    name; numpy, edlib and the consensus kernel only below the fork.

    ``quality_scale`` is the run's ``--p-floor-quality-scale``: each read is
    held to the floor the E-step ADMITTED it under
    (:func:`~.scheduler.floor_per_read`), not the flat one. Held to the flat
    floor, a low-quality read the eased rule had assigned was dropped from
    the pool here, and a survivor made only of such reads kept the
    consensus the merge was supposed to replace (review of 91e7c69).
    """
    members, _rows, n_skipped, fraction = rebuild_members(
        consensus,
        read_rows,
        template_id=template_id,
        corpus_path=corpus_path,
        params=params,
        identity_floor=identity_floor,
        quality_scale=quality_scale,
        end_tolerance=end_tolerance,
        refused_out=refused_out,
    )
    node = pooled_node(
        consensus,
        members,
        template_id=int(template_id),
        min_aa_length=params.min_aa_length,
        fold_insertions=params.fold_insertions,
        min_insertion_support=params.min_insertion_support,
        min_extension_support=params.min_extension_support,
        node_extent=params.node_extent,
    )
    if node is None:
        return row, None, n_skipped, fraction
    return (
        row,
        {
            "consensus": node.consensus,
            "protein": node.protein,
            "orf_start": int(node.orf_start),
            "orf_end": int(node.orf_end),
            "n_inserted_columns": int(node.n_inserted_columns),
            "n_extended_5p": int(node.n_extended_5p),
            "n_extended_3p": int(node.n_extended_3p),
            "n_trimmed_5p": int(node.n_trimmed_5p),
            "n_trimmed_3p": int(node.n_trimmed_3p),
            "n_members_used": len(members),
            "subsample_fraction": float(fraction),
        },
        n_skipped,
        fraction,
    )


def rebuild_members(
    consensus: str,
    read_rows: np.ndarray,
    *,
    template_id: int,
    corpus_path: str,
    params: MStepParams,
    identity_floor: float,
    quality_scale: float | None = None,
    end_tolerance: int | None = None,
    refused_out: list | None = None,
) -> tuple[list[MemberSpec], np.ndarray, int, float]:
    """The pooled reads of a survivor, aligned to its consensus.

    Returns ``(members, sampled_rows, n_skipped, fraction)``: the members
    that placed, the corpus rows considered (after the member cap — a
    member's ``member_id`` indexes them), how many did not place, and the
    sampled fraction. :func:`rebuild_one` and replay share it.
    ``refused_out`` (a list) is given the corpus rows refused for their
    extent alone, which the final merge reads to undo an absorption.
    """
    reads = _reads(corpus_path)
    rows = np.asarray(read_rows, dtype=np.int64)
    fraction = 1.0
    cap = int(params.max_members_per_template)
    if cap and rows.shape[0] > cap:
        # The M-step's own rule: a uniform sample, seeded by the template so
        # a re-run agrees, never a prefix.
        rng = np.random.default_rng(int(template_id) & 0xFFFFFFFF)
        rows = np.sort(rng.choice(rows, size=cap, replace=False))
        fraction = cap / read_rows.shape[0]
    if quality_scale is None:
        floors = np.full(rows.shape[0], float(identity_floor))
    else:
        floors = floor_per_read(
            _quality(reads, corpus_path)[rows],
            p_floor=float(identity_floor),
            quality_scale=float(quality_scale),
        )
    members: list[MemberSpec] = []
    n_skipped = 0
    for i, seq in enumerate(reads.take_sequences(rows)):
        why: list = []
        placed = align_to_survivor(
            seq,
            consensus,
            identity_floor=float(floors[i]),
            end_tolerance=end_tolerance,
            why=why,
        )
        if placed is None:
            n_skipped += 1
            if why and refused_out is not None:
                refused_out.append(int(rows[i]))
            continue
        cigar, t_start, q_start = placed
        members.append(
            MemberSpec(
                member_seq=seq,
                weight=1.0,
                cigar=cigar,
                centroid_is_query=False,
                ref_start=t_start,
                member_start=q_start,
                member_id=i,
            )
        )
    return members, rows, n_skipped, fraction


def _pair_key(parent: np.ndarray, hap: np.ndarray) -> np.ndarray:
    """``(parent_template_id, haplotype_id)`` as one sortable structured key."""
    key = np.empty(parent.shape[0], dtype=[("p", np.int64), ("h", np.int64)])
    key["p"] = parent
    key["h"] = hap
    return key


def _read_rows_of(
    nodes: pa.Table, membership: pa.Table, rows: np.ndarray
) -> list[np.ndarray]:
    """The membership read rows of each node in ``rows``."""
    pid = nodes.column("parent_template_id").to_numpy(zero_copy_only=False)
    hap = nodes.column("haplotype_id").to_numpy(zero_copy_only=False).astype(np.int64)
    m_pid = membership.column("parent_template_id").to_numpy(zero_copy_only=False)
    m_hap = membership.column("haplotype_id").to_numpy(zero_copy_only=False)
    m_row = (
        membership.column("read_row").to_numpy(zero_copy_only=False).astype(np.int64)
    )
    m_key = _pair_key(m_pid, m_hap.astype(np.int64))
    order = np.argsort(m_key, kind="stable")
    sorted_key, sorted_row = m_key[order], m_row[order]
    want = _pair_key(pid[rows], hap[rows])
    lo = np.searchsorted(sorted_key, want, side="left")
    hi = np.searchsorted(sorted_key, want, side="right")
    return [sorted_row[a:b] for a, b in zip(lo.tolist(), hi.tolist())]


def _rebuild_one_or_error(row, consensus, read_rows, **kwargs):
    """:func:`rebuild_one`, with a failure returned rather than raised.

    A rebuild that raises leaves the survivor as one whose reads could not
    be placed does: its own consensus stands. Raised, it used to take the
    whole final stage down with it — after every round had finished.
    Module-level so it pickles by name.
    """
    refused: list = []
    try:
        return (
            *rebuild_one(row, consensus, read_rows, refused_out=refused, **kwargs),
            None,
            np.asarray(refused, dtype=np.int64),
        )
    except Exception as exc:  # noqa: BLE001 — counted, and the survivor kept
        return row, None, 0, 1.0, f"{type(exc).__name__}: {exc}"[:500], np.empty(0, np.int64)


def _imap(fn, calls: list, threads: int):
    """The fork-pool map the rebuild runs its survivors through
    (:func:`~.pool.imap_fork`, shared with the atlas builder)."""
    return imap_fork(fn, calls, threads, in_flight=_IN_FLIGHT)


def rebuild_survivors(
    nodes: pa.Table,
    membership: pa.Table,
    rows: np.ndarray,
    corpus_path: str,
    *,
    params: MStepParams,
    identity_floor: float,
    quality_scale: float | None = None,
    end_tolerance: int | None = None,
    refused_out: dict | None = None,
    threads: int = 1,
    log=None,
) -> tuple[pa.Table, dict, np.ndarray]:
    """Rebuild the consensus of the nodes at ``rows`` from their membership.

    ``nodes`` and ``membership`` are the final merge's outputs — the
    absorbed nodes gone and their membership re-keyed to the survivors — and
    ``rows`` the survivors that absorbed something. Returns the node table
    with those rows rewritten, and counts: ``n_rebuilt``, ``n_rebuild_failed``
    (no read could be placed, or the rebuild raised; the survivor's own
    consensus stands), ``n_rebuild_errors`` (the part of the failures that
    raised) and ``n_rebuild_reads_skipped``. ``identity_floor`` and ``quality_scale``
    are the run's admission rule, whole — see :func:`rebuild_one`. The third
    value is the rows actually rebuilt (ascending), what the final clusters'
    ``rebuilt`` flag records. ``refused_out`` (a dict) is given, per row,
    the corpus rows its rebuild refused for their extent alone.
    """
    rows = np.asarray(rows, dtype=np.int64)
    counts = {
        "n_rebuilt": 0,
        "n_rebuild_failed": 0,
        "n_rebuild_errors": 0,
        "n_rebuild_reads_skipped": 0,
    }
    none = np.empty(0, dtype=np.int64)
    if rows.shape[0] == 0 or nodes.num_rows == 0:
        return nodes, counts, none
    say = log or (lambda _m: None)
    read_rows = _read_rows_of(nodes, membership, rows)
    template_id = nodes.column("parent_template_id").to_numpy(zero_copy_only=False)
    consensus = nodes.column("consensus")
    kwargs = {
        "corpus_path": str(corpus_path),
        "params": params,
        "identity_floor": float(identity_floor),
        "quality_scale": quality_scale,
        "end_tolerance": end_tolerance,
    }
    tasks = [
        (int(r), consensus[int(r)].as_py(), read_rows[i], int(template_id[r]))
        for i, r in enumerate(rows.tolist())
    ]

    results: dict[int, dict] = {}

    def take(outcome) -> None:
        row, rebuilt, n_skipped, _fraction, error, refused = outcome
        if refused_out is not None and refused.size:
            refused_out[int(row)] = refused
        counts["n_rebuild_reads_skipped"] += int(n_skipped)
        if error is not None:
            counts["n_rebuild_errors"] += 1
            if counts["n_rebuild_errors"] == 1:
                say(f"final output: rebuilding survivor row {row} raised: {error}")
        if rebuilt is None:
            counts["n_rebuild_failed"] += 1
        else:
            counts["n_rebuilt"] += 1
            results[row] = rebuilt

    for outcome in _imap(
        _rebuild_one_or_error,
        [
            ((row, seq, member_rows), {"template_id": tid, **kwargs})
            for row, seq, member_rows, tid in tasks
        ],
        threads,
    ):
        take(outcome)
    say(
        f"final output: rebuilt {counts['n_rebuilt']:,} merged consensus"
        f"{'es' if counts['n_rebuilt'] != 1 else ''} from pooled reads"
        + (
            f" ({counts['n_rebuild_failed']:,} kept their own)"
            if counts["n_rebuild_failed"]
            else ""
        )
    )
    if not results:
        return nodes, counts, none

    # Replace by mask rather than through a Python list of every row's
    # value: the table is every final node, and only a few thousand of them
    # were rebuilt.
    rebuilt_rows = np.array(sorted(results), dtype=np.int64)
    mask = np.zeros(nodes.num_rows, dtype=bool)
    mask[rebuilt_rows] = True
    out = nodes
    for name in REBUILT_COLUMNS:
        field = nodes.schema.field(name)
        values = pa.array(
            [results[int(r)][name] for r in rebuilt_rows], type=field.type
        )
        column = nodes.column(name)
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        out = out.set_column(
            nodes.schema.get_field_index(name),
            name,
            pc.replace_with_mask(column, pa.array(mask), values),
        )
    return out.cast(nodes.schema), counts, rebuilt_rows


#: Reads fetched from the corpus at a time by the extent check, which stops
#: at the first refusal and so should not fetch what it will not read.
_EXTENT_CHUNK = 256


def _refuses_for_extent(
    consensus: str,
    read_rows: np.ndarray,
    *,
    corpus_path: str,
    identity_floor: float,
    quality_scale: float | None,
    end_tolerance: int,
) -> bool:
    """Does ``consensus`` refuse any of ``read_rows`` for its extent alone?

    EVERY read, not the rebuild's member sample: the answer decides where all
    of them belong, and an outlier outside a sample would move with the rest
    unexamined (Codex's review, 2026-11-25). Reads are fetched a chunk at a
    time and the walk stops at the first refusal; nothing is built from the
    alignments. A check that raises answers yes: the caller joins only what
    it could check. Module-level so it pickles by name.
    """
    try:
        reads = _reads(corpus_path)
        rows = np.asarray(read_rows, dtype=np.int64)
        if quality_scale is None:
            floors = np.full(rows.shape[0], float(identity_floor))
        else:
            floors = floor_per_read(
                _quality(reads, corpus_path)[rows],
                p_floor=float(identity_floor),
                quality_scale=float(quality_scale),
            )
        for at in range(0, rows.shape[0], _EXTENT_CHUNK):
            for i, seq in enumerate(reads.take_sequences(rows[at : at + _EXTENT_CHUNK])):
                why: list = []
                placed = align_to_survivor(
                    seq,
                    consensus,
                    identity_floor=float(floors[at + i]),
                    end_tolerance=end_tolerance,
                    why=why,
                )
                if placed is None and why:
                    return True
    except Exception:  # noqa: BLE001 — undecided is refused, never joined
        return True
    return False


def extent_refusals(
    nodes: pa.Table,
    membership: pa.Table,
    absorbed: np.ndarray,
    survivor: np.ndarray,
    corpus_path: str,
    *,
    identity_floor: float,
    quality_scale: float | None = None,
    end_tolerance: int | None = None,
    threads: int = 1,
) -> np.ndarray:
    """Which absorptions the extent rule refuses, building no consensus.

    For each pair ``(absorbed[i], survivor[i])`` of node rows, every read of
    the absorbed node is aligned to the survivor's consensus with the
    rebuild's aligner, under the run's floor read by read, until one is
    refused for its extent (:func:`_refuses_for_extent`). The final stage's
    closing fold joins clusters that are already the same
    (:func:`~.rounds._fold_same_final`), so the survivor's consensus stands
    and only the reads' ends are in question: a node whose reads reach more
    than the tolerance past the survivor's ends was never of its extent.
    ``end_tolerance=None`` (no extent rule) refuses nothing.
    """
    absorbed = np.asarray(absorbed, dtype=np.int64)
    survivor = np.asarray(survivor, dtype=np.int64)
    out = np.zeros(absorbed.shape[0], dtype=bool)
    if absorbed.shape[0] == 0 or end_tolerance is None:
        return out
    read_rows = _read_rows_of(nodes, membership, absorbed)
    consensus = nodes.column("consensus")
    kwargs = {
        "corpus_path": str(corpus_path),
        "identity_floor": float(identity_floor),
        "quality_scale": quality_scale,
        "end_tolerance": int(end_tolerance),
    }
    calls = [
        ((consensus[int(s)].as_py(), read_rows[i]), kwargs)
        for i, s in enumerate(survivor.tolist())
    ]
    for i, refused in enumerate(_imap(_refuses_for_extent, calls, threads)):
        out[i] = bool(refused)
    return out


__all__ = [
    "REBUILT_COLUMNS",
    "align_to_survivor",
    "extent_refusals",
    "rebuild_one",
    "rebuild_survivors",
]
