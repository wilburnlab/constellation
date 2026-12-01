"""Transcript-window identity, and joins on it.

A *transcript window* is one demultiplexed transcript in a read: the
``[transcript_start, transcript_end)`` interval of a ``read_demux`` record,
in the read's oriented frame. ``read_id`` alone does not name one — a read
whose demux record has several windows (a concatemer split in two) has
several corpus rows and several alignments under one name, and a join on
``read_id`` pairs every window of one side with every window of the other.
Two windows of one read cannot share a start, so the identity is
``(read_id, window_start)`` (docs/plans/transcriptome-atlas.md, C1).

``window_start`` rides from :func:`~constellation.sequencing.align.map.
_iter_demux_read_batches` into the EM corpus (``reads.arrow``) and, through
the ``ws:i`` FASTQ comment that ``minimap2 -y`` copies into each SAM
record, into ``alignments/`` and ``gene_assignments/``. Tables written
before it existed have no such column (or a null one); for them,
:func:`join_on_windows` joins only reads that are unambiguous on both
sides and counts the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

#: The columns that identify a transcript window.
WINDOW_KEY: tuple[str, str] = ("read_id", "window_start")

#: How a :class:`WindowJoin` was keyed.
KEYED_BY_WINDOW = "window"
KEYED_BY_READ_ID = "read_id"


@dataclass(frozen=True)
class WindowJoin:
    """The result of :func:`join_on_windows`."""

    table: pa.Table
    #: ``"window"`` when both sides carried a complete ``window_start``;
    #: ``"read_id"`` when one did not (legacy data), in which case only
    #: reads with exactly one row on each side were joined.
    keyed_by: str
    #: Left rows not joined because their read is ambiguous: it has more
    #: than one row on either side, so ``read_id`` cannot say which window
    #: matches which. Always 0 when keyed by window.
    n_left_ambiguous: int = 0
    n_right_ambiguous: int = 0


def has_window_key(table: pa.Table) -> bool:
    """Whether every row of ``table`` names its window."""
    names = table.column_names
    if "read_id" not in names or "window_start" not in names:
        return False
    return table.column("window_start").null_count == 0


def _single_row_ids(table: pa.Table) -> pa.Array:
    """The ``read_id``s with exactly one row in ``table``."""
    counts = table.select(["read_id"]).group_by("read_id").aggregate([("read_id", "count")])
    one = pc.equal(counts.column("read_id_count"), 1)
    return counts.column("read_id").filter(one).combine_chunks()


def join_on_windows(
    left: pa.Table,
    right: pa.Table,
    *,
    join_type: str = "inner",
) -> WindowJoin:
    """Join ``left`` and ``right`` on the transcript window.

    Both carry a complete ``window_start``: an ordinary join on
    ``(read_id, window_start)``. Otherwise (a table written before the
    column existed): a join on ``read_id`` restricted to reads that have
    exactly one row on **each** side; every row of a read with several on
    either side is left out and counted, because no rule can tell which of
    its windows matches which — deduplicating by ``read_id`` would keep an
    arbitrary one and joining all of them would cross them. ``join_type``
    is Arrow's (``"inner"``, ``"left outer"``, …); under the read-id rule
    the ambiguous left rows are dropped whatever it is.

    A ``window_start`` column on only one side, or on both in the read-id
    case, is kept from the left side.
    """
    if has_window_key(left) and has_window_key(right):
        return WindowJoin(
            table=left.join(right, keys=list(WINDOW_KEY), join_type=join_type),
            keyed_by=KEYED_BY_WINDOW,
        )
    if "window_start" in right.column_names:
        right = right.drop_columns(["window_start"])
    left_single = _single_row_ids(left)
    keep_ids = left_single.filter(pc.is_in(left_single, value_set=_single_row_ids(right)))
    left_ok = pc.is_in(left.column("read_id"), value_set=keep_ids)
    right_ok = pc.is_in(right.column("read_id"), value_set=keep_ids)
    # Rows of reads present on both sides but ambiguous on at least one.
    right_ids = pc.unique(right.column("read_id"))
    left_ids = pc.unique(left.column("read_id"))
    left_shared = pc.is_in(left.column("read_id"), value_set=right_ids)
    right_shared = pc.is_in(right.column("read_id"), value_set=left_ids)
    n_left_amb = int(pc.sum(pc.and_(left_shared, pc.invert(left_ok))).as_py() or 0)
    n_right_amb = int(pc.sum(pc.and_(right_shared, pc.invert(right_ok))).as_py() or 0)
    if join_type == "inner":
        joined = left.filter(left_ok).join(
            right.filter(right_ok), keys="read_id", join_type="inner"
        )
    else:
        # A left row whose read is ambiguous is not a row without a match:
        # it is dropped (and counted) rather than kept with nulls.
        left_amb = pc.and_(left_shared, pc.invert(left_ok))
        joined = left.filter(pc.invert(left_amb)).join(
            right.filter(right_ok), keys="read_id", join_type=join_type
        )
    return WindowJoin(
        table=joined,
        keyed_by=KEYED_BY_READ_ID,
        n_left_ambiguous=n_left_amb,
        n_right_ambiguous=n_right_amb,
    )


__all__ = [
    "KEYED_BY_READ_ID",
    "KEYED_BY_WINDOW",
    "WINDOW_KEY",
    "WindowJoin",
    "has_window_key",
    "join_on_windows",
]
