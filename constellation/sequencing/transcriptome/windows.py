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
before it existed have no such column, or a null one; :func:`join_on_windows`
decides read by read, so one such row never changes how any other read is
joined.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

#: The columns that identify a transcript window.
WINDOW_KEY: tuple[str, str] = ("read_id", "window_start")

#: How a :class:`WindowJoin`'s rows were matched, taken together.
KEYED_BY_WINDOW = "window"
KEYED_BY_READ_ID = "read_id"
KEYED_BY_BOTH = "mixed"

#: The join types :func:`join_on_windows` implements.
JOIN_TYPES = ("inner", "left outer")

_ROW = "__window_join_left_row"
_RIGHT_START = "__window_join_right_start"


@dataclass(frozen=True)
class WindowJoin:
    """The result of :func:`join_on_windows`."""

    table: pa.Table
    #: Matched rows joined on the window (every row of the read on both
    #: sides named its window).
    n_by_window: int
    #: Matched rows joined on ``read_id`` alone (the read has a row without
    #: a window on at least one side, and exactly one row on each).
    n_by_read_id: int
    #: Rows of reads that have a row without a window on some side and more
    #: than one row on a side, so no rule can say which window matches
    #: which; never joined, on either side.
    n_left_ambiguous: int = 0
    n_right_ambiguous: int = 0

    @property
    def keyed_by(self) -> str:
        """``"window"``, ``"read_id"`` or ``"mixed"``: how the matched rows
        were joined (``"window"`` when nothing was matched or refused by
        ``read_id``)."""
        by_read = self.n_by_read_id or self.n_left_ambiguous or self.n_right_ambiguous
        if not by_read:
            return KEYED_BY_WINDOW
        return KEYED_BY_READ_ID if self.n_by_window == 0 else KEYED_BY_BOTH


def has_window_key(table: pa.Table) -> bool:
    """Whether every row of ``table`` names its window."""
    names = table.column_names
    if "read_id" not in names or "window_start" not in names:
        return False
    return table.column("window_start").null_count == 0


def _with_window_start(table: pa.Table) -> pa.Table:
    """``table`` with an int32 ``window_start`` (all null when absent)."""
    if "window_start" not in table.column_names:
        return table.append_column("window_start", pa.nulls(table.num_rows, pa.int32()))
    i = table.column_names.index("window_start")
    return table.set_column(i, "window_start", table.column("window_start").cast(pa.int32()))


def _ids(table: pa.Table) -> pa.Array:
    return pc.unique(table.column("read_id"))


def _ids_with_unknown_window(table: pa.Table) -> pa.Array:
    return _ids(table.filter(pc.is_null(table.column("window_start"))))


def _single_row_ids(table: pa.Table) -> pa.Array:
    """The ``read_id``s with exactly one row in ``table``."""
    counts = table.select(["read_id"]).group_by("read_id").aggregate([("read_id", "count")])
    one = pc.equal(counts.column("read_id_count"), 1)
    return counts.column("read_id").filter(one).combine_chunks()


def _in(table: pa.Table, ids: pa.Array) -> pa.Array:
    return pc.is_in(table.column("read_id"), value_set=ids)


def join_on_windows(
    left: pa.Table,
    right: pa.Table,
    *,
    join_type: str = "inner",
) -> WindowJoin:
    """Join ``left`` and ``right`` on the transcript window, read by read.

    A read every row of which, on both sides, names its window is joined on
    ``(read_id, window_start)``: two windows with different starts never
    match. A read with a row that does not name its window (a table written
    before the column, or a null in it), on either side, is joined on
    ``read_id`` only when it has exactly one row on each side — the single
    pair cannot be two different windows by any evidence there is — and the
    known start, from either side, is kept. Every row of any other such read
    is left out on both sides and counted: no rule can say which of its
    windows matches which.

    ``join_type`` is ``"inner"`` or ``"left outer"`` (a left row with no
    match keeps null right columns; an ambiguous left row is dropped and
    counted, since it is not a row without a match). Other join types are
    refused rather than approximated.

    Non-key columns the two sides share other than ``window_start`` must be
    renamed by the caller first, as for any Arrow join.
    """
    if join_type not in JOIN_TYPES:
        raise ValueError(f"join_type must be one of {JOIN_TYPES}, got {join_type!r}")
    L = _with_window_start(left)
    L = L.append_column(_ROW, pa.array(np.arange(L.num_rows, dtype=np.int64)))
    R = _with_window_start(right)
    id_type = L.schema.field("read_id").type
    if R.schema.field("read_id").type != id_type:
        R = R.set_column(
            R.column_names.index("read_id"), "read_id", R.column("read_id").cast(id_type)
        )

    # A read is decided on the window unless some row of it, on either
    # side, has no window.
    unknown = pc.unique(
        pa.concat_arrays([_ids_with_unknown_window(L), _ids_with_unknown_window(R)])
    )
    L_unknown, R_unknown = _in(L, unknown), _in(R, unknown)

    by_window = L.filter(pc.invert(L_unknown)).join(
        R.filter(pc.invert(R_unknown)), keys=list(WINDOW_KEY), join_type="inner"
    )

    L_rest, R_rest = L.filter(L_unknown), R.filter(R_unknown)
    single = _single_row_ids(L_rest)
    single = single.filter(pc.is_in(single, value_set=_single_row_ids(R_rest)))
    R_named = R_rest.rename_columns(
        [_RIGHT_START if c == "window_start" else c for c in R_rest.column_names]
    )
    by_read = L_rest.filter(_in(L_rest, single)).join(
        R_named.filter(_in(R_named, single)), keys="read_id", join_type="inner"
    )
    # The pair is one window: keep whichever side knew where it starts.
    start = pc.coalesce(by_read.column("window_start"), by_read.column(_RIGHT_START))
    by_read = by_read.set_column(
        by_read.column_names.index("window_start"), "window_start", start
    ).drop_columns([_RIGHT_START])

    shared = _ids(L_rest)
    shared = shared.filter(pc.is_in(shared, value_set=_ids(R_rest)))
    ambiguous = shared.filter(pc.invert(pc.is_in(shared, value_set=single)))
    left_ambiguous = _in(L_rest, ambiguous)
    n_left_amb = int(pc.sum(left_ambiguous).as_py() or 0)
    n_right_amb = int(pc.sum(_in(R_rest, ambiguous)).as_py() or 0)

    columns = by_window.column_names
    matched = pa.concat_tables([by_window, by_read.select(columns)])
    if join_type == "left outer":
        dropped = pc.unique(
            pa.concat_arrays(
                [
                    matched.column(_ROW).combine_chunks(),
                    L_rest.filter(left_ambiguous).column(_ROW).combine_chunks(),
                ]
            )
        )
        unmatched = L.filter(pc.invert(pc.is_in(L.column(_ROW), value_set=dropped)))
        extra = [c for c in columns if c not in unmatched.column_names]
        for name in extra:
            unmatched = unmatched.append_column(
                name, pa.nulls(unmatched.num_rows, matched.schema.field(name).type)
            )
        matched = pa.concat_tables([matched, unmatched.select(columns)])
    matched = matched.sort_by(_ROW).drop_columns([_ROW])
    if "window_start" not in left.column_names and "window_start" not in right.column_names:
        matched = matched.drop_columns(["window_start"])
    return WindowJoin(
        table=matched,
        n_by_window=by_window.num_rows,
        n_by_read_id=by_read.num_rows,
        n_left_ambiguous=n_left_amb,
        n_right_ambiguous=n_right_amb,
    )


__all__ = [
    "JOIN_TYPES",
    "KEYED_BY_BOTH",
    "KEYED_BY_READ_ID",
    "KEYED_BY_WINDOW",
    "WINDOW_KEY",
    "WindowJoin",
    "has_window_key",
    "join_on_windows",
]
