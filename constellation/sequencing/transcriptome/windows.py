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
_CODE = "__window_join_read_code"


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

    A row whose ``read_id`` is null names no read: it matches nothing and is
    never counted ambiguous (a left outer join keeps it, unmatched).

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

    # Every set operation below is on integer codes of the read ids, one
    # dictionary over both sides: ``is_in`` against millions of strings
    # rebuilt a hash set per call (113 of 119 s on 8M reads, 2026-12-09).
    nL = L.num_rows
    ids = pa.chunked_array(
        [*L.column("read_id").chunks, *R.column("read_id").chunks], id_type
    )
    if pa.types.is_string(id_type):
        ids = ids.cast(pa.large_string())
    encoded = pc.dictionary_encode(ids.combine_chunks())
    # A null read_id names no read: it gets a code of its own, past the
    # dictionary, that is never unknown, single or ambiguous, so its rows
    # match nothing (an Arrow join does not match null keys) and a left
    # outer join keeps them unmatched.
    n_ids = len(encoded.dictionary)
    codes = (
        pc.fill_null(encoded.indices, n_ids)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )
    Lc, Rc = codes[:nL], codes[nL:]

    # A read is decided on the window unless some row of it, on either
    # side, has no window.
    L_null = np.asarray(L.column("window_start").is_null().to_numpy(zero_copy_only=False))
    R_null = np.asarray(R.column("window_start").is_null().to_numpy(zero_copy_only=False))
    unknown = np.zeros(n_ids + 1, dtype=bool)
    unknown[Lc[L_null]] = True
    unknown[Rc[R_null]] = True
    unknown[n_ids] = False
    L_unknown, R_unknown = unknown[Lc], unknown[Rc]

    by_window = L.filter(pa.array(~L_unknown)).join(
        R.filter(pa.array(~R_unknown)), keys=list(WINDOW_KEY), join_type="inner"
    )

    count_L = np.bincount(Lc[L_unknown], minlength=n_ids + 1)
    count_R = np.bincount(Rc[R_unknown], minlength=n_ids + 1)
    single = (count_L == 1) & (count_R == 1)
    ambiguous = (count_L > 0) & (count_R > 0) & ~single
    L_single, R_single = L_unknown & single[Lc], R_unknown & single[Rc]
    left_ambiguous = L_unknown & ambiguous[Lc]
    n_left_amb = int(left_ambiguous.sum())
    n_right_amb = int((R_unknown & ambiguous[Rc]).sum())

    # The single pairs, joined on their code (the right side's read_id is
    # the left's).
    L_pairs = L.filter(pa.array(L_single)).append_column(
        _CODE, pa.array(Lc[L_single])
    )
    R_pairs = (
        R.filter(pa.array(R_single))
        .rename_columns(
            [_RIGHT_START if c == "window_start" else c for c in R.column_names]
        )
        .drop_columns(["read_id"])
        .append_column(_CODE, pa.array(Rc[R_single]))
    )
    by_read = L_pairs.join(R_pairs, keys=_CODE, join_type="inner").drop_columns([_CODE])
    # The pair is one window: keep whichever side knew where it starts.
    start = pc.coalesce(by_read.column("window_start"), by_read.column(_RIGHT_START))
    by_read = by_read.set_column(
        by_read.column_names.index("window_start"), "window_start", start
    ).drop_columns([_RIGHT_START])

    columns = by_window.column_names
    matched = pa.concat_tables([by_window, by_read.select(columns)])
    if join_type == "left outer":
        dropped = left_ambiguous.copy()
        dropped[matched.column(_ROW).to_numpy()] = True
        unmatched = L.filter(pa.array(~dropped))
        extra = [c for c in columns if c not in unmatched.column_names]
        for name in extra:
            unmatched = unmatched.append_column(
                name, pa.nulls(unmatched.num_rows, matched.schema.field(name).type)
            )
        # A join drops the left side's not-null flags; the unmatched rows,
        # taken from the left side itself, still carry them.
        matched = pa.concat_tables(
            [matched, unmatched.select(columns).cast(matched.schema)]
        )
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
