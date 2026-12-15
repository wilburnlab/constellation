"""A group of an atlas's clusters aligned to one of them, the frame
(docs/plans/explore-v2.md §3.7, a constellation page on a de novo frame).

Each member is aligned to the frame on its own, the way
``atlas_evidence.col_map`` places one consensus on another: the shorter
sequence infix into the longer with the E-step's anchored aligner
(``realign.align_finalist``), anchor-trimmed, its ends re-extended and
score-trimmed. Nothing aligns the members to each other.

The wire is lossless: the frame's sequence and the three tables rebuild
every aligned member's consensus exactly (:func:`rebuild_member`).
Coordinates are 0-based half-open frame columns; members are in their own
(sense) orientation. Per member (a row of ``rows``):

- ``span_lo`` / ``span_hi``: the frame columns its alignment covers;
- departures (``DEPARTURES_SCHEMA``): substitutions inside the span, and
  ``gap`` for a frame column inside the span the member lacks (a column
  outside the span is uncovered, not deleted);
- insertions (``INSERTIONS_SCHEMA``): bases before a column strictly inside
  the span, with their length and bytes;
- its 5' / 3' unaligned sequence: an ``overhang`` when the span reaches that
  end of the frame (the sequence lies beyond it), a ``clip`` otherwise.
  Bases at a span boundary are never an insertion.

A member that does not align is a row with ``aligned`` false, its reason and
its whole sequence, and no departures or insertions.

Rows are in similarity order: the frame first, then members covering at
least half the frame before those covering less, each by identity to the
frame over its span (``n_match / (n_match + n_substitutions + n_deleted +
n_inserted)``), ties to the lower id; unaligned members last.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import pyarrow as pa

from constellation.sequencing.transcriptome.atlas.wire import (
    DEPARTURES_SCHEMA,
    INSERT_INTERIOR,
    INSERTIONS_SCHEMA,
)

if TYPE_CHECKING:
    from constellation.sequencing.transcriptome.atlas.read import Atlas

#: How each unaligned end is classified.
END_NONE = "none"
END_OVERHANG = "overhang"
END_CLIP = "clip"

#: One row per member, in similarity order; a departure's or insertion's
#: ``read_idx`` is its member's row.
PAGE_ROWS_SCHEMA = pa.schema(
    [
        pa.field("cluster_id", pa.int64(), nullable=False),
        pa.field("span_lo", pa.int32(), nullable=False),  # -1: not aligned
        pa.field("span_hi", pa.int32(), nullable=False),
        pa.field("end5_kind", pa.string(), nullable=False),
        pa.field("end5_bases", pa.large_string(), nullable=False),
        pa.field("end3_kind", pa.string(), nullable=False),
        pa.field("end3_bases", pa.large_string(), nullable=False),
        pa.field("n_substitutions", pa.int32(), nullable=False),
        pa.field("n_deleted", pa.int32(), nullable=False),
        pa.field("n_inserted", pa.int32(), nullable=False),
        pa.field("identity", pa.float64(), nullable=True),
        pa.field("aligned", pa.bool_(), nullable=False),
        pa.field("reason", pa.string(), nullable=True),
        # The whole consensus of a member that did not align; null otherwise
        # (an aligned member is rebuilt from the frame and its events).
        pa.field("sequence", pa.large_string(), nullable=True),
    ]
)

# Allele codes of the support wire: 0-3 ACGT, 4 gap, 5 N, 6 another byte.
_ALLELE = np.full(256, 6, dtype=np.int8)
for _i, _b in enumerate(b"ACGT"):
    _ALLELE[_b] = _i
    _ALLELE[ord(chr(_b).lower())] = _i
_ALLELE[ord("N")] = 5
_ALLELE[ord("n")] = 5
_GAP = 4


@dataclass
class GroupTables:
    """A group aligned to its frame: the frame's sequence and the three
    tables, where the sequences were read from, and what to say about it."""

    frame: int
    frame_sequence: str
    rows: pa.Table
    departures: pa.Table
    insertions: pa.Table
    #: ``fasta`` (the revision's bgzip FASTA, by its index) or ``parquet``
    #: (``tables/sequences.parquet``, slower).
    sequence_source: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Member:
    cluster_id: int
    span_lo: int = -1
    span_hi: int = -1
    end5: str = ""
    end3: str = ""
    deps: list = field(default_factory=list)  # (col, allele, byte)
    ins: list = field(default_factory=list)  # (before_col, bases)
    aligned: bool = False
    reason: str | None = None
    sequence: str | None = None

    @property
    def n_sub(self) -> int:
        return sum(1 for _, a, _b in self.deps if a != _GAP)

    @property
    def n_del(self) -> int:
        return sum(1 for _, a, _b in self.deps if a == _GAP)

    @property
    def n_ins(self) -> int:
        return sum(len(b) for _, b in self.ins)

    def identity(self) -> float | None:
        if not self.aligned:
            return None
        covered = self.span_hi - self.span_lo
        n_match = covered - self.n_sub - self.n_del
        denom = n_match + self.n_sub + self.n_del + self.n_ins
        return n_match / denom if denom else 0.0


#: The least of the shorter sequence a placement must cover (the E-step's
#: ``scheduler.MIN_PLACED_FRACTION``, which the atlas reader may not import).
MIN_PLACED_FRACTION = 0.5
_SHORT = object()


def _ops(member: str, frame: str):
    """The member's alignment to the frame as runs ``(kind, n)`` with kind
    ``M`` (paired columns), ``D`` (frame columns the member lacks) or ``I``
    (member bases the frame lacks), from the first frame column and member
    base it pairs; None when it does not align."""
    from constellation.sequencing.transcriptome.cluster.denovo._cigar import parse_cigar
    from constellation.sequencing.transcriptome.cluster.denovo.realign import (
        align_finalist,
    )

    swap = len(member) > len(frame)
    short, long_ = (frame, member) if swap else (member, frame)
    hit = align_finalist(short, long_, q_start=0, q_end=len(short), t_start=0, t_end=len(long_))
    if hit is None:
        return None
    # The aligner score-trims to its best stretch, so two unrelated
    # sequences come back as a perfect alignment of the few bases they share
    # by chance. A placement must cover half the shorter sequence, the
    # E-step's own guard (``scheduler.MIN_PLACED_FRACTION``).
    placed = min(hit.q_end - hit.q_start, hit.t_end - hit.t_start)
    if placed < MIN_PLACED_FRACTION * len(short):
        return _SHORT
    runs = []
    for n, op in parse_cigar(hit.cigar):
        if op in "=XM":
            runs.append(("M", n))
        elif op == "I":  # the query has bases the reference lacks
            runs.append(("D" if swap else "I", n))
        elif op == "D":  # the reference has bases the query lacks
            runs.append(("I" if swap else "D", n))
    if swap:  # query = frame, reference = member
        return hit.q_start, hit.t_start, runs
    return hit.t_start, hit.q_start, runs


def _align_member(cid: int, member: str, frame: str, fb: np.ndarray) -> _Member:
    out = _Member(cluster_id=cid)
    if not member:
        out.reason = "no sequence"
        out.sequence = member
        return out
    got = _ops(member, frame)
    if got is _SHORT:
        out.reason = "placed on less than half the shorter sequence"
        out.sequence = member
        return out
    if got is None or not any(k == "M" for k, _ in got[2]):
        out.reason = "no alignment to the frame"
        out.sequence = member
        return out
    f, m, runs = got
    # A boundary is never an insertion or a deletion: leading and trailing
    # runs other than paired columns move the span's edge or the end's
    # bases instead.
    while runs and runs[0][0] != "M":
        k, n = runs.pop(0)
        if k == "D":
            f += n
        else:
            m += n
    while runs and runs[-1][0] != "M":
        runs.pop()
    out.span_lo, out.end5 = f, member[:m]
    mb = np.frombuffer(member.encode("latin-1"), dtype=np.uint8)
    for k, n in runs:
        if k == "M":
            diff = np.flatnonzero(fb[f : f + n] != mb[m : m + n])
            for d in diff.tolist():
                byte = int(mb[m + d])
                out.deps.append((f + d, int(_ALLELE[byte]), byte))
            f += n
            m += n
        elif k == "D":
            for c in range(f, f + n):
                out.deps.append((c, _GAP, ord("-")))
            f += n
        else:
            out.ins.append((f, member[m : m + n]))
            m += n
    out.span_hi, out.end3 = f, member[m:]
    out.aligned = True
    return out


def rebuild_member(
    frame: str, span_lo: int, span_hi: int, end5: str, end3: str, departures, insertions
) -> str:
    """A member's consensus from the frame and its events (the wire's
    decoder, and what the tests hold the encoder to). ``departures``:
    ``(col, allele, byte)``; ``insertions``: ``(before_col, bases)``."""
    dep = {int(c): (int(a), int(b)) for c, a, b in departures}
    ins: dict[int, list[str]] = {}
    for before, bases in insertions:
        ins.setdefault(int(before), []).append(bases)
    parts = [end5]
    for c in range(span_lo, span_hi):
        parts.extend(ins.get(c, ()))
        if c in dep:
            a, b = dep[c]
            if a != _GAP:
                parts.append(chr(b))
        else:
            parts.append(frame[c])
    parts.append(end3)
    return "".join(parts)


def _end_kind(bases: str, at_edge: bool) -> str:
    if not bases:
        return END_NONE
    return END_OVERHANG if at_edge else END_CLIP


#: Revisions whose FASTA index is kept (``core.io.faidx``: about 35 bytes a
#: record, and on em_261116 about 2 s to open and sort its 1.67M names).
FASTA_CACHE_SIZE = 2
_FASTAS: "OrderedDict[tuple, object]" = OrderedDict()
_FASTA_LOCK = threading.Lock()


def _open_fasta(path: Path):
    """The :class:`~constellation.core.io.faidx.FastaIndex` of ``path``,
    kept by path, size and modification time (a revision is immutable; a
    file replaced in place is opened again). Thread-safe: each fetch opens
    its own file."""
    from constellation.core.io.faidx import FastaIndex

    st = path.stat()
    fai = Path(str(path) + ".fai").stat()
    key = (str(path), st.st_size, st.st_mtime_ns, fai.st_size, fai.st_mtime_ns)
    with _FASTA_LOCK:
        fa = _FASTAS.get(key)
        if fa is not None:
            _FASTAS.move_to_end(key)
            return fa
    fa = FastaIndex(path)
    with _FASTA_LOCK:
        _FASTAS[key] = fa
        while len(_FASTAS) > FASTA_CACHE_SIZE:
            _FASTAS.popitem(last=False)
    return fa


def group_sequences(atlas: "Atlas", cluster_ids: Iterable[int]) -> tuple[dict[int, str], str, list[str]]:
    """The consensus of each of ``cluster_ids``, checked against the index's
    digest: through the revision's indexed FASTA when it has ``fasta/``
    (``core.io.faidx``), else from ``tables/sequences.parquet`` (slower, and
    said). A consensus whose digest differs is left out and named."""
    import xxhash

    from constellation.sequencing.transcriptome.atlas.read import atlas_sequences

    ids = sorted({int(i) for i in cluster_ids})
    warnings: list[str] = []
    seqs: dict[int, str] = {}
    fasta = atlas.path / "fasta" / "cluster.fa.gz"
    source = "parquet"
    if fasta.is_file() and (fasta.parent / "cluster.fa.gz.fai").is_file():
        from constellation.core.io.faidx import FastaIndexError

        try:
            got = _open_fasta(fasta).fetch_many(f"cluster_{cid}" for cid in ids)
        except FastaIndexError as exc:
            warnings.append(f"{exc}: sequences read from sequences.parquet (slower)")
        else:
            seqs = {int(name[len("cluster_"):]): seq for name, seq in got.items()}
            source = "fasta"
    else:
        warnings.append(
            f"atlas {atlas.revision} has no fasta/: sequences read from sequences.parquet (slower)"
        )
    missing = [c for c in ids if c not in seqs]
    if missing:
        t = atlas_sequences(atlas, missing)
        for cid, cons in zip(t.column("cluster_id").to_pylist(), t.column("consensus").to_pylist()):
            seqs[int(cid)] = cons or ""
    want = atlas.index.column("consensus_digest")
    bad = []
    for cid in list(seqs):
        try:
            row = atlas.row(cid)
        except ValueError:
            continue
        if xxhash.xxh3_128_digest(seqs[cid].encode("ascii", "replace")) != want[row].as_py():
            bad.append(cid)
            del seqs[cid]
    if bad:
        warnings.append(
            f"{len(bad)} consensus sequence(s) do not match the index's digest and were left out "
            f"(e.g. cluster {bad[0]})"
        )
    return seqs, source, warnings


def align_group(
    atlas: "Atlas",
    frame: int,
    members: Iterable[int],
    *,
    check: Callable[[], None] | None = None,
) -> GroupTables:
    """``members`` aligned one by one to ``frame``'s consensus (the frame
    itself among them, first). ``check`` is called between members, so a
    caller can stop the work (it raises). An id the atlas does not hold is
    an ``AtlasError``; a member whose consensus cannot be read or does not
    align is a row with ``aligned`` false and its reason."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError

    frame = int(frame)
    ids = [frame] + sorted({int(m) for m in members} - {frame})
    for cid in ids:
        atlas.row(cid)  # AtlasError for an id it does not hold
    seqs, source, warnings = group_sequences(atlas, ids)
    if frame not in seqs:
        raise AtlasError(f"atlas {atlas.revision}: the frame's consensus (cluster {frame}) cannot be read")
    fseq = seqs[frame]
    fb = np.frombuffer(fseq.encode("latin-1"), dtype=np.uint8)
    got: list[_Member] = [
        _Member(cluster_id=frame, span_lo=0, span_hi=len(fseq), aligned=True)
    ]
    for k, cid in enumerate(ids[1:]):
        if check is not None and k % 16 == 0:
            check()
        if cid not in seqs:
            got.append(_Member(cluster_id=cid, reason="its consensus could not be read"))
            continue
        got.append(_align_member(cid, seqs[cid], fseq, fb))
    half = len(fseq) / 2

    def order(m: _Member):
        if m.cluster_id == frame:
            return (0, 0, 0.0, 0)
        if not m.aligned:
            return (3, 0, 0.0, m.cluster_id)
        covers = (m.span_hi - m.span_lo) >= half
        return (1 if covers else 2, 0, -(m.identity() or 0.0), m.cluster_id)

    got.sort(key=order)
    return GroupTables(
        frame=frame,
        frame_sequence=fseq,
        rows=_rows(got, len(fseq)),
        departures=_departures(got),
        insertions=_insertions(got),
        sequence_source=source,
        warnings=warnings,
    )


def _rows(got: list[_Member], n_cols: int) -> pa.Table:
    return pa.table(
        {
            "cluster_id": pa.array([m.cluster_id for m in got], pa.int64()),
            "span_lo": pa.array([m.span_lo for m in got], pa.int32()),
            "span_hi": pa.array([m.span_hi for m in got], pa.int32()),
            "end5_kind": pa.array([_end_kind(m.end5, m.span_lo == 0) for m in got], pa.string()),
            "end5_bases": pa.array([m.end5 for m in got], pa.large_string()),
            "end3_kind": pa.array([_end_kind(m.end3, m.span_hi == n_cols) for m in got], pa.string()),
            "end3_bases": pa.array([m.end3 for m in got], pa.large_string()),
            "n_substitutions": pa.array([m.n_sub for m in got], pa.int32()),
            "n_deleted": pa.array([m.n_del for m in got], pa.int32()),
            "n_inserted": pa.array([m.n_ins for m in got], pa.int32()),
            "identity": pa.array([m.identity() for m in got], pa.float64()),
            "aligned": pa.array([m.aligned for m in got], pa.bool_()),
            "reason": pa.array([m.reason for m in got], pa.string()),
            "sequence": pa.array([m.sequence for m in got], pa.large_string()),
        },
        schema=PAGE_ROWS_SCHEMA,
    )


def _departures(got: list[_Member]) -> pa.Table:
    rows = [(i, c, a, b) for i, m in enumerate(got) for c, a, b in m.deps]
    return pa.table(
        {
            "read_idx": pa.array([r[0] for r in rows], pa.int32()),
            "col": pa.array([r[1] for r in rows], pa.int32()),
            "allele": pa.array([r[2] for r in rows], pa.int8()),
            "base": pa.array([r[3] for r in rows], pa.uint8()),
        },
        schema=DEPARTURES_SCHEMA,
    )


def _insertions(got: list[_Member]) -> pa.Table:
    rows = [(i, before, bases) for i, m in enumerate(got) for before, bases in m.ins]
    return pa.table(
        {
            "read_idx": pa.array([r[0] for r in rows], pa.int32()),
            "before_col": pa.array([r[1] for r in rows], pa.int32()),
            "length": pa.array([len(r[2]) for r in rows], pa.int32()),
            "placed": pa.array([False] * len(rows), pa.bool_()),
            "kind": pa.array([INSERT_INTERIOR] * len(rows), pa.int8()),
            "bases": pa.array([r[2].encode("latin-1") for r in rows], pa.large_binary()),
        },
        schema=INSERTIONS_SCHEMA,
    )


__all__ = [
    "END_CLIP",
    "END_NONE",
    "END_OVERHANG",
    "PAGE_ROWS_SCHEMA",
    "GroupTables",
    "align_group",
    "group_sequences",
    "rebuild_member",
]
