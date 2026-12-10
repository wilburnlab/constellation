"""The recorded ORF call, read in its consensus (feature set ``orf``).

C8: an atlas keeps the run's ORF call as recorded (``orf_start``,
``orf_end``, ``orf_strand``, ``codon_table`` on the index), and an annotator
reads that call and never re-derives it. This one reads, for each cluster
with a call, what the consensus says around it, with no tool and vectorised
over a batch of consensuses held as one byte buffer:

- the CDS and UTR lengths;
- whether the call starts at ATG and ends at a stop of the standard code;
- whether an in-frame stop lies upstream in the 5′ UTR, so that the ORF
  cannot reach further 5′ in this transcript (``start_bounded``); without
  one, the consensus may begin inside a longer ORF;
- ``completeness``: ``complete`` (bounded start, stop), ``5p_open`` (stop, no
  upstream in-frame stop), ``3p_open`` (bounded start, no stop) or ``open``;
- upstream ATGs: every ATG wholly in the 5′ UTR (``n_uatg``), split by where
  its own first in-frame stop falls: at or before the CDS start
  (``n_uorf``, a uORF the 5′ UTR contains) or past it, or nowhere before
  the transcript ends (``n_overlapping_uorf``). An in-frame upstream ATG
  with no stop before the start cannot occur: the caller (``longest_orf``)
  keeps the earliest ATG of a stop, so it would be the call's own start;
- the Kozak context: the base at −3 and at +4 (A of ATG at +1), and its
  class: ``strong`` (purine at −3 and G at +4), ``adequate`` (one of the
  two), ``weak`` (neither) or ``unknown`` (fewer than three bases of 5′ UTR).

A cluster with no call is ``no_hit``. A call this reader cannot interpret
is ``refused``: on the minus strand, or under another codon table (its
starts and stops are not the standard code's), or reaching past its
consensus.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from constellation.annotation.schemas import HIT, NO_HIT, REFUSED
from constellation.sequencing.transcriptome.annotate.base import (
    ClusterFeatures,
    Descriptor,
    as_array,
    finish_table,
)

FEATURE_SET = "orf"
ADAPTER_VERSION = 1

#: The one codon table this reader interprets (NCBI table 1).
STANDARD_CODE = 1

REASON_STRAND = "orf_not_plus_strand"
REASON_CODE = "codon_table_not_standard"
REASON_BOUNDS = "orf_outside_consensus"

COMPLETENESS = ("complete", "5p_open", "3p_open", "open")
KOZAK = ("strong", "adequate", "weak", "unknown")

_SOURCE = "the atlas's recorded ORF call (C8) in its consensus"

DESCRIPTORS = (
    Descriptor(
        "cds_length",
        "int32",
        "length",
        "ORF length in nt, start codon through stop codon",
        _SOURCE,
    ),
    Descriptor(
        "utr5_length",
        "int32",
        "length",
        "nt of consensus before the start codon",
        _SOURCE,
    ),
    Descriptor(
        "utr3_length",
        "int32",
        "length",
        "nt of consensus after the stop codon",
        _SOURCE,
    ),
    Descriptor("start_atg", "bool", "flag", "the call begins with ATG", _SOURCE),
    Descriptor(
        "stop_codon", "bool", "flag", "the call ends with TAA, TAG or TGA", _SOURCE
    ),
    Descriptor(
        "start_bounded",
        "bool",
        "flag",
        "an in-frame stop lies in the 5′ UTR, so the ORF cannot extend 5′ in this consensus",
        _SOURCE,
    ),
    Descriptor(
        "completeness",
        "string",
        "category",
        "complete: bounded start and a stop; 5p_open: no upstream in-frame stop; "
        "3p_open: no stop; open: neither",
        _SOURCE,
        reducer="mode",
        levels=COMPLETENESS,
    ),
    Descriptor(
        "n_uatg",
        "int32",
        "count",
        "ATGs wholly in the 5′ UTR, any frame",
        _SOURCE,
        reducer="max",
    ),
    Descriptor(
        "n_uorf",
        "int32",
        "count",
        "upstream ATGs whose first in-frame stop ends at or before the start codon",
        _SOURCE,
        reducer="max",
    ),
    Descriptor(
        "n_overlapping_uorf",
        "int32",
        "count",
        "upstream ATGs whose first in-frame stop lies past the start codon, or "
        "that have none before the consensus ends",
        _SOURCE,
        reducer="max",
    ),
    Descriptor(
        "kozak_minus3",
        "string",
        "label",
        "the base at −3 (A of the ATG is +1)",
        _SOURCE,
    ),
    Descriptor("kozak_plus4", "string", "label", "the base at +4", _SOURCE),
    Descriptor(
        "kozak",
        "string",
        "category",
        "strong: purine at −3 and G at +4; adequate: one; weak: neither; "
        "unknown: fewer than 3 nt of 5′ UTR",
        _SOURCE,
        reducer="mode",
        levels=KOZAK,
    ),
)

_A, _C, _G, _T = (ord(c) for c in "ACGT")


def identity() -> dict:
    return {
        "name": FEATURE_SET,
        "adapter_version": ADAPTER_VERSION,
        "codon_table": STANDARD_CODE,
    }


def _buffer(consensus: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """The consensuses as one uppercase byte buffer and ``n + 1`` offsets
    into it (a null consensus is empty)."""
    arr = pc.utf8_upper(pc.fill_null(consensus, "")).cast(pa.large_string())
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks()
    _validity, offsets, data = arr.buffers()
    off = np.frombuffer(offsets, dtype=np.int64)[arr.offset : arr.offset + len(arr) + 1]
    base = int(off[0])
    off = off - base
    buf = (
        np.frombuffer(data, dtype=np.uint8)[base : base + int(off[-1])]
        if data is not None
        else np.empty(0, np.uint8)
    )
    return buf, off


def _codons(buf: np.ndarray, off: np.ndarray):
    """Positions of every ATG and every stop wholly inside its own
    consensus, with the consensus each lies in."""
    n = buf.size
    if n < 3:
        empty = np.empty(0, np.int64)
        return empty, empty, empty, empty
    b0, b1, b2 = buf[:-2], buf[1:-1], buf[2:]
    atg = (b0 == _A) & (b1 == _T) & (b2 == _G)
    stop = (b0 == _T) & (
        ((b1 == _A) & ((b2 == _A) | (b2 == _G))) | ((b1 == _G) & (b2 == _A))
    )

    def where(mask):
        p = np.flatnonzero(mask).astype(np.int64)
        seg = np.searchsorted(off, p, side="right") - 1
        inside = p + 3 <= off[seg + 1]
        return p[inside], seg[inside]

    pa_, sa = where(atg)
    ps, ss = where(stop)
    return pa_, sa, ps, ss


def compute_orf_features(
    cluster_id,
    consensus,
    orf_start,
    orf_end,
    orf_strand,
    codon_table,
) -> pa.Table:
    """The ``orf`` feature table of these clusters (one row each, sorted by
    ``cluster_id``): the descriptors' columns, ``state`` and ``reason``.

    Every argument is an array of one value per cluster. A null
    ``codon_table`` is read as the standard code (the caller has only ever
    used it); a call whose strand is not ``+``, null included, is refused."""
    cid = as_array(cluster_id, pa.int64())
    n = len(cid)
    buf, off = _buffer(as_array(consensus, pa.string()))
    length = np.diff(off)

    def ints(a):
        a = as_array(a, pa.int64())
        return np.asarray(
            pc.fill_null(a, -1).to_numpy(zero_copy_only=False)
        ), np.asarray(a.is_null().to_numpy(zero_copy_only=False))

    start, start_null = ints(orf_start)
    end, end_null = ints(orf_end)
    strand = as_array(orf_strand, pa.string())
    table = as_array(codon_table, pa.int64())

    called = ~start_null & ~end_null & (end > start)
    plus = np.asarray(
        pc.fill_null(pc.equal(strand, "+"), False).to_numpy(zero_copy_only=False)
    )
    standard = np.asarray(
        pc.fill_null(pc.equal(table, STANDARD_CODE), True).to_numpy(
            zero_copy_only=False
        )
    )
    in_bounds = (start >= 0) & (end <= length)

    reason = np.full(n, None, dtype=object)
    state = np.full(n, NO_HIT, dtype=object)
    refused_bounds = called & ~in_bounds
    refused_code = called & ~standard
    refused_strand = called & ~plus
    reason[refused_bounds] = REASON_BOUNDS
    reason[refused_code] = REASON_CODE
    reason[refused_strand] = REASON_STRAND
    refused = refused_bounds | refused_code | refused_strand
    state[refused] = REFUSED
    ok = called & ~refused
    state[ok] = HIT

    # Interpretation below only reads ``ok`` rows; the others get a harmless
    # call so every index stays inside the buffer.
    s = np.where(ok, start, 0)
    e = np.where(ok, end, 0)
    g_start = off[:-1] + s  # the start codon, in the buffer

    def base_at(pos, valid):
        out = np.zeros(n, dtype=np.uint8)
        out[valid] = buf[pos[valid]]
        return out

    def codon_is(pos, valid, *codons):
        hit = np.zeros(n, dtype=bool)
        v = valid & (pos + 3 <= off[1:])
        if not v.any():
            return hit
        p = pos[v]
        c = (
            buf[p].astype(np.int32) << 16
            | buf[p + 1].astype(np.int32) << 8
            | buf[p + 2]
        )
        want = np.array(
            [ord(x[0]) << 16 | ord(x[1]) << 8 | ord(x[2]) for x in codons],
            dtype=np.int32,
        )
        hit[v] = np.isin(c, want)
        return hit

    start_atg = codon_is(g_start, ok, "ATG")
    stop_codon = codon_is(off[:-1] + e - 3, ok & (e - s >= 3), "TAA", "TAG", "TGA")

    p_atg, s_atg, p_stop, s_stop = _codons(buf, off)
    # Stops keyed by (consensus, frame) then position, for "the next stop in
    # this frame at or after p" and "the last before p" by one search each.
    span = np.int64(buf.size + 1)
    frame_stop = (p_stop - off[s_stop]) % 3
    key_stop = (s_stop * 3 + frame_stop) * span + p_stop
    order = np.argsort(key_stop, kind="stable")
    key_stop = key_stop[order]
    p_stop_sorted = p_stop[order]

    # An in-frame stop upstream of the start codon.
    lane0 = (np.arange(n, dtype=np.int64) * 3 + s % 3) * span
    i = np.searchsorted(key_stop, lane0 + g_start, side="left") - 1
    has = i >= 0
    ic = np.clip(i, 0, max(key_stop.size - 1, 0))
    start_bounded = (
        ok & has & (key_stop[ic] // span == lane0 // span)
        if key_stop.size
        else np.zeros(n, bool)
    )

    # Upstream ATGs: wholly before the start codon.
    local_atg = p_atg - off[s_atg]
    up = ok[s_atg] & (local_atg + 3 <= s[s_atg])
    pu, su = p_atg[up], s_atg[up]
    lane = (su * 3 + (pu - off[su]) % 3) * span
    j = np.searchsorted(key_stop, lane + pu + 3, side="left")
    jc = np.clip(j, 0, max(key_stop.size - 1, 0))
    found = (
        (j < key_stop.size) & (key_stop[jc] // span == lane // span)
        if key_stop.size
        else np.zeros(pu.size, bool)
    )
    # where() evaluates both branches: with no stop in the batch there is
    # nothing to index, and nothing is found.
    stop_end_local = (
        np.where(found, p_stop_sorted[jc] - off[su] + 3, np.iinfo(np.int64).max)
        if key_stop.size
        else np.full(pu.size, np.iinfo(np.int64).max, np.int64)
    )
    contained = found & (stop_end_local <= s[su])
    n_uatg = np.bincount(su, minlength=n).astype(np.int32)
    n_uorf = np.bincount(su[contained], minlength=n).astype(np.int32)
    n_overlap = n_uatg - n_uorf

    # Kozak: −3 and +4.
    has_m3 = ok & (s >= 3)
    m3 = base_at(g_start - 3, has_m3)
    p4 = base_at(g_start + 3, ok & (g_start + 3 < off[1:]))
    purine = (m3 == _A) | (m3 == _G)
    g4 = p4 == _G
    kozak = np.where(
        ~has_m3,
        "unknown",
        np.where(purine & g4, "strong", np.where(purine | g4, "adequate", "weak")),
    )

    def letters(codes, valid):
        out = np.full(n, None, dtype=object)
        out[valid] = [chr(c) for c in codes[valid]]
        return pa.array(out, pa.string())

    completeness = np.where(
        start_bounded,
        np.where(stop_codon, "complete", "3p_open"),
        np.where(stop_codon, "5p_open", "open"),
    )
    values = {
        "cds_length": pa.array(e - s, pa.int32()),
        "utr5_length": pa.array(s, pa.int32()),
        "utr3_length": pa.array(length - e, pa.int32()),
        "start_atg": pa.array(start_atg),
        "stop_codon": pa.array(stop_codon),
        "start_bounded": pa.array(start_bounded),
        "completeness": pa.array(completeness, pa.string()),
        "n_uatg": pa.array(n_uatg),
        "n_uorf": pa.array(n_uorf),
        "n_overlapping_uorf": pa.array(n_overlap),
        "kozak_minus3": letters(m3, has_m3),
        "kozak_plus4": letters(p4, ok & (g_start + 3 < off[1:])),
        "kozak": pa.array(kozak, pa.string()),
    }
    return finish_table(
        cid,
        values,
        pa.array(state, pa.string()),
        pa.array(reason, pa.string()),
        DESCRIPTORS,
    )


_INDEX_COLUMNS = ["cluster_id", "orf_start", "orf_end", "orf_strand", "codon_table"]


def orf_features(
    atlas, cluster_ids=None, *, batch_rows: int = 65_536
) -> ClusterFeatures:
    """The ``orf`` feature set of an atlas's clusters (all, or
    ``cluster_ids``), streamed through ``tables/sequences.parquet`` a batch
    at a time."""
    index = atlas.index.select(_INDEX_COLUMNS)
    if cluster_ids is not None:
        wanted = pa.array(np.unique(np.asarray(cluster_ids, dtype=np.int64)))
        index = index.filter(pc.is_in(index.column("cluster_id"), value_set=wanted))
    ids = index.column("cluster_id").to_numpy()
    parts = []
    path = Path(atlas.path) / "tables" / "sequences.parquet"
    seen = 0
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=batch_rows, columns=["cluster_id", "consensus"]
    ):
        b_ids = batch.column(0).to_numpy()
        pos = np.searchsorted(ids, b_ids)
        pos_c = np.clip(pos, 0, max(ids.size - 1, 0))
        keep = (
            (pos < ids.size) & (ids[pos_c] == b_ids)
            if ids.size
            else np.zeros(b_ids.size, bool)
        )
        if not keep.any():
            continue
        rows = pos_c[keep]
        sub = index.take(pa.array(rows))
        parts.append(
            compute_orf_features(
                sub.column("cluster_id"),
                batch.column(1).filter(pa.array(keep)),
                sub.column("orf_start"),
                sub.column("orf_end"),
                sub.column("orf_strand"),
                sub.column("codon_table"),
            )
        )
        seen += int(keep.sum())
    if seen != ids.size:
        raise ValueError(
            f"{path}: {ids.size - seen} of the {ids.size} clusters asked for have no consensus"
        )
    table = (
        pa.concat_tables(parts).sort_by("cluster_id")
        if parts
        else compute_orf_features([], [], [], [], [], [])
    )
    out = ClusterFeatures(FEATURE_SET, table, DESCRIPTORS, identity())
    out.report = {"n_clusters": table.num_rows, "states": out.state_counts()}
    return out


__all__ = [
    "COMPLETENESS",
    "DESCRIPTORS",
    "FEATURE_SET",
    "KOZAK",
    "compute_orf_features",
    "identity",
    "orf_features",
]
