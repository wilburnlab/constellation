"""Random access to an indexed FASTA, plain or bgzipped.

A FASTA indexed by ``samtools faidx`` has a ``.fai`` beside it (one line a
record: name, length, offset of its first base, bases per line, bytes per
line); a bgzipped one also has a ``.gzi`` (where each BGZF block starts, in
the compressed and the uncompressed file). :class:`FastaIndex` reads both
once and then fetches any record by seeking to the block that holds it and
decompressing only the blocks it spans, the way htslib's ``faidx_fetch_seq``
does, without htslib.

Why not pysam's ``FastaFile``: opening one keeps every name in a hash table
and a Python tuple (on a 1.67M-record FASTA, 12.5 s and 525 MB), and its
handle cannot be shared between threads. Here the index is Arrow and numpy
(about 35 bytes a record), opened in about a second, and every fetch opens
its own file, so one index serves any number of threads.
"""

from __future__ import annotations

import struct
import threading
import zlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from constellation.core.io.text import is_gzip

__all__ = ["FastaIndex", "FastaIndexError"]

_BGZF_MAGIC = b"\x1f\x8b\x08\x04"


class FastaIndexError(ValueError):
    """The FASTA or its index cannot be read as an indexed FASTA."""


class FastaIndex:
    """An indexed FASTA at ``path``, its index at ``path + '.fai'`` (and,
    when ``path`` is gzip-compressed, ``path + '.gzi'``; a gzip that is not
    BGZF, or has no ``.gzi``, is refused).

    ``names`` are the records in file order; :meth:`rows` finds names,
    :meth:`fetch_rows` / :meth:`fetch_many` / :meth:`fetch` return whole
    sequences, line breaks removed."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        fai = Path(str(self.path) + ".fai")
        if not fai.is_file():
            raise FastaIndexError(f"{self.path}: no index at {fai}")
        table = pacsv.read_csv(
            fai,
            read_options=pacsv.ReadOptions(
                column_names=["name", "length", "offset", "linebases", "linewidth"],
                block_size=1 << 24,
            ),
            parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False),
            convert_options=pacsv.ConvertOptions(
                column_types={
                    "name": pa.string(),
                    "length": pa.int64(),
                    "offset": pa.int64(),
                    "linebases": pa.int64(),
                    "linewidth": pa.int64(),
                },
                include_columns=["name", "length", "offset", "linebases", "linewidth"],
            ),
        )
        self.names: pa.Array = table.column("name").combine_chunks()
        self.lengths = table.column("length").to_numpy()
        self._offset = table.column("offset").to_numpy()
        self._linebases = table.column("linebases").to_numpy()
        self._linewidth = table.column("linewidth").to_numpy()
        if np.any(self._linebases[self.lengths > 0] <= 0):
            raise FastaIndexError(f"{fai}: a record with no bases per line")
        self._lock = threading.Lock()
        self._sorted: tuple[np.ndarray, np.ndarray] | None = None
        self._bgzf = is_gzip(self.path)
        if self._bgzf:
            with open(self.path, "rb") as fh:
                if fh.read(4) != _BGZF_MAGIC:
                    raise FastaIndexError(f"{self.path}: gzip, but not BGZF (bgzip it)")
            gzi = Path(str(self.path) + ".gzi")
            if not gzi.is_file():
                raise FastaIndexError(f"{self.path}: BGZF with no {gzi.name}")
            raw = np.fromfile(gzi, dtype="<u8")
            if raw.size < 1 or raw.size != 1 + 2 * int(raw[0]):
                raise FastaIndexError(f"{gzi}: not a .gzi")
            pairs = raw[1:].reshape(-1, 2).astype(np.int64)
            # The first block, at 0 in both, is implicit.
            self._comp = np.concatenate([[0], pairs[:, 0]])
            self._uncomp = np.concatenate([[0], pairs[:, 1]])

    def __len__(self) -> int:
        return len(self.names)

    def _lookup(self) -> tuple[np.ndarray, np.ndarray]:
        """The names sorted, as fixed-width bytes, and the row of each, made
        on first use and kept (a hash of every name per call cost 1.45 s on
        1.67M names; a binary search costs microseconds)."""
        with self._lock:
            if self._sorted is None:
                # as UTF-8 bytes, like the names asked (numpy would encode
                # a str as ASCII, and one non-ASCII name failed every lookup)
                raw = self.names.cast(pa.binary())
                order = pc.sort_indices(raw).to_numpy()
                keys = np.array(raw.take(pa.array(order)).to_numpy(zero_copy_only=False), dtype=np.bytes_)
                self._sorted = (keys, order.astype(np.int64))
            return self._sorted

    def rows(self, names: Iterable[str]) -> np.ndarray:
        """The row of each of ``names``, -1 where there is none (a name
        repeated in the index gives one of its rows)."""
        names = list(names)
        if not names:
            return np.empty(0, np.int64)
        keys, order = self._lookup()
        query = np.array([n.encode("utf-8") for n in names], dtype=np.bytes_)
        at = np.searchsorted(keys, query)
        inside = at < len(keys)
        hit = np.zeros(len(names), bool)
        hit[inside] = keys[at[inside]] == query[inside]
        return np.where(hit, order[np.minimum(at, len(keys) - 1)], -1).astype(np.int64)

    def _span(self, row: int) -> tuple[int, int]:
        """The uncompressed byte range of record ``row``'s bases."""
        n = int(self.lengths[row])
        start = int(self._offset[row])
        if n == 0:
            return start, start
        lb, lw = int(self._linebases[row]), int(self._linewidth[row])
        last = n - 1
        return start, start + (last // lb) * lw + last % lb + 1

    def fetch_rows(self, rows: Sequence[int]) -> list[str]:
        """The sequence of each record in ``rows``, in that order. Records are
        read in file order, each BGZF block decompressed at most once a call."""
        rows = [int(r) for r in rows]
        for r in rows:
            if not 0 <= r < len(self.names):
                raise IndexError(f"{self.path}: no record {r}")
        out: list[str] = [""] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: self._offset[rows[i]])
        with open(self.path, "rb") as fh:
            reader = _BgzfReader(fh, self._comp, self._uncomp) if self._bgzf else None
            for i in order:
                lo, hi = self._span(rows[i])
                if reader is None:
                    fh.seek(lo)
                    raw = fh.read(hi - lo)
                else:
                    raw = reader.read(lo, hi)
                if len(raw) != hi - lo:
                    raise FastaIndexError(f"{self.path}: record {rows[i]} runs past the end of the file")
                seq = raw.replace(b"\n", b"").replace(b"\r", b"")
                if b">" in seq:
                    raise FastaIndexError(
                        f"{self.path}: record {self.names[rows[i]].as_py()} runs into the next "
                        "record: its index does not describe this file"
                    )
                if len(seq) != self.lengths[rows[i]]:
                    raise FastaIndexError(
                        f"{self.path}: record {self.names[rows[i]].as_py()} has {len(seq)} bases, "
                        f"its index says {int(self.lengths[rows[i]])}"
                    )
                out[i] = seq.decode("ascii")
        return out

    def fetch_many(self, names: Iterable[str]) -> dict[str, str]:
        """The sequence of each of ``names`` that the index holds."""
        names = list(names)
        rows = self.rows(names)
        have = [(n, int(r)) for n, r in zip(names, rows) if r >= 0]
        seqs = self.fetch_rows([r for _, r in have])
        return {n: s for (n, _), s in zip(have, seqs)}

    def fetch(self, name: str) -> str:
        """One record's sequence; ``KeyError`` when there is none."""
        got = self.fetch_many([name])
        if name not in got:
            raise KeyError(f"{self.path}: no record {name!r}")
        return got[name]


class _BgzfReader:
    """Reads uncompressed byte ranges of a BGZF file through its block
    table, keeping the last block decompressed (reads in file order touch
    each block once)."""

    def __init__(self, fh, comp: np.ndarray, uncomp: np.ndarray) -> None:
        self._fh = fh
        self._comp = comp
        self._uncomp = uncomp
        self._block_at = -1
        self._block = b""

    def _load(self, i: int) -> bytes:
        if i != self._block_at:
            self._fh.seek(int(self._comp[i]))
            self._block = _read_block(self._fh)
            self._block_at = i
        return self._block

    def read(self, lo: int, hi: int) -> bytes:
        if hi <= lo:
            return b""
        i = int(np.searchsorted(self._uncomp, lo, side="right")) - 1
        parts = []
        pos = lo
        while pos < hi and i < len(self._uncomp):
            block = self._load(i)
            start = int(self._uncomp[i])
            if not block:
                break
            parts.append(block[pos - start : min(hi, start + len(block)) - start])
            pos = start + len(block)
            i += 1
        return b"".join(parts)


def _read_block(fh) -> bytes:
    """The decompressed contents of the BGZF block at ``fh``'s position."""
    head = fh.read(12)
    if len(head) < 12:
        return b""
    if head[:4] != _BGZF_MAGIC:
        raise FastaIndexError("not a BGZF block where the .gzi says one starts")
    (xlen,) = struct.unpack("<H", head[10:12])
    extra = fh.read(xlen)
    bsize = None
    k = 0
    while k + 4 <= len(extra):
        si1, si2, slen = extra[k], extra[k + 1], struct.unpack("<H", extra[k + 2 : k + 4])[0]
        if si1 == 66 and si2 == 67 and slen == 2:
            (bsize,) = struct.unpack("<H", extra[k + 4 : k + 6])
        k += 4 + slen
    if bsize is None:
        raise FastaIndexError("a BGZF block without its size")
    rest = fh.read(bsize + 1 - 12 - xlen)
    data = zlib.decompress(rest[:-8], -15)
    (isize,) = struct.unpack("<I", rest[-4:])
    if isize != len(data):
        raise FastaIndexError("a BGZF block whose size does not match its contents")
    return data
