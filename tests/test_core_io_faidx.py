"""``core.io.faidx``: random access to an indexed FASTA, plain or BGZF,
checked against hand-made indexes and, where pysam is installed, against
htslib's own fetch."""

from __future__ import annotations

import gzip
import random
import threading
from pathlib import Path

import numpy as np
import pytest

from constellation.core.io.faidx import FastaIndex, FastaIndexError


def _records(n: int, seed: int = 0, long_every: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        length = rng.choice([0, 1, 59, 60, 61, 120, 333]) if i % long_every else rng.randint(70_000, 150_000)
        out.append((f"cluster_{i * 3 + 1}", "".join(rng.choice("ACGTN") for _ in range(length))))
    return out


def _write_plain(path: Path, records, width: int = 60, eol: str = "\n") -> None:
    """A FASTA and its ``.fai``, written by hand (the format samtools gives)."""
    fai = []
    with open(path, "wb") as fh:
        for name, seq in records:
            fh.write(f">{name} some description{eol}".encode())
            offset = fh.tell()
            for k in range(0, len(seq), width):
                fh.write(seq[k : k + width].encode() + eol.encode())
            fai.append(f"{name}\t{len(seq)}\t{offset}\t{width}\t{width + len(eol)}\n")
    Path(str(path) + ".fai").write_text("".join(fai), encoding="utf-8")


def test_plain_fasta_every_record_and_line_shape(tmp_path):
    recs = _records(40)
    for eol in ("\n", "\r\n"):
        p = tmp_path / f"plain{len(eol)}.fa"
        _write_plain(p, recs, width=60, eol=eol)
        fx = FastaIndex(p)
        assert len(fx) == len(recs)
        got = fx.fetch_many([n for n, _ in recs])
        assert got == dict(recs)
        # rows in any order, repeated
        rows = [5, 0, 5, 39]
        assert fx.fetch_rows(rows) == [recs[r][1] for r in rows]


def test_missing_names_and_empty_queries(tmp_path):
    recs = _records(10)
    p = tmp_path / "a.fa"
    _write_plain(p, recs)
    fx = FastaIndex(p)
    assert fx.rows([]).tolist() == []
    assert fx.rows(["nope", recs[3][0], "cluster_", "zzzz", ""]).tolist() == [-1, 3, -1, -1, -1]
    assert fx.fetch_many(["nope"]) == {}
    with pytest.raises(KeyError):
        fx.fetch("nope")
    with pytest.raises(IndexError):
        fx.fetch_rows([10])


def test_names_beyond_ascii(tmp_path):
    # Codex, 2026-12-17: one non-ASCII name failed every lookup, its own
    # and every ASCII one's.
    recs = [("normal", "ACGT"), ("café", "GGCC"), ("zeta", "TTAA"), ("ünï_cødé", "CA"), ("a", "N")]
    p = tmp_path / "u.fa"
    _write_plain(p, recs)
    fx = FastaIndex(p)
    assert fx.fetch("normal") == "ACGT"
    assert fx.fetch("café") == "GGCC"
    assert fx.fetch_many([n for n, _ in recs]) == dict(recs)
    assert fx.rows(["ünï_cødé", "cafe", "café", "missing", "zeta"]).tolist() == [3, -1, 1, -1, 2]
    with pytest.raises(KeyError):
        fx.fetch("cafe")


def test_an_index_that_disagrees_with_the_file_is_refused(tmp_path):
    p = tmp_path / "a.fa"
    _write_plain(p, [("x", "ACGT" * 30)])
    offset = Path(str(p) + ".fai").read_text().split("\t")[2]
    # one base fewer than the file holds: the read stops early, mid-line
    Path(str(p) + ".fai").write_text(f"x\t119\t{offset}\t60\t61\n")
    assert FastaIndex(p).fetch("x") == ("ACGT" * 30)[:119]
    # one more: the read runs into the next header
    Path(str(p) + ".fai").write_text(f"x\t121\t{offset}\t60\t61\n")
    with pytest.raises(FastaIndexError, match="past the end"):
        FastaIndex(p).fetch("x")
    _write_plain(p, [("x", "ACGT" * 30), ("z", "A" * 5)])
    Path(str(p) + ".fai").write_text(f"x\t125\t{offset}\t60\t61\n")
    with pytest.raises(FastaIndexError, match="runs into the next record"):
        FastaIndex(p).fetch("x")
    Path(str(p) + ".fai").write_text(f"x\t120\t{offset}\t60\t61\ny\t999\t10000\t60\t61\n")
    with pytest.raises(FastaIndexError, match="past the end"):
        FastaIndex(p).fetch("y")


def test_no_index_or_gzip_that_is_not_bgzf_is_refused(tmp_path):
    p = tmp_path / "a.fa"
    p.write_text(">x\nACGT\n")
    with pytest.raises(FastaIndexError, match="no index"):
        FastaIndex(p)
    g = tmp_path / "b.fa.gz"
    with gzip.open(g, "wb") as fh:
        fh.write(b">x\nACGT\n")
    Path(str(g) + ".fai").write_text("x\t4\t3\t4\t5\n")
    with pytest.raises(FastaIndexError, match="not BGZF"):
        FastaIndex(g)


@pytest.fixture
def bgzf(tmp_path):
    pysam = pytest.importorskip("pysam")
    recs = _records(60, seed=3)
    plain = tmp_path / "c.fa"
    _write_plain(plain, recs, width=70)
    out = tmp_path / "c.fa.gz"
    pysam.tabix_compress(str(plain), str(out), force=True)
    pysam.faidx(str(out))
    assert Path(str(out) + ".gzi").is_file()
    return out, recs, pysam


def test_bgzf_agrees_with_htslib_across_block_boundaries(bgzf):
    out, recs, pysam = bgzf
    fx = FastaIndex(out)
    ref = pysam.FastaFile(str(out))
    names = [n for n, _ in recs]
    got = fx.fetch_many(names)
    # samtools leaves a zero-length record out of the index it writes
    assert got == {n: s for n, s in recs if s}
    assert all(got[n] == ref.fetch(n) for n in got)
    # records many blocks long are among them
    assert max(len(s) for _, s in recs) > 2 * 65_536


def test_bgzf_without_its_gzi_is_refused(bgzf):
    out, _, _ = bgzf
    Path(str(out) + ".gzi").unlink()
    with pytest.raises(FastaIndexError, match="gzi"):
        FastaIndex(out)


def test_one_index_serves_many_threads(bgzf):
    out, recs, _ = bgzf
    fx = FastaIndex(out)
    want = {n: s for n, s in recs if s}
    errors: list[BaseException] = []

    def work(seed):
        try:
            names = random.Random(seed).sample(list(want), 25)
            got = fx.fetch_many(names)
            assert got == {n: want[n] for n in names}
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s,)) for s in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert isinstance(fx.rows(["cluster_1"]), np.ndarray)
