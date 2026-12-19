"""minimap2's behaviour with a multi-part index, pinned (PR3b P0a).

A multi-part index changes which alignments are primary: each part has its own
primary, so a query matching two identical contigs on two parts gets two
primaries at MAPQ 60, where a one-part index gives a primary and a secondary at
MAPQ 0. That is why the atlas's `genome` stage maps only with a one-part index
(docs/plans/genome-frame.md §2.3). minimap2's remedy, `--split-prefix`, refuses
`--cs`, which the stage needs. These tests hold the installed minimap2 to both
facts, so a release that changes either is noticed.
"""

from __future__ import annotations

import random
import shutil
import subprocess

import pytest

MINIMAP2 = shutil.which("minimap2")
pytestmark = pytest.mark.skipif(MINIMAP2 is None, reason="minimap2 not on PATH")

FLAGS = ["-ax", "splice", "-uf", "--secondary=yes", "-N", "5"]


@pytest.fixture(scope="module")
def twin_reference(tmp_path_factory):
    """Two contigs holding the same 20 kb between different flanks, and a query
    from inside it."""
    d = tmp_path_factory.mktemp("twins")
    rng = random.Random(20261217)

    def seq(n):
        return "".join(rng.choice("ACGT") for _ in range(n))

    core = seq(20_000)
    (d / "ref.fa").write_text(
        f">a\n{seq(5_000)}{core}{seq(5_000)}\n>b\n{seq(5_000)}{core}{seq(5_000)}\n"
    )
    (d / "q.fa").write_text(f">q\n{core[3_000:5_000]}\n")
    return d


def _index(d, name, extra=()):
    subprocess.run(
        [MINIMAP2, "-x", "splice", *extra, "-d", str(d / name), str(d / "ref.fa")],
        check=True,
        capture_output=True,
    )
    return d / name


def _records(d, index, extra=()):
    out = subprocess.run(
        [MINIMAP2, *FLAGS, *extra, str(index), str(d / "q.fa")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = [line.split("\t") for line in out.splitlines() if not line.startswith("@")]
    return [(r[2], int(r[1]), int(r[4])) for r in rows]


def test_a_one_part_index_gives_one_primary(twin_reference):
    index = _index(twin_reference, "one.mmi")
    recs = _records(twin_reference, index, ["--cs"])
    primaries = [r for r in recs if not r[1] & (0x100 | 0x800)]
    secondaries = [r for r in recs if r[1] & 0x100]
    assert len(primaries) == 1
    assert len(secondaries) == 1
    assert {r[2] for r in recs} == {0}


def test_a_two_part_index_gives_two_primaries(twin_reference):
    index = _index(twin_reference, "two.mmi", ["-I", "10k"])
    recs = _records(twin_reference, index, ["--cs"])
    primaries = [r for r in recs if not r[1] & (0x100 | 0x800)]
    assert len(primaries) == 2
    assert {r[0] for r in primaries} == {"a", "b"}
    assert {r[2] for r in primaries} == {60}


def test_split_prefix_refuses_cs(twin_reference):
    index = _index(twin_reference, "two_sp.mmi", ["-I", "10k"])
    run = subprocess.run(
        [
            MINIMAP2,
            *FLAGS,
            "--cs",
            "--split-prefix",
            str(twin_reference / "sp"),
            str(index),
            str(twin_reference / "q.fa"),
        ],
        capture_output=True,
        text=True,
    )
    assert "--cs or --MD doesn't work with --split-prefix" in run.stderr
