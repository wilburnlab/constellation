"""A group aligned to a frame, a page's wire (docs/plans/explore-v2.md §3.7):
every member rebuilt exactly from the frame and the tables alone; terminal
insertions, clips and overhangs told apart; the similarity order; sequences
through the FASTA index or the parquet fallback alike; a consensus that is
not the index's left out."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from _explore_fixtures import explore_atlas  # noqa: E402

from constellation.sequencing.transcriptome.atlas.group import (  # noqa: E402
    END_CLIP,
    END_NONE,
    END_OVERHANG,
    GroupTables,
    rebuild_member,
)
from constellation.sequencing.transcriptome.atlas.read import (  # noqa: E402
    AtlasError,
    align_group,
    open_atlas,
)

BASES = "ACGT"


def _rand(rng, n: int) -> str:
    return "".join(rng.choice(list(BASES), n))


def _sub(seq: str, at: int, rng) -> str:
    other = [b for b in BASES if b != seq[at]]
    return seq[:at] + str(rng.choice(other)) + seq[at + 1 :]


def _family(seed: int = 7) -> dict[int, str]:
    """A frame (cluster 0) and members of known shapes."""
    rng = np.random.default_rng(seed)
    f = _rand(rng, 700)
    fam = {
        0: f,
        1: _sub(_sub(_sub(f, 100, rng), 300, rng), 520, rng),  # three substitutions
        2: f[:250] + f[255:],  # five frame columns deleted
        3: f[:400] + "GATTACA" + f[400:],  # seven bases inserted
        4: f[120:],  # 5' truncated: no unaligned 5' end
        5: _rand(rng, 40) + f,  # 5' overhang, member longer than the frame
        6: f[:600] + _rand(rng, 60),  # 3' clip: sequence beside an internal end
        7: _rand(rng, 650),  # unrelated
        8: f[200:420],  # short: covers under half the frame
        9: f[:333] + "N" + f[334:],  # an ambiguous base
        10: _rand(rng, 30) + _sub(f, 50, rng) + _rand(rng, 30),  # overhangs both ends
        11: f[:150] + f[160:450] + "TTTTTT" + f[450:690],  # deletion, insertion, 3' short
    }
    return fam


@pytest.fixture(scope="module")
def family_atlas(tmp_path_factory):
    fam = _family()
    built = explore_atlas(tmp_path_factory.mktemp("group"), consensus=fam, annotation=False)
    return fam, built


def _members(tables: GroupTables):
    rows = tables.rows.to_pylist()
    deps = tables.departures.to_pylist()
    ins = tables.insertions.to_pylist()
    for i, r in enumerate(rows):
        yield (
            r,
            [(d["col"], d["allele"], d["base"]) for d in deps if d["read_idx"] == i],
            [(x["before_col"], x["bases"].decode("latin-1")) for x in ins if x["read_idx"] == i],
        )


def _rebuilt(tables: GroupTables, r, d, x) -> str:
    return rebuild_member(
        tables.frame_sequence, r["span_lo"], r["span_hi"], r["end5_bases"], r["end3_bases"], d, x
    )


def test_every_member_is_rebuilt_from_the_frame_and_the_tables(family_atlas) -> None:
    fam, built = family_atlas
    atlas = open_atlas(built.atlas_dir)
    t = align_group(atlas, 0, list(fam))
    assert t.frame == 0 and t.frame_sequence == fam[0]
    assert t.sequence_source == "fasta"
    seen = set()
    for r, d, x in _members(t):
        seen.add(r["cluster_id"])
        if not r["aligned"]:
            assert r["sequence"] == fam[r["cluster_id"]] and r["reason"]
            assert d == [] and x == []
            continue
        assert _rebuilt(t, r, d, x) == fam[r["cluster_id"]], r["cluster_id"]
        # insertions strictly inside the span; departures inside it
        assert all(r["span_lo"] < b < r["span_hi"] for b, _ in x)
        assert all(r["span_lo"] <= c < r["span_hi"] for c, _, _ in d)
        assert r["n_substitutions"] == sum(1 for _, a, _ in d if a != 4)
        assert r["n_deleted"] == sum(1 for _, a, _ in d if a == 4)
        assert r["n_inserted"] == sum(len(b) for _, b in x)
    assert seen == set(fam)


def test_ends_and_events_are_told_apart(family_atlas) -> None:
    fam, built = family_atlas
    t = align_group(open_atlas(built.atlas_dir), 0, list(fam))
    by = {r["cluster_id"]: (r, d, x) for r, d, x in _members(t)}
    n = len(fam[0])
    r, d, x = by[1]
    assert (r["span_lo"], r["span_hi"], r["n_substitutions"], r["n_deleted"]) == (0, n, 3, 0)
    assert sorted(c for c, _, _ in d) == [100, 300, 520]
    r, d, x = by[2]
    assert r["n_deleted"] == 5 and r["n_substitutions"] == 0
    r, d, x = by[3]
    # unit-cost edit distance may write one inserted run as several (the
    # aligner's choice among equal-cost placements); its bases are kept
    assert r["n_inserted"] == 7 and r["n_substitutions"] == 0 and r["n_deleted"] == 0
    assert all(390 <= b <= 410 for b, _ in x)
    r, _, _ = by[4]
    assert (r["span_lo"], r["end5_kind"], r["end5_bases"]) == (120, END_NONE, "")
    # sequence beyond the frame's 5' end is an overhang, never an insertion
    r, _, x = by[5]
    assert (r["span_lo"], r["end5_kind"], len(r["end5_bases"])) == (0, END_OVERHANG, 40)
    assert x == []
    # sequence beside an end inside the frame is a clip
    r, _, _ = by[6]
    assert r["span_hi"] < n and r["end3_kind"] == END_CLIP and len(r["end3_bases"]) >= 55
    r, _, _ = by[10]
    assert r["end5_kind"] == END_OVERHANG and r["end3_kind"] == END_OVERHANG
    assert r["n_substitutions"] == 1
    r, d, _ = by[9]
    assert [(c, a, chr(b)) for c, a, b in d] == [(333, 5, "N")]
    r, _, _ = by[7]
    assert r["aligned"] is False and r["span_lo"] == -1 and r["identity"] is None
    assert r["reason"] in ("no alignment to the frame", "placed on less than half the shorter sequence"), r["reason"]


def test_members_are_in_similarity_order(family_atlas) -> None:
    fam, built = family_atlas
    t = align_group(open_atlas(built.atlas_dir), 0, list(fam))
    rows = t.rows.to_pylist()
    ids = [r["cluster_id"] for r in rows]
    assert ids[0] == 0  # the frame first
    assert ids[-1] == 7  # unaligned last
    n = len(fam[0])
    covering = [r for r in rows[1:] if r["aligned"] and r["span_hi"] - r["span_lo"] >= n / 2]
    short = [r for r in rows[1:] if r["aligned"] and r["span_hi"] - r["span_lo"] < n / 2]
    assert [r["cluster_id"] for r in short] == [8]
    assert rows.index(short[0]) > max(rows.index(r) for r in covering)
    ident = [r["identity"] for r in covering]
    assert ident == sorted(ident, reverse=True)
    # the 5'-truncated member is a perfect match over its span
    assert next(r for r in rows if r["cluster_id"] == 4)["identity"] == 1.0


def test_random_members_round_trip() -> None:
    """Many random edits of a frame, rebuilt exactly, through the aligner
    alone (no atlas)."""
    from constellation.sequencing.transcriptome.atlas.group import _align_member

    rng = np.random.default_rng(11)
    for trial in range(60):
        f = _rand(rng, int(rng.integers(200, 900)))
        m = f
        for _ in range(int(rng.integers(0, 8))):
            at = int(rng.integers(1, len(m) - 1))
            k = rng.integers(3)
            if k == 0:
                m = _sub(m, at, rng)
            elif k == 1:
                m = m[:at] + m[at + int(rng.integers(1, 4)) :]
            else:
                m = m[:at] + _rand(rng, int(rng.integers(1, 6))) + m[at:]
        lo, hi = int(rng.integers(0, 60)), int(rng.integers(0, 60))
        m = m[lo : len(m) - hi]
        if rng.random() < 0.4:
            m = _rand(rng, int(rng.integers(1, 50))) + m
        if rng.random() < 0.4:
            m = m + _rand(rng, int(rng.integers(1, 50)))
        fb = np.frombuffer(f.encode(), dtype=np.uint8)
        got = _align_member(trial, m, f, fb)
        if not got.aligned:
            continue
        assert rebuild_member(f, got.span_lo, got.span_hi, got.end5, got.end3, got.deps, got.ins) == m
        assert all(got.span_lo < b < got.span_hi for b, _ in got.ins)


def test_fasta_and_parquet_give_the_same_tables(family_atlas, tmp_path) -> None:
    fam, built = family_atlas
    plain = explore_atlas(tmp_path, consensus=fam, annotation=False, fasta=False)
    a = align_group(open_atlas(built.atlas_dir), 0, list(fam))
    b = align_group(open_atlas(plain.atlas_dir), 0, list(fam))
    assert b.sequence_source == "parquet"
    assert any("no fasta/" in w for w in b.warnings)
    for name in ("rows", "departures", "insertions"):
        assert getattr(a, name).equals(getattr(b, name)), name


def test_a_consensus_that_is_not_the_indexs_is_left_out(tmp_path) -> None:
    fam = _family()
    built = explore_atlas(tmp_path, consensus=fam, annotation=False, fasta=False)
    path = built.revision_dir / "tables" / "sequences.parquet"
    t = pq.read_table(path)
    seqs = t.column("consensus").to_pylist()
    seqs[3] = seqs[3][:-1] + ("A" if seqs[3][-1] != "A" else "C")
    pq.write_table(t.set_column(t.schema.get_field_index("consensus"), "consensus", [seqs]), path)
    got = align_group(open_atlas(built.atlas_dir), 0, list(fam))
    row = next(r for r in got.rows.to_pylist() if r["cluster_id"] == 3)
    assert row["aligned"] is False and row["reason"] == "its consensus could not be read"
    assert any("do not match the index's digest" in w for w in got.warnings)
    # the frame's own consensus must be the index's
    with pytest.raises(AtlasError, match="frame"):
        align_group(open_atlas(built.atlas_dir), 3, [0, 1])


def test_an_id_the_atlas_does_not_hold_is_refused(family_atlas) -> None:
    fam, built = family_atlas
    with pytest.raises(AtlasError, match="no cluster 999"):
        align_group(open_atlas(built.atlas_dir), 0, [1, 999])


def test_check_is_called_and_can_stop_the_work(family_atlas) -> None:
    fam, built = family_atlas

    class Stop(Exception):
        pass

    def check():
        raise Stop

    with pytest.raises(Stop):
        align_group(open_atlas(built.atlas_dir), 0, list(fam), check=check)
