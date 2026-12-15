"""``annotation.keys``: the protein a result is stored under, and its key
(PR2 P0; review of 2026-12-07, P8)."""

from __future__ import annotations

import pyarrow.parquet as pq
import pytest
import xxhash

from constellation.annotation.keys import (
    PROTEIN_KEY_TABLE,
    ProteinKeyError,
    canonical_protein,
    protein_key,
    protein_keys,
    seq_digest,
)
from constellation.core.ids import content_id


def test_a_protein_in_the_em_s_form_is_its_own_canonical_form():
    p = "MKVLAAGIVGLLLAGCSSPEEKKPAAEAPKAAPEASPEAS"
    assert canonical_protein(p) == p


@pytest.mark.parametrize(
    ("given", "canonical"),
    [
        ("mkvl", "MKVL"),
        ("MKVL*", "MKVL"),
        ("mkvl*", "MKVL"),
        (" MKVL\n", "MKVL"),
        ("M", "M"),
        ("MKUXBZJO", "MKUXBZJO"),
    ],
)
def test_case_and_one_terminal_stop_are_folded(given, canonical):
    assert canonical_protein(given) == canonical
    assert protein_key(given) == protein_key(canonical)


@pytest.mark.parametrize("bad", ["", "*", "MK*VL", "MKVL**", "MK-VL", "MK VL", "MK1VL"])
def test_what_is_not_one_protein_is_refused(bad):
    with pytest.raises(ProteinKeyError):
        canonical_protein(bad)


def test_the_key_is_the_recipe_the_em_and_the_atlas_use():
    p = "MKVLAAGIVGLLLAGCSSPEEKK"
    cid, digest = protein_key(p)
    assert cid == content_id(p) == xxhash.xxh64_intdigest(p.encode()) & ((1 << 63) - 1)
    assert digest == seq_digest(p) == xxhash.xxh3_128_digest(p.encode("ascii"))
    assert len(digest) == 16 and cid >= 0


def test_keys_of_many_keep_their_order():
    t = protein_keys(["mkv*", "PEPTIDE", "MKV"])
    assert t.schema == PROTEIN_KEY_TABLE
    assert t.column("protein").to_pylist() == ["MKV", "PEPTIDE", "MKV"]
    ids = t.column("content_id").to_pylist()
    assert ids[0] == ids[2] != ids[1]


def test_keys_equal_the_atlas_index_s(tmp_path_factory):
    """Every protein of a built atlas keys to the index's own ids: an
    annotation found by key is the cluster's protein (review P8)."""
    pytest.importorskip("edlib")
    from _atlas_fixtures import atlas_run

    from constellation.sequencing.transcriptome.cluster.denovo.em.atlas import (
        build_atlas,
    )

    _demux, run_dir = atlas_run(tmp_path_factory.mktemp("keys_run"))
    b = build_atlas(run_dir, block_rows=16, evidence=False, fasta=False)
    index = pq.read_table(
        b.revision_dir / "tables" / "index.parquet",
        columns=["protein_content_id", "protein_digest"],
    )
    proteins = pq.read_table(
        b.revision_dir / "tables" / "sequences.parquet", columns=["protein"]
    ).column("protein")
    n = 0
    for protein, cid, digest in zip(
        proteins.to_pylist(),
        index.column("protein_content_id").to_pylist(),
        index.column("protein_digest").to_pylist(),
        strict=True,
    ):
        if not protein:
            assert cid is None
            continue
        assert canonical_protein(protein) == protein
        assert protein_key(protein) == (cid, digest)
        n += 1
    assert n > 0
