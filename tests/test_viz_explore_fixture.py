"""The synthetic atlas Explore is tested on (``_explore_fixtures``)."""

from __future__ import annotations

import sys
from pathlib import Path

import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).parent))
from _explore_fixtures import BIG_COUNT, SAMPLES, explore_atlas  # noqa: E402

from constellation.sequencing.transcriptome.annotate.export import (  # noqa: E402
    read_feature_descriptors,
    read_features,
    read_layer_descriptors,
)
from constellation.sequencing.transcriptome.atlas.read import (  # noqa: E402
    atlas_info,
    atlas_samples,
    open_atlas,
)


def test_the_fixture_opens_as_an_atlas_and_holds_every_case(tmp_path) -> None:
    a = explore_atlas(tmp_path)
    atlas = open_atlas(a.atlas_dir)
    info = atlas_info(atlas)
    assert info["capabilities"]["fasta"] and info["capabilities"]["samples"]
    assert atlas_samples(atlas) == SAMPLES
    ft = read_features(atlas)
    for name in ("orf", "homology.swissprot", "eggnog.og", "read_vote"):
        states = set(ft.column(f"{name}__state").to_pylist())
        assert {"hit", "no_hit", "refused", "failed", "not_in_scope"} <= states, name
    hit = pc.equal(ft.column("eggnog.og__state"), "hit")
    assert pc.sum(pc.and_(hit, pc.is_null(ft.column("eggnog.og__cog_category")))).as_py() > 0
    assert len(read_feature_descriptors(atlas)["descriptors"]) == 9
    assert set(read_layer_descriptors(atlas)) == {
        "contained", "equivalent", "protein_homology", "same_gene", "same_protein", "shared_reads"
    }
    fq = (a.revision_dir / "tables" / "feature_quant.parquet")
    import pyarrow.parquet as pq

    counts = pq.read_table(fq).column("count").to_pylist()
    assert BIG_COUNT in counts


def test_the_twin_keeps_the_ids_and_changes_what_odd_ids_name(tmp_path) -> None:
    a = explore_atlas(tmp_path)
    b = explore_atlas(tmp_path, twin_of=a)
    assert open_atlas(a.atlas_dir).revision == b.revision != a.revision
    assert a.index.column("cluster_id").equals(b.index.column("cluster_id"))
    same = [a.consensus[c] == b.consensus[c] for c in a.consensus]
    assert same == [c % 2 == 0 for c in a.consensus]
