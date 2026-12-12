"""Small owning stages for an atlas, so stage-ownership tests (PR3.0 P2)
and PR3b's tests need no genome, minimap2 or reference annotation.

Each builder returns an ``export.StageContent`` whose files and columns
depend only on its arguments, so two calls with equal arguments publish
equal stages and a changed argument publishes a changed one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from constellation.sequencing.transcriptome.annotate.base import Descriptor
from constellation.sequencing.transcriptome.annotate.export import StageContent
from constellation.sequencing.transcriptome.annotate.features import FeatureTable
from constellation.sequencing.transcriptome.annotate.layers import (
    Layer,
    LayerDescriptor,
    _layer_table,
)


def _features(atlas, columns: dict[str, tuple[Descriptor, list]]) -> FeatureTable:
    ids = atlas.index.column("cluster_id").to_numpy()
    table = {"cluster_id": pa.array(ids, pa.int64())}
    descs = []
    for col, (d, values) in columns.items():
        table[col] = pa.array(values, pa.type_for_alias(d.dtype))
        descs.append({**d.to_dict(), "column": col, "feature_set": col.split("__")[0]})
    return FeatureTable(pa.table(table), descs, {"clusters": int(ids.size)})


def _pairs_layer(atlas, name: str, weight: float) -> Layer:
    ids = atlas.index.column("cluster_id").to_numpy()
    src, dst = ids[:-1:2], ids[1::2]
    desc = LayerDescriptor(name, False, True, f"a test layer, {name}", "test", "test")
    table = _layer_table(desc, src, dst, np.full(src.size, weight), {})
    return Layer(desc, table, {"edges": int(src.size)})


def annotation_content(atlas, *, tag: str = "a") -> StageContent:
    """An ``annotation`` stage: one column and one layer."""
    n = atlas.index.num_rows
    d = Descriptor("value", "string", "label", "a test value", "test")
    return StageContent(
        "annotation",
        features=_features(atlas, {"prot__value": (d, [tag] * n)}),
        layers=[_pairs_layer(atlas, "test_protein_pairs", 1.0)],
        record={"annotators": ["test"], "tag": tag},
    )


def genome_content(
    atlas, work: Path, *, genome_sha256: str = "g" * 64, minimap2: str = "2.30"
) -> StageContent:
    """A ``genome`` stage: an alignments file and no features, keyed by the
    genome's SHA-256 and the aligner's version (as PR3b's builder is)."""
    ids = atlas.index.column("cluster_id").to_numpy()
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"alignments-{genome_sha256[:8]}-{minimap2}.parquet"
    pq.write_table(
        pa.table(
            {
                "cluster_id": pa.array(ids, pa.int64()),
                "contig": pa.array([f"chr-{genome_sha256[:4]}"] * ids.size),
                "start": pa.array(np.arange(ids.size) * 1000, pa.int64()),
            }
        ),
        path,
    )
    return StageContent(
        "genome",
        files={"alignments.parquet": path},
        record={"genome_sha256": genome_sha256, "minimap2": minimap2},
        inputs={"genome_sha256": genome_sha256, "minimap2": minimap2},
    )


def genome_features_content(
    atlas, *, annotation_sha256: str = "r" * 64, classifier: int = 1
) -> StageContent:
    """A ``genome_features`` stage: a category column and a locus layer,
    keyed by the reference annotation's SHA-256 and the classifier's
    version."""
    n = atlas.index.num_rows
    d = Descriptor("category", "string", "category", "a test category", "test")
    return StageContent(
        "genome_features",
        features=_features(
            atlas,
            {"genome__category": (d, [f"cat{classifier}-{annotation_sha256[:4]}"] * n)},
        ),
        layers=[_pairs_layer(atlas, "test_same_locus", 2.0)],
        record={"classifier": classifier},
        inputs={"annotation_sha256": annotation_sha256, "classifier": classifier},
    )


def grouping_content(atlas, name: str, depends: tuple[str, ...]) -> StageContent:
    n = atlas.index.num_rows
    d = Descriptor("group", "int64", "id", "a test group", "test")
    return StageContent(
        f"grouping-{name}",
        features=_features(atlas, {f"grouping_{name}__group": (d, list(range(n)))}),
        depends=depends,
        record={"layers": ["test_same_locus"]},
    )
