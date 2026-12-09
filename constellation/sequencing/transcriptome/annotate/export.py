"""An atlas's annotation as a stage of a new revision (docs/plans/transcriptome-atlas.md §7).

The export writes, under ``annotation/`` of a new revision made by
``atlas.derive.derive_atlas`` (the current revision's stages carried, this
one added or replaced):

- ``features.parquet`` / ``features.json``: the feature table and its
  descriptors (:mod:`.features`);
- ``layers/<name>.parquet`` and ``layers.json``: each layer and its
  descriptor (:mod:`.layers`);
- ``annotation.json``: what was asked, each annotator's identity, and the
  run's accounting.

The stage depends on ``tables`` and ``support`` under the keys the atlas
was opened at: a rebuild that changes either drops it by name, and an
export against a revision that is no longer current is refused by
``derive``. Its key is the digest of those keys and of every file written.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from constellation.sequencing.transcriptome.annotate.features import (
    FeatureTable,
    write_feature_table,
)
from constellation.sequencing.transcriptome.annotate.layers import Layer

STAGE = "annotation"
EXPORT_VERSION = 1
DEPENDS_ON = ("tables", "support")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_annotation_dir(
    directory: Path, features: FeatureTable, layers: list[Layer], record: dict
) -> dict[str, str]:
    """Write the stage's files under ``directory/annotation``; return each
    file's SHA-256 by its path under ``directory``."""
    root = directory / STAGE
    write_feature_table(features, root)
    (root / "layers").mkdir(parents=True, exist_ok=True)
    for layer in layers:
        pq.write_table(
            layer.table,
            root / "layers" / f"{layer.descriptor.name}.parquet",
            compression="zstd",
        )
    (root / "layers.json").write_text(
        json.dumps(
            {
                layer.descriptor.name: {
                    **layer.descriptor.to_dict(),
                    "report": layer.report,
                }
                for layer in layers
            },
            indent=1,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    (root / "annotation.json").write_text(
        json.dumps(
            {"version": EXPORT_VERSION, **record}, indent=1, sort_keys=True, default=str
        )
        + "\n"
    )
    return {
        str(p.relative_to(directory)): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def export_annotation(atlas, features: FeatureTable, layers: list[Layer], record: dict):
    """Publish a new revision of ``atlas``'s atlas directory holding the
    annotation stage; returns ``core.revisions.Derived``."""
    from constellation.core import revisions as R
    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.atlas.derive import derive_atlas

    if atlas.atlas_dir is None:
        raise ValueError(
            f"{atlas.path} was opened as a bare revision; open its atlas directory to export"
        )
    stages = dict(atlas.manifest.stages or {})
    missing = [s for s in DEPENDS_ON if s not in stages]
    if missing:
        raise ValueError(f"atlas revision {atlas.revision} has no {missing} stage")
    depends = {s: stages[s] for s in DEPENDS_ON}
    staging = Path(atlas.atlas_dir) / f".annotation-staging-{uuid.uuid4().hex[:12]}"
    staging.mkdir()
    try:
        files = write_annotation_dir(staging, features, layers, record)
        key = stage_key(version=EXPORT_VERSION, depends=depends, files=files)
        return derive_atlas(
            Path(atlas.atlas_dir),
            {
                STAGE: R.NewStage(
                    key=key,
                    source=staging,
                    paths=(STAGE,),
                    depends=depends,
                    inputs={"files": files, "base_revision": atlas.revision},
                    result={
                        "clusters": features.report.get("clusters"),
                        "in_scope": features.report.get("in_scope"),
                        "sets": sorted(features.report.get("sets", {})),
                        "layers": [layer.descriptor.name for layer in layers],
                    },
                )
            },
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# ── reading ────────────────────────────────────────────────────────────


def _root(atlas) -> Path:
    root = Path(atlas.path) / STAGE
    if not root.is_dir():
        raise FileNotFoundError(f"atlas revision {atlas.revision} holds no {STAGE}/")
    return root


def read_features(atlas, columns: list[str] | None = None) -> pa.Table:
    """The feature table of an annotated atlas revision."""
    return pq.read_table(_root(atlas) / "features.parquet", columns=columns)


def read_feature_descriptors(atlas) -> dict:
    return json.loads((_root(atlas) / "features.json").read_text())


def read_layer(atlas, name: str) -> pa.Table:
    path = _root(atlas) / "layers" / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"atlas revision {atlas.revision} has no layer {name!r}"
        )
    return pq.read_table(path)


def read_layer_descriptors(atlas) -> dict:
    return json.loads((_root(atlas) / "layers.json").read_text())


def read_record(atlas) -> dict:
    return json.loads((_root(atlas) / "annotation.json").read_text())


__all__ = [
    "DEPENDS_ON",
    "EXPORT_VERSION",
    "STAGE",
    "export_annotation",
    "read_feature_descriptors",
    "read_features",
    "read_layer",
    "read_layer_descriptors",
    "read_record",
    "write_annotation_dir",
]
