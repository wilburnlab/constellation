"""An atlas's annotation as stages of a new revision (docs/plans/transcriptome-atlas.md §7, §8).

Each kind of result has one **owning stage** (PR3.0, approved by the PI on
2026-12-10), so that publishing one kind never touches another and a change
to what one was made from drops exactly what it invalidates:

======================  =================================================  ==========================
stage                   holds                                              depends on
======================  =================================================  ==========================
``annotation``          every annotator's feature sets; the layers made    ``tables``, ``support``
                        from the atlas and the annotators
``genome``              the consensus sequences' genome alignments         ``tables``
``genome_features``     what is computed from them (categories, loci)      ``genome``, ``tables``
``grouping-<name>``     one grouping of layers, asked for by name          the stages owning its
                                                                           layers (and ``annotation``
                                                                           when the read vote scores
                                                                           it)
======================  =================================================  ==========================

A stage's directory holds, as it has any of them:

- ``features.parquet`` / ``features.json``: its columns of the feature
  table, in the atlas index's order, and their descriptors (:mod:`.features`);
- ``layers/<name>.parquet`` and ``layers.json``: each layer and its
  descriptor (:mod:`.layers`);
- other files of its own (a genome stage's alignments);
- ``<stage>.json``: what was asked and the run's accounting.

A feature-table column (other than ``cluster_id``) and a layer name belong
to one stage of a revision: a publication that would put one in two is
refused, and the read API (:func:`read_features`, :func:`read_layer`)
reads across stages as if they were one table. A stage's key is the digest
of the keys of the stages it depends on and of every file it holds, so a
stage depending on it is dropped whenever it changes. A revision made
before PR3 has only ``annotation`` and reads as before.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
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

#: Each owning stage but the groupings, and the stages it is made from.
OWNERS: dict[str, tuple[str, ...]] = {
    "annotation": DEPENDS_ON,
    "genome": ("tables",),
    "genome_features": ("genome", "tables"),
}
GROUPING_PREFIX = "grouping-"
#: The order stages are read in (groupings after these, by name).
_ORDER = ("annotation", "genome", "genome_features")


class ExportError(ValueError):
    """A publication that would break the ownership rule, or an atlas it
    cannot be made against."""


def is_annotation_stage(name: str) -> bool:
    return name in OWNERS or name.startswith(GROUPING_PREFIX)


def grouping_stage(name: str) -> str:
    """The stage of the grouping called ``name`` (a stage name has no
    slash: ``core.revisions.STAGE_NAME``)."""
    from constellation.core.revisions import is_stage_name

    stage = f"{GROUPING_PREFIX}{name}"
    if not name or not is_stage_name(stage):
        raise ExportError(
            f"{name!r} cannot name a grouping: letters, digits, '_' and '-' only"
        )
    return stage


def record_file(stage: str) -> str:
    """The file under a stage's directory naming what was asked of it."""
    return f"{stage}.json"


@dataclass(frozen=True)
class StageContent:
    """What one owning stage holds. ``depends`` is its owner's (see
    :data:`OWNERS`) unless it is a grouping, which names its own; ``files``
    are other files (path under the stage's directory → a file to copy);
    ``inputs`` is what its key adds beyond its dependencies and files."""

    name: str
    features: FeatureTable | None = None
    layers: Sequence[Layer] = ()
    record: Mapping = field(default_factory=dict)
    files: Mapping[str, Path] = field(default_factory=dict)
    depends: tuple[str, ...] | None = None
    inputs: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not is_annotation_stage(self.name):
            raise ExportError(
                f"{self.name!r} is not a stage annotation results are published "
                f"in: {sorted(OWNERS)} or {GROUPING_PREFIX}<name>"
            )
        if self.name.startswith(GROUPING_PREFIX):
            grouping_stage(self.name[len(GROUPING_PREFIX) :])
            if not self.depends:
                raise ExportError(f"{self.name}: a grouping names the stages it reads")
        elif self.depends is not None and tuple(self.depends) != OWNERS[self.name]:
            raise ExportError(
                f"{self.name} depends on {list(OWNERS[self.name])}, not {list(self.depends)}"
            )
        names = [layer.descriptor.name for layer in self.layers]
        if len(set(names)) != len(names):
            raise ExportError(f"{self.name}: a layer is given twice: {names}")
        for rel in self.files:
            p = Path(rel)
            if p.is_absolute() or ".." in p.parts or not p.parts:
                raise ExportError(f"{self.name}: {rel!r} is not a path under its stage")
            if p.parts[0] in (
                "features.parquet",
                "features.json",
                "layers",
                "layers.json",
                record_file(self.name),
            ):
                raise ExportError(f"{self.name}: {rel!r} is a path the export writes")

    @property
    def depends_on(self) -> tuple[str, ...]:
        return tuple(self.depends) if self.depends else OWNERS[self.name]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stage_dir(directory: Path, content: StageContent) -> dict[str, str]:
    """Write ``content`` under ``directory/<stage>``; return each file's
    SHA-256 by its path under ``directory``."""
    root = directory / content.name
    root.mkdir(parents=True, exist_ok=True)
    if content.features is not None:
        write_feature_table(content.features, root)
    if content.layers or content.name == STAGE:
        (root / "layers").mkdir(exist_ok=True)
        for layer in content.layers:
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
                    for layer in content.layers
                },
                indent=1,
                sort_keys=True,
                default=str,
            )
            + "\n"
        )
    for rel, src in sorted(content.files.items()):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    (root / record_file(content.name)).write_text(
        json.dumps(
            {"version": EXPORT_VERSION, "stage": content.name, **content.record},
            indent=1,
            sort_keys=True,
            default=str,
        )
        + "\n"
    )
    return {
        str(p.relative_to(directory)): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def write_annotation_dir(
    directory: Path, features: FeatureTable, layers: list[Layer], record: dict
) -> dict[str, str]:
    """The ``annotation`` stage's files under ``directory/annotation``."""
    return write_stage_dir(directory, StageContent(STAGE, features, layers, record))


def _stage_columns(stage_dir: Path) -> list[str]:
    table = stage_dir / "features.parquet"
    if not table.is_file():
        return []
    return [c for c in pq.read_schema(table).names if c != "cluster_id"]


def _stage_layers(stage_dir: Path) -> list[str]:
    meta = stage_dir / "layers.json"
    return sorted(json.loads(meta.read_text())) if meta.is_file() else []


def check_ownership(revision_dir: Path, stages: Sequence[str], index_ids=None) -> None:
    """Every feature-table column and layer of ``stages`` (of the revision
    at ``revision_dir``) belongs to one of them, and every stage's feature
    table is in one order (``index_ids``, the index's cluster ids, when
    given). :class:`ExportError` otherwise."""
    columns: dict[str, str] = {}
    layers: dict[str, str] = {}
    first: tuple[str, np.ndarray] | None = None
    for stage in stages:
        d = Path(revision_dir) / stage
        for c in dict.fromkeys(_stage_columns(d)):
            if c in columns:
                raise ExportError(
                    f"column {c!r} is in both {columns[c]} and {stage}: one stage owns it"
                )
            columns[c] = stage
        for name in _stage_layers(d):
            if name in layers:
                raise ExportError(
                    f"layer {name!r} is in both {layers[name]} and {stage}: one stage owns it"
                )
            layers[name] = stage
        if (d / "features.parquet").is_file():
            ids = (
                pq.read_table(d / "features.parquet", columns=["cluster_id"])
                .column("cluster_id")
                .to_numpy()
            )
            want = first[1] if first is not None else index_ids
            if want is not None and not np.array_equal(ids, want):
                raise ExportError(
                    f"{stage}'s feature table is not in the atlas index's order"
                    + (f" (as {first[0]}'s is)" if first is not None else "")
                )
            if first is None:
                first = (stage, ids)


def _ordered(names) -> list[str]:
    names = [n for n in names if is_annotation_stage(n)]
    fixed = [n for n in _ORDER if n in names]
    return fixed + sorted(n for n in names if n not in _ORDER)


def publish_stages(atlas, contents: Sequence[StageContent]):
    """Publish a new revision of ``atlas``'s atlas directory holding
    ``contents`` (each replacing its stage, every other stage carried or
    dropped by ``core.revisions.carry``); returns ``core.revisions.Derived``.
    A stage may depend on another published in the same call."""
    from constellation.core import revisions as R
    from constellation.core.stages import stage_key
    from constellation.sequencing.transcriptome.atlas.derive import derive_atlas

    if atlas.atlas_dir is None:
        raise ExportError(
            f"{atlas.path} was opened as a bare revision; open its atlas directory to export"
        )
    names = [c.name for c in contents]
    if not names or len(set(names)) != len(names):
        raise ExportError(f"each stage published once: {names}")
    known = dict(atlas.manifest.stages or {})
    pending = {c.name: c for c in contents}
    keys: dict[str, str] = {}
    order: list[StageContent] = []
    while pending:
        ready = [
            c
            for c in pending.values()
            if all(d in keys or (d in known and d not in pending) for d in c.depends_on)
        ]
        if not ready:
            missing = sorted(
                {d for c in pending.values() for d in c.depends_on}
                - set(known)
                - set(keys)
                - set(pending)
            )
            raise ExportError(
                f"atlas revision {atlas.revision} has no {missing} stage"
                if missing
                else f"stages {sorted(pending)} depend on each other"
            )
        for c in sorted(ready, key=lambda c: c.name):
            keys[c.name] = "pending"
            order.append(c)
            del pending[c.name]
    staging = Path(atlas.atlas_dir) / f".annotation-staging-{uuid.uuid4().hex[:12]}"
    staging.mkdir()
    try:
        new: dict[str, R.NewStage] = {}
        for c in order:
            depends = {d: (new[d].key if d in new else known[d]) for d in c.depends_on}
            files = write_stage_dir(staging, c)
            key = stage_key(
                version=EXPORT_VERSION,
                stage=c.name,
                depends=depends,
                files=files,
                inputs=dict(c.inputs),
            )
            result = {"layers": [layer.descriptor.name for layer in c.layers]}
            if c.features is not None:
                result.update(
                    clusters=c.features.report.get("clusters"),
                    in_scope=c.features.report.get("in_scope"),
                    sets=sorted(c.features.report.get("sets", {})),
                )
            new[c.name] = R.NewStage(
                key=key,
                source=staging,
                paths=(c.name,),
                depends=depends,
                inputs={
                    "files": files,
                    "base_revision": atlas.revision,
                    **dict(c.inputs),
                },
                result=result,
            )
        index_ids = atlas.index.column("cluster_id").to_numpy()

        def check(building: Path, derived) -> None:
            check_ownership(building, _ordered(derived.keys), index_ids)

        return derive_atlas(Path(atlas.atlas_dir), new, check=check)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def export_annotation(atlas, features: FeatureTable, layers: list[Layer], record: dict):
    """Publish a new revision of ``atlas``'s atlas directory holding the
    ``annotation`` stage; returns ``core.revisions.Derived``."""
    return publish_stages(atlas, [StageContent(STAGE, features, layers, record)])


# ── reading ────────────────────────────────────────────────────────────


def annotation_stages(atlas) -> list[str]:
    """The revision's stages that hold annotation results, in reading order."""
    held = set(atlas.manifest.stages or {}) or {
        p.name for p in Path(atlas.path).iterdir() if p.is_dir()
    }
    return [s for s in _ordered(held) if (Path(atlas.path) / s).is_dir()]


def _root(atlas, stage: str = STAGE) -> Path:
    root = Path(atlas.path) / stage
    if not root.is_dir():
        raise FileNotFoundError(f"atlas revision {atlas.revision} holds no {stage}/")
    return root


def _feature_stages(atlas) -> list[str]:
    stages = [
        s
        for s in annotation_stages(atlas)
        if (Path(atlas.path) / s / "features.parquet").is_file()
    ]
    if not stages:
        raise FileNotFoundError(
            f"atlas revision {atlas.revision} holds no feature table"
        )
    return stages


def read_features(atlas, columns: list[str] | None = None) -> pa.Table:
    """The feature table of an annotated atlas revision: every owning
    stage's columns side by side (each stage's in the index's order), or
    only ``columns``, in the order asked, with ``cluster_id`` first."""
    stages = _feature_stages(atlas)
    held = {
        s: pq.read_schema(Path(atlas.path) / s / "features.parquet").names
        for s in stages
    }
    if columns is not None:
        where = {c: next((s for s in stages if c in held[s]), None) for c in columns}
        missing = [c for c, s in where.items() if s is None]
        if missing:
            raise KeyError(f"no feature-table column {missing}")
    out: dict[str, pa.ChunkedArray] = {}
    ids = None
    for s in stages:
        want = (
            [c for c in held[s] if c != "cluster_id"]
            if columns is None
            else [c for c in columns if where[c] == s and c != "cluster_id"]
        )
        if not want and ids is not None:
            continue
        t = pq.read_table(
            Path(atlas.path) / s / "features.parquet", columns=["cluster_id", *want]
        )
        if ids is None:
            ids = t.column("cluster_id")
        elif not t.column("cluster_id").equals(ids):
            raise ExportError(f"{s}'s feature table is not in the other stages' order")
        for c in want:
            out[c] = t.column(c)
    if columns is not None:
        out = {c: out[c] for c in columns if c != "cluster_id"}
    return pa.table({"cluster_id": ids, **out})


def read_feature_columns(atlas) -> dict[str, dict]:
    """Every column of the revision's feature table but ``cluster_id``:
    ``{column: {"stage", "dtype"}}`` (the Arrow type as a string), in
    reading order; empty where the revision holds none."""
    try:
        stages = _feature_stages(atlas)
    except FileNotFoundError:
        return {}
    out: dict[str, dict] = {}
    for s in stages:
        for f in pq.read_schema(Path(atlas.path) / s / "features.parquet"):
            if f.name != "cluster_id" and f.name not in out:
                out[f.name] = {"stage": s, "dtype": str(f.type)}
    return out


def read_feature_descriptors(atlas) -> dict:
    """Every column's descriptor (each naming its ``stage``), each stage's
    report by stage (``reports``), and, as before stages, the ``annotation``
    stage's report as ``report`` (empty when it has none): a caller written
    against an annotation-only revision reads it unchanged (review of
    PR3.0, 2026-12-10)."""
    descriptors: list[dict] = []
    reports: dict[str, dict] = {}
    for s in _feature_stages(atlas):
        meta = json.loads((Path(atlas.path) / s / "features.json").read_text())
        descriptors += [{**d, "stage": s} for d in meta.get("descriptors", [])]
        reports[s] = meta.get("report", {})
    return {
        "descriptors": descriptors,
        "report": reports.get(STAGE, {}),
        "reports": reports,
    }


def _layer_stage(atlas, name: str) -> str | None:
    for s in annotation_stages(atlas):
        if name in _stage_layers(Path(atlas.path) / s):
            return s
    return None


def read_layer(atlas, name: str) -> pa.Table:
    stage = _layer_stage(atlas, name)
    if stage is None:
        raise FileNotFoundError(
            f"atlas revision {atlas.revision} has no layer {name!r}"
        )
    return pq.read_table(Path(atlas.path) / stage / "layers" / f"{name}.parquet")


def read_layer_descriptors(atlas) -> dict:
    """Every layer's descriptor by name, each naming its ``stage``."""
    out: dict[str, dict] = {}
    for s in annotation_stages(atlas):
        meta = Path(atlas.path) / s / "layers.json"
        if meta.is_file():
            for name, d in json.loads(meta.read_text()).items():
                out[name] = {**d, "stage": s}
    return out


def read_record(atlas, stage: str = STAGE) -> dict:
    """What was asked of ``stage`` (``annotation`` by default)."""
    return json.loads((_root(atlas, stage) / record_file(stage)).read_text())


__all__ = [
    "DEPENDS_ON",
    "EXPORT_VERSION",
    "ExportError",
    "GROUPING_PREFIX",
    "OWNERS",
    "STAGE",
    "StageContent",
    "annotation_stages",
    "check_ownership",
    "export_annotation",
    "grouping_stage",
    "is_annotation_stage",
    "publish_stages",
    "read_feature_columns",
    "read_feature_descriptors",
    "read_features",
    "read_layer",
    "read_layer_descriptors",
    "read_record",
    "record_file",
    "write_annotation_dir",
    "write_stage_dir",
]
