"""Adding stages to an atlas: ``core.revisions.derive`` with the atlas's
manifest (review of 2026-12-07, P2).

An annotation export (PR2) writes its results as new stages of the atlas,
each naming the atlas stages it was made from::

    from constellation.core.revisions import NewStage
    from constellation.sequencing.transcriptome.atlas.derive import derive_atlas

    derive_atlas(atlas_dir, {
        "annotation": NewStage(key=k, source=staging, paths=("annotation",),
                               depends={"tables": tables_key}),
    })

The new revision holds the current one's stages, linked, plus these; a
stage of the current revision whose dependencies the new one does not hold
is dropped by name, and the manifest says so. ``transcriptome atlas``
carries such stages through its own rebuilds by the same rule.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from pathlib import Path

from constellation.core import revisions as R
from constellation.core.manifests import read_manifest, write_manifest
from constellation.sequencing.transcriptome.atlas.manifest import AtlasManifest


def derive_atlas(
    atlas_dir: Path,
    stages: Mapping[str, R.NewStage],
    *,
    check: Callable[[Path, R.Derived], None] | None = None,
) -> R.Derived:
    """Publish a new revision of the atlas at ``atlas_dir``: the current one
    plus ``stages`` (:func:`core.revisions.derive`, under the atlas's lock).
    The manifest is the current one's, with the new revision's stages,
    contents (the current order, then the new stages), what was carried,
    and a note for each stage dropped.

    ``check(building, derived)``, if given, sees the new revision whole
    (carried stages linked, new ones copied) before its manifest is written;
    whatever it raises stops the publication, and the build is removed."""

    def manifest(base_dir: Path, building: Path, derived: R.Derived) -> None:
        if check is not None:
            check(building, derived)
        was = read_manifest(base_dir, AtlasManifest)
        notes = {k: v for k, v in was.notes.items() if k in derived.keys}
        for name in derived.added:
            notes.pop(name, None)
        for name, why in derived.dropped.items():
            notes[name] = f"dropped: {why}"
        contents = [c for c in was.contents if c in derived.keys]
        contents += [n for n in derived.keys if n not in contents]
        write_manifest(
            building,
            dataclasses.replace(
                was,
                created_at="",
                revision=derived.revision,
                contents=contents,
                stages=dict(derived.keys),
                reused={n: derived.base for n in derived.carried},
                notes=notes,
            ),
        )

    return R.derive(Path(atlas_dir), stages, manifest=manifest)


__all__ = ["derive_atlas"]
