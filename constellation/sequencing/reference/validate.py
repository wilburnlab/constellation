"""Is an install what it says it holds? One check for ``reference validate``
and for an install staged before it is published.

An install's ``[contents]`` (in ``meta.toml``) is the authority: a component
declared there must be present and whole, and a component declared absent must
not be there, nor have a stored digest recorded for it. A declared component
that is missing or unreadable is a damaged install, not an absent one. Without
a ``[contents]`` block (a bare bundle directory, an install from before the
block) what is on disk is checked, unless the caller requires the block.

Two depths. **Shallow** asks that each declared component's files exist and
that each stored FASTA holds records and matches the digest recorded for it.
**Deep** also loads the genome (its own invariants), the annotation (its
foreign keys closing into that genome) and computes the genome's content
digest, comparing it with the one recorded.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "COMPONENTS",
    "ReleaseCheck",
    "declared_contents",
    "validate_release",
]


#: ``(name, [contents] key, path in the install, stored-digest key, files a
#: directory component must hold)``.
COMPONENTS: tuple[tuple[str, str, str, str | None, tuple[str, ...]], ...] = (
    ("genome", "has_genome", "genome", None, ("contigs.parquet", "sequences.parquet", "manifest.json")),
    ("annotation", "has_annotation", "annotation", None, ("features.parquet", "manifest.json")),
    ("proteome", "has_proteome", "protein.faa", "stored_protein_faa", ()),
    ("cdna", "has_cdna", "cdna.fna", "stored_cdna_fna", ()),
)


@dataclass
class ReleaseCheck:
    """What :func:`validate_release` found: ``failures`` (damage or a
    mismatch with ``[contents]``), ``lines`` (what was checked and passed, or
    is not part of the install) and the genome's content digest when a deep
    check computed it."""

    failures: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    genome_content: str | None = None

    @property
    def ok(self) -> bool:
        return not self.failures


def declared_contents(root: Path) -> dict[str, bool] | None:
    """The install's own ``[contents]`` block, or ``None`` when it has none
    (a bare bundle directory, or a ``meta.toml`` from before the block, whose
    contents ``read_meta_toml`` would only infer from the disk)."""
    meta_path = Path(root) / "meta.toml"
    if not meta_path.is_file():
        return None
    try:
        raw = tomllib.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    contents = raw.get("contents")
    return {k: bool(v) for k, v in contents.items()} if isinstance(contents, dict) else None


def _recorded_sha256(root: Path) -> dict:
    from constellation.sequencing.reference.handle import read_meta_toml

    return (read_meta_toml(root) or {}).get("sha256") or {}


def _located(root: Path, name: str, where: str) -> Path | None:
    if name == "genome":
        if (root / "genome").is_dir():
            return root / "genome"
        return root if (root / "contigs.parquet").exists() else None
    path = root / where
    return path if path.exists() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def validate_release(
    root: Path | str,
    *,
    deep: bool = True,
    require_contents: bool = False,
    check_derived: bool = True,
) -> ReleaseCheck:
    """Check the install (or bundle) at ``root``; see the module docstring.

    ``require_contents``: an install with no ``[contents]`` block, or one
    declaring nothing (metadata alone), fails — for an install about to be
    published. ``check_derived``: also check ``derived/``
    (:func:`derived.validate_derived`)."""
    from constellation.core.io.fasta import count_fasta_records

    root = Path(root)
    check = ReleaseCheck()
    declared = declared_contents(root)
    recorded = _recorded_sha256(root)
    if declared is None and require_contents:
        check.failures.append(f"{root}/meta.toml has no [contents] block saying what the install holds")
    if declared is not None and not any(declared.get(key, False) for _n, key, _w, _d, _f in COMPONENTS):
        check.failures.append("[contents] declares no component: the install is metadata alone")

    genome = None
    for name, key, where, digest_key, required in COMPONENTS:
        path = _located(root, name, where)
        wanted = declared.get(key, False) if declared is not None else path is not None
        if not wanted:
            if path is not None:
                check.failures.append(f"{name}: {path} is present but [contents] {key} = false")
            elif declared is not None and digest_key and recorded.get(digest_key):
                check.failures.append(
                    f"{name}: [contents] {key} = false, but meta.toml records a digest of it ({digest_key})"
                )
            else:
                check.lines.append(f"{name}: not part of this install")
            continue
        if path is None:
            check.failures.append(f"{name}: declared in [contents] but {root / where} is missing")
            continue
        missing = [f for f in required if not (path / f).is_file()]
        if missing:
            check.failures.append(f"{name}: {path} lacks {', '.join(missing)}")
            continue
        try:
            if name == "genome":
                if deep:
                    from constellation.sequencing.reference.io import load_genome_reference

                    genome = load_genome_reference(path)
                    check.lines.append(f"genome: {genome.n_contigs} contigs ok")
                else:
                    check.lines.append("genome: files present")
            elif name == "annotation":
                if deep:
                    from constellation.sequencing.reference.annotation_io import load_annotation

                    annotation = load_annotation(path)
                    if genome is None:
                        check.failures.append("annotation: no genome to check its foreign keys against")
                        continue
                    annotation.validate_against(genome)
                    check.lines.append(f"annotation: {annotation.n_features} features, FK closure ok")
                else:
                    check.lines.append("annotation: files present")
            else:
                if not path.is_file():
                    check.failures.append(f"{name}: {path} is not a file")
                    continue
                n = count_fasta_records(path)
                if n == 0:
                    check.failures.append(f"{name}: {path.name} holds no FASTA records")
                    continue
                want = recorded.get(digest_key) if digest_key else None
                if want is None:
                    check.lines.append(
                        f"{name}: {n:,} records (no stored digest to check; installed before 2026-12-01)"
                    )
                elif _sha256(path) != want:
                    check.failures.append(f"{name}: {path.name} sha256 differs from the one recorded at install")
                else:
                    check.lines.append(f"{name}: {n:,} records, sha256 ok")
        except Exception as exc:  # noqa: BLE001 — any load failure is damage, reported
            check.failures.append(f"{name}: cannot be read ({type(exc).__name__}: {exc})")

    if declared is None and genome is None and not any(
        _located(root, n, w) for n, _k, w, _d, _f in COMPONENTS
    ):
        check.failures.append(f"nothing to validate at {root}")

    from constellation.sequencing.reference import derived

    if deep and genome is not None and (root / "genome" / "contigs.parquet").is_file():
        want_content = recorded.get(derived.GENOME_CONTENT_KEY)
        try:
            have = derived.genome_content_digest(root / "genome")
        except Exception as exc:  # noqa: BLE001
            check.failures.append(f"genome: its content cannot be read ({type(exc).__name__}: {exc})")
        else:
            check.genome_content = have
            if want_content is None:
                check.lines.append("genome content: no digest recorded (installed before 2026-12-19)")
            elif have != want_content:
                check.failures.append("genome: its content digest differs from the one recorded at install")
            else:
                check.lines.append("genome content digest ok")
    if check_derived:
        d_failures, d_notes = derived.validate_derived(root)
        check.failures.extend(d_failures)
        check.lines.extend(d_notes)
        n_entries = sum(1 for e in derived.list_derived(root) if e.finished)
        if n_entries and not d_failures:
            check.lines.append(f"derived: {n_entries} entr{'y' if n_entries == 1 else 'ies'} ok")
    return check
