"""Which EM run an atlas revision is of, told on the reader's side: the
builder records it (``em.atlas``) and a reader checks a revision against a
run directory with the same rule (``read.atlas_run_mismatch``; the browser,
before it serves an atlas beside its run). Standard library and
``core.stages`` only."""

from __future__ import annotations

from pathlib import Path

from constellation.core.stages import file_sha256, read_json

#: The records written once, when a run began, that neither a resume nor a
#: re-finalization rewrites.
RUN_ORIGIN = {
    "seed": ("seed", "params.json"),
    "round1": ("rounds", "r01", "params.json"),
}


def run_identity(run_dir: Path) -> dict:
    """What tells one EM run from another wherever it is: its corpus digest
    and the sha256 of each record written when it began (the seed's stamp,
    round 1's parameters). A value the run lacks is None."""
    run_dir = Path(run_dir)
    out: dict = {}
    for key, parts in RUN_ORIGIN.items():
        path = run_dir.joinpath(*parts)
        out[key] = file_sha256(path) if path.is_file() else None
    corpus = None
    for path in (
        run_dir.joinpath(*RUN_ORIGIN["round1"]),
        run_dir / "corpus" / "digest.json",
    ):
        record = read_json(path)
        corpus = record.get("corpus_digest") if isinstance(record, dict) else None
        if corpus:
            break
    out["corpus"] = corpus or None
    return out


def run_generation(run_dir: Path) -> str | None:
    """Which finalization of the run this is: its manifest's ``created_at``
    (``finished_at`` for a manifest without one), which every finalization
    rewrites; None without a manifest. A revision records it
    (``run_created_at``) and is of the run as it is only while the two agree:
    the builder's rule for a revision that is up to date and the reader's for
    one it may serve beside the run are this one comparison."""
    record = read_json(Path(run_dir) / "manifest.json")
    record = record if isinstance(record, dict) else {}
    return record.get("created_at") or record.get("finished_at")


def different_run(
    identity_a: dict, run_dir_a: str | Path, identity_b: dict, run_dir_b: str | Path
) -> str | None:
    """Why two atlas revisions (or a revision and a run) are of different
    runs, or None when they are of the same one. Told by identity where both
    record a run's origin; otherwise (a revision from before identities were
    recorded) by the run's path, so a moved run is then another run: the
    safe direction for a check that only refuses and spares."""
    identity_a, identity_b = identity_a or {}, identity_b or {}
    shared = [
        k for k in ("corpus", *RUN_ORIGIN) if identity_a.get(k) and identity_b.get(k)
    ]
    differ = [k for k in shared if identity_a[k] != identity_b[k]]
    if differ:
        return f"its {', '.join(differ)} differ"
    if any(k in RUN_ORIGIN for k in shared):
        return None
    if Path(run_dir_a) != Path(run_dir_b):
        return f"it was made from {run_dir_a}, not {run_dir_b}"
    return None


__all__ = ["RUN_ORIGIN", "different_run", "run_generation", "run_identity"]
