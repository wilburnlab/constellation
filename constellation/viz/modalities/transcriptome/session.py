"""Transcriptome browser session.

A ``TranscriptomeSession`` is a set of de novo EM runs (the directory
``transcriptome cluster --mode em-*`` writes) and their atlases (what
``transcriptome atlas`` makes of one), and what the browser needs to know
about each, read once when the session opens: its rounds, cluster and read
counts, which evidence it carries, the names of its samples, and what it
can serve. A run with an atlas serves Explore from the atlas's store; a run
directory serves Inspect by replay; an atlas opened without its run serves
Explore alone (docs/plans/transcriptome-atlas.md, PR1).

A run's ``key`` is its ``source_id``, derived from its path, so the client's
per-run state survives source changes. The session's id is derived from an
anchor fixed when it first opens, as the mass-spec session's is.

These classes implement the ``SessionLike`` / ``SourceLike`` contracts in
``viz.server.session``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterable

from constellation.viz.server.session import derive_session_id, derive_source_id

#: Source kinds: an EM run directory (with its atlas, when it has one), or
#: an atlas directory (or one revision of one) on its own.
EM_RUN = "em_run"
ATLAS = "atlas"
SOURCE_KINDS = (EM_RUN, ATLAS)

DEFAULT_LABEL = "transcriptome session"


@dataclass(frozen=True, slots=True)
class TxSource:
    """One attached EM run directory."""

    path: Path
    kind: str
    label: str
    #: Where the run's demultiplexing output is, when not where its manifest
    #: says (a run made on a cluster and copied here).
    demux_dir: Path | None = None

    @property
    def source_id(self) -> str:
        return derive_source_id(self.path, self.kind)

    def to_entry(self) -> dict[str, Any]:
        """The input dict that reopens this source, ``demux_dir`` included
        (the server's source add / remove rebuilds a session from these)."""
        return {
            "path": str(self.path),
            "kind": self.kind,
            "label": self.label,
            "demux_dir": str(self.demux_dir) if self.demux_dir else None,
        }


@dataclass(frozen=True, slots=True)
class TxRun:
    """One run the session can show."""

    key: str
    label: str
    #: The run directory, where there is one (replay: Inspect).
    path: Path | None
    #: ``em.results.run_info`` (or the atlas's own account) as plain data,
    #: plus ``samples`` (sample id -> name) and ``capabilities``.
    info: dict[str, Any]
    #: The atlas: its directory (``CURRENT`` resolved on each request, so a
    #: newly published revision is served) or one pinned revision. For a
    #: run, ``<run>/atlas`` whether or not anything is published there yet:
    #: an atlas made after the session opened is served too (V6).
    atlas: Path | None = None

    @property
    def can_replay(self) -> bool:
        return self.path is not None

    @property
    def has_store(self) -> bool:
        """Where an atlas may be; whether one serves now is the endpoints'
        question (published, and of the run as it is: ``store_state``)."""
        return self.atlas is not None

    def describe(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "path": str(self.path) if self.path else None,
            "atlas_dir": str(self.atlas) if self.atlas else None,
            **self.info,
        }


@dataclass(frozen=True, slots=True)
class TranscriptomeSession:
    """Resolved state of one transcriptome browser."""

    modality: ClassVar[str] = "transcriptome"
    session_id: str
    label: str
    anchor: str
    sources: tuple[TxSource, ...]
    runs: tuple[TxRun, ...]
    warnings: tuple[str, ...] = ()
    saved_as: str | None = None

    @classmethod
    def open(
        cls,
        *,
        sources: Iterable[dict[str, Any]],
        label: str | None = None,
        saved_as: str | None = None,
        anchor: str | None = None,
    ) -> "TranscriptomeSession":
        """Build a session from ``{"path", "kind"?, "label"?, "demux_dir"?}``
        dicts. Raises ``ValueError`` for a source that is not an EM run."""
        loaded = [_load_source(dict(entry)) for entry in sources]
        warnings: list[str] = []
        runs = []
        for src in loaded:
            run, more = _describe(src)
            runs.append(run)
            warnings.extend(more)
        resolved_label = label or (loaded[0].label if loaded else DEFAULT_LABEL)
        resolved_anchor = anchor or (str(loaded[0].path) if loaded else "")
        return cls(
            session_id=derive_session_id(resolved_anchor, resolved_label),
            label=resolved_label,
            anchor=resolved_anchor,
            sources=tuple(loaded),
            runs=tuple(runs),
            warnings=tuple(warnings),
            saved_as=saved_as,
        )

    def with_sources(self, sources: Iterable[dict[str, Any]]) -> "TranscriptomeSession":
        return TranscriptomeSession.open(
            sources=sources, label=self.label, saved_as=self.saved_as, anchor=self.anchor
        )

    def run(self, key: str) -> TxRun:
        """The run with ``key``; ``KeyError`` when there is none."""
        for run in self.runs:
            if run.key == key:
                return run
        raise KeyError(key)

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "modality": self.modality,
            "label": self.label,
            "n_sources": len(self.sources),
            "n_runs": len(self.runs),
            "warnings": list(self.warnings),
            "saved_as": self.saved_as,
        }

    def to_manifest(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "sources": [
                {
                    "source_id": s.source_id,
                    "path": str(s.path),
                    "kind": s.kind,
                    "label": s.label,
                    "demux_dir": str(s.demux_dir) if s.demux_dir else None,
                }
                for s in self.sources
            ],
            "runs": [r.describe() for r in self.runs],
        }


def is_em_run(path: Path) -> bool:
    """An EM run: a ``rounds/`` directory, and a manifest, when there is
    one, of a cluster run in ``em`` mode."""
    path = Path(path)
    if not (path / "rounds").is_dir():
        return False
    manifest = path / "manifest.json"
    if not manifest.exists():
        return True  # a run whose final stage has not been written
    try:
        m = json.loads(manifest.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(m, dict):
        return False
    params = m.get("parameters")
    return m.get("kind") == "cluster" and isinstance(params, dict) and params.get("mode") == "em"


def _is_atlas(path: Path) -> bool:
    from constellation.sequencing.transcriptome.atlas.read import AtlasError, open_atlas

    try:
        open_atlas(path)
    except AtlasError:
        return False
    return True


def _load_source(entry: dict[str, Any]) -> TxSource:
    path = Path(entry["path"]).expanduser()
    if not path.is_dir():
        raise ValueError(f"not a directory: {path}")
    kind = entry.get("kind")
    if kind in (None, "", "auto"):
        kind = EM_RUN if is_em_run(path) else ATLAS if _is_atlas(path) else None
        if kind is None:
            raise ValueError(
                f"{path} is neither an EM run (the directory `transcriptome cluster "
                f"--mode em-orf / em-kmer` writes) nor an atlas (`transcriptome atlas`)"
            )
    if kind not in SOURCE_KINDS:
        raise ValueError(
            f"unknown source kind {kind!r} (the transcriptome browser opens {SOURCE_KINDS})"
        )
    if kind == EM_RUN and not is_em_run(path):
        raise ValueError(
            f"{path} is not an EM run (the directory `transcriptome cluster --mode "
            f"em-orf / em-kmer` writes)"
        )
    if kind == ATLAS and not _is_atlas(path):
        raise ValueError(f"{path} is not an atlas (make one with `transcriptome atlas`)")
    label = entry.get("label") or path.name
    if kind == ATLAS and is_em_run(path):
        # A run directory opened as its atlas: the atlas is <run>/atlas (V6;
        # served from the run directory it would 404 every request).
        path = path / "atlas"
    demux = entry.get("demux_dir")
    return TxSource(
        path=path.resolve(),
        kind=kind,
        label=label,
        demux_dir=Path(demux).expanduser().resolve() if demux else None,
    )


def _sample_names(demux_dir: Path | None) -> dict[int, str]:
    if demux_dir is None:
        return {}
    path = Path(demux_dir) / "samples" / "samples.parquet"
    if not path.exists():
        return {}
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["sample_id", "sample_name"])
    return {
        int(i): str(n)
        for i, n in zip(table.column("sample_id").to_pylist(), table.column("sample_name").to_pylist())
    }


def store_state(run: "TxRun", revision: str | None = None):
    """``(handle, None)`` when the run's atlas can serve now — a revision is
    published (or ``revision``, pinned) and, beside the run, describes the
    run as it is (V1) — else ``(None, why)``; ``why`` is None where the run
    simply has no atlas. ``AtlasError`` for a pinned revision not there."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError
    from constellation.viz.modalities.transcriptome.cache import (
        atlas_handle,
        atlas_mismatch,
    )

    if run.atlas is None:
        return None, None
    try:
        handle = atlas_handle(run.atlas, revision)
    except AtlasError:
        if revision is not None:
            raise
        return None, None
    if run.path is not None:
        why = atlas_mismatch(handle, run.path)
        if why is not None:
            return None, why
    return handle, None


def live_capabilities(run: "TxRun") -> tuple[dict[str, bool], str | None]:
    """What the run can serve now, and why its atlas cannot where it has one
    that does not describe it (a run finalized again since)."""
    from constellation.sequencing.transcriptome.atlas.read import AtlasError

    try:
        handle, why = store_state(run)
    except AtlasError as exc:
        handle, why = None, str(exc)
    return {"store": handle is not None, "replay": run.can_replay}, why


def _describe(src: TxSource) -> tuple[TxRun, list[str]]:
    from constellation.sequencing.transcriptome.atlas.read import atlas_info, open_atlas
    from constellation.core.revisions import resolve_current

    warnings: list[str] = []
    run_dir: Path | None = None
    atlas_dir: Path | None = None
    published: Path | None = None
    if src.kind == EM_RUN:
        run_dir = src.path
        atlas_dir = src.path / "atlas"
        published = resolve_current(atlas_dir) if atlas_dir.is_dir() else None
    else:
        atlas_dir = src.path
        published = atlas_dir
    a_info = atlas_info(open_atlas(published)) if published is not None else None
    if run_dir is None and a_info is not None:
        recorded = Path(a_info["run_dir"]) if a_info.get("run_dir") else None
        if recorded is not None and recorded.is_dir() and is_em_run(recorded):
            run_dir = recorded
        else:
            warnings.append(
                f"{src.label}: the atlas's run is not at {recorded} — Explore only "
                "(Inspect replays the run)"
            )
    if run_dir is not None:
        from constellation.sequencing.transcriptome.cluster.denovo.em.results import run_info

        info = dict(run_info(run_dir))
    else:
        info = {
            "run_dir": None,
            "finished": True,
            "rounds": [a_info["round"]],
            "n_clusters": a_info["n_clusters"],
            "n_reads": a_info["n_reads"],
            "demux_dir": None,
            "has_cluster_nodes": True,
            "has_mstep_record": False,
            "has_compact_evidence": bool(a_info["capabilities"].get("evidence")),
            "has_round_params": False,
        }
    if not info.get("finished"):
        warnings.append(f"{src.label}: no final clusters (the run has not finished); templates only")
    if run_dir is not None and not info.get("has_compact_evidence"):
        warnings.append(
            f"{src.label}: no compact M-step evidence (a run from before it); arcs and "
            "column statistics come from replay alone"
        )
    names: dict[int, str] = {}
    if a_info is not None and a_info.get("samples"):
        names = {int(k): v for k, v in a_info["samples"].items()}
    demux = src.demux_dir or (Path(info["demux_dir"]) if info.get("demux_dir") else None)
    if src.demux_dir is not None or not names:
        # The atlas's samples are authoritative (docs/plans/explore-v2.md
        # §3.2): a demultiplexing directory fills only the names it lacks,
        # and a name it gives otherwise is a warning, not a replacement.
        found = _sample_names(demux)
        clash = sorted(i for i in found if i in names and found[i] != names[i])
        if clash:
            warnings.append(
                f"{src.label}: the demultiplexing at {demux} names sample(s) "
                f"{', '.join(f'{i} {found[i]!r}' for i in clash[:3])}"
                f"{' and more' if len(clash) > 3 else ''} otherwise than the atlas "
                f"does; the atlas's names are used"
            )
        names = {**found, **names}
        if demux is not None and not names:
            warnings.append(
                f"{src.label}: no samples at {demux / 'samples'}; sample ids are shown "
                "(give the run's demultiplexing directory with --demux-dir)"
            )
    info["samples"] = {str(k): v for k, v in sorted(names.items())}
    info.pop("parameters", None)
    info["demux_dir"] = str(demux) if demux else None
    if a_info is not None:
        info["atlas"] = {
            k: a_info[k]
            for k in ("revision", "path", "round", "contents", "placement", "verified", "wire")
        }
    run = TxRun(key=src.source_id, label=src.label, path=run_dir, info=info, atlas=atlas_dir)
    caps, why = live_capabilities(run)
    info["capabilities"] = caps
    info["atlas_problem"] = why
    if why is not None:
        # V1: a list or detail from this atlas would show another
        # transcript under a cluster id Inspect replays from the run.
        warnings.append(f"{src.label}: the atlas is not served — {why}")
    elif run_dir is not None and a_info is None and info.get("finished"):
        warnings.append(
            f"{src.label}: no atlas — every view is a replay (make one with "
            f"`constellation transcriptome atlas --run {run_dir}`)"
        )
    return run, warnings


def inspect_source(path: Path) -> dict[str, Any]:
    """Describe a candidate source for an entry form."""
    src = _load_source({"path": str(path)})
    run, warnings = _describe(src)
    return {"path": str(src.path), "kind": src.kind, **run.info, "warnings": warnings}


def session_from_saved(saved: Any) -> TranscriptomeSession:
    """Build a session from a ``viz.sessions.SavedSession``."""
    return TranscriptomeSession.open(
        sources=[
            {
                "path": s["path"],
                "kind": s.get("kind"),
                "label": s.get("label"),
                "demux_dir": s.get("demux_dir"),
            }
            for s in saved.sources
        ],
        label=saved.label,
        saved_as=saved.slug,
    )


__all__ = [
    "ATLAS",
    "EM_RUN",
    "SOURCE_KINDS",
    "TranscriptomeSession",
    "TxRun",
    "TxSource",
    "inspect_source",
    "is_em_run",
    "live_capabilities",
    "session_from_saved",
    "store_state",
]
