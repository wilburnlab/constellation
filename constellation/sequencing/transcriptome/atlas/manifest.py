"""An atlas revision's manifest (``kind: transcriptome_atlas``)."""

from __future__ import annotations

from dataclasses import dataclass, field

from constellation.core.manifests import Manifest


@dataclass(frozen=True)
class AtlasManifest(Manifest):
    """What one revision of an atlas holds, and what it was made from.

    ``stages`` names each stage's key (C4: a stage is reused only under the
    same key); ``reused`` names the revision a stage's files were linked
    from, where they were. ``orf`` is how the run called each cluster's ORF
    (C8: the atlas keeps that call; an annotator never re-derives it).
    """

    KIND = "transcriptome_atlas"
    SCHEMA_VERSION = 1

    revision: str = ""
    #: The EM run the atlas was made from, and what identifies it.
    run_dir: str = ""
    run_created_at: str | None = None
    #: What tells this run from another wherever it is (``em.atlas.run_identity``:
    #: its corpus digest and the sha256 of the records written when it began).
    #: Empty in a revision from before it was recorded, which is told by
    #: ``run_dir``.
    run_identity: dict = field(default_factory=dict)
    demux_dir: str | None = None
    #: The run's last round (the one its final clusters were made from).
    round: int = 0
    n_clusters: int = 0
    n_reads: int = 0
    #: What is in the revision: support, tables, fasta, samples, ...
    contents: list = field(default_factory=list)
    stages: dict = field(default_factory=dict)
    reused: dict = field(default_factory=dict)
    #: Why a stage was carried from the revision before rather than built
    #: (``--no-evidence``, samples not found), or left out.
    notes: dict = field(default_factory=dict)
    #: The final stage's rules each read was judged under, and where they
    #: were read (``final`` / ``round`` / ``manifest``).
    rules: dict = field(default_factory=dict)
    error_model: dict = field(default_factory=dict)
    orf: dict = field(default_factory=dict)
    #: How the last round's E-step chose (``em.atlas.estep_record``): its
    #: ``round``, ``aligner``, ``round1_rule``, and ``runner_up_measured`` —
    #: False where the round never measured who came second, so a read
    #: without a runner-up is unknown there, not uncontested. Empty in a
    #: revision from before it was recorded (read as unknown). A field added
    #: with a default, so ``SCHEMA_VERSION`` stays 1 (``core.manifests``):
    #: a bump would make every revision before it unreadable.
    estep: dict = field(default_factory=dict)
    support_format: int = 0
    wire_version: int = 0
    #: Read counts by placement and role, from the store.
    placement: dict = field(default_factory=dict)
    by_role: dict = field(default_factory=dict)
    verified: dict = field(default_factory=dict)


__all__ = ["AtlasManifest"]
