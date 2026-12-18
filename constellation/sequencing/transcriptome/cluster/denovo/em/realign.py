"""The E-step's finalist aligner, moved to :mod:`..realign`.

It is a generic pairwise aligner that depends only on
:mod:`constellation.sequencing.align.pairwise`, and the atlas reader, which
imports nothing of the EM, aligns with it too (constellation pages). The EM
keeps importing it from here.
"""

from __future__ import annotations

from constellation.sequencing.transcriptome.cluster.denovo.realign import (
    DEFAULT_K_ANCHOR,
    DEFAULT_PAD,
    Finalist,
    align_finalist,
    anchor_trim,
    cigar_stats,
    score_trim,
)

__all__ = [
    "DEFAULT_K_ANCHOR",
    "DEFAULT_PAD",
    "Finalist",
    "align_finalist",
    "anchor_trim",
    "cigar_stats",
    "score_trim",
]
