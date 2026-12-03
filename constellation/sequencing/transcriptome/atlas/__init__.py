"""The transcriptome atlas: a run's final clusters, every member read
aligned afresh to its cluster's consensus, and what the browser and a
notebook read of them, self-contained (docs/plans/transcriptome-atlas.md).

This package is the atlas's READER side and its wire, and imports nothing of
the EM (``tests/test_transcriptome_atlas.py`` checks); the builder is
``sequencing.transcriptome.cluster.denovo.em.atlas_build``.
"""
