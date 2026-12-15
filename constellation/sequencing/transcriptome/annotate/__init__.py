"""Annotating one atlas (docs/plans/transcriptome-atlas.md §7, PR2).

- :mod:`.orf_features`, :mod:`.read_vote` — the cluster-keyed annotators,
  which read an atlas and never enter the shared, sequence-keyed cache of
  ``constellation.annotation``; each gives a :class:`~.base.ClusterFeatures`;
- :mod:`.layers` — relations between clusters as edge lists;
- :mod:`.features` — the feature table, the cache projected onto every
  cluster beside the cluster-keyed sets;
- :mod:`.export` — the result as a stage of a new atlas revision;
- :mod:`.workflow` — ``transcriptome annotate``.
"""
