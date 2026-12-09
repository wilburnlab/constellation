"""Annotating one atlas (docs/plans/transcriptome-atlas.md §7, PR2).

The cluster-keyed annotators, which read an atlas and never enter the
shared, sequence-keyed cache of ``constellation.annotation``:

- :mod:`.orf_features` — the recorded ORF call read in its consensus;
- :mod:`.read_vote` — the gene a genome-guided align put each cluster's
  reads in.

Each gives a :class:`~.base.ClusterFeatures`. The layers, the feature table
and the export onto a revision come in P5.
"""
