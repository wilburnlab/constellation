"""``constellation.annotation``: the annotation engine.

A top-level peer of the domain modules that imports only ``core``,
``thirdparty`` and ``catalog``. It is keyed by protein sequence
(``keys``: ``content_id`` + ``seq_digest``) and knows nothing of an atlas or
a cluster; projecting results onto one atlas is
``sequencing.transcriptome.annotate``'s. Results and states are long-form
Arrow tables (``schemas``) in a cache shared by every run. Plan:
``docs/plans/transcriptome-atlas.md`` §7 (PR2).
"""
