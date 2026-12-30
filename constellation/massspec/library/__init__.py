"""Theoretical / sample-agnostic spectral libraries.

Five Arrow tables modelling the protein → peptide → precursor → fragment
DAG plus the only true M:N edge (protein ↔ peptide). Sample-specific
observations and calibrated efficiencies live in ``massspec.quant``;
search results / PSMs / FDR live in ``massspec.search``. A higher-level
composition layer that unifies all three is intentionally deferred.

    schemas       PROTEIN_TABLE / PEPTIDE_TABLE / PRECURSOR_TABLE /
                  LIBRARY_FRAGMENT_TABLE / PROTEIN_PEPTIDE_EDGE
    library       Library container + assign_ids builder
    ids           content-derived ids (opt-in): canonical ProForma keys
                  and ids any producer can recompute, with_content_ids
    families      identity and localization family keys of a library's
                  peptides (peptide_families), for per-spectrum margins
    io            LibraryReader / LibraryWriter Protocols + registry +
                  native ParquetDirReader/Writer. EncyclopeDIA
                  ``.dlib`` / ``.elib`` adapters live in
                  :mod:`massspec.io.encyclopedia` and self-register on
                  package import.
"""

from constellation.massspec.library.io import (
    LIBRARY_READERS,
    LIBRARY_WRITERS,
    LibraryReader,
    LibraryWriter,
    ParquetDirReader,
    ParquetDirWriter,
    load_library,
    register_reader,
    register_writer,
    save_library,
)
from constellation.massspec.library.library import Library, assign_ids, attach_predictions
from constellation.massspec.library.schemas import (
    LIBRARY_FRAGMENT_TABLE,
    PEPTIDE_DELETION_TABLE,
    PEPTIDE_FAMILY_TABLE,
    PEPTIDE_MODIFICATION_TABLE,
    PEPTIDE_SPAN_TABLE,
    PEPTIDE_TABLE,
    PRECURSOR_TABLE,
    PROTEIN_PEPTIDE_EDGE,
    PROTEIN_TABLE,
    SPAN_PEPTIDE_EDGE,
)

__all__ = [
    "Library",
    "assign_ids",
    "attach_predictions",
    "PROTEIN_TABLE",
    "PEPTIDE_TABLE",
    "PRECURSOR_TABLE",
    "LIBRARY_FRAGMENT_TABLE",
    "PROTEIN_PEPTIDE_EDGE",
    "PEPTIDE_SPAN_TABLE",
    "SPAN_PEPTIDE_EDGE",
    "PEPTIDE_MODIFICATION_TABLE",
    "PEPTIDE_DELETION_TABLE",
    "PEPTIDE_FAMILY_TABLE",
    "LibraryReader",
    "LibraryWriter",
    "LIBRARY_READERS",
    "LIBRARY_WRITERS",
    "register_reader",
    "register_writer",
    "save_library",
    "load_library",
    "ParquetDirReader",
    "ParquetDirWriter",
]
