"""``GenomeReference`` container — contigs + sequences.

The genome-level reference is the sequencing analog to
``massspec.library.Library``: PK uniqueness, FK closure across contigs
and sequences, and a ParquetDir lossless native form. Two origins flow
into this shape:

    External reference   FASTA → GenomeReference (paired with an
                         Annotation built from companion GFF3)
    De novo assembly     ``sequencing.assembly.Assembly.to_genome_reference()``
                         lifts a finalized assembly into the same shape
                         so downstream alignment / quant code is uniform
                         across both workflows

Annotation features (genes, exons, repeats) live in
:class:`Annotation` (``reference/annotation.py``, with its ParquetDir
readers and writers in ``reference/annotation_io.py``), which references
this container's contigs by id. Spliced transcript records live in
:class:`sequencing.transcripts.TranscriptReference`.
"""

from __future__ import annotations

from constellation.sequencing.reference.annotation import Annotation
from constellation.sequencing.reference.annotation_io import (
    ANNOTATION_READERS,
    ANNOTATION_WRITERS,
    AnnotationReader,
    AnnotationWriter,
    load_annotation,
    save_annotation,
)
from constellation.sequencing.reference.installed import Reference
from constellation.sequencing.reference.io import (
    GENOME_REFERENCE_READERS,
    GENOME_REFERENCE_WRITERS,
    GenomeReferenceReader,
    GenomeReferenceWriter,
    load_genome_reference,
    register_reader,
    register_writer,
    save_genome_reference,
)
from constellation.sequencing.reference.reference import GenomeReference

__all__ = [
    "ANNOTATION_READERS",
    "ANNOTATION_WRITERS",
    "Annotation",
    "AnnotationReader",
    "AnnotationWriter",
    "load_annotation",
    "save_annotation",
    "GenomeReference",
    "GenomeReferenceReader",
    "GenomeReferenceWriter",
    "GENOME_REFERENCE_READERS",
    "GENOME_REFERENCE_WRITERS",
    "Reference",
    "register_reader",
    "register_writer",
    "save_genome_reference",
    "load_genome_reference",
]
