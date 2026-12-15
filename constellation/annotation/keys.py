"""The key every annotation result is stored under: a protein's canonical
sequence, its ``content_id`` and its ``seq_digest``.

**The canonical protein** is the sequence as the de novo EM writes it: one
letter a residue, upper case, no terminal stop. The EM's proteins already are
(em_261116: 1,615,760 proteins of the 20 standard residues, none with ``*``
or a lower-case letter), so the canonical form of one is itself and its key
equals the atlas index's ``protein_content_id`` / ``protein_digest``. Another
caller's sequence is brought to that form by :func:`canonical_protein`: case
folded, one terminal ``*`` dropped. Anything else that is not a letter (an
internal ``*``, a gap, a digit) is refused: such a string is not one protein.
Ambiguity and rare residues (``X``, ``B``, ``Z``, ``J``, ``U``, ``O``) are
letters and are kept; what a tool is given for them is the adapter's business
and is recorded in its survey (``constellation/data/_raw/annotation/``).

**The key** is ``(content_id, seq_digest)``:

- ``content_id``: ``core.ids.content_id`` of the canonical protein, xxh64
  masked to 63 bits, the id the EM and the atlas record;
- ``seq_digest``: xxh3-128 of its ASCII bytes, the atlas's ``protein_digest``.

Both are checked wherever a cached result is reused, so an xxh64 collision
cannot attach one protein's annotation to another (contract C1).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pyarrow as pa

from constellation.core.ids import content_id

#: A canonical protein: upper-case letters only, at least one.
CANONICAL = re.compile(r"[A-Z]+")


class ProteinKeyError(ValueError):
    """A sequence that is not one protein (``*`` inside it, a gap, a digit,
    or nothing at all)."""


def canonical_protein(sequence: str) -> str:
    """``sequence`` as the EM writes a protein: upper case, one terminal
    ``*`` removed. Raises :class:`ProteinKeyError` for anything else that is
    not a letter, and for an empty sequence."""
    s = sequence.strip().upper()
    if s.endswith("*"):
        s = s[:-1]
    if not CANONICAL.fullmatch(s):
        raise ProteinKeyError(
            f"not one protein: {sequence[:40]!r}"
            + ("..." if len(sequence) > 40 else "")
        )
    return s


def seq_digest(canonical: str) -> bytes:
    """xxh3-128 of a canonical protein's ASCII bytes (16 bytes)."""
    import xxhash

    return xxhash.xxh3_128_digest(canonical.encode("ascii"))


def protein_key(sequence: str) -> tuple[int, bytes]:
    """``(content_id, seq_digest)`` of ``sequence``'s canonical form."""
    s = canonical_protein(sequence)
    return content_id(s), seq_digest(s)


#: What :func:`protein_keys` returns.
PROTEIN_KEY_TABLE = pa.schema(
    [
        pa.field("content_id", pa.int64(), nullable=False),
        pa.field("seq_digest", pa.binary(16), nullable=False),
        pa.field("protein", pa.large_string(), nullable=False),
    ]
)


def protein_keys(sequences: Iterable[str]) -> pa.Table:
    """Keys of ``sequences`` in order, each with its canonical protein
    (``PROTEIN_KEY_TABLE``). One that is not a protein raises
    :class:`ProteinKeyError`; filter empty and null sequences first."""
    ids, digests, proteins = [], [], []
    for sequence in sequences:
        s = canonical_protein(sequence)
        ids.append(content_id(s))
        digests.append(seq_digest(s))
        proteins.append(s)
    return pa.table(
        {
            "content_id": pa.array(ids, pa.int64()),
            "seq_digest": pa.array(digests, pa.binary(16)),
            "protein": pa.array(proteins, pa.large_string()),
        },
        schema=PROTEIN_KEY_TABLE,
    )


__all__ = [
    "CANONICAL",
    "PROTEIN_KEY_TABLE",
    "ProteinKeyError",
    "canonical_protein",
    "protein_key",
    "protein_keys",
    "seq_digest",
]
