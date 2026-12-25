"""Family keys: which candidates are the same identity, and which differ
only in where their edits sit (``docs/plans/ladder-evidence.md`` §2,
"Design (2026-12-24)"; the margins of §3.5 compare them).

:func:`peptide_families` gives every peptide of a library two content ids
(xxh64, ``core.ids.content_id``):

``identity_family``
    of ``FAMILY_SCHEME|NAMESPACE|PARENT|EDITS``. NAMESPACE is ``target``,
    or ``decoy:SET`` for a decoy (a null ``is_decoy`` reads as a target).
    PARENT is the peptide's own sequence, or for a single-residue deletion
    (and a decoy made from one) its parent's (``PEPTIDE_DELETION_TABLE``),
    with I and L made one. EDITS is the sorted multiset of its edits by
    type, positions dropped: each modification by its canonical accession
    (terminal and side-chain alike), each global label as ``label:13C``,
    a deletion as ``del:E``. A deletion several parents explain takes the
    smallest of its identity strings; its provenance keeps every parent.
``localization_family``
    of the identity string, ``|`` and the peptidoform's canonical key
    (``canonical_peptide_key``) with I and L made one in its residues:
    within one identity family, the exact positions of the edits. I/L
    twins share both keys: they are one molecule to a mass spectrometer.

The family is a peptide's, not a precursor's: every charge of a peptide
is one family, joined to a precursor, a sweep query or an
``XIC_TARGET_TABLE`` row by ``peptide_id``.

A decoy's keys follow the same rule in its own namespace: a plain decoy's
parent is its own sequence (I/L-twin targets have I/L-twin decoys, and a
modification moves with its residue, so decoys relate to each other as
their targets do), a decoy made from a deletion inherits its deletion's
parent and edit, and no decoy shares a family with a target.

The keys are computed from the library's own tables and not stored in it,
so a library without deletions is what it was, and any library (a
``.dlib`` read in) has them.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pyarrow as pa

from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.massspec.library.decoys import il_key
from constellation.massspec.library.ids import canonical_peptide_key, content_ids
from constellation.massspec.library.library import Library
from constellation.massspec.library.schemas import PEPTIDE_FAMILY_TABLE

__all__ = ["FAMILY_SCHEME", "family_strings", "peptide_families"]

#: Names the recipe; part of every key string, so a change to it is a
#: new name and new ids.
FAMILY_SCHEME = "family-v1"

_MOD = re.compile(r"\[([^\]]*)\]")
_LABEL = re.compile(r"<([^>]*)>")
_LABILE = re.compile(r"\{([^}]*)\}")


def _edits(key: str) -> Counter[str]:
    """The edits of a canonical ProForma key by type: its modifications
    (``[...]``, wherever they sit), global labels (``<...>``) and labile
    modifications (``{...}``)."""
    found: Counter[str] = Counter(_MOD.findall(key))
    found.update(f"label:{iso}" for iso in _LABEL.findall(key))
    found.update(f"labile:{m}" for m in _LABILE.findall(key))
    return found


def _il_residues(key: str) -> str:
    """A ProForma key with I and L made one in its residues only (not
    inside ``[...]``, ``<...>`` or ``{...}``, where ``UNIMOD`` has an I)."""
    out: list[str] = []
    depth = 0
    for ch in key:
        if ch in "[<{":
            depth += 1
        elif ch in "]>}":
            depth -= 1
        out.append("L" if ch == "I" and depth == 0 else ch)
    return "".join(out)


def _identity(namespace: str, parent: str, edits: Counter[str]) -> str:
    edit_text = ",".join(f"{n}x{e}" for e, n in sorted(edits.items()))
    return f"{FAMILY_SCHEME}|{namespace}|{il_key(parent)}|{edit_text}"


def family_strings(library: Library, *, vocab: ModVocab = UNIMOD) -> tuple[list[str], list[str], list[bool]]:
    """Per peptide, in the peptide table's order: its identity string, its
    localization string and whether it is a deletion (or a decoy made from
    one). :func:`peptide_families` hashes the strings."""
    deletions = library.peptide_deletions
    parents: dict[int, list[tuple[str, str]]] = {}
    if deletions.num_rows:
        distinct = deletions.select(["peptide_id", "parent_sequence", "residue"]).group_by(
            ["peptide_id", "parent_sequence", "residue"]
        ).aggregate([])
        for pid, parent, residue in zip(
            *(distinct.column(c).to_pylist() for c in ("peptide_id", "parent_sequence", "residue")), strict=True
        ):
            parents.setdefault(pid, []).append((parent, residue))
    peptides = library.peptides
    identity: list[str] = []
    localization: list[str] = []
    is_deletion: list[bool] = []
    for pid, sequence, modseq, decoy, decoy_set in zip(
        *(peptides.column(c).to_pylist() for c in ("peptide_id", "sequence", "modified_sequence", "is_decoy", "decoy_set")),
        strict=True,
    ):
        key = canonical_peptide_key(modseq, vocab=vocab)
        namespace = "target" if not decoy else ("decoy" if decoy_set is None else f"decoy:{decoy_set}")
        edits = _edits(key)
        found = parents.get(pid)
        if found:
            ident = min(_identity(namespace, parent, edits + Counter({f"del:{residue}": 1})) for parent, residue in found)
        else:
            ident = _identity(namespace, sequence, edits)
        identity.append(ident)
        localization.append(f"{ident}|{_il_residues(key)}")
        is_deletion.append(bool(found))
    return identity, localization, is_deletion


def peptide_families(library: Library, *, vocab: ModVocab = UNIMOD) -> pa.Table:
    """``PEPTIDE_FAMILY_TABLE``: every peptide's identity and localization
    family (module docstring), and whether it is a deletion, in the peptide
    table's order."""
    identity, localization, is_deletion = family_strings(library, vocab=vocab)
    return pa.table(
        {
            "peptide_id": library.peptides.column("peptide_id").combine_chunks(),
            "is_deletion": pa.array(np.asarray(is_deletion, dtype=bool), pa.bool_()),
            "identity_family": content_ids(identity),
            "localization_family": content_ids(localization),
        },
        schema=PEPTIDE_FAMILY_TABLE,
    )
