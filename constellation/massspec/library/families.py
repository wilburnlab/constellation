"""Family keys: which candidates are the same identity, and which differ
only in where their edits sit (``docs/plans/ladder-evidence.md`` §2,
"Design (2026-12-24)" and "§2 as built, revised after Codex's review";
the margins of §3.5 compare them).

:func:`peptide_families` gives every peptide of a library two content ids
(xxh64, ``core.ids.content_id``) and says how many explanations its
identity family joins.

Two things are read off each peptide:

its **molecule** (:func:`observable_key`)
    its namespace and its canonical ProForma key with I and L made one in
    its residues and every global label dropped that changes no atom of
    the chain (``<34S>`` on a peptide with no C or M). Two peptides with
    one molecule are one candidate to a mass spectrometer.
its **explanations**
    ``FAMILY_SCHEME|NAMESPACE|PARENT|EDITS``, one per way the library says
    it was made. NAMESPACE is ``target``, or ``decoy:SET`` for a decoy (a
    null ``is_decoy`` reads as a target). PARENT is the peptide's own
    residues, or for a single-residue deletion (and a decoy made from one)
    each parent of its ``PEPTIDE_DELETION_TABLE`` rows, I and L made one.
    EDITS is the sorted multiset of its edits by type, positions dropped:
    each modification by its canonical accession (terminal and side-chain
    alike), each effective global label as ``label:13C``, a deletion as
    ``del:L`` (the deleted residue, I and L made one).

Peptides that share a molecule or an explanation are one **identity
family**, closed transitively (a union-find over both): its id is of the
smallest explanation string in it, so it does not depend on the table's
order, and every member of one family has one elemental composition
(members sharing an explanation have one parent less one residue type
with one multiset of edits; members sharing a molecule are one molecule).
A deletion two parents explain joins their families, so its localization
alternatives from either parent are its localization competitors, never
its identity competitors (Codex's review of §2, M1). ``family_explanations``
is how many distinct explanations the family joins: above one, its
localization margin compares candidates that no single parent explains
together.

The **localization family** is of the identity family's string, ``|`` and
the molecule: within one identity family, the exact positions of the
edits. I/L twins, and forms that differ only in a label that changes no
atom, share both keys.

The family is a peptide's, not a precursor's: every charge of a peptide
is one family, joined to a precursor, a sweep query or an
``XIC_TARGET_TABLE`` row by ``peptide_id``. A decoy's keys follow the same
rule in its own namespace, so no decoy shares a family with a target.

The keys are computed from the library's own tables and not stored in it,
so a library without deletions is what it was. Any library whose peptides
each name their modifications has them: a global fixed declaration
(``<[Carbamidomethyl]@C>``) is expanded onto its sites, and a modification
of unknown position or on a range is an edit with no position (its
molecule is marked unlocalized); only a cross-linked peptidoform is
refused (``NoCanonicalKeyError``).
"""

from __future__ import annotations

import re
from collections import Counter
from functools import cache

import numpy as np
import pyarrow as pa

from constellation.core.chem.modifications import UNIMOD, ModVocab
from constellation.core.sequence.proforma import (
    ModRef,
    MultiPeptidoform,
    Peptidoform,
    TaggedMod,
    parse_isotope_label,
    parse_proforma,
)
from constellation.massspec.library.decoys import il_key
from constellation.massspec.library.ids import NoCanonicalKeyError, canonical_peptide_key, content_ids
from constellation.massspec.library.library import Library
from constellation.massspec.library.schemas import PEPTIDE_FAMILY_TABLE

__all__ = ["FAMILY_SCHEME", "family_strings", "observable_key", "peptide_families"]

#: Names the recipe; part of every key string, so a change to it is a
#: new name and new ids. ``family-v2`` (2026-12-25, Codex's review of §2):
#: the deleted residue with I and L made one, labels that change no atom
#: dropped, and families closed over shared molecules and explanations.
FAMILY_SCHEME = "family-v2"

_MOD = re.compile(r"\[([^\]]*)\]")
_LABEL = re.compile(r"<([^>]*)>")
_LABILE = re.compile(r"\{([^}]*)\}")


#: What a canonical key holds besides residues (none nests).
_BRACKETED = re.compile(r"(\[[^\]]*\]|<[^>]*>|\{[^}]*\}|\([^)]*\))")
_NOT_RESIDUE = re.compile(r"[^A-Z]")


def _edits(key: str) -> list[str]:
    """The edits of a canonical ProForma key by type: its modifications
    (``[...]``, wherever they sit), global labels (``<...>``) and labile
    modifications (``{...}``)."""
    if "[" not in key and "<" not in key and "{" not in key:
        return []
    return [
        *_MOD.findall(key),
        *(f"label:{iso}" for iso in _LABEL.findall(key)),
        *(f"labile:{m}" for m in _LABILE.findall(key)),
    ]


def _edit_text(edits: list[str]) -> str:
    """A multiset of edits, written sorted: ``1xUNIMOD:35,2xdel:E``."""
    return ",".join(f"{n}x{e}" for e, n in sorted(Counter(edits).items())) if edits else ""


def _il_residues(key: str) -> str:
    """A ProForma key with I and L made one in its residues only (not
    inside ``[...]``, ``<...>`` or ``{...}``, where ``UNIMOD`` has an I)."""
    if "I" not in key:
        return key
    parts = _BRACKETED.split(key)
    parts[::2] = [part.replace("I", "L") for part in parts[::2]]
    return "".join(parts)


def _residues(key: str) -> str:
    """The residues of a canonical ProForma key (its letters outside any
    bracket)."""
    return _NOT_RESIDUE.sub("", _BRACKETED.sub("", key))


@cache
def _residue_elements(residue: str) -> frozenset[str]:
    from constellation.core.sequence.protein import protein_composition

    return frozenset(e for e, n in protein_composition(residue).atoms.items() if n)


def _chain_has(symbol: str, residues: str) -> bool:
    """Whether a peptide chain of these residues has an atom of the element
    (a global label covers the chain, not a modification's atoms; PI,
    2026-11-05). C, H, N and O are in every chain."""
    if symbol in ("C", "H", "N", "O"):
        return True
    return any(symbol in _residue_elements(r) for r in set(residues))


def observable_key(key: str, residues: str | None = None) -> str:
    """The molecule a canonical peptide key names, as a mass spectrometer
    sees it: I and L made one in its residues, and a global label dropped
    when the chain has no atom of its element. ``residues`` (the key's
    residues) saves finding them again."""
    if "<" in key:
        residues = _residues(key) if residues is None else residues
        key = _LABEL.sub(
            lambda m: m.group(0) if _chain_has(parse_isotope_label(m.group(1))[1], residues.upper()) else "",
            key,
        )
    return _il_residues(key)


def _expand_fixed(p: Peptidoform) -> Peptidoform:
    """A global fixed declaration (``<[Mod]@C>``) put on every site it
    names that carries no explicit modification (ProForma 2.0 §4.6.2)."""
    residue_mods = {i: tuple(m) for i, m in p.residue_mods.items()}
    n_term, c_term = tuple(p.n_term_mods), tuple(p.c_term_mods)
    sequence = p.sequence.upper()
    for mod, locations in p.fixed_mods:
        tagged = TaggedMod(mod=mod)
        for loc in locations:
            if loc == "N-term":
                n_term = n_term if p.n_term_mods else (*n_term, tagged)
            elif loc == "C-term":
                c_term = c_term if p.c_term_mods else (*c_term, tagged)
            else:
                for i, r in enumerate(sequence):
                    if (loc == "*" or r == loc.upper()) and i not in p.residue_mods:
                        residue_mods[i] = (*residue_mods.get(i, ()), tagged)
    return Peptidoform(
        sequence=p.sequence,
        residue_mods=residue_mods,
        n_term_mods=n_term,
        c_term_mods=c_term,
        labile_mods=p.labile_mods,
        unknown_pos_mods=p.unknown_pos_mods,
        ranges=p.ranges,
        global_isotopes=p.global_isotopes,
    )


def _mod_text(mod: ModRef, vocab: ModVocab) -> str:
    """A modification's canonical name, as it is written inside ``[...]``."""
    key = canonical_peptide_key(Peptidoform("A", labile_mods=(mod,)), vocab=vocab)
    return _LABILE.search(key).group(1)


def _family_form(modseq: str, vocab: ModVocab) -> tuple[str, Counter[str]]:
    """A peptide's canonical key, and its edits of no position (a
    modification of unknown position or on a range, or one of an
    ambiguity group), which the key leaves out. A global fixed declaration
    is expanded first. Most keys are canonical already and take the first
    line."""
    try:
        return canonical_peptide_key(modseq, vocab=vocab), Counter()
    except NoCanonicalKeyError:
        pass
    parsed = parse_proforma(modseq)
    if isinstance(parsed, MultiPeptidoform):
        raise NoCanonicalKeyError(f"a cross-linked peptidoform has no family: {modseq!r}")
    parsed = _expand_fixed(parsed)
    unplaced: Counter[str] = Counter()
    for mod, count in parsed.unknown_pos_mods:
        unplaced[_mod_text(mod, vocab)] += count
    for r in parsed.ranges:
        unplaced.update(_mod_text(m, vocab) for m in r.mods)

    def placed(mods: tuple[TaggedMod, ...]) -> tuple[TaggedMod, ...]:
        kept = []
        for t in mods:
            if t.group_id is None and t.mod is not None:
                kept.append(TaggedMod(mod=t.mod))
            elif t.mod is not None:  # an ambiguity group's declared member
                unplaced[_mod_text(t.mod, vocab)] += 1
        return tuple(kept)

    residue_mods = {i: placed(m) for i, m in parsed.residue_mods.items()}
    stripped = Peptidoform(
        sequence=parsed.sequence,
        residue_mods={i: m for i, m in residue_mods.items() if m},
        n_term_mods=placed(parsed.n_term_mods),
        c_term_mods=placed(parsed.c_term_mods),
        labile_mods=parsed.labile_mods,
        global_isotopes=parsed.global_isotopes,
    )
    return canonical_peptide_key(stripped, vocab=vocab), unplaced


def _identity(namespace: str, parent: str, edits: list[str]) -> str:
    return f"{FAMILY_SCHEME}|{namespace}|{il_key(parent.upper())}|{_edit_text(edits)}"


def _family_rows(library: Library, vocab: ModVocab) -> tuple[list[str], list[str], list[bool], list[int]]:
    """Per peptide, in the peptide table's order: its identity string, its
    localization string, whether it is a deletion and how many
    explanations its identity family joins (module docstring)."""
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
    n = peptides.num_rows
    up = list(range(n))

    def find(i: int) -> int:
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    def union(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            up[max(a, b)] = min(a, b)

    first_of: dict[str, int] = {}  # a molecule's or an explanation's first peptide
    molecules: list[str] = []
    explanations: list[list[str]] = []
    is_deletion: list[bool] = []
    for i, (pid, modseq, decoy, decoy_set) in enumerate(
        zip(*(peptides.column(c).to_pylist() for c in ("peptide_id", "modified_sequence", "is_decoy", "decoy_set")),
            strict=True)  # fmt: skip
    ):
        key, unplaced = _family_form(modseq, vocab)
        residues = _residues(key)
        namespace = "target" if not decoy else ("decoy" if decoy_set is None else f"decoy:{decoy_set}")
        molecule = observable_key(key, residues)
        edits = _edits(molecule)
        if unplaced:  # not one molecule: its own, with what it leaves unplaced
            edits += list(unplaced.elements())
            molecule += "|unplaced:" + _edit_text(list(unplaced.elements()))
        molecule = f"{namespace}|{molecule}"
        found = parents.get(pid)
        mine = (
            sorted({_identity(namespace, parent, [*edits, f"del:{il_key(residue.upper())}"])
                    for parent, residue in found})  # fmt: skip
            if found
            else [_identity(namespace, residues, edits)]
        )
        molecules.append(molecule)
        explanations.append(mine)
        is_deletion.append(bool(found))
        for token in (f"m|{molecule}", *(f"e|{e}" for e in mine)):
            j = first_of.setdefault(token, i)
            if j != i:
                union(i, j)
    family_min: dict[int, str] = {}
    family_set: dict[int, set[str]] = {}
    for i in range(n):
        root = find(i)
        family_set.setdefault(root, set()).update(explanations[i])
        best = explanations[i][0]
        if root not in family_min or best < family_min[root]:
            family_min[root] = best
    identity = [family_min[find(i)] for i in range(n)]
    localization = [f"{identity[i]}|{molecules[i]}" for i in range(n)]
    counts = [len(family_set[find(i)]) for i in range(n)]
    return identity, localization, is_deletion, counts


def family_strings(library: Library, *, vocab: ModVocab = UNIMOD) -> tuple[list[str], list[str], list[bool]]:
    """Per peptide, in the peptide table's order: its identity string, its
    localization string and whether it is a deletion (or a decoy made from
    one). :func:`peptide_families` hashes the strings."""
    identity, localization, is_deletion, _counts = _family_rows(library, vocab)
    return identity, localization, is_deletion


def peptide_families(library: Library, *, vocab: ModVocab = UNIMOD) -> pa.Table:
    """``PEPTIDE_FAMILY_TABLE``: every peptide's identity and localization
    family, whether it is a deletion and how many explanations its family
    joins (module docstring), in the peptide table's order."""
    identity, localization, is_deletion, counts = _family_rows(library, vocab)
    return pa.table(
        {
            "peptide_id": library.peptides.column("peptide_id").combine_chunks(),
            "is_deletion": pa.array(np.asarray(is_deletion, dtype=bool), pa.bool_()),
            "identity_family": content_ids(identity),
            "localization_family": content_ids(localization),
            "family_explanations": pa.array(np.asarray(counts, dtype=np.int32), pa.int32()),
        },
        schema=PEPTIDE_FAMILY_TABLE,
    )
