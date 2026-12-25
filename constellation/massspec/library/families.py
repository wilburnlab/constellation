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
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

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

__all__ = [
    "FAMILY_POPULATION_KEY",
    "FAMILY_SCHEME",
    "check_family_population",
    "family_population",
    "family_strings",
    "observable_key",
    "observable_keys",
    "peptide_families",
    "population_fingerprint",
]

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


def _labelled_elements(peptidoforms: list[Peptidoform], vocab: ModVocab) -> list[frozenset[str] | None]:
    """Per peptidoform, the elements its global labels cover at least one
    atom of: of the chain's (its residues and termini) as its
    modifications leave it (``core.sequence.protein.labelled_compositions``),
    since a label covers the chain and not a modification's atoms (PI,
    2026-11-05) and a modification that removes atoms takes them off the
    labelled chain. ``Cys->Dha`` removes H2S, so ``<34S>`` on a chain whose
    only sulfur was that cysteine's covers nothing (Codex's second review of
    §2, H5; until then the residues alone decided, and the chain's sulfur
    counted). None where the chemistry cannot be computed (an unknown
    residue, a modification of no known composition): the label is kept
    then, as an edit, rather than assumed to change nothing."""
    from constellation.core.chem.elements import ELEMENTS
    from constellation.core.sequence.protein import labelled_compositions

    def elements(row) -> frozenset[str]:
        return frozenset(ELEMENTS.symbols[int(e)] for e in np.flatnonzero(row))

    try:
        counts = labelled_compositions(peptidoforms, vocab=vocab).numpy()
        return [elements(row) for row in counts]
    except (ValueError, KeyError, NotImplementedError):
        pass
    out: list[frozenset[str] | None] = []
    for pf in peptidoforms:
        try:
            out.append(elements(labelled_compositions([pf], vocab=vocab).numpy()[0]))
        except (ValueError, KeyError, NotImplementedError):
            out.append(None)
    return out


def _drop_labels(key: str, covered: frozenset[str] | None) -> str:
    """``key`` less each global label of an element ``covered`` does not
    hold (None: keep them all)."""
    if covered is None:
        return key
    return _LABEL.sub(lambda m: m.group(0) if parse_isotope_label(m.group(1))[1] in covered else "", key)


def observable_keys(
    keys: Sequence[str],
    peptidoforms: Sequence[Peptidoform] | None = None,
    *,
    vocab: ModVocab = UNIMOD,
) -> list[str]:
    """The molecules canonical peptide keys name, as a mass spectrometer
    sees them: I and L made one in its residues, and a global label dropped
    when the chain, as its modifications leave it, has no atom of its
    element (:func:`_labelled_elements`). ``peptidoforms`` (the keys'
    parsed forms, labels included) saves parsing them again. The
    chemistry is computed in one batch, for the keys with a label only."""
    out = list(keys)
    labelled = [i for i, k in enumerate(keys) if "<" in k]
    if labelled:
        forms = [
            peptidoforms[i] if peptidoforms is not None else _expand_fixed(parse_proforma(keys[i]))
            for i in labelled
        ]
        for i, covered in zip(labelled, _labelled_elements(forms, vocab), strict=True):
            out[i] = _drop_labels(keys[i], covered)
    return [_il_residues(k) for k in out]


def observable_key(key: str, residues: str | None = None, *, vocab: ModVocab = UNIMOD) -> str:
    """:func:`observable_keys` of one key. ``residues`` is accepted for
    callers of the first form of this function and not needed."""
    del residues
    return observable_keys([key], vocab=vocab)[0]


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


def _is_info(mod: ModRef | None) -> bool:
    """An ``INFO:`` tag: a note, no chemistry."""
    return mod is not None and (mod.cv == "INFO" or mod.info_text is not None)


def _family_form(modseq: str, vocab: ModVocab) -> tuple[str, Counter[str], list[str], Peptidoform | None]:
    """A peptide's canonical key; its edits of no position (a modification
    of unknown position or on a range, or one of an ambiguity group), which
    the key leaves out; where each of those may sit (``MOD@?`` for an
    unknown position, ``MOD@START-END`` for a range, ``MOD@I,J`` for an
    ambiguity group's sites, 0-based), which its molecule keeps so that
    forms of disjoint possible sites are not one localization (Codex's
    second review of §2, L7); and, when it was parsed, its peptidoform
    (with a global fixed declaration expanded), for its chemistry. An
    ``INFO:`` tag is a note, not an edit, and is dropped (L6: until then it
    made a library ``assign_ids`` takes unkeyable here). Most keys are
    canonical already and take the first line."""
    try:
        return canonical_peptide_key(modseq, vocab=vocab), Counter(), [], None
    except NoCanonicalKeyError:
        pass
    parsed = parse_proforma(modseq)
    if isinstance(parsed, MultiPeptidoform):
        raise NoCanonicalKeyError(f"a cross-linked peptidoform has no family: {modseq!r}")
    parsed = _expand_fixed(parsed)
    unplaced: Counter[str] = Counter()
    where: list[str] = []
    for mod, count in parsed.unknown_pos_mods:
        if not _is_info(mod):
            text = _mod_text(mod, vocab)
            unplaced[text] += count
            where.extend([f"{text}@?"] * count)
    for r in parsed.ranges:
        for m in r.mods:
            if not _is_info(m):
                text = _mod_text(m, vocab)
                unplaced[text] += 1
                where.append(f"{text}@{r.start}-{r.end}")
    group_sites: dict[str, list[str]] = {}
    group_mods: dict[str, list[str]] = {}

    def placed(mods: tuple[TaggedMod, ...], site: str) -> tuple[TaggedMod, ...]:
        kept = []
        for t in mods:
            if _is_info(t.mod):
                continue
            if t.group_id is None and t.mod is not None:
                kept.append(TaggedMod(mod=t.mod))
            elif t.group_id is not None:  # a member of an ambiguity group
                group_sites.setdefault(t.group_id, []).append(site)
                if t.mod is not None:
                    text = _mod_text(t.mod, vocab)
                    unplaced[text] += 1
                    group_mods.setdefault(t.group_id, []).append(text)
        return tuple(kept)

    residue_mods = {i: placed(m, str(i)) for i, m in sorted(parsed.residue_mods.items())}
    n_term = placed(parsed.n_term_mods, "N")
    c_term = placed(parsed.c_term_mods, "C")
    for group, mods in group_mods.items():
        sites = ",".join(group_sites.get(group, ()))
        where.extend(f"{text}@{sites}" for text in mods)
    stripped = Peptidoform(
        sequence=parsed.sequence,
        residue_mods={i: m for i, m in residue_mods.items() if m},
        n_term_mods=n_term,
        c_term_mods=c_term,
        labile_mods=tuple(m for m in parsed.labile_mods if not _is_info(m)),
        global_isotopes=parsed.global_isotopes,
    )
    return canonical_peptide_key(stripped, vocab=vocab), unplaced, sorted(where), parsed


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
    columns = ("peptide_id", "modified_sequence", "is_decoy", "decoy_set")
    rows = list(zip(*(peptides.column(c).to_pylist() for c in columns), strict=True))
    forms = [_family_form(modseq, vocab) for _pid, modseq, _d, _s in rows]
    # Every label's effect in one batch (its chemistry, for the labelled only).
    labelled = [i for i, f in enumerate(forms) if "<" in f[0]]
    covered: dict[int, frozenset[str] | None] = {}
    if labelled:
        parsed = [forms[i][3] if forms[i][3] is not None else _expand_fixed(parse_proforma(forms[i][0]))
                  for i in labelled]  # fmt: skip
        covered = dict(zip(labelled, _labelled_elements(parsed, vocab), strict=True))
    for i, ((pid, _modseq, decoy, decoy_set), (key, unplaced, where, _pf)) in enumerate(zip(rows, forms, strict=True)):
        residues = _residues(key)
        namespace = "target" if not decoy else ("decoy" if decoy_set is None else f"decoy:{decoy_set}")
        molecule = _il_residues(_drop_labels(key, covered[i]) if i in covered else key)
        edits = _edits(molecule)
        if unplaced:  # not one molecule: its own, with what it leaves unplaced and where it may sit
            edits += list(unplaced.elements())
            molecule += "|unplaced:" + ",".join(where)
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


#: The schema-metadata key of a family table's population fingerprint
#: (:func:`family_population`).
FAMILY_POPULATION_KEY = b"x.constellation.family_population"


def population_fingerprint(library: Library) -> str:
    """A digest of what a library's families are computed from: the
    scheme, and every peptide's id, form, namespace (decoy and set) and
    deletion parents, in peptide-id order (xxh3-128, hex). Families are
    closed transitively over the whole population (module docstring), so
    the families of one candidate depend on which others are held:
    computed over a subset, two candidates a third joined fall apart
    (Codex's second review of §2, H6). Equal fingerprints mean families
    computed over one population, whose ids may be compared and merged;
    different ones mean they may not."""
    import xxhash

    peptides = library.peptides.select(["peptide_id", "modified_sequence", "is_decoy", "decoy_set"])
    peptides = peptides.take(pc.sort_indices(peptides, sort_keys=[("peptide_id", "ascending")]))
    deletions = library.peptide_deletions.select(["peptide_id", "parent_sequence", "residue"])
    deletions = deletions.group_by(["peptide_id", "parent_sequence", "residue"]).aggregate([])
    deletions = deletions.take(
        pc.sort_indices(deletions, sort_keys=[(c, "ascending") for c in ("peptide_id", "parent_sequence", "residue")])
    )
    digest = xxhash.xxh3_128()
    digest.update(f"{FAMILY_SCHEME}\x1e".encode())
    for table in (peptides, deletions):
        digest.update(f"{table.num_rows}\x1e".encode())
        for column in table.column_names:
            digest.update(("\x1f".join(map(repr, table.column(column).to_pylist())) + "\x1e").encode())
    return digest.hexdigest()


def family_population(families: pa.Table | pa.Schema) -> str | None:
    """The population fingerprint a ``PEPTIDE_FAMILY_TABLE`` was computed
    over (:func:`population_fingerprint`), or None for one that records
    none."""
    schema = families.schema if isinstance(families, pa.Table) else families
    value = (schema.metadata or {}).get(FAMILY_POPULATION_KEY)
    return None if value is None else value.decode()


def check_family_population(*families: pa.Table | pa.Schema) -> str:
    """The one population fingerprint of these family tables; refuses
    tables that record none or record different ones (families computed
    over different populations cannot be merged: Codex's second review of
    §2, H6)."""
    found = [family_population(f) for f in families]
    if not found or any(f is None for f in found):
        raise ValueError("a family table records no population fingerprint; compute it with peptide_families")
    if len(set(found)) > 1:
        raise ValueError(
            f"family tables computed over different populations ({sorted(set(found))}): compute the families "
            "once, over the whole candidate population, before partitioning or subsetting it"
        )
    return found[0]


def peptide_families(library: Library, *, vocab: ModVocab = UNIMOD) -> pa.Table:
    """``PEPTIDE_FAMILY_TABLE``: every peptide's identity and localization
    family, whether it is a deletion and how many explanations its family
    joins (module docstring), in the peptide table's order. Its schema
    metadata records the population it was computed over
    (:data:`FAMILY_POPULATION_KEY`, :func:`population_fingerprint`): compute
    the families of a search once, over its whole candidate population,
    and join them to its queries by ``peptide_id``; never compute them
    again over a subset or a partition."""
    identity, localization, is_deletion, counts = _family_rows(library, vocab)
    schema = PEPTIDE_FAMILY_TABLE.with_metadata(
        {**(PEPTIDE_FAMILY_TABLE.metadata or {}), FAMILY_POPULATION_KEY: population_fingerprint(library).encode()}
    )
    return pa.table(
        {
            "peptide_id": library.peptides.column("peptide_id").combine_chunks(),
            "is_deletion": pa.array(np.asarray(is_deletion, dtype=bool), pa.bool_()),
            "identity_family": content_ids(identity),
            "localization_family": content_ids(localization),
            "family_explanations": pa.array(np.asarray(counts, dtype=np.int32), pa.int32()),
        },
        schema=schema,
    )
