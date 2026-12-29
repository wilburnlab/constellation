"""Family keys: which candidates are the same identity, and which differ
only in where their edits sit (``docs/plans/ladder-evidence.md`` §2,
"Design (2026-12-24)" and "§2 as built, revised after Codex's review";
the margins of §3.5 compare them).

:func:`peptide_families` gives every peptide of a library two content ids
(xxh64, ``core.ids.content_id``) and says how many explanations its
identity family joins.

Two things are read off each peptide:

its **molecule** (:func:`observable_key`)
    its namespace and its canonical ProForma key with every global label
    dropped that changes no atom of the chain (``<34S>`` on a peptide with
    no C or M). Two peptides with one molecule are one candidate to a mass
    spectrometer. I and L are two residues (PI, 2026-12-28: they give
    different fragment ions and retention times), so I/L twins are two
    molecules.
its **explanations**
    ``FAMILY_SCHEME|NAMESPACE|PARENT|EDITS``, one per way the library says
    it was made. NAMESPACE is ``target``, or ``decoy:SET`` for a decoy (a
    null ``is_decoy`` reads as a target). PARENT is the peptide's own
    residues, or for a single-residue deletion (and a decoy made from one)
    each parent of its ``PEPTIDE_DELETION_TABLE`` rows; a peptide a span
    makes that is also a deletion (a route of it, decision 113) has both,
    and is not ``is_deletion``.
    EDITS is the sorted multiset of its edits by type, positions dropped:
    each modification by its canonical accession (terminal and side-chain
    alike), each effective global label as ``label:13C``, a deletion as
    ``del:L`` (the deleted residue), and a deletion row's residue loss
    (``n_loss`` / ``c_loss``) by its accession, as a spelled one is: the
    route's whole change from its parent (decision 118: until then a row's
    loss was left out, and a deletion that also lost its methionine shared
    an explanation with one that kept it, 131 Da apart).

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
edits. Forms that differ only in a label that changes no atom share both
keys. I/L twins share neither by being twins (decision 117: until then
they shared both, so neither was ever the other's competitor); a pair of
them shares an identity family only where an explanation joins them (one
parent's two deletions), and is then each other's localization
competitor.

The family is a peptide's, not a precursor's: every charge of a peptide
is one family, joined to a precursor, a sweep query or an
``XIC_TARGET_TABLE`` row by ``peptide_id``. A decoy's keys follow the same
rule in its own namespace, so no decoy shares a family with a target.

The keys are computed from the library's own tables and not stored in it,
so a library without deletions is what it was. Any library whose peptides
each name their modifications has them: a global fixed declaration
(``<[Carbamidomethyl]@C>``) is expanded onto its sites, and a modification
of unknown position or on a range is an edit with no position (its
molecule is marked unlocalized); a cross-linked or branched peptidoform
(two chains, or an ``#XL`` / ``#BRANCH`` group within one) is refused
(``NoCanonicalKeyError``).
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
    "stamp_families",
]

#: Names the recipe; part of every key string, so a change to it is a
#: new name and new ids. ``family-v2`` (2026-12-25, Codex's review of §2):
#: the deleted residue with I and L made one, labels that change no atom
#: dropped, and families closed over shared molecules and explanations.
#: ``family-v3`` (2026-12-28, decisions 117 and 118): I and L two residues
#: in molecules, parents and deleted residues (PI), and a deletion row's
#: residue loss an edit of its explanation.
FAMILY_SCHEME = "family-v3"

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
    from constellation.core.sequence.protein import ImpossibleCompositionError, labelled_compositions

    # A chain left with negative atoms (two Cys->Dha on one cysteine) is no
    # molecule: core refuses its every mass and composition
    # (``ImpossibleCompositionError``), and the families refuse it too, by
    # that one rule (Codex's third review of §2, M16; until the Claude
    # review of its fix round the families had a copy of their own).
    def elements(row) -> frozenset[str]:
        return frozenset(ELEMENTS.symbols[int(e)] for e in np.flatnonzero(row))

    # A modification of no known composition (a bare mass, a glycan) takes
    # off what it takes off unknown: its label is kept (until 2026-12-25 a
    # bare mass, which the chemistry counts as no atoms, let the label go:
    # <34S>PEP[+12.3]TIDEK was PEP[+12.3]TIDEK; Codex's third review of §2,
    # M16).
    known = [not _unresolved(pf) for pf in peptidoforms]
    # A global label beside an isotope-label modification has no mass, and
    # no family (core's one rule, _refuse_label_with_heavy_modification;
    # until the fourth Claude review of §2 it had one; science F7).
    from constellation.core.sequence.protein import _refuse_label_with_heavy_modification

    memo: dict = {}
    for pf in peptidoforms:
        if pf.global_isotopes:
            _refuse_label_with_heavy_modification(pf, vocab, memo=memo)
    out: list[frozenset[str] | None] = [None] * len(peptidoforms)
    todo = [i for i, k in enumerate(known) if k]
    try:
        counts = labelled_compositions([peptidoforms[i] for i in todo], vocab=vocab).numpy() if todo else None
    except ImpossibleCompositionError:
        raise
    except (ValueError, KeyError, NotImplementedError):
        counts = None
    if counts is not None:
        for i, row in zip(todo, counts, strict=True):
            out[i] = elements(row)
        return out
    for i in todo:
        try:
            row = labelled_compositions([peptidoforms[i]], vocab=vocab).numpy()[0]
        except ImpossibleCompositionError:
            raise
        except (ValueError, KeyError, NotImplementedError):
            continue
        out[i] = elements(row)
    return out


def _unresolved(pf: Peptidoform) -> bool:
    """Whether a peptidoform has a modification of no known composition: a
    bare mass (``[+12.3]``) or a glycan, wherever it sits."""

    def unknown(mod: ModRef | None) -> bool:
        if mod is None or mod.cv == "INFO" or mod.info_text is not None:
            return False
        if mod.glycan is not None:
            return True
        return mod.mass_delta is not None and mod.accession is None and mod.name is None and mod.formula is None

    tagged = [t for m in pf.residue_mods.values() for t in m] + list(pf.n_term_mods) + list(pf.c_term_mods)
    mods = [t.mod for t in tagged] + list(pf.labile_mods) + [m for m, _ in pf.unknown_pos_mods]
    mods += [m for r in pf.ranges for m in r.mods] + [m for m, _ in pf.fixed_mods]
    return any(unknown(m) for m in mods)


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
    """The molecules canonical peptide keys name: a global label dropped
    when the chain, as its modifications leave it, has no atom of its
    element (:func:`_labelled_elements`). ``peptidoforms`` (the keys'
    parsed forms, labels included) saves parsing them again. The
    chemistry is computed in one batch, for the keys with a label only.
    I and L are kept apart: the molecule itself, which is what a search
    space merges on (PI, 2026-12-28: degeneracy is molecular identity,
    never mass; I/L twins are two molecules, never collapsed; the ``il``
    switch that made them one is gone, decision 117)."""
    out = list(keys)
    labelled = [i for i, k in enumerate(keys) if "<" in k]
    if labelled:
        forms = [
            peptidoforms[i] if peptidoforms is not None else _expand_fixed(parse_proforma(keys[i]))
            for i in labelled
        ]
        for i, covered in zip(labelled, _labelled_elements(forms, vocab), strict=True):
            out[i] = _drop_labels(keys[i], covered)
    return out


def observable_key(key: str, residues: str | None = None, *, vocab: ModVocab = UNIMOD) -> str:
    """:func:`observable_keys` of one key. ``residues`` is accepted for
    callers of the first form of this function and not needed."""
    del residues
    return observable_keys([key], vocab=vocab)[0]


def _expand_fixed(p: Peptidoform) -> Peptidoform:
    """A global fixed declaration (``<[Mod]@C>``) put on every site it
    names that carries no explicit modification (ProForma 2.0 §4.6.2), by
    core's one rule (``core.sequence.protein.fixed_mod_residue_indices``,
    ``fixed_mod_on_terminal``), which the masses and the fragment ladders
    use too; an ``INFO:`` note holds no site."""
    from constellation.core.sequence.protein import fixed_mod_on_terminal, fixed_mod_residue_indices

    residue_mods = {i: tuple(m) for i, m in p.residue_mods.items()}
    n_term, c_term = tuple(p.n_term_mods), tuple(p.c_term_mods)
    for mod, locations in p.fixed_mods:
        tagged = TaggedMod(mod=mod)
        for loc in locations:
            if loc == "N-term":
                n_term = (*n_term, tagged) if fixed_mod_on_terminal(loc, p) else n_term
            elif loc == "C-term":
                c_term = (*c_term, tagged) if fixed_mod_on_terminal(loc, p) else c_term
            else:
                for i in fixed_mod_residue_indices(p.sequence, loc, p):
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
    linked = {
        t.group_id
        for mods in (*parsed.residue_mods.values(), parsed.n_term_mods, parsed.c_term_mods)
        for t in mods
        if t.group_id is not None and (t.group_id.upper().startswith("XL") or t.group_id.upper() == "BRANCH")
    }
    if linked:
        # A cross-link (``#XL1``) or branch (``#BRANCH``) within one chain is
        # one linking modification on two sites, not an ambiguity group:
        # until 2026-12-25 it was read as one, each declaration counted as
        # an edit, and PEPK[UNIMOD:1#XL1]TIDEK[UNIMOD:1#XL1]R (one acetyl's
        # mass, by core's rule) shared a family with two acetyls, 42.01 Da
        # heavier (the Claude review of §2's third fix round, science F2).
        raise NoCanonicalKeyError(f"a cross-linked or branched peptidoform has no family: {modseq!r}")
    parsed = _expand_fixed(_written_on_first_member(parsed))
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
        if len(mods) > 1:
            # core's rule (``core.sequence.protein``): an ambiguity group's
            # modification declared on two members does not say whether it
            # is one or two, and core refuses its mass; until 2026-12-25 the
            # family counted two (Codex's third review of §2, L13).
            raise ValueError(
                f"ambiguity group #{group} of {modseq!r} declares its modification on more than one member: "
                "write it on one member and the bare label on the others"
            )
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


def _written_on_first_member(p: Peptidoform) -> Peptidoform:
    """``p`` with each ambiguity group's modification written on its first
    member, where where it is written changes nothing: every member is a
    residue of one letter and none holds another modification that would
    keep a fixed one off it. A fixed modification lands on the members the
    group's modification is not written on (``core.sequence.protein.
    occupies_site``, decision 46), so ``<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK``
    and ``...C[#g1]SC[Oxidation#g1]PEK`` (one oxidation and one
    carbamidomethyl on C6 and C8, which is not known) had one mass and
    identity family and two localization families, as if two positional
    isomers (the third Claude review of §2, boundaries F4, science F2).
    Members of different residues, or one holding another modification,
    differ in mass with the written member (decision 46) and are left as
    they are; so are cross-links and branches."""
    from constellation.core.sequence.protein import occupies_site

    members: dict[str, list[int]] = {}
    for i, tms in p.residue_mods.items():
        for t in tms:
            if t.group_id is not None:
                members.setdefault(t.group_id.lower(), []).append(i)
    on_terminus = {t.group_id.lower() for t in (*p.n_term_mods, *p.c_term_mods) if t.group_id is not None}
    moves: dict[str, tuple[int, int]] = {}
    for gid, sites in members.items():
        sites = sorted(set(sites))
        if gid in on_terminus or gid.startswith("xl") or gid == "branch" or len(sites) < 2:
            continue
        if len({p.sequence[i] for i in sites}) != 1:
            continue
        if any(occupies_site([t for t in p.residue_mods[i] if (t.group_id or "").lower() != gid]) for i in sites):
            continue
        writers = [i for i in sites if any((t.group_id or "").lower() == gid and t.mod is not None for t in p.residue_mods[i])]
        if len(writers) == 1 and writers[0] != sites[0]:
            moves[gid] = (writers[0], sites[0])
    if not moves:
        return p
    residue_mods = {i: list(tms) for i, tms in p.residue_mods.items()}
    for gid, (writer, first) in moves.items():
        w = next(k for k, t in enumerate(residue_mods[writer]) if (t.group_id or "").lower() == gid and t.mod is not None)
        f = next(k for k, t in enumerate(residue_mods[first]) if (t.group_id or "").lower() == gid)
        written, bare = residue_mods[writer][w], residue_mods[first][f]
        residue_mods[writer][w] = TaggedMod(mod=None, group_id=written.group_id, score=written.score)
        residue_mods[first][f] = TaggedMod(mod=written.mod, group_id=bare.group_id, score=bare.score)
    return Peptidoform(
        sequence=p.sequence,
        residue_mods={i: tuple(tms) for i, tms in residue_mods.items()},
        n_term_mods=p.n_term_mods,
        c_term_mods=p.c_term_mods,
        labile_mods=p.labile_mods,
        unknown_pos_mods=p.unknown_pos_mods,
        ranges=p.ranges,
        global_isotopes=p.global_isotopes,
        fixed_mods=p.fixed_mods,
    )


#: A modification inside a canonical key (``[...]``).
_MOD_TOKEN = re.compile(r"\[([^\[\]]*)\]")
#: What a canonical key may hold that a token sum does not judge: a global
#: fixed declaration, a labile or unknown-position modification, a range,
#: a group label.
_NOT_SUMMED = re.compile(r"<\[|\{|\^|\(|#|\]\?")


def _refuse_impossible(rows: list, forms: list, vocab: ModVocab) -> None:
    """Refuses a peptide whose modifications take more atoms off it than it
    holds (``core.sequence.protein.refuse_impossible_composition``), labelled
    or not, as every mass does. Until the third Claude review of §2 the
    families refused only labelled ones (through their labels' chemistry),
    and unlabelled ``AC[UNIMOD:368][UNIMOD:368]DEK`` had a family
    (boundaries F5). A canonical key whose modifications, all of them, take
    what any site holds (``fits_every_site``: one deamidation) is judged by
    its tokens alone, not parsed."""
    from constellation.core.sequence.protein import fits_every_site, refuse_impossible_composition, taken_atoms

    vectors: dict[ModRef, np.ndarray | None] = {}
    tokens: dict[str, np.ndarray | None] = {}
    memo: dict = {}

    def taken_of(modref: ModRef) -> np.ndarray | None:
        if modref not in vectors:
            try:
                vectors[modref] = taken_atoms(modref, vocab)
            except (KeyError, NotImplementedError, ValueError):
                # not this vocabulary's (a name, as the families take it), a
                # glycan, a charged formula: of no composition the families
                # judge, as before the third Claude review of §2 (until the
                # fourth, one such peptide stopped a library's families;
                # boundaries F4, science F5)
                vectors[modref] = None
        return vectors[modref]

    def token(text: str) -> np.ndarray | None:
        if text not in tokens:
            tokens[text] = taken_of(parse_proforma(f"A[{text}]").residue_mods[0][0].mod)
        return tokens[text]

    n = None
    for (pid, _modseq, _d, _s), (key, _unplaced, _where, parsed) in zip(rows, forms, strict=True):
        if parsed is None:
            # A key whose only modifications are labile ({...}) is judged
            # too (until the fourth Claude review of §2 it was skipped, and
            # {Formula:S-1}AAAK had a family; science F6).
            if "[" not in key and "{" not in key and "<" not in key:
                continue
            if not _NOT_SUMMED.search(key):
                taking = [v for v in map(token, _MOD_TOKEN.findall(key)) if v is not None]
                if not taking:
                    continue
                total = sum(taking)
                n = n or len(total) // 3
                if not (total[n:] < 0).any() and fits_every_site(total[:n]):
                    continue
            parsed = parse_proforma(key)
        refuse_impossible_composition(parsed, vocab=vocab, taken_of=taken_of, where=f" (peptide {pid})", memo=memo)


def _route_edits(edits: list[str], losses: tuple[str, ...]) -> list[str]:
    """A deletion route's edits from its parent: the peptide's own (its
    spelling's, where the loss's product is written plainly) less what each
    residue loss on the route leaves at its terminus, plus the loss itself
    (decision 118). UNIMOD:766 is the methionine's loss and an N-terminal
    acetyl: a peptide spelled ``[UNIMOD:1]-AEPTMDEK`` made through it is
    ``UNIMOD:766`` and the deletion from its parent, not ``UNIMOD:766`` and
    an acetyl too (Codex's review of §2 at 21b0705, H1: the acetyl was
    counted twice, so ``[UNIMOD:766]-MMAEPTDEK[UNIMOD:1]``, 42 Da heavier,
    shared its identity family). The spelling holds what the loss leaves
    whenever a loss is recorded (the route's sequence less the residue is
    the spelling's, and the two are one molecule). Since decision 126 a
    search space writes every row as its molecule, so a row's own edits
    hold no loss, and its span routes' losses are on their edges."""
    if not losses:
        return list(edits)
    from constellation.massspec.library.search_space import _LOSS_LEAVES

    left = Counter(edits)
    for loss in losses:
        leaves = _LOSS_LEAVES.get(loss)
        if leaves is not None:
            if not left[leaves]:
                raise ValueError(f"a route through {loss} is recorded on a peptide that holds no {leaves}, what "
                                 "that loss leaves: its spelling is not the molecule the route makes")  # fmt: skip
            left[leaves] -= 1
    return [*left.elements(), *losses]


def _identity(namespace: str, parent: str, edits: list[str]) -> str:
    return f"{FAMILY_SCHEME}|{namespace}|{parent.upper()}|{_edit_text(edits)}"


def _family_rows(library: Library, vocab: ModVocab) -> tuple[list[str], list[str], list[bool], list[int]]:
    """Per peptide, in the peptide table's order: its identity string, its
    localization string, whether it is a deletion and how many
    explanations its identity family joins (module docstring)."""
    deletions = library.peptide_deletions
    # (parent, residue, the row's residue losses): a row's loss is part of
    # its route's change from the parent (decision 118)
    parents: dict[int, list[tuple[str, str, tuple[str, ...]]]] = {}
    if deletions.num_rows:
        columns = ("peptide_id", "parent_sequence", "residue", "n_loss", "c_loss")
        distinct = deletions.select(list(columns)).group_by(list(columns)).aggregate([])
        for pid, parent, residue, n_loss, c_loss in zip(
            *(distinct.column(c).to_pylist() for c in columns), strict=True
        ):
            parents.setdefault(pid, []).append((parent, residue, tuple(x for x in (n_loss, c_loss) if x)))
    # A peptide a span makes is also its own explanation where it is a
    # deletion too (decision 113: a target that is a deletion of another
    # target's span keeps the target's explanation, and is not a deletion).
    spanned_ids = set(library.span_peptide.column("peptide_id").to_pylist()) if parents else set()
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
    _refuse_impossible(rows, forms, vocab)
    # A global label beside a fixed declaration of an isotope-label
    # modification is refused as the masses refuse it, placed or not: the
    # key drops a declaration that lands nowhere (<15N><[Label:13C(6)]@K>Y
    # is <15N>Y), so the declaration is judged as written (the fourth Claude
    # review of §2's oracle fuzz; science F7).
    from constellation.core.sequence.protein import _refuse_label_with_heavy_modification

    memo: dict = {}
    for _pid, modseq, _d, _s in rows:
        if "<[" in modseq:
            written = parse_proforma(modseq)
            if not isinstance(written, MultiPeptidoform) and written.global_isotopes:
                _refuse_label_with_heavy_modification(written, vocab, memo=memo)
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
        molecule = _drop_labels(key, covered[i]) if i in covered else key
        edits = _edits(molecule)
        if unplaced:  # not one molecule: its own, with what it leaves unplaced and where it may sit
            edits += list(unplaced.elements())
            molecule += "|unplaced:" + ",".join(where)
        molecule = f"{namespace}|{molecule}"
        found = parents.get(pid)
        spanned = pid in spanned_ids
        mine = sorted(
            {_identity(namespace, parent, [*_route_edits(edits, losses), f"del:{residue.upper()}"])
             for parent, residue, losses in found or ()}
            | ({_identity(namespace, residues, edits)} if spanned or not found else set())
        )
        molecules.append(molecule)
        explanations.append(mine)
        is_deletion.append(bool(found) and not spanned)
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
    one). :func:`peptide_families` hashes the strings. A stale search space
    is refused, as :func:`peptide_families` refuses it (decision 124;
    Codex's review of §2 at 21b0705, M4)."""
    from constellation.massspec.library.search_space import check_search_space_layout

    check_search_space_layout(library)
    identity, localization, is_deletion, _counts = _family_rows(library, vocab)
    return identity, localization, is_deletion


#: The schema-metadata key of a family table's fingerprint
#: (:func:`family_population`).
FAMILY_POPULATION_KEY = b"x.constellation.family_population"

#: The form of a family table's fingerprint. 1 (2026-12-25, ``f50a2b7``):
#: the population only. 2 (2026-12-25, Codex's third review of §2, H8):
#: ``v2.<population>.<mapping>``, the population and a digest of the
#: table's own rows. 3 (2026-12-25, the Claude review of that fix round,
#: boundaries F2, execution F2, F3 and F5):
#: ``v3.<population>.<families>.<is_deletion>.<family_explanations>``, a
#: digest per column of canonical values (so a projection, a widening of
#: an integer column or a dictionary-encoded column read back from a hive
#: partition is the same table), ``-`` for a column the table was stamped
#: without; and the population digest of Arrow buffers, length-framed. 4
#: (the third Claude review of §2, boundaries F7): the population is
#: ``<digest>-<ids>``, ``<ids>`` a digest of its peptide ids alone, which
#: every table stamped with it must hold, whatever the check is given: a
#: subset's families stamped with a library's population passed with
#: ``expected=`` (only ``library=`` compared the ids). 5 (2026-12-28, the
#: Claude review of decisions 113–116, boundaries F2): the population also
#: covers each deletion row's residue losses and, where there are
#: deletions, the peptides a span makes, which the families now read. 6
#: (2026-12-28, the PI: a stale search space is refused everywhere,
#: ladder-evidence §2 decision 124): a
#: table :func:`peptide_families` makes records the search space's
#: provenance (``search_space.SEARCH_SPACE_PROVENANCE_KEY``), so that
#: families of a space made by older code are known as such without the
#: space; tables of version 5 recorded none and are refused.
FAMILY_FINGERPRINT_VERSION = 6

#: The columns of a family table its fingerprint covers: always these, as
#: one digest, and each of :data:`_MAPPING_OPTIONAL` on its own where the
#: table has it, with its canonical type.
_MAPPING_REQUIRED = ("peptide_id", "identity_family", "localization_family")
_MAPPING_OPTIONAL = ("is_deletion", "family_explanations")
_CANONICAL_TYPES = {
    "peptide_id": pa.int64(),
    "identity_family": pa.int64(),
    "localization_family": pa.int64(),
    "is_deletion": pa.bool_(),
    "family_explanations": pa.int64(),
}
_POPULATION_NAME = re.compile(r"[A-Za-z0-9_-]+")


def _canonical(column: pa.ChunkedArray | pa.Array, name: str) -> pa.Array:
    """A column's values in one type, whatever the table's storage: a
    dictionary decoded, an integer widened to int64 (a value that does
    not fit refused), so equal values hash equal. Refuses a column of
    another kind (strings, floats) rather than cast it."""
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    if pa.types.is_dictionary(column.type):
        column = column.dictionary_decode()
    target = _CANONICAL_TYPES[name]
    text = pa.types.is_string(column.type) or pa.types.is_large_string(column.type)
    if pa.types.is_boolean(target) and text:
        # A hive partition key reads back as text: ``true`` / ``false``.
        lowered = pc.utf8_lower(column)
        if not pc.all(pc.is_in(lowered, pa.array(["true", "false"]))).as_py():
            raise ValueError(f"a family table's {name} column holds text other than true and false")
        column = pc.equal(lowered, "true")
    elif pa.types.is_integer(target) and text:
        # A hive partition by a 63-bit id reads back as text (pyarrow infers
        # int32 or text, and the ids do not fit int32): its decimals are the
        # values. Refused before (the second Claude review of §2's fourth
        # round, boundaries F6). Text that is not an int64 is refused.
        # Decimals only: a cast also read '0x10' as 16 (the third Claude
        # review of §2, boundaries I1).
        if not pc.all(pc.match_substring_regex(column, r"^-?[0-9]+$")).as_py() and len(column):
            raise ValueError(f"a family table's {name} column holds text that is not a decimal integer")
        try:
            column = column.cast(pa.int64())
        except pa.ArrowInvalid as exc:
            raise ValueError(f"a family table's {name} column holds text that is not an int64 integer: {exc}") from None
    kind = pa.types.is_boolean if pa.types.is_boolean(target) else pa.types.is_integer
    if not kind(column.type):
        raise ValueError(f"a family table's {name} column is {column.type}, not {target}")
    return column.cast(target, safe=True)


def _hash_array(digest, array: pa.Array) -> None:
    """Feeds one canonical column to ``digest``, framed: its length, which
    rows are null, its values with nulls as zero (or empty), and, for a
    string or binary column, each value's length before the bytes."""
    n = len(array)
    digest.update(f"{n}\x1f{array.type}\x1f".encode())
    if array.null_count:
        digest.update(np.asarray(array.is_valid().to_numpy(zero_copy_only=False), dtype=np.uint8).tobytes())
    if pa.types.is_string(array.type) or pa.types.is_large_string(array.type) or pa.types.is_binary(array.type):
        array = pc.fill_null(array, "").cast(pa.large_binary())
        offsets = np.frombuffer(array.buffers()[1], dtype=np.int64)[array.offset : array.offset + n + 1]
        digest.update(np.diff(offsets).astype("<i8").tobytes())
        data = array.buffers()[2]
        if data is not None and offsets[-1] > offsets[0]:
            digest.update(memoryview(data)[int(offsets[0]) : int(offsets[-1])])
        return
    if pa.types.is_boolean(array.type):
        values = np.asarray(pc.fill_null(array, False).to_numpy(zero_copy_only=False), dtype=np.uint8)
    elif pa.types.is_integer(array.type):
        values = np.asarray(pc.fill_null(array.cast(pa.int64()), 0).to_numpy(zero_copy_only=False), dtype="<i8")
    else:
        raise ValueError(f"no canonical digest of a {array.type} column")
    digest.update(values.tobytes())


def population_fingerprint(library: Library) -> str:
    """A digest of what a library's families are computed from: the
    scheme, and every peptide's id, form, namespace (decoy and set) and
    deletion parents, in peptide-id order (xxh3-128, hex). Families are
    closed transitively over the whole population (module docstring), so
    the families of one candidate depend on which others are held:
    computed over a subset, two candidates a third joined fall apart
    (Codex's second review of §2, H6). It is the first part of a family
    table's fingerprint; the rest are of the table's rows
    (:func:`stamp_families`). Hashes Arrow's buffers, length-framed (until
    the fourth review of §2, a ``repr`` of every value: 10 s and 240 MB a
    million peptides). ``<digest>-<ids>``: ``<ids>``, of the peptide ids
    alone, lets a table be checked against its population without the
    library (:data:`FAMILY_FINGERPRINT_VERSION` 4); since version 5 also
    each deletion row's residue losses and, where there are deletions, the
    ids of the peptides a span makes."""
    import xxhash

    peptides = library.peptides.select(["peptide_id", "modified_sequence", "is_decoy", "decoy_set"])
    peptides = peptides.take(pc.sort_indices(peptides, sort_keys=[("peptide_id", "ascending")]))
    columns = ["peptide_id", "parent_sequence", "residue", "n_loss", "c_loss"]
    deletions = library.peptide_deletions.select(columns).group_by(columns).aggregate([])
    deletions = deletions.take(
        pc.sort_indices(deletions, sort_keys=[(c, "ascending") for c in columns], null_placement="at_start")
    )
    # Where there are deletions, which peptides a span makes: the families
    # read it (a peptide that is a deletion and a span's is both, decision
    # 113), so a subset that keeps every peptide and deletion row and drops
    # a span edge changes them (the Claude review of decisions 113–116,
    # boundaries F2: FAMILY_FINGERPRINT_VERSION 5).
    spanned = pa.table({"peptide_id": pa.array([], pa.int64())})
    if deletions.num_rows:
        ids_of = pc.unique(library.span_peptide.column("peptide_id")).cast(pa.int64())
        spanned = pa.table({"peptide_id": ids_of.take(pc.sort_indices(ids_of))})
    ids = _ids_digest(peptides.column("peptide_id"))
    digest = xxhash.xxh3_128()
    digest.update(f"{FAMILY_SCHEME}\x1e".encode())
    for table in (peptides, deletions, spanned):
        digest.update(f"{table.num_rows}\x1e".encode())
        for column in table.column_names:
            array = table.column(column).combine_chunks()
            if pa.types.is_dictionary(array.type):
                array = array.dictionary_decode()
            if pa.types.is_integer(array.type):
                array = array.cast(pa.int64())
            elif pa.types.is_string(array.type) or pa.types.is_large_string(array.type):
                array = array.cast(pa.large_string())
            _hash_array(digest, array)
            digest.update(b"\x1e")
    return f"{digest.hexdigest()}-{ids}"


#: A population :func:`population_fingerprint` made: its digest and that of
#: its peptide ids (a hand-made population's name is any other name).
_FINGERPRINTED = re.compile(r"[0-9a-f]{32}-([0-9a-f]{32})")


def _ids_digest(column: pa.ChunkedArray | pa.Array) -> str:
    """A digest of a set of peptide ids (canonical int64, sorted;
    xxh3-128, hex): the ids a family table must hold to be a population's."""
    import xxhash

    ids = _canonical(column, "peptide_id")
    ids = ids.take(pc.sort_indices(ids))
    digest = xxhash.xxh3_128()
    _hash_array(digest, ids)
    return digest.hexdigest()


def _mapping_digests(families: pa.Table) -> tuple[str, str, str]:
    """Digests of a family table's rows, in peptide-id order, of canonical
    values (:func:`_canonical`): of each peptide's identity and
    localization family together, and of its deletion flag and its
    explanation count each on its own (``-`` where the table has no such
    column). Refuses a table with a null in them or a peptide twice."""
    import xxhash

    missing = [c for c in _MAPPING_REQUIRED if c not in families.column_names]
    if missing:
        raise ValueError(f"a family table has no {missing} column")
    present = [c for c in (*_MAPPING_REQUIRED, *_MAPPING_OPTIONAL) if c in families.column_names]
    columns = {c: _canonical(families.column(c), c) for c in present}
    for c, values in columns.items():
        if values.null_count:
            raise ValueError(f"a family table has a null {c}: every peptide has a family of its own")
    order = pc.sort_indices(columns["peptide_id"])
    ids = columns["peptide_id"].take(order)
    sorted_ids = ids.to_numpy()
    if sorted_ids.size > 1 and (sorted_ids[1:] == sorted_ids[:-1]).any():
        raise ValueError("a family table names a peptide twice")

    def digest_of(names: tuple[str, ...]) -> str:
        digest = xxhash.xxh3_128()
        digest.update(f"{len(sorted_ids)}\x1e{','.join(names)}\x1e".encode())
        _hash_array(digest, ids)
        for c in names:
            _hash_array(digest, columns[c].take(order))
        return digest.hexdigest()

    families_digest = digest_of(("identity_family", "localization_family"))
    optional = tuple(digest_of((c,)) if c in columns else "-" for c in _MAPPING_OPTIONAL)
    return families_digest, *optional


def stamp_families(families: pa.Table, population: str) -> pa.Table:
    """``families`` with the fingerprint of its rows under ``population``
    (:func:`population_fingerprint`, or a name of letters, digits, ``-``
    and ``_`` for a population made otherwise: by hand in a test, or a
    bench's). :func:`peptide_families` stamps what it makes so."""
    if not isinstance(families, pa.Table):
        raise TypeError(f"stamp_families takes a pyarrow Table, got {type(families).__name__}")
    if not isinstance(population, str) or not _POPULATION_NAME.fullmatch(population):
        raise ValueError(f"a population is named by letters, digits, '-' and '_', got {population!r}")
    stamp = ".".join((f"v{FAMILY_FINGERPRINT_VERSION}", population, *_mapping_digests(families)))
    return families.replace_schema_metadata({**(families.schema.metadata or {}), FAMILY_POPULATION_KEY: stamp.encode()})


def _as_table(families) -> pa.Table:
    """A family table to check: a Table as it is, a RecordBatch as one, a
    dataset (``pyarrow.dataset``, a partitioned family table on disk) read
    whole in the columns the fingerprint covers. A schema is refused: it
    holds no rows to check (until the fourth review of §2 it was compared
    by its stamp alone, so a partition swapped for families of another
    population passed: execution F2)."""
    import pyarrow.dataset as pads

    if isinstance(families, pa.Table):
        return families
    if isinstance(families, pa.RecordBatch):
        return pa.Table.from_batches([families])
    if isinstance(families, pads.Dataset):
        names = [c for c in (*_MAPPING_REQUIRED, *_MAPPING_OPTIONAL) if c in families.schema.names]
        return families.to_table(columns=names).replace_schema_metadata(families.schema.metadata)
    if isinstance(families, pa.Schema):
        raise TypeError(
            "a family table's schema holds no rows to check against its fingerprint: pass the table, or the "
            "pyarrow dataset of its partitions"
        )
    raise TypeError(f"a family table is a pyarrow Table, RecordBatch or dataset, got {type(families).__name__}")


def family_population(families: pa.Table | pa.Schema) -> str | None:
    """The fingerprint a family table (or its schema, or a dataset of its
    partitions) records (:func:`stamp_families`), or None for one that
    records none."""
    schema = families if isinstance(families, pa.Schema) else families.schema
    value = (schema.metadata or {}).get(FAMILY_POPULATION_KEY)
    return None if value is None else value.decode()


def _parts(stamp: str) -> list[str]:
    parts = stamp.split(".")
    if len(parts) != 5 or parts[0] != f"v{FAMILY_FINGERPRINT_VERSION}":
        raise ValueError(
            f"a family table's fingerprint {stamp!r} is not one this code makes (v{FAMILY_FINGERPRINT_VERSION}): "
            "compute the families with peptide_families, or stamp a table made otherwise with stamp_families"
        )
    return parts


def _check_rows(families: pa.Table, stamp: str) -> None:
    """Refuses a table whose rows are not those its fingerprint was made of:
    its families must be the stamped ones, and each optional column it
    holds must be the stamped one (one it was stamped without is refused,
    as nothing certifies it)."""
    parts = _parts(stamp)
    found = _mapping_digests(families)
    for name, recorded, got in zip(("families", *_MAPPING_OPTIONAL), parts[2:], found, strict=True):
        if got == "-" and name != "families":
            continue  # a projection without the column
        if recorded == "-":
            raise ValueError(f"a family table holds a {name} column its fingerprint was made without")
        if got != recorded:
            raise ValueError(
                f"a family table's rows are not those its fingerprint was made of ({name}): a slice, a "
                "concatenation or an edit of one (an Arrow join or concatenation keeps or drops the schema's "
                "metadata without regard to the rows); use the table peptide_families gave, whole, and check it "
                "before joining it"
            )


def check_family_population(
    *families: pa.Table, expected: str | None = None, library: Library | None = None
) -> str:
    """The one fingerprint of these family tables (each a Table, a
    RecordBatch, or a ``pyarrow.dataset`` of a family table's partitions).
    Refuses a table that records none, one whose rows are not those it
    records (a slice, a concatenation, an edit: Codex's third review of
    §2, M14; a partition swapped for another population's), and tables
    that record different ones: families computed over different
    populations (Codex's second review of §2, H6), or over one population
    under another vocabulary or other rules (third review, H8), cannot be
    merged. A schema is refused: it holds no rows.

    Against the search at hand: ``library`` (the library the families are
    to be used with) must be their population
    (:func:`population_fingerprint`), and ``expected`` must be the
    fingerprint found, whole, or its population part alone (a
    :func:`population_fingerprint`, or a hand-made population's name).
    A table stamped with a :func:`population_fingerprint` must hold that
    population's peptides, each once, with or without either (since the
    third Claude review of §2, boundaries F7; until then a subset's
    families stamped with the library's population passed with
    ``expected=``); one stamped with a hand-made population's name is held
    to its own rows only.

    A family table is used whole, as :func:`peptide_families` made it:
    check it here, then join it to queries by ``peptide_id``; a join's
    output carries no fingerprint. A table written as partitions is
    checked as the dataset of all of them, never part by part.

    Families of a stale search space are refused by the provenance they
    record, and ``library``, when given, by its own (decision 124; Codex's
    review of §2 at 21b0705, M4: a stale table stamped with its stale
    library's fingerprint passed, both judged only against each other)."""
    from constellation.massspec.library.search_space import check_search_space_layout, check_table_provenance

    tables = [_as_table(f) for f in families]
    for table in tables:
        check_table_provenance(table, "families")
    if library is not None:
        check_search_space_layout(library)
    found = [family_population(t) for t in tables]
    if not found or any(f is None for f in found):
        raise ValueError("a family table records no population fingerprint; compute it with peptide_families")
    for table, stamp in zip(tables, found, strict=True):
        _check_rows(table, stamp)
    if len(set(found)) > 1:
        raise ValueError(
            f"family tables computed over different populations, or by different rules ({sorted(set(found))}): "
            "compute the families once, over the whole candidate population, before partitioning or subsetting it"
        )
    stamp = found[0]
    population = _parts(stamp)[1]
    if expected is not None:
        if not isinstance(expected, str):
            raise TypeError(f"expected is a fingerprint (str), got {type(expected).__name__}")
        if expected not in (stamp, population):
            raise ValueError(f"family tables of fingerprint {stamp!r}, where {expected!r} was expected")
    if library is not None:
        if population_fingerprint(library) != population:
            raise ValueError(
                f"family tables of population {population!r} are not this library's "
                f"({population_fingerprint(library)!r}): computed over another candidate population, or a subset of this one"
            )
        # Its rows are the library's peptides, each once: a subset's
        # families stamped with the library's population (stamp_families
        # takes any name) passed before (the second Claude review of §2's
        # fourth round, boundaries F5).
        held = np.sort(_canonical(library.peptides.column("peptide_id"), "peptide_id").to_numpy())
        for table in tables:
            ids = np.sort(_canonical(table.column("peptide_id"), "peptide_id").to_numpy())
            if not np.array_equal(ids, held):
                raise ValueError(
                    f"a family table holds {ids.size} peptides where the library holds {held.size}, or other ones: "
                    "compute the families over the whole library and use the table whole"
                )
    held = _FINGERPRINTED.fullmatch(population)
    for table in tables if held is not None else ():
        if _ids_digest(table.column("peptide_id")) != held.group(1):
            # A population's families hold its peptides, each once: a
            # subset's stamped with the population passed with expected=
            # (the third Claude review of §2, boundaries F7).
            raise ValueError(
                "a family table's peptides are not those of the population its fingerprint names: a subset's "
                "families, or another population's, stamped with it; compute the families over the whole library"
            )
    return stamp


def peptide_families(library: Library, *, vocab: ModVocab = UNIMOD) -> pa.Table:
    """``PEPTIDE_FAMILY_TABLE``: every peptide's identity and localization
    family, whether it is a deletion and how many explanations its family
    joins (module docstring), in the peptide table's order. Its schema
    metadata records its fingerprint (:data:`FAMILY_POPULATION_KEY`,
    :func:`stamp_families`): the population it was computed over and its
    own rows. Compute the families of a search once, over its whole
    candidate population, check them (:func:`check_family_population`)
    and join them to its queries by ``peptide_id``; never compute them
    again over a subset or a partition. A search space made by older code
    (its layout, or the revision of a mode it was made in) is refused, as
    every reader of a search space refuses one (decision 124; warned about
    from the Claude review of decisions 113–116, boundaries F3): its routes
    and decoys are not what these families assume."""
    from constellation.massspec.library.search_space import check_search_space_layout

    check_search_space_layout(library)
    identity, localization, is_deletion, counts = _family_rows(library, vocab)
    table = pa.table(
        {
            "peptide_id": library.peptides.column("peptide_id").combine_chunks(),
            "is_deletion": pa.array(np.asarray(is_deletion, dtype=bool), pa.bool_()),
            "identity_family": content_ids(identity),
            "localization_family": content_ids(localization),
            "family_explanations": pa.array(np.asarray(counts, dtype=np.int32), pa.int32()),
        },
        schema=PEPTIDE_FAMILY_TABLE,
    )
    table = stamp_families(table, population_fingerprint(library))
    # The space's provenance, so that competition can refuse families of a
    # stale space without the space (decision 124); null for a library that is no
    # search space.
    import json

    from constellation.massspec.library.search_space import SEARCH_SPACE_PROVENANCE_KEY, search_space_provenance

    record = json.dumps(search_space_provenance(library), sort_keys=True).encode()
    return table.replace_schema_metadata({**(table.schema.metadata or {}), SEARCH_SPACE_PROVENANCE_KEY: record})
