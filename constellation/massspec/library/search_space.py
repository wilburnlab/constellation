"""A search space: FASTA files → every precursor to look for, with how
each one was made.

The generative chain is protein → span → peptidoform → precursor (→
fragment, which the sweep compiles from the precursor). Each stage is kept
as its own table of a :class:`~constellation.massspec.library.Library`,
keyed to the stage before, so nothing is collapsed on the way:

- proteins (``PROTEIN_TABLE``), target and decoy;
- spans (``PEPTIDE_SPAN_TABLE``): where in which protein a sequence was
  cut, how each end was made, missed cleavages, flanks;
- span → peptidoform edges (``SPAN_PEPTIDE_EDGE``): a peptidoform is made
  only from the spans whose context licenses its modifications (a Protein
  N-term acetyl only from a span at the protein's N-terminus);
- peptidoforms (``PEPTIDE_TABLE``) with each modification and why it is
  there (``PEPTIDE_MODIFICATION_TABLE``: fixed, variable or label, and the
  rule);
- precursors (``PRECURSOR_TABLE``): each peptidoform at each charge whose
  m/z is in range.

Asked for (:class:`Deletions`, off by default), the search space also
holds every single-residue deletion of its spans as a hypothesis beside
the targets (``docs/plans/ladder-evidence.md`` §2): one per run of one
residue, enumerated with the same rules under its parent span's
protein-terminal context, recorded in ``PEPTIDE_DELETION_TABLE``
(parent span, position, run length, residue, and any residue loss it was
made through), and given decoys of its own by the same decoy sets. A
deletion that is a target's molecule is no row of its own: its rows are
recorded on that target as routes to it (a label that changes no atom of
the chain as its modifications leave it is no edit; I and L are two
residues, so an I/L twin of a target is a peptide of its own), and the
same holds in each decoy set's namespace. A route that cannot be written
is counted (``routes_unrecorded``). Its family keys are
``massspec.library.families.peptide_families``.

A molecule appears once, under its content-derived id
(``massspec.library.ids``), with an edge to every path that makes it: the
only de-duplication is by identity. It is written as the molecule it is,
target and decoy alike: a residue loss (UNIMOD:765, 766, 313, 822, 1287)
is recorded on the edge or deletion row of the route that takes it, never
in the spelling (``PEPTIDEK``, not ``[UNIMOD:765]-MPEPTIDEK``; decision
126), save a labelled UNIMOD:822 that makes another molecule. Fragments are not stored; the sweep
makes them from the precursors (``massspec.sweep.compile_queries``), so
one search space serves any fragmentation settings.

Modifications are given as rules (:class:`ModRule`), parsed from
``MOD[@SITE,...][:max=N]``. A rule's sites are residues, ``N-term`` /
``C-term`` (any peptide's ends) or ``Protein N-term`` / ``Protein C-term``
(a peptide's ends where they are its protein's); with no sites, the ones
UNIMOD shows for the modification (or, for one UNIMOD shows nowhere, such
as SILAC K, the ones it lists hidden); ``@*`` is every placement UNIMOD
lists. A rule places a modification only where UNIMOD lists it, so one rule
set applies across every peptide (pyro-Glu at an N-terminal Q and nowhere
else). Isotope labels (``<13C><15N>``) are a modification axis too: given
per FASTA or per protein, they make the labelled peptidoforms of that
protein's spans, beside or instead of the light ones.

Budgets: the number of peptidoforms is counted before any is built, and
the number of precursors before any table is, and either over its budget
raises with the counts rather than truncating.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.chem.elements import PROTON_MASS
from constellation.core.chem.modifications import UNIMOD, Modification, ModVocab
from constellation.core.io.fasta import iter_fasta, parse_header
from constellation.core.sequence.alphabets import AA
from constellation.core.sequence.proforma import (
    ModRef,
    Peptidoform,
    TaggedMod,
    format_proforma,
    normalize_isotopes,
    parse_proforma,
)
from constellation.core.sequence.protein import (
    C_TERM,
    N_TERM,
    PROTEIN_C_TERM,
    PROTEIN_N_TERM,
    RESIDUE_LOSSES,
    CleavageSpecificity,
    ImpossibleCompositionError,
    SiteContext,
    cleave,
    count_modforms,
    enumerate_modforms,
    peptide_mass,
    peptide_masses,
    _is_label_mod,
    _tagged,
    refuse_impossible_composition,
    warn_experimental,
)
from constellation.core.stages import file_sha256
from constellation.massspec.library.decoys import DecoySet, peptide_decoys, reverse_protein
from constellation.massspec.library.library import Library
from constellation.massspec.library.schemas import LIBRARY_FRAGMENT_TABLE, PEPTIDE_DELETION_TABLE

__all__ = [
    "DEFAULT_MAX_MZ",
    "DEFAULT_MIN_MZ",
    "EXPERIMENTAL_METADATA_KEY",
    "Deletions",
    "Digestion",
    "ModRule",
    "MODE_REVISIONS",
    "SEARCH_SPACE_LAYOUT",
    "SEARCH_SPACE_METADATA_KEY",
    "SEARCH_SPACE_PROVENANCE_KEY",
    "SearchSpaceBudgetError",
    "SearchSpaceSettings",
    "StaleSearchSpaceError",
    "build_search_space",
    "check_rule",
    "check_rule_combinations",
    "check_search_space",
    "check_search_space_layout",
    "check_table_provenance",
    "count_search_space",
    "deletions_of",
    "experimental_record",
    "normalize_isotopes",
    "parse_label",
    "parse_protein_terminus",
    "rules_from_mapping",
    "search_space_provenance",
    "search_space_revisions",
    "search_space_staleness",
]

#: The library metadata key under which a search space records how it was made.
SEARCH_SPACE_METADATA_KEY = "x.constellation.search_space"

#: Bumped when what a search space holds changes for the same FASTA files
#: and settings, so that one built by older code is not taken for finished
#: (``--resume``) by newer code (the ``PREDICTION_LAYOUT`` convention). With
#: the modification vocabulary's digest and the id scheme, it is what the
#: resume key holds besides the inputs and settings (:func:`search_space_key`).
#: Until 2026-11-10 the key held ``__version__``, which an editable install
#: never rewrites (it read ``0.0.1a2.dev123`` from 2026-05-28, before this
#: module existed), so a search space made before any fix passed as current,
#: and so did a prediction keyed on it.
#:
#: 1 (2026-11-10): first keyed so. Peptide-level decoys on decoy proteins; a
#: variable modification replacing a fixed one on its site; a ``:max=``
#: limit per rule; reverse-c-fixed keeping a cyclized first residue in place;
#: protein-level decoys counted as decoys.
#:
#: 2 (2026-11-11, review of 2026-11-10, B8-B11): the layout is written into
#: the library's metadata too (``x.constellation.search_space["layout"]``),
#: so that a reader can tell a search space older code made
#: (:func:`check_search_space_layout`); reverse-c-fixed keeps residue 0 in
#: place under any residue-specific N-terminal modification, not only the
#: three side-chain cyclizations (UNIMOD:385, ammonia loss on C, among
#: them), which changes those decoys and their ids; a placement two rules
#: reach has a provenance row for each rule, not for whichever came first;
#: and the key covers the protease and element tables.
#:
#: 3 (2026-12-28, the PI: I and L are two residues everywhere, decision
#: 117): a decoy whose sequence is a target's I/L twin is made (it was
#: dropped as a collision), I/L-twin targets get decoys of their own (they
#: shared one order), and a reversed protein's deletion that is a span's I/L
#: twin is made. Every space with decoys may change, so this is the layout's
#: and not one mode's.
#:
#: 4 (2026-12-28, the PI, decision 123): a peptide-level set settles each
#: I/L class of target sequences with one order (twin targets get twin
#: decoys; shuffles seeded by the class), and a decoy that is its own
#: target's I/L twin is a collision. Every space with peptide-level decoys
#: whose targets hold an I may change.
SEARCH_SPACE_LAYOUT = 4

#: Revisions of what a search space made in one mode holds, beside
#: :data:`SEARCH_SPACE_LAYOUT`: bumped when only spaces made in that mode
#: change for the same FASTA files and settings, so that those are rebuilt
#: on ``--resume`` (and warned about when read) while every other space
#: keeps its key and its bytes. Recorded in the key and in the metadata
#: only for a space made in the mode (:func:`search_space_revisions`).
#: Until 2026-12-25 there were none, so a space made by older code in
#: these modes passed ``--resume`` and kept the defects their fixes removed
#: (Codex's second review of §2, H4).
#:
#: ``deletions`` 1 (2026-12-25, Codex's reviews of §2): decoys of
#: deletions on decoy proteins, ``PEPTIDE_DELETION_TABLE`` v2, deletions
#: compared with the targets as molecules (a label a modification leaves
#: no atom of is no edit).
#:
#: ``reverse_protein`` 1 (2026-12-25, Codex's review of §2, H2): a target's
#: form that a reversed protein also makes is not the decoy protein's.
#:
#: ``residue_chemistry`` 1 (2026-12-26, the fourth Claude review of §2): a
#: residue a residue loss removes takes its modifications with it
#: (``core.sequence.protein.RESIDUE_LOSSES``; boundaries F5); a heavy atom a
#: modification removes is priced once under a global label (UNIMOD:1419
#: under ``<15N>``, 0.997 Da; F2 / science F1); a removal from a residue an
#: isotope label made heavy takes heavy atoms (science F2); a ``Label:``
#: combination takes light atoms (science F3). Recorded for a space whose
#: rules hold a residue loss, a heavy atom's loss under a label, or an
#: isotope label beside a rule that takes atoms (:func:`_chemistry_revised`).
#:
#: ``residue_chemistry`` 2 (2026-12-26, the fifth Claude review of §2): an
#: isotope label's heavy atoms that a modification removes by name
#: (UNIMOD:1419's ¹⁵N) are taken from the label, not priced heavy twice
#: (science F1); a ``Label:`` combination makes heavy what its title names
#: (science F2); a combined residue loss (UNIMOD:766, 822) under a global
#: label prices the residue's atoms heavy and the atoms it adds light
#: (boundaries F4); no form loses every residue (science F3); a Met-loss is
#: not placed where initiator-Met excision already makes the molecule
#: (science F7). Recorded only for a space whose rules can meet one of
#: these, or one of revision 1's, on a site and an element
#: (:func:`_chemistry_revised`): a space whose bytes are what older code
#: wrote keeps its key (boundaries F3).
#:
#: ``residue_chemistry`` 3 (2026-12-26, the sixth Claude review of §2): a
#: residue loss is placed only where ``min_length`` residues are left (for
#: a deletion, its parent's minimum less one); a fixed C-terminal loss an
#: N-terminal one displaces leaves its residue's modifications; a Met-loss
#: is not placed where another route of the build makes its molecule, and
#: is where a fixed N-terminal modification makes that route's another;
#: UNIMOD:822 keeps its glycine's nitrogen under ``<15N>``. Recorded for
#: every space with a residue loss.
#:
#: ``residue_chemistry`` 4 (2026-12-27, the tenth Claude review of §2): one
#: molecule, one peptidoform, whatever route and residue loss make it, with
#: the edge of every span that makes it (``SPAN_PEPTIDE_EDGE.n_loss`` /
#: ``c_loss``); a fixed residue loss that ``min_length`` forbids makes no
#: form; a deletion's residue loss leaves its own minimum; residues a loss
#: removes license no neutral loss. Recorded for every space with a residue
#: loss.
#:
#: ``residue_chemistry`` 5 (2026-12-29, Codex's review of §2 at 21b0705,
#: decision 125): one molecule key for the enumeration, the routes and the
#: decoys, each terminus's loss judged on its own (a labelled UNIMOD:822
#: no longer keeps an N-terminal Met-loss written, H4); a peptide-level
#: decoy is made of its target's molecule and written plainly, at the
#: molecule's place on its decoy protein (M1, H2, H5: a Met-loss form's
#: decoy permuted the methionine too). Recorded for every space with a
#: residue loss.
#:
#: ``labels`` 1 (2026-12-26, the fifth Claude review of §2, F5): a space
#: with an isotope label records ``x.massspec.search_space.experimental``
#: (:data:`EXPERIMENTAL_METADATA_KEY`), so one made before is rebuilt.
#:
#: ``labels`` 2 (2026-12-27, the tenth Claude review of §2): a light entry
#: beside a label is not in the experimental record (since the ninth; until
#: now such a space kept the key of one that recorded it, boundaries F5),
#: and UNIMOD:923 is chemistry, not a label (science F6).
#:
#: ``labels`` 3 (2026-12-27, the merge of §2 with PR B): core refuses a
#: depleted global label (``<12C>``) and two global labels of one element
#: (``<13C><13C>``, ``<D><2H>``; §1.3's eighth Claude review, interim until
#: the reweighting follow-up), so a labelled space made before is rebuilt,
#: and refused if it was labelled so.
#:
#: ``labels`` 4 (2026-12-29, Codex's review of §2 at 21b0705, H3 and H2,
#: decision 125; 3 on §2 alone, 4 here after PR B's 3): a form whose label has no atom of its element left is
#: its unlabelled molecule's row (``<34S>PEPTIDEK`` is ``PEPTIDEK``,
#: spelled without the label where any route writes it so), and a decoy
#: is compared with the targets the same way.
#:
#: ``deletions`` 2 (2026-12-28, the PI: degeneracy is molecular identity):
#: a deletion that is a target's molecule is recorded as a route of that
#: target (its ``PEPTIDE_DELETION_TABLE`` rows on the target's peptide), and
#: one that is only a target's I/L twin is a peptide of its own; until now
#: both were dropped (ladder-evidence §2, decisions 113 and 114).
#:
#: ``deletions`` 3 (2026-12-28, the Claude review of decisions 113–116,
#: boundaries F1 and science F4): the same rule in a decoy set's own
#: namespace (a reversed protein's deletion that is its set's decoy span's
#: molecule is recorded as that decoy's route, not dropped), and
#: ``deletions_equal_to_target`` counts only deletions with a route
#: recorded (science F2b).
#:
#: ``residue_chemistry`` 6 (2026-12-29, the Claude review of decision 125,
#: H-1, M-1 and L-1; decision 126): every row is written as its molecule,
#: a target's too (``[UNIMOD:1]-SEPTIDEK``, not ``[UNIMOD:766]-MSEPTIDEK``),
#: its residue losses on the edges of the routes that take them, so a
#: predictor and the families treat a target and its decoy alike. Recorded
#: for every space with a residue loss.
#:
#: ``reverse_protein`` 2 (2026-12-29, decision 126, M-2): reverse-protein
#: decoys are refused beside initiator-Met excision and residue-loss rules,
#: as beside declared termini; a space made so is rebuilt (and refused).
MODE_REVISIONS: Mapping[str, int] = {"deletions": 3, "reverse_protein": 2, "residue_chemistry": 6, "labels": 4}

#: Met-loss (UNIMOD:765): the initiator Met taken off, which
#: initiator-Met excision also does (the fifth Claude review of §2, science F7).
_MET_LOSS = "UNIMOD:765"

#: The library metadata key under which a labelled search space says what
#: of it is experimental (PI, 2026-12-26: no SILAC test data yet).
EXPERIMENTAL_METADATA_KEY = "x.massspec.search_space.experimental"


def search_space_revisions(settings: SearchSpaceSettings | Mapping[str, Any]) -> dict[str, int]:
    """The :data:`MODE_REVISIONS` of the modes a search space made with
    ``settings`` (the dataclass, or its :meth:`~SearchSpaceSettings.as_dict`
    as a space's metadata records it) is made in; empty for none."""
    if isinstance(settings, SearchSpaceSettings):
        settings = settings.as_dict()
    out: dict[str, int] = {}
    if settings.get("deletions") is not None:
        out["deletions"] = MODE_REVISIONS["deletions"]
    if any(isinstance(d, Mapping) and d.get("method") == "reverse-protein" for d in settings.get("decoys") or ()):
        out["reverse_protein"] = MODE_REVISIONS["reverse_protein"]
    if _chemistry_revised(settings):
        out["residue_chemistry"] = MODE_REVISIONS["residue_chemistry"]
    if _labelled(settings):
        out["labels"] = MODE_REVISIONS["labels"]
    return out


def _is_label(mod: Modification) -> bool:
    """An isotope label's rule: a substitution or a ``Label:`` combination
    (the residue's one isotope slot, PI; the fifth Claude review of §2,
    boundaries F1)."""
    return bool(mod.heavy_atoms) and _is_label_mod(mod)


def _rule_mods(settings: Mapping[str, Any], vocab: ModVocab) -> list[tuple[Modification, tuple[str, ...], str]]:
    """Each recorded rule's modification, sites and kind (rules naming no
    modification of ``vocab`` left out)."""
    out = []
    for r in settings.get("rules") or ():
        key = r.get("modification") if isinstance(r, Mapping) else None
        if isinstance(key, str) and key in vocab:
            sites = tuple(x for x in (r.get("sites") or ()) if isinstance(x, str))
            out.append((vocab[key], sites, str(r.get("kind"))))
    return out


def _labelled(settings: Mapping[str, Any], vocab: ModVocab = UNIMOD) -> bool:
    """Whether a space made with ``settings`` (as recorded) has an isotope
    label: a whole-protein label with an isotope, or a label's rule. A
    light-only ``--label`` (``X=light``) labels nothing: until the sixth
    Claude review of §2 it revised the space and marked it experimental
    (boundaries F4)."""
    return any(len(entry) > 1 and entry[1] for entry in settings.get("labels") or ()) or any(
        _is_label(m) for m, _s, _k in _rule_mods(settings, vocab)
    )


def experimental_record(settings: SearchSpaceSettings, vocab: ModVocab = UNIMOD) -> dict[str, Any] | None:
    """What of a space made with ``settings`` is experimental, as its
    metadata records it under :data:`EXPERIMENTAL_METADATA_KEY`, or None:
    its isotope labels, whole-protein (``labels``) and by rule (``rules``),
    since no SILAC or labelled data has tested them (PI, 2026-12-26; the
    fifth Claude review of §2, F5)."""
    rules = sorted({r.name or r.modification for r in settings.rules
                    if r.modification in vocab and _is_label(vocab[r.modification])})  # fmt: skip
    labels = [f"{target}={','.join(isotopes)}" for target, isotopes in settings.labels if isotopes]
    if not (rules or labels):
        return None
    return {
        "what": "isotope labels",
        "labels": labels,
        "rules": rules,
        "reason": "no SILAC or labelled data has tested the masses, heavy-atom counts, envelopes or "
        "fragments of labelled forms; treat them as experimental",
    }


def _element(isotope: str) -> str:
    return isotope.lstrip("0123456789")


def _label_elements(mod: Modification) -> set[str]:
    """The elements a label's rule makes heavy, on either reading of a
    combination (its title's, or its whole formula's)."""
    from constellation.core.sequence.protein import _label_part

    return {_element(i) for i in mod.heavy_atoms} | set(_label_part(mod) or ())


def _taken_elements(mod: Modification) -> set[str]:
    """The elements a modification removes atoms of: its composition's, and
    a heavy atom it removes by name (UNIMOD:1419's ¹⁵N)."""
    out = {e for e, c in mod.delta_composition.atoms.items() if int(c) < 0}
    return out | {_element(i) for i, c in mod.heavy_atoms.items() if int(c) < 0}


def _residues_of(mod: Modification, sites: Sequence[str]) -> set[str]:
    """The residues a rule's modification sits on or beside: its residue
    sites, the residue a residue loss removes, and a terminal rule's
    terminal residues."""
    from constellation.core.sequence.protein import RESIDUE_LOSS_RESIDUE

    if mod.id in RESIDUE_LOSSES:
        return {RESIDUE_LOSS_RESIDUE[mod.id]}
    out = {x for x in sites if x in _CANONICAL}
    for site in sites:
        if site in _TERMINAL_SITES:
            out.update(_terminal_residues(mod, site))
    return out


def _chemistry_revised(settings: Mapping[str, Any], vocab: ModVocab = UNIMOD) -> bool:
    """Whether a space made with ``settings`` (as recorded) is one the
    fourth or fifth Claude review of §2 changed the bytes of: rules that can
    meet on a site and an element (the fifth review's boundaries F3: until
    then any isotope label beside any rule that takes atoms, and any residue
    loss, was revised, so the commonest SILAC space, K8 R10 with
    deamidation, was rebuilt with the same bytes and warned about when
    read). Each clause is one change:

    - a residue loss beside a rule placed on the residue it removes (the
      loss takes it; fourth review, boundaries F5);
    - an isotope label's rule beside a rule taking atoms of an element it
      makes heavy, on a residue both reach (fourth review, science F2 and
      F3; fifth review, science F1 and F2);
    - a heavy atom's loss under a whole-protein label of its element
      (fourth review, F2);
    - a combined residue loss under a whole-protein label of an element
      it adds or keeps (fifth review, boundaries F4);
    - a residue loss where a peptide of one or two residues, or a
      deletion of one, can be made (no form loses every residue; fifth
      review, science F3);
    - a Met-loss beside initiator-Met excision (fifth review, science F7);
    - since revision 3 (the sixth review), any residue loss: placed only
      where ``min_length`` residues are left (boundaries I2), a displaced
      fixed C-terminal loss leaving its residue's modifications (science
      F2), a Met-loss not placed where another route makes its molecule
      and placed where a fixed N-terminal modification makes that one
      another (boundaries F3, science F3 and F6), UNIMOD:822 keeping its
      glycine's nitrogen (science F1). This takes in every earlier clause
      of a residue loss.
    """
    rules = _rule_mods(settings, vocab)
    labels = [i for entry in settings.get("labels") or () for i in (entry[1] if len(entry) > 1 else ())]
    label_elements = {_element(i) for i in labels}
    for mod, _sites, _kind in rules:
        if mod.id in RESIDUE_LOSSES:
            # Every revision-1 and -2 clause of a residue loss (a rule on the
            # residue it removes, a label of an element it adds or keeps, a
            # peptide of one or two residues, a Met-loss beside excision) is
            # inside this one since revision 3: its forms are placed only
            # where min_length residues are left, a fixed C-terminal one an
            # N-terminal one displaces leaves its residue's modifications,
            # and a Met-loss is not placed where any route makes its
            # molecule (the sixth Claude review of §2).
            return True
        if label_elements & {_element(i) for i, c in mod.heavy_atoms.items() if int(c) < 0}:
            return True
    for label, label_sites, _k in rules:
        if not _is_label(label):
            continue
        made = _label_elements(label)
        on = _residues_of(label, label_sites)
        for taker, taker_sites, _k2 in rules:
            if taker is label or not (made & _taken_elements(taker)):
                continue
            # A combination holds its residue's chemical slot, so a rule
            # taking atoms meets it only from the residue's terminus: on the
            # residue itself the two are alternatives, never one form.
            reach = _residues_of(taker, taker_sites)
            if not label.is_isotopic_substitution and taker.id not in RESIDUE_LOSSES:
                reach = _residues_of(taker, tuple(x for x in taker_sites if x in _TERMINAL_SITES))
            if on & reach:
                return True
    return False


#: What each residue loss leaves at its terminus, written plainly: the
#: chemistry it adds beside the residue it removes (UNIMOD:766 is the
#: methionine's loss and an N-terminal acetyl; 822 the glycine's and an
#: amide), None where it adds none.
_LOSS_LEAVES: dict[str, str | None] = {
    "UNIMOD:765": None, "UNIMOD:766": "UNIMOD:1", "UNIMOD:313": None, "UNIMOD:1287": None, "UNIMOD:822": "UNIMOD:2",
}  # fmt: skip


def _term_loss(mods) -> str | None:
    for tm in mods:
        if tm.mod is not None and tm.group_id is None and tm.mod.cv == "UNIMOD":
            key = f"UNIMOD:{tm.mod.accession}"
            if key in _LOSS_LEAVES:
                return key
    return None


def _effective_losses(form: Peptidoform) -> tuple[str | None, str | None]:
    """The residue losses at each terminus of ``form`` that leave a molecule
    its plain spelling names, judged per terminus. UNIMOD:822's amide keeps
    the glycine's nitrogen and hydrogen (decision 92), which a label may make
    heavy, while an Amidated C-terminus adds them light: under such a label
    the C-terminal loss stays as written (whether this label does is
    measured, so that under 13C alone the two are one molecule, decision
    104). The N-terminus is judged apart (Codex's review of §2 at 21b0705,
    H4: until then that C-terminal exception undid an independent
    N-terminal Met-loss, so ``<15N>[UNIMOD:765]-MPEPTIDEG-[UNIMOD:822]``
    and ``<15N>PEPTIDEG-[UNIMOD:822]``, one molecule, were two rows)."""
    n_loss, c_loss = _term_loss(form.n_term_mods), _term_loss(form.c_term_mods)
    if c_loss == "UNIMOD:822" and form.global_isotopes and _amide_differs(tuple(sorted(form.global_isotopes))):
        c_loss = None
    return n_loss, c_loss


@functools.lru_cache(maxsize=None)
def _amide_differs(isotopes: tuple[str, ...]) -> bool:
    """Whether under these global labels a glycine lost as UNIMOD:822 and an
    Amidated C-terminus weigh differently (15N: by 0.997 Da)."""
    label = "".join(f"<{i}>" for i in isotopes)
    lost = peptide_mass(parse_proforma(f"{label}AG-[UNIMOD:822]"))
    amidated = peptide_mass(parse_proforma(f"{label}A-[UNIMOD:2]"))
    return abs(lost - amidated) > 1e-6


def _residue_loss_molecule(form: Peptidoform) -> Peptidoform | None:
    """The molecule a form with a residue loss at a terminus
    (:data:`~constellation.core.sequence.protein.RESIDUE_LOSSES`, as
    :func:`enumerate_modforms` places them) is, spelled without it: its
    sequence less the residue, with what stays on the rest and what the
    loss adds (:data:`_LOSS_LEAVES`); None for a form with none, or one
    that would leave no residue. Each terminus by its own rule
    (:func:`_effective_losses`): a labelled UNIMOD:822 stays written while
    an N-terminal loss beside it is made plain."""
    n_loss, c_loss = _effective_losses(form)
    if n_loss is None and c_loss is None:
        return None
    sequence, mods = form.sequence, dict(form.residue_mods)
    n_term, c_term = form.n_term_mods, form.c_term_mods
    if c_loss is not None:
        mods.pop(len(sequence) - 1, None)
        sequence = sequence[:-1]
        c_term = (_tagged(_LOSS_LEAVES[c_loss]),) if _LOSS_LEAVES[c_loss] else ()
    if n_loss is not None:
        mods = {i - 1: t for i, t in mods.items() if i > 0}
        sequence = sequence[1:]
        n_term = (_tagged(_LOSS_LEAVES[n_loss]),) if _LOSS_LEAVES[n_loss] else ()
    if not sequence:
        return None
    return replace(form, sequence=sequence, residue_mods=mods, n_term_mods=n_term, c_term_mods=c_term)


def _placed_on_molecule(form: Peptidoform, molecule: Peptidoform | None, placed) -> Iterator[tuple]:
    """Each modification :func:`enumerate_modforms` placed on ``form``, as
    ``(position, terminus, modification, (origin, placement))`` on the
    molecule it is (``molecule``, :func:`_residue_loss_molecule`; None for a
    form with no residue loss): a residue's at its place on the molecule,
    and a residue loss's as what it leaves at its terminus
    (:data:`_LOSS_LEAVES`; nothing for one that leaves none), placed by the
    loss's rule (ladder-evidence §2 decision 126)."""
    nt = ct = 0
    lost: dict[str, str | None] = {"N": None, "C": None}
    if molecule is not None:
        n_loss, c_loss = _effective_losses(form)
        nt, ct = int(n_loss is not None), int(c_loss is not None)
        lost = {"N": n_loss, "C": c_loss}
    n_res = len(form.sequence)
    for pm in placed:
        if isinstance(pm.slot, int):
            if nt <= pm.slot < n_res - ct:
                yield pm.slot - nt, None, pm.key, (pm.origin, pm)
            continue
        terminus = "N" if pm.slot == N_TERM else "C"
        if lost[terminus] == pm.key:
            if _LOSS_LEAVES[pm.key] is not None:
                yield None, terminus, _LOSS_LEAVES[pm.key], (pm.origin, pm)
        else:
            yield None, terminus, pm.key, (pm.origin, pm)


class _MoleculeKeys:
    """The one key of a physical molecule, used wherever the build asks
    whether two forms are one molecule: enumeration (one row per molecule),
    the route a form takes to its row, and decoy settlement (a decoy that is
    a made molecule is dropped). A molecule is a form with its residue
    losses written plainly (:func:`_residue_loss_molecule`, per terminus)
    and with every global label dropped that has no atom of its element
    left on the chain as its modifications leave it
    (``families.observable_keys``): ``<34S>[UNIMOD:765]-MFEDQAK`` is
    ``FEDQAK``, and ``<34S>PEPTIDEK`` is ``PEPTIDEK``. Until Codex's review
    of §2 at 21b0705 (H2, H3) the enumeration keyed molecules without the
    label's effect, so ``<34S>PEPTIDEK`` and ``PEPTIDEK`` were two rows, and
    the decoys compared their own way, so a decoy could be a target. A
    label's effect is computed once per labelled molecule key."""

    def __init__(self, vocab: ModVocab) -> None:
        self.vocab = vocab
        self._labelled: dict[str, str] = {}

    def __call__(self, molecule: Peptidoform, spelled: str | None = None) -> str:
        """The key of ``molecule`` (a form as :func:`_residue_loss_molecule` gives
        it, or one with no residue loss); ``spelled`` is its canonical key where already made."""
        from constellation.massspec.library.ids import canonical_peptide_key

        key = spelled if spelled is not None else canonical_peptide_key(format_proforma(molecule), vocab=self.vocab)
        if not molecule.global_isotopes:
            return key
        hit = self._labelled.get(key)
        if hit is None:
            from constellation.massspec.library.families import observable_keys

            hit = self._labelled[key] = observable_keys([key], [molecule], vocab=self.vocab)[0]
        return hit


def search_space_key(fasta: Sequence[Path | str], settings: SearchSpaceSettings) -> str:
    """The stage key of a search space built from ``fasta`` with
    ``settings``: the inputs' SHA-256, the settings, :data:`SEARCH_SPACE_LAYOUT`,
    the SHA-256 of the packaged data it was made with (the UNIMOD
    vocabulary the modifications were read from, the protease rules the
    proteins were cut by, and the element masses every m/z comes from), and
    the content-id scheme. Until 2026-11-11 the protease and element tables
    were not in it, so a search space made under other cleavage rules or
    masses passed ``--resume`` as current (review of 2026-11-10, B9).

    A label bound to a file by its name or path (``--label human.fasta=13C``)
    labels what that file holds, so which labels each input's name binds is
    in the key too: two byte-identical files of different names had one
    key, and ``--resume`` took one's space for the other's (Codex's review
    of §2, L1). It is in the key of every space with a label, even where
    no name binds one: kept only where one did, a space main made from a
    file whose name a label bound (whose key never held the binding) had
    the key a byte-identical file of another name has now, and resumed as
    it, labelled where a fresh build is not (Codex's third review of §2,
    H7). A space with no label keeps its key."""
    from constellation.core.stages import stage_key
    from constellation.massspec.library.ids import ID_SCHEME

    extra: dict[str, Any] = {}
    if settings.labels:
        extra["file_labels"] = [
            sorted({t for t, _iso in settings.labels if t in (str(f), Path(f).name)}) for f in fasta
        ]
    revisions = search_space_revisions(settings)
    if revisions:
        extra["revisions"] = revisions
    # A budget refuses a build or changes nothing of it, so it is not in the
    # key: a space made under one is the space made under none (decision
    # 115).
    keyed = {k: v for k, v in settings.as_dict().items() if k not in ("max_peptidoforms", "max_precursors")}
    return stage_key(
        settings=keyed,
        inputs=[file_sha256(Path(f)) for f in fasta],
        layout=SEARCH_SPACE_LAYOUT,
        unimod=_vocabulary_digest(),
        proteases=_data_digest("proteases.json"),
        elements=_data_digest("elements.json"),
        id_scheme=ID_SCHEME,
        **extra,
    )


def _data_digest(name: str) -> str:
    """The SHA-256 of a file packaged in ``constellation.data``: such files
    carry no release of their own, so their bytes are their identity."""
    import hashlib
    from importlib import resources

    return hashlib.sha256(resources.files("constellation.data").joinpath(name).read_bytes()).hexdigest()


def _vocabulary_digest() -> str:
    """The SHA-256 of the packaged UNIMOD vocabulary (``unimod.json``)."""
    return _data_digest("unimod.json")


class StaleSearchSpaceError(ValueError):
    """A search space made by older code: refused wherever it is used (PI,
    2026-12-28, ladder-evidence §2 decision 124). Rebuild it."""


#: Metadata key under which a table derived from a search space (its
#: families, its targets) records the space's provenance
#: (:func:`search_space_provenance`), so that a later process can tell a
#: stale space's tables without the space (PI, 2026-12-28; ladder-evidence
#: §2 decision 124). JSON; ``null`` for a library that is no search space.
SEARCH_SPACE_PROVENANCE_KEY = "x.massspec.search_space.provenance"


def search_space_provenance(library: Library | Mapping[str, Any]) -> dict[str, Any] | None:
    """What decides whether ``library``, a search space, is current: its
    layout, the mode revisions it holds, and the modes it was made in
    (from its settings). None for a library that is no search space (a
    jar's prediction, a ``.dlib``). ``library`` may be a library's metadata
    as its ``manifest.json`` holds it, for readers that stream a library's
    files without loading it."""
    metadata = library if isinstance(library, Mapping) else getattr(library, "metadata", {})
    record = metadata.get(SEARCH_SPACE_METADATA_KEY)
    if not isinstance(record, Mapping):
        return None
    settings = record.get("settings")
    wanted = search_space_revisions(settings) if isinstance(settings, Mapping) else {}
    held = record.get("revisions") if isinstance(record.get("revisions"), Mapping) else {}
    return {"layout": record.get("layout"), "revisions": dict(held), "modes": sorted(wanted)}


def search_space_staleness(provenance: Mapping[str, Any] | None) -> str | None:
    """Why a search space of this provenance (:func:`search_space_provenance`)
    is not what this code builds, or None where it is current or is no
    search space: it records no layout or an older one than
    :data:`SEARCH_SPACE_LAYOUT`, or a mode it was made in records an older
    revision (:data:`MODE_REVISIONS`) or none."""
    if provenance is None:
        return None
    layout = provenance.get("layout")
    held = provenance.get("revisions") if isinstance(provenance.get("revisions"), Mapping) else {}
    modes = [m for m in provenance.get("modes") or () if m in MODE_REVISIONS]
    wanted = {m: MODE_REVISIONS[m] for m in modes}
    stale = sorted(m for m, r in wanted.items() if not (isinstance(held.get(m), int) and held[m] >= r))
    if isinstance(layout, int) and layout >= SEARCH_SPACE_LAYOUT and not stale:
        return None
    if stale:
        found = f"was made in {', '.join(stale)} mode by older code (revision {dict(held) or 'none'})"
    else:
        found = "records no layout" if layout is None else f"has layout {layout!r}"
    return (
        f"this search space {found}, and the current layout is {SEARCH_SPACE_LAYOUT} "
        f"(revisions {wanted or 'none'}): it was made by "
        "older code, and what it holds (decoys, their proteins, provenance) is not what this code "
        "builds; rebuild it (`massspec search-space` with its FASTA files and settings; `--resume` rebuilds "
        "a stale one in place)"
    )


def check_search_space_layout(library: Library | Mapping[str, Any], *, refuse: bool = True) -> None:
    """Refuse ``library`` where it is a search space (it carries
    :data:`SEARCH_SPACE_METADATA_KEY`) made by code older than this
    module's: one that records no layout, or an older one than
    :data:`SEARCH_SPACE_LAYOUT`, or a mode revision (:data:`MODE_REVISIONS`)
    older than this code's or none. What such a space holds is not what
    this code builds. A library that is no search space (a jar's
    prediction, an EncyclopeDIA ``.dlib``) passes.

    Every reader of a search space calls this (``load_library``,
    ``save_library``, ``subset_proteins``, ``subset_precursors``,
    ``with_content_ids``, ``peptide_families``, ``targets_from_library``,
    ``predict_onto``, ``predict-library``, ``LibraryFragments.from_directory``
    (given a library's manifest metadata), competition), and refuses
    (:class:`StaleSearchSpaceError`; PI, 2026-12-28, decision 124: "require
    fresh search spaces everywhere, its cleaner"). Until then each warned,
    and some were silent (the Claude review of decisions 117–120,
    boundaries F6). ``refuse=False`` warns instead, for tooling that only
    inspects a space (``load_library(..., allow_stale=True)``).
    ``massspec search-space --resume`` never reads the old space: its stage
    key holds the layout and revisions, so a stale space is rebuilt."""
    import warnings

    message = search_space_staleness(search_space_provenance(library))
    if message is None:
        return
    if refuse:
        raise StaleSearchSpaceError(message)
    warnings.warn(message, UserWarning, stacklevel=2)


def check_table_provenance(table, what: str) -> None:
    """Refuse a table derived from a stale search space (its families, its
    targets), by the provenance it records
    (:data:`SEARCH_SPACE_PROVENANCE_KEY`; decision 124), so that tables
    saved over a stale space are refused in a later process without the
    space. A table that records none (built by hand, or from no search
    space) is not judged; family tables made before the record are refused
    by their fingerprint's version."""
    import json

    metadata = getattr(getattr(table, "schema", None), "metadata", None) or {}
    raw = metadata.get(SEARCH_SPACE_PROVENANCE_KEY.encode())
    if raw is None:
        return
    try:
        record = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"the {what}' search-space provenance is not JSON: {raw[:80]!r}") from exc
    if record is not None and not isinstance(record, dict):
        raise ValueError(f"the {what}' search-space provenance is not a record: {record!r}")
    message = search_space_staleness(record)
    if message is not None:
        raise StaleSearchSpaceError(f"the {what} came from a stale search space: {message}; then make the {what} "
                                    "again from it")  # fmt: skip


#: Wide enough for the MS1 scan range of most methods; narrow it to the
#: isolation windows for a DIA run if the extra precursors are not wanted.
DEFAULT_MIN_MZ = 300.0
DEFAULT_MAX_MZ = 2000.0

_CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
_TERMINAL_SITES = frozenset({N_TERM, C_TERM, PROTEIN_N_TERM, PROTEIN_C_TERM})
#: The sites a rule may name: the residues a search space holds and the
#: terminal sentinels. A span with any other letter is skipped
#: (``spans_noncanonical_skipped``), so no other residue is ever placed on;
#: UNIMOD's one other site letter, ``U`` (selenocysteine, 8 modifications),
#: is dropped where a rule's sites are read from UNIMOD (no ``@``, or
#: ``@*``) and refused where a rule names it. One set for ``_site``,
#: ``_sites_of`` and ``ModRule``: until the second Claude review of §2's
#: fourth round ``ModRule`` refused the ``U`` the other two gave it, and
#: ``Oxidation@*``, ``Carbamidomethyl@*`` and ``Label:2H(4)`` stopped parsing
#: (boundaries F1).
_RULE_SITES = _CANONICAL | _TERMINAL_SITES
_SITE_SPELLINGS = {
    "n-term": N_TERM,
    "nterm": N_TERM,
    "c-term": C_TERM,
    "cterm": C_TERM,
    "protein n-term": PROTEIN_N_TERM,
    "protein-n-term": PROTEIN_N_TERM,
    "protein_n_term": PROTEIN_N_TERM,
    "protein c-term": PROTEIN_C_TERM,
    "protein-c-term": PROTEIN_C_TERM,
    "protein_c_term": PROTEIN_C_TERM,
}
_POSITION_SITE = {
    "Any N-term": N_TERM,
    "Protein N-term": PROTEIN_N_TERM,
    "Any C-term": C_TERM,
    "Protein C-term": PROTEIN_C_TERM,
}


class SearchSpaceBudgetError(ValueError):
    """A search space would be larger than its budget."""


# ──────────────────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Digestion:
    """How proteins are cut (``core.sequence.protein.cleave``)."""

    protease: str = "Trypsin"
    missed_cleavages: int = 2
    specificity: CleavageSpecificity = "specific"
    min_length: int = 6
    max_length: int | None = 30
    excise_initiator_met: bool = True


@dataclass(frozen=True, slots=True)
class Deletions:
    """Single-residue deletions of every span as a stage of their own
    (``docs/plans/ladder-evidence.md`` §2): a span of at least
    ``min_parent_length`` residues gives one deletion per maximal run of
    one residue (``PPP`` gives one)."""

    min_parent_length: int = 6

    def __post_init__(self) -> None:
        # An integer of at least 3: a deletion of a 2-residue parent is one
        # residue, which has no fragment ladder, and one such query aborted
        # a whole MS2 compilation (Codex's review of §2, M7); "6" and 2.8
        # were taken until then (L4).
        n = self.min_parent_length
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError(f"min_parent_length must be an integer, got {n!r}")
        if n < 3:
            raise ValueError(
                f"min_parent_length must be at least 3 (a deletion of a shorter parent has no fragment "
                f"ladder), got {n}"
            )
        object.__setattr__(self, "min_parent_length", int(n))


def deletions_of(sequence: str) -> list[tuple[int, int, str]]:
    """The single-residue deletions of ``sequence``, one per maximal run of
    one residue: (the run's first position, its length, the sequence less
    one of its residues), in position order."""
    return list(_iter_deletions(sequence))


def _iter_deletions(sequence: str) -> Iterator[tuple[int, int, str]]:
    """:func:`deletions_of`, made one at a time: each sequence is made
    (:func:`_deleted`) only when the one before it has been taken."""
    i, n = 0, len(sequence)
    while i < n:
        j = i + 1
        while j < n and sequence[j] == sequence[i]:
            j += 1
        yield i, j - i, _deleted(sequence, i)
        i = j


def _deleted(sequence: str, position: int) -> str:
    """``sequence`` less its residue at ``position``: where every deletion's
    string is made, so a test counts them (Codex's third review of §2, L11)."""
    return sequence[:position] + sequence[position + 1 :]


@dataclass(frozen=True, slots=True)
class ModRule:
    """A modification and where it may go.

    ``modification`` is the canonical id (``"UNIMOD:35"``); ``sites`` are
    residue letters and the terminal sentinels; ``kind`` is ``"fixed"``
    (every site that licenses it) or ``"variable"`` (enumerated);
    ``max_per_peptide`` limits a variable modification's sites in one
    peptidoform; ``name`` is the rule as given, recorded with every
    modification it places.
    """

    modification: str
    sites: tuple[str, ...]
    kind: Literal["fixed", "variable"] = "variable"
    max_per_peptide: int | None = None
    name: str = ""

    def __post_init__(self) -> None:
        # An integer limit, not a bool or a float: 1.5 and True were read
        # as a limit of one (Codex's third review of §2, M19).
        if self.kind not in ("fixed", "variable"):
            raise ValueError(f"a rule's kind is 'fixed' or 'variable', got {self.kind!r}")
        if self.max_per_peptide is not None:
            if self.kind == "fixed":
                raise ValueError(f"a fixed rule takes no max_per_peptide ({self.modification!r})")
            # At least one: a limit of 0 placed nothing without a word, as
            # an empty site list did (the second Claude review of §2's
            # fourth round, boundaries F4). Leave the rule out instead.
            object.__setattr__(self, "max_per_peptide", _integer("max_per_peptide", self.max_per_peptide, 1, None))
        # Sites as parse gives them: a non-empty sequence of residue letters
        # and terminal sentinels. A bare string was read one character at a
        # time ('N-term' placed nothing, 'MK' was two sites) and an empty
        # tuple placed nothing without a word (the Claude review of §2's
        # third fix round, boundaries F5).
        if isinstance(self.sites, str) or not isinstance(self.sites, (tuple, list)):
            raise ValueError(f"a rule's sites are a tuple of sites, got {self.sites!r}")
        sites = tuple(dict.fromkeys(self.sites))
        unknown = [s for s in sites if not (isinstance(s, str) and s in _RULE_SITES)]
        if unknown or not sites:
            raise ValueError(
                f"a rule's sites are the 20 canonical residue letters and {sorted(_TERMINAL_SITES)}; "
                f"got {self.sites!r}"
            )
        object.__setattr__(self, "sites", sites)

    @classmethod
    def parse(cls, text: str, kind: Literal["fixed", "variable"], *, vocab: ModVocab = UNIMOD) -> ModRule:
        """``MOD[@SITE,...][:max=N]``: MOD a UNIMOD accession or name; SITE a
        residue, ``N-term``, ``C-term``, ``Protein N-term``, ``Protein
        C-term``, or ``*`` for every placement UNIMOD lists; no ``@`` for the
        placements UNIMOD shows (or those it lists hidden, for a modification
        it shows nowhere)."""
        spec = text.strip()
        limit = None
        m = re.search(r":max=(\d+)$", spec)
        if m:
            limit = int(m.group(1))
            spec = spec[: m.start()]
        name, at, site_text = spec.partition("@")
        name = name.strip()
        if name not in vocab:
            raise ValueError(f"unknown modification {name!r} in rule {text!r}")
        mod = vocab[name]
        if not at:
            specs = mod.specificities or mod.hidden_specificities
            sites = _sites_of(specs)
        elif site_text.strip() == "*":
            sites = _sites_of(mod.all_specificities)
        else:
            sites = tuple(_site(t, text) for t in site_text.split(",") if t.strip())
        if not sites:
            raise ValueError(f"rule {text!r} names no site a search space holds")
        _refuse_links(mod, text)
        if kind == "fixed" and limit is not None:
            raise ValueError(f"a fixed rule takes no max= ({text!r})")
        rule = cls(mod.id, tuple(dict.fromkeys(sites)), kind, limit, text.strip())
        check_rule(rule, vocab)
        return rule


def check_rule(
    rule: ModRule, vocab: ModVocab = UNIMOD, *, states: Sequence[tuple[str, ...]] | None = None
) -> None:
    """Refuses a rule ``vocab`` does not license, however it was made: a
    modification it does not hold, or names other than by its id (a rule
    built directly with ``"Oxidation"`` passed here and then raised a
    ``KeyError`` in the build; the third Claude review of §2, boundaries
    F8), a site it lists no placement of the modification at (shown or
    hidden), a modification that links two residues, or one that takes more
    atoms off a site it is placed on than any molecule there holds
    (``core.sequence.protein.refuse_impossible_composition``: UNIMOD:1971,
    Fe3 H-7 O, lists aspartate, which holds five hydrogens). Until the third
    Claude review of §2 the last was found by the build, which stopped part
    way, while ``parse`` and the count accepted the rule (boundaries F1).

    ``states`` are the label states the rule is applied under (a search
    space's proteins'): it must be possible under each. None (a rule on its
    own, before its proteins are read): under some, unlabelled or labelled,
    so that a modification taking a heavy atom (UNIMOD:1419, a 15N) is left
    to the build, which knows its proteins' labels.

    :meth:`ModRule.parse` and :func:`build_search_space` (for every rule of
    its settings) both call it: until the second Claude review of §2's
    fourth round only ``parse`` checked the sites, and a directly built
    ``ModRule("UNIMOD:35", ("K",))`` put Oxidation on lysine (boundaries F4)."""
    name = rule.name or rule.modification
    if rule.modification not in vocab:
        raise ValueError(f"unknown modification {rule.modification!r} in rule {name!r}")
    mod = vocab[rule.modification]
    if rule.modification != mod.id:
        raise ValueError(
            f"a rule names its modification by its id ({mod.id!r}), not {rule.modification!r} (rule {name!r}); "
            "ModRule.parse takes names"
        )
    for site in rule.sites:
        if not _listed_anywhere(mod, site):
            raise ValueError(f"UNIMOD lists no placement of {mod.id} ({mod.name}) at {site!r} (rule {name!r})")
    _refuse_links(mod, name)
    if mod.id in RESIDUE_LOSSES:
        on_residue = [site for site in rule.sites if site in _CANONICAL]
        if on_residue:
            end = next((sp.position for sp in mod.all_specificities if sp.position in _TERMINAL_SPECIFICITIES), "")
            what = (
                "on a terminal residue and on its terminus at once"
                if len(on_residue) < len(rule.sites)
                else f"on residue {', '.join(on_residue)}, removing it from a peptide's interior"
            )
            raise ValueError(
                f"rule {name!r} places {mod.id} ({mod.name}), which removes its residue, {what}; "
                f"name '{mod.id}@{end}'"
            )
    ref = _modref_of(mod.id)
    for site in rule.sites:
        forms = _placements(mod, site, ref)
        whys = [_impossible(form, vocab, states) for form in forms]
        # A residue's placement is one; a terminus's, one beside each
        # residue UNIMOD lists, refused only where none of them is possible
        # (the build leaves out the others, _skipped_placements): until
        # the fourth Claude review of §2, UNIMOD:1971@C-term, possible
        # beside 15 residues, was refused for aspartate (science F8).
        if forms and all(why is not None for why in whys):
            raise ValueError(
                f"rule {name!r} places {mod.id} ({mod.name}) where it takes more atoms than the site holds, "
                f"so no molecule: {whys[0]}"
            )


#: UNIMOD's terminal positions, as a residue loss names its terminus.
_TERMINAL_SPECIFICITIES = ("Protein N-term", "Protein C-term", "Any N-term", "Any C-term")


def _skipped_placements(
    rules: Sequence[ModRule], vocab: ModVocab, states: Sequence[tuple[str, ...]] | None
) -> frozenset[tuple[str, str, str]]:
    """The (modification, terminus, residue) placements of the rules' terminal
    sites that are no molecule under a label state of ``states``
    (:func:`_impossible`): left out of every form, so that a terminal rule
    possible beside some residue places nothing beside the others."""
    out: set[tuple[str, str, str]] = set()
    for rule in rules:
        if rule.modification not in vocab:
            continue
        mod = vocab[rule.modification]
        ref = _modref_of(mod.id)
        for site in rule.sites:
            if site in _CANONICAL:
                continue
            end = N_TERM if site in (N_TERM, PROTEIN_N_TERM) else C_TERM
            for form in _placements(mod, site, ref):
                if _impossible(form, vocab, states) is not None:
                    out.add((mod.id, end, form.sequence[0] if end == N_TERM else form.sequence[-1]))
    return frozenset(out)


#: Under no label state given, a placement is possible if it is so
#: unlabelled or with every element of a peptide's labelled (a heavy atom's
#: loss is possible only so).
_EVERY_LABEL: tuple[str, ...] = ("13C", "15N", "18O", "2H", "34S")


def _modref_of(mod_id: str) -> ModRef:
    cv, _, accession = mod_id.partition(":")
    return ModRef(cv=cv, accession=accession)


def _terminal_residues(mod: Modification, site: str) -> list[str]:
    """The residues a terminal rule's modification may sit beside: where
    UNIMOD lists it at that terminus (at a protein's, which licenses the
    most)."""
    end = N_TERM if site in (N_TERM, PROTEIN_N_TERM) else C_TERM
    return [x for x in sorted(_CANONICAL) if mod.licenses(end, terminal_residue=x, protein_terminus=True)]


def _placements(mod: Modification, site: str, ref: ModRef) -> list[Peptidoform]:
    """The least molecules a rule's placement at ``site`` gives: its
    residue in a peptide's interior (a residue holds the least there), or
    its terminus beside each residue UNIMOD lists it with."""
    tagged = (TaggedMod(mod=ref),)
    if site in _CANONICAL:
        return [Peptidoform(f"G{site}G", residue_mods={1: tagged})]
    if site in (N_TERM, PROTEIN_N_TERM):
        return [Peptidoform(f"{x}G", n_term_mods=tagged) for x in _terminal_residues(mod, site)]
    return [Peptidoform(f"G{x}", c_term_mods=tagged) for x in _terminal_residues(mod, site)]


def _impossible(form: Peptidoform, vocab: ModVocab, states: Sequence[tuple[str, ...]] | None) -> str | None:
    """Why ``form`` is no molecule (:func:`refuse_impossible_composition`'s
    message), or None: under every label state of ``states``, or (None)
    under none of no labels and every label."""
    options = [(), _EVERY_LABEL] if states is None else list(dict.fromkeys(states)) or [()]
    why: str | None = None
    for labels in options:
        try:
            refuse_impossible_composition(replace(form, global_isotopes=tuple(labels)), vocab=vocab)
        except ImpossibleCompositionError as exc:
            if states is not None:
                return str(exc)
            why = why or str(exc)  # the unlabelled reason
        else:
            if states is None:
                return None
    return why


def check_rule_combinations(
    rules: Sequence[ModRule], vocab: ModVocab = UNIMOD, *, states: Sequence[tuple[str, ...]] | None = None
) -> None:
    """Refuses rules that together place, on a terminal residue and its
    terminus, modifications taking more atoms than the two hold (each
    possible alone, :func:`check_rule`): a terminal group (``[Met-loss]-M``
    and Dethiomethyl on that M, which Met-loss has taken) is one site of a
    molecule's (``core.sequence.protein.refuse_impossible_composition``).
    The build met such a pair part way through and stopped (the third Claude
    review of §2, boundaries F1); now it is refused with the settings,
    before ``--resume`` or a count. ``states`` as :func:`check_rule`.

    A substitution and a ``Label:`` combination on one residue are refused
    too: a combination is an isotope label and holds the residue's one
    isotope slot (PI's rule; the fifth Claude review of §2, boundaries F1).
    Enumerated, a substitution and a combination were placed together
    (``K[UNIMOD:188][UNIMOD:835]``: twelve ¹³C on a six-carbon lysine), and
    the build stopped on the first such form. Two substitutions, or two
    combinations, on one residue are alternatives in one slot and are not
    refused."""
    labelled = [(r, vocab[r.modification]) for r in rules if r.modification in vocab and _is_label(vocab[r.modification])]
    for i, (r1, m1) in enumerate(labelled):
        for r2, m2 in labelled[i + 1 :]:
            if m1.id == m2.id or m1.is_isotopic_substitution == m2.is_isotopic_substitution:
                continue
            shared = sorted(set(r1.sites) & set(r2.sites) & _CANONICAL)
            if shared:
                raise ValueError(
                    f"rules {r1.name or r1.modification!r} and {r2.name or r2.modification!r} both label "
                    f"{', '.join(shared)}: {m1.id} ({m1.name}) and {m2.id} ({m2.name}) are isotope labels, and a "
                    "residue holds one (a Label: combination is a label of its residue, not a chemical "
                    "modification beside one); give them to separate search spaces, or drop one"
                )
    ends = ((N_TERM, PROTEIN_N_TERM), (C_TERM, PROTEIN_C_TERM))
    for terminal_sites in ends:
        on_end = [(r, s) for r in rules for s in r.sites if s in terminal_sites]
        for end_rule, site in on_end:
            if end_rule.modification not in vocab:
                continue
            mod = vocab[end_rule.modification]
            if mod.id in RESIDUE_LOSSES:
                # It removes the residue and what is on it (PI, 2026-12-26):
                # the forms that carry it carry nothing there.
                continue
            end = (TaggedMod(mod=_modref_of(mod.id)),)
            for x in _terminal_residues(mod, site):
                alone = Peptidoform(f"{x}G", n_term_mods=end) if site in (N_TERM, PROTEIN_N_TERM) else Peptidoform(
                    f"G{x}", c_term_mods=end)  # fmt: skip
                if _impossible(alone, vocab, states) is not None:
                    continue  # never placed beside x (_skipped_placements)
                for rule in rules:
                    if x not in rule.sites or rule.modification not in vocab:
                        continue
                    on_residue = (TaggedMod(mod=_modref_of(vocab[rule.modification].id)),)
                    if site in (N_TERM, PROTEIN_N_TERM):
                        form = Peptidoform(f"{x}G", residue_mods={0: on_residue}, n_term_mods=end)
                    else:
                        form = Peptidoform(f"G{x}", residue_mods={1: on_residue}, c_term_mods=end)
                    why = _impossible(form, vocab, states)
                    if why is not None:
                        raise ValueError(
                            f"rules {end_rule.name or end_rule.modification!r} and {rule.name or rule.modification!r} "
                            f"together place {mod.id} ({mod.name}) and {rule.modification} on a peptide's terminal "
                            f"{x}, taking more atoms than it and its terminus hold, so no molecule: {why}; "
                            "give them to separate search spaces, or drop one"
                        )


#: Modifications that are one end of a link between two residues: placed on
#: one residue of a linear peptide, they describe no molecule (a lone half
#: disulfide; an intact crosslinker counted once per lysine it could reach).
#: Linked species are not generated yet, so a rule naming one is refused.
#: Quenched and hydrolysed monolinks, which are whole molecules on one
#: residue, are not links.
_HALF_LINKS = frozenset({"UNIMOD:374"})  # Dehydro: half of a disulfide bridge
_INTACT_CROSSLINKER = re.compile(r"^Intact (?!or monolink).*cross-?link", re.IGNORECASE)


def _refuse_links(mod: Modification, rule: str) -> None:
    if mod.id in _HALF_LINKS or _INTACT_CROSSLINKER.match(mod.name):
        raise ValueError(
            f"{mod.id} ({mod.name}) links two residues (rule {rule!r}); a search space "
            "holds linear peptidoforms, and linked species (disulfides, cross-links) "
            "are not generated yet"
        )


def _site(token: str, rule: str) -> str:
    t = token.strip()
    if len(t) == 1 and t in _CANONICAL:
        return t
    if len(t) == 1 and t.isalpha() and t.isupper():
        raise ValueError(
            f"site {t!r} in rule {rule!r} is not one of the 20 canonical residues, the only ones a search "
            "space holds (spans with any other letter are skipped)"
        )
    site = _SITE_SPELLINGS.get(t.lower())
    if site is None:
        raise ValueError(f"unknown site {t!r} in rule {rule!r}")
    return site


def _sites_of(specs) -> tuple[str, ...]:
    """The sites a rule takes from UNIMOD's placements: a residue's
    ("Anywhere" on it), a terminus's (any position UNIMOD names one by,
    "Anywhere" included: five entries write ``site="N-term"`` or
    ``"C-term"`` at "Anywhere", which ``core.chem.modifications`` reads as
    any such terminus; until the third Claude review of §2 these sites were
    dropped, boundaries F2). A residue a search space never holds (``U``)
    is not one."""
    out: list[str] = []
    for s in specs:
        if s.position == "Anywhere":
            if s.site in _CANONICAL:  # never placed otherwise (_RULE_SITES)
                out.append(s.site)
            elif s.site in (N_TERM, C_TERM):
                out.append(s.site)
        elif s.position in _POSITION_SITE:
            out.append(_POSITION_SITE[s.position])
    return tuple(dict.fromkeys(out))


_TERMINAL_POSITIONS = {
    N_TERM: ("Any N-term", "Protein N-term"),
    PROTEIN_N_TERM: ("Any N-term", "Protein N-term"),
    C_TERM: ("Any C-term", "Protein C-term"),
    PROTEIN_C_TERM: ("Any C-term", "Protein C-term"),
}


def _listed_anywhere(mod, site: str) -> bool:
    """Whether UNIMOD lists the modification at ``site`` at all (shown or
    hidden): a rule naming a site it never does is a mistake, not a rule
    that places nothing. Narrowing an "Any N-term" placement to protein
    N-termini is allowed."""
    positions = _TERMINAL_POSITIONS.get(site)
    if positions is not None:
        end = N_TERM if site in (N_TERM, PROTEIN_N_TERM) else C_TERM
        return any(
            s.position in positions or (s.position == "Anywhere" and s.site == end) for s in mod.all_specificities
        )
    return mod.licenses(site)


def parse_label(text: str) -> tuple[str, tuple[str, ...]]:
    """``TARGET=ISOTOPES``: TARGET a FASTA (as given, or its file name) or
    an accession; ISOTOPES comma-separated (``13C,15N``) or ``light`` for
    the unlabelled forms. Several labels for one target make several forms
    of each of its peptides."""
    target, eq, value = text.partition("=")
    if not eq or not target.strip() or not value.strip():
        raise ValueError(f"a label is TARGET=ISOTOPES, got {text!r}")
    value = value.strip()
    if value.lower() == "light":
        return target.strip(), ()
    raw = [v.strip().lstrip("<").rstrip(">") for v in value.split(",") if v.strip()]
    return target.strip(), normalize_isotopes(raw, where=text)


def parse_protein_terminus(text: str) -> tuple[str, int | None, int | None]:
    """``ACCESSION=START[-END]`` or ``ACCESSION=-END``: a mature chain's
    first and last residue, 1-based inclusive as UniProt numbers them (BSA's
    chain is ``P02769=25-607``)."""
    acc, eq, value = text.partition("=")
    m = re.fullmatch(r"\s*(\d+)?\s*(?:-\s*(\d+))?\s*", value)
    if not eq or not acc.strip() or m is None or not (m.group(1) or m.group(2)):
        raise ValueError(f"a protein terminus is ACCESSION=START[-END], got {text!r}")
    start = int(m.group(1)) if m.group(1) else None
    end = int(m.group(2)) if m.group(2) else None
    if start is not None and start < 1 or end is not None and end < 1 or (start and end and end < start):
        raise ValueError(f"bad terminus positions in {text!r}")
    return acc.strip(), start, end


def _fixed_overlap(a: ModRule, site_a: str, b: ModRule, site_b: str) -> str | None:
    """Where two fixed placements land on the same slot of some peptide,
    as words, or None. Residue sites meet on the residue; terminal sites
    (``N-term`` and ``Protein N-term`` both being the N-terminal slot of a
    protein-terminal peptide) meet where both are licensed for some first
    (last) residue, since a rule is placed only where UNIMOD licenses it."""
    end_a, end_b = _TERMINUS_OF.get(site_a), _TERMINUS_OF.get(site_b)
    if end_a is None or end_b is None:
        return f"residue {site_a}" if site_a == site_b else None
    if end_a != end_b:
        return None
    if a.modification not in UNIMOD or b.modification not in UNIMOD:
        return f"the {end_a}"
    mod_a, mod_b = UNIMOD[a.modification], UNIMOD[b.modification]
    for residue in AA.tokens:
        if mod_a.licenses(end_a, terminal_residue=residue, protein_terminus=True) and mod_b.licenses(
            end_b, terminal_residue=residue, protein_terminus=True
        ):
            return f"the {end_a} of a protein-terminal peptide with {residue} there"
    return None


_TERMINUS_OF = {N_TERM: N_TERM, PROTEIN_N_TERM: N_TERM, C_TERM: C_TERM, PROTEIN_C_TERM: C_TERM}


def _check_rule_limits(rules: Sequence[ModRule]) -> None:
    """Refuse two variable rules of one modification on a shared site with
    different limits: a placement there would count toward both, and which
    was meant cannot be told."""
    variable = [r for r in rules if r.kind == "variable"]
    for i, a in enumerate(variable):
        for b in variable[i + 1:]:
            shared = set(a.sites) & set(b.sites)
            if a.modification == b.modification and shared and a.max_per_peptide != b.max_per_peptide:
                raise ValueError(
                    f"variable rules {a.name or a.modification!r} and {b.name or b.modification!r} place "
                    f"{a.modification} at {sorted(shared)} with different limits; give one rule there"
                )


def _check_fixed_rules(rules: Sequence[ModRule]) -> None:
    """Two fixed rules may not put different modifications on one slot:
    which would win is a contradiction, not a precedence. An isotopic
    substitution (SILAC) and a chemical modification share a residue."""
    fixed = [r for r in rules if r.kind == "fixed"]

    def layer(rule: ModRule) -> bool:
        return rule.modification in UNIMOD and UNIMOD[rule.modification].is_isotopic_substitution

    for i, a in enumerate(fixed):
        for b in fixed[i + 1 :]:
            if a.modification == b.modification or layer(a) != layer(b):
                continue
            for site_a in a.sites:
                for site_b in b.sites:
                    where = _fixed_overlap(a, site_a, b, site_b)
                    if where is not None:
                        raise ValueError(
                            f"two fixed rules, {a.name or a.modification!r} and {b.name or b.modification!r}, "
                            f"both place a modification on {where}; make one of them variable"
                        )


_INT32_MAX = 2**31 - 1
#: The highest charge a search space makes: what the queries it is read
#: into hold (``XIC_TARGET_TABLE.precursor_charge`` is int8). Until
#: 2026-12-25 charge 128 built and then failed in ``targets_from_library``
#: (Codex's third review of §2, M19).
MAX_CHARGE = 127


def _integer(name: str, value: Any, minimum: int, maximum: int | None) -> int:
    """``value`` as a Python int, refused unless it is an integer (not a
    bool, not a float) in [minimum, maximum]."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"at least {minimum}" + ("" if maximum is None else f" and at most {maximum}")
        raise ValueError(f"{name} must be {bound}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class SearchSpaceSettings:
    """Everything a search space depends on besides its FASTA files."""

    digestion: Digestion = field(default_factory=Digestion)
    rules: tuple[ModRule, ...] = ()
    #: Variable modifications per peptidoform, all rules together.
    max_variable: int = 2
    #: (target, isotopes) pairs, from :func:`parse_label`.
    labels: tuple[tuple[str, tuple[str, ...]], ...] = ()
    #: (accession, start, end) mature-chain termini, from :func:`parse_protein_terminus`.
    protein_termini: tuple[tuple[str, int | None, int | None], ...] = ()
    charges: tuple[int, ...] = (2, 3, 4)
    min_mz: float = DEFAULT_MIN_MZ
    max_mz: float = DEFAULT_MAX_MZ
    decoys: tuple[DecoySet, ...] = (DecoySet(),)
    #: Budgets, opt-in (None, the default: none; PI, 2026-12-28, decision
    #: 115: the search space is the scientist's prior, not capped). Given,
    #: peptidoforms are counted before any is built (an upper bound: a form
    #: two routes make is counted twice, decision 102) and precursors before
    #: any table is; either over refuses the build. The counts are recorded
    #: either way (``peptidoforms_planned``, ``peptidoforms_enumerated``).
    #: Here 0 is a budget of none and refuses every build; the command line
    #: reads ``--max-peptidoforms 0`` (and ``--max-precursors 0``) as no
    #: limit, as it always has (the Claude review of decisions 113–116,
    #: boundaries F7: documented, not changed).
    max_peptidoforms: int | None = None
    max_precursors: int | None = None
    #: Single-residue deletions (None: none, the default).
    deletions: Deletions | None = None

    def __post_init__(self) -> None:
        # Integers in their columns' range, None only for no budget: charge
        # 2.9 was read as 2, 2**31 failed in Arrow after the build, and a NaN
        # budget turned its check off (Codex's second review of §2, M13).
        charges = tuple(_integer("a charge", z, 1, MAX_CHARGE) for z in self.charges)
        if not charges:
            raise ValueError(f"charges must be positive, got {self.charges}")
        object.__setattr__(self, "charges", charges)
        object.__setattr__(self, "max_variable", _integer("max_variable", self.max_variable, 0, None))
        for name in ("max_peptidoforms", "max_precursors"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _integer(name, value, 0, None))
        if math.isnan(self.min_mz) or math.isnan(self.max_mz):
            # A NaN bound kept every m/z out, and the space came out empty
            # without a word (Codex's review of §2, L4).
            raise ValueError(f"min_mz and max_mz must be numbers, got {self.min_mz} and {self.max_mz}")
        if self.min_mz > self.max_mz:
            raise ValueError(f"min_mz {self.min_mz} > max_mz {self.max_mz}")
        labels = tuple(
            (target, normalize_isotopes(isotopes, where=f"{target}={','.join(isotopes)}"))
            for target, isotopes in self.labels
        )
        object.__setattr__(self, "labels", tuple(dict.fromkeys(labels)))
        for rule in self.rules:
            if rule.modification in UNIMOD:
                _refuse_links(UNIMOD[rule.modification], rule.name or rule.modification)
        _check_fixed_rules(self.rules)
        _check_rule_limits(self.rules)
        check_rule_combinations(self.rules)
        # Initiator-Met excision already makes every protein-N-terminal
        # span without its Met, so a fixed Met-loss there would make each of
        # those molecules again under another spelling and leave no form with
        # the Met (the fifth Claude review of §2, science F7). A variable one
        # is kept only where excision does not make its molecule.
        # Reversing a whole protein moves its cleavage residues off the
        # peptides' termini, and a declared mature terminus has no place on
        # the reversed protein that keeps the decoys the targets' kind:
        # refused, with reverse-interior (the default, EncyclopeDIA's rule)
        # the preferred method (PI, 2026-12-29; Codex's review of §2 at
        # 21b0705, M5: the reversed proteins silently lost the termini).
        # The same for the other processed termini (the Claude review of
        # decision 125, M-2; decision 126): initiator-Met excision (on by
        # default) and a residue loss (UNIMOD:765, 766, 313, 822, 1287) make
        # a target without its terminal residue that the reversed protein,
        # whose terminal residues are the other end's, has no counterpart of
        # (MPEPTIDEK and PEPTIDEK, but only EDITPEPM).
        if any(getattr(d, "method", None) == "reverse-protein" for d in self.decoys):
            processed = []
            if self.protein_termini:
                processed.append("declared mature-chain termini (--protein-terminus)")
            if self.digestion.excise_initiator_met:
                processed.append(
                    "initiator-Met excision (on by default: Digestion(excise_initiator_met=False), "
                    "--no-initiator-met-excision)"
                )
            losses = sorted({r.modification for r in self.rules if r.modification in RESIDUE_LOSSES})
            if losses:
                processed.append(f"residue-loss rules ({', '.join(losses)})")
            if processed:
                raise ValueError(
                    "reverse-protein decoys cannot be made beside " + "; ".join(processed) + ": a reversed "
                    "protein has no counterpart of a processed terminus. Use reverse-interior (the default, "
                    "EncyclopeDIA's rule), the preferred method: it keeps each peptide's first and last residue, "
                    "so decoys keep the protease's cleavage residues at their termini (no cleavage-site bias) "
                    "and processed termini need no convention; reverse-protein is kept for comparison only"
                )
        met_loss = [r for r in self.rules if r.kind == "fixed" and r.modification == _MET_LOSS]
        if met_loss and self.digestion.excise_initiator_met:
            # Named by the rule's own sites: UNIMOD places it only at a
            # protein's N-terminus, which a rule on ``N-term`` reaches too
            # (the sixth Claude review of §2, boundaries I3).
            sites = ", ".join(met_loss[0].sites) or "UNIMOD's sites"
            raise ValueError(
                f"rule {met_loss[0].name or met_loss[0].modification!r} is a fixed Met-loss on {sites}, which "
                "UNIMOD places only at a protein's N-terminal methionine; initiator-Met excision already makes "
                "every span starting at that methionine without it; turn excision off "
                "(--no-initiator-met-excision) to keep the Met-loss, or make it variable"
            )
        # A set is one method's decoys: its index is what an FDR names it by
        # (0 competes with the targets), so two methods under one index
        # would be one population of twice the decoys, and their decoy
        # proteins one accession each (until 2026-11-10 two methods at index
        # 0 were accepted, and gave duplicate protein ids; Codex). The CLI
        # numbers its sets apart.
        seen: dict[int, str] = {}
        for d in self.decoys:
            if d.index in seen:
                raise ValueError(
                    f"decoy set {d.index} given twice ({seen[d.index]}, {d.method}): a set is one method's "
                    f"decoys; give each set its own index"
                )
            seen[d.index] = d.method
        # A method whose decoys depend on neither the set nor the seed makes
        # the same decoys every time, so a second set of it is a copy of the
        # first (reverse-protein:sets=2 made DECOY1_ proteins identical to
        # DECOY_ ones and set 1 no peptide; a second reverse-interior set
        # would be the first's fallback shuffles under its name).
        from constellation.massspec.library.decoys import DECOY_METHODS

        methods = [d.method for d in self.decoys]
        for method in dict.fromkeys(methods):
            if methods.count(method) > 1 and not DECOY_METHODS[method].seeded:
                raise ValueError(
                    f"{method} makes the same decoys for every set and seed, so a second set of it would copy "
                    f"the first: give it once, and shuffle-interior (seeded) for more sets"
                )

    def as_dict(self) -> dict[str, Any]:
        """The settings as plain data, for a manifest."""
        out = asdict(self)
        out["rules"] = [asdict(r) for r in self.rules]
        out["decoys"] = [asdict(d) for d in self.decoys]
        out["labels"] = [[t, list(i)] for t, i in self.labels]
        out["protein_termini"] = [list(t) for t in self.protein_termini]
        out["charges"] = list(self.charges)
        # Absent, not null, when off: the settings (and so the stage key and
        # the metadata) of a search space without deletions are those of one
        # made before deletions existed.
        if self.deletions is None:
            del out["deletions"]
        return out


# ──────────────────────────────────────────────────────────────────────
# Building
# ──────────────────────────────────────────────────────────────────────


@dataclass
class _Protein:
    accession: str
    sequence: str
    description: str
    sources: list[str]
    is_decoy: bool = False
    decoy_set: int | None = None
    states: tuple[tuple[str, ...], ...] = ((),)


def _read_proteins(fastas: Sequence[str | Path]) -> tuple[list[_Protein], list[dict[str, Any]]]:
    by_acc: dict[str, _Protein] = {}
    inputs: list[dict[str, Any]] = []
    for fasta in fastas:
        path = Path(fasta)
        n = 0
        for record in iter_fasta(path):
            acc = record.id
            if not acc:
                raise ValueError(f"{path}: a record has no id")
            seq = record.sequence.upper().rstrip("*")
            have = by_acc.get(acc)
            if have is None:
                by_acc[acc] = _Protein(acc, seq, record.description, [str(fasta), path.name])
            elif have.sequence != seq:
                raise ValueError(f"accession {acc!r} has two different sequences ({have.sources[0]} and {path})")
            else:
                have.sources += [str(fasta), path.name]
            n += 1
        inputs.append({"path": str(path), "sha256": file_sha256(path), "n_records": n})
    return list(by_acc.values()), inputs


#: Accession prefixes other tools give decoys: a FASTA entry named so is
#: almost surely one, and would be searched as a target.
_DECOY_LIKE = re.compile(r"^(decoy\d*_|rev_|reverse_|xxx_|shuffle[d]?_)", re.IGNORECASE)


def _check_decoy_accessions(targets: Sequence[_Protein], decoys: Sequence[_Protein], counts: dict) -> None:
    """Refuse a FASTA entry that has the accession of a decoy made here (two
    proteins, one id), and warn of entries named as other tools name decoys
    (``DECOY_P1``, ``rev_P2``), which are read as targets: a decoy-bearing
    FASTA searched again would double its decoys and count them as targets
    (until 2026-11-10, with no word)."""
    import warnings

    made = {p.accession for p in decoys}
    clash = sorted(p.accession for p in targets if p.accession in made)
    if clash:
        raise ValueError(
            f"FASTA entries have the accessions of the decoys made for this search space ({', '.join(clash[:3])}"
            f"{', ...' if len(clash) > 3 else ''}): remove the decoys from the FASTA, which are made here"
        )
    named = [p.accession for p in targets if _DECOY_LIKE.match(p.accession)]
    counts["decoy_named_targets"] = len(named)
    if named:
        warnings.warn(
            f"{len(named)} FASTA entries are named as decoys are ({', '.join(named[:3])}"
            f"{', ...' if len(named) > 3 else ''}) and are read as targets; give the FASTA without its decoys",
            stacklevel=3,
        )


def _states(protein: _Protein, labels: Sequence[tuple[str, tuple[str, ...]]]) -> tuple[tuple[str, ...], ...]:
    names = {protein.accession, parse_header(protein.accession).accession, *protein.sources}
    found = [iso for target, iso in labels if target in names]
    return tuple(dict.fromkeys(found)) if found else ((),)


def _termini(protein: _Protein, termini) -> tuple[list[int], list[int]]:
    names = {protein.accession, parse_header(protein.accession).accession}
    n_extra: list[int] = []
    c_extra: list[int] = []
    for acc, start, end in termini:
        if acc not in names:
            continue
        if start is not None:
            if start > len(protein.sequence):
                raise ValueError(f"{acc}: terminus {start} past the protein's {len(protein.sequence)} residues")
            n_extra.append(start - 1)
        if end is not None:
            if end > len(protein.sequence):
                raise ValueError(f"{acc}: terminus {end} past the protein's {len(protein.sequence)} residues")
            c_extra.append(end)
    return n_extra, c_extra


def _enumeration_args(rules: Sequence[ModRule]) -> tuple[dict, dict, list, dict]:
    """``enumerate_modforms`` arguments from the rules, and a map from what
    a placement records, (kind, site, modification), to every rule that
    places it there (until 2026-11-11 the first rule given alone, so the
    provenance depended on the rules' order; review of 2026-11-10, B11)."""
    fixed: dict[str, list[str]] = {}
    variable: dict[str, list[str]] = {}
    limits: list[tuple[str, tuple[str, ...], int]] = []
    rules_of: dict[tuple[str, str, str], list[str]] = {}
    for rule in rules:
        for site in rule.sites:
            names = rules_of.setdefault((rule.kind, site, rule.modification), [])
            if rule.name not in names:
                names.append(rule.name)
            if rule.kind == "fixed":
                keys = fixed.setdefault(site, [])
                if rule.modification not in keys:
                    keys.append(rule.modification)
            else:
                keys = variable.setdefault(site, [])
                if rule.modification not in keys:
                    keys.append(rule.modification)
        # A rule's limit is on its own placements (its modification at its
        # sites): until 2026-11-10 limits were pooled by modification, so
        # Oxidation@M with Oxidation@W:max=1 allowed one oxidation in all.
        if rule.kind == "variable" and rule.max_per_peptide is not None:
            limits.append((rule.modification, tuple(rule.sites), int(rule.max_per_peptide)))
    return fixed, variable, limits, rules_of


def check_search_space(
    fastas: Sequence[str | Path], settings: SearchSpaceSettings, *, vocab: ModVocab = UNIMOD
) -> None:
    """Refuses settings :func:`build_search_space` would refuse for these
    FASTA files: what needs their proteins (the labels each binds, the
    label states each rule is checked under), so that ``--resume`` never
    takes a space the build would now refuse for finished. Until the fourth
    Claude review of §2 the states' checks ran only in the build, and a
    light space with UNIMOD:1419 made by older code passed ``--resume``
    (boundaries F1)."""
    proteins, _inputs = _read_proteins(fastas)
    _check_with_proteins(proteins, settings, vocab)


def _check_with_proteins(
    proteins: list[_Protein], s: SearchSpaceSettings, vocab: ModVocab
) -> list[tuple[str, ...]]:
    """The rules' and labels' checks over the proteins read (their states
    set here); the proteins' label states, sorted."""
    for rule in s.rules:
        check_rule(rule, vocab)
    for p in proteins:
        p.states = _states(p, s.labels)
    unmatched = [t for t, _ in s.labels if not any(t in {q.accession, parse_header(q.accession).accession, *q.sources} for q in proteins)]
    if unmatched:
        raise ValueError(f"labels name no FASTA or protein given: {unmatched}")
    unmatched = [
        acc for acc, _, _ in s.protein_termini
        if not any(acc in {q.accession, parse_header(q.accession).accession} for q in proteins)
    ]
    if unmatched:
        raise ValueError(f"protein termini name no protein given: {sorted(set(unmatched))}")
    # An isotope label's rule, a substitution or a Label: combination, as
    # core's one rule reads them (_refuse_label_with_heavy_modification;
    # until the fourth Claude review of §2 a combination was left to the
    # masses, which stopped the build part way; science F7).
    substitutions = [r.name or r.modification for r in s.rules
                     if r.modification in vocab and _is_label(vocab[r.modification])]  # fmt: skip
    if substitutions and any(any(state) for p in proteins for state in p.states):
        raise ValueError(
            f"isotopic substitutions ({', '.join(substitutions)}) and whole-protein labels would "
            "label one residue's atoms twice; give the labelled proteins their own search space"
        )
    # Each rule, and each pair on a terminus, possible under every label
    # state a protein has (check_rule took them under some, for want of
    # the proteins): a heavy atom's loss on a light protein is refused here.
    states = sorted({state for p in proteins for state in p.states})
    for rule in s.rules:
        check_rule(rule, vocab, states=states)
    check_rule_combinations(s.rules, vocab, states=states)
    if substitutions or any(any(state) for state in states):
        warn_experimental("the search space", "isotope labels (" + ", ".join(
            substitutions + sorted({"".join(f"<{i}>" for i in state) for state in states if state})) + ")")  # fmt: skip
    return states


def build_search_space(
    fastas: Sequence[str | Path],
    settings: SearchSpaceSettings | None = None,
    *,
    vocab: ModVocab = UNIMOD,
    count_only: bool = False,
) -> Library | dict[str, Any]:
    """The search space of ``fastas`` under ``settings``: a
    :class:`~constellation.massspec.library.Library` holding every stage
    (module docstring), or with ``count_only`` only the counts per stage."""
    from constellation.massspec.library.ids import (
        ID_SCHEME,
        ID_SCHEME_METADATA_KEY,
        canonical_peptide_key,
        canonical_protein_key,
        content_ids,
    )

    s = settings or SearchSpaceSettings()
    d = s.digestion
    counts: dict[str, Any] = {}

    # ── proteins, target then decoy ───────────────────────────────────
    proteins, inputs = _read_proteins(fastas)
    states = _check_with_proteins(proteins, s, vocab)
    skipped = _skipped_placements(s.rules, vocab, states)
    targets = list(proteins)
    for ds in s.decoys:
        if ds.level != "protein":
            continue
        prefix = "DECOY_" if ds.index == 0 else f"DECOY{ds.index}_"
        for p in targets:
            proteins.append(
                _Protein(f"{prefix}{p.accession}", reverse_protein(p.sequence), "", [], True, ds.index, p.states)
            )
    counts["proteins"] = len(targets)
    counts["decoy_proteins"] = len(proteins) - len(targets)

    # ── spans ─────────────────────────────────────────────────────────
    span_rows: list[tuple[int, Any]] = []  # (protein index, Peptide)
    n_noncanonical = 0
    for pi, p in enumerate(proteins):
        n_extra, c_extra = _termini(p, s.protein_termini) if not p.is_decoy else ([], [])
        for sp in cleave(
            p.sequence,
            d.protease,
            missed_cleavages=d.missed_cleavages,
            min_length=d.min_length,
            max_length=d.max_length,
            specificity=d.specificity,
            excise_initiator_met=d.excise_initiator_met,
            extra_n_termini=n_extra,
            extra_c_termini=c_extra,
            validate_alphabet=False,
            return_spans=True,
        ):
            if not set(sp.sequence) <= _CANONICAL:
                n_noncanonical += 1
                continue
            span_rows.append((pi, sp))
    counts["spans"] = len(span_rows)
    counts["spans_noncanonical_skipped"] = n_noncanonical

    # ── groups: one enumeration per (sequence, protein-terminal context, label) ──
    fixed, variable, limits, rules_of = _enumeration_args(s.rules)
    # Span groups and deletion groups, keyed by (sequence, protein N- and
    # C-terminal, label state); and whether a target's span (or a target
    # span's deletion) is among each one's.
    groups: dict[tuple[str, bool, bool, tuple[str, ...]], list[int]] = {}
    group_target: dict[tuple[str, bool, bool, tuple[str, ...]], bool] = {}
    for si, (pi, sp) in enumerate(span_rows):
        for state in proteins[pi].states:
            g = (sp.sequence, sp.n_term == "protein", sp.c_term == "protein", state)
            groups.setdefault(g, []).append(si)
            group_target[g] = group_target.get(g, False) or not proteins[pi].is_decoy
    kw = dict(
        fixed=fixed or None,
        variable=variable or None,
        max_variable=s.max_variable,
        vocab=vocab,
        skip_unlicensed=True,
        limit_groups=limits or None,
        skip_placements=skipped or None,
    )
    # A residue loss is placed only where the molecule left is as long as
    # a span may be (the sixth Claude review of §2, boundaries I2:
    # [UNIMOD:765]-MAK-[313], a lone A, was built at min_length 2), or for a
    # deletion as the shortest deletion is: its parent span, at least
    # ``min_length`` and ``min_parent_length`` residues, less one (the tenth,
    # boundaries F3: until then min(), which left 5-residue molecules at
    # min_length 7 beside 6-residue deletions).
    del_min = max(d.min_length, s.deletions.min_parent_length) - 1 if s.deletions is not None else d.min_length
    kw_of = {False: dict(kw, min_remaining=d.min_length), True: dict(kw, min_remaining=max(1, del_min))}

    # One count per (sequence, context, kind): the label does not change
    # the forms. Counted as groups are made, and the budget checked as each
    # is counted, so a space over budget is refused before its deletions are
    # all held (until 2026-12-25 every deletion row, group and count was
    # made first: 3.1 GB before a budget of 1 was refused; Codex's review of
    # §2, M8). The count is of forms as written: forms that are one molecule
    # (below) are one peptidoform of the build, so the count bounds it.
    counted: dict[tuple[str, bool, bool, bool], int] = {}
    planned = 0
    del_rows: list[tuple[int, int, int, str]] = []
    del_groups: dict[tuple[str, bool, bool, tuple[str, ...]], list[int]] = {}
    del_target: dict[tuple[str, bool, bool, tuple[str, ...]], bool] = {}

    def count_of(g: tuple[str, bool, bool, tuple[str, ...]], is_deletion: bool) -> int:
        seq, pn, pc_, _state = g
        c = counted.get((seq, pn, pc_, is_deletion))
        if c is None:
            c = counted[(seq, pn, pc_, is_deletion)] = count_modforms(
                seq, context=SiteContext(pn, pc_), **kw_of[is_deletion]
            )
        return c

    def check_budget() -> None:
        if s.max_peptidoforms is not None and planned > s.max_peptidoforms:
            raise SearchSpaceBudgetError(
                f"the search space would hold over {s.max_peptidoforms:,} peptidoforms, its budget "
                f"(spans {len(span_rows):,}, enumeration groups {len(groups) + len(del_groups):,}"
                + (f", deletions so far {len(del_rows):,}" if s.deletions is not None else "")
                + "); "
                "narrow the variable modifications, lower max_variable or the missed cleavages, "
                "or raise max_peptidoforms"
            )

    def plan(g: tuple[str, bool, bool, tuple[str, ...]], is_deletion: bool) -> None:
        nonlocal planned
        planned += count_of(g, is_deletion)
        check_budget()

    for g in group_target:
        plan(g, False)

    # ── single-residue deletions (off by default) ─────────────────────
    # (span index, run's first position, run length, deletion sequence). A
    # deletion keeps its parent span's protein-terminal context (it is a
    # change inside the molecule, whose ends are still its protein's). Every
    # one is kept here and compared as a molecule once its forms are made
    # (below): a target's with the targets (until 2026-12-25 dropped here by
    # sequence, losing <13C>PEPTIDEK beside a light PEPTIDEK and an
    # acetylated protein N-terminus beside an internal span; Codex's review
    # of §2, M3), a decoy protein's with its own set's decoys and with the
    # targets (until 2026-12-28 dropped here where it equalled any span's
    # sequence with I and L made one, so a decoy span peptide had none of
    # the deletion routes a target's has, and an I/L twin of a span was not
    # made: the Claude review of decisions 113–116, boundaries F1 and
    # science F4; decision 117). Ladder-evidence §2.
    if s.deletions is not None:
        # A parent's runs are made one at a time, each planned (and the
        # budget checked) before the next is made, and cached only once
        # all of them are: until 2026-12-25 all of a parent's deletion
        # strings were made first (8,000 of 8,000 residues, 64 MB, before a
        # budget of 1 was refused; Codex's second review of §2, M11).
        runs_of: dict[str, list[tuple[int, int, str]]] = {}
        too_short = 0
        for si, (pi, sp) in enumerate(span_rows):
            if len(sp.sequence) < s.deletions.min_parent_length:
                too_short += 1
                continue
            cached = runs_of.get(sp.sequence)
            runs = cached if cached is not None else _iter_deletions(sp.sequence)
            made: list[tuple[int, int, str]] | None = [] if cached is None else None
            decoy_span = proteins[pi].is_decoy
            pn, pc_ = sp.n_term == "protein", sp.c_term == "protein"
            for position, run, dseq in runs:
                if made is not None:
                    made.append((position, run, dseq))
                di = len(del_rows)
                del_rows.append((si, position, run, dseq))
                for state in proteins[pi].states:
                    g = (dseq, pn, pc_, state)
                    group = del_groups.get(g)
                    if group is None:
                        group = del_groups[g] = []
                        del_target[g] = not decoy_span
                        plan(g, True)
                    elif not decoy_span:
                        del_target[g] = True
                    group.append(di)
            if made is not None:
                runs_of[sp.sequence] = made
        del runs_of
        counts["deletions"] = len(del_rows)
        counts["deletion_parents_too_short"] = too_short
        counts["deletion_sequences"] = len({d for si, _p, _r, d in del_rows if not proteins[span_rows[si][0]].is_decoy})
    counts["enumeration_groups"] = len(groups)
    if s.deletions is not None:
        counts["deletion_enumeration_groups"] = len(del_groups)
    counts["peptidoforms_planned"] = planned

    # ── peptidoforms, their modifications and their spans ─────────────
    # One molecule, one peptidoform (the tenth Claude review of §2, science
    # F1–F3, boundaries F2, the fixer's (a); replacing decision 90's skip of
    # Met-loss forms): a form with a residue loss is the molecule its
    # sequence less that residue is (_residue_loss_molecule), so every form
    # is filed under its molecule's key, whatever route made it (a span, an
    # excised span, a deletion; any loss, at either terminus). A molecule
    # has one row, with the edges of every span and deletion that makes it,
    # so no protein loses a peptide another route spells first. A row is
    # written as its molecule, plainly (ladder-evidence §2 decision 126, the
    # Claude review of decision 125, H-1: a target written through its loss,
    # ``[UNIMOD:766]-MSEPTIDEK``, was refused by a predictor while its decoy,
    # written plainly as decoys are, was not), its residue losses kept on
    # the edges of the routes that take them (``n_loss`` / ``c_loss``); of
    # its label states, a target span's, then a target deletion's, then a
    # decoy span's, then a decoy deletion's, then one writing no label that
    # changes nothing, then the canonical key; its modification rows are
    # that spelling's. Until then each loss's spelling was built beside the
    # route that made its molecule plainly ([UNIMOD:766]-MPEPTIDEK beside
    # [Acetyl]-PEPTIDEK on 32,829 human spans; MQKR-[1287] beside MQK), or,
    # for the Met-loss alone, not built, taking its span's claim with it.
    forms: list[Peptidoform] = []
    keys: list[str] = []
    mol_forms: list[Peptidoform] = []
    index_of: dict[str, int] = {}
    # per row: its best spelling so far, as (rank, key, form)
    best: list[tuple[tuple[int, int, str], str, Peptidoform]] = []
    # One row per (peptidoform, its spelling, site, modification, origin,
    # rule): a form two paths make (fixed Protein N-term acetyl at one
    # protein's start, variable N-term acetyl inside another) keeps both
    # origins; only the row's own spelling's are kept.
    spelled_rows: dict[tuple[int, str, int | None, str | None, str, str, str | None], None] = {}
    # A placement two rules reach (Acetyl@N-term and Acetyl@Protein N-term at
    # a protein's start; Oxidation@M beside Oxidation@M,W) has a row for each,
    # in sorted order, so the table does not depend on the rules' order
    # (until 2026-11-11 the first rule given took it; review of 2026-11-10,
    # B11).
    behind: dict[tuple[str, tuple[str, ...], str], tuple[str | None, ...]] = {}

    def rules_behind(pm) -> tuple[str | None, ...]:
        found = behind.get((pm.origin, pm.sites, pm.key))
        if found is None:
            names = {n for site in pm.sites for n in rules_of.get((pm.origin, site, pm.key), ())}
            found = behind[(pm.origin, pm.sites, pm.key)] = tuple(sorted(names)) or (None,)
        return found

    edges: list[tuple[int, int]] = []  # (span index, peptide index)
    del_edges: list[tuple[int, int]] = []  # (deletion row, peptide index)
    # (a deletion's, its spans or deletion rows, peptide index, its form):
    # the routes that make a molecule through a residue loss
    loss_routes: list[tuple[bool, list[int], int, Peptidoform]] = []
    enumerated: dict[tuple[str, bool, bool, bool], list] = {}
    # One key per physical molecule (_MoleculeKeys), the same the decoys
    # are settled by: a form is filed under its molecule, its labels' effect
    # included (Codex's review of §2 at 21b0705, H3: until then
    # ``<34S>PEPTIDEK`` and ``PEPTIDEK``, one molecule, were two rows, and
    # a deletion of each went to whichever the FASTA listed first).
    molecule_key = _MoleculeKeys(vocab)
    for is_deletion, ((seq, pn, pc_, state), span_ids) in itertools.chain(
        ((False, g) for g in groups.items()),
        ((True, g) for g in del_groups.items()),
    ):
        base = enumerated.get((seq, pn, pc_, is_deletion))
        if base is None:
            base = enumerated[(seq, pn, pc_, is_deletion)] = [
                (form, placed, _residue_loss_molecule(form))
                for form, placed in enumerate_modforms(
                    seq, context=SiteContext(pn, pc_), return_origin=True, **kw_of[is_deletion]
                )
            ]
        g_target = (del_target if is_deletion else group_target)[(seq, pn, pc_, state)]
        route = (2 if not g_target else 0) + int(is_deletion)
        for form, placed, molecule in base:
            if state:
                form = replace(form, global_isotopes=state)
                if molecule is not None:
                    # per terminus, under the label (a labelled UNIMOD:822
                    # stays written; an N-terminal loss beside it does not)
                    molecule = _residue_loss_molecule(form)
            # written as the molecule it is: what a residue loss leaves,
            # never the loss (decision 126)
            spelled = form if molecule is None else molecule
            key = canonical_peptide_key(format_proforma(spelled), vocab=vocab)
            mkey = molecule_key(spelled, key)
            # A row's spelling is its best route's (below): a target span's
            # first, then one that writes no label that changes nothing
            # (``PEPTIDEK`` before ``<34S>PEPTIDEK``, a Met-loss form's
            # included: the Claude review of decision 125, L-1), then the
            # canonical key; deterministic, so the FASTA's order decides
            # nothing (H3).
            rank = (route, int(mkey != key), key)
            k = index_of.get(mkey)
            if k is None:
                k = index_of[mkey] = len(forms)
                forms.append(spelled)
                keys.append(key)
                mol_forms.append(spelled)
                best.append((rank, key, spelled))
            elif rank < best[k][0]:
                best[k] = (rank, key, spelled)
            for position, terminus, mod, origin in _placed_on_molecule(form, molecule, placed):
                for rule in rules_behind(origin[1]):
                    spelled_rows[(k, key, position, terminus, mod, origin[0], rule)] = None
            for iso in state:
                spelled_rows[(k, key, None, None, iso, "label", ",".join(state))] = None
            for si in span_ids:
                (del_edges if is_deletion else edges).append((si, k))
            if molecule is not None:
                loss_routes.append((is_deletion, span_ids, k, form))
    for k, (_rank, key, form) in enumerate(best):
        forms[k], keys[k] = form, key
    # A span reaches a molecule once, however many of its label states or
    # forms make it (a label that changes nothing, H3); the first form's
    # route is the one recorded below.
    edges = list(dict.fromkeys(edges))
    del_edges = list(dict.fromkeys(del_edges))
    # Each route through a residue loss whose spelling is not its row's: its
    # edge records the loss, which leaves the row's sequence (a span
    # MPEPTIDEK making PEPTIDEK through UNIMOD:765). One that cannot say so
    # is not recorded, and counted; until decision 126 a row could be
    # spelled through another loss ([UNIMOD:765]-MX beside XK-[UNIMOD:313]),
    # and now none is, so none is expected.
    edge_loss: dict[tuple[int, int], tuple[str | None, str | None]] = {}
    del_loss: dict[tuple[int, int], tuple[str | None, str | None]] = {}
    unrecorded: set[tuple[bool, int, int]] = set()
    for is_deletion, span_ids, k, form in loss_routes:
        if form.sequence == forms[k].sequence:
            continue
        n_loss, c_loss = _effective_losses(form)
        found = None
        for n, c in ((n_loss, None), (None, c_loss), (n_loss, c_loss)):
            if (n or c) and (n is None or n == n_loss) and (c is None or c == c_loss):
                if form.sequence[1 if n else 0 : len(form.sequence) - (1 if c else 0)] == forms[k].sequence:
                    found = (n, c)
                    break
        for si in span_ids:
            if found is None:
                unrecorded.add((is_deletion, si, k))
            else:
                (del_loss if is_deletion else edge_loss)[(si, k)] = found
    if unrecorded:
        edges = [(si, k) for si, k in edges if (False, si, k) not in unrecorded]
        del_edges = [(di, k) for di, k in del_edges if (True, di, k) not in unrecorded]
        counts["routes_unrecorded"] = len(unrecorded)
    del loss_routes, unrecorded
    mod_rows: dict[tuple[int, int | None, str | None, str, str, str | None], None] = {
        (k, *rest): None for (k, key, *rest) in spelled_rows if key == keys[k]
    }
    del spelled_rows, best

    # ── precursors ───────────────────────────────────────────────────
    masses = peptide_masses(forms, vocab=vocab).numpy() if forms else np.empty(0)
    charges = np.asarray(sorted(set(int(z) for z in s.charges)), dtype=np.int64)
    mz = (masses[:, None] + charges[None, :] * PROTON_MASS) / charges[None, :]
    in_range = (mz >= s.min_mz) & (mz <= s.max_mz)
    counts["peptidoforms_enumerated"] = len(forms)
    counts["peptidoforms_out_of_mz_range"] = int((~in_range.any(axis=1)).sum())

    # target vs decoy: a peptidoform is a decoy when every span making it is
    # from a decoy protein (a sequence a target protein also makes is a target)
    n_forms = len(forms)
    from_target = np.zeros(n_forms, dtype=bool)
    from_decoy_span = np.zeros(n_forms, dtype=bool)
    decoy_set_of = np.full(n_forms, np.iinfo(np.int16).max, dtype=np.int64)
    for si, k in edges:
        p = proteins[span_rows[si][0]]
        if p.is_decoy:
            from_decoy_span[k] = True
            decoy_set_of[k] = min(decoy_set_of[k], p.decoy_set)
        else:
            from_target[k] = True
    # A deletion of a target span is a hypothesis beside the targets, not a
    # decoy; one of a decoy protein's span is a decoy of its set. A form a
    # span makes is that span's peptide, not a deletion, whatever deletion
    # also makes it.
    from_target_deletion = np.zeros(n_forms, dtype=bool)
    from_decoy_deletion = np.zeros(n_forms, dtype=bool)
    for di, k in del_edges:
        p = proteins[span_rows[del_rows[di][0]][0]]
        if p.is_decoy:
            from_decoy_deletion[k] = True
            decoy_set_of[k] = min(decoy_set_of[k], p.decoy_set)
        else:
            from_target_deletion[k] = True
    # A target deletion that is a target's molecule is that target's row
    # already: the enumeration files every form under its molecule's key
    # (_MoleculeKeys: residue losses plain, a label that changes no atom
    # dropped), so a deletion and a span of one molecule meet there, its
    # deletion rows recorded on the target's (below), the target's spelling
    # primary. A label or a terminal modification that does change the
    # molecule keeps them apart (Codex's review of §2, M3 and M4; its second,
    # H5), and an I/L twin of a target, another molecule, is a row of its
    # own (PI, 2026-12-28, decision 114). The same in each decoy set's
    # namespace (the Claude review of decisions 113–116, boundaries F1 and
    # science F4). Until Codex's review at 21b0705 (H3) the deletions were
    # compared here a second time, by a key the enumeration did not use,
    # and a deletion went to the first owner the FASTA listed.
    hypothesis_pre = from_target | from_target_deletion
    owner_target = from_target
    owner_decoy = from_decoy_span & ~hypothesis_pre
    from_deletion = from_target_deletion & ~from_target
    # A deletion row onto the form it is: a route of that target (or of its
    # set's decoy), with the residue loss it was spelled through
    # (``del_loss``). A row whose deletion, less that loss, is not the
    # form's spelled sequence cannot say how it makes it: left out and
    # counted, as ``routes_unrecorded`` does for edges (decision 113; until
    # decision 126 a plain deletion PEPTIDK beside a target spelled
    # [UNIMOD:765]-MPEPTIDK was one, the target now written PEPTIDK).
    # ``deletions_equal_to_target`` counts the deletion forms with a route
    # recorded on a target (until the Claude review of decisions 113–116,
    # science F2b, also those whose every route went unrecorded).
    routed_target: set[int] = set()
    routed_decoy: set[int] = set()
    if s.deletions is not None and (
        (from_target_deletion & from_target).any() or (from_decoy_deletion & owner_decoy).any()
    ):
        kept_rows: list[tuple[int, int]] = []
        n_unrecorded = 0
        for di, k in del_edges:
            row_protein = proteins[span_rows[del_rows[di][0]][0]]
            t = k
            if row_protein.is_decoy:
                own = bool(owner_decoy[t]) and int(decoy_set_of[t]) == row_protein.decoy_set
            else:
                own = bool(owner_target[t])
            if not own:
                kept_rows.append((di, k))
                continue
            loss = del_loss.pop((di, k), None)
            n, c = loss if loss is not None else (None, None)
            dseq = del_rows[di][3]
            if dseq[1 if n else 0 : len(dseq) - (1 if c else 0)] == forms[t].sequence:
                if loss is not None:
                    del_loss[(di, t)] = loss
                kept_rows.append((di, t))
                (routed_decoy if row_protein.is_decoy else routed_target).add(k)
            else:
                n_unrecorded += 1
        if n_unrecorded:
            counts["routes_unrecorded"] = counts.get("routes_unrecorded", 0) + n_unrecorded
        del_edges = kept_rows
    if s.deletions is not None:
        # deletion molecules recorded as routes of a target (decision 113),
        # and of a decoy of their own set
        counts["deletions_equal_to_target"] = len(routed_target)
        counts["decoy_deletions_equal_to_decoy"] = len(routed_decoy)
    hypothesis = from_target | from_deletion
    decoy_deletion = from_decoy_deletion & ~hypothesis & ~from_decoy_span
    made = hypothesis | from_decoy_span | decoy_deletion
    # A reversed protein's peptide whose sequence is a target's (or a target
    # deletion's) is dropped, as a peptide-level decoy colliding with a
    # target is; one that is a target's form is the target's, and its decoy
    # protein loses it too (below). I and L apart (decision 117: until
    # 2026-12-28 an I/L twin of a target was dropped too, as one of its
    # masses and fragments; the PI: they give different fragment ions and
    # retention times, and decoys are judged by a predictor's).
    target_seqs = {sp.sequence for pi, sp in span_rows if not proteins[pi].is_decoy}
    target_seqs |= {mol_forms[k].sequence for k in np.flatnonzero(hypothesis)}
    # a decoy compared as the molecule it is (the tenth Claude review of §2,
    # boundaries F6)
    collides = np.array(
        [not hypothesis[k] and mol_forms[k].sequence in target_seqs for k in range(n_forms)], dtype=bool
    )
    keep_peptide = in_range.any(axis=1) & ~collides & made
    has_deletion = from_deletion | decoy_deletion

    # ── peptide-level decoys ─────────────────────────────────────────
    # Targets and deletions alike, in the order of their spelled keys, not
    # of the FASTA: of two targets that would give one decoy molecule, the
    # first here keeps it (Codex's review of §2 at 21b0705, H5).
    target_peptides = sorted((k for k in range(len(forms)) if keep_peptide[k] and hypothesis[k]), key=keys.__getitem__)
    decoy_peptides: list[tuple[Peptidoform, str, int, int, list[int]]] = []  # (form, key, target, set, order)
    # Settled by index, not in the order given: a set takes what an earlier
    # one made, so set 0 (the FDR's) must not depend on whether another was
    # listed first (the Claude review of decisions 117–120, science F4).
    peptide_sets = sorted((ds for ds in s.decoys if ds.level == "peptide"), key=lambda ds: ds.index)
    decoy_counts: list[dict[str, Any]] = []
    if peptide_sets:
        # A decoy is made from, compared as and spelled as the molecule it
        # is (_MoleculeKeys, the enumeration's own; every row, its target's
        # too, is written as its molecule since decision 126): the
        # method acts on a target's molecule, so a Met-loss form's decoy is
        # the decoy of the residues it keeps (Codex's review of §2 at
        # 21b0705, M1: ``[UNIMOD:765]-MAIQDEFK``, the molecule AIQDEFK, was
        # given FEDQIAK, not the twin of ALQDEFK's AFEDQLK), I/L classes are
        # its molecule's, and a decoy is written plainly, as a target is
        # wherever a span spells it so, at its molecule's place on its decoy
        # protein. Every made molecule's sequence is taken, and a decoy
        # whose molecule is a made one is dropped (the tenth Claude review
        # of §2, boundaries F6: with excision off, [UNIMOD:765]-MQEQEVER, a
        # decoy, beside the target QEQEVER; Codex's review at 21b0705, H2:
        # <34S>[UNIMOD:765]-MFEDQAK, the molecule FEDQAK once its label has
        # no sulfur left, beside the target FEDQAK; H5: two targets, A's
        # Met-loss form and B, whose decoys were one molecule, kept the one
        # the FASTA listed first).
        taken = {sp.sequence for _pi, sp in span_rows} | {d for _si, _p, _r, d in del_rows}
        taken |= {f.sequence for f in mol_forms}
        made_keys: set[str] = set(keys) | set(index_of)
        molecules = [forms[k] for k in target_peptides]
        for ds in peptide_sets:
            out = peptide_decoys(molecules, ds, taken=taken, key=lambda f: molecule_key(f))
            made_here = []
            for ti, decoy, order in zip(out.target, out.decoy, out.order, strict=True):
                key = canonical_peptide_key(format_proforma(decoy), vocab=vocab)
                mkey = molecule_key(decoy, key)
                if key in made_keys or mkey in made_keys:  # a made molecule, or another set made it already
                    continue
                made_keys.add(key)
                made_keys.add(mkey)
                made_here.append((decoy, key, target_peptides[ti], ds.index, order))
            # settled in the targets' key order, written in the table's
            decoy_peptides.extend(sorted(made_here, key=lambda d: d[2]))
            n_made = len(made_here)
            decoy_counts.append(
                {"set": ds.index, "method": ds.method, "seed": ds.seed, "made": n_made,
                 "fell_back": out.n_fallback, "dropped": out.n_dropped + (len(out.decoy) - n_made),
                 # I/L classes whose decoys are not all twins (decision 123);
                 # recorded where there are any, so a space with none keeps
                 # its record
                 **({"il_twins_split": out.n_il_split} if out.n_il_split else {})}
            )
    for ds in s.decoys:
        if ds.level == "protein":
            # Every form a decoy protein of the set makes in range: kept as
            # its decoy, or dropped as a target's (a target's sequence, or
            # the same form, which is the target's; until 2026-12-25 the second kind
            # was not counted, and kept its decoy protein: Codex's review of
            # §2, H2).
            in_set = (decoy_set_of == ds.index) & in_range.any(axis=1) & made
            decoy_counts.append(
                {"set": ds.index, "method": ds.method, "seed": ds.seed,
                 "made": int((in_set & keep_peptide & ~hypothesis).sum()),
                 "dropped": int((in_set & (collides | hypothesis)).sum())}
            )
    # Peptide-level decoys on decoy proteins. Each decoy takes the spans of
    # the target form it was made from (on target proteins), with its own
    # sequence, on that protein's decoy of its set (DECOY_<accession>,
    # DECOY<n>_<accession>, as protein-level sets are named), so a
    # protein-level FDR has a decoy population of proteins with the targets'
    # structure: a peptide shared by two proteins gives a decoy shared by
    # their decoys. Built from ``decoy_of`` at construction, the use the PI
    # allows ("building or subsetting the population"); nothing downstream
    # pairs on it. Until 2026-11-10 no peptide-level decoy had a protein, and
    # one whose target was filtered away was lost to subset_proteins.
    target_spans: dict[int, list[int]] = {}
    for si, k in edges:
        if keep_peptide[k] and not proteins[span_rows[si][0]].is_decoy:
            target_spans.setdefault(k, []).append(si)
    # A kept deletion's rows, each naming its parent span: a target
    # deletion's from target proteins, a reversed protein's deletion's from
    # its decoy protein. A form a span makes keeps none (it is that span's
    # peptide), and a hypothesis none from a decoy protein (a decoy protein's
    # deletion of the same form gives way to it, as decoys give way to
    # targets).
    kept_deletions: dict[tuple[int, int], None] = {}  # (deletion row, form index)
    deletion_rows_of: dict[int, list[int]] = {}  # form index → its kept deletion rows
    for di, k in del_edges:
        if not keep_peptide[k]:
            continue
        row_protein = proteins[span_rows[del_rows[di][0]][0]]
        on_decoy = row_protein.is_decoy
        # A target deletion's row also on a target it is (decision 113: a
        # route of that target, which a span spells first), and a decoy
        # deletion's on its set's decoy it is (boundaries F1).
        if ((from_deletion[k] or from_target[k]) and not on_decoy) or (
            on_decoy
            and (decoy_deletion[k] or (owner_decoy[k] and int(decoy_set_of[k]) == row_protein.decoy_set))
        ):
            if (di, k) not in kept_deletions:
                kept_deletions[(di, k)] = None
                deletion_rows_of.setdefault(k, []).append(di)
    decoy_protein_of: dict[tuple[int, int], int] = {}

    def decoy_protein(pi: int, ds_index: int) -> int:
        dp = decoy_protein_of.get((pi, ds_index))
        if dp is None:
            dp = decoy_protein_of[(pi, ds_index)] = len(proteins)
            prefix = "DECOY_" if ds_index == 0 else f"DECOY{ds_index}_"
            proteins.append(_Protein(f"{prefix}{proteins[pi].accession}", None, "", [], True, ds_index,
                                     proteins[pi].states))  # fmt: skip
        return dp

    decoy_spans: dict[tuple[int, int, int], tuple[Any, str]] = {}  # (decoy protein, start, end) → (span, sequence)
    decoy_edges: dict[tuple[int, int, int, int], None] = {}  # (decoy protein, start, end, decoy j)
    # A decoy of a deletion: its deletion's rows, each on the decoy protein
    # of its set made from the parent's protein, with no span (the parent's
    # coordinates are not the decoy's), so a protein subset keeps it by its
    # own edge and with its own parents (until 2026-12-25 it had no protein
    # and followed its deletion through ``decoy_of``: lost when the deletion
    # was, and kept with every parent when the deletion lost some; Codex's
    # review of §2, H3 and M2).
    decoy_deletion_rows: dict[tuple[int, int, int], None] = {}  # (decoy j, decoy protein, deletion row)
    for j, (form, _key, t, ds_index, _order) in enumerate(decoy_peptides):
        for si in dict.fromkeys(target_spans.get(t, [])):
            pi, sp = span_rows[si]
            dp = decoy_protein(pi, ds_index)
            n_loss, c_loss = edge_loss.get((si, t), (None, None))
            # at the molecule's own place in the protein: the span less the
            # residues its route's loss removes
            nt, ct = int(n_loss is not None), int(c_loss is not None)
            if nt or ct:
                sp = replace(sp, start=sp.start + nt, end=sp.end - ct)
            decoy_spans.setdefault((dp, sp.start, sp.end), (sp, form.sequence))
            decoy_edges[(dp, sp.start, sp.end, j)] = None
        for di in deletion_rows_of.get(t, ()):
            decoy_deletion_rows[(j, decoy_protein(span_rows[del_rows[di][0]][0], ds_index), di)] = None
    counts["decoy_proteins"] = len(proteins) - len(targets)
    _check_decoy_accessions(targets, proteins[len(targets):], counts)
    # Targets and decoys apart: the forms a reversed protein makes are decoys
    # too (until 2026-11-10 they were counted with the targets, and a
    # reverse-protein space showed no decoys at all).
    target_kept = keep_peptide & from_target
    deletion_kept = keep_peptide & from_deletion
    protein_decoys = keep_peptide & ~hypothesis
    n_target_precursors = int(in_range[target_kept].sum())
    n_deletion_precursors = int(in_range[deletion_kept].sum())
    n_decoy_precursors = int(in_range[protein_decoys].sum()) + sum(
        int(in_range[t].sum()) for _f, _k, t, _s, _o in decoy_peptides
    )
    counts["peptidoforms"] = int(target_kept.sum())
    counts["precursors"] = n_target_precursors
    counts["decoy_peptidoforms"] = int(protein_decoys.sum()) + len(decoy_peptides)
    counts["decoy_precursors"] = n_decoy_precursors
    counts["decoy_sets"] = sorted(decoy_counts, key=lambda d: d["set"])
    if s.deletions is not None:
        counts["deletion_peptidoforms"] = int(deletion_kept.sum())
        counts["deletion_precursors"] = n_deletion_precursors
        counts["decoy_deletion_peptidoforms"] = int((protein_decoys & has_deletion).sum()) + sum(
            1 for _f, _k, t, _s, _o in decoy_peptides if from_deletion[t]
        )
    total_precursors = n_target_precursors + n_deletion_precursors + n_decoy_precursors
    if s.max_precursors is not None and total_precursors > s.max_precursors:
        raise SearchSpaceBudgetError(
            f"the search space would hold {total_precursors:,} precursors ({n_target_precursors:,} from "
            f"{counts['peptidoforms']:,} target peptidoforms, "
            + (f"{n_deletion_precursors:,} from deletions, " if s.deletions is not None else "")
            + f"{n_decoy_precursors:,} decoys), over the budget "
            f"of {s.max_precursors:,}; narrow it or raise max_precursors"
        )
    if count_only:
        return counts

    # ── tables ───────────────────────────────────────────────────────
    protein_ids = content_ids([canonical_protein_key(p.accession) for p in proteins]).to_numpy()
    kept = np.flatnonzero(keep_peptide)
    new_index = np.full(len(forms), -1, dtype=np.int64)
    new_index[kept] = np.arange(kept.size)
    pep_keys = [keys[k] for k in kept] + [key for _f, key, _t, _s, _o in decoy_peptides]
    pep_forms = [forms[k] for k in kept] + [f for f, _k, _t, _s, _o in decoy_peptides]
    peptide_ids = content_ids(pep_keys).to_numpy()
    n_kept = kept.size
    target_id_of = {int(k): int(peptide_ids[new_index[k]]) for k in kept}
    is_decoy = np.concatenate([~hypothesis[kept], np.ones(len(decoy_peptides), dtype=bool)])
    decoy_of = [None] * n_kept + [target_id_of[t] for _f, _k, t, _s, _o in decoy_peptides]
    decoy_set = [
        (None if hypothesis[k] else int(decoy_set_of[k])) for k in kept
    ] + [ds for _f, _k, _t, ds, _o in decoy_peptides]
    peptides = pa.table(
        {
            "peptide_id": pa.array(peptide_ids, pa.int64()),
            "sequence": pa.array([f.sequence for f in pep_forms], pa.string()),
            "modified_sequence": pa.array(pep_keys, pa.string()),
            "is_decoy": pa.array(is_decoy, pa.bool_()),
            "decoy_of": pa.array(decoy_of, pa.int64()),
            "decoy_set": pa.array(decoy_set, pa.int16()),
        }
    )

    # precursors: kept targets at their charges, then decoys at their targets'
    rows_k = np.concatenate([np.repeat(np.arange(n_kept), in_range[kept].sum(axis=1))]) if n_kept else np.empty(0, np.int64)
    z_k = np.broadcast_to(charges, in_range[kept].shape)[in_range[kept]] if n_kept else np.empty(0, np.int64)
    mz_k = mz[kept][in_range[kept]] if n_kept else np.empty(0)
    d_rows, d_z, d_mz = [], [], []
    for j, (_f, _k, t, _s, _o) in enumerate(decoy_peptides):
        mask = in_range[t]
        d_rows.append(np.full(int(mask.sum()), n_kept + j, dtype=np.int64))
        d_z.append(charges[mask])
        d_mz.append(mz[t][mask])
    prec_rows = np.concatenate([rows_k, *d_rows]).astype(np.int64)
    prec_z = np.concatenate([z_k, *d_z]).astype(np.int64)
    prec_mz = np.concatenate([mz_k, *d_mz]).astype(np.float64)
    precursor_ids = content_ids([f"{pep_keys[r]}/{z}" for r, z in zip(prec_rows.tolist(), prec_z.tolist(), strict=True)])
    precursors = pa.table(
        {
            "precursor_id": precursor_ids,
            "peptide_id": pa.array(peptide_ids[prec_rows], pa.int64()),
            "charge": pa.array(prec_z, pa.int32()),
            "precursor_mz": pa.array(prec_mz, pa.float64()),
            "rt_predicted": pa.array(np.full(prec_rows.size, -1.0)),
            "ccs_predicted": pa.array(np.full(prec_rows.size, -1.0)),
        }
    )

    # spans that make a kept peptidoform, and their edges. A target's (or a
    # target deletion's) form that a decoy protein also makes is the
    # target's alone: its decoy protein does not claim it (until 2026-12-25
    # it kept the edge, so a target sat on a decoy protein, a protein subset
    # kept it by that protein, and a .dlib said so; Codex's review of §2, H2).
    # (span, form index); the form's row is new_index[k], and its edge's
    # loss is keyed by the form (until this round's own check, the loss
    # was looked up by the row's index, which another form's dropped row
    # shifts: 2,525,549 human peptides built with spans whose edge said no
    # loss, refused by the validator)
    kept_edges = [
        (si, k) for si, k in edges if keep_peptide[k] and not (hypothesis[k] and proteins[span_rows[si][0]].is_decoy)
    ]
    used_spans = sorted({si for si, _ in kept_edges} | {del_rows[di][0] for di, _ in kept_deletions})
    # Target (and protein-level decoy) spans, then the peptide-level decoys'
    # spans on their decoy proteins: (protein index, span, its sequence).
    span_list = [(span_rows[si][0], span_rows[si][1], span_rows[si][1].sequence) for si in used_spans]
    span_list += [(dp, sp, sequence) for (dp, _s, _e), (sp, sequence) in decoy_spans.items()]
    peptide_spans = pa.table(
        {
            "protein_id": pa.array(protein_ids[[p for p, _, _ in span_list]] if span_list else [], pa.int64()),
            "start": pa.array([sp.start for _, sp, _ in span_list], pa.int32()),
            "end": pa.array([sp.end for _, sp, _ in span_list], pa.int32()),
            "sequence": pa.array([seq for _, _, seq in span_list], pa.string()),
            "missed_cleavages": pa.array([sp.n_missed for _, sp, _ in span_list], pa.int16()),
            "n_term": pa.array([sp.n_term for _, sp, _ in span_list], pa.string()),
            "c_term": pa.array([sp.c_term for _, sp, _ in span_list], pa.string()),
            "preceding": pa.array([sp.preceding for _, sp, _ in span_list], pa.string()),
            "following": pa.array([sp.following for _, sp, _ in span_list], pa.string()),
        }
    )
    # In key order, as Library.subset_precursors leaves them.
    peptide_spans = peptide_spans.take(
        pc.sort_indices(peptide_spans, sort_keys=[(k, "ascending") for k in ("protein_id", "start", "end")])
    )
    e_prot = [span_rows[si][0] for si, _ in kept_edges] + [dp for dp, _s, _e, _j in decoy_edges]
    e_start = [span_rows[si][1].start for si, _ in kept_edges] + [s_ for _dp, s_, _e, _j in decoy_edges]
    e_end = [span_rows[si][1].end for si, _ in kept_edges] + [e_ for _dp, _s, e_, _j in decoy_edges]
    e_pep = np.asarray(
        [int(new_index[k]) for _, k in kept_edges] + [n_kept + j for _dp, _s, _e, j in decoy_edges], dtype=np.int64
    )
    e_loss = [edge_loss.get(edge, (None, None)) for edge in kept_edges] + [(None, None)] * len(decoy_edges)
    span_peptide = pa.table(
        {
            "protein_id": pa.array(protein_ids[e_prot] if e_prot else [], pa.int64()),
            "start": pa.array(e_start, pa.int32()),
            "end": pa.array(e_end, pa.int32()),
            "peptide_id": pa.array(peptide_ids[e_pep] if e_prot else [], pa.int64()),
            "n_loss": pa.array([n for n, _c in e_loss], pa.string()),
            "c_loss": pa.array([c for _n, c in e_loss], pa.string()),
        }
    )
    peptide_deletions = _deletion_table(
        kept_deletions, decoy_deletion_rows, del_rows, span_rows, new_index, n_kept, protein_ids, peptide_ids,
        del_loss, [t for _f, _k, t, _s, _o in decoy_peptides],
    )
    with_span = peptide_deletions.filter(pc.is_valid(peptide_deletions.column("protein_id")))
    pairs = list(dict.fromkeys(zip(span_peptide.column("protein_id").to_pylist()
                                   + with_span.column("protein_id").to_pylist(),
                                   span_peptide.column("peptide_id").to_pylist()
                                   + with_span.column("peptide_id").to_pylist(), strict=True)))
    protein_peptide = pa.table(
        {
            "protein_id": pa.array([a for a, _ in pairs], pa.int64()),
            "peptide_id": pa.array([b for _, b in pairs], pa.int64()),
        }
    )

    # modifications: the kept targets', then each decoy's, its positions permuted
    by_peptide: dict[int, list[tuple]] = {}
    for row in mod_rows:
        by_peptide.setdefault(row[0], []).append(row)
    m_pep, m_pos, m_term, m_mod, m_origin, m_rule = [], [], [], [], [], []

    def emit(pid: int, rows: list[tuple], where: dict[int, int] | None) -> None:
        for _k, position, terminus, mod, origin, rule in rows:
            m_pep.append(pid)
            m_pos.append(where[position] if where is not None and position is not None else position)
            m_term.append(terminus)
            m_mod.append(mod)
            m_origin.append(origin)
            m_rule.append(rule)

    for k in kept:
        emit(int(peptide_ids[new_index[k]]), by_peptide.get(int(k), []), None)
    for j, (_f, _key, t, _s, order) in enumerate(decoy_peptides):
        # its target's rows, on the molecule both are written as
        where = {old: new for new, old in enumerate(order)}
        emit(int(peptide_ids[n_kept + j]), by_peptide.get(t, []), where)
    peptide_modifications = pa.table(
        {
            "peptide_id": pa.array(m_pep, pa.int64()),
            "position": pa.array(m_pos, pa.int32()),
            "terminus": pa.array(m_term, pa.string()),
            "modification": pa.array(m_mod, pa.string()),
            "origin": pa.array(m_origin, pa.string()),
            "rule": pa.array(m_rule, pa.string()),
        }
    )

    protein_table = pa.table(
        {
            "protein_id": pa.array(protein_ids, pa.int64()),
            "accession": pa.array([p.accession for p in proteins], pa.string()),
            "sequence": pa.array([p.sequence for p in proteins], pa.string()),
            "description": pa.array([p.description or None for p in proteins], pa.string()),
            "is_decoy": pa.array([p.is_decoy for p in proteins], pa.bool_()),
        }
    )
    counts["spans_used"] = len(used_spans)
    counts["decoy_spans"] = len(decoy_spans)
    metadata = {
        ID_SCHEME_METADATA_KEY: ID_SCHEME,
        SEARCH_SPACE_METADATA_KEY: {
            "layout": SEARCH_SPACE_LAYOUT,
            **({"revisions": revisions} if (revisions := search_space_revisions(s)) else {}),
            "settings": s.as_dict(),
            "inputs": inputs,
            "counts": counts,
            "vocab_size": len(vocab),
        },
    }
    if (experimental := experimental_record(s, vocab)) is not None:
        metadata[EXPERIMENTAL_METADATA_KEY] = experimental
    return Library(
        proteins=protein_table,
        peptides=peptides,
        precursors=precursors,
        fragments=LIBRARY_FRAGMENT_TABLE.empty_table(),
        protein_peptide=protein_peptide,
        metadata_extras=metadata,
        peptide_spans=peptide_spans,
        span_peptide=span_peptide,
        peptide_modifications=peptide_modifications,
        peptide_deletions=peptide_deletions,
    )


def _deletion_table(
    kept: Mapping[tuple[int, int], None],
    decoy_rows: Mapping[tuple[int, int, int], None],
    del_rows: Sequence[tuple[int, int, int, str]],
    span_rows: Sequence[tuple[int, Any]],
    new_index: np.ndarray,
    n_kept: int,
    protein_ids: np.ndarray,
    peptide_ids: np.ndarray,
    del_loss: Mapping[tuple[int, int], tuple[str | None, str | None]],
    decoy_targets: Sequence[int],
) -> pa.Table:
    """``PEPTIDE_DELETION_TABLE``: a row per kept (deletion peptidoform,
    parent span, run), then a row per (decoy made from a deletion, its
    deletion's row) on the decoy protein of the parent's protein, with no
    span (its parent's coordinates are not the decoy's), with its route's
    residue losses (``decoy_targets``: each decoy's target, whose rows are
    keyed by its form). Sorted by (protein, start,
    end, peptide, parent, position), rows without a span last."""
    rows: dict[tuple, None] = {}
    for di, k in kept:
        si, position, run, _dseq = del_rows[di]
        pi, sp = span_rows[si]
        rows[(int(peptide_ids[new_index[k]]), int(protein_ids[pi]), sp.start, sp.end, sp.sequence, position, run,
              *del_loss.get((di, k), (None, None)))] = None  # fmt: skip
    for j, dp, di in decoy_rows:
        si, position, run, _dseq = del_rows[di]
        rows[(int(peptide_ids[n_kept + j]), int(protein_ids[dp]), None, None, span_rows[si][1].sequence, position, run,
              *del_loss.get((di, decoy_targets[j]), (None, None)))] = None  # fmt: skip
    columns = list(zip(*rows, strict=True)) if rows else [[] for _ in range(9)]
    pep, prot, start, end, parent, position, run, n_loss, c_loss = columns
    table = pa.table(
        {
            "peptide_id": pa.array(pep, pa.int64()),
            "protein_id": pa.array(prot, pa.int64()),
            "start": pa.array(start, pa.int32()),
            "end": pa.array(end, pa.int32()),
            "parent_sequence": pa.array(parent, pa.string()),
            "position": pa.array(position, pa.int32()),
            "run_length": pa.array(run, pa.int32()),
            "residue": pa.array([seq[i] for seq, i in zip(parent, position, strict=True)], pa.string()),
            "n_loss": pa.array(n_loss, pa.string()),
            "c_loss": pa.array(c_loss, pa.string()),
        },
        schema=PEPTIDE_DELETION_TABLE,
    )
    order = pc.sort_indices(
        table,
        sort_keys=[(c, "ascending") for c in ("protein_id", "start", "end", "peptide_id", "parent_sequence", "position")],
        null_placement="at_end",
    )
    return table.take(order)


def count_search_space(
    fastas: Sequence[str | Path], settings: SearchSpaceSettings | None = None, *, vocab: ModVocab = UNIMOD
) -> dict[str, Any]:
    """The counts per stage :func:`build_search_space` would give, with no
    tables built. Budgets apply."""
    out = build_search_space(fastas, settings, vocab=vocab, count_only=True)
    assert isinstance(out, dict)
    return out


def rules_from_mapping(
    fixed: Mapping[str, str] | None,
    variable: Mapping[str, str | Sequence[str]] | None,
    *,
    vocab: ModVocab = UNIMOD,
) -> tuple[ModRule, ...]:
    """Rules from ``enumerate_modforms``-style ``{site: key}`` mappings."""
    rules: list[ModRule] = []
    for site, key in (fixed or {}).items():
        mod = vocab[key]
        rules.append(ModRule(mod.id, (site,), "fixed", None, f"{key}@{site}"))
    for site, keys in (variable or {}).items():
        for key in (keys,) if isinstance(keys, str) else keys:
            mod = vocab[key]
            rules.append(ModRule(mod.id, (site,), "variable", None, f"{key}@{site}"))
    return tuple(rules)
