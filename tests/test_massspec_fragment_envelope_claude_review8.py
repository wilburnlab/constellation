"""The eighth Claude review of ladder-evidence §1.3 (0e93656): each fix with
a test that fails on that commit, unless marked a pin.

G1 / R-1: the chemistry check's stamps of a custom registration are its
content, not its identity and torch's version counter. S-1: a depleted
global label is refused in core (interim, until the follow-up PR that models
a label as reweighted natural abundance). S-2 / G4: one global label an
element. G5: a peptide's summed heavy-atom count fits its int32. G6: one
test of a whole number in ``core.chem``. T-1..T-3: tests the review found
passing on wrong code."""

from __future__ import annotations

import dataclasses

import numpy as np
import pyarrow as pa
import pytest
import torch

from constellation.core.chem.composition import Composition
from constellation.core.chem import elements as _elements
from constellation.core.chem.elements import ELEMENTS
from constellation.core.chem.modifications import UNIMOD, Modification
from constellation.core.sequence import proforma as P
from constellation.core.sequence.protein import (
    heavy_atom_compositions,
    labelled_compositions,
    natural_abundance_compositions,
    peptide_mass,
)
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.envelope import peptide_envelope
from constellation.massspec.peptide.ions import fragment_ladder
from constellation.massspec.peptide.neutral_losses import LOSS_REGISTRY, NeutralLoss
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep import queries as Q


def _targets(peptides) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _fresh_vocab(monkeypatch):
    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    return UNIMOD


def _fresh_losses(monkeypatch):
    monkeypatch.setattr(LOSS_REGISTRY, "_by_id", dict(LOSS_REGISTRY._by_id))
    return LOSS_REGISTRY


C = ELEMENTS.index("C")
O = ELEMENTS.index("O")


# ── G1 / R-1: a custom modification's content is what is stamped ──────


@pytest.mark.parametrize("route", ["numpy", "data", "setstate mass", "setstate aliases", "setstate name", "slot",
                                   "torch"])  # fmt: skip
def test_g1_a_custom_modification_changed_in_place_unverifies_the_plan(monkeypatch, route):
    """G1 / R-1: the stamps were the entry's identity and its counts'
    torch version, which an edit through ``counts.numpy()`` or
    ``counts.data`` does not bump, and ``__setstate__`` keeps the identity:
    the plan stayed verified, written and read back 6 Th off (485.74, a
    fresh compile 491.74), which 8042aa1's serialisation saw. ``slot`` (the
    counts replaced) and ``torch`` (an in-place torch op) were seen at
    0e93656 too: pins of the content stamp (T-3)."""
    vocab = _fresh_vocab(monkeypatch)
    mod = vocab.register_custom("CUSTOM:R8_M", "R8Mod", Composition.from_formula("C2H2O"), aliases=("R8m",))
    plan = compile_queries(_targets([("PEPTIDEK[R8m]", 2)]), levels=[1])
    assert plan.verified
    counts = mod.delta_composition.counts
    if route == "numpy":
        counts.numpy()[C] += 1
    elif route == "data":
        counts.data[C] += 1
    elif route == "setstate mass":
        state = [getattr(mod, f.name) for f in dataclasses.fields(mod)]
        state[[f.name for f in dataclasses.fields(mod)].index("mass_override")] = mod.delta_composition.mass + 5.0
        mod.__setstate__(tuple(state))
    elif route == "setstate aliases":
        state = [getattr(mod, f.name) for f in dataclasses.fields(mod)]
        state[[f.name for f in dataclasses.fields(mod)].index("aliases")] = ("R8other",)
        mod.__setstate__(tuple(state))
    elif route == "setstate name":
        # a name no table holds: what the serialisation recorded, and the
        # stamp too (names[2]), though no name resolves otherwise
        state = [getattr(mod, f.name) for f in dataclasses.fields(mod)]
        state[[f.name for f in dataclasses.fields(mod)].index("name")] = "R8Renamed"
        mod.__setstate__(tuple(state))
    elif route == "slot":
        new = counts.clone()
        new[C] += 1
        object.__setattr__(mod.delta_composition, "counts", new)
    else:
        counts[C] += 1
    assert not plan.verified
    if route not in ("setstate aliases", "setstate name"):  # its names still resolve as they did
        with pytest.raises(ValueError, match="not what its queries give"):
            plan.write(_tmp(monkeypatch))


def _tmp(monkeypatch) -> str:
    import tempfile

    return tempfile.mkdtemp(prefix="r8-")


def test_g1_an_unchanged_registration_keeps_the_plan_verified(monkeypatch):
    """Pin: content stamps do not unverify a plan whose chemistry did not
    change (a stamp made again, a take, an edit undone)."""
    vocab = _fresh_vocab(monkeypatch)
    mod = vocab.register_custom("CUSTOM:R8_K", "R8Keep", Composition.from_formula("C2H2O"), aliases=("R8k",))
    plan = compile_queries(_targets([("PEPTIDEK[R8k]", 2), ("PEPTIDER", 2)]), levels=[1])
    assert plan.verified and plan.take(np.arange(1)).verified
    mod.delta_composition.counts.numpy()[C] += 1
    assert not plan.verified
    mod.delta_composition.counts.numpy()[C] -= 1
    assert plan.verified


# ── G1 / R-1: a custom neutral loss alike ─────────────────────────────


def _loss_plan(registry, *, triggers=()):
    loss = registry.register_custom("CUSTOM_R8_LOSS", Composition.from_formula("H2O"), triggering_residues=triggers)
    settings = ChannelSettings(neutral_losses=("CUSTOM_R8_LOSS",), max_fragment_charge=1)
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=settings)
    assert plan.verified and (plan.fragments.loss > 0).any()
    return loss, plan


@pytest.mark.parametrize("route", ["numpy", "data", "torch"])
def test_g1_a_custom_loss_edited_in_place_unverifies_the_plan(monkeypatch, route):
    """R-1 for a loss: H2O edited to H2O2 through ``numpy()`` kept the plan
    verified, read back at 80.05 against a recompiled 64.05. ``torch`` was
    seen at 0e93656: a pin (T-3: no test covered a custom loss)."""
    loss, plan = _loss_plan(_fresh_losses(monkeypatch))
    counts = loss.delta_composition.counts
    if route == "numpy":
        counts.numpy()[O] += 1
    elif route == "data":
        counts.data[O] += 1
    else:
        counts[O] += 1
    assert not plan.verified
    with pytest.raises(ValueError, match="not what its queries give"):
        plan.write(_tmp(monkeypatch))


def test_g1_a_custom_loss_s_triggers_set_again_unverify_the_plan(monkeypatch):
    """G1: a custom loss's triggers changed through ``__setstate__`` (E to
    K) kept the plan verified with 26 fragment channels where a fresh
    compile gives 21."""
    loss, plan = _loss_plan(_fresh_losses(monkeypatch), triggers=("E",))
    state = list(loss.__getstate__())
    state[[f.name for f in dataclasses.fields(loss)].index("triggering_residues")] = frozenset("K")
    loss.__setstate__(state)
    assert not plan.verified


def test_g1_a_loss_put_in_its_place_at_the_same_id_is_seen(monkeypatch):
    """G1: a loss replaced by one sharing its composition, at a reused
    ``id()``, was the same stamp (identities and version alike). Every
    ``id`` made one here, as a reused address would make it."""
    registry = _fresh_losses(monkeypatch)
    loss, plan = _loss_plan(registry, triggers=("E",))
    monkeypatch.setattr(Q, "id", lambda obj: 1, raising=False)
    assert plan.verified
    dict.__setitem__(registry._by_id, loss.id, dataclasses.replace(loss, triggering_residues=frozenset("K")))
    assert not plan.verified


def test_g1_a_custom_loss_is_kept_alive_while_stamped(monkeypatch):
    """G1: losses were not kept alive (modifications were), so a replaced
    loss's ``id()`` could be given to its replacement."""
    import gc

    registry = _fresh_losses(monkeypatch)
    loss, plan = _loss_plan(registry)
    assert plan.verified
    ident = id(loss)
    dict.__setitem__(registry._by_id, loss.id, dataclasses.replace(loss))
    del loss
    gc.collect()
    assert any(id(entry[0]) == ident for entry in Q._CUSTOM_NAMES.values())


# ── S-1: a depleted global label is refused in core (interim) ─────────


_DEPLETED = ["<12C>", "<32S>", "<14N>", "<16O>", "<1H>", "<80Se>", "<56Fe>"]
_TWICE = ["<13C><13C>", "<D><2H>", "<D><T>", "<15N><15N>", "<13C><12C>", "<12C><13C>", "<2H><D>"]


def _entry_points():
    return {
        "mass": lambda pf: peptide_mass(pf),
        "labelled": lambda pf: labelled_compositions([pf]),
        "natural": lambda pf: natural_abundance_compositions([pf]),
        "envelope": lambda pf: peptide_envelope(pf, charge=2, n_peaks=3),
        "ladder": lambda pf: fragment_ladder(pf),
        "compile": lambda pf: compile_queries(_targets([(P.format_proforma(pf), 2)]), levels=[1]),
    }


@pytest.mark.parametrize("entry", sorted(_entry_points()))
@pytest.mark.parametrize("label", _DEPLETED)
def test_s1_a_depleted_global_label_is_refused_everywhere(label, entry):
    """S-1: ``<12C>`` was modelled as 100 % pure whatever the enrichment
    (M+1 0.043 where 99 % ¹²C gives 0.278): its impurity is heavier than
    it, which no label path models. Refused at every entry point, until the
    follow-up PR that models a label as reweighted natural abundance (after
    the ladder-evidence stack)."""
    pf = P.parse_proforma(f"{label}PEPTIDEK")
    with pytest.raises(ValueError, match="not heavier than"):
        _entry_points()[entry](pf)


@pytest.mark.parametrize("entry", sorted(_entry_points()))
@pytest.mark.parametrize("labels", _TWICE)
def test_s2_two_global_labels_of_one_element_are_refused_everywhere(labels, entry):
    """S-2 / G4: each label shifted every atom of its element once more
    (``<13C><13C>PEPTIDEK`` at 504.87, not 484.80; ``<D><2H>`` at 530.14),
    and ``<13C><12C>`` was read as ¹³C."""
    pf = P.parse_proforma(f"{labels}PEPTIDEK")
    with pytest.raises(ValueError, match="both name"):
        _entry_points()[entry](pf)


def test_s1_an_isotope_that_does_not_exist_is_a_value_error():
    """``<99C>`` raised ``KeyError``."""
    with pytest.raises(ValueError, match="names no isotope"):
        peptide_mass(P.parse_proforma("<99C>PEPTIDEK"))


@pytest.mark.parametrize("labels", ["<13C>", "<15N>", "<13C><15N>", "<D>", "<18O>", "<34S>", "<13C><15N><18O>"])
def test_s1_heavy_global_labels_are_as_they_were(labels):
    """Pin: one heavy label an element is taken, its mass unchanged."""
    pf = P.parse_proforma(f"{labels}PEPTIDEMK")
    assert peptide_mass(pf) > peptide_mass(P.parse_proforma("PEPTIDEMK"))
    compile_queries(_targets([(f"{labels}PEPTIDEMK", 2)]), levels=[1])


# ── G5: a peptide's summed heavy-atom count fits its int32 ────────────


def test_g5_a_summed_heavy_atom_count_beyond_int32_is_refused(monkeypatch):
    """G5: two modifications of 1.2·10⁹ ¹³C each, each within the bound,
    were counted as −1,894,967,296 by ``heavy_atom_compositions``."""
    vocab = _fresh_vocab(monkeypatch)
    n = 1_200_000_000
    comp = Composition.from_formula("H2")
    mass = comp.mass + n * (ELEMENTS["C"].isotope_mass(13) - ELEMENTS["C"].monoisotopic_mass)
    vocab.register_custom("CUSTOM:R8_BIG", "R8Big", comp, aliases=("R8big",), mass_override=mass,
                          heavy_atoms={"13C": n})  # fmt: skip
    one = heavy_atom_compositions([P.parse_proforma("PEPK[R8big]")])
    assert int(one[0, C]) == n
    with pytest.raises(ValueError, match="does not fit an int32"):
        heavy_atom_compositions([P.parse_proforma("PEPK[R8big]K[R8big]")])


# ── G6: one test of a whole number ────────────────────────────────────


@pytest.mark.parametrize("count", [torch.tensor(5.9), torch.tensor(True), torch.tensor([5, 6]), np.array([5])])
def test_g6_a_count_that_is_no_whole_number_is_refused(count):
    """G6: ``getattr(dtype, "kind", "") in "iu"`` took a torch scalar (its
    dtype has no ``kind``): ``torch.tensor(5.9)`` was counted as 5 and
    ``torch.tensor(True)`` as 1."""
    comp = Composition.from_formula("C2")
    with pytest.raises(ValueError, match="not a whole number"):
        Modification(id="CUSTOM:R8_C", name="R8C", delta_composition=comp, heavy_atoms={"13C": count},
                     mass_override=comp.mass + 5 * 1.00335483507)  # fmt: skip


@pytest.mark.parametrize("count", [torch.tensor(2), np.int64(2), np.array(2), 2])
def test_g6_whole_number_counts_of_every_kind_are_taken(count):
    """Pin: a whole number is a count however it is held."""
    comp = Composition.from_formula("C2")
    mod = Modification(id="CUSTOM:R8_W", name="R8W", delta_composition=comp, heavy_atoms={"13C": count},
                       mass_override=comp.mass + 2 * (ELEMENTS["C"].isotope_mass(13) - ELEMENTS["C"].monoisotopic_mass))  # fmt: skip
    assert dict(mod.heavy_atoms) == {"13C": 2}


@pytest.mark.parametrize("value", [10**400, np.array([13]), torch.tensor([13, 14]), torch.tensor(13.5), np.bool_(True),
                                   torch.tensor(True), object()])  # fmt: skip
def test_g6_is_heavy_isotope_is_false_for_what_is_no_mass_number(value):
    """G6: ``is_heavy_isotope`` raised ``OverflowError`` for 10**400,
    ``TypeError`` for ``np.array([13])`` and ``ValueError`` for
    ``torch.tensor([13, 14])``, where its docstring calls anything else not
    heavy."""
    assert ELEMENTS["C"].is_heavy_isotope(value) is False


@pytest.mark.parametrize("value, want", [(13, 13), (np.int32(13), 13), (np.array(13), 13), (torch.tensor(13), 13),
                                         (13.0, None), (True, None), ("13", None), (torch.tensor(13.0), None)])  # fmt: skip
def test_g6_whole_number(value, want):
    """``core.chem.elements.whole_number``: the one test (new)."""
    assert _elements.whole_number(value) == want


@pytest.mark.parametrize("value", [13, 13.0, np.int64(13), torch.tensor(13), torch.tensor(13.0)])
def test_g6_a_whole_mass_number_is_heavy_as_it_was(value):
    """Pin: ¹³C named any way a whole number is held is heavy."""
    assert ELEMENTS["C"].is_heavy_isotope(value) is True


# ── the revision ──────────────────────────────────────────────────────


def test_the_chemistry_revision_is_six():
    """What compiles changed (depleted and repeated global labels refused),
    so plans written under 5 are compiled again."""
    assert Q.CHEMISTRY_REVISION == 6


def test_a_revision_5_plan_is_refused(tmp_path):
    """A plan stamped under revision 5 is refused, to be compiled again."""
    import pyarrow.parquet as pq

    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1])
    plan.write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    meta[Q._CHEMISTRY_KEY] = b"5"
    meta[Q._DIGEST_KEY] = Q._plan_digest(pq.read_table(tmp_path / "p" / "queries.parquet"),
                                         table.replace_schema_metadata(meta), meta).encode()  # fmt: skip
    pq.write_table(table.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="revision 5"):
        Q.QueryPlan.read(tmp_path / "p")
