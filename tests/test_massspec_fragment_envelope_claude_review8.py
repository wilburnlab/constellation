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
import json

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
from test_massspec_fragment_abundance import predicted  # noqa: F401  (a fixture)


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
    so plans written under 5 are compiled again (at least six: 7 since
    Codex's review of §1.3 or the merge of §2 with PR B, 8 since both)."""
    assert Q.CHEMISTRY_REVISION >= 6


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


# ── Decision 88: a plan's loss channels re-verified against their triggers ──


_LOSS = "CUSTOM_R8_RULES"
_PEP = [("PEPTIDEK", 2), ("SAMPLER", 2)]


def _rule_plan(registry, triggers, **compile):
    registry.register_custom(_LOSS, Composition.from_formula("CH4O"), triggering_residues=tuple(triggers))
    settings = ChannelSettings(**{"neutral_losses": (_LOSS,), "max_fragment_charge": 1, **compile.pop("settings", {})})
    peptides = compile.pop("peptides", _PEP)
    return compile_queries(_targets(peptides), levels=[2], channels=settings, **compile), settings


def _new_process(monkeypatch, triggers):
    """The registry a later process (a kernel restarted, a worker) holds when
    its code registers the loss with ``triggers``: ``register_custom``
    refuses an id it already holds, so a cell run again cannot change one."""
    monkeypatch.setattr(LOSS_REGISTRY, "_by_id", {k: v for k, v in LOSS_REGISTRY._by_id.items() if k != _LOSS})
    LOSS_REGISTRY.register_custom(_LOSS, Composition.from_formula("CH4O"), triggering_residues=tuple(triggers))
    return LOSS_REGISTRY


@pytest.mark.parametrize("before, after", [("E", "K"), ("K", "E"), ("K", "EK"), ("E", "S"), ("EK", "K")])
def test_d88_a_plan_read_under_other_triggers_is_refused(monkeypatch, tmp_path, before, after):
    """Decision 88: a plan written while the loss's triggers were ``before``
    was read where they are ``after`` as verified, its chemistry digest
    differing and its values verified against every loss at every bond: 26
    channels where a compile now gives 21, 21 where it gives 26, 21 where
    it gives 27."""
    plan, settings = _rule_plan(_fresh_losses(monkeypatch), before)
    plan.write(tmp_path / "plan")
    _new_process(monkeypatch, after)
    fresh = compile_queries(_targets(_PEP), levels=[2], channels=settings)
    assert fresh.fragments.n != plan.fragments.n or not np.array_equal(fresh.fragments.mz, plan.fragments.mz)
    with pytest.raises(ValueError, match="license"):
        Q.QueryPlan.read(tmp_path / "plan")


@pytest.mark.parametrize("triggers", ["E", "K", "EK", ""])
def test_d88_a_plan_read_under_the_same_triggers_is_verified(monkeypatch, tmp_path, triggers):
    """Pin: the same triggers in another process read the plan verified, and
    as the tables it wrote (the rule check judges, never edits)."""
    plan, _ = _rule_plan(_fresh_losses(monkeypatch), triggers)
    plan.write(tmp_path / "plan")
    _new_process(monkeypatch, triggers)
    read = Q.QueryPlan.read(tmp_path / "plan")
    assert read.verified and np.array_equal(read.fragments.mz, plan.fragments.mz)


def _set_triggers(loss, triggers):
    state = list(loss.__getstate__())
    state[[f.name for f in dataclasses.fields(loss)].index("triggering_residues")] = frozenset(triggers)
    loss.__setstate__(state)


def test_d88_a_plan_whose_loss_triggers_were_set_again_is_not_written(monkeypatch, tmp_path):
    """Decision 88: triggers set again in this process unverified the plan
    (decision 80), and ``write`` verified it again by value and wrote it as
    verified with the old channels."""
    registry = _fresh_losses(monkeypatch)
    plan, _ = _rule_plan(registry, "E")
    _set_triggers(registry.get(_LOSS), "K")
    assert not plan.verified
    with pytest.raises(ValueError, match="license"):
        plan.write(tmp_path / "plan")


@pytest.mark.parametrize("layout", ["scan_major", "precursor_major"])
def test_d88_a_plan_whose_loss_triggers_were_set_again_is_not_swept(monkeypatch, tmp_path, layout):
    """Decision 88: a sweep verifies an unverified plan as ``write`` does, and
    swept it with the old channels."""
    from constellation.massspec.precursor_major import build_precursor_major

    from _massspec_fixtures import write_bundle, write_bundle_manifest
    from constellation.massspec.quant.chromatogram import XicTraceReducer
    from constellation.massspec.sweep.engine import SweepSettings, sweep

    registry = _fresh_losses(monkeypatch)
    plan, _ = _rule_plan(registry, "E")
    mz = np.sort(plan.fragments.mz)
    scans = [dict(scan=1, level=2, rt=1.0, mz=mz, intensity=np.full(mz.size, 500.0), isolation_lower=300.0,
                  isolation_upper=1000.0, precursor_mz=600.0, activation_type="hcd", scan_window_lower=50.0,
                  scan_window_upper=2000.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    if layout == "precursor_major":
        build_precursor_major(bundle)
    settings = SweepSettings(tolerances={2: (20.0, "ppm")})
    sweep(bundle, plan, settings, reducers=[XicTraceReducer()], layout=layout)
    _set_triggers(registry.get(_LOSS), "K")
    with pytest.raises(ValueError, match="license"):
        sweep(bundle, plan, settings, reducers=[XicTraceReducer()], layout=layout)


@pytest.mark.parametrize("compile", [
    dict(settings=dict(min_fragment_mz=500.0)),
    dict(settings=dict(precursor_exclusion_th=200.0)),
    dict(acquired_ranges=(450.0, 800.0)),
    dict(settings=dict(min_fragment_mz=300.0, precursor_exclusion_th=50.0), acquired_ranges=(200.0, 700.0)),
], ids=["min_mz", "near_precursor", "acquired", "all three"])  # fmt: skip
def test_d88_ions_the_compile_leaves_out_are_not_missing(monkeypatch, compile):
    """Pin: an ion its rule licenses that the compile leaves out (below
    ``min_fragment_mz``, near the precursor, outside the acquired range) is
    not counted missing when the plan is verified by value."""
    plan, _ = _rule_plan(_fresh_losses(monkeypatch), "EKSR", **compile)
    queries, channels = plan.to_tables()
    read = Q.QueryPlan.from_tables(queries, channels, plan.targets, envelope=plan.envelope.table())
    assert read.verified and read.fragments.n == plan.fragments.n


def test_d88_a_loss_the_compile_made_is_checked_where_it_was_left_out(monkeypatch):
    """A licensed ion left out of a plan's tables, inside the m/z its other
    channels span and for no reason the compile has, is missing."""
    plan, _ = _rule_plan(_fresh_losses(monkeypatch), "EKSR")
    queries, channels = plan.to_tables()
    kinds = channels.column("kind").to_numpy()
    lossy = np.flatnonzero((kinds == Q.FRAGMENTS) & (pa.compute.fill_null(channels.column("loss_id"), "")
                                                     .to_numpy(zero_copy_only=False) == _LOSS))  # fmt: skip
    mz = channels.column("mz_theoretical").to_numpy()
    q0 = channels.column("query").to_numpy() == channels.column("query").to_numpy()[lossy[0]]
    span = (mz[q0 & (kinds == Q.FRAGMENTS)].min(), mz[q0 & (kinds == Q.FRAGMENTS)].max())
    inner = [i for i in lossy if q0[i] and span[0] < mz[i] < span[1]]
    drop = np.ones(channels.num_rows, bool)
    drop[inner[0]] = False
    cut = channels.filter(pa.array(drop))
    # Each query's channels numbered 0, 1, ... again, as a writer would.
    query = cut.column("query").to_numpy()
    start = np.r_[0, np.flatnonzero(np.diff(query)) + 1]
    number = np.arange(query.size) - np.repeat(start, np.diff(np.r_[start, query.size]))
    cut = cut.set_column(cut.schema.get_field_index("channel"), "channel",
                         pa.array(number, cut.schema.field("channel").type))  # fmt: skip
    with pytest.raises(ValueError, match="lacks"):
        Q.QueryPlan.from_tables(queries, cut, plan.targets, envelope=plan.envelope.table())
    # Under ``top_fragments`` a licensed ion may be outside the top N, so it is
    # not missing (the same tables, settings saying top 1,000).
    meta = dict(cut.schema.metadata)
    meta[Q._SETTINGS_KEY] = json.dumps({**json.loads(meta[Q._SETTINGS_KEY]), "top_fragments": 1000}).encode()
    assert Q.QueryPlan.from_tables(queries, cut.replace_schema_metadata(meta), plan.targets,
                                   envelope=plan.envelope.table()).verified  # fmt: skip


class _UndescribedModelLosses:
    """An abundance source outside the share sources, whose model loss (H2O,
    at every bond) its description does not list."""

    ranks = False

    def model_losses(self):
        return ("H2O",)

    def abundance(self, ions):
        return np.ones(ions.mz.size)

    def describe(self):
        return {"source": "r8-undescribed"}


def test_d88_a_source_that_does_not_describe_its_model_losses_is_not_judged():
    """Pin: which of the settings' losses such a source placed by rule is not
    known, so none is held to the rules (H2O is at every bond here, where
    its rules license few)."""
    settings = ChannelSettings(neutral_losses=("H2O",), max_fragment_charge=1)
    plan = compile_queries(_targets(_PEP), levels=[2], channels=settings,
                           fragment_abundance=_UndescribedModelLosses())  # fmt: skip
    ruled = compile_queries(_targets(_PEP), levels=[2], channels=settings)
    assert plan.fragments.n > ruled.fragments.n
    queries, channels = plan.to_tables()
    assert Q.QueryPlan.from_tables(queries, channels, plan.targets, envelope=plan.envelope.table()).verified


def test_d88_a_fragment_charge_above_the_query_s_ceiling_is_not_missing(monkeypatch):
    """Pin: an ion of a charge the query's ceiling leaves out (a 2+
    precursor scored with 1+ fragments, ``for_scoring``) is not missing."""
    plan, _ = _rule_plan(_fresh_losses(monkeypatch), "EKSR",
                         settings=dict(max_fragment_charge=2, fragment_charge_below_precursor=1))  # fmt: skip
    assert int(plan.fragments.fragment_charge.max()) == 1
    queries, channels = plan.to_tables()
    assert Q.QueryPlan.from_tables(queries, channels, plan.targets, envelope=plan.envelope.table()).verified


@pytest.mark.parametrize("top", [None, 3])
def test_d88_a_library_s_model_losses_are_not_held_to_the_rules(request, top):
    """Pin: a loss a library's model names is placed at every bond, not by
    its rules, also when the settings name it; and under ``top_fragments``
    a licensed ion outside the top N is not missing."""
    from dataclasses import replace

    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.library.fragment_abundance import COVERAGE_KEY, LibraryFragments
    from constellation.massspec.peptide.ions import IonType, fragment_ladder_arrays_batch
    from constellation.massspec.quant.targets import targets_from_library

    library = request.getfixturevalue("predicted")
    row = library.precursors.to_pylist()[0]
    peptide = next(p for p in library.peptides.to_pylist() if p["peptide_id"] == row["peptide_id"])
    pf = parse_proforma(peptide["modified_sequence"])
    free = fragment_ladder_arrays_batch([pf], ion_types=(IonType.B, IonType.Y), max_fragment_charge=1,
                                        neutral_losses=("NH3",), loss_rules=False)  # fmt: skip
    ruled = fragment_ladder_arrays_batch([pf], ion_types=(IonType.B, IonType.Y), max_fragment_charge=1,
                                         neutral_losses=("NH3",))  # fmt: skip
    ruled_keys = set(zip(ruled.ion_type.tolist(), ruled.position.tolist(), ruled.loss.tolist()))
    pick = next(i for i in range(free.mz.size) if free.loss[i] > 0
                and (int(free.ion_type[i]), int(free.position[i]), int(free.loss[i])) not in ruled_keys)
    extra = pa.table({
        "precursor_id": pa.array([row["precursor_id"]], pa.int64()), "ion_type": pa.array([free.ion_type[pick]], pa.int8()),
        "position": pa.array([free.position[pick]], pa.int32()), "charge": pa.array([1], pa.int32()),
        "loss_id": ["NH3"], "mz_theoretical": [float(free.mz[pick])], "intensity_predicted": [0.75],
    })  # fmt: skip
    fragments = pa.concat_tables([library.fragments, extra], promote_options="default")
    coverage = {**library.metadata_extras[COVERAGE_KEY], "losses": ["NH3"]}
    lib = replace(library, fragments=fragments, metadata_extras={**library.metadata_extras, COVERAGE_KEY: coverage})
    settings = ChannelSettings(neutral_losses=("NH3", "H2O"), max_fragment_charge=1, top_fragments=top)
    plan = compile_queries(targets_from_library(lib).slice(0, 1), levels=[2], channels=settings,
                           fragment_abundance=LibraryFragments.from_library(lib))  # fmt: skip
    names = [None, *plan.fragments.loss_ids]
    if top is None:
        assert (int(free.ion_type[pick]), int(free.position[pick]), "NH3") in {
            (int(t), int(p), names[int(k)]) for t, p, k in zip(plan.fragments.ion_type, plan.fragments.position,
                                                               plan.fragments.loss)}  # fmt: skip
    queries, channels = plan.to_tables()
    assert Q.QueryPlan.from_tables(queries, channels, plan.targets, envelope=plan.envelope.table()).verified


@pytest.mark.parametrize("before, after", [("E", "K"), ("K", "EK")])
def test_d88_a_plan_with_fragment_isotopes_read_under_other_triggers_is_refused(monkeypatch, tmp_path, before,
                                                                                after):  # fmt: skip
    """Decision 88 where each ion has isotope channels: only its M0 is the
    ion, so its M+1 and M+2 neither license nor stand in for a missing ion: one peptide, whose
    loss channels kept under K are fewer than E and K license, and more with their isotopes."""
    plan, _ = _rule_plan(_fresh_losses(monkeypatch), before, settings=dict(fragment_isotopes=3),
                         peptides=[("PEPTIDEK", 2)])  # fmt: skip
    plan.write(tmp_path / "plan")
    _new_process(monkeypatch, after)
    with pytest.raises(ValueError, match="license"):
        Q.QueryPlan.read(tmp_path / "plan")
