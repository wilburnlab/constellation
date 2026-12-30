"""Codex's review of §1.3 (2026-12-28, at 5a2cfb7): H2, H3, M1–M5, L1–L3
and the two further observations, each with a test that fails on 5a2cfb7
(a pin says so where it holds the code as it was). H1 (a caller's buffer
behind an Arrow string column rewritten in place) is recorded under
decision 59, not guarded: an Arrow buffer is immutable by contract."""

from __future__ import annotations

import dataclasses
import tracemalloc
import warnings

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from constellation.core.chem.composition import Composition
from constellation.core.chem.elements import ELEMENTS, ISOTOPE_MASS_DIFF
from constellation.core.chem.modifications import UNIMOD, Modification
from constellation.core.sequence.proforma import parse_proforma
from constellation.massspec.peptide import fragment_envelope as FE
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.chromatogram import OutdatedXicError, load_xic, save_xic
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE, XIC_TRACE_SCHEMA_VERSION, XIC_TRACE_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep import queries as Q
from constellation.massspec.sweep.evidence import possible_channels
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.shadows import ShadowSettings, isotope_bounds

BROMO = "G[Formula:C-2H-3N-1O-1Br]K"  # b1 is one bromine atom: M+0 and M+2, never M+1


def _targets(peptides, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, **extra) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _fresh_vocab(monkeypatch):
    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    return UNIMOD


# ── H2: a mass override is the modification's own float ───────────────


def test_h2_a_mass_override_given_as_an_array_is_kept_as_a_float(monkeypatch):
    """H2: a 0-d NumPy mass override was kept as given, so the caller
    changing it changed the registration and the stamp a plan was verified
    under together: the plan stayed verified, taken, written and read back
    at 108.57 where a fresh compile gave 114.57."""
    vocab = _fresh_vocab(monkeypatch)
    mass = np.array(12.0)
    mod = vocab.register_custom("CUSTOM:CX_H2", "CxH2", Composition.from_formula("C"), mass_override=mass,
                                aliases=("CxH2m",))  # fmt: skip
    assert type(mod.mass_override) is float
    plan = compile_queries(_targets([("G[CxH2m]K", 2)]), levels=[1])
    before = float(plan.precursor_mz[0])
    mass[...] = 24.0
    assert mod.mass_override == 12.0
    assert plan.verified
    assert float(compile_queries(_targets([("G[CxH2m]K", 2)]), levels=[1]).precursor_mz[0]) == before


@pytest.mark.parametrize("given", ["12.0", b"12.0"])
def test_h2_a_mass_override_given_as_text_is_refused(given):
    """H2: text was taken (``float("12.0")`` passed the finiteness check)
    and kept as text, which the stamps then held."""
    with pytest.raises(ValueError, match="finite mass"):
        Modification(id="CUSTOM:CX_T", name="CxT", delta_composition=Composition.from_formula("C"),
                     mass_override=given)  # fmt: skip


def test_h2_a_mass_override_of_a_number_is_unchanged():
    """Pin: an ordinary mass override is the same float."""
    m = Modification(id="CUSTOM:CX_P", name="CxP", delta_composition=Composition.from_formula("C"), mass_override=12.5)
    assert m.mass_override == 12.5 and type(m.mass_override) is float


# ── L2: heavy atoms removed counted per element ───────────────────────


def test_l2_heavy_atoms_removed_are_counted_per_element():
    """L2: −1 ¹⁷O and −1 ¹⁸O were each checked against the one O the
    composition removes, and taken (−19.003 Da: two oxygens' worth)."""
    o = ELEMENTS["O"]
    with pytest.raises(ValueError, match="remove 2 heavy O"):
        Modification(id="CUSTOM:CX_L2", name="CxL2", delta_composition=Composition.from_formula("O-1"),
                     heavy_atoms={"17O": -1, "18O": -1},
                     mass_override=o.monoisotopic_mass - o.isotope_mass(17) - o.isotope_mass(18))  # fmt: skip


def test_l2_one_heavy_atom_removed_with_its_atom_is_taken():
    """Pin: −1 ¹⁸O with one O removed is taken."""
    o = ELEMENTS["O"]
    m = Modification(id="CUSTOM:CX_L2P", name="CxL2P", delta_composition=Composition.from_formula("O-1"),
                     heavy_atoms={"18O": -1}, mass_override=-o.isotope_mass(18))  # fmt: skip
    assert dict(m.heavy_atoms) == {"18O": -1}


# ── H3: a channel's m/z is finite and positive before it is verified ──


def test_h3_a_negative_fragment_mz_is_refused_at_compile_naming_its_target():
    """H3: ``G[Formula:C-5]K`` put b1 at m/z −1.97; the plan compiled,
    verified and swept with one worker, and was refused by the workers of
    two."""
    targets = _targets([("PEPTIDEK", 2), ("G[Formula:C-5]K", 2)])
    # Refused at compile, in every worker count: by this round's m/z check, or
    # earlier where §2's site-inventory check is merged (five carbons off a
    # glycine and its terminus, which hold two, is no molecule).
    with pytest.raises(ValueError, match=r"target 1: its fragment \(B ion, position 0.*finite and positive"
                                         r"|takes more \['C'\] off residue G1"):  # fmt: skip
        compile_queries(targets, levels=[2], channels=ChannelSettings(fragment_isotopes=2))


def test_h3_a_plan_built_with_a_negative_mz_is_refused():
    """H3: the constructor held channels to a finite m/z alone."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    mz = plan.fragments.mz.copy()
    mz[0] = -mz[0]
    with pytest.raises(ValueError, match="positive"):
        dataclasses.replace(plan, fragments=dataclasses.replace(plan.fragments, mz=mz))


# ── M1: each ion once; duplicate losses refused ───────────────────────


def _renumbered(channels: pa.Table) -> pa.Table:
    kind = channels.column("kind").to_numpy().astype(np.int64)
    query = channels.column("query").to_numpy().astype(np.int64)
    key = kind * (1 << 32) + query
    first = np.r_[True, key[1:] != key[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(key.size), 0))
    i = channels.schema.get_field_index("channel")
    return channels.set_column(i, channels.schema.field(i), pa.array((np.arange(key.size) - start).astype(np.int32)))


def _loss_plan():
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2],
                           channels=ChannelSettings(neutral_losses=("H2O", "NH3"), fragment_isotopes=2))  # fmt: skip
    q, c = plan.to_tables()
    return plan, q, c


def test_m1_a_duplicated_loss_block_in_place_of_a_missing_one_is_refused():
    """M1: two copies of y7⁺ − H₂O (and its M+1) in place of y7⁺ − NH₃
    kept the count of licensed losses, and the plan verified."""
    plan, q, c = _loss_plan()
    idx = np.arange(c.num_rows)
    a, b = np.flatnonzero(plan.fragments.loss)[::2][:2]
    idx[b:b + 2] = idx[a:a + 2]
    edited = c.take(idx).set_column(c.schema.get_field_index("channel"), c.schema.field("channel"), c["channel"])
    with pytest.raises(ValueError, match="more than once"):
        QueryPlan.from_tables(q, edited)


def test_m1_the_second_loss_missing_is_refused():
    """M1 (the mutant): the loss check held to its first rule loss alone
    passed every decision-88 test. An NH₃ block removed is refused."""
    plan, q, c = _loss_plan()
    loss_ids = c.column("loss_id").to_pylist()
    nh3 = [i for i, x in enumerate(loss_ids) if x == "NH3"][:2]
    keep = np.setdiff1d(np.arange(c.num_rows), nh3)
    with pytest.raises(ValueError, match="lacks a channel"):
        QueryPlan.from_tables(q, _renumbered(c.take(keep)))


def test_m1_the_first_loss_missing_is_refused():
    """Pin of the above for the first loss."""
    plan, q, c = _loss_plan()
    loss_ids = c.column("loss_id").to_pylist()
    h2o = [i for i, x in enumerate(loss_ids) if x == "H2O"][:2]
    keep = np.setdiff1d(np.arange(c.num_rows), h2o)
    with pytest.raises(ValueError, match="lacks a channel"):
        QueryPlan.from_tables(q, _renumbered(c.take(keep)))


def test_m1_a_plan_s_own_tables_are_verified():
    """Pin: the untouched tables read as verified."""
    plan, q, c = _loss_plan()
    assert QueryPlan.from_tables(q, c).verified


def test_m1_a_loss_named_twice_in_settings_is_refused():
    """M1: ``neutral_losses=("H2O", "H2O")`` compiled and verified."""
    with pytest.raises(ValueError, match="more than once"):
        ChannelSettings(neutral_losses=("H2O", "H2O"))


# ── M2: a trace of another version is extracted again ─────────────────


def _trace() -> pa.Table:
    return XIC_TRACE_TABLE.empty_table()


@pytest.mark.parametrize("metadata", [None, {b"schema_name": b"XICTrace", b"schema_version": b"3"}])
def test_m2_a_trace_of_another_version_or_none_is_refused(tmp_path, metadata):
    """M2: a trace without metadata was stamped with the current version
    and read (its m/z those of the code that wrote it: ``A[Formula:H-2]K``'s
    fragment 3.02 Da off); one of version 3 was read as it was."""
    path = tmp_path / "xic_trace.parquet"
    pq.write_table(_trace().replace_schema_metadata(metadata), path)
    with pytest.raises(OutdatedXicError, match="Extract it again"):
        load_xic(path)
    assert issubclass(OutdatedXicError, ValueError)


def test_m2_a_current_trace_is_read(tmp_path):
    """Pin: a trace of this version reads, bundle and bare file alike."""
    save_xic(_trace(), tmp_path / "xic")
    assert load_xic(tmp_path / "xic").schema.metadata[b"schema_version"] == str(XIC_TRACE_SCHEMA_VERSION).encode()
    pq.write_table(_trace(), tmp_path / "bare.parquet")
    assert load_xic(tmp_path / "bare.parquet").num_rows == 0


# ── M3: the evidence gate follows an isotope's structural support ─────


def _gate(sequence: str, lo_k: float, hi_k: float):
    plan = compile_queries(_targets([(sequence, 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3,
                                                                                           max_fragment_charge=1))
    f = plan.fragments
    pmz = float(plan.precursor_mz[0])
    ok = possible_channels(plan, f, np.arange(f.n), np.zeros(f.n, np.int64),
                           pmz + lo_k * ISOTOPE_MASS_DIFF / 2, pmz + hi_k * ISOTOPE_MASS_DIFF / 2)  # fmt: skip
    return {(IonType(int(f.ion_type[c])).name, int(f.isotope[c])): bool(ok[c]) for c in range(f.n)}


def test_m3_a_lone_bromine_s_m_plus_1_is_not_evidence():
    """M3: b1 of one bromine atom (M+0 0.507, M+1 exactly 0, M+2 0.493)
    passed the gate at M+1 in a window sending the whole envelope."""
    got = _gate(BROMO, 0, 6)
    assert got[("B", 1)] is False
    assert got[("B", 2)] is True


def test_m3_an_ion_whose_complement_skips_an_isotope_is_held_to_it():
    """M3, the complement: y1's complement is the bromine (0 or 2), so y1
    M+1 needs M+1 or M+3 sent; a window sending M+2 alone passed it (the
    run [1, 3] holds 2), and y1 M+2 in a window sending M+3 alone."""
    assert _gate(BROMO, 1.75, 2.25)[("Y", 1)] is False
    assert _gate(BROMO, 1.75, 2.25)[("Y", 2)] is True
    assert _gate(BROMO, 2.75, 3.25)[("Y", 2)] is False
    assert _gate(BROMO, 2.75, 3.25)[("Y", 1)] is True


def test_m3_an_ordinary_ion_is_judged_as_before():
    """Pin: a peptide's ions have no hole; every M+1 and M+2 passes a
    window sending the whole envelope."""
    got = _gate("PEPTIDEK", 0, 6)
    assert all(got.values())


def test_m3_support_and_gaps():
    """Pin of the parts: a bromine atom carries 0 or 2, sulfur 0, 1, 2 or
    4 (one atom) and every count with a carbon beside it; peptides' ions
    are never flagged."""
    br, s, c = ELEMENTS.index("Br"), ELEMENTS.index("S"), ELEMENTS.index("C")
    assert FE.isotope_support([1], [br]).tolist() == [True, False, True]
    assert FE.isotope_support([1], [s]).tolist() == [True, True, True, False, True]
    assert FE.isotope_support([1, 1], [s, c]).all()
    assert FE.isotope_support([2], [br]).tolist() == [True, False, True, False, True]
    assert FE._gapped(np.array([[1, 0], [1, 1], [0, 3]]), np.array([br, c])).tolist() == [True, False, False]
    pfs = [parse_proforma(x) for x in ("PEPTIDEK", "M[Oxidation]CPEPTIDEK", "GSK", "C[Carbamidomethyl]K")]
    comp = FE.fragment_compositions(pfs, [0, 1, 2, 3], [int(IonType.B)] * 4, [0, 1, 0, 0])
    gf, gc = FE.isotope_gapped(comp)
    assert not gf.any() and not gc.any()


# ── M4: a labelled residue judged on its whole inventory ──────────────


def test_m4_a_global_label_does_not_hide_an_impossible_removal():
    """M4: three carbons off a glycine (two) was not modelled unlabelled,
    and modelled under ``<13C>`` (b1 M0 0.994), the label's carbons taken
    out of the natural counts with what the formula removed."""
    from constellation.core.sequence.protein import ImpossibleCompositionError

    outcomes = []
    for seq in ("G[Formula:C-3]K", "<13C>G[Formula:C-3]K"):
        pf = parse_proforma(seq)
        try:
            deficit = FE.substitution_deficits([pf]).tolist()
        except ImpossibleCompositionError:
            # Refused in core where §2's site-inventory check is merged.
            outcomes.append("refused")
            continue
        assert deficit == [True], seq
        comp = FE.fragment_compositions([pf], [0], [int(IonType.B)], [0])
        assert comp.reason.tolist() == [FE.COMPOSITION_UNKNOWN], seq
        outcomes.append("unknown")
    # The label hides nothing: labelled and unlabelled are judged alike.
    assert outcomes[0] == outcomes[1], outcomes


def test_m4_labelled_peptides_that_hold_their_atoms_are_modelled():
    """Pin: a label with a modification its residue can bear."""
    for seq in ("<13C>PEPTIDEK", "<15N>PEPTIDEK", "<13C>GC[Carbamidomethyl]K", "<13C>G[Formula:C-2]K"):
        pf = parse_proforma(seq)
        assert FE.substitution_deficits([pf]).tolist() == [False], seq


# ── M5: the query table cast safely and checked ───────────────────────


@pytest.mark.parametrize("column, value, match", [
    ("assigned_scan", 1.8, "does not fit"),
    ("source_query", 2**32, "does not fit"),
    ("query", 37, "numbered 0, 1"),
    ("source_query", None, "nulls"),
])  # fmt: skip
def test_m5_a_query_table_value_that_does_not_fit_is_refused(column, value, match):
    """M5: ``assigned_scan`` 1.8 was scan 1, ``source_query`` 2³² was
    verified and written as 0, and ``query`` 37 in a one-query table was
    query 0."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    q, c = plan.to_tables()
    i = q.schema.get_field_index(column)
    arr = pa.array([value], q.schema.field(i).type) if value is None else pa.array([value])
    edited = q.set_column(i, pa.field(column, arr.type), arr)
    with pytest.raises(ValueError, match=match):
        QueryPlan.from_tables(edited, c)


def test_m5_a_plan_built_with_query_ids_past_int32_is_refused():
    """M5: a plan's query ids are stored as int32."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    with pytest.raises(ValueError, match="query_ids"):
        dataclasses.replace(plan, query_ids=np.array([2**32], np.int64))


def test_m5_a_taken_plan_s_tables_are_read():
    """Pin: a taken plan's query table (source_query its numbers there)."""
    plan = compile_queries(_targets([("PEPTIDEK", 2), ("PEPTIDER", 2)]), levels=[2])
    taken = plan.take(np.array([1]))
    back = QueryPlan.from_tables(*taken.to_tables(), targets=taken.targets)
    assert back.verified and back.global_query(np.array([0])).tolist() == [1]


# ── L1: a shadow spacing equal to the isotopes' ───────────────────────


def _bare_plan(n: int = 1, offsets=(0,)):
    rows = [dict(target_id=i, modified_sequence=None, precursor_charge=2, precursor_mz=464.73474) for i in range(n)]
    return compile_queries(pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE), levels=[1],
                           channels=ChannelSettings(isotope_offsets=offsets))  # fmt: skip


def test_l1_a_shadow_spacing_equal_to_the_isotopes_owns_every_position():
    """L1: |Δ − δ| = 0 divided to inf, cast to an invalid integer, and no
    position was owned (mask 0 where 1e-8 Da off gave 15)."""
    plan = _bare_plan()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = plan.own_positions_at(1, [0], ShadowSettings(shifts=(1, 2, 3, 4), spacing=ISOTOPE_MASS_DIFF))
    assert got.tolist() == [15]
    near = plan.own_positions_at(1, [0], ShadowSettings(shifts=(1, 2, 3, 4), spacing=ISOTOPE_MASS_DIFF - 1e-8))
    assert near.tolist() == [15]


def test_isotope_bounds_cost_the_channels_asked():
    """Codex's further observation: the MS1 lookup widened the whole plan's
    charges and isotopes before gathering (1.6 MB at 50,000 queries for one
    channel)."""
    plan = _bare_plan(20_000, (0, 1, 2, 3))
    tracemalloc.start()
    isotope_bounds(plan.isotopes, np.array([0]), 1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 64_000


# ── L3: isotope_defects checks its ions first ─────────────────────────


@pytest.mark.parametrize("position", [1.5, True])
def test_l3_isotope_defects_refuses_an_ion_position_not_whole(position):
    """L3: a bond position of 1.5 or True was cast to 1 for the key."""
    with pytest.raises((ValueError, TypeError), match="whole numbers"):
        FE.isotope_defects([parse_proforma("GMK")], [0], [int(IonType.B)], [position], [0], 3)


def test_l3_isotope_defects_of_a_whole_position_are_unchanged():
    """Pin."""
    got = FE.isotope_defects([parse_proforma("GMK")], [0], [int(IonType.B)], [1], [0], 3)
    assert got.shape == (1, 3) and got[0, 0] == 0.0


# ── MS1 settings within what a channel stores ─────────────────────────


@pytest.mark.parametrize("kwargs", [dict(charge_range=(128, 128)), dict(fallback_charge_range=(1, 200)),
                                    dict(isotope_offsets=(0, 256)), dict(isotope_offsets=(-129, 0)),
                                    dict(n_isotopes=129)])  # fmt: skip
def test_ms1_settings_that_int8_cannot_store_are_refused(kwargs):
    """Codex's further observation: charge 128 was stored as −128 and
    offset 256 as 0 (two channels labelled isotope 0), and verified."""
    with pytest.raises(ValueError, match="what a channel stores"):
        ChannelSettings(**kwargs)


def test_ms1_settings_at_the_int8_edge_are_taken():
    """Pin."""
    ChannelSettings(charge_range=(1, 127), isotope_offsets=(-128, 127))
    ChannelSettings(n_isotopes=128)


def test_the_chemistry_revision_is_seven():
    """M4 changes what a plan stores for a labelled residue that lacks the
    atoms its modification removes (its envelopes and MS1 abundances), and
    H3 what compiles: plans of revision 6 are compiled again."""
    assert Q.CHEMISTRY_REVISION >= 7  # 8 in the stack, where §2's chemistry bump met this one


def test_a_revision_6_plan_is_refused(tmp_path):
    """A plan stamped under revision 6 is refused, to be compiled again."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1])
    plan.write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    meta[Q._CHEMISTRY_KEY] = b"6"
    meta[Q._DIGEST_KEY] = Q._plan_digest(pq.read_table(tmp_path / "p" / "queries.parquet"),
                                         table.replace_schema_metadata(meta), meta).encode()  # fmt: skip
    pq.write_table(table.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="revision 6"):
        QueryPlan.read(tmp_path / "p")
