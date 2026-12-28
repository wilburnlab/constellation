"""The fourth Claude review of ladder-evidence §1.3 (e29988d): each finding
with a test that fails on the code before, and the PI's decisions of
2026-12-26 (a label's enrichment, its purity floor, the experimental
warning) with the author's (d)–(f), for the PI to confirm."""

from __future__ import annotations

import pickle
import tracemalloc
import warnings
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

import _own_isotope_oracle as O
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS, OwnIons, ShadowSettings

B, Y = int(IonType.B), int(IonType.Y)


def _targets(peptides, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, **extra) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _shifts(bits) -> list[int]:
    return [k for j, k in enumerate(SHADOW_SHIFTS) if int(bits) >> j & 1]


def _fresh_vocab(monkeypatch):
    """UNIMOD's tables as the test's own, so registrations end with it."""
    from constellation.core.chem.modifications import UNIMOD

    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    return UNIMOD


def _ms1_bundle(tmp_path, plan: QueryPlan, name: str = "run"):
    mz = np.sort(plan.isotopes.mz)
    scans = [dict(scan=i + 1, level=1, rt=1.0 + i, mz=mz, intensity=np.full(mz.size, 1e4), scan_window_lower=100.0,
                  scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
    return write_bundle_manifest(write_bundle(tmp_path, name, scans))


def _ms2_bundle(tmp_path, plan: QueryPlan, name: str = "rs"):
    m = np.sort(plan.fragments.mz)
    pm = float(plan.precursor_mz[0])
    scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0), isolation_lower=pm - 1,
                  isolation_upper=pm + 2, precursor_mz=pm, activation_type="hcd", scan_window_lower=50.0,
                  scan_window_upper=2000.0) for i in range(4)]  # fmt: skip
    return write_bundle_manifest(write_bundle(tmp_path, name, scans))


# ── M-1, M-A: the mark is the chemistry it was given under ─────────────


def test_m1_a_pickled_plan_is_not_verified_under_other_chemistry(tmp_path, monkeypatch):
    """M-1, M-A: a plan pickled where ``CUSTOM:1`` is C2H2O and loaded where
    it is C3H4O kept its bool, was taken by a sweep unchecked and written
    as current (MS1 7.0 Th off). The mark is the chemistry: unverified
    there, and written only by verifying it, which refuses it."""
    from constellation.core.chem.composition import Composition

    with monkeypatch.context() as m:
        _fresh_vocab(m).register_custom("CUSTOM:1", "Mine", Composition.from_formula("C2H2O"))
        plan = compile_queries(_targets([("PEPTK[CUSTOM:1]IDEK", 2)]), levels=[1, 2])
        blob = pickle.dumps(plan)
        assert pickle.loads(blob).verified  # the same chemistry: verified there
    _fresh_vocab(monkeypatch).register_custom("CUSTOM:1", "Mine", Composition.from_formula("C3H4O"))
    loaded = pickle.loads(blob)
    assert not loaded.verified
    with pytest.raises(ValueError, match="not what its queries give"):
        loaded.write(tmp_path / "plan")


def test_m_a_an_alias_re_bound_in_process_unverifies_the_plan(tmp_path, monkeypatch):
    """M-A: ``[Foo]`` compiled as ``CUSTOM:1`` (C2H2O); a later registration
    re-bound ``Foo`` to ``CUSTOM:2`` (C3H4O), the plan stayed verified and
    was written and read back with the old precursor m/z."""
    from constellation.core.chem.composition import Composition

    vocab = _fresh_vocab(monkeypatch)
    vocab.register_custom("CUSTOM:1", "CUSTOM:1", Composition.from_formula("C2H2O"), aliases=("Foo",))
    plan = compile_queries(_targets([("PEPTK[Foo]IDEK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=2))
    assert plan.verified
    vocab.register_custom("CUSTOM:2", "CUSTOM:2", Composition.from_formula("C3H4O"), aliases=("Foo",))
    assert not plan.verified
    with pytest.raises(ValueError, match="not what its queries give"):
        plan.write(tmp_path / "plan")


def test_m_a_a_package_data_update_unverifies_a_pickled_plan(monkeypatch):
    """M-A: a plan pickled under one package data digest stayed verified
    under another (a data update: ³⁴S +1 mDa), its fragment m/z 7.8·10⁻⁴ Th
    off, and was written under the new digest."""
    from constellation.massspec.sweep import queries as Q

    plan = compile_queries(_targets([("PEPTIDEMCK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    blob = pickle.dumps(plan)
    monkeypatch.setattr(Q, "_DATA_DIGEST", "another-package-data")
    assert not pickle.loads(blob).verified and not plan.verified


def test_m_a_a_plan_round_trips_through_pickle_and_deepcopy_verified():
    """The same chemistry keeps the mark through pickle and deepcopy, and
    the frozen description survives both."""
    import copy

    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2])
    for other in (pickle.loads(pickle.dumps(plan)), copy.deepcopy(plan)):
        assert other.verified and other.fragment_abundance == plan.fragment_abundance
        with pytest.raises(TypeError):
            other.fragment_abundance["source"] = "mine"


# ── M-2: a plan under a directory named k=v ────────────────────────────


@pytest.mark.parametrize("workers", [1, 2])
def test_m2_a_plan_under_a_k_v_directory_is_read_and_swept(tmp_path, workers):
    """M-2: pyarrow read ``run=5/plan/channels.parquet`` as a hive partition,
    added a ``run`` column, and the digest refused the plan: every on-disk
    sweep with a work_dir under ``batch=3`` failed."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    plan.write(tmp_path / "run=5" / "plan")
    assert QueryPlan.read(tmp_path / "run=5" / "plan").n_queries == 1
    bundle = _ms2_bundle(tmp_path, plan)
    settings = SweepSettings(tolerances={2: (20.0, "ppm")})
    plain = sweep(bundle, plan, settings, reducers=[XicTraceReducer()], workers=workers, work_dir=tmp_path / "plain")
    keyed = sweep(bundle, plan, settings, reducers=[XicTraceReducer()], workers=workers, work_dir=tmp_path / "batch=3")
    assert keyed.table("xic_trace").num_rows == plain.table("xic_trace").num_rows > 0


# ── M-B, L-1, L-2: a source's description ──────────────────────────────


class _Source:
    ranks = True

    def __init__(self, described, scale=100.0):
        self.described, self.scale = described, scale

    def model_losses(self):
        return ()

    def abundance(self, ions):
        return self.scale + np.arange(ions.mz.size, dtype=float)

    def describe(self):
        return self.described


def test_mb_a_source_named_as_shares_and_giving_intensities_is_refused_at_compile():
    """M-B, L-1: ``{"source": "library"}`` giving 100+ compiled and swept in
    memory (20 rows) and failed with two workers and on read."""
    for named in ("library", "uniform", "unmodelled"):
        with pytest.raises(ValueError, match="says it gives shares"):
            compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=ChannelSettings(top_fragments=5),
                            fragment_abundance=_Source({"source": named}))  # fmt: skip
    # Named otherwise, any non-negative scale is its own.
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=ChannelSettings(top_fragments=5),
                           fragment_abundance=_Source({"source": "mine"}))  # fmt: skip
    assert plan.verified


def test_l2_a_source_that_is_not_a_name_is_refused_at_compile():
    """L-2, M-B: a list ``source`` compiled and wrote, then gave a TypeError
    (unhashable) on read and in every worker; an unwritable description
    likewise."""
    for described in ({"source": ["library"]}, {"source": None}, {"x": np.float32(1)}, "raw"):
        with pytest.raises((ValueError, TypeError), match="description"):
            compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=ChannelSettings(top_fragments=5),
                            fragment_abundance=_Source(described))  # fmt: skip


# ── L-3: the exported precursor-major sweep verifies ───────────────────


def test_l3_sweep_precursor_major_verifies_its_plan(monkeypatch):
    """L-3: ``sweep_precursor_major`` (exported) took a plan whose fragment
    m/z ``replace`` had moved; it is held to its queries first."""
    from constellation.massspec.sweep.precursor_major import sweep_precursor_major

    class Verified(Exception):
        pass

    def refuse(self):
        raise Verified

    monkeypatch.setattr(QueryPlan, "_verify", refuse)
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    with pytest.raises(Verified):
        sweep_precursor_major("/nonexistent", plan, SweepSettings(tolerances={2: (20.0, "ppm")}), [], 1, None, None,
                              None)  # fmt: skip


# ── L-4: settings that choose the channels ─────────────────────────────


@pytest.mark.parametrize("edit", [dict(ion_types=(IonType.Y,)), dict(min_fragment_mz=600.0),
                                  dict(top_fragments=3), dict(precursor_exclusion_th=400.0)])  # fmt: skip
def test_l4_settings_edited_without_their_channels_are_refused(edit):
    """L-4: ``ion_types=(Y,)``, ``min_fragment_mz=600`` and ``top_fragments=3``
    over PEPTIDEK/3's 28 channels were accepted and verified."""
    import json

    plan = compile_queries(_targets([("PEPTIDEK", 3)]), levels=[2])
    with pytest.raises(ValueError, match="settings"):
        replace(plan, settings=replace(plan.settings, **edit))
    q, c = plan.to_tables()
    meta = dict(c.schema.metadata)
    meta[b"x.massspec.sweep.channel_settings"] = json.dumps(replace(plan.settings, **edit).to_dict()).encode()
    with pytest.raises(ValueError, match="settings"):
        QueryPlan.from_tables(q, c.replace_schema_metadata(meta), plan.targets)


# ── L-5 (d), S-C (e): the own rule's own tail and P_F ──────────────────


_TAIL_PEPTIDES = [("YLYEIARRHPYFYAPELLYYANK", 3), ("LVNELTEFAK", 2), ("M" * 16 + "K", 3), ("W" * 30 + "K", 4),
                  ("PEPTIDEK", 2), ("C" * 20 + "K", 3)]  # fmt: skip


@pytest.mark.parametrize("losses", [None, ("H2O", "NH3")])
def test_l5_own_positions_do_not_move_with_the_isolation_tail(losses):
    """L-5, decision (d): a fragment's own isotopes moved with
    ``Isolation.tail`` (338 of 624 masks at 1e-4 against 1e-12, 63 at the
    default 1e-6). The own rule bounds by its own tail, far below the
    floor; with losses, ions of unknown composition, whose only bound it
    is."""
    got = []
    for tail in (1e-4, 1e-6, 1e-12):
        p = compile_queries(_targets(_TAIL_PEPTIDES), levels=[2],
                            channels=ChannelSettings(fragment_isotopes=3, max_fragment_charge=1,
                                                     neutral_losses=losses),
                            isolation=Isolation(tail=tail))  # fmt: skip
        got.append(p.own_positions_at(2, np.arange(p.fragments.n), ShadowSettings()))
    assert np.array_equal(got[0], got[2]) and np.array_equal(got[1], got[2])


@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_sc_under_a_modelled_envelope_the_floor_is_on_the_fragment_s_own_share(floor):
    """S-C, decision (e): under the default envelope J differed from P_F only
    by the envelope's tail cut, and 108 of 1,562 channels lost a position at
    1.0–2.3·10⁻⁶ of the apex. The floor is on P_F (the oracle's), the bound
    the envelope's top at the own rule's tail."""
    p = compile_queries(_targets(_TAIL_PEPTIDES), levels=[2],
                        channels=ChannelSettings(fragment_isotopes=3, max_fragment_charge=1))  # fmt: skip
    ch = p.fragments
    got = p.own_positions_at(2, np.arange(ch.n), ShadowSettings(own_floor=floor))
    q_of = ch.query_of()
    names = {B: "b", Y: "y"}
    bad = []
    for c in range(ch.n):
        seq = _TAIL_PEPTIDES[int(q_of[c])][0]
        i, zc, mz = int(ch.isotope[c]), int(ch.fragment_charge[c]), float(ch.mz[c])
        nat, heavy, comp = O.fragment_atoms(seq, names[int(ch.ion_type[c])], int(ch.position[c]), complement=True)
        want = O.own_shifts_and_losses(nat, heavy, mz, zc, i, 0, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=False,
                                       floor=floor, envelope_top=1, complement=comp)  # fmt: skip
        if _shifts(got[c]) != sorted(want):
            bad.append(c)
    assert bad == []


# ── L-6, L-7, L-E: where queries are looked for ────────────────────────


def test_l6_with_bounds_keeps_a_verified_plan_verified():
    """L-6: the only public way to change RT bounds was ``replace``, which
    cleared the mark (19.2 s to verify again at 20,000 queries)."""
    plan = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)]), levels=[1, 2])
    moved = plan.with_bounds(rt_lo=np.array([1.0, 2.0]), rt_hi=np.array([3.0, 4.0]), assigned_scan=np.array([5, -1]))
    assert moved.verified and moved.rt_lo.tolist() == [1.0, 2.0] and moved.assigned_scan.tolist() == [5, -1]


@pytest.mark.parametrize("fields", [dict(rt_lo=np.array([1.0]), rt_hi=np.array([2.0])),
                                    dict(assigned_scan=np.array([1, 2, 3])),
                                    dict(assigned_scan=np.array([1.5, 2.0])),
                                    dict(rt_lo=np.array([np.inf, 0.0]), rt_hi=np.array([-np.inf, 1.0])),
                                    dict(ms1_rt_lo=np.array([5.0, 0.0]), ms1_rt_hi=np.array([1.0, 1.0])),
                                    dict(assigned_scan=np.array([2 ** 40, -1])),
                                    dict(assigned_scan=np.array([-2, 0]))])  # fmt: skip
def test_l7_bounds_that_cannot_be_are_refused(fields):
    """L-7, L-E: ``_with_where`` took bounds of the wrong length, a scan of
    1.5 and empty intervals; a scan of 2⁴⁰ was written as int32 and read
    back as 0."""
    plan = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)]), levels=[1, 2])
    with pytest.raises(ValueError):
        plan.with_bounds(**fields)
    with pytest.raises(ValueError):
        plan._with_where(**fields)


def test_le_channels_of_a_level_the_plan_lacks_are_refused():
    """L-E: ``replace(plan, levels=(2,))`` kept the MS1 channels, was verified
    and written, and read back without them."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2])
    with pytest.raises(ValueError, match="no MS1 channels"):
        replace(plan, levels=(2,))
    with pytest.raises(ValueError, match="no fragment channels"):
        replace(plan, levels=(1,))


# ── L-8, L-B: a verified plan cannot be changed in place ───────────────


def test_l8_lb_a_verified_plan_cannot_be_changed_in_place():
    """L-8, L-B: the description was a plain dict (``["source"] = "mine"``
    stuck); arrays owning their data could be made writable again
    (``fragments.mz += 0.5`` was written as verified); ``query_ids`` of a
    taken plan was writable."""
    plan = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)]), levels=[1, 2],
                           channels=ChannelSettings(fragment_isotopes=2))  # fmt: skip
    with pytest.raises(TypeError):
        plan.fragment_abundance["source"] = "mine"
    with pytest.raises(TypeError):
        plan.fragment_abundance.update(source="mine")
    # Nested lists are frozen too, and still equal lists (a report compares
    # with ``[]``).
    from constellation.massspec.sweep.queries import _frozen_description

    nested = _frozen_description({"source": "uniform", "report": {"examples": [1, [2]]}})
    assert nested["report"]["examples"] == [1, [2]]
    for change in (lambda x: x.append(3), lambda x: x[1].append(3), lambda x: x.__setitem__(0, 9)):
        with pytest.raises(TypeError):
            change(nested["report"]["examples"])
    for a in (plan.fragments.mz, plan.isotopes.mz, plan.precursor_mz, plan.fragments.abundance):
        with pytest.raises(ValueError):
            a.setflags(write=True)
    taken = plan.take(np.array([1]))
    with pytest.raises(ValueError):
        taken.query_ids.setflags(write=True)
    with pytest.raises(ValueError):
        taken.query_ids[0] = 7


# ── L-A: the digest folds names as they are resolved ───────────────────


def test_la_a_custom_name_folded_by_casefold_is_in_the_digest(monkeypatch):
    """L-A: ``[STRASSE]`` resolves to "Straße" (``str.casefold``) and RE2's
    simple folding did not find it, so the digest was the packaged one and
    a reader where Straße is C3H4O took the plan (7.0 Th)."""
    from constellation.core.chem.composition import Composition
    from constellation.massspec.sweep import queries as Q

    _fresh_vocab(monkeypatch).register_custom("CUSTOM:7", "Straße", Composition.from_formula("C2H2O"))
    seqs = pa.array(["PEPTK[STRASSE]IDEK"])
    assert Q.chemistry_data_digest(seqs, ()) != Q._chemistry_data_digest()


# ── L-F: own_positions' boundaries ─────────────────────────────────────


def test_lf_own_positions_refuses_what_it_cannot_read():
    """L-F: settings as a dict raised AttributeError; an ion row past the
    table a bare IndexError; a share table of the wrong shape passed."""
    from constellation.massspec.sweep.shadows import own_positions

    one = np.array([0])
    with pytest.raises(TypeError):
        own_positions(one, one, one, np.array([500.0]), np.array([1]), {"count": "positions"})
    ions = OwnIons(np.zeros(1, np.int64), np.zeros((1, 3)), np.ones((1, 3)), np.full(1, -1, np.int64),
                   np.zeros(0, np.int64), np.zeros(0))  # fmt: skip
    with pytest.raises(ValueError, match="row"):
        own_positions(one, one, one, np.array([500.0]), np.array([1]), ShadowSettings(), ion=np.array([5]), ions=ions)
    with pytest.raises(ValueError, match="share"):
        OwnIons(np.zeros(1, np.int64), np.zeros((1, 3)), np.ones((1, 2)), np.full(1, -1, np.int64),
                np.zeros(0, np.int64), np.zeros(0))  # fmt: skip


# ── F1, (b), S-D: lighter forms, their purity, selenium ────────────────


#: (sequence, charge, the oracle's sequence, modifications by residue,
#: global labels, C-terminal modifications, N-terminal ones)
_CASES = {
    "18o2": ("PEPTIDEK-[Label:18O(2)]", 1, "PEPTIDEK", {}, (), ("Label:18O(2)",), ()),
    "18o2-2": ("LVNELTEFAK-[Label:18O(2)]", 2, "LVNELTEFAK", {}, (), ("Label:18O(2)",), ()),
    "silac-k8": ("PEPTIDEK[Label:13C(6)15N(2)]", 2, "PEPTIDEK", {7: ("Label:13C(6)15N(2)",)}, (), (), ()),
    "silac-r10": ("LVNELTEFAR[Label:13C(6)15N(4)]", 2, "LVNELTEFAR", {9: ("Label:13C(6)15N(4)",)}, (), (), ()),
    "tmt6": ("[TMT6plex]-PEPTIDEK[TMT6plex]", 2, "PEPTIDEK", {7: ("TMT6plex",)}, (), (), ("TMT6plex",)),
    "tmtpro": ("[TMTpro]-PEPTIDEK[TMTpro]", 2, "PEPTIDEK", {7: ("TMTpro",)}, (), (), ("TMTpro",)),
    "tmtpro3": ("[TMTpro]-PEPTKIDEK[TMTpro]K[TMTpro]", 3, "PEPTKIDEKK", {8: ("TMTpro",), 9: ("TMTpro",)}, (), (),
                ("TMTpro",)),
    "se-k8": ("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2, "PEPTIDEMK",
              {7: ("Delta:S(-1)Se(1)",), 8: ("Label:13C(6)15N(2)",)}, (), (), ()),
}  # fmt: skip


def _ms1_mismatches(case, settings: ShadowSettings, enrichment=0.99, offsets=(-1, 0, 1, 2)):
    seq, z, plain, mods, labels, cterm, nterm = _CASES[case]
    p = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
    ch = p.isotopes
    nat, heavy = O.precursor_atoms(plain, mods=mods, labels=labels, cterm=cterm, nterm=nterm)
    got = p.own_positions_at(1, np.arange(ch.n), settings)
    bad = []
    for c in range(ch.n):
        i = int(ch.isotope[c])
        want = O.own_shifts(nat, heavy, float(ch.mz[c]), int(ch.precursor_charge[c]), i, min(offsets), max(offsets),
                            SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=True, floor=settings.own_floor,
                            enrichment=enrichment)  # fmt: skip
        if _shifts(got[c]) != sorted(want):
            bad.append((i, _shifts(got[c]), sorted(want)))
    return bad, p, got


@pytest.mark.parametrize("case", sorted(_CASES))
@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_f1_b_ms1_lighter_forms_are_the_oracle_s(case, floor):
    """F1 and the PI's purity floor (b): a lighter form lacking s neutrons is
    convolved with the ion's natural bins (¹⁸O(2)'s M−3 is ¹⁶O₂ plus a ¹³C,
    and M+1/M+2 of a lone ion counted it as chance), each at the share its
    label's enrichment gives (99 atom %), held to the floor; with selenium
    the depths add (S-D: SeMet + K8 own only to −8 where its forms reach
    −14). The oracle is written from the binomial, independently."""
    bad, _, _ = _ms1_mismatches(case, ShadowSettings(own_floor=floor))
    assert bad == []


def test_f1_18o2_m_minus_3_is_its_own():
    """F1: PEPTIDEK-[¹⁸O(2)]⁺'s M+1 at k = −4 lands on M−3, (¹⁶O₂ form) +
    ¹³C, 5·10⁻⁵ of the apex at 99 atom %: its own."""
    _, p, got = _ms1_mismatches("18o2", ShadowSettings())
    m1 = int(np.flatnonzero(p.isotopes.isotope == 1)[0])
    assert -4 in _shifts(got[m1])


def test_sd_selenium_and_a_label_add_their_depths():
    """S-D: SeMet + K8's lowest form is −14 (⁷⁴Se and the label lacking 8),
    not min(−8, −6): unfloored, its forms at −9..−14 (0.1–1.7 ppm from their
    positions) are its own, where they counted as chance."""
    _, p, got = _ms1_mismatches("se-k8", ShadowSettings(own_floor=0.0))
    m0 = int(np.flatnonzero(p.isotopes.isotope == 0)[0])
    assert {-14, -13, -12, -11, -10, -9} <= set(_shifts(got[m0]))


def test_b_enrichment_is_settable_per_label():
    """(b): each label's enrichment is set per labelled isotope; a pure label
    (1.0) has no lighter forms, and its M0 owns nothing below M0."""
    pure = ShadowSettings(label_enrichment={"13C": 1.0, "15N": 1.0}, own_floor=0.0)
    assert pure.describe()["label_enrichment"] == {"13C": 1.0, "15N": 1.0}
    bad, p, got = _ms1_mismatches("silac-k8", pure, enrichment={"13C": 1.0, "15N": 1.0})
    assert bad == []
    m0 = int(np.flatnonzero(p.isotopes.isotope == 0)[0])
    assert [k for k in _shifts(got[m0]) if k < 0] == []
    rough = ShadowSettings(enrichment=0.9)
    bad, _, _ = _ms1_mismatches("tmtpro", rough, enrichment=0.9)
    assert bad == []
    for wrong in (0.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            ShadowSettings(enrichment=wrong)
    with pytest.raises(ValueError):
        ShadowSettings(label_enrichment={"13C": 0.0})


def test_f2_tmt_exposure_at_the_purity_floor():
    """F2: unfloored lighter forms took 7–20 of 20 below-M0 positions from
    TMT and TMTpro peptides (MS1 M0 exposed 27, 19 and 13 of 40 where
    PEPTIDEK has 35); at 99 atom % and 10⁻⁶ (the oracle's) fewer: the
    numbers are the plan's record, ``ladder-evidence.md`` decision 32."""
    below = {}
    for case in ("tmt6", "tmtpro", "tmtpro3", "silac-k8", "silac-r10"):
        _, p, got = _ms1_mismatches(case, ShadowSettings())
        m0 = int(np.flatnonzero(p.isotopes.isotope == 0)[0])
        below[case] = len([k for k in _shifts(got[m0]) if k < 0])
    assert below["tmt6"] < 7 and below["tmtpro"] < 15 and below["tmtpro3"] < 20
    # R10's M−4 is its own since the fifth Claude review of §1.3 (F-2): its
    # lighter forms there sum to 2.2·10⁻⁶ of the apex, over the floor,
    # though no one way of splitting them between ¹³C and ¹⁵N is.
    assert below["silac-k8"] == 0 and below["silac-r10"] == 1


@pytest.mark.parametrize("isolation", ["isotopes", "monoisotopic"])
@pytest.mark.parametrize("case", ["18o2", "silac-k8", "tmtpro"])
def test_f1_ms2_lighter_forms_are_the_oracle_s(case, isolation):
    """F1 at MS2: an ¹⁸O(2) y ion's M+1 and M+3 at k = −4 land on M−3 and
    M−1, its own; each fragment's forms against the oracle's, under both
    isolations."""
    seq, z, plain, mods, labels, cterm, nterm = _CASES[case]
    p = compile_queries(_targets([(seq, z)]), levels=[2], channels=ChannelSettings(fragment_isotopes=4),
                        isolation=Isolation(envelope=isolation))  # fmt: skip
    ch = p.fragments
    got = p.own_positions_at(2, np.arange(ch.n), ShadowSettings())
    names = {B: "b", Y: "y"}
    bad = []
    for c in range(ch.n):
        if int(ch.loss[c]) or int(ch.ion_type[c]) not in names:
            continue
        i, zc, mz = int(ch.isotope[c]), int(ch.fragment_charge[c]), float(ch.mz[c])
        nat, heavy, comp = O.fragment_atoms(plain, names[int(ch.ion_type[c])], int(ch.position[c]), mods=mods,
                                            labels=labels, cterm=cterm, nterm=nterm, complement=True)  # fmt: skip
        top = 0 if isolation == "monoisotopic" else 1
        want = O.own_shifts_and_losses(nat, heavy, mz, zc, i, 0, 3, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=False,
                                       envelope_top=top, complement=comp)  # fmt: skip
        if _shifts(got[c]) != sorted(want):
            bad.append((c, _shifts(got[c]), sorted(want)))
    assert bad == []


# ── S-A: a fragment opposite selenium ──────────────────────────────────


def test_sa_a_fragment_opposite_selenium_carries_what_its_complement_lacks():
    """S-A: under the monoisotopic isolation a fragment whose complement
    holds Se was capped at M0, though the precursor's M0 holds ⁷⁶Se/⁷⁸Se
    isotopologues whose Se-free fragments carry +2 and +4 (J at M+4 up to
    5.4·10⁻³ of the apex). The cap is the envelope's plus what the
    complement can lie below its own M0; the oracle's J decides."""
    seq, plain = "PEPTIDEM[Delta:S(-1)Se(1)]K", "PEPTIDEMK"
    mods = {7: ("Delta:S(-1)Se(1)",)}
    p = compile_queries(_targets([(seq, 2)]), levels=[2], channels=ChannelSettings(max_fragment_charge=1),
                        isolation=Isolation(envelope="monoisotopic"))  # fmt: skip
    ch = p.fragments
    got = p.own_positions_at(2, np.arange(ch.n), ShadowSettings())
    above = 0
    for c in range(ch.n):
        if int(ch.ion_type[c]) != B or int(ch.position[c]) < 2:
            continue
        nat, heavy, comp = O.fragment_atoms(plain, "b", int(ch.position[c]), mods=mods, complement=True)
        want = O.own_shifts_and_losses(nat, heavy, float(ch.mz[c]), 1, 0, 0, 0, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                                       on_spacing=False, envelope_top=0, complement=comp)  # fmt: skip
        assert _shifts(got[c]) == sorted(want)
        above += sum(k > 0 for k in want)
    assert above > 0


# ── S-E: a custom modification's heavy atoms and its mass ──────────────


def test_se_heavy_atoms_the_mass_does_not_carry_are_refused(monkeypatch):
    """S-E: ``CUSTOM:34S`` with ``heavy_atoms={"34S": 1}`` and no mass was
    taken: its peptide at ³²S's m/z (530.2550 for 531.2529) while its
    isotopes were modelled as ³⁴S's."""
    from constellation.core.chem.composition import Composition

    vocab = _fresh_vocab(monkeypatch)
    with pytest.raises(ValueError, match="mass_override"):
        vocab.register_custom("CUSTOM:34S", "L34S", Composition.from_formula("H0"), heavy_atoms={"34S": 1})
    vocab.register_custom("CUSTOM:34S", "L34S", Composition.from_formula("H0"), mass_override=1.995796,
                          heavy_atoms={"34S": 1})  # fmt: skip


# ── (c): the experimental warning and marker ───────────────────────────


def test_c_a_labelled_sweep_warns_once_and_marks_its_outputs(tmp_path):
    """(c), PI 2026-12-26: anything label-related is experimental (no
    labelled test data): a sweep of a labelled plan warns once
    (``constellation.core.warnings.ExperimentalWarning``) and names the
    paths in every output's metadata; an unlabelled one neither."""
    import json

    from constellation.core.warnings import ExperimentalWarning
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

    assert issubclass(ExperimentalWarning, UserWarning)
    settings = SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: ShadowSettings(cells="eligible")})
    for seq, labelled in (("PEPTIDEK[Label:13C(6)15N(2)]", True), ("PEPTIDEK", False)):
        plan = compile_queries(_targets([(seq, 2)]), levels=[1])
        assert plan.labelled is labelled
        bundle = _ms1_bundle(tmp_path, plan, name=f"run{int(labelled)}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = sweep(bundle, plan, settings, reducers=[XicTraceReducer()])
        ours = [w for w in caught if issubclass(w.category, ExperimentalWarning)]
        meta = r.metadata["xic_trace"]
        if labelled:
            assert len(ours) == 1 and "needs SILAC test data" in str(ours[0].message)
            assert any("lighter forms" in x for x in json.loads(meta[EXPERIMENTAL_KEY]))
        else:
            assert ours == [] and EXPERIMENTAL_KEY not in meta
    # Outside a sweep, own positions of a labelled plan warn once a plan.
    plan = compile_queries(_targets([("PEPTIDEK[Label:13C(6)15N(2)]", 2)]), levels=[1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plan.own_positions_at(1, np.arange(plan.isotopes.n), ShadowSettings())
        plan.own_positions_at(1, np.arange(plan.isotopes.n), ShadowSettings(own_floor=0.0))
    assert len([w for w in caught if issubclass(w.category, ExperimentalWarning)]) == 1


def test_c_labels_are_found_by_name_alias_and_global_label():
    """The label test reads each distinct bracketed name once."""
    for seq in ("PEPTIDEK[UNIMOD:259]", "<13C>PEPTIDEK", "<15N>PEPTIDEK", "[TMTpro]-PEPTIDEK",
                "PEPTIDEK-[Label:18O(2)]"):  # fmt: skip
        assert compile_queries(_targets([(seq, 2)]), levels=[1]).labelled, seq
    for seq in ("PEPTIDEK", "PEPTIDEM[Oxidation]K", "<[Carbamidomethyl]@C>PEPTCIDEK"):
        assert not compile_queries(_targets([(seq, 2)]), levels=[1]).labelled, seq


# ── E1: the own positions' gather ──────────────────────────────────────


def test_e1_own_positions_hold_little_more_than_their_result():
    """E1: the gather held a uint8 copy, then an int64 copy of it, the
    asked channels' copy and queries, and the index arrays: about 39 B a
    channel asked. Now the result's 8 B and a bounded chunk (9 B a channel
    at 1.8M asked)."""
    seqs = [("".join(np.random.default_rng(i).choice(list("ACDEFGHIKLMNPQRSTVWY"), 12)) + "K", 2) for i in range(400)]
    p = compile_queries(_targets(seqs), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    s = ShadowSettings()
    at = np.arange(p.fragments.n)
    p.own_positions_at(2, at, s)  # computed and kept
    at = np.tile(at, 32)
    tracemalloc.start()
    try:
        out = p.own_positions_at(2, at, s)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert out.dtype == np.int64 and out.size == at.size
    assert peak / at.size < 13, peak / at.size


def test_e1_bits_do_not_depend_on_the_pair_budget():
    """N1 of the duplicate review: ``OWN_PAIRS`` untested alone; the bits
    are the same at a pair budget of 1 (lighter forms' ways chunked too)."""
    from constellation.massspec.sweep.shadows import own_positions

    p = compile_queries(_targets([("PEPTIDEM[Delta:S(-1)Se(1)]K[Label:13C(6)15N(2)]", 2),
                                  ("[TMTpro]-PEPTIDEK[TMTpro]", 2)]), levels=[1],
                        channels=ChannelSettings(isotope_offsets=(-1, 0, 1, 2)))  # fmt: skip
    ch = p.isotopes
    s = ShadowSettings(own_floor=0.0)
    at = np.arange(ch.n)
    queries = np.arange(p.n_queries)
    iso, bottom, top, mz, charge, lowest, highest, m0, ion, ions = p._own_ions(ch, queries, at, s)
    whole = own_positions(iso, bottom, top, mz, charge, s, lowest=lowest, highest=highest, m0=m0, ion=ion, ions=ions)
    one = own_positions(iso, bottom, top, mz, charge, s, lowest=lowest, highest=highest, m0=m0, ion=ion, ions=ions,
                        budget=1)  # fmt: skip
    assert np.array_equal(whole, one) and whole.any()


# ── E1 (duplicate review): precursor-major workers see registrations ───


def test_e1_precursor_major_workers_see_the_caller_s_registrations(tmp_path, monkeypatch):
    """The L-1 fix's precursor-major half (``initargs``) was untested:
    reverted, a precursor-major sweep with two workers failed with
    ``unknown modification 'CUSTOM:1'`` and every test passed."""
    from constellation.core.chem.composition import Composition
    from constellation.massspec.precursor_major import build_precursor_major

    _fresh_vocab(monkeypatch).register_custom("CUSTOM:1", "Mine", Composition.from_formula("C2H2O"))
    plan = compile_queries(_targets([("PEPTK[CUSTOM:1]IDEK", 2)]), levels=[2])
    bundle = _ms2_bundle(tmp_path, plan)
    build_precursor_major(bundle)
    settings = SweepSettings(tolerances={2: (20.0, "ppm")})
    rows = [sweep(bundle, plan, settings, reducers=[XicTraceReducer()], workers=w,
                  layout="precursor_major").table("xic_trace").num_rows for w in (1, 2)]  # fmt: skip
    assert rows[0] == rows[1] > 0


@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_l5_an_unknown_ion_is_bounded_by_its_precursor_s_envelope_at_the_own_tail(floor):
    """L-5, decision (d), for an ion of unknown composition (a loss), whose
    only bound above is its precursor's: under a modelled envelope its
    precursor's last isotope at the own rule's tail (the oracle's
    ``envelope_top``, the floor × 10⁻⁶), whatever ``Isolation.tail``; none
    at floor 0; M0 under the monoisotopic isolation. A known ion's own P_F
    floor holds it there already, so only these carry the bound."""
    unbounded = np.iinfo(np.int32).max
    tops = {seq: O.envelope_top(O.precursor_atoms(seq)[0]) for seq, _ in _TAIL_PEPTIDES}
    cs = ChannelSettings(fragment_isotopes=3, max_fragment_charge=1, neutral_losses=("H2O", "NH3"))
    for envelope, tail in (("isotopes", 1e-4), ("isotopes", 1e-12), ("monoisotopic", 1e-6)):
        p = compile_queries(_targets(_TAIL_PEPTIDES), levels=[2], channels=cs,
                            isolation=Isolation(envelope=envelope, tail=tail))  # fmt: skip
        ch = p.fragments
        queries = np.arange(p.n_queries)
        *_, highest, _m0, ion, _ions = p._own_ions(ch, queries, np.arange(ch.n), ShadowSettings(own_floor=floor))
        unknown = np.flatnonzero(ion < 0)
        assert unknown.size > 0
        q_of = ch.query_of()
        for c in unknown.tolist():
            seq = _TAIL_PEPTIDES[int(q_of[c])][0]
            if envelope == "monoisotopic":
                want = 0
            elif floor == 0:
                want = unbounded
            else:
                want = tops[seq]
            assert int(highest[c]) == want, (envelope, tail, seq, c)
