"""The second Claude review of ladder-evidence §1.3 (2026-12-26; boundaries
M-A, M-B, L-1 to L-8, and science F1 to F5): one test or more per finding,
each failing on 1b6a0ed unless marked a pin (the counts are in
``docs/plans/ladder-evidence.md``, "Decisions after the second Claude review
of §1.3"). Own-isotope positions are held to an independent oracle
(``tests/_own_isotope_oracle.py``), not to this code."""

from __future__ import annotations

import shutil
from dataclasses import fields, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import _own_isotope_oracle as O
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS, ShadowSettings
from test_massspec_fragment_envelope import _as_legacy, _batch, _bundle, _sweep_plan

B, Y = int(IonType.B), int(IonType.Y)


def _targets(peptides, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, **extra) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _set(table: pa.Table, name: str, values) -> pa.Table:
    i = table.schema.get_field_index(name)
    return table.set_column(i, table.schema.field(i), pa.array(values, table.schema.field(i).type))


# ── M-A (= science F3): every fragment channel's m/z is verified ─────────


def _edited_element(monkeypatch, symbol: str, mass_number: int, delta: float) -> None:
    """This process's element data with one isotope's mass moved, as an
    edited ``elements.json`` would give it (the tracked file is not
    touched), and the data digest a plan records with it changed."""
    from constellation.core.chem import elements as E
    from constellation.core.chem import isotopes as I
    from constellation.massspec.sweep import queries as Q

    element = E.ELEMENTS[symbol]
    isotopes = tuple(replace(i, exact_mass=i.exact_mass + delta) if i.mass_number == mass_number else i
                     for i in element.isotopes)  # fmt: skip
    monkeypatch.setitem(E.ELEMENTS._by_symbol, symbol, replace(element, isotopes=isotopes))
    monkeypatch.setattr(Q, "_DATA_DIGEST", "edited " + symbol)
    for f in (I._binned_abundances, I._element_distribution, I._reference_offsets, I._atoms_series,
              I._defect_per_neutron):  # fmt: skip
        f.cache_clear()


def _clear_isotope_caches():
    from constellation.core.chem import isotopes as I

    for f in (I._binned_abundances, I._element_distribution, I._reference_offsets, I._atoms_series,
              I._defect_per_neutron):  # fmt: skip
        f.cache_clear()


@pytest.mark.parametrize("symbol, mass_number, sequence", [("N", 15, "PEPTIDEK"), ("S", 34, "PEPTIDEMK")])
def test_ma_a_plan_of_other_element_data_has_its_isotope_rows_checked(tmp_path, monkeypatch, symbol, mass_number,
                                                                      sequence):  # fmt: skip
    """M-A: a plan written under other element data was held to this code's
    chemistry at its monoisotopic fragments alone, so isotope rows placed
    with another ¹⁵N or ³⁴S mass (+1 mDa) were read and stamped as current.
    The monoisotopic m/z do not move (¹⁴N and ³²S are the monoisotopes)."""
    with monkeypatch.context() as m:
        _edited_element(m, symbol, mass_number, 0.001)
        edited = compile_queries(_targets([(sequence, 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
        edited.write(tmp_path / "p")
    _clear_isotope_caches()
    fresh = compile_queries(_targets([(sequence, 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    mono = fresh.fragments.isotope == 0
    np.testing.assert_array_equal(edited.fragments.mz[mono], fresh.fragments.mz[mono])
    assert not np.array_equal(edited.fragments.mz[~mono], fresh.fragments.mz[~mono])
    with pytest.raises(ValueError, match="fragment isotope m/z"):
        QueryPlan.read(tmp_path / "p")
    fresh.write(tmp_path / "f")
    QueryPlan.read(tmp_path / "f")  # control: this data's own plan


# ── M-B: tables given are held to their queries and targets ──────────────


@pytest.mark.parametrize("fi", [1, 3])
@pytest.mark.parametrize("levels", [[2], [1, 2]])
def test_mb_another_plan_s_channels_under_these_queries_are_refused(fi, levels):
    """M-B: GGGGGGGK's channel table under PEPTIDEK's query table and
    targets (the same ids, lengths and charges) was a plan of PEPTIDEK at
    GGGGGGGK's m/z."""
    a = compile_queries(_targets([("PEPTIDEK", 2)]), levels=levels, channels=ChannelSettings(fragment_isotopes=fi))
    b = compile_queries(_targets([("GGGGGGGK", 2)]), levels=levels, channels=ChannelSettings(fragment_isotopes=fi))
    with pytest.raises(ValueError, match="chemistry|isotopes and charges"):
        QueryPlan.from_tables(a.to_tables()[0], b.to_tables()[1], a.targets, envelope=a.envelope.table())
    QueryPlan.from_tables(*a.to_tables(), a.targets, envelope=a.envelope.table())  # control


@pytest.mark.parametrize("rows, delta", [("fragments", 0.5), ("ms1", 0.5), ("fragment M+1", 0.2)])
def test_mb_edited_channel_m_z_are_refused(rows, delta):
    """M-B: a plan's own tables with channel m/z moved by +0.5 Th (or its
    fragment M+1 rows by +0.2) were read as given."""
    p = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    q, c = p.to_tables()
    kinds = c.column("kind").to_numpy()
    frag, ms1 = np.flatnonzero(kinds == 2), np.flatnonzero(kinds == 1)
    pick = {"fragments": frag, "ms1": ms1, "fragment M+1": frag[1::3]}[rows]
    mz = c.column("mz_theoretical").to_numpy().copy()
    mz[pick] += delta
    with pytest.raises(ValueError, match="m/z|chemistry"):
        QueryPlan.from_tables(q, _set(c, "mz_theoretical", mz), p.targets, envelope=p.envelope.table())


# ── F1 / L-8: an ion's lighter isotopes are its labels' alone ───────────


def _top(plan: QueryPlan, precursor_nat: dict, q: int = 0) -> int:
    """The oracle's last precursor isotope a fragment of query ``q`` can
    carry (the third Claude review of §1.3, S5): 0 under the monoisotopic
    isolation, else its envelope's last isotope, checked against the
    plan's."""
    if plan.isolation.envelope == "monoisotopic":
        return 0
    assert O.envelope_top(precursor_nat, tail=1e-6) == int(plan.isolation_envelope.counts()[q]) - 1
    return O.envelope_top(precursor_nat)


def _own(plan: QueryPlan, level: int, at) -> list[list[int]]:
    bits = plan.own_positions_at(level, np.asarray(at), ShadowSettings())
    return [[k for j, k in enumerate(SHADOW_SHIFTS) if int(b) >> j & 1] for b in bits]


def test_f1_for_scoring_s_m_minus_1_adds_no_lighter_isotope_to_an_unlabelled_ion():
    """F1: under ``ChannelSettings.for_scoring()`` (M−1 at MS1) every shadow
    below an unlabelled ion's M0 within tolerance was its own. Its own
    positions are those of the plan without M−1, and agree with the
    oracle."""
    t = _targets([("LVNELTEFAK", 2)])
    scoring = compile_queries(t, levels=[1], channels=ChannelSettings.for_scoring())
    plain = compile_queries(t, levels=[1], channels=ChannelSettings(isotope_offsets=(0, 1, 2)))
    m0 = int(np.flatnonzero(scoring.isotopes.isotope == 0)[0])
    assert _own(scoring, 1, [m0]) == _own(plain, 1, [0])
    nat, heavy = O.precursor_atoms("LVNELTEFAK")
    want = O.own_shifts(nat, heavy, float(plain.isotopes.mz[0]), 2, 0, 0, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                        on_spacing=True)  # fmt: skip
    assert _own(scoring, 1, [m0]) == [want] and min(want) > 0


class _Ms1Cells:
    name, gated, zero_fills = "r", False, True
    schema = pa.schema([("iso", pa.int64()), ("count", pa.int64()), ("exposed", pa.int64()),
                        ("dcount", pa.float64()), ("dexp", pa.float64())])  # fmt: skip

    def reduce(self, batch):
        c = batch.cells(1)
        d = batch.dense(1)
        return pa.table({"iso": c.channels.isotope[c.channel_index].astype(np.int64), "count": c.shadow_count,
                         "exposed": c.shadow_exposed,
                         "dcount": d.shadow_count.numpy()[0, 0, c.channel].astype(float),
                         "dexp": d.shadow_exposed.numpy()[0, 0, c.channel].astype(float)}, schema=self.schema)  # fmt: skip


def _ms1_m0(tmp_path, plan, points, intensity, lower=300.0):
    scans = [dict(scan=1, level=1, rt=1.0, mz=np.asarray(points), intensity=np.asarray(intensity),
                  scan_window_lower=lower, scan_window_upper=1600.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    s = SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: ShadowSettings(cells="eligible")})
    rows = sweep(bundle, plan, s, reducers=[_Ms1Cells()]).table("r").to_pylist()
    return {r["iso"]: r for r in rows}


@pytest.mark.parametrize("offsets", [(0, 1, 2), (-1, 0, 1, 2)], ids=["plain", "m-1"])
def test_f1_a_chance_point_below_an_unlabelled_m0_is_a_hit_with_and_without_m_minus_1(tmp_path, offsets):
    """F1: LVNELTEFAK 2+ with its M0..M+2 and one foreign point 6 steps
    below M0: count 1 of 35 exposed without M−1, and 0 of 30 with it (the
    point and every position below M0 taken as its own). With its isotopes
    judged at their own m/z (F2) and the PI's floor (M+4..M+8, the
    oracle's), 1 of 35 either way."""
    t = _targets([("LVNELTEFAK", 2)])
    m0 = float(compile_queries(t, levels=[1], channels=ChannelSettings(n_isotopes=3)).isotopes.mz[0])
    pts = np.array([m0 - 6 * MASS_CLUSTER_SPACING / 2, m0, m0 + 1.00335 / 2, m0 + 2 * 1.00335 / 2])
    plan = compile_queries(t, levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
    r = _ms1_m0(tmp_path, plan, pts, [1e4, 1e5, 6e4, 2e4])[0]
    nat, heavy = O.precursor_atoms("LVNELTEFAK")
    own = O.own_shifts(nat, heavy, m0, 2, 0, min(offsets), 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=True)
    assert own == list(range(4, 9))
    assert (r["count"], r["exposed"]) == (1, 40 - len(own))
    assert (r["dcount"], r["dexp"]) == (1.0, 40.0 - len(own))


@pytest.mark.parametrize("lowest", [-4, -8])
def test_l8_a_labelled_ion_s_lighter_forms_stop_at_its_labelled_atoms(lowest):
    """L-8: PEPTIDEK[Label:13C(6)15N(2)] under ``isotope_offsets`` from −4:
    its M−4 took M−9..M−17 as its own, below its 8 labelled atoms' lightest
    form. Every channel's own positions are the oracle's."""
    p = compile_queries(_targets([("PEPTIDEK[Label:13C(6)15N(2)]", 2)]), levels=[1],
                        channels=ChannelSettings(isotope_offsets=tuple(range(lowest, 3))))  # fmt: skip
    nat, heavy = O.precursor_atoms("PEPTIDEK", mods={7: ("Label:13C(6)15N(2)",)})
    ch = p.isotopes
    got = _own(p, 1, np.arange(ch.n))
    for c in range(ch.n):
        i = int(ch.isotope[c])
        want = O.own_shifts(nat, heavy, float(ch.mz[c]), 2, i, lowest, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=True)  # fmt: skip
        assert got[c] == want, i
        assert min(i + k for k in want) >= -8


# ── F2: isotopes the plan does not place, at their own m/z ──────────────


def test_f2_an_s_rich_ion_s_m_plus_4_is_its_own_at_its_mean(tmp_path):
    """F2: CMCMK 1+'s M+4 (2.3 % of its apex) lies 5 ppm from M−1's k = 5
    position and 17 ppm from M0's k = 4, but the ¹³C spacing put it at 21 to
    23 ppm, so a point there was a chance hit of both."""
    t = _targets([("CMCMK", 1)])
    plan = compile_queries(t, levels=[1], channels=ChannelSettings(isotope_offsets=(-1, 0, 1, 2)))
    m0 = float(plan.isotopes.mz[plan.isotopes.isotope == 0][0])
    nat, _ = O.precursor_atoms("CMCMK")
    P, mean = O.envelope(nat, 8)
    assert 0.02 < P[4] / max(P) < 0.03
    m4 = m0 + (mean[4] - mean[0])
    rows = _ms1_m0(tmp_path, plan, [m0, m0 + 1.00335, m0 + 2.0067, m4], [1e5, 3e4, 2e4, 2e3])
    assert (rows[-1]["count"], rows[0]["count"]) == (0, 0)
    for i in (-1, 0):
        want = O.own_shifts(nat, 0, m0 + i * 1.0033548378, 1, i, -1, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=True)  # fmt: skip
        assert 4 - i in want
        acquired = sum(300.0 <= m0 + i * 1.0033548378 + k * MASS_CLUSTER_SPACING <= 1600.0
                       for k in SHADOW_SHIFTS if k not in want)  # fmt: skip
        assert rows[i]["exposed"] == acquired and rows[i]["dexp"] == float(acquired)


def test_f2_exact_positions_agree_with_the_oracle_at_ms2():
    """F2 at MS2: every fragment channel of S-rich and plain peptides, with
    five fragment isotopes at charges 1 and 2, is given the oracle's own
    positions."""
    names = {B: "b", Y: "y"}
    for sequence, z in (("MMMMMMMMMMMMMMMMK", 3), ("PEPTIDEMK", 2)):
        p = compile_queries(_targets([(sequence, z)]), levels=[2],
                            channels=ChannelSettings(fragment_isotopes=5, max_fragment_charge=2))  # fmt: skip
        ch = p.fragments
        got = _own(p, 2, np.arange(ch.n))
        top = _top(p, O.precursor_atoms(sequence)[0])
        for c in range(ch.n):
            nat, heavy, comp = O.fragment_atoms(sequence, names[int(ch.ion_type[c])], int(ch.position[c]),
                                                complement=True)  # fmt: skip
            want = O.own_shifts_and_losses(nat, heavy, float(ch.mz[c]), int(ch.fragment_charge[c]), int(ch.isotope[c]), 0, 4,
                                           SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=False, envelope_top=top,
                                           complement=comp)  # fmt: skip
            assert got[c] == want, (sequence, c)


# ── PI, 2026-12-26: the exclusion is bounded by the reach ───────────────


class _Ms2Cells:
    name, gated, zero_fills = "r", False, True
    schema = pa.schema([("c", pa.int64()), ("count", pa.int64()), ("exposed", pa.int64()), ("dexp", pa.float64())])

    def reduce(self, batch):
        c = batch.cells(2)
        d = batch.dense(2)
        return pa.table({"c": c.channel, "count": c.shadow_count, "exposed": c.shadow_exposed,
                         "dexp": d.shadow_exposed.numpy()[0, 0, c.channel].astype(float)}, schema=self.schema)  # fmt: skip


@pytest.mark.parametrize("floor", [1e-6, 0.0])
def test_pi_a_placed_isotope_past_the_ion_s_reach_is_not_its_own(tmp_path, floor):
    """The PI's decision (2026-12-26): own-isotope exclusion ends at the
    ion's reach, past which its envelope is exactly 0, even where the plan
    places the isotope. ``<13C><15N>GGG…`` b1⁺ to b3⁺ with 21 fragment
    isotopes: every placed M+4..M+20 was the ion's own (23 of 40 exposed),
    where b1⁺ (natural H₃O: reach 5, the oracle's) has M+4 and M+5 alone,
    and those below the PI's floor of its apex too (40 exposed). With
    ``own_floor=0`` the reach alone decides (the third Claude review of
    §1.3, E4: the floor had masked the mutants ``no_reach_bound`` and
    ``fragment_reach_complement``, b1⁺ [4..20] without the reach), under
    the default isolation, whose envelope (22 isotopes past M0) bounds
    nothing here; b2⁺ and b3⁺ also have their labels' lighter forms (M−4
    and below), the oracle's."""
    seq = "<13C><15N>GGG" + "M" * 40 + "GGG"
    p = compile_queries(_targets([(seq, 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=21))
    top = _top(p, O.precursor_atoms("GGG" + "M" * 40 + "GGG", labels=("13C", "15N"))[0])
    assert O.envelope_top(O.precursor_atoms("GGG" + "M" * 40 + "GGG", labels=("13C", "15N"))[0], tail=1e-6) == 22
    ch = p.fragments
    pick = np.flatnonzero((ch.ion_type == B) & (ch.position < 3) & (ch.fragment_charge == 1) & (ch.isotope == 0))
    mz = np.sort(ch.mz[pick])
    scans = [dict(scan=2, level=2, rt=1.0, mz=mz, intensity=np.full(mz.size, 1e4), isolation_lower=np.nan,
                  isolation_upper=np.nan, precursor_mz=p.precursor_mz[0], activation_type="hcd",
                  scan_window_lower=20.0, scan_window_upper=2000.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "r", scans))
    s = SweepSettings(tolerances={2: (20.0, "ppm")}, shadows={2: ShadowSettings(cells="eligible", own_floor=floor)})
    rows = {r["c"]: r for r in sweep(bundle, p, s, reducers=[_Ms2Cells()]).table("r").to_pylist()}
    lighter = []
    for c in pick:
        local = int(c - ch.offsets[0])
        nat, heavy, comp = O.fragment_atoms("GGG" + "M" * 40 + "GGG", "b", int(ch.position[c]), labels=("13C", "15N"),
                                            complement=True)  # fmt: skip
        want = O.own_shifts(nat, heavy, float(ch.mz[c]), 1, 0, 0, 20, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=False, floor=floor, envelope_top=top, complement=comp)  # fmt: skip
        # and its own water and ammonia losses (the PI, 2026-12-27).
        own = set(O.own_shifts_and_losses(nat, heavy, float(ch.mz[c]), 1, 0, 0, 20, SHADOW_SHIFTS,
                                          MASS_CLUSTER_SPACING, on_spacing=False, floor=floor, envelope_top=top,
                                          complement=comp))  # fmt: skip
        assert rows[local]["exposed"] == 40 - len(own) and rows[local]["dexp"] == 40.0 - len(own)
        assert all(k <= O.reach(nat) for k in want)
        lighter += [k for k in want if k < 0]
    # The labels' lighter forms are among them unfloored; at the floor, b2⁺ and
    # b3⁺ lack at most 3 of their neutrons above it at 99 atom % (the fourth
    # Claude review of §1.3, the PI's purity floor), none at k ≤ −4.
    assert bool(lighter) == (floor == 0)
    b1 = int(pick[np.argmin(ch.position[pick])] - ch.offsets[0])
    assert rows[b1]["exposed"] == (40 if floor else 38)


# ── L-1: runtime modifications are chemistry ────────────────────────────


def test_l1_a_runtime_modification_enters_the_plan_s_chemistry(tmp_path, monkeypatch):
    """L-1: a plan of ``CUSTOM:1`` = C2H2O was read where ``CUSTOM:1`` is
    C3H4O (precursor at 549.79 Th, there 556.80)."""
    from constellation.core.chem.composition import Composition
    from constellation.core.chem.modifications import UNIMOD
    from constellation.massspec.sweep.queries import chemistry_data_digest

    t = _targets([("PEPTK[CUSTOM:1]IDEK", 2)])
    before = chemistry_data_digest()
    # Every table a registration writes is the test's own (the third Claude
    # review of §1.3, L-11: ``_by_alias`` and ``_by_folded`` kept CUSTOM:1, so
    # later tests saw a vocabulary that held it and could not give it).
    for name in ("_by_id", "_by_alias", "_by_folded"):
        monkeypatch.setattr(UNIMOD, name, dict(getattr(UNIMOD, name)))
    UNIMOD.register_custom("CUSTOM:1", "Mine", Composition.from_formula("C2H2O"))
    assert chemistry_data_digest() != before
    compile_queries(t, levels=[1, 2]).write(tmp_path / "p")
    # Another process's registration, by going around the guarded tables.
    dict.pop(UNIMOD._by_id, "CUSTOM:1")
    dict.pop(UNIMOD._by_folded, "custom:1")
    UNIMOD.register_custom("CUSTOM:1", "Mine", Composition.from_formula("C3H4O"))
    with pytest.raises(ValueError, match="chemistry"):
        QueryPlan.read(tmp_path / "p")


# ── L-2: a plan written by main never binds another's targets ───────────


def _plan_rt(rt):
    t = _targets([("PEPTIDEK", 2)], rt_center=rt, rt_library=rt)
    return compile_queries(t, levels=[1, 2])


def _as_main(directory):
    """A plan as main writes it: no chemistry revision, digests or data
    digest in its channel table."""
    _as_legacy(directory)
    path = directory / "channels.parquet"
    t = pq.read_table(path)
    gone = (b"x.massspec.sweep.targets_digest", b"x.massspec.sweep.chemistry_data")
    pq.write_table(t.replace_schema_metadata({k: v for k, v in t.schema.metadata.items() if k not in gone}), path)
    return directory


@pytest.mark.parametrize("written", ["main", "no plan digest"])
def test_l2_a_legacy_plan_does_not_take_another_plan_s_targets(tmp_path, written):
    """L-2: a plan written before targets were bound (by main: no targets
    digest) read another plan's ``targets.parquet`` of the same ids
    (rt_library 55 for 10), and the rewrite bound it; and one with a
    targets digest but no plan digest was not held to it."""
    _plan_rt(10.0).write(tmp_path / "a")
    _plan_rt(55.0).write(tmp_path / "b")
    (_as_main if written == "main" else _as_legacy)(tmp_path / "a")
    shutil.copy(tmp_path / "b" / "targets.parquet", tmp_path / "a" / "targets.parquet")
    with pytest.raises(ValueError, match="not bound|targets are not the ones"):
        QueryPlan.read(tmp_path / "a")
    _plan_rt(None).write(tmp_path / "c")
    QueryPlan.read((_as_main if written == "main" else _as_legacy)(tmp_path / "c"))  # control


# ── L-3: a part's binding cannot be cleared or left behind ──────────────


def _fresh(part):
    """A part made anew from another's values, its source left as the
    class gives it."""
    return type(part)(**{f.name: getattr(part, f.name) for f in fields(part) if f.init and f.name != "source"})


def test_l3_a_failed_plan_stamps_nothing():
    """L-3 (a): a construction refused for its targets left its fresh parts
    stamped with them, so the right targets were then refused."""
    good = _targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)])
    other = _targets([("GGGGGGGK", 2), ("WWWWWWWWWK", 2)])
    plan = compile_queries(good, levels=[1, 2])
    fresh = _fresh(plan.isotopes)
    with pytest.raises(ValueError, match="targets"):
        replace(plan, targets=other, isotopes=fresh)
    replace(plan, isotopes=fresh)


@pytest.mark.parametrize("part", ["isotopes", "fragments", "envelope"])
def test_l3_a_part_s_source_cannot_be_cleared(part):
    """L-3 (b): ``replace(part, source=None)`` on every part took other
    targets under PEPTIDEK's channels."""
    plan = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)]), levels=[1, 2])
    with pytest.raises((ValueError, TypeError)):
        replace(getattr(plan, part), source=None)


# ── L-4: the caller's arrays are copied, not frozen ─────────────────────


def test_l4_making_a_plan_leaves_the_caller_s_arrays_writable():
    """L-4: ``replace(plan, isotopes=..., envelope=..., precursor_charge=...)``
    froze the arrays the caller still held."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2])
    mz = np.array(plan.isotopes.mz, copy=True)
    share = np.array(plan.envelope.share, copy=True)
    charge = np.array(plan.precursor_charge, copy=True)
    made = replace(plan, isotopes=replace(plan.isotopes, mz=mz), envelope=replace(plan.envelope, share=share),
                   precursor_charge=charge)  # fmt: skip
    assert mz.flags.writeable and share.flags.writeable and charge.flags.writeable
    mz[0] += 1.0
    assert made.isotopes.mz[0] == plan.isotopes.mz[0] and not made.isotopes.mz.flags.writeable


# ── L-5: the gated trace's version ──────────────────────────────────────


def test_l5_the_gated_xic_trace_moved_its_schema_version():
    """L-5: M1's case gave 18 gated trace rows at 00800cb and 0 at 1b6a0ed
    under one ``XICTrace`` version (3). A pin of the bump."""
    from constellation.massspec.quant.schemas import XIC_TRACE_SCHEMA_VERSION

    assert XIC_TRACE_SCHEMA_VERSION == 4


# ── L-6: rows that cannot be ────────────────────────────────────────────


@pytest.mark.parametrize("fi", [1, 3])
@pytest.mark.parametrize("column, value", [("fragment_charge", 0), ("fragment_charge", -1), ("fragment_charge", 5),
                                           ("position", 0), ("abundance", 7.0), ("abundance", -1.0)])  # fmt: skip
def test_l6_impossible_fragment_rows_are_refused(fi, column, value):
    """L-6: a whole ion's block given fragment charge 0, −1 or 5 (of a 2+
    precursor), another bond (position 0 is the first bond, b1 or y(n−1),
    so refused by its m/z), or an abundance of 7 or −1 (shares) was read."""
    t = _targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)])
    p = compile_queries(t, levels=[1, 2], channels=ChannelSettings(fragment_isotopes=fi))
    q, c = p.to_tables()
    frag = np.flatnonzero(c.column("kind").to_numpy() == 2)
    position = c.column("position").to_numpy(zero_copy_only=False)
    first = int(np.flatnonzero(position[frag[::fi]] != 0)[0]) if column == "position" else 0
    block = frag[first * fi : (first + 1) * fi]
    values = c.column(column).to_pylist()
    for r in block:
        values[r] = value
    with pytest.raises(ValueError):
        QueryPlan.from_tables(q, _set(c, column, values).replace_schema_metadata(c.schema.metadata), p.targets,
                              envelope=p.envelope.table())  # fmt: skip


@pytest.mark.parametrize("value", [0, 5])
def test_l6_an_impossible_fragment_charge_is_refused_under_the_plan_s_digest(tmp_path, value):
    """L-6, where nothing else looks: a written plan held to its digest is
    not compiled again, so a fragment charge of 0 or 5 (of a 2+ precursor)
    written with it is refused by what the row can be."""
    from constellation.massspec.sweep import queries as Q

    compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2]).write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    c = pq.read_table(path)
    fz = c.column("fragment_charge").to_pylist()
    fz[0] = value
    c = _set(c, "fragment_charge", fz).replace_schema_metadata(c.schema.metadata)
    meta = dict(c.schema.metadata)
    meta[b"x.massspec.sweep.plan_digest"] = Q._plan_digest(pq.read_table(tmp_path / "p" / "queries.parquet"), c,
                                                           meta).encode()  # fmt: skip
    pq.write_table(c.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="fragment charge"):
        QueryPlan.read(tmp_path / "p")


# ── L-7: input checks ───────────────────────────────────────────────────


def test_l7_joint_shares_refuses_rows_that_sum_past_1():
    """L-7 (a): P_F = P_C = [1, 1] and T = [1, 1] gave J = 2."""
    from constellation.massspec.peptide.fragment_envelope import joint_shares

    with pytest.raises(ValueError):
        joint_shares(np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]]))
    with pytest.raises(ValueError):
        joint_shares(np.array([[0.5, 0.3, 0.2]]), np.array([[0.9, 0.9, 0.9]]), np.ones((1, 3)))
    joint_shares(np.array([[0.5, 0.5]]), np.array([[0.6, 0.4]]), np.ones((1, 2)))  # control


def test_l7_isotope_distributions_refuses_counts_of_another_width():
    """L-7 (b): counts of 5 columns were read as the first 5 elements."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS
    from constellation.core.chem.isotopes import isotope_distributions

    counts = np.zeros((1, len(ELEMENT_SYMBOLS)), np.int64)
    counts[0, ELEMENT_SYMBOLS.index("C")] = 10
    with pytest.raises(ValueError):
        isotope_distributions(counts[:, :5], 3)
    isotope_distributions(counts, 3)  # control


def test_l7_fragment_reach_at_takes_the_plan_s_channels_and_their_own_queries():
    """L-7 (c): channel 1.5 was read as 1, −1 as the last, and a
    ``channel_query`` that is not the channels' own gave −1 (unknown, which
    the gate keeps as evidence)."""
    p = _sweep_plan()
    q_of = p.fragments.query_of()
    c1 = np.flatnonzero(q_of == 1)[:3]
    for at, cq in ((np.array([1.5]), np.array([0])), (np.array([-1]), q_of[-1:]),
                   (c1, np.zeros(c1.size, np.int64))):  # fmt: skip
        with pytest.raises(ValueError):
            p.take(np.arange(p.n_queries)).fragment_reach_at(at, cq)
    p.fragment_reach_at(c1, q_of[c1])  # control


@pytest.mark.parametrize("queries", [[-1], [2, 1]])
def test_l7_points_of_takes_ascending_query_numbers(queries):
    """L-7 (d): ``points_of`` took −1 (dying on it) and descending
    queries."""
    p = _sweep_plan()
    with pytest.raises(ValueError, match="quer"):
        p.isolation_envelope.points_of(np.array(queries), 1e-3)


def test_l7_the_dense_view_takes_query_numbers_as_the_batch_does(tmp_path):
    """L-7 (e): ``dense_view`` took [1.0, 2.0], where the batch's own
    accessors refuse it."""
    from constellation.massspec.sweep.dense import dense_view

    p = _sweep_plan()
    b = _batch(p, _bundle(tmp_path, p), queries=np.array([1, 2], np.int64))
    with pytest.raises(ValueError, match="query numbers"):
        dense_view(b, 2, queries=np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="query numbers"):
        b.cells(2, queries=np.array([1.0, 2.0]))
    dense_view(b, 2, queries=np.array([1, 2]))  # control


# ── F4: cells and dense agree with many fragment isotopes ───────────────


def test_f4_cells_and_dense_exposure_agree_at_eight_fragment_isotopes(tmp_path):
    """F4: the review's mutants ``dense_bounds_iso1`` and
    ``reduce_bounds_iso1`` (the plan's isotope bounds read as 1 in one view)
    survived, since at 5 isotopes ``near`` masked ``placed``; at 8 they part.
    Each view's exposure is the oracle's. A pin: both views share one
    computation since this review."""
    names = {B: "b", Y: "y"}
    p = compile_queries(_targets([("GGPEPK", 1)]), levels=[2], channels=ChannelSettings(fragment_isotopes=8),
                        isolation=Isolation(envelope="monoisotopic"))  # fmt: skip
    ch = p.fragments
    mz = np.unique(ch.mz[ch.isotope == 0])
    scans = [dict(scan=2, level=2, rt=1.0, mz=mz, intensity=np.full(mz.size, 1e4), isolation_lower=np.nan,
                  isolation_upper=np.nan, precursor_mz=p.precursor_mz[0], activation_type="hcd",
                  scan_window_lower=20.0, scan_window_upper=2000.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "r", scans))
    s = SweepSettings(tolerances={2: (20.0, "ppm")}, shadows={2: ShadowSettings(cells="eligible")})
    rows = sweep(bundle, p, s, reducers=[_Ms2Cells()]).table("r").to_pylist()
    assert len(rows) == ch.n
    for r in rows:
        c = r["c"]
        assert float(r["exposed"]) == r["dexp"]
        nat, heavy, comp = O.fragment_atoms("GGPEPK", names[int(ch.ion_type[c])], int(ch.position[c]),
                                            complement=True)  # fmt: skip
        want = O.own_shifts_and_losses(nat, heavy, float(ch.mz[c]), 1, int(ch.isotope[c]), 0, 7, SHADOW_SHIFTS,
                                       MASS_CLUSTER_SPACING, on_spacing=False, envelope_top=0, complement=comp)  # fmt: skip
        acquired = sum(20.0 <= ch.mz[c] + k * MASS_CLUSTER_SPACING <= 2000.0 for k in SHADOW_SHIFTS if k not in want)
        assert r["exposed"] == acquired, c


def test_f4_a_transmission_slightly_above_1_is_refused():
    """F4: L4's test held T to [0, 1] at T = 5 only, so a slack of 1e-2
    survived; T = 1 + 1e-3 is refused. A pin."""
    from constellation.massspec.peptide.fragment_envelope import joint_shares

    with pytest.raises(ValueError):
        joint_shares(np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]]), np.array([[1.0 + 1e-3, 1.0]]))


# ── F5: the reach cache costs the queries asked ─────────────────────────


def test_f5_the_reach_cache_holds_the_queries_asked():
    """F5: the first ask allocated two int16 arrays over every fragment
    channel of the plan (41 MiB a worker at 400,000 queries)."""
    peptides = [("PEPTIDEK", 2), ("LVNELTEFAK", 2), ("ELVISLIVESK", 2), ("SAMPLERK", 2)] * 50
    p = compile_queries(_targets(peptides), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    at = np.flatnonzero(p.fragments.query_of() == 7)
    p.fragment_reach_at(at)
    store = p.__dict__["_per_query_caches"]["reach"]
    # One value an ion's block of isotopes since the third Claude review of
    # §1.3 (E2): the asked channels' ions.
    assert store.used * 3 == at.size and store.values.nbytes <= 1024 * 2 * 2
    assert store.values.nbytes < p.fragments.n * 2 * 2


# ── PI, 2026-12-26: and by an abundance floor ───────────────────────────


@pytest.mark.parametrize("charge", [3, 4])
def test_pi_an_own_isotope_below_the_floor_is_chance(tmp_path, charge):
    """The PI's floor (2026-12-26): an own isotope below 10⁻⁶ of its ion's
    apex is not its own. YLYEIARRHPYFYAPELLYYANK (2.9 kDa, reach 448) had 20
    of its 40 positions excluded, 10 of them on isotopes below 10⁻⁶; now
    M+4..M+13, the oracle's, and a point at M0 + 16 steps is a hit, which
    ``own_floor=0`` keeps as its own."""
    sequence = "YLYEIARRHPYFYAPELLYYANK"
    t = _targets([(sequence, charge)])
    plan = compile_queries(t, levels=[1], channels=ChannelSettings(n_isotopes=3))
    m0 = float(plan.isotopes.mz[0])
    nat, heavy = O.precursor_atoms(sequence)
    want = O.own_shifts(nat, heavy, m0, charge, 0, 0, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=True)
    assert want == list(range(4, 14))
    assert _own(plan, 1, [0]) == [want]
    assert len(O.own_shifts(nat, heavy, m0, charge, 0, 0, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=True,
                            floor=0.0)) == 20  # fmt: skip
    point = m0 + 16 * MASS_CLUSTER_SPACING / charge
    scans = [dict(scan=1, level=1, rt=1.0, mz=np.array([m0, point]), intensity=np.array([1e5, 1e3]),
                  scan_window_lower=300.0, scan_window_upper=1600.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    for floor, count, exposed in ((None, 1, 30), (0.0, 0, 20)):
        how = ShadowSettings(cells="eligible") if floor is None else ShadowSettings(cells="eligible", own_floor=floor)
        s = SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: how})
        r = {x["iso"]: x for x in sweep(bundle, plan, s, reducers=[_Ms1Cells()]).table("r").to_pylist()}[0]
        assert (r["count"], r["dcount"], r["exposed"], r["dexp"]) == (count, float(count), exposed, float(exposed))
    from constellation.massspec.sweep.shadows import OWN_ISOTOPE_FLOOR

    # One named constant, in the settings an output records.
    assert OWN_ISOTOPE_FLOOR == 1e-6 and ShadowSettings().describe()["own_floor"] == OWN_ISOTOPE_FLOOR
