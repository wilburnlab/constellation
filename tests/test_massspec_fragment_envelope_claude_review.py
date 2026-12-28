"""The Claude review of §1.3 (2026-12-25; boundaries, science and execution,
``docs/plans/ladder-evidence.md`` §1.3): one test or more per finding, each
failing on 00800cb unless marked a control or a pin (see the section's
table for the counts)."""

from __future__ import annotations

import copy
import pickle
from dataclasses import fields, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.chem.elements import ISOTOPE_MASS_DIFF
from constellation.core.sequence.proforma import parse_proforma
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.fragment_envelope import (
    MODELLED,
    fragment_compositions,
    fragment_envelopes,
    isotope_reach,
    joint_shares,
    substitution_deficits,
)
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.evidence import EvidenceGate, possible_channels
from constellation.massspec.sweep.isolation import Isolation, isolation_envelopes
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.schemas import SWEEP_SCHEMA_VERSION
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS, ShadowSettings
from test_massspec_fragment_envelope import _Gate, _as_legacy, _batch, _bundle, _one, _sweep_plan, _targets

B, Y = int(IonType.B), int(IonType.Y)


def _plan(sequence: str, charge: int = 2, levels=(1, 2), **channels) -> QueryPlan:
    isolation = channels.pop("isolation", Isolation())
    return compile_queries(_targets([(sequence, charge)]), levels=list(levels), channels=ChannelSettings(**channels),
                           isolation=isolation)  # fmt: skip


def _set(table: pa.Table, name: str, values) -> pa.Table:
    i = table.schema.get_field_index(name)
    return table.set_column(i, table.schema.field(i), pa.array(values, table.schema.field(i).type))


# ── H1: a legacy plan is read only where it holds this code's chemistry ──


@pytest.mark.parametrize("tag", ["formula", "FORMULA"])
@pytest.mark.parametrize("levels, isolation", [((1,), Isolation()), ((2,), Isolation(envelope="monoisotopic")),
                                               ((1, 2), Isolation(envelope="monoisotopic"))])  # fmt: skip
def test_h1_a_legacy_plan_of_the_old_formula_reading_is_refused(tmp_path, tag, levels, isolation):
    """H1 (a): before chemistry revision 2 a signed formula read ``H-2`` as
    ``H2`` (``A[formula:H-2]K/2`` at 110.0825 Th, now 108.5708). Such a
    legacy plan was refused only where the tag was spelled ``Formula:`` (a
    case-sensitive pattern); ProForma's tags are case-insensitive. The old
    values are made here as the old code made them, by the formula it read
    (``H2``), and put in the plan of the signed one."""
    new = _plan(f"A[{tag}:H-2]K", levels=levels, isolation=isolation)
    old = _plan("A[Formula:H2]K", levels=levels, isolation=isolation)
    new.write(tmp_path / "p")
    if old.envelope is not None:  # the old plan's envelope, at its own precursor m/z
        old.write(tmp_path / "o")
        (tmp_path / "o" / "isolation.parquet").replace(tmp_path / "p" / "isolation.parquet")
    oq, oc = old.to_tables()
    q = pq.read_table(tmp_path / "p" / "queries.parquet")
    c = pq.read_table(tmp_path / "p" / "channels.parquet")
    q = _set(q, "precursor_mz", oq.column("precursor_mz").to_numpy())
    c = _set(c, "mz_theoretical", oc.column("mz_theoretical").to_numpy())
    c = _set(c, "abundance", oc.column("abundance").to_pylist())
    pq.write_table(q, tmp_path / "p" / "queries.parquet")
    pq.write_table(c, tmp_path / "p" / "channels.parquet")
    with pytest.raises(ValueError, match="under this code's chemistry"):
        QueryPlan.read(_as_legacy(tmp_path / "p"))


@pytest.mark.parametrize("sequence", ["M[UNIMOD:162]K", "A[Formula:Se]K", "A[Formula:Fe]K"])
def test_h1_a_legacy_ms1_plan_of_a_composition_now_unmodelled_is_refused(tmp_path, sequence):
    """H1 (b): an MS1-only plan stores no envelope, so nothing held its
    channels to this code's chemistry: selenium, iron, ¹⁸O and ²H plans from
    before revision 2 were read with the shares then binned (Se
    [0.0077, 0.0010, 0.0816]), where the composition is not modelled now
    (NaN)."""
    p = _plan(sequence, levels=(1,))
    assert np.isnan(p.isotopes.abundance).all()
    p.write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    c = pq.read_table(path)
    old = np.array([0.007743, 0.001035, 0.081634])[: c.num_rows]
    pq.write_table(_set(c, "abundance", old.astype(np.float32)), path)
    with pytest.raises(ValueError, match="MS1 abundances"):
        QueryPlan.read(_as_legacy(tmp_path / "p"))


@pytest.mark.parametrize("sequence", ["AAAG[Label:18O(2)]K", "AAAG[Label:2H(4)]K"])
def test_h1_a_label_its_internal_residue_cannot_hold_is_refused_at_compile(sequence):
    """H1 (b)'s ¹⁸O and ²H cases since the merge of §2 with §1.3: a label
    naming more atoms than its internal glycine holds is refused in core
    (§2's science F5), so no plan of it is written to be read again."""
    from constellation.core.sequence.protein import ImpossibleCompositionError

    with pytest.raises(ImpossibleCompositionError, match="takes more"):
        _plan(sequence, levels=(1,))


@pytest.mark.parametrize("sequence", ["A[formula:H-2]K", "A[Formula:H-2]K", "PEPTIDEK", "M[UNIMOD:162]K"])
def test_h1_a_legacy_plan_of_this_chemistry_is_read_and_written_as_it(tmp_path, sequence):
    """Control for H1, and a false refusal fixed: a legacy plan whose values
    are this code's is read whatever its sequences say (until now a
    ``Formula:`` with a sign was refused by its spelling alone), the same
    plan, and once read is this chemistry's, so writing it says so."""
    p = _plan(sequence, levels=(1, 2), isolation=Isolation(envelope="monoisotopic"))
    p.write(tmp_path / "p")
    got = QueryPlan.read(_as_legacy(tmp_path / "p"))
    np.testing.assert_array_equal(got.precursor_mz, p.precursor_mz)
    np.testing.assert_array_equal(got.isotopes.abundance, p.isotopes.abundance)
    np.testing.assert_array_equal(got.fragments.mz, p.fragments.mz)
    got.write(tmp_path / "q")
    again = QueryPlan.read(tmp_path / "q")
    np.testing.assert_array_equal(again.fragments.mz, p.fragments.mz)


def test_h1_a_legacy_plan_s_derived_precursor_m_z_is_held_to_this_code_s(tmp_path):
    """H1: the derived precursor m/z is recomputed too: a legacy MS2 plan
    under the M0 gate whose precursor m/z (and its envelope's M0 with it) is
    not what its sequence gives now is refused, its fragments unchanged."""
    p = _plan("PEPTIDEK", levels=(2,), isolation=Isolation(envelope="monoisotopic"))
    p.write(tmp_path / "p")
    d = _as_legacy(tmp_path / "p")
    q = pq.read_table(d / "queries.parquet")
    moved = q.column("precursor_mz").to_numpy() + 0.01
    pq.write_table(_set(q, "precursor_mz", moved), d / "queries.parquet")
    e = pq.read_table(d / "isolation.parquet")
    pq.write_table(_set(e, "mz", e.column("mz").to_numpy() + 0.01), d / "isolation.parquet")
    with pytest.raises(ValueError, match="precursor m/z is"):
        QueryPlan.read(d)


def test_h1_a_legacy_plan_s_fragment_m_z_are_held_to_this_code_s(tmp_path):
    """H1: a legacy MS2 plan of a target with its own precursor m/z (none
    derived) whose fragment m/z are the old formula reading's is refused by
    its fragments alone."""
    def plan(sequence):
        t = pa.Table.from_pylist([dict(target_id=0, modified_sequence=sequence, precursor_charge=2,
                                       precursor_mz=300.0)], schema=XIC_TARGET_TABLE)  # fmt: skip
        return compile_queries(t, levels=[2], isolation=Isolation(envelope="monoisotopic"))

    plan("A[formula:H-2]K").write(tmp_path / "p")
    d = _as_legacy(tmp_path / "p")
    c = pq.read_table(d / "channels.parquet")
    old = plan("A[Formula:H2]K").to_tables()[1].column("mz_theoretical").to_numpy()
    pq.write_table(_set(c, "mz_theoretical", old), d / "channels.parquet")
    with pytest.raises(ValueError, match="fragment m/z"):
        QueryPlan.read(d)


def test_h1_a_plan_of_other_chemistry_data_is_held_to_this_code_s(tmp_path):
    """H1 (U1): a plan records the digest of the chemistry data it was
    computed with (elements, UNIMOD, neutral losses); tables of another
    data's plan are recomputed and refused where they differ, read where
    they do not."""
    p = _plan("PEPTIDEK", levels=(1,))
    q, c = p.to_tables()
    key = b"x.massspec.sweep.chemistry_data"
    other = c.replace_schema_metadata({**c.schema.metadata, key: b"0" * 32})
    QueryPlan.from_tables(q, other)
    mz = c.column("mz_theoretical").to_numpy().copy()
    mz[0] += 1e-4
    with pytest.raises(ValueError, match="MS1 m/z"):
        QueryPlan.from_tables(q, _set(other, "mz_theoretical", mz))


# ── F2 (execution): the older reader's rewrite ───────────────────────


def test_f2_a_plan_rewritten_by_an_older_reader_is_refused(tmp_path):
    """F2 (execution; a pin, it holds on 00800cb, untested there): a reader
    from before fragment isotope channels rewrites an expanded plan with its
    isotopes null and no ``fragment_isotopes`` in its settings, so every ion
    comes back three times as M0 (660 channels accepted with the check
    removed)."""
    import json

    p = _sweep_plan(n=3)
    p.write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    c = pq.read_table(path)
    settings = json.loads(c.schema.metadata[b"x.massspec.sweep.channel_settings"])
    settings.pop("fragment_isotopes")
    meta = {**c.schema.metadata, b"x.massspec.sweep.channel_settings": json.dumps(settings).encode()}
    frag = pa.array(c.column("kind").to_numpy() == 2)
    iso = pa.array(np.where(frag.to_numpy(zero_copy_only=False), None,
                            c.column("isotope").to_numpy(zero_copy_only=False)), pa.int8())  # fmt: skip
    c = c.set_column(c.schema.get_field_index("isotope"), "isotope", iso).replace_schema_metadata(meta)
    pq.write_table(c, path)
    with pytest.raises(ValueError, match="names one fragment ion several times"):
        QueryPlan.read(_as_legacy(tmp_path / "p"))


# ── M2 and S2: a shadow on the ion's own isotopes ─────────────────────


class _Ms1Shadows:
    name, gated, zero_fills = "sh", False, True
    schema = pa.schema([("isotope", pa.int64()), ("mz", pa.float64()), ("count", pa.int64()),
                        ("exposed", pa.int64()), ("dense_exposed", pa.float64())])  # fmt: skip

    def reduce(self, batch):
        c = batch.cells(1)
        d = batch.dense(1)
        keep = c.shadow_count >= 0
        dense = d.shadow_exposed.numpy()[0, 0, c.channel[keep]].astype(np.float64)
        return pa.table({"isotope": c.channels.isotope[c.channel_index[keep]].astype(np.int64),
                         "mz": c.channels.mz[c.channel_index[keep]], "count": c.shadow_count[keep],
                         "exposed": c.shadow_exposed[keep], "dense_exposed": dense}, schema=self.schema)  # fmt: skip


def _spacing_count(mz: float, charge: int, isotope: int, bottom: int, top: int) -> int:
    """A channel's positions on its ion's own isotopes, by a loop, where
    nothing of the ion is known but its plan's isotopes (``own_positions``
    without ``own_mz``: the ¹³C spacing from the channel)."""
    n = 0
    for k in SHADOW_SHIFTS:
        j = isotope + k
        pos = mz + k * MASS_CLUSTER_SPACING / charge
        near = abs(mz + k * ISOTOPE_MASS_DIFF / charge - pos) <= 20e-6 * pos
        n += bool(bottom <= j <= top or (j >= 0 and near))
    return n


def _own_count(nat: dict, heavy: int, mz: float, charge: int, isotope: int, bottom: int, top: int) -> int:
    """An MS1 channel's positions on its ion's own isotopes, by the
    independent oracle (``tests/_own_isotope_oracle.py``): one the ion can
    have (``-heavy`` to its reach) that the plan places or whose mean m/z is
    within the position's ±20 ppm."""
    import _own_isotope_oracle as O

    return len(O.own_shifts(nat, heavy, mz, charge, isotope, bottom, top, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=True))  # fmt: skip


def _ms1_shadows(tmp_path, plan, mz, intensity):
    scans = [dict(scan=1, level=1, rt=1.0, mz=np.asarray(mz), intensity=np.asarray(intensity),
                  scan_window_lower=100.0, scan_window_upper=2000.0)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "r", scans))
    t = sweep(bundle, plan, SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: ShadowSettings(cells="eligible")}),
              reducers=[_Ms1Shadows()]).table("sh")  # fmt: skip
    return t.sort_by("isotope")


@pytest.mark.parametrize("lowest", [-4, -8])
def test_m2_an_isotope_placed_below_0_is_the_ion_s_own(tmp_path, lowest):
    """M2: with ``isotope_offsets`` −4..0 (incomplete labelling) M0 counted
    the plan's own M−4 as a chance hit, exposed, while M−4 left M0 out
    (counts [0, 1], exposed [39, 40]). Both are the ion's own; at −8 the
    lightest is past the tolerance of its position, and is its own because
    the plan places it. Since the second Claude review of §1.3 (L-8, F2)
    nothing below M−8 is (the ion has 8 labelled atoms; M−4 had excluded
    M−9..M−17), and above M0 its isotopes are judged at their own m/z.
    Since the fifth Claude review of §1.3 (F-1) a placed lighter form is
    held to the purity floor as a placed natural isotope is: K8's M−4 is
    7.3·10⁻⁷ of its apex, so M0 counts its point as chance (M−8's point
    lies past the tolerance of M0's position)."""
    import _own_isotope_oracle as O

    offsets = tuple(range(lowest, 1))
    p = _plan("PEPTIDEK[Label:13C(6)15N(2)]", levels=(1,), isotope_offsets=offsets)
    ch = p.isotopes
    t = _ms1_shadows(tmp_path, p, [ch.mz[0], ch.mz[-1]], [100.0, 1e5])
    t = t.filter(pa.compute.is_in(t["isotope"], pa.array([lowest, 0], pa.int64())))
    assert t["count"].to_pylist() == ([0, 1] if lowest == -4 else [0, 0])
    nat, heavy = O.precursor_atoms("PEPTIDEK", mods={7: ("Label:13C(6)15N(2)",)})
    assert len(heavy) == 8  # its labels (the oracle names them since the third Claude review of §1.3)
    want = [40 - _own_count(nat, heavy, float(m), 2, i, lowest, 0) for m, i in zip(t["mz"].to_pylist(), [lowest, 0])]
    assert t["exposed"].to_pylist() == want and t["dense_exposed"].to_pylist() == [float(x) for x in want]
    assert want[1] < 39  # its own lightest, and the lighter forms within tolerance


def test_s2_a_lone_ion_s_envelope_is_not_its_own_chance(tmp_path):
    """S2 (the Claude review of §1.5, moved here): the lattice step and the
    ¹³C spacing part by 0.00286/z Th a step, so an ion alone with its
    envelope found its own isotopes at |k| = 4.. within ±20 ppm: h = 11 at
    1000 Th 2+, rising with its own intensity. Every one of its isotopes
    above the PI's floor (10⁻⁶ of its apex, 2026-12-26; the oracle's) in the
    scan, it now finds none; a point at a position away from M0 that is
    none of its isotopes (6 steps below the unlabelled ion's M0, since the
    second Claude review of §1.3: its isotopes are judged at their own m/z)
    is still a hit."""
    import _own_isotope_oracle as O

    sequence = "SAMPLERSAMPLERSAMPK"
    p = _plan(sequence, levels=(1,))
    z = 2
    m0 = float(p.isotopes.mz[0])
    nat, heavy = O.precursor_atoms(sequence)
    shares, _ = O.envelope(nat, 40)
    kept = int(np.flatnonzero(np.asarray(shares) >= O.FLOOR * max(shares)).max()) + 1
    envelope = m0 + np.arange(kept) * ISOTOPE_MASS_DIFF / z
    t = _ms1_shadows(tmp_path / "a", p, envelope, np.full(kept, 1e5))
    assert t["count"].to_pylist() == [0, 0, 0]
    top = int(p.isotopes.isotope.max())
    want = [40 - _own_count(nat, heavy, float(m), z, i, 0, top)
            for m, i in zip(t["mz"].to_pylist(), t["isotope"].to_pylist())]  # fmt: skip
    assert t["exposed"].to_pylist() == want and min(want) <= 32
    far = m0 - 6 * MASS_CLUSTER_SPACING / z
    t = _ms1_shadows(tmp_path / "b", p, np.r_[envelope[:3], far], np.full(4, 1e5))
    assert t["count"].to_pylist()[0] == 1


def test_s2_an_ion_s_isotope_bounds_are_its_query_s_at_its_charge():
    """One charge of a query is one ion: its MS1 channels' lowest and
    highest isotope are taken among that charge's channels alone, and a
    fragment's are its block's."""
    from types import SimpleNamespace

    from constellation.massspec.peptide.channels import FRAGMENTS, ISOTOPES
    from constellation.massspec.sweep.shadows import isotope_bounds

    ms1 = SimpleNamespace(kind=ISOTOPES, offsets=np.array([0, 5, 7]), precursor_charge=np.array([2, 2, 2, 3, 3, 2, 2]),
                          isotope=np.array([0, 1, 2, -1, 0, 0, 1]))  # fmt: skip
    lo, hi = isotope_bounds(ms1, np.array([0, 3, 4, 6]), 1)
    assert lo.tolist() == [0, -1, -1, 0] and hi.tolist() == [2, 0, 0, 1]
    frag = SimpleNamespace(kind=FRAGMENTS)
    lo, hi = isotope_bounds(frag, np.array([4, 9]), 3)
    assert lo.tolist() == [0, 0] and hi.tolist() == [2, 2]


@pytest.mark.parametrize("charge, counts", [
    (1, [0, 0, 1, 2, 4, 7, 11]), (2, [0, 2, 5, 8, 11, 18, 20]), (3, [1, 5, 9, 13, 18, 20, 20]),
    (4, [2, 8, 13, 19, 20, 20, 20]),
])  # fmt: skip
def test_s2_own_positions_are_the_measured_table(charge, counts):
    """S2: the positions excluded for a monoisotopic channel are the §1.5
    fork's measured table (``docs/plans/sweep.md``), by m/z and charge."""
    from constellation.massspec.sweep.shadows import own_positions

    how = ShadowSettings()
    mz = np.array([200.0, 400.0, 600.0, 800.0, 1000.0, 1500.0, 2000.0])
    n = mz.size
    bits = own_positions(np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), mz,
                         np.full(n, charge), how)  # fmt: skip
    got = [bin(int(b)).count("1") for b in bits]
    # Only the monoisotopic channel's own M0 (k = 0) is not a shift: the
    # table counts the positive positions within tolerance.
    assert got == counts
    assert got == [_spacing_count(float(m), charge, 0, 0, 0) for m in mz]


# ── M1 and the gate ───────────────────────────────────────────────────


def _m20(isolation):
    seq = "<13C><15N>GGG" + "M" * 40 + "GGG"
    p = compile_queries(_targets([(seq, 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=21),
                        isolation=isolation)  # fmt: skip
    c = p.fragments
    pick = (c.isotope == 20) & (c.fragment_charge == 1) & (((c.ion_type == B) & (c.position < 3))
                                                           | ((c.ion_type == Y) & (c.position >= 42)))  # fmt: skip
    return p, np.sort(c.mz[pick])


@pytest.mark.parametrize("isolation", [Isolation(), Isolation(envelope="monoisotopic")], ids=["modelled", "mono"])
def test_m1_the_reach_rule_holds_where_the_envelope_is_not_modelled(tmp_path, isolation):
    """M1: six b/y M+20 channels of ions that can carry at most 19 passed the
    gate (best 6) under ``Isolation(envelope="monoisotopic")``, whose
    envelope is not modelled: a fragment's reach is its atoms', whatever the
    window."""
    p, m = _m20(isolation)
    scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0), isolation_lower=np.nan,
                  isolation_upper=np.nan, precursor_mz=p.precursor_mz[0], activation_type="hcd",
                  scan_window_lower=20.0, scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "no", scans))
    t = sweep(bundle, p, SweepSettings(tolerances={2: (20.0, "ppm")}, gate=EvidenceGate()), reducers=[_Gate()]).table("g")
    assert t["best"][0].as_py() == 0 and not t["passed"][0].as_py()


def test_m1_an_unmodelled_envelope_still_keeps_what_its_ion_can_carry(tmp_path):
    """Control for M1 (kills the mutant that drops the unmodelled branch):
    PEPTIDEMK's y M+1 ions in a window of M0 alone are no evidence where the
    envelope is modelled, and are where it is not (nothing is known of the
    window, and the ions can carry one neutron)."""
    for isolation, best in ((Isolation(), 0), (Isolation(envelope="monoisotopic"), 8)):
        p = compile_queries(_targets([("PEPTIDEMK", 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3),
                            isolation=isolation)  # fmt: skip
        ch = p.fragments
        m = np.sort(ch.mz[(ch.isotope == 1) & (ch.fragment_charge == 1) & (ch.ion_type == Y)])
        pm = float(p.precursor_mz[0])
        scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0),
                      isolation_lower=pm - 0.1, isolation_upper=pm + 0.1, precursor_mz=pm, activation_type="hcd",
                      scan_window_lower=100.0, scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
        bundle = write_bundle_manifest(write_bundle(tmp_path / isolation.envelope, "m0", scans))
        t = sweep(bundle, p, SweepSettings(tolerances={2: (20.0, "ppm")}, gate=EvidenceGate()),
                  reducers=[_Gate()]).table("g")  # fmt: skip
        assert t["best"][0].as_py() == best, isolation


def test_the_gate_holds_a_fragment_isotope_to_its_complement_s_reach():
    """Kills the surviving mutant ``gate_reach_complement``: y(n−1) M+1 of
    G + 30 W + K at 4+ (complement b1 = G, reach 8) can be evidence in a
    window sending M+2..M+9 (k − i ≤ 8), not in one sending M+10 on."""
    p = compile_queries(_targets([("G" + "W" * 30 + "K", 4)]), levels=[2],
                        channels=ChannelSettings(fragment_isotopes=2, max_fragment_charge=1))  # fmt: skip
    env, ch = p.isolation_envelope, p.fragments
    mz = env.mz[: int(env.counts(np.array([0]))[0])]
    assert mz.size > 12
    y = np.flatnonzero((ch.ion_type == Y) & (ch.position == 0) & (ch.isotope == 1))[0]
    rf, rc = p.fragment_reach
    assert rc[y] == 8 and rf[y] > 12
    half = 0.25 / 4
    at, q = np.array([y]), np.array([0])
    assert possible_channels(p, ch, at, q, mz[2] - half, mz[9] + half)[0]
    assert not possible_channels(p, ch, at, q, mz[10] - half, mz[-1] + half)[0]


# ── F1 (execution): the reach costs the queries asked ─────────────────


def test_f1_the_gate_s_reach_composes_the_queries_asked_alone(monkeypatch):
    """F1 (execution): the first gated window group composed every ion of the
    plan, once in each scan-major worker (9.6 KiB a query; 83 % of a sweep
    of 11 active queries among 80,000). A window group of one query composes
    that query's ions, once."""
    from constellation.massspec.peptide import fragment_envelope as fe

    p = _sweep_plan(n=3)
    seen = []
    real = fe.fragment_compositions

    def counting(parsed, peptide, *a, **k):
        seen.append(len(parsed))
        return real(parsed, peptide, *a, **k)

    monkeypatch.setattr(fe, "fragment_compositions", counting)
    ch = p.fragments
    at = np.arange(ch.offsets[1], ch.offsets[2])
    q = np.full(at.size, 1)
    env = p.isolation_envelope
    lo, hi = env.mz[env.offsets[1]] - 0.5, env.mz[env.offsets[2] - 1] + 0.5
    got = possible_channels(p, ch, at, q, lo, hi)
    assert seen == [1]
    possible_channels(p, ch, at, q, lo, hi)
    assert seen == [1]  # kept
    monkeypatch.setattr(fe, "fragment_compositions", real)
    fresh = _sweep_plan(n=3)
    whole = fresh.fragment_reach
    np.testing.assert_array_equal(got, possible_channels(fresh, fresh.fragments, at, q, lo, hi))
    np.testing.assert_array_equal(p.fragment_reach[0], whole[0])


# ── M3, F3, M4: what a plan is bound to ───────────────────────────────


def _decoy_plan(decoy, pid, rt):
    t = pa.Table.from_pylist([dict(target_id=0, modified_sequence="PEPTIDEK", precursor_charge=2, is_decoy=decoy,
                                   precursor_id=pid, rt_center=rt)], schema=XIC_TARGET_TABLE)  # fmt: skip
    return compile_queries(t, levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))


def test_m3_a_plan_s_targets_are_bound_to_it(tmp_path):
    """M3: another plan's ``targets.parquet`` of the same ids, sequences and
    charges was read with a plan (``is_decoy`` and ``precursor_id``
    flipped, its retention times another's)."""
    import shutil

    # The same decoy flag and ids: only the retention time differs, which
    # nothing but the targets' digest holds.
    _decoy_plan(False, 111, 10.0).write(tmp_path / "a")
    _decoy_plan(False, 111, 55.0).write(tmp_path / "b")
    shutil.copy(tmp_path / "b" / "targets.parquet", tmp_path / "a" / "targets.parquet")
    with pytest.raises(ValueError, match="targets"):
        QueryPlan.read(tmp_path / "a")


def test_m3_given_targets_that_contradict_the_query_table_are_refused():
    """M3, for tables given rather than read: targets whose decoy flag or
    precursor id is not the query table's are refused."""
    p = _decoy_plan(False, 111, 10.0)
    q, c = p.to_tables()
    other = _decoy_plan(True, 999, 10.0).targets
    with pytest.raises(ValueError, match="targets are not the plan's"):
        QueryPlan.from_tables(q, c, other)


def test_m3_a_revisioned_plan_without_its_targets_digest_is_refused(tmp_path):
    """M3: the targets digest is required of a plan of a chemistry revision
    (one written before it is compiled again)."""
    from constellation.massspec.sweep import queries as Q

    _one("PEPTIDEK").write(tmp_path / "p")
    path = tmp_path / "p" / "channels.parquet"
    c = pq.read_table(path)
    meta = {k: v for k, v in c.schema.metadata.items() if k != b"x.massspec.sweep.targets_digest"}
    qt = pq.read_table(tmp_path / "p" / "queries.parquet")
    meta[b"x.massspec.sweep.plan_digest"] = Q._plan_digest(qt, c, meta).encode()
    pq.write_table(c.replace_schema_metadata(meta), path)
    with pytest.raises(ValueError, match="not bound"):
        QueryPlan.read(tmp_path / "p")


def test_f3_targets_swapped_under_a_plan_s_channels_are_refused_on_every_route():
    """F3 (execution): ``replace(plan, targets=..., source_digest=None)`` and
    the constructor took other targets of the same lengths and charges
    under PEPTIDEK's channels (a conditional share of 1.267)."""
    plan = _sweep_plan(peptides=[("PEPTIDEK", 2), ("LVNELTEFAK", 2)])
    other = _targets([("GGGGGGGK", 2), ("WWWWWWWWWK", 2)])
    with pytest.raises(ValueError, match="targets"):
        replace(plan, targets=other)
    with pytest.raises((ValueError, TypeError)):
        replace(plan, targets=other, source_digest=None)
    args = {f.name: getattr(plan, f.name) for f in fields(plan) if f.init}
    with pytest.raises(ValueError, match="targets"):
        QueryPlan(**{**args, "targets": other})
    # And another plan's channels under these targets.
    theirs = _sweep_plan(peptides=[("GGGGGGGK", 2), ("WWWWWWWWWK", 2)])
    with pytest.raises(ValueError, match="targets"):
        replace(plan, fragments=theirs.fragments)
    QueryPlan(**args)  # control: its own parts


@pytest.mark.parametrize("how", ["pickle", "deepcopy"])
def test_m4_a_copied_plan_is_frozen(how):
    """M4: a pickled or deep-copied plan's arrays came back writable, so its
    fragment isotopes could be set under ``fragment_isotopes=1`` and pass the
    KL scorer's settings-only check."""
    p = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2])
    q = pickle.loads(pickle.dumps(p)) if how == "pickle" else copy.deepcopy(p)
    for array in (q.fragments.isotope, q.fragments.mz, q.precursor_mz, q.envelope.share):
        with pytest.raises(ValueError):
            array[0] = array[0]
    np.testing.assert_array_equal(q.fragments.mz, p.fragments.mz)


def test_m4_cached_results_are_frozen_and_caller_arrays_copied():
    """M4: ``fragment_reach``, ``isolation_points`` and the monoisotopic
    envelope were writable (``plan.fragment_reach[0][0] = 99`` reached the
    gate), and ``replace(plan, precursor_charge=arr)`` froze the caller's
    ``arr``."""
    p = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)]), levels=[1, 2],
                        channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip
    f, _ = p.fragment_reach
    with pytest.raises(ValueError):
        f[0] = 99
    with pytest.raises(ValueError):
        p.isolation_points[1][0] = 1.0
    with pytest.raises(ValueError):
        p.precursor_order[0] = 1
    mono = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1])
    with pytest.raises(ValueError):
        mono.isolation_envelope.mz[0] = 1.0
    arr = np.array(p.precursor_charge, copy=True)
    r = replace(p, precursor_charge=arr)
    assert arr.flags.writeable and r.precursor_charge is not arr
    arr[0] = 5
    assert r.precursor_charge[0] == 2


# ── Science F1 and F3 ─────────────────────────────────────────────────


@pytest.mark.parametrize("label", ["<D>", "<18O>"])
@pytest.mark.parametrize("n", [1, 3])
def test_science_f1_a_global_h_or_o_label_is_unmodelled_and_others_unchanged(tmp_path, label, n):
    """Science F1: a plan with ``<18O>LVNELTEFAK`` compiled, then
    ``fragment_envelope`` raised for the whole sweep, PEPTIDEK's J with it.
    The labelled query's rows are NaN with the reason ``label_refused``; the
    other's equal its own plan's bit for bit."""
    peptides = [("PEPTIDEK", 2), (f"{label}LVNELTEFAK", 2)]
    mixed = _sweep_plan(n=n, peptides=peptides)
    alone = _sweep_plan(n=n, peptides=peptides[:1])
    bundle = _bundle(tmp_path / "m", mixed)
    f = _batch(mixed, bundle).fragment_envelope(2)
    g = _batch(alone, _bundle(tmp_path / "a", alone)).fragment_envelope(2)
    from constellation.massspec.peptide.fragment_envelope import LABEL_REFUSED

    entry = f.query[f.pair_of()]
    labelled = entry == 1
    assert labelled.any() and np.isnan(f.joint[labelled]).all()
    assert (f.reason[labelled] == LABEL_REFUSED).all()
    mine = entry == 0
    assert np.isfinite(f.joint[mine]).any()
    # PEPTIDEK's pairs are its own scans in both runs, in scan order.
    np.testing.assert_array_equal(f.share[f.query == 0], g.share)
    np.testing.assert_array_equal(f.joint[mine], g.joint)
    np.testing.assert_array_equal(f.reason[mine], g.reason)
    np.testing.assert_array_equal(mixed.fragments.mz[: mixed.fragments.offsets[1]], alone.fragments.mz)


def test_science_f3_the_envelope_is_exactly_zero_beyond_reach():
    """Science F3: P_F and P_C were FFT noise (up to 1.15e-16) past the
    reach, which the gate calls impossible; a log J there was finite."""
    peptides = [parse_proforma(s) for s in ("GVK", "VKK", "WGW", "<13C>GAK", "GAK[Label:13C(6)15N(2)]")]
    pep, it, pos = [], [], []
    for i, pf in enumerate(peptides):
        for bond in range(len(pf.sequence) - 1):
            for t in (B, Y):
                pep.append(i), it.append(t), pos.append(bond)
    c = fragment_compositions(peptides, np.array(pep), np.array(it), np.array(pos))
    rf, rc = isotope_reach(c)
    e = fragment_envelopes(c, np.full(len(pep), 80))
    cols = np.arange(80)[None, :]
    assert (e.fragment[cols > rf[:, None]] == 0).all()
    assert (e.complement[cols > rc[:, None]] == 0).all()
    j = joint_shares(e.fragment, e.complement, np.ones((len(pep), 80)))
    assert (j[(cols > rf[:, None])[:, : j.shape[1]]] == 0).all()


def test_a_global_label_s_deficit_counts_the_chain_s_termini():
    """Kills the surviving mutant ``deficit_no_termini``: the C-terminal
    residue holds the chain's OH and the N-terminal one its H, so
    ``PEPTIDEK[Label:18O(2)]`` and ``AAAKG[Formula:O-2]`` are modelled."""
    pfs = [parse_proforma(s) for s in ("PEPTIDEK[Label:18O(2)]", "AAAKG[Formula:O-2]", "AAAG[Label:18O(2)]K")]
    assert substitution_deficits(pfs).tolist() == [False, False, True]
    c = fragment_compositions(pfs[:1], np.array([0]), np.array([Y]), np.array([0]))
    assert c.reason.tolist() == [MODELLED]


def test_a_selenium_envelope_is_m0_alone_beside_a_modelled_one():
    """Kills ``isolation_unknown_rows`` by assertion (it was caught only by
    the process exhausting memory): selenium's envelope is M0 alone, share
    1, not modelled, and PEPTIDEK's beside it is its own."""
    pfs = [parse_proforma("M[UNIMOD:162]K"), parse_proforma("PEPTIDEK")]
    pmz = np.array([200.0, 464.7])
    e = isolation_envelopes(pfs, np.array([0, 1]), np.array([2, 2]), pmz, Isolation())
    assert e.modelled.tolist() == [False, True]
    assert e.counts(np.array([0]))[0] == 1 and e.share[0] == 1.0 and e.mz[0] == 200.0
    alone = isolation_envelopes(pfs[1:], np.array([0]), np.array([2]), pmz[1:], Isolation())
    np.testing.assert_array_equal(e.share[1:], alone.share)


def test_mutant_mz_rising_an_isotope_block_must_rise():
    """Kills ``mz_rising``: a fragment block whose M+1 lies below its M0 is
    refused."""
    q, c = _one("PEPTIDEK").to_tables()
    mz = c.column("mz_theoretical").to_numpy().copy()
    frag = np.flatnonzero(c.column("kind").to_numpy() == 2)
    mz[frag[1]] = mz[frag[0]] - 0.5
    with pytest.raises(ValueError, match="rise"):
        QueryPlan.from_tables(q, _set(c, "mz_theoretical", mz))


def test_mutant_defects_no_bound_a_numerical_fault_is_raised(monkeypatch):
    """Kills ``defects_no_bound`` by fault injection: a bin mean outside what
    its isotopes allow raises, never reaches a channel."""
    from constellation.core.chem import isotopes as I

    monkeypatch.setattr(I, "_defect_per_neutron", lambda: 0.0)
    with pytest.raises(RuntimeError, match="numerical fault"):
        I.isotope_mass_defects(_counts(I), 4)


def _counts(I):
    out = np.zeros((1, len(I.ELEMENT_SYMBOLS)), np.int64)
    for symbol, n in (("C", 10), ("H", 16), ("N", 2), ("O", 4), ("S", 1)):
        out[0, I.ELEMENT_SYMBOLS.index(symbol)] = n
    return out


# ── L1 to L5 ──────────────────────────────────────────────────────────


def test_l1_the_shadow_meaning_moved_the_sweep_schema():
    """L1: the shadows' meaning changed (M7, M2, S2) under one schema
    version (12)."""
    assert SWEEP_SCHEMA_VERSION >= 13


@pytest.mark.parametrize("accessor", ["eligible", "header", "cells", "shadows_of", "eligible_cells_of"])
@pytest.mark.parametrize("queries", [[0], [2, 1]])
def test_l2_every_accessor_takes_the_batch_s_queries_alone(tmp_path, accessor, queries):
    """L2: ``eligible``, ``header``, ``cells`` and ``shadows_of`` returned
    rows of query 0 for a batch of queries [1, 2], and took them
    descending."""
    p = _sweep_plan()
    b = _batch(p, _bundle(tmp_path, p), queries=np.array([1, 2], np.int64))
    f = getattr(b, accessor)
    # Refused by the accessor itself, which the message names.
    with pytest.raises(ValueError, match=rf"^{accessor}\(queries="):
        f(2, queries=np.array(queries, np.int64))


@pytest.mark.parametrize("edit", ["frag_charge", "ms1_charge", "ms1_nan_mz", "frag_negative_mz", "ms1_abundance",
                                  "ms1_null_isotope", "evidence_keys"])  # fmt: skip
def test_l3_channel_rows_that_contradict_their_query_are_refused(edit):
    """L3: ``from_tables`` accepted each of these edits of ``to_tables``'
    output (fragment isotopes 1)."""
    p = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2])
    q, c = p.to_tables()
    kind = c.column("kind").to_numpy()
    ms1, frag = np.flatnonzero(kind == 1), np.flatnonzero(kind == 2)
    if edit in ("frag_charge", "ms1_charge"):
        z = c.column("precursor_charge").to_numpy(zero_copy_only=False).copy()
        z[(frag if edit == "frag_charge" else ms1)[0]] = 3 if edit == "frag_charge" else 5
        c = _set(c, "precursor_charge", z)
    elif edit in ("ms1_nan_mz", "frag_negative_mz"):
        mz = c.column("mz_theoretical").to_numpy().copy()
        mz[ms1[0] if edit == "ms1_nan_mz" else frag[0]] = np.nan if edit == "ms1_nan_mz" else -mz[frag[0]]
        c = _set(c, "mz_theoretical", mz)
    elif edit == "ms1_abundance":
        a = c.column("abundance").to_pylist()
        a[ms1[0]] = 7.0
        c = _set(c, "abundance", a)
    elif edit == "ms1_null_isotope":
        iso = c.column("isotope").to_pylist()
        iso[ms1[1]] = None
        c = _set(c, "isotope", iso)
    else:
        c = _set(c, "evidence_key", np.zeros(c.num_rows, np.int32))
    with pytest.raises(ValueError):
        QueryPlan.from_tables(q, c)


@pytest.mark.parametrize("call", ["defects_float", "defects_bool", "defects_n_float", "defects_n_bool",
                                  "envelopes_nan", "envelopes_float", "joint_t_negative", "joint_t_big",
                                  "joint_p_negative", "joint_isotope_float", "compositions_float",
                                  "channel_counts_negative", "envelope_counts_negative"])  # fmt: skip
def test_l4_impossible_inputs_are_refused(call):
    """L4: the new pure functions truncated, wrapped or extrapolated
    impossible inputs (a count of 10.7 read as 10, ``n_peaks`` True as 1, a
    width of NaN as no envelope, T = 5 giving J = 4.14, ``counts([-1])``
    −168)."""
    from constellation.core.chem import isotopes as I

    counts = _counts(I)
    pf = [parse_proforma("PEPTIDEK")]
    c = fragment_compositions(pf, np.array([0]), np.array([B]), np.array([2]))
    e = fragment_envelopes(c, np.array([4]))
    p = _sweep_plan()
    run = {
        "defects_float": lambda: I.isotope_mass_defects(counts + 0.7, 4),
        "defects_bool": lambda: I.isotope_mass_defects(counts.astype(bool), 4),
        "defects_n_float": lambda: I.isotope_mass_defects(counts, 2.5),
        "defects_n_bool": lambda: I.isotope_mass_defects(counts, True),
        "envelopes_nan": lambda: fragment_envelopes(c, np.array([np.nan])),
        "envelopes_float": lambda: fragment_envelopes(c, np.array([2.7])),
        "joint_t_negative": lambda: joint_shares(e.fragment, e.complement, -np.ones((1, 4))),
        "joint_t_big": lambda: joint_shares(e.fragment, e.complement, np.full((1, 4), 5.0)),
        "joint_p_negative": lambda: joint_shares(-0.5 * e.fragment, e.complement, np.ones((1, 4))),
        "joint_isotope_float": lambda: joint_shares(e.fragment, e.complement, np.ones((1, 4)), np.array([2.7])),
        "compositions_float": lambda: fragment_compositions(pf, np.array([0]), np.array([B]), np.array([2.5])),
        "channel_counts_negative": lambda: p.fragments.counts(np.array([-1])),
        "envelope_counts_negative": lambda: p.isolation_envelope.counts(np.array([-1])),
    }[call]
    with pytest.raises((ValueError, TypeError)):
        run()


def test_l5_duplicate_ion_types_are_refused():
    """L5: ``ChannelSettings(ion_types=(B, B, Y))`` compiled duplicate b ions
    (and a legacy plan of them was refused as an older reader's rewrite)."""
    with pytest.raises(ValueError, match="series more than once"):
        ChannelSettings(ion_types=(IonType.B, IonType.B, IonType.Y))


def test_l2_l3_controls_pass_their_own(tmp_path):
    """Controls: a batch's own queries ascending, and a plan's own tables."""
    p = _sweep_plan()
    b = _batch(p, _bundle(tmp_path, p), queries=np.array([1, 2], np.int64))
    for name in ("eligible", "header", "cells", "shadows_of"):
        getattr(b, name)(2, queries=np.array([1, 2], np.int64))
    QueryPlan.from_tables(*p.to_tables())

