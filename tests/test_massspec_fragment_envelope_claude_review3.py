"""The third Claude review of ladder-evidence §1.3 (2026-12-26): each
finding's test, failing on 66ba85b.

Reports: ``/var/tmp/ladder-review/claude/f13c-boundaries.md`` (M-1, M-2,
L-1 … L-12) and ``/var/tmp/ladder-review/claude/f13c-science-exec.md``
(S2 … S6, E1 … E5). Own positions are checked against the independent
oracle (``tests/_own_isotope_oracle.py``), itself fixed here (S2) and
cross-checked against the reviewer's.
"""

from __future__ import annotations

import pickle
import tracemalloc
from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import _own_isotope_oracle as O
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.massspec.peptide.channels import ChannelSettings, Channels
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.chromatogram import XicTraceReducer
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.queries import QueryPlan
from constellation.massspec.sweep.shadows import MASS_CLUSTER_SPACING, SHADOW_SHIFTS, ShadowSettings
from test_massspec_fragment_envelope_claude_review2 import _Ms1Cells

B, Y = int(IonType.B), int(IonType.Y)
_NAMES = {B: "b", Y: "y"}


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


# ── Own positions against the oracle (S3 … S6, E4) ──────────────────────


#: (sequence, charge, the oracle's sequence, modifications by residue,
#: global labels, C-terminal modifications)
_CASES = {
    "silac-k8": ("PEPTIDEK[Label:13C(6)15N(2)]", 2, "PEPTIDEK", {7: ("Label:13C(6)15N(2)",)}, (), ()),
    "silac-r10": ("LVNELTEFAR[Label:13C(6)15N(4)]", 2, "LVNELTEFAR", {9: ("Label:13C(6)15N(4)",)}, (), ()),
    "18o2": ("PEPTIDEK-[Label:18O(2)]", 1, "PEPTIDEK", {}, (), ("Label:18O(2)",)),
    "dimethyl-d4": ("[Dimethyl:2H(4)]-PEPTIDEK[Dimethyl:2H(4)]", 2, "PEPTIDEK",
                    {0: ("Dimethyl:2H(4)",), 7: ("Dimethyl:2H(4)",)}, (), ()),
    "15n": ("<15N>PEPTIDEK", 2, "PEPTIDEK", {}, ("15N",), ()),
    "13c15n": ("<13C><15N>GGGMMMMMMMMMMGGGK", 2, "GGGMMMMMMMMMMGGGK", {}, ("13C", "15N"), ()),
    "se": ("PEPTIDEM[Delta:S(-1)Se(1)]K", 2, "PEPTIDEMK", {7: ("Delta:S(-1)Se(1)",)}, (), ()),
}  # fmt: skip


def _ms1_mismatches(case: str, floor: float, offsets=(-1, 0, 1, 2)) -> list:
    seq, z, plain, mods, labels, cterm = _CASES[case]
    p = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=offsets))
    ch = p.isotopes
    nat, heavy = O.precursor_atoms(plain, mods=mods, labels=labels, cterm=cterm)
    got = p.own_positions_at(1, np.arange(ch.n), ShadowSettings(own_floor=floor))
    bad = []
    for c in range(ch.n):
        want = O.own_shifts(nat, heavy, float(ch.mz[c]), int(ch.precursor_charge[c]), int(ch.isotope[c]),
                            min(offsets), max(offsets), SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=True,
                            floor=floor)  # fmt: skip
        if _shifts(got[c]) != sorted(want):
            bad.append((c, _shifts(got[c]), sorted(want)))
    return bad


def _ms2_mismatches(case: str, floor: float, isolation: str) -> list:
    seq, z, plain, mods, labels, cterm = _CASES[case]
    p = compile_queries(_targets([(seq, z)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3),
                        isolation=Isolation(envelope=isolation))  # fmt: skip
    ch = p.fragments
    got = p.own_positions_at(2, np.arange(ch.n), ShadowSettings(own_floor=floor))
    pnat, _ = O.precursor_atoms(plain, mods=mods, labels=labels, cterm=cterm)
    env = p.isolation_envelope
    if isolation == "monoisotopic":
        top = 0
    elif env.modelled[0]:
        # The plan's envelope stops at its isolation's tail; the own rule's
        # at its own (decision (d) of the fourth Claude review of §1.3).
        assert O.envelope_top(pnat, tail=1e-6) == int(env.counts()[0]) - 1
        top = O.envelope_top(pnat)
    else:
        top = None
    bad = []
    for c in range(ch.n):
        if int(ch.loss[c]) or int(ch.ion_type[c]) not in _NAMES:
            continue
        i, zc, mz = int(ch.isotope[c]), int(ch.fragment_charge[c]), float(ch.mz[c])
        nat, heavy, comp = O.fragment_atoms(plain, _NAMES[int(ch.ion_type[c])], int(ch.position[c]), mods=mods,
                                            labels=labels, cterm=cterm, complement=True)  # fmt: skip
        # A channel the plan places on the ¹³C spacing (a selenium peptide's)
        # is read so; the others at their isotope's mean.
        spaced = abs((mz - float(ch.mz[c - i])) * zc - i * O.DELTA) < 1e-6
        want = O.own_shifts(nat, heavy, mz, zc, i, 0, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, on_spacing=spaced,
                            floor=floor, envelope_top=top, complement=comp)  # fmt: skip
        # and its own water and ammonia losses (PI, 2026-12-27).
        want = set(want) | set(O.own_loss_shifts(nat, mz, zc, i, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, floor=floor,
                                                 highest=O.ion_highest(nat, floor=floor, envelope_top=top,
                                                                       complement=comp),
                                                 m0=float(ch.mz[c - i])))  # fmt: skip
        if _shifts(got[c]) != sorted(want):
            bad.append((c, _shifts(got[c]), sorted(want)))
    return bad


@pytest.mark.parametrize("floor", [1e-6, 0.0])
@pytest.mark.parametrize("case", ["silac-k8", "silac-r10", "18o2", "dimethyl-d4", "15n", "13c15n", "se"])
def test_s6_s4_ms1_own_positions_are_the_oracle_s(case, floor):
    """S6: an MS1 channel's lighter forms lie at their labels' own spacing
    (²H, ¹⁸O, ¹⁵N, ¹³C), each way of lacking the neutrons; they were placed
    on the ¹³C spacing (Dimethyl-d4 ×2 had k = −4..−6 excluded with its
    D-loss forms 23–34 ppm away). S4: a selenium peptide's natural lighter
    isotopologues (⁷⁶Se at M−4, 18 % of its apex) and its upper isotopes are
    its own. Every channel against the oracle, at the PI's floor and none."""
    assert _ms1_mismatches(case, floor) == []


@pytest.mark.parametrize("isolation", ["monoisotopic", "isotopes"])
@pytest.mark.parametrize("floor", [1e-6, 0.0])
@pytest.mark.parametrize("case", ["silac-k8", "18o2", "dimethyl-d4", "13c15n", "se"])
def test_e4_s5_ms2_own_positions_are_the_oracle_s(case, floor, isolation):
    """E4: labelled fragments' lighter forms had no MS2 test (the mutants
    ``fragment_lightest_zero``, ``frag_depth_swapped`` and
    ``frag_depth_whole`` survived), nor ¹⁸O. S5: a fragment carries no more
    than its precursor's isolation sends (none above M0 under the
    monoisotopic isolation), and its floor is on its joint share over that
    envelope. Every b and y channel against the oracle."""
    assert _ms2_mismatches(case, floor, isolation) == []


@pytest.mark.parametrize("sequence, charge, before", [("PEPTIDEMK", 2, 94), ("MMMMMMMMMMMMMMMMK", 3, 552)])
def test_s5_a_fragment_of_an_m0_precursor_has_no_own_isotope_above_m0(sequence, charge, before):
    """S5 (the parent's decision, for the PI to confirm): under
    ``Isolation(envelope="monoisotopic")`` the gate refuses every fragment
    M+i>0, and its own positions excluded fragment M+4 and up all the same
    (94 of PEPTIDEMK's 1,280 fragment M0 positions, 552 of M₁₆K's 2,560).
    None now."""
    p = compile_queries(_targets([(sequence, charge)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3),
                        isolation=Isolation(envelope="monoisotopic"))  # fmt: skip
    ch = p.fragments
    m0 = np.flatnonzero(ch.isotope == 0)
    bits = p.own_positions_at(2, m0, ShadowSettings())
    assert sum(k > 0 for b in bits for k in _shifts(b)) == 0
    default = compile_queries(_targets([(sequence, charge)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    wide = default.own_positions_at(2, np.flatnonzero(default.fragments.isotope == 0), ShadowSettings())
    assert sum(k > 0 for b in wide for k in _shifts(b)) > 0  # its envelope's isotopes, where they are sent


def test_s6_a_silac_partner_s_lighter_forms_have_no_floor():
    """S6, as the PI decided it (2026-12-26, the fourth Claude review of
    §1.3): a heavy partner's lighter forms have the shares its label's
    enrichment gives them (99 atom % by default) and the 10⁻⁶ floor holds
    them as it holds any isotope. SILAC K8's M0 at 99 % lacks at most 3 of
    its 8 neutrons above the floor, so it excludes nothing at k ≤ −4 and
    exposes all 20 below M0, as its light partner does; unfloored
    (``own_floor=0``) every way of lacking 4 to 8 is its own, k = −8..−4
    (each within 20 ppm of its position at its own spacing; on the ¹³C
    spacing it was −6..−4)."""
    heavy = compile_queries(_targets([("PEPTIDEK[Label:13C(6)15N(2)]", 2)]), levels=[1],
                            channels=ChannelSettings(isotope_offsets=(0, 1, 2)))  # fmt: skip
    light = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1], channels=ChannelSettings(isotope_offsets=(0, 1, 2)))
    h = _shifts(heavy.own_positions_at(1, np.array([0]), ShadowSettings())[0])
    unfloored = _shifts(heavy.own_positions_at(1, np.array([0]), ShadowSettings(own_floor=0.0))[0])
    l_ = _shifts(light.own_positions_at(1, np.array([0]), ShadowSettings())[0])
    assert [k for k in h if k < 0] == [] and [k for k in l_ if k < 0] == []
    assert [k for k in unfloored if k < 0] == [-8, -7, -6, -5, -4]


def test_s3_a_34s_label_lacks_two_neutrons_not_four(monkeypatch):
    """S3: a fixed ³⁴S atom's lighter form is 2 below (its excess over ³²S),
    not its element's span of 4: ``CUSTOM:34S`` on PEPTIDEM…K gave lightest
    −4."""
    from constellation.core.chem.composition import Composition
    from constellation.core.sequence.proforma import parse_proforma
    from constellation.massspec.peptide.fragment_envelope import lighter_steps, precursor_compositions

    vocab = _fresh_vocab(monkeypatch)
    vocab.register_custom("CUSTOM:34S", "Label34S", Composition.from_formula("H0"), mass_override=1.995796,
                          heavy_atoms={"34S": 1})
    _, types, fixed, ok = precursor_compositions([parse_proforma("PEPTIDEM[CUSTOM:34S]K")])
    assert bool(ok[0]) and int(-(fixed @ lighter_steps(types)[0])[0]) == -2
    p = compile_queries(_targets([("PEPTIDEM[CUSTOM:34S]K", 2)]), levels=[1],
                        channels=ChannelSettings(isotope_offsets=(-4, -3, -2, -1, 0, 1, 2)))  # fmt: skip
    ch = p.isotopes
    nat, heavy = O.precursor_atoms("PEPTIDEMK", mods={7: ("CUSTOM:34S",)})
    got = p.own_positions_at(1, np.arange(ch.n), ShadowSettings())
    for c in range(ch.n):
        i = int(ch.isotope[c])
        want = O.own_shifts(nat, heavy, float(ch.mz[c]), 2, i, -4, 2, SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                            on_spacing=True)  # fmt: skip
        assert _shifts(got[c]) == sorted(want)
        assert all(i + k >= -2 for k in want)


def test_s4_a_selenium_peptide_alone_with_its_isotopes_has_no_chance_hit(tmp_path):
    """S4: PEPTIDEM[Delta:S(-1)Se(1)]K 2+ alone with its own isotopologues
    at their means (⁷⁴Se, ⁷⁶Se … above M0): M0, M+1 and M+2 counted 3, 4
    and 5 chance hits; a lone ion's shadows hold nothing of its own."""
    seq, z = "PEPTIDEM[Delta:S(-1)Se(1)]K", 2
    plan = compile_queries(_targets([(seq, z)]), levels=[1], channels=ChannelSettings(isotope_offsets=(0, 1, 2)))
    m0 = float(plan.isotopes.mz[0])
    nat, _ = O.precursor_atoms("PEPTIDEMK", mods={7: ("Delta:S(-1)Se(1)",)})
    ref = O.offset(nat)
    P, mean = O.envelope(nat, 40)
    mono = sum(n * O.mono(el)[1] for el, n in nat.items() if n)
    apex = max(P)
    keep = [b for b in range(40) if P[b] / apex > 1e-3]
    assert min(keep) - ref == -6
    pts = np.array([m0 + (mean[b] - mono) / z for b in keep])
    ints = np.array([1e6 * P[b] / apex for b in keep])
    scans = [dict(scan=1, level=1, rt=1.0, mz=pts, intensity=ints, scan_window_lower=300.0, scan_window_upper=1600.0)]
    bundle = write_bundle_manifest(write_bundle(tmp_path, "run", scans))
    s = SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: ShadowSettings(cells="eligible")})
    rows = sweep(bundle, plan, s, reducers=[_Ms1Cells()]).table("r").to_pylist()
    assert sorted(r["iso"] for r in rows) == [0, 1, 2]
    assert all(r["count"] == 0 and r["dcount"] == 0.0 for r in rows)


def test_e4_the_truncated_product_sums_each_coefficient_in_order():
    """E4: the coefficient-major rewrite of ``_truncated_product`` had no
    pin (the mutant summing j in reverse survived): each coefficient is the
    sum over j in increasing order, bit for bit."""
    from constellation.core.chem.isotopes import _truncated_product

    rng = np.random.default_rng(5)
    a = rng.random((7, 24)) ** 3
    b = rng.random((7, 24)) ** 5
    got = _truncated_product(a, b)
    want = np.zeros_like(got)
    for r in range(a.shape[0]):
        for i in range(a.shape[1]):
            acc = 0.0
            for j in range(i + 1):
                acc += a[r, j] * b[r, i - j]
            want[r, i] = acc
    assert got.tobytes() == want.tobytes()


def test_e4_the_apex_reach_is_each_row_s_mean_plus_six_deviations():
    """E4: ``_apex_reach`` without its 6σ survived (the apex lies within
    the tables for every ion of ordinary size). Each row's own mean extra
    neutrons plus six standard deviations plus 2, the oracle's moments."""
    import math

    from constellation.core.chem.elements import ELEMENT_SYMBOLS
    from constellation.massspec.sweep.queries import _apex_reach

    comps = [{"C": 50, "H": 80, "N": 14, "O": 16, "S": 1}, {"C": 2000, "H": 3100, "N": 540, "O": 600, "S": 40},
             {"C": 6, "H": 12, "O": 6}]  # fmt: skip
    counts = np.zeros((len(comps), len(ELEMENT_SYMBOLS)), np.int64)
    for r, c in enumerate(comps):
        for el, n in c.items():
            counts[r, ELEMENT_SYMBOLS.index(el)] = n
    got = np.asarray(_apex_reach(counts), np.float64)
    assert got.shape == (len(comps),)
    for r, c in enumerate(comps):
        mean = var = 0.0
        for el, n in c.items():
            iso = O.ISO[el]
            tot = sum(a for *_, a in iso)
            base = O.lightest(el)[0]
            m1 = sum((m - base) * a for m, _, a in iso) / tot
            m2 = sum((m - base) ** 2 * a for m, _, a in iso) / tot
            mean += n * m1
            var += n * (m2 - m1 * m1)
        assert got[r] == pytest.approx(mean + 6 * math.sqrt(var) + 2, rel=1e-9)


# ── E1 / E2: own positions cost a bounded transient and 5 bytes ─────────


def _random_plan(n: int, seed: int = 0) -> QueryPlan:
    rng = np.random.default_rng(seed)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    seqs = ["".join(rng.choice(aa, rng.integers(7, 25))) + rng.choice(["K", "R"]) for _ in range(n)]
    return compile_queries(_targets([(s, 2 + i % 2) for i, s in enumerate(seqs)]), levels=[1, 2],
                           channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip


def _peak_bytes(plan: QueryPlan, level: int, at: np.ndarray) -> int:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        plan.own_positions_at(level, at, ShadowSettings())
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()


def test_e1_own_positions_hold_a_transient_bounded_by_the_call_not_the_group(monkeypatch):
    """E1: own positions were computed for a window group's channels in one
    call, with (channels × 26) and (channels × 40) float64 temporaries: about
    3 KB a channel, +9.5 GB at 20,000 queries. Now a bounded number of
    channels a call: the peak above what is kept falls with the group, and
    the bits do not depend on the bound."""
    from constellation.massspec.sweep import queries as Q

    plan = _random_plan(2000)
    ch = plan.fragments
    at = np.arange(ch.n)
    per_channel = _peak_bytes(plan, 2, at) / ch.n
    assert per_channel < 400, per_channel  # about 3,000 bytes a channel at 66ba85b
    whole = plan.own_positions_at(2, at, ShadowSettings())
    monkeypatch.setitem(Q.OWN_CHANNELS, Q.FRAGMENTS, 1000)
    monkeypatch.setitem(Q.OWN_CHANNELS, Q.ISOTOPES, 64)
    again = _random_plan(2000)
    assert np.array_equal(again.own_positions_at(2, at, ShadowSettings()), whole)
    iso = np.arange(again.isotopes.n)
    ms1 = again.own_positions_at(1, iso, ShadowSettings())
    fresh = _random_plan(2000)
    monkeypatch.setitem(Q.OWN_CHANNELS, Q.ISOTOPES, 1 << 14)
    assert np.array_equal(fresh.own_positions_at(1, iso, ShadowSettings()), ms1)
    monkeypatch.setitem(Q.OWN_CHANNELS, Q.ISOTOPES, 64)
    assert _peak_bytes(_random_plan(2000), 1, iso) / iso.size < 1000  # about 3,000 at 66ba85b


def test_e2_the_own_cache_keeps_a_byte_for_eight_shifts():
    """E2: the own positions were kept as int64 for 40 bits (and the reach
    for each of an ion's isotopes): 1.09 GiB a worker at 400,000 queries.
    Five bytes a channel for 40 shifts, and the reach one value an ion."""
    plan = _random_plan(300)
    ch = plan.fragments
    at = np.arange(ch.n)
    bits = plan.own_positions_at(2, at, ShadowSettings())
    plan.fragment_reach_at(at)
    caches = plan.__dict__["_per_query_caches"]
    own = next(v for k, v in caches.items() if k[0] == "own")
    assert own.values.dtype == np.uint8 and own.values.shape[1] == 5 and own.used == ch.n
    assert own.values.nbytes <= 5 * max(1024, int(1.25 * ch.n))
    assert caches["reach"].used * 3 == ch.n
    assert np.array_equal(plan.own_positions_at(2, at, ShadowSettings()), bits)


def test_e5_the_docstring_no_longer_says_there_is_no_floor():
    """E5: "with no abundance floor" stood beside the floor's own sentence."""
    from constellation.massspec.sweep import shadows

    assert "with no abundance floor" not in " ".join(shadows.own_positions.__doc__.split())


# ── M-1: a plan made otherwise than by the compile is verified or refused ─


def _ms1_bundle(tmp_path, plan: QueryPlan):
    mz = np.sort(plan.isotopes.mz)
    scans = [dict(scan=i + 1, level=1, rt=1.0 + i, mz=mz, intensity=np.full(mz.size, 1e4), scan_window_lower=100.0,
                  scan_window_upper=2000.0) for i in range(3)]  # fmt: skip
    return write_bundle_manifest(write_bundle(tmp_path, "run", scans))


def test_m1_a_plan_edited_through_replace_is_not_written_or_swept(tmp_path):
    """M-1: m/z moved by ``replace`` were written, then read under their
    own digest, never recompiled (+0.5 Th at MS1 and MS2). Writing such a
    plan verifies it and refuses it; a sweep in memory refuses it as one
    with workers does."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    assert plan.verified
    moved = replace(plan, fragments=replace(plan.fragments, mz=plan.fragments.mz + 0.5))
    assert not moved.verified
    with pytest.raises(ValueError, match="fragment m/z"):
        moved.write(tmp_path / "p")
    assert not (tmp_path / "p" / "channels.parquet").exists()
    ms1 = replace(plan, isotopes=replace(plan.isotopes, mz=plan.isotopes.mz + 0.5))
    with pytest.raises(ValueError, match="MS1 m/z"):
        ms1.write(tmp_path / "q")
    bundle = _ms1_bundle(tmp_path, plan)
    settings = SweepSettings(tolerances={1: (20.0, "ppm"), 2: (20.0, "ppm")})
    for workers in (1, 2):
        with pytest.raises(ValueError, match="MS1 m/z"):
            sweep(bundle, ms1, settings, reducers=[XicTraceReducer()], workers=workers)


def test_m1_what_marks_a_plan_verified(tmp_path):
    """M-1: compiled, read whole under its digest, taken from or pickled
    from a verified plan, or where its queries are looked for replaced
    (``_with_where``, which ``with_ms1_brackets`` uses): verified. Made by
    ``replace`` with other parts: not, until it is verified; then its own
    values are what a write records."""
    from constellation.massspec.sweep import queries as Q

    plan = compile_queries(_targets([("PEPTIDEK", 2), ("LVNELTEFAK", 3)]), levels=[1, 2],
                           channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip
    plan.write(tmp_path / "p")
    read = QueryPlan.read(tmp_path / "p")
    assert read.verified and plan.take(np.array([1])).verified
    assert pickle.loads(pickle.dumps(plan)).verified
    where = plan._with_where(ms1_rt_lo=np.array([0.0, 1.0]), ms1_rt_hi=np.array([5.0, 6.0]))
    assert where.verified and where.rt_bounds(1)[0].tolist() == [0.0, 1.0]
    with pytest.raises(ValueError):
        plan._with_where(isotopes=None)
    same = replace(plan, fragments=replace(plan.fragments, mz=plan.fragments.mz.copy()))
    assert not same.verified
    calls = []
    real = Q._verify_chemistry
    try:
        Q._verify_chemistry = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
        same.write(tmp_path / "s")
        same.write(tmp_path / "t")
    finally:
        Q._verify_chemistry = real
    assert same.verified and calls == [1]
    assert QueryPlan.read(tmp_path / "s").verified


def test_m1_a_plan_s_channel_values_are_checked_where_it_is_made():
    """M-1, at least: a plan built by ``replace`` with impossible channel
    values is refused when it is made, as its read is (a fragment charge of
    0 ran in memory and failed in the workers)."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    fz = plan.fragments.fragment_charge.copy()
    fz[:3] = 0
    with pytest.raises(ValueError, match="fragment charge 0"):
        replace(plan, fragments=replace(plan.fragments, fragment_charge=fz))
    ab = plan.fragments.abundance.copy()
    ab[::3] = 7.0
    with pytest.raises(ValueError, match="shares"):
        replace(plan, fragments=replace(plan.fragments, abundance=ab))


# ── M-2: a user's abundance source is read back and swept with workers ──


class _Raw:
    """A user's abundance source: intensities, no ``source`` named."""

    ranks = True

    def model_losses(self):
        return ()

    def abundance(self, ions):
        return 100.0 + np.arange(ions.mz.size, dtype=float)

    def describe(self):
        return {"kind": "raw-intensity"}


def test_m2_a_plan_of_a_source_that_names_none_gives_intensities(tmp_path):
    """M-2: a source whose ``describe()`` names no ``source`` was read as
    unmodelled, so its own plan was refused on read ("shares of their ion
    group, in [0, 1]") and its sweep with workers failed (20 rows at
    1b6a0ed)."""
    t = _targets([("PEPTIDEK", 2)])
    p = compile_queries(t, levels=[2], channels=ChannelSettings(top_fragments=5), fragment_abundance=_Raw())
    p.write(tmp_path / "p")
    assert np.array_equal(QueryPlan.read(tmp_path / "p").fragments.abundance, p.fragments.abundance)
    m = np.sort(p.fragments.mz)
    pm = float(p.precursor_mz[0])
    scans = [dict(scan=i + 2, level=2, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0), isolation_lower=pm - 1,
                  isolation_upper=pm + 2, precursor_mz=pm, activation_type="hcd", scan_window_lower=50.0,
                  scan_window_upper=2000.0) for i in range(4)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "rs", scans))
    settings = SweepSettings(tolerances={2: (20.0, "ppm")})
    rows = [sweep(bundle, p, settings, reducers=[XicTraceReducer()], workers=w).table("xic_trace").num_rows
            for w in (1, 2)]  # fmt: skip
    assert rows == [20, 20]
    # A named share source is still held to shares.
    ab = p.fragments.abundance.astype(np.float64)
    q, c = p.to_tables()
    meta = dict(c.schema.metadata)
    meta[b"x.massspec.sweep.fragment_abundance"] = b'{"source": "library"}'
    with pytest.raises(ValueError, match="shares"):
        QueryPlan.from_tables(q, c.replace_schema_metadata(meta), p.targets)
    assert (ab > 1).all()


# ── L-1 / L-2: the chemistry a plan names, everywhere it is read ────────


def test_l1_a_registration_the_plan_does_not_name_is_not_its_chemistry(tmp_path, monkeypatch):
    """L-1: a custom modification registered in the parent and not used by
    the plan made each spawned worker, which does not see it, check the
    whole plan's chemistry (1.70 → 8.00 s a worker's read at 20,000
    queries)."""
    from constellation.core.chem.composition import Composition
    from constellation.massspec.sweep import queries as Q

    t = _targets([("PEPTIDEK", 2), ("LVNELTEFAK", 2)])
    plain = compile_queries(t, levels=[1, 2])
    seqs = plain.targets.column("modified_sequence")
    before = Q.chemistry_data_digest(seqs, ())
    with monkeypatch.context() as m:
        vocab = _fresh_vocab(m)
        vocab.register_custom("CUSTOM:9", "Unused", Composition.from_formula("C2H2O"))
        assert Q.chemistry_data_digest(seqs, ()) == before
        assert Q.chemistry_data_digest(pa.array(["PEPTK[Unused]IDEK"]), ()) != before
        compile_queries(t, levels=[1, 2]).write(tmp_path / "p")
    calls = []
    real = Q._verify_chemistry
    monkeypatch.setattr(Q, "_verify_chemistry", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    QueryPlan.read(tmp_path / "p")
    assert calls == []


def test_l1_workers_see_the_caller_s_registrations(tmp_path, monkeypatch):
    """L-1: a plan of a custom modification failed in spawned workers
    (``unknown modification 'CUSTOM:1'``), which do not run the caller's
    registrations; they are handed them."""
    from constellation.core.chem.composition import Composition

    vocab = _fresh_vocab(monkeypatch)
    vocab.register_custom("CUSTOM:1", "Mine", Composition.from_formula("C2H2O"))
    plan = compile_queries(_targets([("PEPTK[CUSTOM:1]IDEK", 2)]), levels=[1])
    bundle = _ms1_bundle(tmp_path, plan)
    settings = SweepSettings(tolerances={1: (20.0, "ppm")})
    rows = [sweep(bundle, plan, settings, reducers=[XicTraceReducer()], workers=w).table("xic_trace").num_rows
            for w in (1, 2)]  # fmt: skip
    assert rows[0] == rows[1] > 0


def test_l2_what_an_alias_resolves_to_is_in_the_digest(monkeypatch):
    """L-2: two custom modifications sharing the alias ``Foo``, registered
    in either order, gave one digest while ``[Foo]`` named C2H2O in one
    process and C3H4O in the other (7.0 Th at MS1, accepted)."""
    from constellation.core.chem.composition import Composition
    from constellation.massspec.sweep import queries as Q

    seqs = pa.array(["PEPTK[Foo]IDEK"])
    got = []
    for order in ((("CUSTOM:1", "C2H2O"), ("CUSTOM:2", "C3H4O")), (("CUSTOM:2", "C3H4O"), ("CUSTOM:1", "C2H2O"))):
        with monkeypatch.context() as m:
            vocab = _fresh_vocab(m)
            for i, f in order:
                vocab.register_custom(i, i, Composition.from_formula(f), aliases=("Foo",))
            got.append((Q.chemistry_data_digest(seqs, ()), vocab.get("Foo").id))
    assert got[0][1] != got[1][1] and got[0][0] != got[1][0]


# ── L-3 … L-12 ──────────────────────────────────────────────────────────


def test_l3_own_positions_with_every_isotope_and_shift_below_0(tmp_path):
    """L-3: MS1 isotopes −8 and −4 with shifts −5 and −4 gave a negative
    width ("negative dimensions"); a sweep of them failed where 1b6a0ed
    gave 8 rows."""
    t = _targets([("PEPTIDEK[Label:13C(6)15N(2)]", 2)])
    p = compile_queries(t, levels=[1], channels=ChannelSettings(isotope_offsets=(-8, -4)))
    bits = p.own_positions_at(1, np.arange(p.isotopes.n), ShadowSettings(shifts=(-5, -4)))
    assert bits.shape == (2,)
    m = np.sort(np.concatenate([p.isotopes.mz, p.isotopes.mz - 3.0]))
    scans = [dict(scan=i + 1, level=1, rt=i + 1.0, mz=m, intensity=np.full(m.size, 500.0), scan_window_lower=50.0,
                  scan_window_upper=2000.0) for i in range(4)]  # fmt: skip
    bundle = write_bundle_manifest(write_bundle(tmp_path, "ow", scans))
    s = SweepSettings(tolerances={1: (20.0, "ppm")}, shadows={1: ShadowSettings(shifts=tuple(range(-23, -3)))})
    assert sweep(bundle, p, s, reducers=[XicTraceReducer()]).table("xic_trace").num_rows == 8


def test_l4_a_part_without_a_stamp_is_held_to_the_targets_it_joins():
    """L-4: ``replace(part, source=UNBOUND_SOURCE)``, or a fresh
    ``Channels(...)`` of the same fields, let PEPTIDEK's channels under
    GGGGGGGK's targets again."""
    from constellation.massspec.peptide.channels import UNBOUND_SOURCE

    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    other = compile_queries(_targets([("GGGGGGGK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))

    def unbound(part):
        return replace(part, source=UNBOUND_SOURCE)

    with pytest.raises(ValueError):
        replace(plan, targets=other.targets, isotopes=unbound(plan.isotopes), fragments=unbound(plan.fragments),
                envelope=unbound(plan.envelope))  # fmt: skip
    fields = {f: getattr(plan.fragments, f) for f in Channels.__dataclass_fields__ if f != "source"}
    with pytest.raises(ValueError):
        replace(plan, targets=other.targets, fragments=Channels(**fields), isotopes=unbound(plan.isotopes),
                envelope=unbound(plan.envelope))  # fmt: skip
    # Its own targets, unstamped parts: verified and taken.
    ok = replace(plan, isotopes=unbound(plan.isotopes), fragments=Channels(**fields), envelope=unbound(plan.envelope))
    assert ok.verified


@pytest.mark.parametrize("level", [0, -1, 1.5, True, "2"])
def test_l5_own_positions_take_a_level_of_the_plan(level):
    """L-5: levels 0, −1, 1.5, True and "2" were taken (0 as MS2)."""
    plan = compile_queries(_targets([("PEPTIDEMK", 2)]), levels=[1, 2], channels=ChannelSettings(fragment_isotopes=3))
    with pytest.raises((TypeError, ValueError)):
        plan.own_positions_at(level, np.array([0]), ShadowSettings())


def test_l6_tables_given_with_another_plan_s_targets_are_refused(tmp_path):
    """L-6: a targets digest recorded in tables given to ``from_tables``
    was not held to the targets given (``rt_library`` 55 for 10)."""
    def at(rt):
        return compile_queries(_targets([("PEPTIDEK", 2)], rt_library=rt), levels=[1, 2],
                               channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip

    a, b = at(10.0), at(55.0)
    a.write(tmp_path)
    q, c = pq.read_table(tmp_path / "queries.parquet"), pq.read_table(tmp_path / "channels.parquet")
    env = pq.read_table(tmp_path / "isolation.parquet")
    with pytest.raises(ValueError, match="targets"):
        QueryPlan.from_tables(q, c, b.targets, envelope=env)
    assert QueryPlan.from_tables(q, c, a.targets, envelope=env).targets.column("rt_library").to_pylist() == [10.0]
    assert QueryPlan.from_tables(q, c, envelope=env).n_queries == 1


def test_l7_an_isotope_row_above_m0_carries_no_abundance(tmp_path):
    """L-7: an M+1 row's abundance of 0.5 (the compile gives NaN) was
    written and read."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[2], channels=ChannelSettings(fragment_isotopes=3))
    assert np.isnan(plan.fragments.abundance.reshape(-1, 3)[:, 1:]).all()
    ab = plan.fragments.abundance.copy()
    ab[1] = 0.5
    with pytest.raises(ValueError, match="above M0"):
        replace(plan, fragments=replace(plan.fragments, abundance=ab))
    q, c = plan.to_tables()
    col = c.column("abundance").to_numpy(zero_copy_only=False).copy()
    col[np.flatnonzero(c.column("kind").to_numpy() == 2)[1]] = 0.5
    i = c.schema.get_field_index("abundance")
    c = c.set_column(i, c.schema.field(i), pa.array(col, c.schema.field(i).type))
    with pytest.raises(ValueError, match="above M0"):
        QueryPlan.from_tables(q, c, plan.targets)


def test_l8_own_positions_hold_an_ion_to_the_settings_floor():
    """L-8: the public ``own_positions`` ignored ``settings.own_floor``
    where it was not given the shares; it applies it, and asks for the
    shares rather than drop it. ``OWN_ISOTOPE_FLOOR`` is exported."""
    from constellation.massspec.sweep import shadows

    assert "OWN_ISOTOPE_FLOOR" in shadows.__all__ and shadows.OWN_ISOTOPE_FLOOR == 1e-6
    plan = compile_queries(_targets([("YLYEIARRHPYFYAPELLYYANK", 3)]), levels=[1],
                           channels=ChannelSettings(n_isotopes=3))  # fmt: skip
    ch = plan.isotopes
    at = np.arange(ch.n)
    settings = ShadowSettings()
    iso, bottom, top, mz, charge, lowest, highest, m0, ion, ions = plan._own_ions(ch, np.array([0]), at, settings)
    bits = shadows.own_positions(iso, bottom, top, mz, charge, settings, lowest=lowest, highest=highest, m0=m0,
                                 ion=ion, ions=ions)  # fmt: skip
    assert np.array_equal(bits, plan.own_positions_at(1, at, settings))
    none = replace(ions, share=np.zeros((0, 0)))
    with pytest.raises(ValueError, match="shares"):
        shadows.own_positions(iso, bottom, top, mz, charge, settings, lowest=lowest, highest=highest, m0=m0,
                              ion=ion, ions=none)  # fmt: skip


def test_l9_a_floor_is_recorded_one_way():
    """L-9: −0.0 and a float32 1e-6 were recorded (and cached) apart from
    0.0 and 1e-6."""
    assert repr(ShadowSettings(own_floor=-0.0).describe()["own_floor"]) == "0.0"
    assert ShadowSettings(own_floor=np.float32(1e-6)).describe() == ShadowSettings().describe()
    assert ShadowSettings(own_floor=np.float32(1e-6)) == ShadowSettings()


@pytest.mark.parametrize("counts", [[10.5], [True], [-1], [np.nan]])
def test_l10_reference_offsets_take_whole_counts(counts):
    """L-10: ``reference_offsets`` cast 10.5 atoms to 10 and took a bool,
    negative counts and NaN, where its two siblings refuse them."""
    from constellation.core.chem.elements import ELEMENT_SYMBOLS
    from constellation.core.chem.isotopes import reference_offsets

    row = np.zeros(len(ELEMENT_SYMBOLS), dtype=type(counts[0]) if not isinstance(counts[0], float) else float)
    row[ELEMENT_SYMBOLS.index("C")] = counts[0]
    with pytest.raises((TypeError, ValueError)):
        reference_offsets(row[None, :])


def test_l11_the_runtime_modification_test_leaves_unimod_as_it_found_it(tmp_path):
    """L-11: the second review's L-1 test patched ``_by_id`` alone, so
    ``"CUSTOM:1" in UNIMOD`` stayed true while ``UNIMOD.get`` raised."""
    from _pytest.monkeypatch import MonkeyPatch

    from constellation.core.chem.modifications import UNIMOD
    from test_massspec_fragment_envelope_claude_review2 import (
        test_l1_a_runtime_modification_enters_the_plan_s_chemistry as run,
    )

    assert "CUSTOM:1" not in UNIMOD
    m = MonkeyPatch()
    try:
        run(tmp_path, m)
    finally:
        m.undo()
    assert "CUSTOM:1" not in UNIMOD


def test_l12_a_refusal_prints_plain_numbers(tmp_path):
    """L-12: "…is np.float64(98.56) in the plan…"."""
    plan = compile_queries(_targets([("PEPTIDEK", 2)]), levels=[1, 2])
    q, c = plan.to_tables()
    mz = c.column("mz_theoretical").to_numpy().copy()
    mz[np.flatnonzero(c.column("kind").to_numpy() == 2)[0]] += 0.5
    i = c.schema.get_field_index("mz_theoretical")
    c = c.set_column(i, c.schema.field(i), pa.array(mz, c.schema.field(i).type))
    with pytest.raises(ValueError) as e:
        QueryPlan.from_tables(q, c, plan.targets)
    assert "np.float64" not in str(e.value) and "fragment m/z" in str(e.value)
