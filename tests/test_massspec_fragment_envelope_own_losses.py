"""``ShadowSettings.own_losses`` (ladder-evidence §1.3, decision 89),
answering the science review's F3: a fragment ion's own [M−H₂O] and
[M−NH₃] and their isotopes lie on its shadow shifts −18 and up, and with
the option they are its own signal, neither hits nor exposed, as its own
isotopes are. The PI asked for it on 2026-12-27; on real data leaving
them out moved a target's E as much as a decoy's, so it is kept as an
option, off by default (PI, the same day), and the default is what the
code before wrote (aa50766). The tests of the option run with it on
(``LOSSES``)."""

from __future__ import annotations

import warnings

import numpy as np
import pyarrow as pa
import pytest

import _own_isotope_oracle as O
from _massspec_fixtures import write_bundle, write_bundle_manifest
from constellation.core.warnings import ExperimentalWarning
from constellation.massspec.peptide.channels import ChannelSettings
from constellation.massspec.peptide.ions import IonType
from constellation.massspec.quant.schemas import XIC_TARGET_TABLE
from constellation.massspec.sweep import compile_queries
from constellation.massspec.sweep.engine import SweepSettings, sweep
from constellation.massspec.sweep.isolation import Isolation
from constellation.massspec.sweep.shadows import (
    MASS_CLUSTER_SPACING,
    OWN_LOSSES,
    SHADOW_SHIFTS,
    OwnLosses,
    ShadowSettings,
    own_loss_positions,
    own_positions,
)

B, Y = int(IonType.B), int(IonType.Y)
#: The option on: every own loss of :data:`OWN_LOSSES`.
LOSSES = ShadowSettings(own_losses=OWN_LOSSES)
NAMES = {B: "b", Y: "y"}

# ── the oracle (no production imports: masses from the oracle's own table) ──

_H, _N, _O = O.ISO["H"][0][1], O.ISO["N"][0][1], O.ISO["O"][0][1]
WATER = 2 * _H + _O
AMMONIA = _N + 3 * _H
# The oracle of where the loss forms lie: ``O.own_loss_shifts`` (from the
# ion's natural atoms, its M0 from its channel's isotope, each loss form's
# isotopes by atom-by-atom convolution).


# ── helpers ──────────────────────────────────────────────────────────────


def _targets(peptides, **extra) -> pa.Table:
    rows = [dict(target_id=i, modified_sequence=s, precursor_charge=z, **extra) for i, (s, z) in enumerate(peptides)]
    return pa.Table.from_pylist(rows, schema=XIC_TARGET_TABLE)


def _shifts(bits) -> list[int]:
    return [k for j, k in enumerate(SHADOW_SHIFTS) if int(bits) >> j & 1]


def _isotope_only(plan, level: int, at: np.ndarray, settings: ShadowSettings) -> np.ndarray:
    """The own bits of the ion's isotopes alone (the code before the PI's
    decision): ``own_positions`` on the plan's own arguments."""
    channels = plan.isotopes if level == 1 else plan.fragments
    queries = np.flatnonzero(channels.counts(np.arange(len(plan.targets))) > 0)
    rows = np.arange(channels.n)
    iso, bottom, top, mz, charge, lowest, highest, m0, ion, ions = plan._own_ions(channels, queries, rows, settings)
    bits = own_positions(iso, bottom, top, mz, charge, settings, lowest=lowest, highest=highest, m0=m0, ion=ion,
                         ions=ions)  # fmt: skip
    return bits[at]


def _m0_of(ch, c: int) -> float:
    """The m/z of channel ``c``'s ion's isotope-0 channel."""
    lo, hi = _query_bounds(ch, c)
    for d in range(lo, hi):
        if (ch.ion_type[d] == ch.ion_type[c] and ch.position[d] == ch.position[c]
                and ch.fragment_charge[d] == ch.fragment_charge[c] and ch.loss[d] == ch.loss[c]
                and ch.isotope[d] == 0):  # fmt: skip
            return float(ch.mz[d])
    raise AssertionError(f"no isotope-0 channel for {c}")


def _query_bounds(ch, c: int) -> tuple[int, int]:
    q = int(np.searchsorted(ch.offsets, c, side="right") - 1)
    return int(ch.offsets[q]), int(ch.offsets[q] + ch.counts(np.array([q]))[0])


def _check_against_oracle(plan, sequence, *, monoisotopic: bool, labels=(), mods=None) -> int:
    """Every fragment channel's own bits are its isotopes' (the code
    before) and the oracle's loss shifts; returns how many channels have a
    loss shift (so a test can ask for some)."""
    ch = plan.fragments
    at = np.arange(ch.n)
    s = LOSSES
    got = plan.own_positions_at(2, at, s)
    before = _isotope_only(plan, 2, at, s)
    with_loss = 0
    for c in range(ch.n):
        nat, _ = O.fragment_atoms(sequence, NAMES[int(ch.ion_type[c])], int(ch.position[c]), mods=mods,
                                  labels=labels)  # fmt: skip
        z = int(ch.fragment_charge[c])
        want = O.own_loss_shifts(nat, float(ch.mz[c]), z, int(ch.isotope[c]), SHADOW_SHIFTS, MASS_CLUSTER_SPACING,
                                 highest=0 if monoisotopic else None)  # fmt: skip
        assert set(_shifts(got[c])) == set(_shifts(before[c])) | set(want), (c, float(ch.mz[c]), z)
        with_loss += bool(set(want) - set(_shifts(before[c])))
    return with_loss


# ── where the loss forms lie, at charges 1 to 3 ─────────────────────────


@pytest.mark.parametrize("envelope", ["monoisotopic", "isotopes"])
def test_a_fragment_s_own_losses_lie_where_the_oracle_puts_them(envelope):
    """F3: shift −18 lies within ±20 ppm of [M−H₂O] from about 150 Th, at
    any charge (the loss and the step both scale with 1/z), and −17..−14 on
    its isotopes and on [M−NH₃]; under the monoisotopic isolation the loss
    forms' M0 only (as the ion's own isotopes), each at charges 1 to 3."""
    seq = "LVNELTEFAKPEPTIDEMR"
    plan = compile_queries(_targets([(seq, 4)]), levels=[2], isolation=Isolation(envelope=envelope),
                           channels=ChannelSettings(fragment_isotopes=3, max_fragment_charge=3))  # fmt: skip
    ch = plan.fragments
    assert set(np.unique(ch.fragment_charge).tolist()) == {1, 2, 3}
    n = _check_against_oracle(plan, seq, monoisotopic=envelope == "monoisotopic")
    assert n > ch.n // 2, n
    got = plan.own_positions_at(2, np.arange(ch.n), LOSSES)
    for z in (1, 2, 3):
        big = np.flatnonzero((ch.fragment_charge == z) & (ch.mz > 400) & (ch.isotope == 0))
        assert all(-18 in _shifts(got[c]) for c in big), z


def test_the_isotope_index_of_the_channel_moves_the_loss_shift():
    """An ion's M+1 channel sees its own [M−H₂O] one shift lower (−19), and
    its M+2 at −20: the loss forms are placed from the ion's M0, not from
    the channel."""
    plan = compile_queries(_targets([("LVNELTEFAK", 2)]), levels=[2], isolation=Isolation(envelope="monoisotopic"),
                           channels=ChannelSettings(fragment_isotopes=3))  # fmt: skip
    ch = plan.fragments
    got = plan.own_positions_at(2, np.arange(ch.n), LOSSES)
    y = np.flatnonzero((ch.ion_type == Y) & (ch.fragment_charge == 1) & (ch.mz > 600))
    by_iso = {int(ch.isotope[c]): _shifts(got[c]) for c in y if int(ch.position[c]) == int(ch.position[y[0]])}
    assert -18 in by_iso[0] and -19 in by_iso[1] and -20 in by_iso[2]


def test_unfloored_loss_isotopes_reach_from_every_channel_isotope():
    """At ``own_floor=0`` a loss form's isotopes are its own to its reach,
    so from a fragment's M+4 channel its [M−H₂O]'s M+45 lies on shift +23:
    the loss tables span the largest shift, the heaviest loss and the
    plan's highest channel isotope (a ¹³C¹⁵N-labelled S-rich peptide, whose
    natural H, O and S put its own isotopes off its loss forms' positions
    there; the oracle's, at five fragment isotopes)."""
    seq, plain = "<13C><15N>GGGMMMMMMMMMMGGGK", "GGGMMMMMMMMMMGGGK"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        p = compile_queries(_targets([(seq, 2)]), levels=[2], isolation=Isolation(envelope="isotopes"),
                            channels=ChannelSettings(fragment_isotopes=5))  # fmt: skip
        ch = p.fragments
        s = ShadowSettings(own_losses=OWN_LOSSES, own_floor=0.0)
        got = p.own_positions_at(2, np.arange(ch.n), s)
        before = _isotope_only(p, 2, np.arange(ch.n), s)
    far = 0
    for c in range(ch.n):
        i, z = int(ch.isotope[c]), int(ch.fragment_charge[c])
        nat, _ = O.fragment_atoms(plain, NAMES[int(ch.ion_type[c])], int(ch.position[c]), labels=("13C", "15N"))
        want = set(O.own_loss_shifts(nat, float(ch.mz[c]), z, i, SHADOW_SHIFTS, MASS_CLUSTER_SPACING, floor=0.0))
        new = set(_shifts(got[c])) - set(_shifts(before[c]))
        assert new == want - set(_shifts(before[c])), (c, i, sorted(new), sorted(want))
        far += any(k + i + 18 >= 44 for k in new)
    assert far > 0


# ── a planted loss is not a hit ──────────────────────────────────────────


class _Ms2Shadows:
    """Every MS2 cell's shadows, by plan query, scan and channel."""

    name, gated, zero_fills = "sh", False, True
    schema = pa.schema([("query", pa.int64()), ("scan", pa.int64()), ("channel", pa.int64()), ("count", pa.int64()),
                        ("exposed", pa.int64()), ("hits", pa.int64())])  # fmt: skip

    def reduce(self, batch):
        c = batch.cells(2)
        keep = c.shadow_count >= 0
        return pa.table({"query": c.global_query[keep], "scan": c.scans.scan[c.row[keep]].astype(np.int64),
                         "channel": c.channel[keep], "count": c.shadow_count[keep],
                         "exposed": c.shadow_exposed[keep], "hits": c.shadow_hits[keep]}, schema=self.schema)  # fmt: skip


def _ms2_scan(plan, mz, scan=2, rt=1.0):
    mz = np.sort(np.asarray(mz, np.float64))
    return dict(scan=scan, level=2, rt=rt, mz=mz, intensity=np.full(mz.size, 1e4), isolation_lower=np.nan,
                isolation_upper=np.nan, precursor_mz=float(plan.precursor_mz[0]), activation_type="hcd",
                scan_window_lower=50.0, scan_window_upper=2000.0)  # fmt: skip


def test_a_planted_water_loss_is_not_a_hit(tmp_path):
    """F3: a y⁺ ion with its own [M−H₂O] beside it counted that peak as a
    chance hit at shift −18 (1 hit, 40 exposed); it is the ion's own (0
    hits, 39 exposed), and the cell's count is what it was without it."""
    plan = compile_queries(_targets([("LVNELTEFAK", 2)]), levels=[2], isolation=Isolation(envelope="monoisotopic"))
    ch = plan.fragments
    c = int(np.flatnonzero((ch.ion_type == Y) & (ch.fragment_charge == 1) & (ch.isotope == 0) & (ch.mz > 800))[0])
    ion = float(ch.mz[c])
    s = SweepSettings(tolerances={2: (20.0, "ppm")}, shadows={2: ShadowSettings(own_losses=OWN_LOSSES, cells="eligible")})
    rows = {}
    for name, peaks in (("alone", [ion]), ("loss", [ion, ion - WATER])):
        bundle = write_bundle_manifest(write_bundle(tmp_path, name, [_ms2_scan(plan, peaks)]))
        t = sweep(bundle, plan, s, reducers=[_Ms2Shadows()]).table("sh").to_pylist()
        rows[name] = {r["channel"]: r for r in t}
    local = c - int(ch.offsets[0])
    assert -18 in _shifts(plan.own_positions_at(2, np.array([c]), LOSSES)[0])
    assert rows["loss"][local]["hits"] == 0 == rows["alone"][local]["hits"]
    assert rows["loss"][local]["exposed"] == rows["alone"][local]["exposed"] < 40
    assert rows["loss"][local]["count"] == rows["alone"][local]["count"]


# ── MS1 is unchanged ─────────────────────────────────────────────────────


def test_ms1_has_no_loss_positions():
    """MS1's own positions are its isotopes' alone: a precursor's losses
    are not in the decision (``_own_ions`` gives no loss table there)."""
    plan = compile_queries(_targets([("LVNELTEFAK", 2), ("PEPTIDEMCKR", 3), ("LVNELTEFAK[Label:13C(6)15N(2)]", 2)]),
                           levels=[1, 2])  # fmt: skip
    iso = plan.isotopes
    at = np.arange(iso.n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        got = plan.own_positions_at(1, at, LOSSES)
        assert np.array_equal(got, _isotope_only(plan, 1, at, LOSSES))
        out = plan._own_ions(iso, np.arange(len(plan.targets)), at, LOSSES, with_losses=True)
    assert out[-1] is None


# ── layouts and workers agree, fanned out ────────────────────────────────


K8 = "LVNELTEFAK[Label:13C(6)15N(2)]"


def test_layouts_and_workers_agree_with_losses_fanned_out(tmp_path):
    """Scan-major and precursor-major, one worker and two, with shards,
    units, batches and blocks small enough to fan out to several parts:
    the tables agree, and the planted losses are not hits on any route
    (each planted ion's cell has the hits it has without them)."""
    from constellation.massspec.precursor_major import build_precursor_major

    seqs = [(K8, 2), ("LVNELTEFAR", 2), ("PEPTIDEMCKR", 3)]
    plan = compile_queries(_targets(seqs), levels=[1, 2], isolation=Isolation(envelope="monoisotopic"),
                           channels=ChannelSettings(fragment_isotopes=2))  # fmt: skip
    ch = plan.fragments
    planted = np.flatnonzero((ch.isotope == 0) & (ch.mz > 400) & (ch.fragment_charge == 1))
    z = ch.fragment_charge[planted].astype(np.float64)
    loss = ch.mz[planted] - WATER / z
    mz1, m2 = np.sort(plan.isotopes.mz), np.sort(plan.fragments.mz)

    def bundle(name, with_loss):
        scans = []
        peaks = np.concatenate([m2, loss]) if with_loss else m2
        for i in range(4):
            scans.append(dict(scan=2 * i + 1, level=1, rt=1.0 + i, mz=mz1, intensity=np.full(mz1.size, 1e4),
                              scan_window_lower=100.0, scan_window_upper=2000.0))  # fmt: skip
            scans.append(dict(scan=2 * i + 2, level=2, rt=1.2 + i, mz=np.sort(peaks),
                              intensity=np.full(peaks.size, 500.0), isolation_lower=300.0, isolation_upper=1000.0,
                              precursor_mz=600.0, activation_type="hcd", scan_window_lower=50.0,
                              scan_window_upper=2000.0))  # fmt: skip
        return write_bundle_manifest(write_bundle(tmp_path, name, scans))

    run = bundle("run", True)
    build_precursor_major(run)
    settings = SweepSettings(tolerances={1: (20.0, "ppm"), 2: (20.0, "ppm")}, shadows={2: ShadowSettings(own_losses=OWN_LOSSES, cells="eligible")},
                             shard_rows=40, unit_cells=60, batch_cells=80, reduce_rows=300, block_rows=5)  # fmt: skip
    order = [("query", "ascending"), ("scan", "ascending"), ("channel", "ascending")]
    tables, fanned = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for layout, workers in (("scan_major", 1), ("scan_major", 2), ("precursor_major", 1), ("precursor_major", 2)):
            extra = dict(workers=workers, work_dir=tmp_path / f"w-{layout}-{workers}") if workers > 1 else {}
            r = sweep(run, plan, settings, reducers=[_Ms2Shadows()], layout=layout, **extra)
            if workers > 1:
                fanned.append(max(len(v) for v in (r.parts or {}).values()) if r.parts else 0)
            tables.append(r.table("sh").sort_by(order))
        alone = sweep(bundle("alone", False), plan, settings, reducers=[_Ms2Shadows()]).table("sh").sort_by(order)
    assert min(fanned) > 1
    assert tables[0].num_rows > 0
    assert all(t.equals(tables[0]) for t in tables[1:])
    # The planted ions' cells: their own loss (−18) is not a hit (another
    # ion's planted loss may be, by chance), and their exposure is what it
    # is without the losses.
    q_of = np.searchsorted(ch.offsets, planted, side="right") - 1
    local = planted - ch.offsets[q_of]
    own = dict(zip(zip(q_of.tolist(), local.tolist()), plan.own_positions_at(2, planted, LOSSES).tolist()))
    minus18 = 1 << SHADOW_SHIFTS.index(-18)
    assert all(bits & minus18 for bits in own.values())
    rows = [r for r in tables[0].to_pylist() if (r["query"], r["channel"]) in own]
    assert len(rows) == 4 * planted.size
    assert all(r["hits"] & own[(r["query"], r["channel"])] == 0 for r in rows)
    exposed = {(r["query"], r["scan"], r["channel"]): r["exposed"] for r in alone.to_pylist()}
    assert all(r["exposed"] == exposed[(r["query"], r["scan"], r["channel"])] for r in rows)


# ── labelled ions (experimental: natural atoms only) ─────────────────────


@pytest.mark.parametrize("envelope", ["monoisotopic", "isotopes"])
def test_a_labelled_ion_s_losses_are_from_its_natural_atoms(envelope):
    """A K8 ion's loss forms are placed from its labelled M0, their
    isotopes from its natural atoms (the oracle's): the light loss,
    whatever the label."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        plan = compile_queries(_targets([(K8, 2)]), levels=[2], isolation=Isolation(envelope=envelope),
                               channels=ChannelSettings(fragment_isotopes=2))  # fmt: skip
        n = _check_against_oracle(plan, "LVNELTEFAK", monoisotopic=envelope == "monoisotopic",
                                  mods={9: ["Label:13C(6)15N(2)"]})  # fmt: skip
    assert n > 0


def test_a_global_15n_ion_has_no_ammonia_loss_of_its_natural_atoms():
    """Under ``<15N>`` every nitrogen is ¹⁵N: the ion has no natural NH₃ to
    lose, so no [M−NH₃] (−17 at 1⁺ above about 900 Th under the
    monoisotopic isolation, where the water loss's isotopes are not sent);
    an unlabelled ion has it. Its ¹⁵NH₃ loss is not modelled
    (experimental, as every label path)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        for seq, nh3 in (("LVNELTEFAK", True), ("<15N>LVNELTEFAK", False)):
            plan = compile_queries(_targets([(seq, 2)]), levels=[2], isolation=Isolation(envelope="monoisotopic"))
            ch = plan.fragments
            got = plan.own_positions_at(2, np.arange(ch.n), LOSSES)
            big = np.flatnonzero((ch.ion_type == Y) & (ch.fragment_charge == 1) & (ch.mz > 950))
            assert big.size
            assert all(-18 in _shifts(got[c]) for c in big)
            assert all((-17 in _shifts(got[c])) == nh3 for c in big), seq


# ── an ion of unknown composition: its loss forms' M0 ───────────────────


def test_an_ion_of_unknown_composition_has_its_loss_forms_m0():
    """A loss channel (``neutral_losses``: its ion's composition is not
    known to the own rule) has each loss form's M0 as its own (its own
    water and ammonia, at −18 and −17 from it), and no isotope of them."""
    cs = ChannelSettings(fragment_isotopes=2, neutral_losses=("H2O", "NH3"))
    plan = compile_queries(_targets([("LVNELTEFAKPEPTIDER", 2)]), levels=[2], channels=cs)
    ch = plan.fragments
    at = np.arange(ch.n)
    s = LOSSES
    *_, ion, _ions, _losses = plan._own_ions(ch, np.array([0]), at, s, with_losses=True)
    unknown = np.flatnonzero((ion < 0) & (ch.mz > 300))
    assert unknown.size and (ch.loss[unknown] > 0).all()
    got = plan.own_positions_at(2, at, s)
    before = _isotope_only(plan, 2, at, s)
    with_any = 0
    for c in unknown:
        z = float(ch.fragment_charge[c])
        m0 = _m0_of(ch, c)
        want = set()
        for loss in (WATER, AMMONIA):
            x = m0 - loss / z
            for k in SHADOW_SHIFTS:
                pos = float(ch.mz[c]) + k * MASS_CLUSTER_SPACING / z
                if abs(pos - x) <= 20e-6 * pos:
                    want.add(k)
        assert set(_shifts(got[c])) - set(_shifts(before[c])) == want - set(_shifts(before[c])), c
        with_any += bool(want)
    assert with_any > unknown.size // 2


# ── the function itself ──────────────────────────────────────────────────


def _water(own_to: int = 3, width: int = 8) -> OwnLosses:
    j = np.arange(width)
    return OwnLosses(np.array([WATER]), (j * O.DELTA)[None, None, :].astype(np.float64),
                     (j <= own_to)[None, None, :])  # fmt: skip


def test_a_loss_form_s_own_isotopes_are_its_table_s():
    """A loss form's isotope j is the ion's where its table says (``own``,
    where the isolation bound is held): its M0 alone (−18), its M+1 too
    (−17), up to its M+3 (−15)."""
    one = np.array([1000.0])
    s = LOSSES
    for own_to, want in ((0, [-18]), (1, [-18, -17]), (3, [-18, -17, -16, -15])):
        bits = own_loss_positions(one, np.array([1]), one, np.array([0]), s, _water(own_to))
        assert _shifts(bits[0]) == want, own_to


@pytest.mark.parametrize("envelope, top", [("monoisotopic", 0), ("isotopes", None)])
def test_the_isolation_bounds_the_loss_isotopes(envelope, top):
    """Under the monoisotopic isolation an ion's loss forms have their M0
    alone (what it sends, as for its own isotopes); under a modelled one,
    their isotopes to their floor, past the ion's own table's width where
    the floor is 0 (the table's width was a bound of the ion's isotopes'
    shifts, not of its isolation)."""
    plan = compile_queries(_targets([("LVNELTEFAKPEPTIDER", 2)]), levels=[2], isolation=Isolation(envelope=envelope))
    ch = plan.fragments
    *_, ion, _ions, losses = plan._own_ions(ch, np.array([0]), np.arange(ch.n), ShadowSettings(own_losses=OWN_LOSSES, own_floor=0.0),
                                            with_losses=True)  # fmt: skip
    rows = np.unique(ion[ion >= 0])
    last = [int(np.flatnonzero(losses.own[0, r]).max()) for r in rows]
    if top == 0:
        assert max(last) == 0
    else:
        width = plan._own_width(ch, ShadowSettings(own_losses=OWN_LOSSES, own_floor=0.0))
        assert max(last) > width


def test_unknown_ions_points_and_budget():
    """An ion of no row (-1) has each loss form's M0; ``count="points"``
    has none; and a budget of one pair a call gives the same bits."""
    mz = np.array([1000.0, 600.0, 1500.0])
    charge = np.array([1, 2, 1])
    ion = np.array([-1, 0, 0])
    s = LOSSES
    bits = own_loss_positions(mz, charge, mz, ion, s, _water())
    assert _shifts(bits[0]) == [-18]
    assert _shifts(bits[1])[:2] == [-18, -17]
    assert _shifts(bits[2])[:2] == [-18, -17]
    assert np.array_equal(own_loss_positions(mz, charge, mz, ion, s, _water(), budget=1), bits)
    assert not own_loss_positions(mz, charge, mz, ion, ShadowSettings(own_losses=OWN_LOSSES, count="points"), _water()).any()


def test_double_losses_lie_past_the_shifts():
    """Single losses only: a double loss (2 H₂O, H₂O + NH₃, 2 NH₃) lies
    near shift −36..−34, past |k| ≤ 23, at any m/z and charge (checked on
    the oracle's masses, and on the function given those masses)."""
    doubles = (2 * WATER, WATER + AMMONIA, 2 * AMMONIA)
    for loss in doubles:
        for z in (1, 2, 3):
            for mz in np.linspace(100.0, 2000.0, 400):
                x = mz - loss / z
                assert all(abs(mz + k * MASS_CLUSTER_SPACING / z - x) > 20e-6 * mz for k in SHADOW_SHIFTS)
    losses = OwnLosses(np.array(doubles), np.zeros((3, 1, 1)), np.ones((3, 1, 1), bool))
    mz = np.linspace(150.0, 2000.0, 50)
    for z in (1, 2, 3):
        got = own_loss_positions(mz, np.full(mz.size, z), mz, np.zeros(mz.size, np.int64), LOSSES, losses)
        assert not got.any()


def test_own_losses_validates_its_shapes():
    with pytest.raises(ValueError, match="losses, ions, isotopes"):
        OwnLosses(np.array([18.0]), np.zeros((2, 1, 3)), np.zeros((2, 1, 3), bool))
    with pytest.raises(ValueError, match="losses, ions, isotopes"):
        OwnLosses(np.array([18.0]), np.zeros((1, 2, 3)), np.zeros((1, 2, 2), bool))
    with pytest.raises(ValueError, match="names its ion's row"):
        own_loss_positions(np.array([500.0]), np.array([1]), np.array([500.0]), np.array([3]), LOSSES,
                           _water())  # fmt: skip
    assert OwnLosses.none(2).offset.shape == (2, 0, 0)


# ── off by default (PI, 2026-12-27) ─────────────────────────────────────


def test_the_default_has_no_own_losses():
    """Decision 89: the default settings exclude no loss, and give a
    fragment channel its isotopes' own bits alone, as the code before
    did; the option adds the losses on top of them."""
    assert ShadowSettings().own_losses == ()
    plan = compile_queries(_targets([("LVNELTEFAKPEPTIDEMR", 4), ("PEPTIDEMCKR", 3)]), levels=[2],
                           channels=ChannelSettings(fragment_isotopes=3, max_fragment_charge=3))  # fmt: skip
    at = np.arange(plan.fragments.n)
    default = plan.own_positions_at(2, at, ShadowSettings())
    assert np.array_equal(default, _isotope_only(plan, 2, at, ShadowSettings()))
    on = plan.own_positions_at(2, at, LOSSES)
    assert np.array_equal(on & default, default)
    assert (on != default).sum() > at.size // 4
    # Asked again, each is its own cache entry.
    assert np.array_equal(plan.own_positions_at(2, at, ShadowSettings()), default)
    out = plan._own_ions(plan.fragments, np.arange(len(plan.targets)), at, ShadowSettings(), with_losses=True)
    assert out[-1] is None


def test_a_planted_water_loss_is_a_hit_by_default(tmp_path):
    """Without the option, a y⁺ ion's own [M−H₂O] beside it is a chance
    hit at shift −18, as before the PI's decision of 2026-12-27."""
    plan = compile_queries(_targets([("LVNELTEFAK", 2)]), levels=[2], isolation=Isolation(envelope="monoisotopic"))
    ch = plan.fragments
    c = int(np.flatnonzero((ch.ion_type == Y) & (ch.fragment_charge == 1) & (ch.isotope == 0) & (ch.mz > 800))[0])
    ion = float(ch.mz[c])
    s = SweepSettings(tolerances={2: (20.0, "ppm")}, shadows={2: ShadowSettings(cells="eligible")})
    bundle = write_bundle_manifest(write_bundle(tmp_path, "loss", [_ms2_scan(plan, [ion, ion - WATER])]))
    rows = {r["channel"]: r for r in sweep(bundle, plan, s, reducers=[_Ms2Shadows()]).table("sh").to_pylist()}
    local = c - int(ch.offsets[0])
    minus18 = 1 << SHADOW_SHIFTS.index(-18)
    assert rows[local]["hits"] & minus18
    assert rows[local]["exposed"] == 40


def test_the_option_is_described_and_keyed_only_when_set():
    """The default's description is the code before's, so its outputs and
    stage keys are unchanged (no sweep schema version); set, the option is
    in the description, its own setting and cache entry, and held to
    :data:`OWN_LOSSES` in their order."""
    from constellation.massspec.sweep.schemas import SWEEP_SCHEMA_VERSION
    from constellation.massspec.sweep.shadows import normalize

    assert SWEEP_SCHEMA_VERSION == 14
    assert "own_losses" not in ShadowSettings().describe()
    assert LOSSES.describe()["own_losses"] == ["H2O", "NH3"]
    assert ShadowSettings(own_losses=["NH3", "H2O"]) == LOSSES
    assert ShadowSettings(own_losses=("NH3",)).describe()["own_losses"] == ["NH3"]
    assert LOSSES != ShadowSettings() and hash(LOSSES) != hash(ShadowSettings())
    # A description read back is the same settings.
    assert normalize({2: LOSSES.describe()})[2] == LOSSES
    assert normalize({2: ShadowSettings().describe()})[2] == ShadowSettings()
    for bad in ("H2O", ("CO2",), ("H2O", "H2O"), (18,), {"H2O": 1}):
        with pytest.raises(ValueError, match="own_losses"):
            ShadowSettings(own_losses=bad)
