"""The one feature function (ladder-evidence plan §3.4, §3.6): a batch's MS2
cells, matched by ``all`` within a raw tolerance R, to one selected point per
cell, each ion's LLR, and E per eligible (query, MS2 scan).

A cell is in range where its scan acquired the channel's theoretical m/z
(``Ledger.acquired``, gaps excluded), whether matched or not; a channel out
of range scores 0, a cell in range with no candidate is unmatched.
Selection, per cell, among its candidates within R:

- **production**: the nearest after the run's offset, |x − μ_run|; ties to
  the lower observed m/z, then the lower point index;
- **parity rules**: the nearest on the raw error |x| (the prototype's
  ``nearest``: ties to the lower m/z, and among points of one m/z the last
  below the theoretical m/z or the first at or above it), then e = float32(x) −
  float32(offset(RT)), and intensity and percentile binned in float32. These
  are the prototype's rules applied to a sweep, for measuring how far the
  sweep departs from it; 1e-6 parity is held on the prototype's own frozen
  rows (``replay``), since a sweep's pairs, bounds and ranks are not the
  prototype's.

Either way a point whose intensity is not finite and above 0 is no
candidate, nor a shadow hit (``ShadowSettings.measured``). A shadow position
s is hit by such a point in the m/z interval [s − h, s + h], h = 20·s·10⁻⁶
in float64, the sweep's interval (``core.signal.matching.tolerance_window``);
the pilot's ``|ppm| ≤ 20`` can differ from it at the last bit (Codex's
second re-review of PR A, M), which the frozen replay never meets, since it
reads the pilot's own counts. An ion is matched
when |e| ≤ W, and R ≥ max(10 ppm, W + |μ|) is required (under parity with
room for float32's roundings). Two ions of one query that select one point
in a scan are each counted and both flagged (``shared``, matched or not), as
the prototype counts them.

:func:`ladder_cells` is the public entry: it checks the sweep and the
batch's targets (:func:`check_sweep`, :func:`check_population`) before it
scores anything, as the reducers do (Codex's re-review of PR A, #7: a
nearest-only sweep, or shadows at another spacing, passed straight to it
scored silently).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
import pyarrow as pa

from constellation.massspec.search.ladder.model import (
    N_SHIFTS,
    SHADOW_PPM,
    SHADOW_SHIFTS,
    SHADOW_SPACING,
    TIGHT_PPM,
    Configuration,
    check_number,
    ion_classes,
    ion_llr,
    purity_supply_bins,
    supply_bins,
    terminal_residue,
)
from constellation.massspec.search.ladder.parameters import (
    ALL_FOLDS,
    ParameterSet,
    check_fold,
    check_ms1_tolerance,
    mode_key,
)

__all__ = [
    "LadderContext",
    "ParityOffset",
    "LadderCells",
    "ladder_cells",
    "sequence_facts",
    "check_sweep",
    "check_population",
    "ladder_shadows",
    "check_raw_tolerance",
    "check_feature_version",
]

#: Relative room parity's raw window leaves for float32: e = float32(x) −
#: float32(μ) rounds x, μ and their difference each by at most 2⁻²⁴ of its
#: size, so a raw |x| up to (W + |μ|)(1 + 3·2⁻²⁴) can be matched; 2⁻²⁰ is
#: past that (Codex's re-review of PR A, #9: +10.0000001 ppm rounded to 10
#: and was matched under W = 10, but R = 10 had censored it).
PARITY_RAW_SLACK = 2.0**-20
#: What the ladder's channels are (``ChannelSettings.for_ladder``): the
#: model's classes are of b and y ions without losses at fragment charges
#: 1..min(2, max(1, z − 1)), every one of them (Codex's review of PR A, M6).
_LADDER_FRAGMENTS = {"ion_types": ["B", "Y"], "max_fragment_charge": 2, "fragment_charge_below_precursor": 1,
                     "neutral_losses": None, "top_fragments": None, "min_fragment_mz": None,
                     "precursor_exclusion_th": None, "fragment_isotopes": 1}  # fmt: skip
#: The ``ChannelSettings`` fields of MS1 alone, which the ladder's
#: fragments do not depend on (a purity's isotopes are its own). Every other
#: field is held to ``ChannelSettings.for_ladder()``'s, attribute by
#: attribute, so a field added later is refused until it is named here (the
#: Claude review of PR A after the §1.3 merge, F1: ``to_dict()`` leaves out
#: ``fragment_isotopes`` at 1, so 2 and 3 were scored as the ladder).
_LADDER_MS1_FIELDS = frozenset({"n_isotopes", "isotope_offsets", "top_isotopes", "charge_range",
                                "fallback_charge_range"})  # fmt: skip


def _finite_positive(name: str, value) -> float:
    """A finite positive number (``model.check_number``: never a bool or a
    string, D43)."""
    return check_number(name, value, positive=True)


@lru_cache(maxsize=1 << 16)  # the last 65,536 distinct strings; others are parsed again
def sequence_facts(modified_sequence: str) -> tuple[int, int]:
    """(length, terminal class) of a ProForma string's residues, as the
    compiler parses it (``parse_proforma``): every annotation, label and
    ambiguity group the specification allows is the parser's, not a
    pattern's (Codex's review of PR A, H2: ``KM[Oxidation|INFO:x/y]PEPTIDEK``
    lost its first residues to a split at the slash). The frozen replay keeps
    the prototype's own bracket rule (``replay.pilot_terminal``)."""
    from constellation.core.sequence.proforma import parse_proforma

    residues = parse_proforma(modified_sequence).sequence
    return len(residues), terminal_residue(residues)


def check_feature_version(parameters: ParameterSet) -> None:
    """Refuse parameters fitted on rows of another feature definition: they
    score features they were not fitted on (F6, D53). A set that records no
    version (the pilot's frozen parity set) is not checked. The one check,
    for a scoring context and the frozen replay alike (Codex's third review
    of PR A, M5: the replay scored a set of version 4)."""
    from constellation.massspec.search.ladder.scorer import FEATURE_SET

    fv = getattr(parameters, "feature_version", None)
    if fv is not None and fv != FEATURE_SET["version"]:
        raise ValueError(f"these parameters were fitted on ladder features of version {fv}; this code's are "
                         f"version {FEATURE_SET['version']}: fit them again on its rows")  # fmt: skip


@dataclass(frozen=True)
class ParityOffset:
    """The prototype's per-run offset: ``np.interp`` of the scan's RT over a
    grid of RT bin medians (flat beyond the ends), in ppm."""

    rt: tuple[float, ...]
    offset: tuple[float, ...]

    def __post_init__(self) -> None:
        # A grid, held by value (so it pickles to workers and is hashed into
        # the stage key by its values), nonempty, of finite knots at
        # strictly increasing times: ``np.interp`` silently misreads any
        # other (Codex's review of PR A, M2: two knots reversed gave 0, 0).
        # A zero without its sign (Codex's second re-review of PR A, K: -0.0
        # and 0.0 gave two stage keys for one correction).
        # Each knot a finite number, never a bool or a string (D43).
        rt = tuple(check_number("a parity offset's RT knot", x) for x in self.rt)
        offset = tuple(check_number("a parity offset's knot", x) for x in self.offset)
        if not rt or len(rt) != len(offset):
            raise ValueError("a parity offset needs one offset per RT knot, at least one")
        if any(b <= a for a, b in zip(rt, rt[1:])):
            raise ValueError("a parity offset's RT knots must increase strictly")
        object.__setattr__(self, "rt", rt)
        object.__setattr__(self, "offset", offset)

    def __call__(self, rt: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(rt, np.float64), np.asarray(self.rt, np.float64),
                         np.asarray(self.offset, np.float64))  # fmt: skip


@dataclass(frozen=True)
class LadderContext:
    """How a batch is scored: the ``configuration``, the parameters, the
    run's offset and the fold the run's pairs are in.

    The offset: in parity, ``parity_offset``, a :class:`ParityOffset` (the
    prototype's grid of medians; a grid of values, never a function, so it
    reaches workers and the stage key by value). In production, ``mu_run``
    (ppm) when given (``mu_source`` says from where, "given" by default,
    never "none" or "parity"); else the parameters' offset for the run
    (``ParameterSet.run_offsets``, keyed by ``Ledger.source`` and the MS2
    analyzer: "fitted"); else 0 ("none"), recorded as the 0 it is.

    Without ``parameters`` (the ion-row reducer, which feeds a fit) nothing
    is scored: ``window_ppm`` and ``g`` are then given, and the LLR is NaN."""

    parameters: ParameterSet | None = None
    configuration: Configuration = "production"
    mu_run: float | None = None
    mu_source: str = "given"
    parity_offset: ParityOffset | None = None
    fold: int = ALL_FOLDS
    header_tolerance_ppm: float = 10.0
    tight_ppm: float = TIGHT_PPM
    window: float | None = None
    supply: Literal["scan", "purity"] | None = None

    def __post_init__(self) -> None:
        if self.configuration not in ("parity", "production"):
            raise ValueError(f"configuration must be 'parity' or 'production', got {self.configuration!r}")
        # Widths finite and positive, scalars canonical (Codex's re-review of
        # PR A, #8 and #15: a NaN tight window counted no hit, and an int 0
        # and a float 0.0 offset gave two stage keys).
        object.__setattr__(self, "tight_ppm", _finite_positive("tight_ppm", self.tight_ppm))
        object.__setattr__(self, "header_tolerance_ppm",
                           _finite_positive("header_tolerance_ppm", self.header_tolerance_ppm))  # fmt: skip
        if self.window is not None:
            object.__setattr__(self, "window", _finite_positive("the matching window", self.window))
        if self.mu_run is not None:
            object.__setattr__(self, "mu_run", check_number("mu_run", self.mu_run))  # -0.0 is 0 (K); no bool (D43)
        # One exact check of a fold (Codex's second re-review of PR A, E).
        object.__setattr__(self, "fold", check_fold(self.fold))
        p = self.parameters
        if p is not None:
            if self.configuration != p.objective:
                raise ValueError(f"{self.configuration} scoring needs parameters fitted under the same objective; "
                                 f"these were fitted under {p.objective!r}")  # fmt: skip
            if self.window is not None and float(self.window) != p.window_ppm:
                raise ValueError(f"the window ({self.window} ppm) is not the parameters' ({p.window_ppm} ppm)")
            if self.supply is not None and self.supply != p.g:
                raise ValueError(f"the supply covariate ({self.supply!r}) is not the parameters' ({p.g!r})")
            # Parameters fitted on rows of another feature definition score
            # features they were not fitted on (F6, D53): the rule every
            # reducer applies (``scorer.check_feature_set``), here so that
            # ``ladder_cells`` applies it too (the Claude review of PR B after
            # the PR A merge, F1, D55: a set fitted before D54 recorded no
            # version and passed). A set that records a version is checked
            # whatever its fit; the pilot's records none and is the
            # prototype's.
            from constellation.massspec.search.ladder.scorer import check_feature_set

            check_feature_set(p)
            check_feature_version(p)
        elif self.window is None or self.supply is None:
            raise ValueError("without parameters, give the matching window (window) and the supply covariate (supply)")
        if self.supply not in (None, "scan", "purity"):
            raise ValueError(f"supply must be 'scan' or 'purity', got {self.supply!r}")
        if self.configuration == "parity" and self.g == "purity":
            raise ValueError("the parity configuration is the prototype's, whose g is the scan's supply")
        if self.parity_offset is not None and not isinstance(self.parity_offset, ParityOffset):
            raise ValueError("parity_offset must be a ParityOffset (a grid of values, not a function): a function "
                             "cannot reach a worker or a stage key by its values")  # fmt: skip
        if self.mu_run is not None and self.mu_source in ("none", "parity"):
            raise ValueError(f"mu_source {self.mu_source!r} says no offset was given, but mu_run is")
        if not isinstance(self.mu_source, str) or not self.mu_source:
            raise ValueError("mu_source must name where mu_run came from")
        if self.configuration == "parity":
            if self.parity_offset is None:
                raise ValueError("parity scoring needs the prototype's offset function (parity_offset)")
            if self.mu_run is not None:
                raise ValueError("parity scoring takes its offset from parity_offset, not mu_run")
        elif self.parity_offset is not None:
            raise ValueError("production scoring corrects by mu_run; parity_offset is the parity configuration's")

    @property
    def window_ppm(self) -> float:
        return self.parameters.window_ppm if self.parameters is not None else float(self.window)

    @property
    def g(self) -> str:
        return self.parameters.g if self.parameters is not None else str(self.supply)

    @property
    def needs_run(self) -> bool:
        """Whether scoring looks the run up in the parameters by its
        identity: for its fitted offset (``ParameterSet.run_offsets``; a
        production context given no ``mu_run``) or for its fold (a run the
        parameters know, ``meta["runs"]``, is scored in its own fold only,
        ``ParameterSet.scoring_fold``). A sweep then reads the run's identity
        (``sweep.engine.joins_by_run``), and scoring without it is refused
        rather than read as an unknown run: no offset, or another fold's
        parameters that were trained on it."""
        ps = self.parameters
        if ps is None:
            return False
        offsets = self.configuration != "parity" and self.mu_run is None and bool(ps.run_offsets)
        return offsets or bool(ps.meta.get("runs"))

    def describe(self) -> dict:
        """Everything but the parameters and the offset function, as plain
        data (the parameters by their key; the offset function by its
        grid when it is a :class:`ParityOffset`)."""
        po = self.parity_offset
        return {
            "configuration": self.configuration,
            "parameters": None if self.parameters is None else self.parameters.key(),
            "window_ppm": self.window_ppm,
            "g": self.g,
            "mu_run": self.mu_run,
            "mu_source": self.mu_source if self.mu_run is not None else None,
            "parity_offset": None if po is None else {"rt": list(po.rt), "offset": list(po.offset)},
            "fold": self.fold,
            "header_tolerance_ppm": self.header_tolerance_ppm,
            "tight_ppm": self.tight_ppm,
        }  # fmt: skip


@dataclass(frozen=True)
class LadderCells:
    """What :func:`ladder_cells` found in a batch.

    Per pair (the scored eligible pairs, sorted as ``QueryBatch.eligible``):
    ``query``, ``row``, ``evidence`` (E), ``n_ions`` … ``n_shared``,
    ``transmitted_share``, ``purity`` and its parts, the header flag, ``g``,
    its bin and source, the offset, the mode and the parameters' mode.

    Per cell with a cell (the selected candidate): ``cell_pair`` (into the
    pairs), its channel, point, raw error, residual, intensity, percentile,
    chance count, shadow exposure and the hits among it (D26), class,
    ``matched``, ``shared`` and ``llr``.

    Per candidate (every row of the cells, for the ion-row reducer):
    ``cand_cell`` (into the cells) and ``cand_selected``; the cells' arrays
    are indexed through it."""

    # pairs
    query: np.ndarray
    row: np.ndarray
    evidence: np.ndarray
    n_ions: np.ndarray
    n_in_range: np.ndarray
    n_matched: np.ndarray
    n_tight: np.ndarray
    n_shared: np.ndarray
    transmitted_share: np.ndarray
    purity: np.ndarray
    purity_unclipped: np.ndarray
    purity_partial: np.ndarray
    purity_complete: np.ndarray
    co_isolated: bool
    header_match: np.ndarray
    header_isotope: np.ndarray
    g: np.ndarray
    g_bin: np.ndarray
    g_source: np.ndarray
    mu_run: np.ndarray
    mode: np.ndarray
    parameter_mode: np.ndarray
    mu_source: str
    # cells (selected candidates)
    cell_pair: np.ndarray
    cell_channel: np.ndarray
    cell_channel_index: np.ndarray
    cell_point: np.ndarray
    cell_mz_observed: np.ndarray
    cell_error_raw: np.ndarray
    cell_error: np.ndarray
    cell_intensity: np.ndarray
    cell_percentile: np.ndarray
    cell_chance_count: np.ndarray
    cell_exposed: np.ndarray
    cell_exposed_hits: np.ndarray
    #: The most positions the cell could expose: the 40 less those on its
    #: ion's own isotopes where the sweep excludes them (none under parity);
    #: -1 where ``cell_exposed`` is (D61).
    cell_exposable: np.ndarray
    cell_class: np.ndarray
    cell_ion_number: np.ndarray
    cell_matched: np.ndarray
    cell_shared: np.ndarray
    cell_llr: np.ndarray
    # candidates
    cand_cell: np.ndarray
    cand_selected: np.ndarray
    cand_point: np.ndarray
    cand_mz_observed: np.ndarray
    cand_error_raw: np.ndarray
    cand_error: np.ndarray
    cand_intensity: np.ndarray
    cand_percentile: np.ndarray
    # the fold the pairs were scored in (the run's own where the parameters
    # know it; Codex's re-review of PR B, #6)
    fold: int = ALL_FOLDS


def _first_of_groups(group: np.ndarray, *keys: np.ndarray) -> np.ndarray:
    """The row of each group (``group`` ascending) with the smallest keys, in
    order (``keys`` most significant first)."""
    order = np.lexsort((*reversed(keys), group))
    g = group[order]
    first = np.ones(order.size, bool)
    if order.size:
        first[1:] = g[1:] != g[:-1]
    return order[first]


def _supply(scans, rows: np.ndarray, *, imputed: bool) -> np.ndarray:
    """TIC × injection time (s) of each MS2 scan: what the prototype's g is
    the log of. An injection time the ledger imputed is used only when
    ``imputed`` (production); the prototype read none, so parity's g is
    then missing (NaN, bin 2). A supply that is not a finite value ≥ 0 is
    missing (NaN)."""
    iit = scans.iit[rows] / 1000.0
    if not imputed and scans.iit_imputed is not None:
        iit = np.where(scans.iit_imputed[rows], np.nan, iit)
    supply = scans.tic[rows] * iit
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(supply) & (supply >= 0), supply, np.nan)


def check_raw_tolerance(batch, window_ppm: float, mu: np.ndarray, tight_ppm: float, *,
                        parity: bool = False) -> float:  # fmt: skip
    """The sweep's raw MS2 tolerance R (ppm), refused unless it is finite,
    in ppm, one for every channel, and at least max(tight window, W + |μ|)
    for every offset μ applied (D6; Codex's review of PR A, H7): a point
    past R is never a candidate, so a narrower R silently censors matches,
    tight counts and the fit's rows. No slack in production: R ≥ W + |μ|
    exactly. Parity's residual is float32's, which matches a raw error
    rounded down onto W; it needs R ≥ (W + |μ|)(1 + :data:`PARITY_RAW_SLACK`)
    (its re-review, #9)."""
    value, unit = batch.settings.tolerance(2)
    value = float(value)
    if str(unit) != "ppm":
        raise ValueError(f"the ladder scorer's MS2 tolerance is in ppm (its window is), not {unit!r}")
    if not math.isfinite(value):
        raise ValueError(f"the sweep's MS2 tolerance must be finite, not {value}")
    fragments = batch.plan.fragments
    if fragments is not None and fragments.tolerance is not None:
        raise ValueError("the ladder scorer matches every fragment at the sweep's one raw tolerance: the plan "
                         "gives its channels tolerances of their own")  # fmt: skip
    tight_ppm = _finite_positive("tight_ppm", tight_ppm)
    window_ppm = _finite_positive("the matching window", window_ppm)
    worst = float(np.max(np.abs(mu))) if np.size(mu) else 0.0
    if not math.isfinite(worst):
        raise ValueError("the run's offset is not finite")
    reach = window_ppm + worst
    if parity:
        reach *= 1.0 + PARITY_RAW_SLACK
    need = max(tight_ppm, reach)
    if value < need:
        raise ValueError(f"the sweep's raw tolerance ({value} ppm) is narrower than the tight window "
                         f"({tight_ppm} ppm) or the window plus the run's offset ({window_ppm} + {worst:.6g} ppm"
                         f"{', with float32 room under parity' if parity else ''}): widen it and sweep again")  # fmt: skip
    return value


def _check_channels(plan, *, channels: bool = True) -> None:
    """Refuse a plan whose fragment channels are not the ladder the model
    was fitted on (M6): other series, losses (which took the intact ions'
    classes), a floor, an exclusion or a top N (which removed ions the
    model scores as misses), per-channel tolerances (H7). ``channels``
    checks the channels themselves too (a pass over them: a chunk's plan,
    never the whole plan per batch)."""
    import dataclasses

    from constellation.massspec.peptide.channels import ChannelSettings

    got_settings, ladder = plan.settings, ChannelSettings.for_ladder()
    diff = {}
    for f in dataclasses.fields(ChannelSettings):
        if f.name in _LADDER_MS1_FIELDS:
            continue
        a, b = getattr(got_settings, f.name, None), getattr(ladder, f.name)
        if f.name == "ion_types":
            a, b = sorted(str(getattr(x, "name", x)) for x in (a or ())), sorted(x.name for x in b)
        if a != b:
            diff[f.name] = a
    if diff:
        raise ValueError(f"the ladder model scores the b/y ladder of ChannelSettings.for_ladder(); this plan's "
                         f"fragments differ: {diff}")  # fmt: skip
    fr = plan.fragments
    if fr is None:
        raise ValueError("the ladder scorer needs fragment channels: compile MS2")
    if fr.tolerance is not None:
        raise ValueError("the ladder scorer matches every fragment at the sweep's one raw tolerance: the plan "
                         "gives its channels tolerances of their own")  # fmt: skip
    if channels and fr.n and (np.any(fr.loss != 0) or not np.all((fr.ion_type == 1) | (fr.ion_type == 4))):
        raise ValueError("the ladder's channels are b and y ions without losses")
    # A fragment's isotope channel is not a ladder class: the model's classes
    # are monoisotopic ions (F1; ``search.score._refuse_fragment_isotopes``).
    if channels and fr.n and np.any(np.asarray(fr.isotope) != 0):
        raise ValueError("the ladder's channels are monoisotopic fragment ions: this plan has fragment isotope "
                         "channels (ChannelSettings.fragment_isotopes > 1)")  # fmt: skip


def ladder_shadows(configuration: str, cells: str = "matched"):
    """The MS2 ``ShadowSettings`` the ladder model's chance rate was built
    on: the pilot's 40 positions at ±``SHADOW_PPM`` ppm, counted by
    position, of measured points only (D27), on ``cells``. Under parity a
    position on the ion's own isotopes is counted (``exclude_own=False``),
    as the pilot counted it, its rate (h + ½)/41 over all 40 (the Claude
    review of PR A after the §1.3 merge, science F2, D50); under production
    it is not, its rate (h + ½)/(exposed + 1) over the rest. Every other
    field is ``ShadowSettings``' default."""
    from constellation.massspec.sweep.shadows import ShadowSettings

    if configuration not in ("parity", "production"):
        raise ValueError(f"configuration must be 'parity' or 'production', got {configuration!r}")
    return ShadowSettings(cells=cells, shifts=SHADOW_SHIFTS, spacing=SHADOW_SPACING, tolerance_ppm=SHADOW_PPM,
                          measured=True, exclude_own=configuration != "parity")  # fmt: skip


def _check_shadows(sh, configuration: str) -> None:
    """Refuse MS2 shadows other than :func:`ladder_shadows`, field by field
    (``cells`` aside: the scorer's are matched, a fit's eligible, checked by
    each), so a fit and a score cannot count chance under different floors,
    enrichments or own-isotope rules, and a field added later is refused
    until it is named here (the Claude review of PR A after the §1.3 merge,
    F2: own_floor, enrichment and label_enrichment were not compared)."""
    import dataclasses

    want = ladder_shadows(configuration)
    diff = {f.name: getattr(sh, f.name, None) for f in dataclasses.fields(want)
            if f.name != "cells" and getattr(sh, f.name, None) != getattr(want, f.name)}  # fmt: skip
    if diff:
        raise ValueError(f"the ladder model's chance rate assumes the pilot's shadows ({N_SHIFTS} positions at "
                         f"steps {SHADOW_SHIFTS[0]}..{SHADOW_SHIFTS[-1]} of {SHADOW_SPACING}/z, ±{SHADOW_PPM} ppm, "
                         f"counted by position, of measured points only, own isotopes "
                         f"{'counted' if configuration == 'parity' else 'excluded'} under {configuration}, at "
                         f"the default floor and enrichments: ladder_shadows()); these differ: {diff}")  # fmt: skip


def check_sweep(batch, ctx: LadderContext) -> None:
    """Refuse a sweep the model was not built for (module docstring), before
    anything is chosen: its MS2 analyzers (H1), its raw tolerance (H7, #9),
    its rule, point features and shadows (M6, #5), its channels (M6), and
    for a purity g its MS1 tolerance (Codex's re-review of PR A, #8: NaN or
    −1 ppm read every purity as unknown)."""
    settings = batch.settings
    batch.scans.one_analyzer(2, "the ladder scorer")
    tol = settings.tolerances.get(2) if hasattr(settings, "tolerances") else None
    if tol is None:
        raise ValueError("the ladder scorer needs MS2: sweep level 2")
    check_raw_tolerance(batch, ctx.window_ppm, np.zeros(1), ctx.tight_ppm, parity=ctx.configuration == "parity")
    rule = settings.rule_for(2)
    if rule.name != "all":
        raise ValueError(f"the ladder scorer selects among every point within the tolerance: match MS2 by 'all', "
                         f"not {rule.name!r}")  # fmt: skip
    if "percentile" not in settings.features_for(2):
        raise ValueError("the ladder scorer needs the MS2 point feature 'percentile' (SweepSettings.point_features)")
    sh = settings.shadows_for(2)
    if sh is None:
        raise ValueError("the ladder scorer needs MS2 shadows (SweepSettings.shadows)")
    _check_shadows(sh, ctx.configuration)
    if ctx.g == "purity":
        if 1 not in settings.tolerances:
            raise ValueError("a purity g needs MS1: sweep level 1")
        # The purity the model was fitted on is of each MS1 channel's nearest
        # point (the ladder preset's rule; Codex's second re-review of PR A,
        # D: by "all", six points within tolerance gave purity 1 for 1/6).
        if settings.rule_for(1).name != "nearest":
            raise ValueError(f"a purity g is of each MS1 channel's nearest point: match MS1 by 'nearest', not "
                             f"{settings.rule_for(1).name!r}")  # fmt: skip
        tol = check_ms1_tolerance(settings.tolerance(1))
        # The purity a set's g was fitted on is at its MS1 tolerance (plan
        # §3.7, D44: 10 and 30 ppm gave purity bins 0 and 2, E 36.0 and 39.0,
        # under one parameters key).
        if ctx.parameters is not None and tol != ctx.parameters.ms1_tolerance:
            raise ValueError(f"the sweep's MS1 tolerance {tol} is not the one these parameters' purity g was fitted "
                             f"at {ctx.parameters.ms1_tolerance}: sweep MS1 at theirs")  # fmt: skip
        # A channel's own tolerance takes precedence over the sweep's
        # (``sweep.engine``), so the purity is matched at the sweep's MS1
        # tolerance only when no isotope channel has one (Codex's third
        # review of PR A, H1: isotopes at 30 ppm under a 10 ppm sweep gave
        # purity 0.5 for 0, under the parameters' key), as no fragment
        # channel may (``check_raw_tolerance``).
        iso = batch.plan.isotopes
        if iso is not None and iso.tolerance is not None:
            raise ValueError("a purity g is matched at the sweep's one MS1 tolerance, the parameters': this plan "
                             "gives its isotope channels tolerances of their own")  # fmt: skip
    _check_channels(batch.plan, channels=False)


def check_population(plan, queries: np.ndarray) -> None:
    """Refuse queries of no population or no ladder (Codex's review of PR A,
    H6, M6), at reduce time, so a reducer used directly holds the wrapper's
    rule: a target id (its re-review, #13: a null one was written in memory
    and refused on disk), a sequence that parses to residues, a positive
    charge, a non-null ``is_decoy`` (an unknown is never made a target), and
    at least one channel."""
    queries = np.asarray(queries, np.int64)
    if not queries.size:
        return
    _check_channels(plan, channels=plan.n_queries == queries.size)
    t = plan.targets.take(pa.array(queries))
    for name in ("target_id", "modified_sequence", "precursor_charge", "is_decoy"):
        if t.column(name).null_count:
            raise ValueError(f"every ladder target needs {name!r}: a b/y ladder is a sequence's at a charge, a "
                             f"row names its target, and a score belongs to targets or to decoys")  # fmt: skip
    if np.any(plan.precursor_charge[queries] < 1):
        raise ValueError("every ladder target needs a positive precursor charge")
    for seq in dict.fromkeys(t.column("modified_sequence").to_pylist()):
        if not seq or sequence_facts(seq)[0] < 1:
            raise ValueError(f"a ladder target's sequence {seq!r} has no residues")
    offsets = plan.fragments.offsets
    empty = np.flatnonzero(offsets[queries + 1] == offsets[queries])
    if empty.size:
        tid = t.column("target_id")[int(empty[0])].as_py()
        raise ValueError(f"target {tid}: its ladder compiled to no channel, so nothing could score it")
    _check_inventory(plan, queries, t)


def _check_inventory(plan, queries: np.ndarray, t: pa.Table) -> None:
    """Each query's channels are its whole ladder (Codex's third review of PR
    A, M1): every b and y ion at every bond, at every fragment charge 1..min(2,
    max(1, z − 1)), once, 2(L − 1)·n_z ions. The settings alone do not say
    so: a plan compiled with ``acquired_ranges`` dropped ions under
    ``for_ladder()``'s settings, and E summed over 9 of 18 ions under one key.
    Whether a scan acquired an ion is decided scan by scan (``Ledger.
    acquired``), never at compile time. The work is the queries' channels."""
    from constellation.massspec.sweep.schedule import ragged_arange

    fr = plan.fragments
    starts, ends = fr.offsets[queries], fr.offsets[queries + 1]
    n = (ends - starts).astype(np.int64)
    lengths = np.array([sequence_facts(s)[0] for s in t.column("modified_sequence").to_pylist()], np.int64)
    z = plan.precursor_charge[queries].astype(np.int64)
    n_z = np.minimum(2, np.maximum(1, z - 1))
    want = 2 * (lengths - 1) * n_z
    bad = np.flatnonzero(n != want)
    if not bad.size:
        at = ragged_arange(starts, n)
        q = np.repeat(np.arange(queries.size), n)
        pos = np.asarray(fr.position, np.int64)[at]
        fz = np.asarray(fr.fragment_charge, np.int64)[at]
        typ = np.asarray(fr.ion_type, np.int64)[at]
        inside = (pos >= 0) & (pos <= np.repeat(lengths, n) - 2) & (fz >= 1) & (fz <= np.repeat(n_z, n)) & \
            ((typ == 1) | (typ == 4))  # fmt: skip
        key = ((q * 2 + (typ == 4)) * 2 + (fz - 1)) * (int(lengths.max(initial=1)) + 1) + pos
        unique = np.unique(key[inside]).size == key.size if inside.all() else False
        if unique:
            return
        # The first query of a channel outside its ladder or given twice.
        ok = np.ones(queries.size, bool)
        ok[q[~inside]] = False
        order = np.argsort(key, kind="stable")
        dup = np.zeros(key.size, bool)
        dup[order[1:]] = key[order[1:]] == key[order[:-1]]
        ok[q[dup]] = False
        bad = np.flatnonzero(~ok)
    i = int(bad[0])
    tid = t.column("target_id")[i].as_py()
    raise ValueError(f"target {tid}: its plan's channels are not its whole b/y ladder ({int(n[i])} channels, "
                     f"{int(want[i])} expected: every b and y ion at every bond and fragment charge, once); a plan "
                     f"compiled with acquired_ranges or otherwise narrowed is not scored, since a scan's acquired "
                     f"range is decided scan by scan")  # fmt: skip


def ladder_cells(batch, ctx: LadderContext, *, co_isolation=None, queries: np.ndarray | None = None) -> LadderCells:
    """The ladder evidence of ``batch`` (:func:`_ladder_cells`), after the
    checks every reducer makes: the sweep (:func:`check_sweep`) and the
    batch's targets (:func:`check_population`). The public entry; a reducer
    that has checked its batch calls :func:`_ladder_cells` itself."""
    check_sweep(batch, ctx)
    check_population(batch.plan, batch.queries if queries is None else np.asarray(queries, np.int64))
    return _ladder_cells(batch, ctx, co_isolation=co_isolation, queries=queries)


def _ladder_cells(batch, ctx: LadderContext, *, co_isolation=None, queries: np.ndarray | None = None) -> LadderCells:
    """The ladder evidence of ``batch`` (module docstring): every §1.2
    eligible (query, MS2 scan) pair, each with its header flag (the
    prototype scored only pairs whose flag named the query; a consumer that
    wants those filters on ``header_match``, and the off-target pairs stay
    for the ladder score's p0). ``co_isolation`` (``sweep.windows.
    CoIsolation`` of the same batch, the same eligible pairs) gives the
    production g its purity.

    Refused before anything is chosen (Codex's review of PR A): a run whose
    MS2 was measured by several analyzers, or by some named and some not
    (H1: every path, whatever gives the offset); a raw tolerance that
    censors (:func:`check_raw_tolerance`, H7). A point whose intensity is
    not finite and above 0 is no candidate, as the pilot's upstream took
    none (M8)."""
    from constellation.massspec.sweep.reduce import _find_cells

    plan, scans = batch.plan, batch.scans
    analyzer = scans.one_analyzer(2, "the ladder scorer")
    W = ctx.window_ppm
    production = ctx.configuration == "production"
    tr = batch.transmission(2, queries)
    q, r = tr.query, tr.row
    hm = batch.header(2, queries)
    header = hm.matches(ctx.header_tolerance_ppm)
    n_pairs = q.size

    # The pairs' modes, and the parameters each is scored with; a scan of
    # no recorded mode is mode "*".
    codes, modes = scans.fragmentation_modes()
    names = np.array([mode_key(m) for m in modes] + ["*"], dtype=object)
    pair_mode = names[np.where(codes[r] >= 0, codes[r], len(modes))] if n_pairs else np.empty(0, object)
    resolved_by_name: dict = {}
    # A run the parameters know is scored in its own fold (Codex's re-review
    # of PR B, #6); the parameters' mode reported is the one they were
    # fitted as (a reference mode's stand in under the scan's: #7).
    fold = ctx.fold
    if ctx.parameters is not None:
        if ctx.needs_run and scans.source is None:
            raise ValueError("these parameters know runs by their identity (fitted offsets or folds), but the sweep "
                             "read none: the reducer must join by run (sweep.engine.joins_by_run)")  # fmt: skip
        fold = ctx.parameters.scoring_fold(ctx.fold, scans.source, analyzer)
        resolved = {m: ctx.parameters.resolve(m, fold) for m in dict.fromkeys(pair_mode.tolist())}
        resolved_by_name = {name: prm for name, prm in resolved.values()}
        # One window, g and objective for every mode a pair is scored by,
        # the context's (D40): the cells' hits are tested at W, each LLR is
        # of its mode's parameters, and the two must be one.
        for name, prm in resolved_by_name.items():
            if (prm.window_ppm, prm.g, prm.objective) != (W, ctx.g, ctx.configuration):
                raise ValueError(f"mode {name}'s parameters ({prm.window_ppm} ppm, g {prm.g!r}, {prm.objective}) are "
                                 f"not the set's ({W} ppm, g {ctx.g!r}, {ctx.configuration})")  # fmt: skip
        reported = {m: str(prm.extra.get("fitted_as") or name) for m, (name, prm) in resolved.items()}
        param_mode = np.array([reported[m] for m in pair_mode.tolist()], dtype=object)
        dispatch = np.array([resolved[m][0] for m in pair_mode.tolist()], dtype=object)
    else:
        param_mode = np.full(n_pairs, None, dtype=object)
        dispatch = param_mode

    # The supply covariate g per pair (§3.3; D3; Codex's review of PR A, M7).
    # Parity's is the prototype's log10(max(TIC·iit, 1)). Production's scan
    # g is log10(TIC·iit) with no floor (a subunit supply keeps its
    # logarithm, a measured 0 is −inf, bin 0); its purity g is
    # log10(purity·TIC·iit) where the purity is certain (known, its windows
    # acquired whole, every transmitted isotope given a channel) and the
    # supply measured; elsewhere the scan's own supply in bins of its own
    # (``purity_supply_bins``). ``g_source`` says what g is: "scan",
    # "purity", "scan:unknown" / "scan:partial" / "scan:incomplete" (why
    # the purity was not used), or "missing" (no supply: g null, the
    # missing bin). An imputed injection time is used only in production.
    supply = _supply(scans, r, imputed=production)
    has_supply = ~np.isnan(supply)
    purity = np.full(n_pairs, np.nan)
    purity_raw = np.full(n_pairs, np.nan)
    partial = np.zeros(n_pairs, bool)
    complete = np.zeros(n_pairs, bool)
    bracketed = np.zeros(n_pairs, bool)
    if co_isolation is not None:
        if not (np.array_equal(co_isolation.query, q) and np.array_equal(co_isolation.row, r)):
            raise ValueError("the co-isolation share is not of this batch's eligible pairs")
        # Of this batch, not only of its coordinates (Codex's third review of
        # PR A, M2: a share of another sweep, at another MS1 tolerance, has
        # the same local query and row numbers).
        from constellation.massspec.sweep.windows import co_isolation_binding

        if getattr(co_isolation, "binding", None) != co_isolation_binding(batch, q, r):
            raise ValueError("the co-isolation share is not of this batch: it was computed on another sweep (another "
                             "run, MS1 tolerance, rule or isolation, or other pairs); compute it with "
                             "sweep.windows.co_isolation on this batch")  # fmt: skip
        purity = np.asarray(co_isolation.purity, np.float64)
        purity_raw = np.asarray(co_isolation.purity_unclipped, np.float64)
        partial = np.asarray(co_isolation.partial, bool)
        complete = np.asarray(co_isolation.complete, bool)
        bracketed = (np.asarray(co_isolation.prev_scan) >= 0) | (np.asarray(co_isolation.next_scan) >= 0)
    use_purity = ctx.g == "purity"
    if use_purity and co_isolation is None:
        raise ValueError("these parameters' g is the purity's: score with the co-isolation share (MS1 and window totals)")
    with np.errstate(invalid="ignore", divide="ignore"):
        g_scan = np.log10(supply) if production else np.log10(np.maximum(supply, 1.0))
        g_pur = np.log10(purity * supply)
    if use_purity:
        known = ~np.isnan(purity)
        certain = known & ~partial & complete & has_supply
        g = np.where(certain, g_pur, g_scan)
        why = np.where(known, np.where(partial, "scan:partial", "scan:incomplete"),
                       np.where(~complete & bracketed, "scan:incomplete", "scan:unknown"))  # fmt: skip
        g_source = np.where(~has_supply, "missing", np.where(certain, "purity", why)).astype(object)
        g_bin = purity_supply_bins(g_pur, certain, g_scan)
    else:
        g = g_scan
        g_source = np.where(has_supply, "scan", "missing").astype(object)
        g_bin = supply_bins(g)

    # The offset per pair. The sweep's raw tolerance R must hold every
    # candidate the corrected window can select: R ≥ W + |μ| (D6).
    if ctx.configuration == "parity":
        mu_pair = np.asarray(ctx.parity_offset(scans.rt[r]), np.float64)
        mu_source = "parity"
    else:
        mu, mu_source = ctx.mu_run, ctx.mu_source
        if mu is None:  # a run without an identity was refused above
            mu = None if ctx.parameters is None else ctx.parameters.offset(scans.source, analyzer)
            mu_source = "fitted" if mu is not None else "none"
        mu_pair = np.full(n_pairs, 0.0 if mu is None else float(mu))
    if n_pairs and not np.all(np.isfinite(mu_pair)):
        raise ValueError("the run's offset is not finite")
    check_raw_tolerance(batch, W, mu_pair, ctx.tight_ppm, parity=ctx.configuration == "parity")

    # The cells of the scored pairs.
    # A cell is in range where its scan acquired the channel's theoretical
    # m/z (``Ledger.acquired``), matched or not: a match whose point lies
    # inside the range for a channel just outside it is not counted (D4).
    cells = batch.cells(2, fill=True, queries=queries)
    pct_all = cells.features.get("percentile")
    if pct_all is None:
        raise ValueError("the ladder scorer needs the MS2 point feature 'percentile' (SweepSettings.point_features)")
    h_all = cells.shadow_count
    if h_all is None:
        raise ValueError("the ladder scorer needs MS2 shadows (SweepSettings.shadows)")
    exp_all, exp_hits_all = cells.shadow_exposed, cells.shadow_exposed_hits
    cell_pair_all = _find_cells((q, r), (cells.query, cells.row)) if n_pairs else np.full(cells.n, -1)
    if cells.n:
        acquired = scans.acquired(cells.row, cells.channels.mz[cells.channel_index])
        cell_pair_all = np.where(acquired, cell_pair_all, -1)
    rows = np.flatnonzero(cell_pair_all >= 0)
    cq, cr, cc = cells.query[rows], cells.row[rows], cells.channel[rows]
    pair_of_row = cell_pair_all[rows]
    ch_row = cells.channel_index[rows]
    matched_row = cells.matched[rows].copy()
    x = cells.mz_error_ppm[rows].astype(np.float64, copy=True)
    mz_obs = cells.mz_observed[rows].astype(np.float64, copy=True)
    point = cells.point_index[rows].astype(np.int64, copy=True)
    inten_row = cells.intensity[rows].astype(np.float64, copy=True)
    pct_row = pct_all[rows].astype(np.float64, copy=True)
    h_row = h_all[rows]
    exp_row, exp_hits_row = exp_all[rows], exp_hits_all[rows]

    def cell_starts(cq_, cr_, cc_) -> np.ndarray:
        new_ = np.ones(cq_.size, bool)
        if cq_.size:
            new_[1:] = (cq_[1:] != cq_[:-1]) | (cr_[1:] != cr_[:-1]) | (cc_[1:] != cc_[:-1])
        return new_

    # A point whose intensity was not measured (not finite, or not above 0)
    # is no candidate (M8): dropped, and a cell left with none is an empty
    # cell, as one the sweep found nothing in.
    with np.errstate(invalid="ignore"):
        unmeasured = matched_row & ~(np.isfinite(inten_row) & (inten_row > 0))
    if unmeasured.any():
        new = cell_starts(cq, cr, cc)
        group = np.cumsum(new) - 1
        has_good = np.bincount(group, weights=(~unmeasured).astype(np.float64), minlength=int(new.sum())) > 0
        keep = ~unmeasured | (new & ~has_good[group])
        emptied = keep & unmeasured
        matched_row[emptied] = False
        x[emptied] = np.nan
        mz_obs[emptied] = np.nan
        point[emptied] = -1
        inten_row[emptied] = 0.0
        pct_row[emptied] = np.nan
        at = np.flatnonzero(keep)
        rows, cq, cr, cc, pair_of_row, ch_row = rows[at], cq[at], cr[at], cc[at], pair_of_row[at], ch_row[at]
        matched_row, x, mz_obs, point = matched_row[at], x[at], mz_obs[at], point[at]
        inten_row, pct_row, h_row = inten_row[at], pct_row[at], h_row[at]
        exp_row, exp_hits_row = exp_row[at], exp_hits_row[at]
    new = cell_starts(cq, cr, cc)
    group = np.cumsum(new) - 1
    n_cells = int(new.sum())
    mu_row = mu_pair[pair_of_row]
    if ctx.configuration == "parity":
        # The pilot's nearest (searchsorted on the scan's sorted m/z): the
        # least |x|, ties to the lower m/z; among points of one m/z, the last
        # below the theoretical m/z and the first at or above it (M2).
        key = np.abs(x)
        theo = cells.channels.mz[ch_row]
        third = np.where(mz_obs < theo, -point, point)
    else:
        key = np.abs(x - mu_row)
        third = point
    key = np.where(matched_row, key, np.inf)
    sel_rows = _first_of_groups(group, key, np.where(matched_row, mz_obs, np.inf), third)
    sel_mask = np.zeros(rows.size, bool)
    sel_mask[sel_rows] = True

    cell_pair = pair_of_row[sel_rows]
    s_matched = matched_row[sel_rows]
    s_x = x[sel_rows]
    if ctx.configuration == "parity":
        e_row = (x.astype(np.float32) - mu_row.astype(np.float32)).astype(np.float64)
    else:
        e_row = x - mu_row
    s_e = e_row[sel_rows]
    with np.errstate(invalid="ignore"):
        hit = s_matched & (np.abs(s_e) <= W)
    abs_x = np.where(matched_row, np.abs(x), np.inf)
    best_raw = np.full(n_cells, np.inf)
    np.minimum.at(best_raw, group, abs_x)
    tight = best_raw <= ctx.tight_ppm

    # A point two ions of a query selected in one scan: each still counted
    # (as the prototype counts them), each flagged ``shared``, matched or
    # not (L2: the flag is of the selection, not of the window).
    s_point = point[sel_rows]
    shared = np.zeros(n_cells, bool)
    h_at = np.flatnonzero(s_point >= 0)
    if h_at.size > 1:
        by = np.lexsort((s_point[h_at], cell_pair[h_at]))
        hp, pp = cell_pair[h_at][by], s_point[h_at][by]
        dup = np.zeros(by.size, bool)
        same = (hp[1:] == hp[:-1]) & (pp[1:] == pp[:-1])
        dup[1:] |= same
        dup[:-1] |= same
        shared[h_at[by][dup]] = True

    # Classes, from each query's parsed sequence (H2), over the batch's own
    # queries only (M9: no vector of the plan's length).
    ch = ch_row[sel_rows]
    channels = cells.channels
    targets = plan.targets
    local_q = np.unique(q)
    seqs = targets.column("modified_sequence").take(np.asarray(local_q)).to_pylist() if local_q.size else []
    facts = [sequence_facts(s) for s in seqs]
    len_local = np.array([f[0] for f in facts], np.int64)
    term_local = np.array([f[1] for f in facts], np.int64)
    cq_sel = q[cell_pair]
    at_q = np.searchsorted(local_q, cq_sel)
    len_sel, term_sel = len_local[at_q], term_local[at_q]
    cls = ion_classes(term_sel, channels.ion_type[ch], channels.fragment_charge[ch], plan.precursor_charge[cq_sel],
                      channels.position[ch], len_sel) if ch.size else np.empty(0, np.int16)  # fmt: skip
    is_y = channels.ion_type[ch] == 4
    ion_number = np.where(is_y, len_sel - 1 - channels.position[ch], channels.position[ch] + 1)

    intensity = inten_row[sel_rows]
    percentile = pct_row[sel_rows]
    chance = h_row[sel_rows]
    exposed, exposed_hits = exp_row[sel_rows], exp_hits_row[sel_rows]
    # What each cell could expose were every position acquired: the shifts
    # less its own isotopes' (``sweep.shadows.exposure`` without a ledger),
    # what a fit's low-exposure diagnostic is measured against (the Claude
    # review of PR B after the PR A merge, F6 and science F3, D61).
    from constellation.massspec.sweep.shadows import exposure as _exposure

    sh2 = batch.settings.shadows_for(2)
    own = plan.own_positions_at(2, ch, sh2) if ch.size else np.zeros(0, np.int64)
    exposable = _exposure(None, np.zeros(ch.size, np.int64), channels.mz[ch], channels.fragment_charge[ch], sh2,
                          own=own) if ch.size else np.zeros(0, np.int64)  # fmt: skip
    exposable = np.where(np.asarray(exposed) < 0, -1, exposable).astype(np.int64)

    # Each cell's LLR, by the parameters of its pair's mode. The prototype's
    # ion rows hold intensity and percentile in float32, and it bins them so
    # (a float32 log10); its rule does too.
    if ctx.configuration == "parity":
        llr_int = intensity.astype(np.float32)
        llr_pct = percentile.astype(np.float32)
    else:
        llr_int, llr_pct = intensity, percentile
    llr = np.zeros(n_cells) if ctx.parameters is not None else np.full(n_cells, np.nan)
    cell_param = dispatch[cell_pair] if n_cells else np.empty(0, object)
    # The chance rate: parity's is the pilot's h out of its 40 positions;
    # production's the hits among the positions the scan acquired (D26).
    for m in (dict.fromkeys(cell_param.tolist()) if ctx.parameters is not None else ()):
        at = np.flatnonzero(cell_param == m)
        prm = resolved_by_name[m]
        if production:
            llr[at] = ion_llr(prm, cls=cls[at], g_bin=g_bin[cell_pair[at]], matched=hit[at], error=s_e[at],
                              intensity=llr_int[at], percentile=llr_pct[at], chance_count=exposed_hits[at],
                              exposed=exposed[at], mu=0.0)  # fmt: skip
        else:
            llr[at] = ion_llr(prm, cls=cls[at], g_bin=g_bin[cell_pair[at]], matched=hit[at], error=s_e[at],
                              intensity=llr_int[at], percentile=llr_pct[at], chance_count=chance[at])  # fmt: skip

    def per_pair(values) -> np.ndarray:
        return np.bincount(cell_pair, weights=values, minlength=n_pairs)

    evidence = per_pair(llr) / math.log(10)
    if ctx.parameters is not None and not np.all(np.isfinite(evidence)):
        raise ValueError("a pair's E is not finite")
    offsets = plan.fragments.offsets
    n_ions = (offsets[q + 1] - offsets[q]).astype(np.int64)
    return LadderCells(
        query=q, row=r, evidence=evidence, n_ions=n_ions,
        n_in_range=np.bincount(cell_pair, minlength=n_pairs), n_matched=per_pair(hit).astype(np.int64),
        n_tight=per_pair(tight).astype(np.int64), n_shared=per_pair(shared).astype(np.int64),
        transmitted_share=tr.share, purity=purity, purity_unclipped=purity_raw, purity_partial=partial,
        purity_complete=complete, co_isolated=co_isolation is not None,
        header_match=header, header_isotope=hm.isotope, g=g, g_bin=g_bin, g_source=g_source,
        mu_run=mu_pair, mode=pair_mode, parameter_mode=param_mode, mu_source=mu_source, fold=fold,
        cell_pair=cell_pair, cell_channel=cc[sel_rows], cell_channel_index=ch, cell_point=s_point,
        cell_mz_observed=mz_obs[sel_rows], cell_error_raw=s_x, cell_error=s_e, cell_intensity=intensity,
        cell_percentile=percentile, cell_chance_count=chance, cell_exposed=exposed,
        cell_exposed_hits=exposed_hits, cell_exposable=exposable, cell_class=cls, cell_ion_number=ion_number,
        cell_matched=hit, cell_shared=shared, cell_llr=llr,
        cand_cell=group, cand_selected=sel_mask, cand_point=point, cand_mz_observed=mz_obs, cand_error_raw=x,
        cand_error=e_row, cand_intensity=inten_row, cand_percentile=pct_row,
    )  # fmt: skip
