"""The production ladder fit (ladder-evidence plan §3.8, §3.9): offsets
calibrated on raw candidate groups, then the selected-channel model that
production scoring evaluates, streamed over the ion rows of a fitting sweep.

**Inputs.**
- ``ions``: :data:`LADDER_ION_TABLE` rows written by ``LadderIonReducer``
  (every candidate within ±R, one row per empty in-range cell, a chance
  count on every cell), as Parquet files or directories, in any partition.
  Every file must carry the complete stamp ``ladder_ion_rows`` writes,
  agreeing with the settings (R, W, the supply covariate), unless the fit
  is told its rows are ``unverified`` (recorded). An explicit file is
  always read; a directory gives every file below it but those of a fit's
  own working directory.
- ``pairs``: the caller's membership: ``acquisition_id``, ``query``, ``scan``,
  ``target_id`` and ``role``, ``train`` or ``null``. A pair whose ion rows are
  of another target is refused (the membership was made for another
  extraction).
- ``runs``: per acquisition, its ``group`` (the key folds are drawn from,
  e.g. a pool), its ``source`` (``Ledger.source``, which keys its offset at
  scoring) and its MS2 ``analyzer``; (source, analyzer) names one run.

**Folds.** fold = xxh64(``"<namespace>:<group>"``, seed 0) & 1. Parameters
stored under fold k score fold k and were trained on the other fold's runs
alone: every stage below runs for each training fold apart, reads only that
fold's runs, and converges on its own.

**The working set.** The rows of training and null pairs are re-partitioned
one file per run, in acquisition-id order, sorted by (query, scan, channel,
point), so every sum below is taken in one order whatever the input's files,
their order, or the runs table's order. A row given twice, a cell with both
an empty row and candidates, and out-of-domain values are refused. A point
that cells of two queries, or two cells of one query, of the same scan hold
is an anchor of none of them: those cells are left out of the calibration
(§3.2: anchors are points, not candidates).

**Stage 1, calibration** (per training fold, in a layout of that fold's own
modes; each run's μ solved over its own). Each training cell with n ≥ 1
candidates is a group with likelihood, relative to all background,
(1 − λ_c) + (λ_c/n) Σ_j A_j / B_j, where A_j is the Gaussian of x_j − μ_run
with width σ_b(I_j) normalized on the candidate window ±R, times f_R(r_j),
and B_j = f_N(r_j)/(2R). ECM: λ_c (Beta(2, 2) prior), then each run's μ_run
(a bounded scalar solve of the exact truncated likelihood on ±(R − W)), then
each intensity bin's σ_b (a bin without weight the fit's pooled σ; one at a
bound of [0.25, 15] ppm said, F28), then f_R (Dirichlet(2) prior); f_N is
the null cells' candidates'. The objective, priors included, cannot fall (an error
under ``strict``, otherwise a warning). A run whose posterior anchor mass
Σw at the end is below ``min_anchors`` is weak: no offset, scored with
μ_run = 0, and selected at μ_run = 0 below; its fold is then calibrated
again from the start with its weak runs held at μ_run = 0, since a freely
centred weak run tells the widths nothing. A strong run at |μ_run| = R − W
is an error.

**Stage 2, selection and chance** (per training fold). With the offsets
frozen, every cell selects its nearest candidate after the offset and tests
|e| ≤ W, as production scoring does, once. Null cells with exposure (n > 0,
F29) give κ (Σ q = hits, per class with at least ``min_kappa_cells`` cells,
+0.5, else one κ; each
cell's chance rate production's, from the hits among the shadow positions
its scan acquired, ``shadow_exposed_hits`` of ``shadow_exposed``: D26) and
f_N (their hits' percentiles). The chance model a fit uses is resolved
before its EM: its own with ``min_null_cells`` null cells; else the
reference mode's (same training fold); else its own if it has any null hit;
else none, and the fit is not made.

**Stage 3, the selected-channel model** (per (mode, training fold), each
converging on its own). On a hit, r = π A_W f_R / (π A_W f_R + (1 − π) q
B_W f_N), on a miss r = 0; σ_b by the truncated MLE on ±W, f_R with a
Dirichlet(2) prior, π by the prototype's hierarchy on per class × supply
counts (``fit_pilot._fit_pi``'s arithmetic, with unsupported effects
pooled and the supply effects centred), taken at every step as the
prototype takes it (F27): a fit ends at the hierarchy's fixed point, which
maximizes no objective. The penalized objective is traced, not required to
rise; ``pi_estimator`` and ``pi_fixed_point_gap`` say what π is. A fit
converges when its parameters (logits absolutely near 0) and objective
stop moving.

**Plan.** A (mode, scoring fold) is scored by its own fit if it had
``min_train_pairs`` training pairs (and at least one) and a chance model; else by the
reference mode's of the same fold (an entry of its own, noted); else it is
skipped. A scoring fold nothing can score is refused. ``meta["plan"]``
says which, for every (mode, scoring fold).

**Held-out offsets.** Each run's μ_run for scoring is solved over its own
training cells with the calibration of the parameters that score its fold
(trained on the other fold) frozen, from the mode of its own raw errors, in
a layout of its own modes: nothing of another run in the call enters.
:func:`fit_offsets` runs the same solve for runs the fit never saw, and a
run keeps its identity (acquisition, source, analyzer, group) across calls.

**Streaming.** One pass writes the working set (bounded by a source batch,
the membership sliced by acquisition); the second holds one run's rows; each
calibration iteration reads its fold's run files; selection reads every run
once and keeps the training hits (misses as counts); every EM iteration
reads the hit files of the fits still iterating; a held-out offset reads its
run once.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import shutil
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from constellation.core.stats.fit_trace import FitTrace, trace_key
from constellation.massspec.search.ladder.model import (
    INT_EDGES,
    N_CLASSES,
    N_G,
    N_G_PURITY,
    N_PCT,
    N_SHIFTS,
    PCT_EDGES,
    Q_CLIP,
    LadderParameters,
    chance_rate,
    check_number,
    intensity_bins,
    percentile_bins,
)
from constellation.massspec.search.ladder.parameters import ParameterSet, check_ms1_tolerance
from constellation.massspec.search.ladder.scorer import FEATURE_SET, check_feature_set

__all__ = ["FitSettings", "LadderFit", "fold_of", "fit_ladder", "fit_offsets", "ladder_p0", "run_fold"]

_NI = INT_EDGES.size + 1
_NH = N_SHIFTS + 1
#: Chance codes: a cell's (hits h, exposed positions n), 0 ≤ h ≤ n ≤ 40, as
#: n(n + 1)/2 + h (D26; §3.9 F25): 861 codes.
_NC = _NH * (_NH + 1) // 2


def _chance_code(h: np.ndarray, n: np.ndarray) -> np.ndarray:
    return n * (n + 1) // 2 + h


def _code_rates(window_ppm: float) -> np.ndarray:
    """Production's chance rate λ of every chance code (D26)."""
    n = np.repeat(np.arange(_NH), np.arange(1, _NH + 1))
    h = np.arange(_NC) - n * (n + 1) // 2
    return chance_rate(h, float(window_ppm), n)
_SIG_BOUNDS = (0.25, 15.0)
#: The tightest convergence tolerance a fit can meet (§3.9 F27; the Claude
#: review of PR B, S5): σ's bounded solve ends within about √ε ≈ 1.5e-8 of
#: its optimum, relative, so a tolerance of 1e-8 was never met by a fit at
#: its fixed point.
MIN_TOLERANCE = 1e-7
#: How close to a bound a σ solve may end and still count as pinned there.
_SIG_PIN = 1e-4
#: Below this weight an intensity bin has no data for its σ.
_SIG_EMPTY = 1e-9
_LOG_KAPPA = (-6.0, 6.0)
_WIDTH = np.diff(PCT_EDGES)
_STAMP = b"x.massspec.ladder"
_STAMP_KEY = b"x.massspec.ladder.key"
_MU_SCALE = 1e-3  # ppm: the scale of a relative change of μ_run near 0


def fold_of(group: str, namespace: str = "pool") -> int:
    """A group's fold: the low bit of xxh64(``namespace:group``, seed 0)."""
    import xxhash

    if not isinstance(group, str) or not group:
        raise ValueError(f"a fold needs a non-empty group key, got {group!r}")
    return int(xxhash.xxh64(f"{namespace}:{group}".encode(), seed=0).intdigest() & 1)


def check_count(name: str, value, low: int = 0) -> int:
    """A whole number ≥ ``low``, exactly: an int (NumPy's too), never a bool,
    a float or a string (the Claude review of PR B, L6)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a whole number ≥ {low}, not {value!r}")
    if int(value) < low:
        raise ValueError(f"{name} must be ≥ {low}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class FitSettings:
    """The production fit's settings (module docstring)."""

    window_ppm: float = 20.0
    raw_ppm: float = 30.0
    supply: str = "scan"
    namespace: str = "pool"
    reference_mode: str | None = None
    min_train_pairs: int = 500
    min_null_cells: int = 50000
    min_kappa_cells: int = 2000
    min_anchors: float = 50.0
    prior_k: float = 100.0
    tolerance: float = 1e-6
    max_iter: int = 200
    strict: bool = False
    #: The MS1 tolerance (value, "ppm" or "Da") a purity g's rows were swept
    #: at, for rows with no stamp to say it (``unverified``); stamped rows
    #: say it themselves, and must agree with it when it is given (F26).
    ms1_tolerance: tuple[float, str] | None = None

    def __post_init__(self) -> None:
        # One check per kind of value, each stored in its canonical type, so
        # that settings equal in value give one key (the Claude review of
        # PR B, L6: True was read as 1 ppm, NaN counts skipped every fit, and
        # 20 and 20.0 gave two keys for bit-identical parameters).
        set_ = object.__setattr__
        for name in ("window_ppm", "raw_ppm", "min_anchors", "tolerance"):
            set_(self, name, check_number(name, getattr(self, name), positive=True))
        set_(self, "prior_k", check_number("prior_k", self.prior_k))
        if self.prior_k < 0:
            raise ValueError(f"prior_k must be ≥ 0, got {self.prior_k!r}")
        if self.tolerance < MIN_TOLERANCE:
            raise ValueError(f"tolerance {self.tolerance!r} is below what the M-steps solve to ({MIN_TOLERANCE}: σ's "
                             "bounded solve stops at about √ε relative), so no fit could meet it (§3.9 F27)")  # fmt: skip
        if not self.raw_ppm > self.window_ppm:
            raise ValueError("the raw tolerance R must exceed the window W (offsets live in ±(R − W))")
        for name, low in (("max_iter", 1), ("min_train_pairs", 0), ("min_null_cells", 0), ("min_kappa_cells", 0)):
            set_(self, name, check_count(name, getattr(self, name), low))
        if not isinstance(self.supply, str) or self.supply not in ("scan", "purity"):
            raise ValueError(f"supply must be 'scan' or 'purity', got {self.supply!r}")
        if not (isinstance(self.namespace, str) and self.namespace):
            raise ValueError("the fold namespace must be a non-empty string")
        if self.reference_mode is not None and not (isinstance(self.reference_mode, str) and self.reference_mode):
            raise ValueError(f"the reference mode is a mode's name or None, not {self.reference_mode!r}")
        if not isinstance(self.strict, (bool, np.bool_)):
            raise ValueError(f"strict is True or False, not {self.strict!r}")
        set_(self, "strict", bool(self.strict))
        if self.ms1_tolerance is not None:
            if self.supply != "purity":
                raise ValueError("an MS1 tolerance is a purity g's: a scan g has none")
            set_(self, "ms1_tolerance", check_ms1_tolerance(self.ms1_tolerance))

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class LadderFit:
    """What :func:`fit_ladder` gives."""

    parameters: ParameterSet
    trace: pa.Table
    skipped: tuple[tuple[str, int, str], ...] = ()
    weak_runs: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _acc(shape: tuple[int, ...], idx: tuple, weights=None) -> np.ndarray:
    """Σ weights (or counts) into an array of ``shape`` at ``idx``, in the
    order of the rows (``np.bincount``: deterministic for a given order)."""
    size = int(np.prod(shape))
    if len(idx[0]) == 0:
        return np.zeros(shape)
    flat = np.ravel_multi_index(tuple(np.asarray(i, np.int64) for i in idx), shape)
    return np.bincount(flat, weights, size).astype(np.float64).reshape(shape)


class _Problems:
    """Warnings a fit collects, raised at once under ``strict``."""

    def __init__(self, strict: bool):
        self.strict = strict
        self.messages: list[str] = []

    def __call__(self, msg: str) -> None:
        if self.strict:
            raise RuntimeError(msg)
        self.messages.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)

    def note(self, msg: str) -> None:
        """A warning ``strict`` does not raise: what the data say of a fit
        that did what it should (a σ at a bound is its bin's MLE, §3.9 F28),
        not a fit that failed."""
        self.messages.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


# ── inputs ─────────────────────────────────────────────────────────────

_IN_COLS = ["acquisition_id", "query", "target_id", "scan", "mode", "channel", "ion_class", "g_bin", "point_index",
            "error_raw", "intensity", "percentile", "shadow_exposed", "shadow_exposed_hits"]  # fmt: skip
#: Columns every row must have (an empty cell has no point, error, intensity or percentile).
_NOT_NULL = ("acquisition_id", "query", "target_id", "scan", "mode", "channel", "ion_class", "g_bin")
_INTEGER = ("acquisition_id", "query", "target_id", "scan", "channel", "ion_class", "g_bin", "point_index",
            "shadow_exposed", "shadow_exposed_hits")  # fmt: skip
#: Each row's regime (LADDER_ION_TABLE v4, D42): a fit's rows are unscored
#: (no parameters), of the feature set it models, and of their stamp's fold.
_REGIME_COLS = ["parameters", "feature_version", "fold"]


def _check_regime(src: Path, t: pa.Table, stamped) -> None:
    """A batch's rows are what their stamp says (the Claude review of PR B,
    H1 and M2): of the stamp's acquisition, unscored, of the feature set the
    fit models, and of the stamp's fold; the columns D42 added to tell rows
    apart are read, not ignored."""
    acq = t.column("acquisition_id")
    if stamped is not None and not pc.all(pc.equal(acq, stamped.acquisition_id)).as_py():
        other = sorted(set(pc.unique(acq).to_pylist()) - {stamped.acquisition_id})
        raise ValueError(f"{src}: rows of acquisitions {other}, but its stamp is of acquisition "
                         f"{stamped.acquisition_id}")  # fmt: skip
    if "parameters" in t.column_names and t.column("parameters").null_count != t.num_rows:
        raise ValueError(f"{src}: rows a scorer wrote (a parameters key): a fit reads unscored ion rows")
    if "feature_version" in t.column_names:
        v = t.column("feature_version")
        if v.null_count or not pc.all(pc.equal(v, FEATURE_SET["version"])).as_py():
            raise ValueError(f"{src}: rows of feature versions {sorted(map(str, pc.unique(v).to_pylist()))}; the "
                             f"fit models version {FEATURE_SET['version']}")  # fmt: skip
    if "fold" in t.column_names and stamped is not None:
        f = t.column("fold")
        if f.null_count or not pc.all(pc.equal(f, stamped.fold)).as_py():
            raise ValueError(f"{src}: rows whose fold is not their stamp's ({stamped.fold})")


#: The marker a fit's working directory carries: discovery never reads below it.
_MARKER = ".constellation-ladder-work"


def _generated(path: Path, stop: Path | None = None) -> bool:
    """Whether ``path`` lies in a fit's working directory (one holding
    :data:`_MARKER`), looking no higher than ``stop``."""
    for d in path.parents:
        if (d / _MARKER).exists():
            return True
        if stop is not None and d == stop:
            break
    return False


def _sources(ions) -> list[Path]:
    """The input files. An explicit file is always read (one inside a fit's
    working directory is refused); a directory gives every Parquet file below
    it but those in a fit's working directory, and must give one."""
    paths = [ions] if isinstance(ions, (str, Path)) else list(ions)
    out = []
    for p in map(Path, paths):
        p = p.resolve()
        if p.is_dir():
            if (p / _MARKER).exists() or _generated(p):
                raise ValueError(f"{p} is a fit's working directory, not ion rows")
            found = [f for f in sorted(p.rglob("*.parquet")) if not _generated(f, stop=p)]
            if not found:
                raise ValueError(f"no ion rows in {p}")
            out += found
        elif p.is_file():
            if _generated(p):
                raise ValueError(f"{p} is a fit's working file, not ion rows")
            out.append(p)
        else:
            raise ValueError(f"no such ion rows: {p}")
    return out


_STAMP_FIELDS = (("raw_ppm", ()), ("window_ppm", ("context",)), ("g", ("context",)))


@dataclass(frozen=True)
class _Stamped:
    """What a file's stamp says of the rows in it: the run they were swept
    from (``Ledger.source``), its MS2 analyzer, the acquisition they were
    written under, and the fold of the context that wrote them."""

    run: str
    analyzer: str
    acquisition_id: int
    fold: int


def _stamps(sources: list[Path], s: FitSettings, unverified: bool) -> tuple[list[str], int, set, dict, list[str], int]:
    """The ladder stamps of the inputs (their keys), each complete and
    checked against the settings and the feature set the fit models (D26's
    chance rate is version 2's: rows of another version mean another
    quantity under the same column names); the count of unstamped files,
    which only ``unverified`` admits; the MS1 tolerances the stamps record
    (:func:`_ms1_tolerance`); and per stamped file the run it names
    (:class:`_Stamped`), which the runs table must agree with
    (:func:`_check_runs`). Rows a scorer wrote (a stamp of a context with
    parameters) are not a fit's: they hold the selected candidate of each
    cell, not every candidate within ±R (the Claude review of PR B, M2).
    Then the experimental paths the rows' sweeps took (PR A's mark, D51 and
    D52, ``sweep.queries.EXPERIMENTAL_KEY``), stamped or not: a fit of
    labelled rows is experimental too (D54). Each file's mark is checked
    (D57), a stamped file's read from its ladder stamp's sweep record too
    and refused where the two disagree (D58), and the union is sorted, so
    that the order the files are named in does not change the key (D56).
    Last, how many files have no ``feature_version`` column (only
    ``unverified`` rows can lack it): a fit of them records no feature
    version (D59)."""
    from constellation.massspec.sweep.queries import (
        EXPERIMENTAL_KEY,
        canonical_experimental,
        experimental_paths_of,
    )

    keys: set[str] = set()
    marks: list[list[str]] = []
    tolerances: set = set()
    identities: dict[Path, _Stamped] = {}
    unstamped = 0
    versionless = 0
    for src in sources:
        schema = pq.read_schema(src)
        raw_mark = (schema.metadata or {}).get(EXPERIMENTAL_KEY)
        mark = experimental_paths_of(raw_mark, str(src))
        marks.append(mark)
        if "feature_version" not in schema.names:
            versionless += 1
        missing = set(_IN_COLS) - set(schema.names)
        if missing:
            hint = (" (LADDER_ION_TABLE v1 rows have no mode: extract them again)" if "mode" in missing else
                    " (LADDER_ION_TABLE rows before v3 have no shadow exposure, which production's chance rate is "
                    "over (D26): extract them again)" if missing & {"shadow_exposed", "shadow_exposed_hits"} else "")  # fmt: skip
            raise ValueError(f"{src}: ion rows without {sorted(missing)}{hint}")
        for name in _INTEGER:
            if not pa.types.is_integer(schema.field(name).type):
                raise ValueError(f"{src}: {name} is {schema.field(name).type}, not an integer")
        if not (pa.types.is_string(schema.field("mode").type) or pa.types.is_large_string(schema.field("mode").type)):
            raise ValueError(f"{src}: mode is {schema.field('mode').type}, not a string")
        raw = (schema.metadata or {}).get(_STAMP)
        if "shadow_exposable" in schema.names and not pa.types.is_integer(schema.field("shadow_exposable").type):
            raise ValueError(f"{src}: shadow_exposable is {schema.field('shadow_exposable').type}, not an integer")
        if raw is None:
            if not unverified:
                raise ValueError(f"{src} has no ladder stamp: ion rows of ladder_ion_rows carry one (pass "
                                 "unverified=True to fit rows of another origin, recorded as such)")  # fmt: skip
            unstamped += 1
            continue
        rec = json.loads(raw)
        if not isinstance(rec, dict):
            raise ValueError(f"{src}: its ladder stamp is not a record: extract the rows again")
        # The mark the ladder stamp's sweep record holds (the stamps the
        # sweep put on the output, ``_sweep_record``): the same paths as the
        # file's own mark, or the rows are not what their stamp says (D58).
        sweep_rec = rec.get("sweep")
        stamps = sweep_rec.get("stamps") if isinstance(sweep_rec, dict) else None
        stamped_mark = experimental_paths_of(
            stamps.get(EXPERIMENTAL_KEY.decode()) if isinstance(stamps, dict) else None, f"{src} (its ladder stamp)")
        if sorted(stamped_mark) != sorted(mark):
            raise ValueError(f"{src}: its experimental mark {mark} is not its ladder stamp's {stamped_mark}: "
                             "extract the rows again")  # fmt: skip
        got = {}
        for name, path in _STAMP_FIELDS:
            d = rec
            for k in path:
                d = d.get(k) if isinstance(d, dict) else None
            got[name] = d.get(name) if isinstance(d, dict) else None
        absent = [n for n, v in got.items() if v is None]
        if absent or _STAMP_KEY not in (schema.metadata or {}):
            raise ValueError(f"{src}: its ladder stamp lacks {absent or ['its key']}: extract the rows again")
        for name, want in (("raw_ppm", s.raw_ppm), ("window_ppm", s.window_ppm), ("g", s.supply)):
            v = got[name]
            same = v == want if isinstance(want, str) else math.isclose(float(v), float(want))
            if not same:
                label = "supply" if name == "g" else name
                raise ValueError(f"{src} was extracted with {label} = {v!r}; the fit asks {want!r}")
        raw_fs = schema.metadata.get(b"x.massspec.feature_set")
        fs = json.loads(raw_fs) if raw_fs is not None else rec.get("feature_set")
        if fs != FEATURE_SET:
            raise ValueError(f"{src} holds ion rows of feature set {fs!r}; the fit models {FEATURE_SET!r} (its chance "
                             "rate is over the positions each scan acquired, D26): extract the rows again")  # fmt: skip
        context = rec.get("context") if isinstance(rec.get("context"), dict) else {}
        if context.get("parameters") is not None:
            raise ValueError(f"{src} holds rows a scorer wrote (parameters {context['parameters']!r}): a fit reads "
                             "the unscored rows of ladder_ion_rows, every candidate within ±R")  # fmt: skip
        if "ladder_ions" not in (rec.get("outputs") or {}):
            raise ValueError(f"{src}: its stamp is not of ladder_ion_rows (outputs {rec.get('outputs')!r})")
        run, analyzer, acq, fold = rec.get("run"), rec.get("analyzer"), rec.get("acquisition_id"), context.get("fold")
        if not (isinstance(run, str) and run and isinstance(analyzer, str) and analyzer
                and isinstance(acq, int) and not isinstance(acq, bool) and isinstance(fold, int)):  # fmt: skip
            raise ValueError(f"{src}: its ladder stamp does not name its run, analyzer, acquisition and fold "
                             f"({run!r}, {analyzer!r}, {acq!r}, {fold!r}): extract the rows again")  # fmt: skip
        identities[src] = _Stamped(run=run, analyzer=analyzer, acquisition_id=acq, fold=fold)
        keys.add(schema.metadata[_STAMP_KEY].decode())
        tol = rec.get("ms1_tolerance")
        tolerances.add(None if tol is None else tuple(tol))
    return sorted(keys), unstamped, tolerances, identities, canonical_experimental(*marks), versionless


def _warn_experimental(paths: list[str]) -> None:
    """The experimental warning for a fit of labelled rows (D54), as a sweep
    gives it (``sweep.queries.warn_experimental``)."""
    if paths:
        from constellation.massspec.sweep.queries import warn_experimental

        warn_experimental(paths, stacklevel=4)


def _mark(table: pa.Table, paths: list[str]) -> pa.Table:
    """``table`` with the experimental mark in its metadata (D54)."""
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

    return table.replace_schema_metadata({**(table.schema.metadata or {}),
                                          EXPERIMENTAL_KEY: json.dumps(list(paths)).encode()})  # fmt: skip


def _ms1_tolerance(s: FitSettings, tolerances: set, unstamped: int = 0) -> tuple[float, str] | None:
    """The MS1 tolerance a purity fit's rows were swept at, which its
    parameters record and a scoring sweep must use (D44; F26): the one every
    stamp records, or ``s.ms1_tolerance`` for rows with no stamp. Stamps of
    two tolerances, a purity stamp with none, a setting the stamps
    contradict, and rows that say nothing with no setting are refused, not
    read as the default. A scan g has none."""
    if s.supply != "purity":
        return None
    if None in tolerances:
        raise ValueError("purity ion rows whose stamp records no MS1 tolerance: extract them again")
    if len(tolerances) > 1:
        raise ValueError(f"ion rows swept at MS1 tolerances {sorted(tolerances)}: one fit is of one tolerance")
    if unstamped and s.ms1_tolerance is None:
        # Rows that say nothing are not of the stamped files' tolerance by
        # being beside them (the Claude review of PR B, L4).
        raise ValueError("a purity fit of unstamped rows needs the MS1 tolerance they were swept at "
                         "(FitSettings.ms1_tolerance), even beside stamped rows")  # fmt: skip
    stamped = check_ms1_tolerance(next(iter(tolerances))) if tolerances else None
    if stamped is not None and s.ms1_tolerance is not None and stamped != s.ms1_tolerance:
        raise ValueError(f"the ion rows were swept at MS1 {stamped}; the settings say {s.ms1_tolerance}")
    tol = stamped if stamped is not None else s.ms1_tolerance
    if tol is None:
        raise ValueError("a purity fit of unstamped rows needs the MS1 tolerance they were swept at "
                         "(FitSettings.ms1_tolerance)")  # fmt: skip
    return tol


def _membership(pairs: pa.Table) -> pa.Table:
    """The pairs as (acquisition_id, query, scan, target_id, role code: 0
    train, 1 null), one row per pair; a pair named twice with one role and
    one target is one row, else an error. ``target_id`` binds a pair to the
    target its query was compiled from: the fit refuses ion rows of another."""
    need = {"acquisition_id", "query", "scan", "target_id", "role"}
    if need - set(pairs.column_names):
        raise ValueError(f"the pairs table needs {sorted(need)}; missing {sorted(need - set(pairs.column_names))}")
    if pairs.num_rows == 0:
        raise ValueError("the pairs table is empty: a fit reads the rows of its training and null pairs")
    for name in need:
        if pairs.column(name).null_count:
            raise ValueError(f"the pairs table's {name} has nulls")
    for name in ("acquisition_id", "query", "scan", "target_id"):
        if not pa.types.is_integer(pairs.column(name).type):
            raise ValueError(f"the pairs table's {name} is {pairs.column(name).type}, not an integer")
    role = pairs.column("role")
    bad = set(pc.unique(role).to_pylist()) - {"train", "null"}
    if bad:
        raise ValueError(f"a pair's role is 'train' or 'null', not {sorted(map(str, bad))}")
    t = pa.table({
        "acquisition_id": pc.cast(pairs.column("acquisition_id"), pa.int64()),
        "query": pc.cast(pairs.column("query"), pa.int64()),
        "scan": pc.cast(pairs.column("scan"), pa.int64()),
        "_target": pc.cast(pairs.column("target_id"), pa.int64()),
        "_role": pc.cast(pc.equal(role, "null"), pa.int8()),
    })  # fmt: skip
    g = t.group_by(["acquisition_id", "query", "scan"]).aggregate(
        [("_role", "min"), ("_role", "max"), ("_target", "min"), ("_target", "max")])
    conflict = pc.not_equal(g.column("_role_min"), g.column("_role_max"))
    if pc.any(conflict).as_py():
        k = g.filter(conflict).slice(0, 1).to_pylist()[0]
        raise ValueError(f"pair {(k['acquisition_id'], k['query'], k['scan'])} is both a training and a null pair")
    conflict = pc.not_equal(g.column("_target_min"), g.column("_target_max"))
    if pc.any(conflict).as_py():
        k = g.filter(conflict).slice(0, 1).to_pylist()[0]
        raise ValueError(f"pair {(k['acquisition_id'], k['query'], k['scan'])} names two targets")
    out = pa.table({"acquisition_id": g.column("acquisition_id"), "query": g.column("query"),
                    "scan": g.column("scan"), "_target": g.column("_target_min"), "_role": g.column("_role_min")})  # fmt: skip
    return out.sort_by([("acquisition_id", "ascending"), ("query", "ascending"), ("scan", "ascending")])


def _membership_digest(member: pa.Table) -> str:
    """BLAKE2b of the deduplicated, sorted membership."""
    d = hashlib.blake2b(digest_size=16)
    for name in ("acquisition_id", "query", "scan", "_target", "_role"):
        d.update(member.column(name).to_numpy().tobytes())
    return d.hexdigest()


@dataclass
class _Runs:
    acq: np.ndarray  # sorted
    group: list[str]
    fold: np.ndarray
    source: list[str]
    analyzer: list[str]

    def index(self, acq: np.ndarray) -> np.ndarray:
        at = np.searchsorted(self.acq, acq)
        ok = (at < self.acq.size) & (self.acq[np.minimum(at, self.acq.size - 1)] == acq)
        if not ok.all():
            raise ValueError(f"ion rows of acquisitions the runs table does not name: {sorted(set(acq[~ok].tolist()))}")
        return at


def _runs(runs: pa.Table, s: FitSettings) -> _Runs:
    need = ("acquisition_id", "group", "source", "analyzer")
    missing = set(need) - set(runs.column_names)
    if missing:
        raise ValueError(f"the runs table needs {list(need)}; missing {sorted(missing)}")
    for name in need:
        if runs.column(name).null_count:
            raise ValueError(f"the runs table's {name} has nulls: every run needs one")
    if not pa.types.is_integer(runs.column("acquisition_id").type):
        # 0.7 had been read as run 0 and "1" as 1, where the pairs table
        # refused +0.5 (the Claude review of PR B, L7): one id, one check.
        raise ValueError(f"the runs table's acquisition_id is {runs.column('acquisition_id').type}, not an integer")
    acq = runs.column("acquisition_id").to_numpy().astype(np.int64)
    if np.unique(acq).size != acq.size:
        raise ValueError("the runs table names an acquisition twice")
    order = np.argsort(acq, kind="stable")
    cols = {n: [runs.column(n)[int(i)].as_py() for i in order] for n in ("group", "source", "analyzer")}
    for n in ("source", "analyzer"):
        if any(not isinstance(v, str) or not v for v in cols[n]):
            raise ValueError(f"the runs table's {n} must be non-empty strings")
    keys = list(zip(cols["source"], cols["analyzer"], strict=True))
    if len(set(keys)) != len(keys):
        dup = next(k for k in keys if keys.count(k) > 1)
        raise ValueError(f"two acquisitions are the same run {dup}: their offsets would collide")
    fold = np.array([fold_of(g, s.namespace) for g in cols["group"]], np.int64)
    return _Runs(acq=acq[order], group=list(cols["group"]), fold=fold, source=cols["source"],
                 analyzer=cols["analyzer"])  # fmt: skip


def _check_runs(rs: _Runs, identities: dict) -> dict[int, bool]:
    """The runs table against what the ion rows' stamps say (the Claude
    review of PR B, H1: the table's ``source`` and ``analyzer`` key every
    offset and fold a scorer looks up by the run's identity, and a typed
    name that was not the run's lost its offset and admitted a fold trained
    on it). An acquisition's stamped rows are of one run, which is the
    table's (source, analyzer) for that acquisition; one run is never two
    acquisitions. Returns, per acquisition of the table, whether its
    identity was checked (False: no stamped rows name it, ``unverified``)."""
    by_acq: dict[int, set] = {}
    for st in identities.values():
        by_acq.setdefault(int(st.acquisition_id), set()).add((st.run, st.analyzer))
    for acq, named in sorted(by_acq.items()):
        if len(named) > 1:
            raise ValueError(f"acquisition {acq} holds rows of {len(named)} runs {sorted(named)}: each run is an "
                             "acquisition of its own (give ladder_ion_rows each run's acquisition_id)")  # fmt: skip
    by_run: dict[tuple, list] = {}
    for acq, named in by_acq.items():
        by_run.setdefault(next(iter(named)), []).append(acq)
    for run, acqs in sorted(by_run.items()):
        if len(acqs) > 1:
            raise ValueError(f"run {run} is acquisitions {sorted(acqs)}: one run is one acquisition, never in "
                             "two folds")  # fmt: skip
    checked = {}
    for r in range(rs.acq.size):
        acq = int(rs.acq[r])
        named = by_acq.get(acq)
        if named is not None:
            run, analyzer = next(iter(named))
            if (rs.source[r], rs.analyzer[r]) != (run, analyzer):
                raise ValueError(f"the runs table names acquisition {acq} ({rs.source[r]!r}, {rs.analyzer[r]!r}), "
                                 f"but its ion rows were swept from run ({run!r}, {analyzer!r}): a run's source is "
                                 "its identity (sweep.engine.run_identity), which offsets and folds are keyed by")  # fmt: skip
        checked[acq] = named is not None
    return checked


# ── the working set ────────────────────────────────────────────────────


@dataclass
class _Data:
    parts: list[Path | None]  # per run (canonical index), None for a run with no rows
    modes: list[str]
    n_pairs: np.ndarray  # training pairs per fit
    n_null_cells: np.ndarray  # null cells per fit
    null_pct: np.ndarray  # [fit, N_PCT] null cells' candidates
    anchors: np.ndarray  # per run: distinct, unshared training candidates
    train_fits: np.ndarray  # [run, fit]: the run has training rows of the fit

    @property
    def n_fit(self) -> int:
        return 2 * len(self.modes)


class _MemberIndex:
    """The membership split once by acquisition (it is sorted by it): the
    pairs of a batch's acquisitions are sliced, not filtered from all."""

    def __init__(self, member: pa.Table):
        self.member = member
        acq = member.column("acquisition_id").to_numpy()
        self.keys, self.start = np.unique(acq, return_index=True)
        self.stop = np.r_[self.start[1:], acq.size]

    def of(self, acq: np.ndarray) -> pa.Table | None:
        at = np.searchsorted(self.keys, acq)
        ok = (at < self.keys.size) & (self.keys[np.minimum(at, max(self.keys.size - 1, 0))] == acq)
        parts = [self.member.slice(int(self.start[i]), int(self.stop[i] - self.start[i])) for i in at[ok]]
        return pa.concat_tables(parts) if parts else None


def _project(sources, member: pa.Table, runs: _Runs, s: FitSettings, work: Path, n_g: int,
             identities: dict | None = None) -> _Data:
    """Write the working set (module docstring): pass 1 splits the training
    and null rows by run, pass 2 makes each run's file in canonical order.
    Memory: a source batch in pass 1; one run's rows in pass 2 (§3.9 F17)."""
    stage = work / "stage"
    n_run = runs.acq.size
    names: set = set()
    keys = ["acquisition_id", "query", "scan"]
    index = _MemberIndex(member)
    identities = identities or {}
    for i, src in enumerate(sources):
        stamped = identities.get(src)
        names_ = pq.read_schema(src).names
        regime = [c for c in _REGIME_COLS if c in names_]
        extra = ["shadow_exposable"] if "shadow_exposable" in names_ else []  # D61; unverified rows may lack it
        for j, batch in enumerate(pq.ParquetFile(src).iter_batches(batch_size=1 << 20,
                                                                   columns=_IN_COLS + extra + regime)):  # fmt: skip
            t = pa.Table.from_batches([batch])
            if t.num_rows == 0:
                continue
            _check_regime(src, t, stamped)
            t = t.drop_columns(regime)
            # The join keys, before the join: an inner join drops a row whose
            # key is null, so the check after it never saw one (Codex's
            # review of PR B after the PR A merge, M2).
            for k in keys:
                if t.column(k).null_count:
                    raise ValueError(f"{src}: an ion row has no {k}: a row is read by its pair's "
                                     "(acquisition_id, query, scan)")  # fmt: skip
            for k in keys + ["target_id"]:
                t = t.set_column(t.schema.get_field_index(k), k, pc.cast(t.column(k), pa.int64()))
            m = index.of(pc.unique(t.column(keys[0])).to_numpy())
            if m is None:
                continue
            t = t.join(m, keys=keys, join_type="inner")
            if t.num_rows == 0:
                continue
            for name in _NOT_NULL:
                if t.column(name).null_count:
                    raise ValueError(f"{src}: a row of a training or null pair has no {name}")
            if pc.any(pc.equal(t.column("mode"), "")).as_py():
                raise ValueError(f"{src}: a row's mode is empty: the fit is keyed by mode")
            wrong = pc.not_equal(t.column("target_id"), t.column("_target"))
            if pc.any(wrong).as_py():
                k = t.filter(wrong).slice(0, 1).to_pylist()[0]
                raise ValueError(f"pair {(k['acquisition_id'], k['query'], k['scan'])} names target {k['_target']}, "
                                 f"but its ion rows are of target {k['target_id']}: the membership was made for "
                                 "another extraction")  # fmt: skip
            t = t.drop_columns(["_target", "target_id"])
            run = runs.index(t.column("acquisition_id").to_numpy())
            names |= set(pc.unique(t.column("mode")).to_pylist())
            order = np.argsort(run, kind="stable")
            run = run[order]
            t = t.take(pa.array(order))
            cuts = np.r_[0, np.flatnonzero(np.diff(run)) + 1, run.size]
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                d = stage / f"{int(run[a]):06d}"
                d.mkdir(parents=True, exist_ok=True)
                pq.write_table(t.slice(int(a), int(b - a)), d / f"{i:05d}-{j:05d}.parquet")
    if not names:
        raise ValueError("none of the ion rows belong to a training or null pair")
    modes = sorted(names)
    mode_names = pa.array(modes, pa.string())
    n_fit = 2 * len(modes)
    data = _Data(parts=[None] * n_run, modes=modes, n_pairs=np.zeros(n_fit, np.int64),
                 n_null_cells=np.zeros(n_fit, np.int64), null_pct=np.zeros((n_fit, N_PCT)),
                 anchors=np.zeros(n_run, np.int64), train_fits=np.zeros((n_run, n_fit), bool))  # fmt: skip
    (work / "working").mkdir(parents=True, exist_ok=True)
    R = float(s.raw_ppm)
    cell_base = 0
    for r in range(n_run):
        d = stage / f"{r:06d}"
        if not d.exists():
            continue
        acq = int(runs.acq[r])
        # One run's rows as NumPy columns; the Arrow pieces are dropped as
        # they are read.
        cols: dict[str, list] = {k: [] for k in ("query", "scan", "channel", "point_index", "has", "_role",
                                                 "ion_class", "g_bin", "shadow_exposed", "shadow_exposed_hits",
                                                 "shadow_exposable", "mode", "error_raw",
                                                 "intensity", "percentile")}  # fmt: skip
        for path in sorted(d.glob("*.parquet")):
            t = pq.read_table(path)
            if t.column("shadow_exposed").null_count or t.column("shadow_exposed_hits").null_count:
                raise ValueError("a cell has no shadow exposure: fit from a sweep with MS2 shadows on every cell "
                                 "(cells='eligible')")  # fmt: skip
            # What each cell could expose (D61); -1 where the rows do not
            # say (rows before LADDER_ION_TABLE v5, counted apart: the
            # column is the diagnostic's alone).
            ex = t.column("shadow_exposable") if "shadow_exposable" in t.column_names else None
            if ex is not None and ex.null_count:
                raise ValueError("a cell with shadow exposure has no shadow_exposable")
            cols["shadow_exposable"].append(np.full(t.num_rows, -1, np.int64) if ex is None
                                            else ex.to_numpy().astype(np.int64))  # fmt: skip
            # A row is a candidate (a point, and its error, intensity and
            # percentile, finite: checked below) or an empty cell (none of
            # them: null, or NaN, which measures nothing). Measurements
            # without a point had been read as a miss (Codex's review of
            # PR B after the PR A merge, M3).
            has_ = ~t.column("point_index").is_null().to_numpy(zero_copy_only=False)
            for k in ("error_raw", "intensity", "percentile"):
                v = t.column(k).to_numpy(zero_copy_only=False).astype(np.float64)
                if (~has_ & ~np.isnan(v)).any():
                    raise ValueError(f"acquisition {acq}: a row has a {k} but no point index: a row is a whole "
                                     "candidate or an empty cell")  # fmt: skip
            cols["has"].append(has_)
            cols["point_index"].append(pc.fill_null(t.column("point_index"), -1).to_numpy().astype(np.int64))
            cols["mode"].append(pc.index_in(t.column("mode"), value_set=mode_names).to_numpy().astype(np.int64))
            for k in ("query", "scan", "channel", "_role", "ion_class", "g_bin", "shadow_exposed",
                      "shadow_exposed_hits"):
                cols[k].append(t.column(k).to_numpy().astype(np.int64))
            for k in ("error_raw", "intensity", "percentile"):
                cols[k].append(t.column(k).to_numpy(zero_copy_only=False).astype(np.float64))
            del t
        shutil.rmtree(d)
        col = {k: np.concatenate(v) for k, v in cols.items()}
        del cols
        q, sc, ch, pt, has = col["query"], col["scan"], col["channel"], col["point_index"], col["has"]
        if (pt[has] < 0).any():
            raise ValueError(f"acquisition {acq}: a negative point index")
        order = np.lexsort((pt, ch, sc, q))
        for k in list(col):  # one column at a time: never two copies of the run
            col[k] = col[k][order]
        del order
        q, sc, ch, pt, has = col["query"], col["scan"], col["channel"], col["point_index"], col["has"]
        same_cell = np.r_[False, (q[1:] == q[:-1]) & (sc[1:] == sc[:-1]) & (ch[1:] == ch[:-1])]
        if (same_cell[1:] & (pt[1:] == pt[:-1])).any():
            k = int(np.flatnonzero(same_cell[1:] & (pt[1:] == pt[:-1]))[0]) + 1
            raise ValueError(f"the ion row (acquisition {acq}, query {q[k]}, scan {sc[k]}, channel {ch[k]}, point "
                             f"{pt[k] if has[k] else None}) is given twice: the same rows are in two inputs")  # fmt: skip
        cell = np.cumsum(~same_cell) - 1
        n_rows = np.bincount(cell)
        if (n_rows[cell[~has]] > 1).any():
            raise ValueError(f"acquisition {acq}: a cell has both an empty row and candidates")
        role = col["_role"].astype(np.int8)
        cls, gb, mode = col["ion_class"], col["g_bin"], col["mode"]
        h, n = col["shadow_exposed_hits"], col["shadow_exposed"]
        for name, v, hi in (("ion_class", cls, N_CLASSES), ("g_bin", gb, n_g), ("shadow_exposed", n, _NH)):
            if ((v < 0) | (v >= hi)).any():
                raise ValueError(f"acquisition {acq}: {name} outside [0, {hi})"
                                 + (" (a purity g_bin under supply 'scan'?)" if name == "g_bin" else ""))  # fmt: skip
        if ((h < 0) | (h > n)).any():
            raise ValueError(f"acquisition {acq}: shadow_exposed_hits outside [0, shadow_exposed]")
        nx = col["shadow_exposable"]
        known = nx >= 0
        if (known & ((nx < n) | (nx > N_SHIFTS))).any():
            raise ValueError(f"acquisition {acq}: shadow_exposable outside [shadow_exposed, {N_SHIFTS}]")
        for name, v in (("class", cls), ("supply bin", gb), ("shadow exposure", n), ("shadow hits", h),
                        ("exposable positions", nx), ("mode", mode)):  # fmt: skip
            if (same_cell[1:] & (v[1:] != v[:-1])).any():
                raise ValueError(f"acquisition {acq}: the rows of one cell disagree on its {name}")
        x, inten, pct = col["error_raw"], col["intensity"], col["percentile"]
        with np.errstate(invalid="ignore"):
            bad = has & ~(np.isfinite(x) & (np.abs(x) <= R * (1 + 1e-9)) & np.isfinite(inten) & (inten > 0)
                          & np.isfinite(pct) & (pct >= 0) & (pct <= 1))  # fmt: skip
        if bad.any():
            raise ValueError(f"acquisition {acq}: a candidate with a non-finite or out-of-range error (|x| > R = {R}), "
                             "intensity or percentile")  # fmt: skip
        pair_first = np.r_[True, (q[1:] != q[:-1]) | (sc[1:] != sc[:-1])]
        # One pair is one scan of one query: one mode and one supply bin
        # across its cells (Codex's review of PR B after the PR A merge, a
        # boundary note). A pair split across modes had its training pair
        # counted for the first mode only.
        for name, v in (("mode", mode), ("supply bin", gb)):
            if (~pair_first[1:] & (v[1:] != v[:-1])).any():
                raise ValueError(f"acquisition {acq}: the cells of one (query, scan) pair disagree on its {name}")
        f = mode * 2 + int(runs.fold[r])
        first = ~same_cell
        tp = pair_first & (role == 0)
        data.n_pairs += np.bincount(f[tp], minlength=n_fit)
        data.n_null_cells += np.bincount(f[first & (role == 1)], minlength=n_fit)
        pb = np.where(has, percentile_bins(np.where(has, pct, 0.5)), 0)
        ib = np.where(has, intensity_bins(np.where(has, inten, 1.0)), 0)
        nc = has & (role == 1)
        data.null_pct += _acc((n_fit, N_PCT), (f[nc], pb[nc]))
        data.train_fits[r] = np.bincount(f[role == 0], minlength=n_fit) > 0
        # Anchors are points: a training candidate whose (scan, point) another
        # training cell of this run also holds is shared, its cells left out.
        shared = np.zeros(cell.size, bool)
        tc = np.flatnonzero(has & (role == 0))
        if tc.size:
            o = tc[np.lexsort((pt[tc], sc[tc]))]
            dup = (sc[o][1:] == sc[o][:-1]) & (pt[o][1:] == pt[o][:-1])
            hit = np.zeros(o.size, bool)
            hit[1:] |= dup
            hit[:-1] |= dup
            shared = np.isin(cell, np.unique(cell[o[hit]]))
        data.anchors[r] = int((has & (role == 0) & ~shared).sum())
        out = pa.table({
            "fit": pa.array(f.astype(np.int32)),
            "role": pa.array(role),
            "cell": pa.array((cell_base + cell).astype(np.int64)),
            "cls": pa.array(cls.astype(np.int16)),
            "gbin": pa.array(gb.astype(np.int8)),
            "ib": pa.array(ib.astype(np.int8)),
            "pb": pa.array(pb.astype(np.int8)),
            "x": pa.array(np.where(has, x, 0.0)),
            "h": pa.array(_chance_code(h, n).astype(np.int16)),  # the chance code
            # Positions the scan did not acquire of those the cell could
            # expose (D61); -1 where the rows do not say.
            "short": pa.array(np.where(known, nx - n, -1).astype(np.int8)),
            "has": pa.array(has),
            "shared": pa.array(shared),
        })  # fmt: skip
        del col
        cell_base += int(cell[-1]) + 1
        path = work / "working" / f"run-{r:06d}.parquet"
        pq.write_table(out, path)
        data.parts[r] = path
    return data


def _read(path: Path) -> dict[str, np.ndarray]:
    t = pq.read_table(path)
    return {name: t.column(name).to_numpy(zero_copy_only=False) for name in t.column_names}


# ── densities ──────────────────────────────────────────────────────────


def _log_trunc_norm(d, sigma, lo, hi):
    """log of a Gaussian density of ``d`` with width ``sigma``, normalized
    on the interval of d [lo, hi]."""
    z = ndtr(hi / sigma) - ndtr(lo / sigma)
    return -0.5 * (d / sigma) ** 2 - np.log(np.sqrt(2 * np.pi) * sigma) - np.log(z)


def _dirichlet_density(weights: np.ndarray) -> np.ndarray:
    """A percentile density from bin weights with a Dirichlet(2) prior."""
    w = np.asarray(weights, np.float64) + 1.0
    return w / w.sum() / _WIDTH


def _dirichlet_prior(f_real: np.ndarray) -> np.ndarray:
    """log Dirichlet(2) density (up to a constant) of the bin masses, per row."""
    return np.sum(np.log(np.atleast_2d(f_real) * _WIDTH), axis=-1)


def _qprob(rate, kappa):
    """The scorer's q, clipped as ``model.q_prob`` clips it."""
    return np.clip(1 - np.exp(-kappa * rate), *Q_CLIP)


def _offset_start(x: np.ndarray, s: FitSettings) -> float:
    """A run's starting μ_run: the mode of its training candidates' raw
    errors within ±(R − W), on a grid of at most 0.25 ppm smoothed by a 2 ppm
    Gaussian (0 for a run with none). The EM's answer is the likelihood's;
    this only puts it within reach of a narrow σ, which μ = 0 need not be."""
    half = float(s.raw_ppm) - float(s.window_ppm)
    n = max(1, math.ceil(2 * half / 0.25))
    edges = np.linspace(-half, half, n + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    x = x[np.abs(x) < half]
    if x.size == 0:
        return 0.0
    counts = np.bincount(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1), minlength=n).astype(float)
    step = edges[1] - edges[0]
    k = np.arange(-math.ceil(6.0 / step), math.ceil(6.0 / step) + 1) * step
    kernel = np.exp(-0.5 * (k / 2.0) ** 2)
    full = np.convolve(counts, kernel, mode="full")
    sm = full[(kernel.size - 1) // 2 : (kernel.size - 1) // 2 + n]
    return float(centres[int(np.argmax(sm))])


# ── stage 1: calibration ──────────────────────────────────────────────


@dataclass
class _Calibration:
    lam: np.ndarray  # [fits, classes]
    sigma: np.ndarray  # [fits, intensity bins]
    f_real: np.ndarray  # [fits, 10]
    f_null: np.ndarray  # [fits, 10]
    mu: np.ndarray  # [runs]
    weight: np.ndarray  # [runs]: Σw at the end of the free calibration (what weakness is judged on)
    weak: np.ndarray  # [runs]: judged weak, then held at μ_run = 0
    converged: dict = field(default_factory=dict)
    sigma_notes: dict = field(default_factory=dict)  # fit → its σ bins pooled and pinned


def _bounded_sigma(objective) -> float:
    res = minimize_scalar(lambda sg: -objective(sg), bounds=_SIG_BOUNDS, method="bounded", options={"xatol": 1e-9})
    return float(res.x)


def _sigma_bins(weight: np.ndarray, start: np.ndarray, objective, pooled) -> tuple[np.ndarray, dict]:
    """σ per intensity bin (§3.9 F28): a bin with weight its own bounded MLE
    (``objective(σ, bin)``), a bin with none the fit's pooled σ
    (``pooled(σ)``, every bin's statistics summed) rather than the start
    value it kept before; a bin with no weight adds nothing to the
    objective, so the pooled value changes no likelihood, only what a
    scorer gives a cell of that bin. Returns σ and which bins were pooled."""
    sig = np.array(start, np.float64)
    empty = weight < _SIG_EMPTY
    if empty.all():
        return sig, {"pooled": []}
    for b in np.flatnonzero(~empty).tolist():
        sig[b] = _bounded_sigma(lambda sg, b=b: objective(sg, b))
    if empty.any():
        sig[empty] = _bounded_sigma(pooled)
    return sig, {"pooled": np.flatnonzero(empty).tolist()}


def _sigma_report(trace: FitTrace, stage: str, group: str, iteration: int, sigma: np.ndarray, weight: np.ndarray,
                  problems: _Problems) -> dict:  # fmt: skip
    """Each σ as a bracketed solve in the trace (its ``pinned`` column says
    which ended at a bound of ``_SIG_BOUNDS``), and a problem for a bin with
    data whose σ did (§3.9 F28): the MLE is kept, so the objective is the
    one maximized, but a bound says the bin's errors are not those of a
    real ion (its weight mostly chance, or too little of it). Returns the
    bins pinned with data."""
    lo, hi = _SIG_BOUNDS
    trace.solve(stage, group, iteration, "sigma", sigma, residual=np.full(sigma.shape, np.nan), bracket=_SIG_PIN,
                lower=lo, upper=hi)  # fmt: skip
    pinned = [int(b) for b in np.flatnonzero(((sigma - lo <= _SIG_PIN) | (hi - sigma <= _SIG_PIN))
                                             & (weight >= _SIG_EMPTY))]  # fmt: skip
    if pinned:
        problems.note(f"{group} ({stage}): σ of intensity bin(s) {pinned} ended at a bound of {list(_SIG_BOUNDS)} ppm "
                 f"({[round(float(sigma[b]), 3) for b in pinned]}); their errors are not a real ion's")  # fmt: skip
    return {"sigma_pinned": pinned}


def _calibration_rows(w):
    use = (w["role"] == 0) & w["has"] & ~w["shared"]
    return use


@dataclass
class _FoldState:
    """One training fold's calibration in compact arrays: ``fits`` (the
    fold's fit indices with training rows, ascending) index their rows, and
    ``own[j]`` the rows run ``runs[j]`` has rows of."""

    runs: list[int]
    fits: np.ndarray
    slot: np.ndarray  # [n_fit] → row, −1 for a fit of no row here
    own: list[np.ndarray]
    lam: np.ndarray
    sigma: np.ndarray
    f_real: np.ndarray
    f_null: np.ndarray
    mu: np.ndarray  # [runs]
    start: np.ndarray  # [runs]: each run's own starting μ
    notes: dict = field(default_factory=dict)  # fit row → its σ bins pooled and pinned


def _calibration_pass(data: _Data, fs: _FoldState, R: float):
    """One pass over a fold's runs: the likelihood and the sufficient
    statistics of every M-step at the current parameters, in the fold's
    compact layout."""
    n_k = fs.fits.size
    st = {"objective": 0.0, "w_cls": np.zeros((n_k, N_CLASSES)), "n_cls": np.zeros((n_k, N_CLASSES)),
          "w": np.zeros((3, n_k, _NI, len(fs.runs))), "w_pct": np.zeros((n_k, N_PCT)),
          "w_run": np.zeros(len(fs.runs))}  # fmt: skip
    for j, r in enumerate(fs.runs):
        w = _read(data.parts[r])
        use = _calibration_rows(w)
        if not use.any():
            continue
        f = fs.slot[w["fit"][use].astype(np.int64)]
        cls, ib, pb = (w[k][use].astype(np.int64) for k in ("cls", "ib", "pb"))
        x = w["x"][use]
        cid = w["cell"][use]
        first = np.r_[True, cid[1:] != cid[:-1]]
        grp = np.cumsum(first) - 1
        n_grp = int(grp[-1]) + 1
        n = np.bincount(grp, minlength=n_grp).astype(np.float64)
        mu = fs.mu[j]
        log_a = _log_trunc_norm(x - mu, fs.sigma[f, ib], -R - mu, R - mu) + np.log(fs.f_real[f, pb])
        ratio = np.exp(log_a - np.log(fs.f_null[f, pb] / (2 * R)))
        g_f, g_c = f[first], cls[first]
        lam = fs.lam[g_f, g_c]
        like = (1 - lam) + lam / n * np.bincount(grp, ratio, n_grp)
        st["objective"] += float(np.sum(np.log(like)))
        wj = (lam / n / like)[grp] * ratio
        st["w_cls"] += _acc((n_k, N_CLASSES), (g_f, g_c), np.bincount(grp, wj, n_grp))
        st["n_cls"] += _acc((n_k, N_CLASSES), (g_f, g_c))
        for k, v in enumerate((wj, wj * x, wj * x * x)):
            st["w"][k, :, :, j] += _acc((n_k, _NI), (f, ib), v)
        st["w_pct"] += _acc((n_k, N_PCT), (f, pb), wj)
        st["w_run"][j] = float(wj.sum())
    return st


def _sigma_objective(sig, w0, w1, w2, mu, R):
    """Σ_run Σ w log N_trunc(x − μ_run; σ) on [−R − μ, R − μ], from the
    per-run sufficient statistics of one bin."""
    ss = w2 - 2 * mu * w1 + mu * mu * w0
    z = ndtr((R - mu) / sig) - ndtr((-R - mu) / sig)
    return float(np.sum(-0.5 * ss / sig**2 - w0 * (np.log(np.sqrt(2 * np.pi) * sig) + np.log(z))))


def _mu_objective(mu, w0, w1, w2, sig, R):
    """Σ_bins Σ w log N_trunc(x − μ; σ_bin) for one run (μ scalar)."""
    ss = w2 - 2 * mu * w1 + mu * mu * w0
    z = ndtr((R - mu) / sig) - ndtr((-R - mu) / sig)
    return float(np.sum(-0.5 * ss / sig**2 - w0 * np.log(z)))


def _solve_mu(w0, w1, w2, sig, R, W) -> float:
    res = minimize_scalar(lambda m: -_mu_objective(m, w0, w1, w2, sig, R), bounds=(-(R - W), R - W),
                          method="bounded", options={"xatol": 1e-9})  # fmt: skip
    return float(res.x)


def _fold_state(data: _Data, runs_k: list[int], s: FitSettings) -> _FoldState:
    """A training fold's layout (its own fits, in fit order) and each run's
    own rows and starting μ: nothing outside the fold enters."""
    n_fit = data.n_fit
    fits = np.flatnonzero(data.train_fits[runs_k].any(0)) if runs_k else np.zeros(0, np.int64)
    slot = np.full(n_fit, -1)
    slot[fits] = np.arange(fits.size)
    own, start = [], []
    for r in runs_k:
        w = _read(data.parts[r])
        use = _calibration_rows(w)
        own.append(np.unique(slot[w["fit"][use].astype(np.int64)]))
        start.append(_offset_start(w["x"][use], s))
    n_k = fits.size
    return _FoldState(runs=runs_k, fits=fits, slot=slot, own=own, lam=np.full((n_k, N_CLASSES), 0.5),
                      sigma=np.full((n_k, _NI), 3.0), f_real=np.stack([_dirichlet_density(np.zeros(N_PCT))] * n_k)
                      if n_k else np.zeros((0, N_PCT)),
                      f_null=np.stack([_dirichlet_density(c) for c in data.null_pct[fits]]) if n_k
                      else np.zeros((0, N_PCT)), mu=np.asarray(start, np.float64), start=np.asarray(start, np.float64))  # fmt: skip


def _penalized(fs: _FoldState, st) -> float:
    return st["objective"] + float(_dirichlet_prior(fs.f_real).sum()) + float(
        np.sum(np.log(fs.lam) + np.log1p(-fs.lam)))


def _calibrate_fold(data: _Data, fs: _FoldState, fixed: np.ndarray, s: FitSettings, trace: FitTrace, group: str,
                    problems: _Problems) -> tuple[np.ndarray, bool]:  # fmt: skip
    """ECM on one fold's state, in place; runs ``fixed`` held at μ = 0.
    Returns each run's Σw at the end and whether it converged."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    fs.mu = np.where(fixed, 0.0, fs.start)
    last = None
    converged = False
    it = 0
    for it in range(s.max_iter):
        st = _calibration_pass(data, fs, R)
        objective = _penalized(fs, st)
        if last is not None and objective < last - 1e-9 * max(1.0, abs(last)):
            problems(f"calibration ({group}): the objective fell at iteration {it} ({last!r} → {objective!r})")
        before = (fs.lam.copy(), fs.sigma.copy(), fs.f_real.copy(), fs.mu.copy())
        fs.lam = (st["w_cls"] + 1.0) / (st["n_cls"] + 2.0)
        for j in range(len(fs.runs)):
            o = fs.own[j]
            w0, w1, w2 = st["w"][:, :, :, j][:, o]
            if not fixed[j] and w0.sum() > 0:
                fs.mu[j] = _solve_mu(w0, w1, w2, fs.sigma[o], R, W)
        for fi in range(fs.fits.size):
            w = st["w"][:, fi]  # [3, bin, run]
            fs.sigma[fi], fs.notes[fi] = _sigma_bins(
                w[0].sum(1), fs.sigma[fi], lambda sg, b, w=w: _sigma_objective(sg, *w[:, b], fs.mu, R),
                lambda sg, w=w: _sigma_objective(sg, *w.sum(1), fs.mu, R))  # fmt: skip
        if fs.fits.size:
            fs.f_real = np.stack([_dirichlet_density(c) for c in st["w_pct"]])
        old = np.concatenate([a.ravel() for a in before])
        new = np.concatenate([fs.lam.ravel(), fs.sigma.ravel(), fs.f_real.ravel(), fs.mu])
        scale = np.r_[np.full(old.size - len(fs.runs), 1e-9), np.full(len(fs.runs), _MU_SCALE)]
        change = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), scale))) if old.size else 0.0
        # The objective is that of the parameters before this step's update.
        trace.record("calibration", group, it, objective=objective, max_rel_change=change, mu_run=before[3],
                     sigma=before[1], f_real=before[2], lam=before[0])  # fmt: skip
        obj_change = math.inf if last is None else abs(objective - last) / max(1.0, abs(objective))
        last = objective
        if change <= s.tolerance and obj_change <= s.tolerance:
            converged = True
            break
    st = _calibration_pass(data, fs, R)
    final = _penalized(fs, st)
    if last is not None and final < last - 1e-9 * max(1.0, abs(last)):
        problems(f"calibration ({group}): the objective fell on its last step ({last!r} → {final!r})")
    trace.record("calibration", group, it + 1, objective=final, mu_run=fs.mu, sigma=fs.sigma, f_real=fs.f_real,
                 lam=fs.lam)  # fmt: skip
    for fi in range(fs.fits.size):
        fs.notes[fi] = {**fs.notes.get(fi, {"pooled": []}),
                        **_sigma_report(trace, "calibration", f"{group}, fit {int(fs.fits[fi])}", it + 1, fs.sigma[fi],
                                        st["w"][0, fi].sum(1), problems)}  # fmt: skip
    trace.end("calibration", group, it + 1, converged=converged,
              stop_reason="tolerance" if converged else f"max_iter ({s.max_iter})")  # fmt: skip
    if not converged:
        problems(f"calibration ({group}) did not converge in {s.max_iter} iterations")
    return st["w_run"], converged


def _calibrate(data: _Data, runs: _Runs, s: FitSettings, trace: FitTrace, problems: _Problems) -> _Calibration:
    """Stage 1 (module docstring), per training fold in a layout of its own
    (§3.9 F15). Every run's μ is free; a run whose Σw ends below
    ``min_anchors`` is weak, and if any is, the fold is calibrated again
    from the start with its weak runs held at μ = 0 (F19): a freely centred
    weak run gives the widths no information and had shrunk them."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    n_fit, n_run = data.n_fit, runs.acq.size
    cal = _Calibration(lam=np.full((n_fit, N_CLASSES), 0.5), sigma=np.full((n_fit, _NI), 3.0),
                       f_real=np.stack([_dirichlet_density(np.zeros(N_PCT))] * n_fit),
                       f_null=np.stack([_dirichlet_density(c) for c in data.null_pct]),
                       mu=np.zeros(n_run), weight=np.zeros(n_run), weak=np.zeros(n_run, bool))  # fmt: skip
    for k in (0, 1):
        runs_k = [r for r in range(n_run) if runs.fold[r] == k and data.parts[r] is not None]
        if not runs_k:
            continue
        group = f"trained on fold {k}"
        fs = _fold_state(data, runs_k, s)
        free = np.zeros(len(runs_k), bool)
        weight, converged = _calibrate_fold(data, fs, free, s, trace, group, problems)
        weak = weight < s.min_anchors
        if weak.any():
            fs = _fold_state(data, runs_k, s)
            _, converged = _calibrate_fold(data, fs, weak, s, trace, f"{group}, weak runs at μ 0", problems)
        cal.lam[fs.fits], cal.sigma[fs.fits], cal.f_real[fs.fits] = fs.lam, fs.sigma, fs.f_real
        cal.mu[runs_k] = fs.mu
        cal.weight[runs_k] = weight
        cal.weak[runs_k] = weak
        cal.converged[k] = converged
        cal.sigma_notes.update({int(f): fs.notes.get(i, {}) for i, f in enumerate(fs.fits)})
    edge = ~cal.weak & (np.abs(cal.mu) >= (R - W) - 1e-6)
    if edge.any():
        raise ValueError(f"run {runs.source[int(np.flatnonzero(edge)[0])]}'s offset reached R − W ({R - W} ppm): "
                         "sweep again with a wider raw tolerance")  # fmt: skip
    return cal


# ── stage 2: selection and chance ─────────────────────────────────────


def _selected(w, mu: float):
    """Per cell: its selected candidate's residual and the cell's fields.
    The nearest candidate after the offset; ties to the lower x (the lower
    m/z), then the lower point (the row order)."""
    cell = w["cell"]
    if cell.size == 0:
        return {k: w[k][:0] for k in ("fit", "role", "cls", "gbin", "ib", "pb", "h", "short")} | {"e": np.zeros(0)}
    first = np.r_[True, cell[1:] != cell[:-1]]
    grp = np.cumsum(first) - 1
    e = np.where(w["has"], w["x"] - mu, np.inf)
    order = np.lexsort((np.arange(cell.size), w["x"], np.abs(e), grp))
    pick = order[np.r_[True, grp[order][1:] != grp[order][:-1]]]
    return {k: w[k][pick] for k in ("fit", "role", "cls", "gbin", "ib", "pb", "h", "short")} | {"e": e[pick]}


@dataclass
class _Selection:
    h_counts: np.ndarray  # [fit, class, chance code]: null cells
    hits: np.ndarray  # [fit, class]: null hits
    hits_n0: np.ndarray  # [fit, class]: null hits in cells of no exposure (chance code 0, n = 0)
    null_pct: np.ndarray  # [fit, N_PCT]: null hits' percentiles
    n_null: np.ndarray  # [fit]
    miss_g: np.ndarray  # [fit, class, g]: training misses
    miss_h: np.ndarray  # [fit, class, chance code]: training misses
    exposure: np.ndarray  # [fit, class, g]: training cells
    hit_parts: list[tuple[Path, np.ndarray]]  # each run's training hits and the fits they hold
    #: [fit, 3]: null cells whose scan acquired every position they could
    #: expose, those it did not (some unacquired), and those whose rows do
    #: not say (D61).
    null_short: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def _select(data: _Data, cal: _Calibration, weak: np.ndarray, s: FitSettings, n_g: int, work: Path) -> _Selection:
    W = float(s.window_ppm)
    n_fit = data.n_fit
    # The misses as two margins, not [fit, class, g, code]: the objective
    # reads only Σ_code (for π) and Σ_g (for q). Per fit 360 × 861 × 8 B =
    # 2.5 MB each for h_counts and miss_h (F25).
    sel = _Selection(h_counts=np.zeros((n_fit, N_CLASSES, _NC)), hits=np.zeros((n_fit, N_CLASSES)),
                     hits_n0=np.zeros((n_fit, N_CLASSES)),
                     null_pct=np.zeros((n_fit, N_PCT)), n_null=np.zeros(n_fit),
                     miss_g=np.zeros((n_fit, N_CLASSES, n_g)), miss_h=np.zeros((n_fit, N_CLASSES, _NC)),
                     exposure=np.zeros((n_fit, N_CLASSES, n_g)), hit_parts=[],
                     null_short=np.zeros((n_fit, 3)))  # fmt: skip
    (work / "hits").mkdir(parents=True, exist_ok=True)
    for r, part in enumerate(data.parts):
        if part is None:
            continue
        c = _selected(_read(part), 0.0 if weak[r] else float(cal.mu[r]))
        f, cls, gb, h, pb, role = (c[k].astype(np.int64) for k in ("fit", "cls", "gbin", "h", "pb", "role"))
        hit = np.abs(c["e"]) <= W
        nl = role == 1
        sel.h_counts += _acc(sel.h_counts.shape, (f[nl], cls[nl], h[nl]))
        sel.hits += _acc(sel.hits.shape, (f[nl & hit], cls[nl & hit]))
        n0 = nl & hit & (h == 0)
        sel.hits_n0 += _acc(sel.hits_n0.shape, (f[n0], cls[n0]))
        sel.null_pct += _acc(sel.null_pct.shape, (f[nl & hit], pb[nl & hit]))
        sel.n_null += np.bincount(f[nl], minlength=n_fit)
        short = c["short"].astype(np.int64)
        kind = np.where(short < 0, 2, np.where(short > 0, 1, 0))
        sel.null_short += _acc(sel.null_short.shape, (f[nl], kind[nl]))
        tr = role == 0
        sel.exposure += _acc(sel.exposure.shape, (f[tr], cls[tr], gb[tr]))
        m = tr & ~hit
        sel.miss_g += _acc(sel.miss_g.shape, (f[m], cls[m], gb[m]))
        sel.miss_h += _acc(sel.miss_h.shape, (f[m], cls[m], h[m]))
        th = tr & hit
        if th.any():
            path = work / "hits" / f"run-{r:06d}.parquet"
            pq.write_table(pa.table({k: c[k][th] for k in ("fit", "cls", "gbin", "ib", "pb", "h", "e")}), path)
            sel.hit_parts.append((path, np.unique(f[th])))
    return sel


def _kappa_solve(counts_h: np.ndarray, hits: float, rate: np.ndarray) -> tuple[float, float, float]:
    """log κ in [−6, 6] making Σ_code counts·q(code) = hits (60 bisections); its
    residual and final bracket width."""
    lo, hi = _LOG_KAPPA
    for _ in range(60):
        mid = (lo + hi) / 2
        if float(np.sum(counts_h * _qprob(rate, np.exp(mid)))) < hits:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    return x, float(np.sum(counts_h * _qprob(rate, np.exp(x)))) - hits, hi - lo


@dataclass
class _Chance:
    kappa: np.ndarray  # [fit, class], resolved
    f_null: np.ndarray  # [fit, 10], resolved
    source: np.ndarray  # [fit]: the fit whose chance model it uses, −1 none
    notes: dict
    diagnostics: dict = field(default_factory=dict)  # fit → its own κ solve's record


#: How the fit's κ is made, recorded with every fit (Codex's second
#: re-review of PR A, "Fit requirements" 3–4; plan §3.9 F25).
_CHANCE_MODEL = {
    "null_cells": "every acquired null cell once (empty cells and misses included), its nearest measured point "
                  "after the run's offset, a hit within ±W",
    "rate": "D26: -log1p(-(h_a + 1/2)/(n_a + 1)) * W/20, h_a shadow_exposed_hits of n_a shadow_exposed",
    "prior": "Jeffreys Beta(1/2, 1/2) on a position's occupancy; n_a = 0 gives 1/2",
    "kappa": "moment calibration sum q_i(kappa) = sum hits_i (+1/2 in a class of its own), 60 bisections on "
             "log kappa in [-6, 6], over the null cells with exposure (n_a > 0): a cell of n_a = 0 says nothing "
             "of kappa, its rate being the prior's alone (F29)",
    "q_clip": list(Q_CLIP),
    "deployment_gates": ["low exposure (n_a below the cell's exposable positions, shadow_exposable: the 40 less "
                         "its own isotopes'; n_a = 0) against held-out null cells",
                         "the selected-error density against production controls"],
}  # fmt: skip


def _chance(sel: _Selection, data: _Data, ref: int | None, s: FitSettings, trace: FitTrace, names: list[str],
            problems: _Problems) -> _Chance:  # fmt: skip
    """Each fit's own κ and f_N where its null cells have a hit, then the
    chance model each fit's EM uses (module docstring)."""
    rate = _code_rates(float(s.window_ppm))
    n_fit = data.n_fit
    kappa = np.zeros((n_fit, N_CLASSES))
    f_null = np.zeros((n_fit, N_PCT))
    # κ's equation (§3.9 F29): only cells with exposure. A cell of n = 0
    # (code 0) has D26's prior rate alone, which says nothing of κ, and in
    # the equation it pulled κ, and so every other cell's q, towards it.
    counts = sel.h_counts.copy()
    counts[:, :, 0] = 0.0
    hits = sel.hits - sel.hits_n0
    supported = (counts.sum((1, 2)) > 0) & (hits.sum(1) > 0)
    n_of_code = np.repeat(np.arange(_NH), np.arange(1, _NH + 1))
    diagnostics: dict[int, dict] = {}

    def pinned(lk, br):  # the target was out of reach: κ saturated at a bracket end
        return min(lk - _LOG_KAPPA[0], _LOG_KAPPA[1] - lk) <= br

    for fi in np.flatnonzero(supported):
        lk, res, br = _kappa_solve(counts[fi].sum(0), hits[fi].sum(), rate)
        trace.solve("chance", names[fi], 0, "log_kappa", lk, residual=res, bracket=br, lower=_LOG_KAPPA[0],
                    upper=_LOG_KAPPA[1])  # fmt: skip
        if pinned(lk, br):
            problems(f"{names[fi]}: the global κ is pinned at a bracket end (log κ = {lk:.3f})")
        kappa[fi] = math.exp(lk)
        own, own_pinned = [], []
        for c in range(N_CLASSES):
            # A class's own κ needs cells of its own, whatever
            # ``min_kappa_cells`` says (Codex's review of PR B after the PR A
            # merge, M4): with none its equation is 0 = ½, and log κ ran to
            # its upper bracket.
            if counts[fi, c].sum() >= max(s.min_kappa_cells, 1):
                lk_c, res_c, br_c = _kappa_solve(counts[fi, c], hits[fi, c] + 0.5, rate)
                kappa[fi, c] = math.exp(lk_c)
                own.append(c)
                if pinned(lk_c, br_c):
                    own_pinned.append(c)
                trace.solve("chance", names[fi], 0, f"log_kappa[{c}]", lk_c, residual=res_c, bracket=br_c,
                            lower=_LOG_KAPPA[0], upper=_LOG_KAPPA[1])  # fmt: skip
        if own_pinned:
            # Out of reach, as the global κ above (F11): a warning, an error
            # under ``strict`` (M5); ``classes_pinned`` still records them.
            problems(f"{names[fi]}: the κ of class(es) {own_pinned} is pinned at a bracket end (their hits are out "
                     "of reach of the clipped chance rate)")  # fmt: skip
        f_null[fi] = _dirichlet_density(sel.null_pct[fi])
        trace.record("chance", names[fi], 0, kappa=kappa[fi], n_null=sel.n_null[fi], hits=sel.hits[fi].sum())
        # What a reader needs to judge this κ (Codex's second re-review of
        # PR A, "Fit requirements" 3–4): the solves out of reach, the null
        # cells whose q sits at a clip bound, and how many null cells had
        # little or no exposure, where D26's ½ prior carries the rate.
        q = _qprob(rate[None, :], kappa[fi][:, None])  # [class, code]
        cells = sel.h_counts[fi]
        by_n = np.bincount(n_of_code, cells.sum(0), _NH)
        diagnostics[int(fi)] = {
            "null_cells": int(sel.n_null[fi]), "null_hits": int(sel.hits[fi].sum()),
            "kappa_cells": int(counts[fi].sum()), "kappa_hits": int(hits[fi].sum()),
            "null_hits_exposure_0": int(sel.hits_n0[fi].sum()),
            "global_log_kappa": float(lk), "global_residual": float(res), "global_pinned": bool(pinned(lk, br)),
            "classes_own": len(own), "classes_global": N_CLASSES - len(own), "classes_pinned": own_pinned,
            "q_clipped_low": int(cells[q <= Q_CLIP[0]].sum()), "q_clipped_high": int(cells[q >= Q_CLIP[1]].sum()),
            "exposure_0": int(by_n[0]), "exposure_below_20": int(by_n[:20].sum()),
            # Null cells whose scan left some of the positions they could
            # expose unacquired, against the cell's own maximum (40 less its
            # own isotopes', D61), not 40: under production most cells have
            # fewer than 40 with every position acquired (science F3: 88 %
            # below 40 on real Orbitrap rows, 1.7 % before own isotopes were
            # excluded); and those whose rows do not say.
            "exposure_below_exposable": int(sel.null_short[fi, 1]),
            "exposable_unknown": int(sel.null_short[fi, 2]),
        }  # fmt: skip
    source = np.full(n_fit, -1)
    notes = {}
    for fi in range(n_fit):
        m, t = divmod(fi, 2)
        ri = None if ref is None or ref == m else 2 * ref + t
        if supported[fi] and sel.n_null[fi] >= s.min_null_cells:
            source[fi] = fi
        elif ri is not None and supported[ri]:
            source[fi] = ri
            notes[fi] = f"κ and f_N from {data.modes[ref]} ({int(sel.n_null[fi])} null cells)"
        elif supported[fi]:
            source[fi] = fi
            notes[fi] = f"{int(sel.n_null[fi])} null cells (< {s.min_null_cells}); κ and f_N its own"
        else:
            notes[fi] = f"no null hit in {int(sel.n_null[fi])} null cells and no reference chance model"
    use = np.maximum(source, 0)
    return _Chance(kappa=kappa[use], f_null=f_null[use], source=source, notes=notes, diagnostics=diagnostics)


# ── stage 3: the selected-channel model ───────────────────────────────


def _sigma_w_objective(sig, s0, s2, W):
    return float(-0.5 * s2 / sig**2 - s0 * (np.log(np.sqrt(2 * np.pi) * sig) + np.log(2 * ndtr(W / sig) - 1)))


@dataclass
class _Theta:
    a: np.ndarray
    beta: np.ndarray
    sigma: np.ndarray
    f_real: np.ndarray

    def copy(self) -> _Theta:
        return _Theta(self.a.copy(), self.beta.copy(), self.sigma.copy(), self.f_real.copy())

    def flat(self, fi: int) -> np.ndarray:
        return np.concatenate([self.a[fi], self.beta[fi], self.sigma[fi], self.f_real[fi]])


def _change(old: _Theta, new: _Theta, fi: int, n_g: int) -> float:
    """A step's largest change of fit ``fi``'s selected-model parameters,
    what convergence is judged on: a and β are logits, whose change is
    absolute near 0 (relative to max(|x|, 1)), where a logit of 0.002 moved
    by the hierarchy's own solve precision (1e-9) had changed 5e-7
    relative, so a fit at its fixed point never converged (§3.9 F27, S5);
    σ and f_R are relative."""
    floor = np.r_[np.ones(N_CLASSES + n_g), np.full(_NI + N_PCT, 1e-9)]
    o, n = old.flat(fi), new.flat(fi)
    return float(np.max(np.abs(n - o) / np.maximum(np.abs(o), floor)))


def _pi(theta: _Theta) -> np.ndarray:
    return np.clip(1 / (1 + np.exp(-(theta.a[:, :, None] + theta.beta[:, None, :]))), 1e-3, 0.98)


def _evaluate(theta: _Theta, sel: _Selection, chance: _Chance, active: np.ndarray, s: FitSettings, n_g: int):
    """The penalized objective per fit (log likelihood of the training
    cells + the f_R prior) and the E-step's statistics, at ``theta``."""
    W = float(s.window_ppm)
    n_fit = theta.a.shape[0]
    rate = _code_rates(W)
    pi_cg = _pi(theta)
    q_ch = _qprob(rate[None, None, :], chance.kappa[:, :, None])  # [fit, class, chance code]
    obj = (sel.miss_g * np.log1p(-pi_cg)).sum((1, 2)) + (sel.miss_h * np.log1p(-q_ch)).sum((1, 2))
    obj = obj + _dirichlet_prior(theta.f_real)
    st = {"r_cg": np.zeros((n_fit, N_CLASSES, n_g)), "s0": np.zeros((n_fit, _NI)), "s2": np.zeros((n_fit, _NI)),
          "r_pct": np.zeros((n_fit, N_PCT))}  # fmt: skip
    for path, holds in sel.hit_parts:
        if not active[holds].any():  # read only the hits of a fit still iterating
            continue
        w = _read(path)
        keep = active[w["fit"]]
        if not keep.any():
            continue
        f, c, gb, ib, pb, h = (w[k][keep].astype(np.int64) for k in ("fit", "cls", "gbin", "ib", "pb", "h"))
        e = w["e"][keep]
        pi = pi_cg[f, c, gb]
        q = q_ch[f, c, h]
        sg = theta.sigma[f, ib]
        log_aw = -0.5 * (e / sg) ** 2 - np.log(np.sqrt(2 * np.pi) * sg) - np.log(2 * ndtr(W / sg) - 1)
        num = pi * np.exp(log_aw) * theta.f_real[f, pb]
        bg = (1 - pi) * q / (2 * W) * chance.f_null[f, pb]
        obj = obj + np.bincount(f, np.log(num + bg), n_fit)
        r = num / (num + bg)
        st["r_cg"] += _acc(st["r_cg"].shape, (f, c, gb), r)
        st["s0"] += _acc((n_fit, _NI), (f, ib), r)
        st["s2"] += _acc((n_fit, _NI), (f, ib), r * e * e)
        st["r_pct"] += _acc((n_fit, N_PCT), (f, pb), r)
    return obj, st


def _recentre(theta: _Theta, sel: _Selection, fi: int) -> None:
    """The production convention (§3.9 F4): β's exposure-weighted mean is 0
    over the bins with channels; an unseen bin keeps β = 0."""
    expo = sel.exposure[fi].sum(0)
    seen = expo > 0
    if seen.any():
        c = float(np.sum(expo[seen] * theta.beta[fi][seen]) / expo[seen].sum())
        theta.beta[fi] = np.where(seen, theta.beta[fi] - c, 0.0)
        theta.a[fi] = theta.a[fi] + c


def _selected_model(sel: _Selection, chance: _Chance, cal: _Calibration, fits: list[int], n_g: int,
                    s: FitSettings, trace: FitTrace, names: list[str], problems: _Problems) -> tuple[_Theta, dict]:  # fmt: skip
    """Stage 3 (module docstring): σ and f_R take exact M-steps; π takes the
    prototype's hierarchy (:func:`_pi_from_counts`) at every step, so the
    fit ends at the hierarchy's fixed point: π equal to the hierarchy of its
    own E-step (§3.9 F27). That is one estimator whatever the path. Under
    F18 the hierarchy was a proposal refused when it lowered the observed
    objective, its place taken by the conditional MLE of π, and one refusal
    near the fixed point (the hierarchy is not monotone) left π at the MLE
    for good: a fit's two folds ended at different estimators, and
    ``max_iter`` alone could flip one (the Claude review of PR B, S1). The
    hierarchy maximizes no objective: the observed objective is recorded in
    the trace, not required to rise, and a fit converges when its
    parameters and objective stop moving. Each fit records the estimator
    and its distance from the fixed point (``pi_fixed_point_gap``)."""
    W = float(s.window_ppm)
    n_fit = cal.sigma.shape[0]
    theta = _Theta(a=np.zeros((n_fit, N_CLASSES)), beta=np.zeros((n_fit, n_g)), sigma=cal.sigma.copy(),
                   f_real=cal.f_real.copy())  # fmt: skip
    active = np.zeros(n_fit, bool)
    active[fits] = True
    info = {fi: {"converged": False, "iterations": 0, "pi_pinned": 0, "sigma": {}} for fi in fits}
    obj, st = _evaluate(theta, sel, chance, active, s, n_g)
    for it in range(s.max_iter):
        if not active.any():
            break
        live = np.flatnonzero(active)
        prop = theta.copy()
        for fi in live:
            prop.a[fi], prop.beta[fi], pinned = _pi_from_counts(st["r_cg"][fi], sel.exposure[fi], n_g, s.prior_k,
                                                                production=True)  # fmt: skip
            info[fi]["pi_pinned"] = int(pinned)
            prop.sigma[fi], info[fi]["sigma"] = _sigma_bins(
                st["s0"][fi], theta.sigma[fi],
                lambda sg, b, fi=fi: _sigma_w_objective(sg, st["s0"][fi, b], st["s2"][fi, b], W),
                lambda sg, fi=fi: _sigma_w_objective(sg, st["s0"][fi].sum(), st["s2"][fi].sum(), W))  # fmt: skip
            prop.f_real[fi] = _dirichlet_density(st["r_pct"][fi])
        new_obj, new_st = _evaluate(prop, sel, chance, active, s, n_g)
        for fi in live:
            change = _change(theta, prop, fi, n_g)
            obj_change = abs(new_obj[fi] - obj[fi]) / max(1.0, abs(new_obj[fi]))
            trace.record("selected", names[fi], it, objective=float(obj[fi]), max_rel_change=change, a=theta.a[fi],
                         beta=theta.beta[fi], sigma=theta.sigma[fi], f_real=theta.f_real[fi])  # fmt: skip
            info[fi]["iterations"] = it + 1
            if change <= s.tolerance and obj_change <= s.tolerance:
                active[fi] = False
                info[fi]["converged"] = True
        # A fit that converged keeps its objective: later passes skip its rows.
        obj = np.where(np.isin(np.arange(n_fit), live), new_obj, obj)
        theta, st = prop, new_st
    # The distance from the fixed point: π against the hierarchy of the
    # E-step at π (``st`` is the E-step at ``theta``).
    _, st = _evaluate(theta, sel, chance, np.isin(np.arange(n_fit), fits), s, n_g)
    for fi in fits:
        a, b, _ = _pi_from_counts(st["r_cg"][fi], sel.exposure[fi], n_g, s.prior_k, production=True)
        seen = sel.exposure[fi] > 0
        here = _pi(theta)[fi]
        there = np.clip(1 / (1 + np.exp(-(a[:, None] + b[None, :]))), 1e-3, 0.98)
        info[fi]["pi_fixed_point_gap"] = float(np.max(np.abs(here - there)[seen])) if seen.any() else 0.0
        info[fi]["pi_estimator"] = "hierarchy"
        # The final σ is recorded once, as the bracketed solve
        # ``_sigma_report`` writes below: recorded here too, its rows shared
        # their whole identity with the solve's, and the trace's digest
        # depended on row order (Codex's review of PR B after the PR A
        # merge, L2).
        trace.record("selected", names[fi], info[fi]["iterations"], objective=float(obj[fi]), a=theta.a[fi],
                     beta=theta.beta[fi], f_real=theta.f_real[fi])  # fmt: skip
        reason = "tolerance" if info[fi]["converged"] else f"max_iter ({s.max_iter})"
        trace.end("selected", names[fi], info[fi]["iterations"], converged=info[fi]["converged"], stop_reason=reason)
        info[fi]["objective"] = float(obj[fi])
        info[fi]["sigma"] = {**info[fi]["sigma"], **_sigma_report(trace, "selected", names[fi], info[fi]["iterations"],
                                                                   theta.sigma[fi], st["s0"][fi], problems)}  # fmt: skip
        if not info[fi]["converged"]:
            problems(f"{names[fi]}: the selected model did not converge in {s.max_iter} iterations")
    return theta, info


def _pi_from_counts(r_cg: np.ndarray, n_cg: np.ndarray, n_g: int, k: float, *, production: bool = False):
    """The prototype's hierarchical π on per (class, supply bin) counts:
    channels expanded as (class, bin) pairs weighted by their counts.
    ``production`` adds what the prototype lacks (§3.9 F11): a supply bin or
    coarse class with no channels gets a neutral or pooled value rather than
    a bracket end, and the supply effects are centred (exposure-weighted
    mean 0). Returns (a, β), and with ``production`` the count of solves
    left at a bracket end."""
    cls_t, gb_t = np.nonzero(n_cg)
    weight = n_cg[cls_t, gb_t]
    cls_m, gb_m = np.nonzero(r_cg)
    r = r_cg[cls_m, gb_m]
    out = _fit_pi_weighted(r, cls_m, gb_m, cls_t, gb_t, weight, n_g, k, production=production)
    return out if production else out[:2]


def _fit_pi_weighted(r_ion, cls_m, gb_m, cls_t, gb_t, w_t, n_g, k, *, production: bool = False):
    """``fit_pilot._fit_pi`` with each training channel weighted (a (class,
    bin) cell standing for its count of channels); ``production`` as in
    :func:`_pi_from_counts`, and with it: a class or supply bin with no
    channels keeps its parent's value (the coarse class's, or 0) rather than
    whatever its empty equation's bisection ran to (with ``k = 0`` an empty
    class's equation is 0 = 0, which ran to −12: Codex's review of PR B after
    the PR A merge, M4); and the solves left at a bracket end are counted per
    solve kept, before the supply effects are centred (L1: the count had
    been taken from the centred coarse intercepts alone, and missed a
    supply bin's)."""

    def sig(x):
        return 1 / (1 + np.exp(-x))

    def p2(c):
        return ((c % 120) // 30) * 6 + (c % 6)

    def p1(c):
        return c % 120

    def bisect(target, got_of, n):
        lo, hi = np.full(n, -12.0), np.full(n, 12.0)
        for _ in range(50):
            mid = (lo + hi) / 2
            up = got_of(mid) < target
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        x = (lo + hi) / 2
        return x, np.minimum(x + 12.0, 12.0 - x) <= (hi - lo)

    def fit_a(r_c, ch_c, ch_g, b, nC, prior_a=None, kk=0.0):
        tgt = r_c + (kk * sig(prior_a) if prior_a is not None else 0.0)
        return bisect(tgt, lambda mid: np.bincount(ch_c, w_t * sig(mid[ch_c] + b[ch_g]), nC)
                      + (kk * sig(mid) if prior_a is not None else 0.0), nC)  # fmt: skip

    expo2 = np.bincount(p2(cls_t), w_t, 24)
    expo_g = np.bincount(gb_t, w_t, n_g)
    b = np.zeros(n_g)
    a2 = np.zeros(24)
    a2_pin, b_pin = np.zeros(24, bool), np.zeros(n_g, bool)
    for _ in range(4):
        a2, a2_pin = fit_a(np.bincount(p2(cls_m), r_ion, 24) + 0.5, p2(cls_t), gb_t, b, 24)
        tgt = np.bincount(gb_m, r_ion, n_g) + 0.5
        b, b_pin = bisect(tgt, lambda mid: np.bincount(gb_t, w_t * sig(a2[p2(cls_t)] + mid[gb_t]), n_g), n_g)
    pinned = 0
    if production:
        seen_g, seen_2 = expo_g > 0, expo2 > 0
        # The solves kept, judged where they were solved (before centring).
        pinned += int(np.sum(b_pin & seen_g)) + int(np.sum(a2_pin & seen_2))
        if seen_g.any():
            c = float(np.sum(expo_g[seen_g] * b[seen_g]) / expo_g[seen_g].sum())
            b = np.where(seen_g, b - c, 0.0)
            a2 = a2 + c
        if (~seen_2).any() and w_t.size:
            # Unsupported coarse classes: the pooled intercept.
            pool, pool_pin = bisect(np.array([r_ion.sum() + 0.5]),
                                    lambda mid: np.array([np.sum(w_t * sig(mid[0] + b[gb_t]))]), 1)  # fmt: skip
            pinned += int(pool_pin[0])
            a2 = np.where(seen_2, a2, pool[0])
    prior1 = a2[p2(np.arange(120))]
    a1, a1_pin = fit_a(np.bincount(p1(cls_m), r_ion, 120), p1(cls_t), gb_t, b, 120, prior1, k)
    if production:
        seen_1 = np.bincount(p1(cls_t), w_t, 120) > 0
        a1 = np.where(seen_1, a1, prior1)
        pinned += int(np.sum(a1_pin & seen_1))
    prior0 = a1[p1(np.arange(N_CLASSES))]
    a0, a0_pin = fit_a(np.bincount(cls_m, r_ion, N_CLASSES), cls_t, gb_t, b, N_CLASSES, prior0, k)
    if production:
        seen_0 = np.bincount(cls_t, w_t, N_CLASSES) > 0
        a0 = np.where(seen_0, a0, prior0)
        pinned += int(np.sum(a0_pin & seen_0))
    return a0, b, pinned


# ── held-out offsets ──────────────────────────────────────────────────


@dataclass
class _HeldOutCalibration:
    """The calibrations a held-out offset is solved with: ``slot[fit]`` is
    the row of the arrays that scores a row of that fit index (−1: the row's
    mode and fold are not scored, and it is left out)."""

    slot: np.ndarray
    lam: np.ndarray
    sigma: np.ndarray
    f_real: np.ndarray
    f_null: np.ndarray

    @classmethod
    def of(cls, entries: dict[int, tuple], n_fit: int) -> _HeldOutCalibration:
        """From {fit index: (λ, σ, f_R, f_N)}, one row per fit in fit order:
        :func:`fit_ladder` and :func:`fit_offsets` build it alike, so their
        sums run over the same arrays (and agree bit for bit)."""
        slot = np.full(n_fit, -1)
        rows = []
        for fi in sorted(entries):
            slot[fi] = len(rows)
            rows.append([np.asarray(a, np.float64) for a in entries[fi]])
        if not rows:  # nothing scored: every run is left without an offset
            return cls(slot=slot, lam=np.zeros((0, N_CLASSES)), sigma=np.zeros((0, _NI)), f_real=np.zeros((0, N_PCT)),
                       f_null=np.zeros((0, N_PCT)))  # fmt: skip
        return cls(slot=slot, **{k: np.stack([r[i] for r in rows])
                                 for i, k in enumerate(("lam", "sigma", "f_real", "f_null"))})  # fmt: skip


def _held_out_run(w, hc: _HeldOutCalibration, s: FitSettings, trace: FitTrace, group: str):
    """One run's μ_run (module docstring): (μ, Σw, converged)."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    use = _calibration_rows(w)
    use &= hc.slot[w["fit"]] >= 0
    if not use.any():
        trace.end("held-out offsets", group, 0, converged=True, stop_reason="no anchors")
        return 0.0, 0.0, True
    # Only this run's own slots, in fit order (§3.9 F16): the layout of the
    # call (which other runs brought which slots) never enters its sums.
    slots = hc.slot[w["fit"][use]]
    own = np.unique(slots)
    c = np.searchsorted(own, slots)
    cls, ib, pb = (w[k][use].astype(np.int64) for k in ("cls", "ib", "pb"))
    x = w["x"][use]
    cid = w["cell"][use]
    first = np.r_[True, cid[1:] != cid[:-1]]
    grp = np.cumsum(first) - 1
    n_grp = int(grp[-1]) + 1
    n = np.bincount(grp, minlength=n_grp).astype(np.float64)
    lam = hc.lam[own][c[first], cls[first]]
    sigma = hc.sigma[own]
    sig = sigma[c, ib]
    log_b = np.log(hc.f_null[own][c, pb] / (2 * R))
    log_f = np.log(hc.f_real[own][c, pb])
    shape = (own.size, _NI)

    def estep(mu):
        ratio = np.exp(_log_trunc_norm(x - mu, sig, -R - mu, R - mu) + log_f - log_b)
        like = (1 - lam) + lam / n * np.bincount(grp, ratio, n_grp)
        wj = (lam / n / like)[grp] * ratio
        return float(np.sum(np.log(like))), wj

    mu = _offset_start(x, s)
    converged = False
    it = 0
    for it in range(s.max_iter):
        objective, wj = estep(mu)
        w0, w1, w2 = (_acc(shape, (c, ib), v) for v in (wj, wj * x, wj * x * x))
        new = _solve_mu(w0, w1, w2, sigma, R, W) if w0.sum() > 0 else mu
        change = abs(new - mu) / max(abs(mu), _MU_SCALE)
        trace.record("held-out offsets", group, it, objective=objective, max_rel_change=change, mu_run=mu,
                     anchors=float(wj.sum()))  # fmt: skip
        mu = new
        if change <= s.tolerance:
            converged = True
            break
    objective, wj = estep(mu)
    trace.record("held-out offsets", group, it + 1, objective=objective, mu_run=mu, anchors=float(wj.sum()))
    trace.end("held-out offsets", group, it + 1, converged=converged,
              stop_reason="tolerance" if converged else f"max_iter ({s.max_iter})")  # fmt: skip
    return mu, float(wj.sum()), converged


def _requested(member: pa.Table, runs: _Runs) -> np.ndarray:
    """Per run (canonical index), whether the membership names training
    pairs of it: a run asked to have an offset, unlike a run the runs table
    lists only as a registry entry."""
    train = member.filter(pc.equal(member.column("_role"), 0))
    return np.isin(runs.acq, pc.unique(train.column("acquisition_id")).to_numpy())


def _held_out(data: _Data, runs: _Runs, hc: _HeldOutCalibration, s: FitSettings, trace: FitTrace,
              problems: _Problems, only=None, requested: np.ndarray | None = None):  # fmt: skip
    """Each run's held-out offset. A run with training pairs (``requested``)
    whose rows gave no training cell is weak, with weight 0 (§3.2: a run
    without the anchors for an offset is scored at μ_run = 0; Codex's review
    of PR B after the PR A merge, H2): it had been left out, so a refit kept
    the offset its rows no longer support. A run of no rows and no training
    pairs is absent, as before."""
    R, W = float(s.raw_ppm), float(s.window_ppm)
    n_run = runs.acq.size
    mu, weight = np.zeros(n_run), np.zeros(n_run)
    for r in range(n_run):
        if data.parts[r] is None or (only is not None and r not in only):
            continue
        mu[r], weight[r], conv = _held_out_run(_read(data.parts[r]), hc, s, trace, runs.source[r])
        if not conv:
            problems(f"the held-out offset of {runs.source[r]} did not converge in {s.max_iter} iterations")
    seen = np.array([data.parts[r] is not None and (only is None or r in only) for r in range(n_run)], bool)
    asked = np.zeros(n_run, bool) if requested is None else np.asarray(requested, bool)
    # Rows but too few anchors, or training pairs and no rows: weak. A run
    # with neither is absent, not weak.
    weak = (seen & (weight < s.min_anchors)) | (asked & ~seen)
    edge = seen & ~weak & (np.abs(mu) >= (R - W) - 1e-6)
    if edge.any():
        raise ValueError(f"run {runs.source[int(np.flatnonzero(edge)[0])]}'s offset reached R − W ({R - W} ppm): "
                         "sweep again with a wider raw tolerance")  # fmt: skip
    return mu, weight, weak


# ── the driver ─────────────────────────────────────────────────────────


@functools.cache
def _code_version() -> str:
    """The package's version and, from a git checkout, the commit it runs
    (``git describe --always --dirty``; the Claude review of PR B, M3): a
    version alone did not say which code made a fit. Outside a checkout, or
    without git, it says the commit is unknown."""
    import subprocess

    import constellation

    version = str(getattr(constellation, "__version__", "unknown"))
    here = Path(constellation.__file__).resolve().parent
    try:
        tracked = subprocess.run(["git", "-C", str(here), "ls-files", "--error-unmatch", "__init__.py"],
                                 capture_output=True, timeout=10)  # fmt: skip
        out = subprocess.run(["git", "-C", str(here), "describe", "--always", "--dirty", "--abbrev=12"],
                             capture_output=True, text=True, timeout=10)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return f"{version} (commit unknown: git could not run)"
    if tracked.returncode or out.returncode or not out.stdout.strip():
        return f"{version} (commit unknown: not a git checkout)"
    return f"{version}+git.{out.stdout.strip()}"


def _workdir(root: Path, prefix: str) -> Path:
    """A fit's own working directory under ``root``, marked so that input
    discovery never reads it (§3.9 F20)."""
    work = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    (work / _MARKER).touch()
    return work


def fit_ladder(ions, pairs: pa.Table, runs: pa.Table, *, settings: FitSettings | None = None,
               work_dir: Path | str, unverified: bool = False) -> LadderFit:  # fmt: skip
    """The production fit (module docstring). Its working files are made in
    a directory of its own under ``work_dir`` and removed when it ends.
    ``pairs`` carries each pair's ``target_id``; ion rows of another target
    are refused. Rows without a complete ladder stamp are refused unless
    ``unverified`` (recorded in the metadata)."""
    s = settings or FitSettings()
    n_g = N_G_PURITY if s.supply == "purity" else N_G
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    sources = _sources(ions)
    stamp_keys, unstamped, tolerances, identities, experimental, versionless = _stamps(sources, s, unverified)
    _warn_experimental(experimental)
    ms1_tolerance = _ms1_tolerance(s, tolerances, unstamped)
    member = _membership(pairs)
    rs = _runs(runs, s)
    checked = _check_runs(rs, identities)
    if len(set(rs.fold.tolist())) < 2:
        raise ValueError("every run is in one fold: cross-fitting needs runs of both folds (more groups)")
    problems = _Problems(s.strict)
    work = _workdir(root, "ladder-fit-")
    try:
        data = _project(sources, member, rs, s, work, n_g, identities)
        modes = data.modes
        if s.reference_mode is not None and s.reference_mode not in modes:
            raise ValueError(f"the reference mode {s.reference_mode!r} is not among the rows' modes {modes}")
        ref = None if s.reference_mode is None else modes.index(s.reference_mode)
        n_fit = data.n_fit
        names = [f"{modes[i // 2]}|trained on fold {i % 2}" for i in range(n_fit)]
        trace = FitTrace("ladder-production")

        cal = _calibrate(data, rs, s, trace, problems)
        sel = _select(data, cal, cal.weak, s, n_g, work)
        chance = _chance(sel, data, ref, s, trace, names, problems)

        # The plan: which fit scores each (mode, scoring fold).
        # A fit needs training pairs of its own, whatever ``min_train_pairs``
        # says (Codex's review of PR B after the PR A merge, H1): with none,
        # its π hierarchy solved against empty counts and gave its upper
        # bracket (π = 0.98) as fitted, from null cells alone.
        train_ok = (data.n_pairs >= s.min_train_pairs) & (data.n_pairs > 0)
        usable = train_ok & (chance.source >= 0)
        use = np.full(n_fit, -1)
        skipped: list[tuple[str, int, str]] = []
        notes: list[str] = []
        plan: dict[str, dict] = {}
        for fi in range(n_fit):
            m, t = divmod(fi, 2)
            ri = None if ref is None or ref == m else 2 * ref + t
            if usable[fi]:
                use[fi] = fi
                plan[f"{modes[m]}|{1 - t}"] = {"status": "own", "fitted_as": modes[m], "reason": ""}
            elif ri is not None and usable[ri]:
                use[fi] = ri
                why = f"{int(data.n_pairs[fi])} training pairs; takes {modes[ref]}'s parameters"
                notes.append(f"{modes[m]} fold {1 - t}: {why}")
                plan[f"{modes[m]}|{1 - t}"] = {"status": "reference", "fitted_as": modes[ref], "reason": why}
            else:
                why = (f"{int(data.n_pairs[fi])} training pairs (< {max(s.min_train_pairs, 1)})" if not train_ok[fi]
                       else chance.notes.get(fi, "no chance model"))  # fmt: skip
                skipped.append((modes[m], 1 - t, why))
                plan[f"{modes[m]}|{1 - t}"] = {"status": "skipped", "fitted_as": None, "reason": why}
        for t in (0, 1):
            if not (use[t::2] >= 0).any():
                raise ValueError(f"nothing can score fold {1 - t}: no mode had {max(s.min_train_pairs, 1)} training pairs "
                                 f"and a chance model among the runs of fold {t}")  # fmt: skip
        fits = [fi for fi in range(n_fit) if use[fi] == fi]
        theta, info = _selected_model(sel, chance, cal, fits, n_g, s, trace, names, problems)

        # A run of fold k is scored by the fit trained on 1 − k (index fit ^ 1).
        hc = _HeldOutCalibration.of({fi: (cal.lam[u], cal.sigma[u], cal.f_real[u], cal.f_null[u])
                                     for fi in np.flatnonzero(data.train_fits.any(0)).tolist()
                                     if (u := int(use[fi ^ 1])) >= 0}, n_fit)  # fmt: skip
        mu_held, w_held, weak = _held_out(data, rs, hc, s, trace, problems, requested=_requested(member, rs))

        params: dict[tuple[str, int], LadderParameters] = {}
        for fi in range(n_fit):
            u = int(use[fi])
            if u < 0:
                continue
            m, t = divmod(fi, 2)
            note = chance.notes.get(u, "")
            if u != fi:
                note = f"{modes[u // 2]}'s parameters ({int(data.n_pairs[fi])} training pairs)" + (f"; {note}" if note else "")
            params[(modes[m], 1 - t)] = LadderParameters(
                a=theta.a[u], beta=theta.beta[u], kappa=chance.kappa[u], f_real=theta.f_real[u],
                f_null=chance.f_null[u], mu=0.0, sigma=theta.sigma[u], window_ppm=s.window_ppm, g=s.supply,
                objective="production", lam=cal.lam[u], note=note,
                extra={"trained_on_fold": t, "fitted_as": modes[u // 2],
                       "chance_from": modes[int(chance.source[u]) // 2],
                       "chance": chance.diagnostics.get(int(chance.source[u])),
                       "n_train_pairs": int(data.n_pairs[u]), "n_train_cells": float(sel.exposure[u].sum()),
                       "n_null_cells": float(sel.n_null[u]), "converged": bool(info[u]["converged"]),
                       "iterations": int(info[u]["iterations"]), "objective": info[u]["objective"],
                       "pi_estimator": info[u]["pi_estimator"],
                       "pi_fixed_point_gap": info[u]["pi_fixed_point_gap"], "pi_pinned": int(info[u]["pi_pinned"]),
                       "sigma_pooled": info[u]["sigma"].get("pooled", []),
                       "sigma_pinned": info[u]["sigma"].get("sigma_pinned", []),
                       "calibration_converged": bool(cal.converged.get(t, False)),
                       "calibration": {"sigma": cal.sigma[u].tolist(), "f_real": cal.f_real[u].tolist(),
                                       "sigma_pooled": cal.sigma_notes.get(u, {}).get("pooled", []),
                                       "sigma_pinned": cal.sigma_notes.get(u, {}).get("sigma_pinned", []),
                                       "f_null": cal.f_null[u].tolist(), "raw_ppm": s.raw_ppm}},
            )  # fmt: skip
        run_offsets: dict[str, dict[str, float]] = {}
        for r in range(rs.acq.size):
            if not weak[r] and data.parts[r] is not None:
                run_offsets.setdefault(rs.source[r], {})[rs.analyzer[r]] = float(mu_held[r])
        weak_names = [rs.source[r] for r in range(rs.acq.size) if weak[r]]
        table = trace.table()
        meta = {
            "fit": "production",
            "code": _code_version(),
            "settings": s.as_dict(),
            "trace": trace_key(table),
            "membership": _membership_digest(member),
            "ion_rows": {"stamps": stamp_keys, "unstamped": bool(unstamped), "unverified": bool(unverified)},
            "feature_set": FEATURE_SET,
            "chance_model": _CHANCE_MODEL | {"class_plus_half_min_cells": int(s.min_kappa_cells),
                                             "borrow_below_null_cells": int(s.min_null_cells)},
            "fold_rule": f"xxh64('{s.namespace}:<group>', seed 0) & 1; parameters of fold k trained on the other",
            "folds": {str(int(a)): int(f) for a, f in zip(rs.acq, rs.fold, strict=True)},
            "groups": {str(int(a)): str(g) for a, g in zip(rs.acq, rs.group, strict=True)},
            "runs": {str(int(rs.acq[r])): {"source": rs.source[r], "analyzer": rs.analyzer[r],
                                           "group": rs.group[r], "fold": int(rs.fold[r]), "origin": "fit",
                                           "identity_checked": bool(checked[int(rs.acq[r])]),
                                           "anchors": int(data.anchors[r]), "calibration_mu": float(cal.mu[r]),
                                           "calibration_weight": float(cal.weight[r]),
                                           "calibration_weak": bool(cal.weak[r]),
                                           "held_out_weight": float(w_held[r]),
                                           "weak": bool(weak[r]), "offset": None if weak[r] or data.parts[r] is None
                                           else float(mu_held[r])}
                     for r in range(rs.acq.size)},  # fmt: skip
            "weak_runs": weak_names,
            "skipped": [list(x) for x in skipped],
            "plan": dict(sorted(plan.items())),
            "notes": notes,
            "warnings": list(problems.messages),
            "offsets_added": [],
        }
        if experimental:
            meta["experimental"] = list(experimental)
            table = _mark(table, experimental)
        # The feature version the parameters were fitted on (PR A's D53): a
        # scorer refuses them for rows of another version (D54). Rows that
        # record none (unverified rows without the column) give a set that
        # records none, which a scorer refuses (D59): they were the version
        # the fit models only by assumption.
        ps = ParameterSet(params, run_offsets=run_offsets, meta=meta, ms1_tolerance=ms1_tolerance,
                          feature_version=None if versionless else FEATURE_SET["version"])  # fmt: skip
        return LadderFit(parameters=ps, trace=table, skipped=tuple(skipped), weak_runs=tuple(weak_names),
                         warnings=tuple(notes + problems.messages))  # fmt: skip
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _check_identity(rs: _Runs, known: dict) -> None:
    """A run keeps its identity across additions (§3.9 F21): an acquisition
    the parameters know keeps its source, analyzer and group; a (source,
    analyzer) they know keeps its acquisition."""
    by_key = {(v["source"], v["analyzer"]): a for a, v in known.items() if "source" in v and "analyzer" in v}
    for r in range(rs.acq.size):
        a = str(int(rs.acq[r]))
        k = known.get(a)
        if k is not None:
            for name, got in (("source", rs.source[r]), ("analyzer", rs.analyzer[r]), ("group", rs.group[r])):
                if name in k and k[name] != got:
                    what = "was fitted in group" if name == "group" else f"is {name}"
                    raise ValueError(f"acquisition {a} {what} {k[name]!r}, not {got!r}")
        other = by_key.get((rs.source[r], rs.analyzer[r]))
        if other is not None and other != a:
            raise ValueError(f"run {(rs.source[r], rs.analyzer[r])} is acquisition {other}, not {a}: their offsets "
                             "would collide")  # fmt: skip


def run_fold(parameters: ParameterSet, source: str, analyzer: str) -> int | None:
    """The fold of a run the parameters know (by its source and analyzer),
    whose pairs only the parameters stored under that fold may score; None
    for a run they do not know."""
    return parameters.run_fold(source, analyzer)


def fit_offsets(ions, pairs: pa.Table, runs: pa.Table, parameters: ParameterSet, *,
                settings: FitSettings | None = None, work_dir: Path | str,
                unverified: bool = False) -> tuple[ParameterSet, tuple[str, ...]]:  # fmt: skip
    """The offsets of runs a fit did not see (§3.8, ``fit_offsets``): each
    run's μ_run by :func:`fit_ladder`'s own held-out solve, with the
    calibration of the parameters that score its fold (``lam`` and
    ``extra["calibration"]``) frozen, over the run's own training cells
    (``pairs`` with role ``train``; null pairs are ignored). Only the
    (mode, fold) of those cells are resolved. A run keeps its identity
    (acquisition, source, analyzer, group: §3.9 F21), and the fold namespace
    must be the fit's. Returns the parameter set with those offsets added
    (a run given again is solved again; ``meta["runs"]`` and
    ``meta["weak_runs"]`` say each run's live state, ``offsets_added`` keeps
    the history) and the runs too weak to have one."""
    import dataclasses

    s = settings or FitSettings()
    if parameters.objective != "production":
        raise ValueError("offsets are fitted for production parameters (parity's offset is a function of RT)")
    # Rows of this version's features, for parameters of the same; a set
    # that records no version (D59) is given offsets, and refused where it
    # scores.
    check_feature_set(parameters, scoring=False)
    fitted = parameters.meta.get("settings", {})
    if fitted.get("namespace", s.namespace) != s.namespace:
        raise ValueError(f"the parameters' folds are of namespace {fitted.get('namespace')!r}, not {s.namespace!r}")
    if parameters.window_ppm != s.window_ppm:
        raise ValueError(f"the parameters' window is {parameters.window_ppm} ppm, not {s.window_ppm}")
    if parameters.g != s.supply:
        raise ValueError(f"the parameters' g is {parameters.g!r}, not the settings' supply {s.supply!r}")
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    sources = _sources(ions)
    stamp_keys, unstamped, tolerances, identities, experimental, versionless = _stamps(sources, s, unverified)
    _warn_experimental(experimental)
    ms1_tolerance = _ms1_tolerance(s, tolerances, unstamped)
    if ms1_tolerance != parameters.ms1_tolerance:
        raise ValueError(f"the ion rows were swept at MS1 {ms1_tolerance}; the parameters were fitted at "
                         f"{parameters.ms1_tolerance}")  # fmt: skip
    train = pairs.filter(pc.equal(pairs.column("role"), "train"))
    if train.num_rows == 0:
        raise ValueError("no training pairs: an offset is fitted on a run's training cells")
    member = _membership(train)
    rs = _runs(runs, s)
    checked = _check_runs(rs, identities)
    known = {a: dict(v) for a, v in parameters.meta.get("runs", {}).items()}
    groups = parameters.meta.get("groups", {})
    for a, g in groups.items():  # parameters from before the run registry held groups
        known.setdefault(a, {}).setdefault("group", g)
    _check_identity(rs, known)
    problems = _Problems(s.strict)
    work = _workdir(root, "ladder-offsets-")
    try:
        data = _project(sources, member, rs, s, work, N_G_PURITY if s.supply == "purity" else N_G, identities)
        n_fit = data.n_fit
        entries = {}
        raw = set()
        notes = []
        for fi in np.flatnonzero(data.train_fits.any(0)).tolist():
            m, k = divmod(fi, 2)  # rows of fit index m*2 + k are of runs of fold k
            try:
                _, p = parameters.resolve(data.modes[m], k)
            except KeyError as e:
                notes.append(f"{data.modes[m]} fold {k} is not scored ({e}): its cells give no offset")
                continue
            c = p.extra.get("calibration")
            if c is None or p.lam is None:
                raise ValueError(f"the parameters for {data.modes[m]!r} carry no calibration: fit them with fit_ladder")
            raw.add(float(c["raw_ppm"]))
            entries[fi] = (p.lam, c["sigma"], c["f_real"], c["f_null"])
        if raw and raw != {float(s.raw_ppm)}:
            raise ValueError(f"the parameters were calibrated on ±{sorted(raw)} ppm, not ±{s.raw_ppm}: give the same R")
        hc = _HeldOutCalibration.of(entries, n_fit)
        trace = FitTrace("ladder-offsets")
        requested = _requested(member, rs)
        mu, weight, weak = _held_out(data, rs, hc, s, trace, problems, requested=requested)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    offsets = {k: dict(v) for k, v in parameters.run_offsets.items()}
    # Every run solved, and every run asked for whose rows gave nothing: its
    # earlier offset is cleared, never kept (H2).
    seen = [r for r in range(rs.acq.size) if data.parts[r] is not None or requested[r]]
    for r in seen:
        offsets.get(rs.source[r], {}).pop(rs.analyzer[r], None)
        if not weak[r]:
            offsets.setdefault(rs.source[r], {})[rs.analyzer[r]] = float(mu[r])
        a = str(int(rs.acq[r]))
        entry = known.get(a, {})
        entry.update({"source": rs.source[r], "analyzer": rs.analyzer[r], "group": rs.group[r],
                      "fold": int(rs.fold[r]), "origin": entry.get("origin", "offsets"),
                      "identity_checked": bool(checked[int(rs.acq[r])]),
                      "held_out_weight": float(weight[r]), "weak": bool(weak[r]),
                      "offset": None if weak[r] else float(mu[r])})  # fmt: skip
        known[a] = entry
    offsets = {k: v for k, v in offsets.items() if v}
    meta = dict(parameters.meta)
    meta["runs"] = {a: known[a] for a in sorted(known, key=int) if "source" in known[a]}
    meta["weak_runs"] = sorted({v["source"] for v in meta["runs"].values() if v.get("weak")})
    meta["folds"] = {**meta.get("folds", {}), **{str(int(rs.acq[r])): int(rs.fold[r]) for r in range(rs.acq.size)}}
    meta["groups"] = {**groups, **{str(int(rs.acq[r])): rs.group[r] for r in range(rs.acq.size)}}
    meta["offsets_added"] = list(meta.get("offsets_added", [])) + [{
        "trace": trace_key(trace.table()), "ion_rows": {"stamps": stamp_keys, "unstamped": bool(unstamped),
                                                        "unverified": bool(unverified)},
        "membership": _membership_digest(member),
        "runs": {str(int(rs.acq[r])): {"source": rs.source[r], "analyzer": rs.analyzer[r],
                                       "offset": None if weak[r] else float(mu[r]), "weight": float(weight[r]),
                                       "weak": bool(weak[r])} for r in seen},
        "notes": notes, "warnings": list(problems.messages),
        # The settings that solved these offsets and judged their weakness
        # (the Claude review of PR B, L5), which may differ from the fit's.
        "settings": s.as_dict(), "code": _code_version(),
    }]  # fmt: skip
    from constellation.massspec.sweep.queries import canonical_experimental, experimental_paths_of

    # The set's mark and the rows' (D54), one sorted list (D56); a marked
    # set warns even for unmarked rows (the Claude review of PR B after the
    # PR A merge, science F2, D60).
    merged = canonical_experimental(experimental_paths_of(meta.get("experimental"), "the parameters"),
                                    experimental)  # fmt: skip
    _warn_experimental([p for p in merged if p not in experimental])
    if merged:
        meta["experimental"] = merged
    # Offsets solved on rows that record no feature version (D59) give a
    # set that records none, as fit_ladder's would (Codex's review of PR B
    # after the PR A merge, M1): the version they were solved on is known
    # only by assumption, and a scorer refuses the set (check_feature_set).
    feature_version = parameters.feature_version
    if versionless and feature_version is not None:
        problems.note(f"{versionless} ion row file(s) record no feature version: the offsets were solved on rows of "
                      "an unknown version, so the set now records none and does not score (fit offsets again on "
                      "rows that record it)")  # fmt: skip
        meta["offsets_added"][-1]["warnings"] = list(problems.messages)
        feature_version = None
    out = dataclasses.replace(parameters, run_offsets=offsets, meta=meta, feature_version=feature_version)
    return out, tuple(rs.source[r] for r in seen if weak[r])


def ladder_p0(evidence: pa.Table, null: np.ndarray | pa.Array | None = None, *, min_channels: int = 1000,
              pooled: float | None = None) -> tuple[float, str]:  # fmt: skip
    """The ladder score's chance rate p0 (§3.2) of one acquisition: Σ
    n_tight / Σ n_in_range over the ``null`` rows of ``evidence`` (a mask
    without nulls) when they hold at least ``min_channels`` channels and give
    a rate in (0, 1); else over the off-target rows (``header_match == 0``),
    on the same terms; else ``pooled``; else an error. Rows of several
    acquisitions are refused (p0 is one rate per run). Returns p0 and which
    it was (``null`` / ``off-target`` / ``pooled``)."""
    if "acquisition_id" in evidence.column_names and len(pc.unique(evidence.column("acquisition_id"))) > 1:
        raise ValueError("p0 is one rate per acquisition: give one acquisition's evidence rows")
    # Counts, whole: a null count became NaN and its rows' sums NaN, so a
    # rate fell through to the next source with no word (the Claude review
    # of PR B, L9).
    for col in ("n_tight", "n_in_range"):
        if evidence.column(col).null_count:
            raise ValueError(f"{col} has nulls: p0 is read from whole counts")
    for col in ("n_tight", "n_in_range"):
        if not pa.types.is_integer(evidence.column(col).type):
            raise ValueError(f"{col} is {evidence.column(col).type}: p0 is read from whole counts")
    n_tight = evidence.column("n_tight").to_numpy().astype(np.float64)
    n_in = evidence.column("n_in_range").to_numpy().astype(np.float64)
    # Each row's counts, not only their sums (Codex's review of PR B after
    # the PR A merge, L4): rows of n_tight 150 and −50 of 100 each summed to
    # a plausible 0.5.
    bad = (n_tight < 0) | (n_tight > n_in)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"evidence row {i}: n_tight {int(n_tight[i])} of n_in_range {int(n_in[i])}; each row needs "
                         "0 ≤ n_tight ≤ n_in_range")  # fmt: skip

    def rate(m):
        if n_in[m].sum() >= min_channels:
            p = float(n_tight[m].sum() / n_in[m].sum())
            if 0 < p < 1:
                return p
        return None

    if null is not None:
        if isinstance(null, (pa.Array, pa.ChunkedArray)):
            if null.null_count:
                raise ValueError("the null mask has nulls")
            null = null.to_numpy(zero_copy_only=False)
        m = np.asarray(null)
        if m.dtype != np.bool_:
            raise ValueError(f"the null mask is boolean flags, not {m.dtype}")
        if m.shape != n_in.shape:
            raise ValueError("the null mask must have one value per evidence row")
        p = rate(m)
        if p is not None:
            return p, "null"
    off = pc.fill_null(pc.equal(evidence.column("header_match"), 0), False).to_numpy(zero_copy_only=False)
    p = rate(off)
    if p is not None:
        return p, "off-target"
    if pooled is not None:
        if not 0 < pooled < 1:
            raise ValueError(f"a pooled p0 is a rate in (0, 1), got {pooled}")
        return float(pooled), "pooled"
    raise ValueError(f"fewer than {min_channels} null or off-target channels (or a rate of 0 or 1) and no pooled p0")
