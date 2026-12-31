"""A set of ladder parameters: one :class:`LadderParameters` per
(fragmentation mode, fold), the fallbacks between modes, and the runs'
offsets, kept as :data:`LADDER_PARAMETER_TABLE` with everything else in its
metadata and a ``core.stages`` key over all of it (ladder-evidence plan
§3.2, §3.6)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any
from collections.abc import Mapping

import numpy as np
import pyarrow as pa

from constellation.massspec.search.ladder.model import (
    G_EDGES,
    INT_EDGES,
    PCT_EDGES,
    POS_EDGES,
    LadderParameters,
    check_number,
    freeze_json,
    thaw_json,
)
from constellation.massspec.search.ladder.schemas import LADDER_PARAMETER_TABLE

__all__ = ["ParameterSet", "mode_key", "ALL_FOLDS", "check_fold", "check_ms1_tolerance", "DEFAULT_MS1_TOLERANCE"]

#: The fold of parameters fitted on every fold, which score any pair.
ALL_FOLDS = -1
_ARRAYS = ("a", "beta", "kappa", "f_real", "f_null", "sigma", "lam")
_META_KEY = b"x.massspec.ladder.parameters"
#: The digest of a table's rows (Codex's re-review of PR A, #2): a table
#: that lost a group, an array (``lam`` is optional, so its loss passed) or a
#: value is refused, not read as another set.
_DIGEST_KEY = b"x.massspec.ladder.parameters.digest"
#: The set's whole key (:meth:`ParameterSet.key`), over its rows and its
#: description (Codex's second re-review of PR A, G: the rows digest missed
#: a description edited, a window of 20 read as 5, or fallbacks or offsets
#: dropped).
_KEY_KEY = b"x.massspec.ladder.parameters.key"
#: The largest fold (the parameter table stores folds as int8).
MAX_FOLD = 127


def check_fold(value, what: str = "fold") -> int:
    """A fold, exactly: an integer (not a bool, not a float however near
    one), ``ALL_FOLDS`` (-1) or 0..:data:`MAX_FOLD` (Codex's second
    re-review of PR A, E: 1.5 and True were read as fold 1, -1.1 as pooled,
    and 128 failed only when written)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} must be an integer (ALL_FOLDS = {ALL_FOLDS}, or 0..{MAX_FOLD}), not {value!r}")
    v = int(value)
    if v != ALL_FOLDS and not 0 <= v <= MAX_FOLD:
        raise ValueError(f"{what} {v}: a fold is 0..{MAX_FOLD}, or ALL_FOLDS ({ALL_FOLDS}) for pooled parameters")
    return v


def _offset(x) -> float:
    """A run offset (ppm): a finite number (not a bool or a string, D43),
    and 0 without a sign (Codex's second re-review of PR A, G and K)."""
    return check_number("a run offset", x)


#: The MS1 tolerance of a purity g when none is given: the ladder preset's.
DEFAULT_MS1_TOLERANCE = (10.0, "ppm")


def check_ms1_tolerance(value) -> tuple[float, str]:
    """An MS1 tolerance, exactly: (a finite positive number, "ppm" or "Da")
    (Codex's re-review of PR A, #8: NaN and −1 ppm read every purity as
    unknown). The one check, for a parameter set's and a sweep's alike."""
    try:
        v, unit = value
    except (TypeError, ValueError):
        raise ValueError(f"an MS1 tolerance is (value, unit), not {value!r}") from None
    v = check_number("the MS1 tolerance", v, positive=True)
    if not isinstance(unit, str) or unit not in ("ppm", "Da"):
        raise ValueError(f"the MS1 tolerance is in ppm or Da, not {unit!r}")
    return v, unit


def mode_key(mode) -> str:
    """A fragmentation mode as the parameter table spells it:
    ``analyzer/activation/energy`` (``FTMS/HCD/28``)."""
    return f"{mode.analyzer}/{mode.activation}/{int(mode.energy)}"


@dataclass(frozen=True)
class ParameterSet:
    """Parameters by (mode key, fold); ``fallbacks`` maps a mode key to the
    mode whose parameters it takes (the fit's < 500 training pairs rule);
    ``run_offsets`` maps a run (``sweep.engine.run_identity``) to its μ_run
    per analyzer (ppm); ``meta`` is the provenance, an open block, JSON,
    inside the key (Codex's review of PR A, M3). A fitted set
    (``fit.fit_ladder``, PR B) writes its code version, settings, the
    trace's key, the membership digest, the stamps of the ion rows it read
    (raw R among them), the fold rule, the folds, the groups and the runs;
    the pilot's frozen set (``fit_pilot``, the parity fixture) says what it
    was frozen from. A hand-made set may hold none: scoring reads no meta
    but ``skipped`` (B's replay).

    ``ms1_tolerance`` is the MS1 tolerance (value, "ppm" or "Da") a purity
    g was fitted at, :data:`DEFAULT_MS1_TOLERANCE` when not given: part of
    the key, and a sweep at another is refused (plan §3.7, D44: 10 and 30
    ppm gave purity bins 0 and 2 under one key). A scan g has none.

    ``feature_version`` is the ladder feature version (``scorer.
    FEATURE_SET["version"]``) of the rows the set was fitted on: part of the
    key when given, and a scorer of another version refuses the set (the
    Claude review of PR A after the §1.3 merge, F6, D53: a set fitted on v4
    rows scored v5 features under an unchanged key). None, the default, is
    a set that records none (the pilot's frozen parity set, a hand-made
    set), which scores under any version; its key is as before.

    A set cannot be changed once made (D40): its mappings are read-only,
    its provenance frozen JSON (``freeze_json``), its parameters' arrays
    frozen; a pickled copy is rebuilt through the constructor and checked
    again. Its key is taken once."""

    params: Mapping[tuple[str, int], LadderParameters]
    fallbacks: Mapping[str, str] = field(default_factory=dict)
    run_offsets: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)
    ms1_tolerance: tuple[float, str] | None = None
    feature_version: int | None = None
    _key: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # The set's own copies, read-only (Codex's re-review of PR A, #6,
        # and its second re-review, B: a mode replaced through the
        # snapshot's dict changed E under the key; D40).
        params = {}
        for (m, f), p in dict(self.params).items():
            key = (str(m), check_fold(f, f"the fold of mode {m!r}"))
            if key in params:
                raise ValueError(f"({m}, fold {key[1]}) is given twice")
            params[key] = p
        object.__setattr__(self, "params", MappingProxyType(params))
        object.__setattr__(self, "fallbacks",
                           MappingProxyType({str(k): str(v) for k, v in dict(self.fallbacks).items()}))  # fmt: skip
        object.__setattr__(self, "run_offsets", MappingProxyType(
            {str(r): MappingProxyType({str(a): _offset(x) for a, x in dict(v).items()})
             for r, v in dict(self.run_offsets).items()}))  # fmt: skip
        object.__setattr__(self, "meta", freeze_json(self.meta, "ParameterSet.meta"))
        if not self.params:
            raise ValueError("a parameter set needs at least one mode's parameters")
        for (m, f), p in self.params.items():
            if not isinstance(p, LadderParameters):
                raise TypeError(f"({m}, fold {f}): parameters must be LadderParameters")
        g = next(iter(self.params.values())).g
        if g == "purity":
            tol = DEFAULT_MS1_TOLERANCE if self.ms1_tolerance is None else self.ms1_tolerance
            object.__setattr__(self, "ms1_tolerance", check_ms1_tolerance(tol))
        elif self.ms1_tolerance is not None:
            raise ValueError("a scan g reads no MS1: a parameter set of one has no MS1 tolerance")
        fv = self.feature_version
        if fv is not None:
            if isinstance(fv, (bool, np.bool_)) or not isinstance(fv, (int, np.integer)) or int(fv) < 1:
                raise ValueError(f"a parameter set's feature_version is a positive whole number or None, not {fv!r}")
            object.__setattr__(self, "feature_version", int(fv))
        self.check()

    def check(self) -> None:
        """The set's invariants: every mode's own (``LadderParameters.
        check``), one window, g and objective for every mode, fallbacks to
        modes it holds, read-only mappings. Checked when the set is made and
        again by a reducer before every batch (D40: a mode of another window
        replaced through the snapshot moved E under an unchanged key, which
        describes the window once because every mode shares it)."""
        if not isinstance(self.params, MappingProxyType) or not isinstance(self.fallbacks, MappingProxyType) or \
                not isinstance(self.run_offsets, MappingProxyType):  # fmt: skip
            raise ValueError("a parameter set's mappings are read-only; this one's were replaced")
        for p in self.params.values():
            p.check()
        windows = {p.window_ppm for p in self.params.values()}
        gs = {p.g for p in self.params.values()}
        objectives = {p.objective for p in self.params.values()}
        if len(windows) > 1 or len(gs) > 1 or len(objectives) > 1:
            raise ValueError("every mode of a parameter set must share its window, its g and its objective")
        for mode, to in self.fallbacks.items():
            if not any(k[0] == to for k in self.params):
                raise ValueError(f"mode {mode!r} falls back to {to!r}, which has no parameters")
        if (self.g == "purity") != (self.ms1_tolerance is not None):
            raise ValueError("a purity g's parameter set records its MS1 tolerance, and only it")

    def __reduce__(self):
        # Through the constructor (D40): a worker's copy is frozen and
        # checked as the original; a protocol-4 pickle no longer leaves it
        # writable (Codex's second re-review of PR A, B).
        return (_rebuild_set, (dict(self.params), dict(self.fallbacks),
                               {r: dict(v) for r, v in self.run_offsets.items()}, thaw_json(self.meta),
                               self.ms1_tolerance, self.feature_version))  # fmt: skip

    @property
    def window_ppm(self) -> float:
        return next(iter(self.params.values())).window_ppm

    @property
    def g(self) -> str:
        return next(iter(self.params.values())).g

    @property
    def objective(self) -> str:
        return next(iter(self.params.values())).objective

    def resolve(self, mode: str | None, fold: int = ALL_FOLDS) -> tuple[str, LadderParameters]:
        """The parameters that score a pair of ``mode`` in ``fold``: the
        first of the mode itself, its fallback (``fallbacks[mode]``) and the
        fallback of every other mode (``fallbacks["*"]``, which also scores a
        scan whose mode is unknown: ``mode`` None or ``"*"``) that has
        parameters stored under ``fold`` exactly.

        Cross-fitting and deployment are kept apart (Codex's re-review of PR
        A, #3): a held-out fold k (≥ 0) is scored only by parameters fitted
        without it, those stored under k, its whole chain searched within k;
        never by pooled parameters (``ALL_FOLDS``), which were fitted on k
        too. Pooled parameters score only when asked for, ``fold`` =
        ``ALL_FOLDS`` (deployment), and then only pooled ones. Raises for a
        mode with none in the fold."""
        mode = "*" if mode is None else str(mode)
        fold = check_fold(fold)
        # A (mode, fold) the fit skipped is not scored by anything else: no
        # fallback stands in for it (Codex's re-review of PR B, #7).
        entry = (self.meta.get("plan") or {}).get(f"{mode}|{fold}")
        if isinstance(entry, Mapping) and entry.get("status") == "skipped":
            raise KeyError(f"the fit skipped mode {mode!r} in fold {fold} ({entry.get('reason') or 'no reason given'}): "
                           "its pairs cannot be scored by these parameters")  # fmt: skip
        chain = [mode, self.fallbacks.get(mode), self.fallbacks.get("*") if mode != "*" else None]
        seen = []
        for to in chain:
            if to is None or to in seen:
                continue
            seen.append(to)
            if (to, fold) in self.params:
                return to, self.params[(to, fold)]
        known = sorted({k[0] for k in self.params})
        if not any(any(k[0] == m for k in self.params) for m in seen):
            raise KeyError(f"no ladder parameters for mode {mode!r} and no fallback for it (modes: {known})")
        folds = sorted({f for m, f in self.params if m in seen})
        if fold != ALL_FOLDS and ALL_FOLDS in folds:
            raise KeyError(f"no ladder parameters for mode {mode!r} (or its fallbacks {seen[1:]}) held out of fold "
                           f"{fold}: its pooled parameters were fitted on every fold, fold {fold} among them; score "
                           f"with fold=ALL_FOLDS to deploy them")  # fmt: skip
        if fold == ALL_FOLDS:
            raise KeyError(f"no pooled ladder parameters for mode {mode!r} (or its fallbacks {seen[1:]}): these were "
                           f"fitted per fold ({folds}); give the fold the run's pairs are held out of")  # fmt: skip
        raise KeyError(f"no ladder parameters for mode {mode!r} (or its fallbacks {seen[1:]}) in fold {fold}")

    def run_fold(self, source: str | None, analyzer: str | None) -> int | None:
        """The fold of a run the parameters know (``meta["runs"]``, by its
        source and analyzer), whose pairs only the parameters stored under
        that fold may score; None for a run they do not know."""
        for v in (self.meta.get("runs") or {}).values():
            if isinstance(v, Mapping) and v.get("source") == source and v.get("analyzer") == analyzer and "fold" in v:
                return int(v["fold"])
        return None

    def scoring_fold(self, fold: int, source: str | None, analyzer: str | None) -> int:
        """The fold a run's pairs are scored in (Codex's re-review of PR B,
        #6): a run the parameters know is in its own fold, which ``fold``
        (``ALL_FOLDS`` asks for it) must not contradict, since another fold's
        parameters were trained on the run. A run they do not know is scored
        in ``fold``; parameters fitted per fold have none for ``ALL_FOLDS``,
        so such a run needs a fold given or its offset added (``fit_offsets``).
        With :meth:`resolve`'s strict folds (D28) a known run's pairs never
        reach pooled parameters, which were fitted on it, even when
        deployment (``ALL_FOLDS``) is asked for."""
        fold = check_fold(fold)
        known = self.run_fold(source, analyzer)
        if known is None:
            if fold == ALL_FOLDS and self.meta.get("runs") and not any(f == ALL_FOLDS for _, f in self.params):
                raise ValueError(f"run {source!r} ({analyzer}) is unknown to these parameters, fitted per fold: give "
                                 "the fold it is scored in, or add the run with fit_offsets")  # fmt: skip
            return fold
        if fold != ALL_FOLDS and fold != known:
            raise ValueError(f"run {source!r} ({analyzer}) is in fold {known}: fold {fold}'s parameters were trained "
                             "on it, so its pairs are scored in fold {known} only".replace("{known}", str(known)))  # fmt: skip
        return known

    def offset(self, run: str | None, analyzer: str | None) -> float | None:
        if run is None or analyzer is None:
            return None
        return self.run_offsets.get(run, {}).get(analyzer)

    # ── the table ──
    def describe(self) -> dict[str, Any]:
        """Everything but the arrays, as plain data: what the metadata holds.
        The window, g and objective once, since every mode shares them
        (:meth:`check`); a purity g's MS1 tolerance (D44)."""
        out = {
            "window_ppm": float(self.window_ppm),
            "g": self.g,
            "objective": self.objective,
            "edges": {"intensity": INT_EDGES.tolist(), "percentile": PCT_EDGES.tolist(), "supply": G_EDGES.tolist(),
                      "position": POS_EDGES.tolist()},  # fmt: skip
            "mu": {f"{m}|{f}": float(p.mu) for (m, f), p in sorted(self.params.items())},
            "notes": {f"{m}|{f}": p.note for (m, f), p in sorted(self.params.items()) if p.note},
            "extra": {f"{m}|{f}": thaw_json(p.extra) for (m, f), p in sorted(self.params.items()) if p.extra},
            "fallbacks": dict(sorted(self.fallbacks.items())),
            "run_offsets": {r: {a: float(x) for a, x in sorted(v.items())} for r, v in sorted(self.run_offsets.items())},
            "meta": thaw_json(self.meta),
        }
        if self.ms1_tolerance is not None:
            out["ms1_tolerance"] = list(self.ms1_tolerance)
        # Only when recorded, so a set that records none (the pilot's) keeps
        # its key (F6).
        if self.feature_version is not None:
            out["feature_version"] = self.feature_version
        return out

    def key(self) -> str:
        """A ``core.stages`` key over the arrays and everything else, taken
        once (the set cannot change; D40). Canonical (D41): zeros without a
        sign, provenance as exact JSON (an array whole, never its truncated
        print), keys sorted."""
        if self._key is None:
            from constellation.core.stages import stage_key

            describe = json.loads(json.dumps(self.describe(), sort_keys=True))
            object.__setattr__(self, "_key", stage_key(kind="ladder-parameters", values=_rows_digest(self._rows()),
                                                       describe=describe))  # fmt: skip
        return self._key

    def snapshot(self) -> ParameterSet:
        """A copy of the set, read back from its own table: what a scorer
        holds, so nothing a caller changes afterwards reaches it (#6)."""
        return ParameterSet.from_table(self.table())

    def table(self) -> pa.Table:
        t = self._rows()
        meta = dict(t.schema.metadata or {})
        meta[_META_KEY] = json.dumps(self.describe(), sort_keys=True).encode()
        meta[_DIGEST_KEY] = _rows_digest(t).encode()
        meta[_KEY_KEY] = self.key().encode()
        return t.replace_schema_metadata(meta)

    def _rows(self) -> pa.Table:
        modes, folds, names, index, values = [], [], [], [], []
        for (m, f), p in sorted(self.params.items()):
            for name in _ARRAYS:
                arr = getattr(p, name)
                if arr is None:
                    continue
                arr = np.asarray(arr, np.float64)
                modes += [m] * arr.size
                folds += [f] * arr.size
                names += [name] * arr.size
                index.append(np.arange(arr.size, dtype=np.int32))
                values.append(arr)
        t = pa.table(
            {
                "mode": pa.array(modes, pa.string()),
                "fold": pa.array(np.asarray(folds, np.int8)),
                "parameter": pa.array(names, pa.string()),
                "index": pa.array(np.concatenate(index) if index else np.empty(0, np.int32)),
                "value": pa.array(np.concatenate(values) if values else np.empty(0)),
            },
            schema=LADDER_PARAMETER_TABLE,
        )
        return t

    @classmethod
    def from_table(cls, table: pa.Table) -> ParameterSet:
        """The set a :meth:`table` holds. Refused (Codex's review of PR A,
        M3, and its re-review, #2): another schema version; columns of other
        types or holding nulls (a float index of 0.7 was truncated to 0);
        edges other than this code's (a model binned otherwise would be read
        as this one); a row given twice, an array with an index missing or
        one it has no name for; groups other than those the description
        names (a group removed whole was read as a fallback's); and rows
        whose digest is not the one written (an optional array lost); and a
        set whose whole key is not the one written (its second re-review, G:
        a window, a fallback or a run offset edited in the description). Its
        scalars reach the checks as written, never through ``float()`` first
        (Codex's third review of PR A, L2: ``false`` and ``"20"`` were read
        as 0 and 20 under the written key)."""
        meta = table.schema.metadata or {}
        raw = meta.get(_META_KEY)
        if raw is None:
            raise ValueError("not a ladder parameter table: its metadata has no parameter description")
        version = meta.get(b"schema_version")
        if version not in (LADDER_PARAMETER_TABLE.metadata[b"schema_version"], b"3"):
            raise ValueError(f"a ladder parameter table of schema version {version!r}; this code reads "
                             f"{LADDER_PARAMETER_TABLE.metadata[b'schema_version']!r}")  # fmt: skip
        if version == b"3" and (json.loads(raw).get("meta") or {}).get("fit") == "production":
            # v4 (D55): a production fit's table is of a fit that records
            # the feature version of its rows (D53, D54). A v3 production
            # table is of a fit before them, of rows of version 3 or 4,
            # whose parameters would score this code's features unrefused
            # where the description says nothing; the pilot's and a hand-
            # built set's v3 tables are read as before.
            raise ValueError("a production ladder parameter table of schema version 3 was fitted before fits recorded "
                             "the feature version of their rows (D55): fit the parameters again on ion rows of this "
                             "version")  # fmt: skip
        for f in LADDER_PARAMETER_TABLE:
            if f.name not in table.column_names:
                raise ValueError(f"a ladder parameter table needs the column {f.name!r}")
            got = table.schema.field(f.name).type
            if got != f.type:
                raise ValueError(f"a ladder parameter table's {f.name!r} is {got}, not {f.type}")
            if table.column(f.name).null_count:
                raise ValueError(f"a ladder parameter table's {f.name!r} holds nulls")
        d = json.loads(raw)
        ours = {"intensity": INT_EDGES.tolist(), "percentile": PCT_EDGES.tolist(), "supply": G_EDGES.tolist(),
                "position": POS_EDGES.tolist()}  # fmt: skip
        if d.get("edges") != ours:
            raise ValueError(f"the table's bin edges {d.get('edges')} are not this code's {ours}: its parameters "
                             "were fitted on other bins")  # fmt: skip
        rows = table.to_pydict()
        arrays: dict[tuple[str, int], dict[str, dict[int, float]]] = {}
        for m, f, name, i, v in zip(rows["mode"], rows["fold"], rows["parameter"], rows["index"], rows["value"],
                                    strict=True):  # fmt: skip
            if name not in _ARRAYS:
                raise ValueError(f"the table names an unknown parameter {name!r} ({m}, fold {f})")
            got = arrays.setdefault((m, int(f)), {}).setdefault(name, {})
            if int(i) in got:
                raise ValueError(f"the table gives {name}[{i}] of ({m}, fold {f}) twice")
            got[int(i)] = float(v)
        named = set((d.get("mu") or {}).keys())
        present = {f"{m}|{f}" for m, f in arrays}
        if named != present:
            lost, extra = sorted(named - present), sorted(present - named)
            raise ValueError(f"the table's groups are not those its description names: missing {lost}, unnamed "
                             f"{extra}")  # fmt: skip
        params = {}
        for (m, f), by_name in arrays.items():
            for name, by_index in by_name.items():
                if sorted(by_index) != list(range(len(by_index))):
                    raise ValueError(f"the table's {name} of ({m}, fold {f}) misses indices")
            missing = [n for n in _ARRAYS if n != "lam" and n not in by_name]
            if missing:
                raise ValueError(f"the table's ({m}, fold {f}) has no {', '.join(missing)}")
            vals = {name: np.array([by_name[name][i] for i in range(len(by_name[name]))]) for name in by_name}
            k = f"{m}|{f}"
            params[(m, f)] = LadderParameters(
                a=vals["a"], beta=vals["beta"], kappa=vals["kappa"], f_real=vals["f_real"], f_null=vals["f_null"],
                mu=d["mu"][k], sigma=vals["sigma"], window_ppm=d["window_ppm"], g=d["g"],
                objective=d["objective"], lam=vals.get("lam"), note=d.get("notes", {}).get(k, ""),
                extra=d.get("extra", {}).get(k, {}),
            )  # fmt: skip
        tol = d.get("ms1_tolerance")
        out = cls(params=params, fallbacks=dict(d.get("fallbacks", {})),
                  run_offsets={r: dict(v) for r, v in d.get("run_offsets", {}).items()},
                  meta=d.get("meta", {}), ms1_tolerance=None if tol is None else tuple(tol),
                  feature_version=d.get("feature_version"))  # fmt: skip
        want = meta.get(_DIGEST_KEY)
        if want is None:
            raise ValueError("a ladder parameter table without the digest of its rows cannot be checked whole")
        if _rows_digest(out._rows()).encode() != want:
            raise ValueError("the table's rows are not the ones written (their digest differs): a group, an array "
                             "or a value was lost or changed")  # fmt: skip
        key = meta.get(_KEY_KEY)
        if key is None:
            raise ValueError("a ladder parameter table without its key cannot be checked whole")
        if out.key().encode() != key:
            raise ValueError("the table's parameters are not the ones written (their key differs): its description "
                             "(a window, the fallbacks, the run offsets, the provenance) was changed")  # fmt: skip
        return out

    def save(self, path) -> None:
        import pyarrow.parquet as pq

        pq.write_table(self.table(), path)

    @classmethod
    def load(cls, path) -> ParameterSet:
        import pyarrow.parquet as pq

        return cls.from_table(pq.read_table(path))


def _rebuild_set(params, fallbacks, run_offsets, meta, ms1_tolerance, feature_version=None) -> ParameterSet:
    return ParameterSet(params, fallbacks, run_offsets, meta, ms1_tolerance, feature_version)


def _rows_digest(t: pa.Table) -> str:
    """BLAKE2b of a parameter table's rows: every value, its mode, fold,
    parameter and index, in the table's canonical order."""
    digest = hashlib.blake2b(t.column("value").to_numpy().tobytes(), digest_size=16)
    for name in ("mode", "parameter"):
        digest.update("\x00".join(t.column(name).to_pylist()).encode())
    digest.update(t.column("fold").to_numpy().tobytes())
    digest.update(t.column("index").to_numpy().tobytes())
    return digest.hexdigest()
