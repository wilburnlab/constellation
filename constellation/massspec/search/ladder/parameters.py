"""A set of ladder parameters: one :class:`LadderParameters` per
(fragmentation mode, fold), the fallbacks between modes, and the runs'
offsets, kept as :data:`LADDER_PARAMETER_TABLE` with everything else in its
metadata and a ``core.stages`` key over all of it (ladder-evidence plan
§3.2, §3.6)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa

from constellation.massspec.search.ladder.model import (
    G_EDGES,
    INT_EDGES,
    PCT_EDGES,
    POS_EDGES,
    LadderParameters,
)
from constellation.massspec.search.ladder.schemas import LADDER_PARAMETER_TABLE

__all__ = ["ParameterSet", "mode_key", "ALL_FOLDS", "check_fold"]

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
    """A run offset (ppm): finite, and 0 without a sign (Codex's second
    re-review of PR A, G and K)."""
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"a run offset must be finite, not {x!r}")
    return v + 0.0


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
    but ``skipped`` (B's replay)."""

    params: dict[tuple[str, int], LadderParameters]
    fallbacks: dict[str, str] = field(default_factory=dict)
    run_offsets: dict[str, dict[str, float]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # The set's own copies (Codex's re-review of PR A, #6): a caller's
        # dict changed after construction would change what scores under the
        # key already taken. Each LadderParameters holds read-only arrays.
        params = {}
        for (m, f), p in dict(self.params).items():
            key = (str(m), check_fold(f, f"the fold of mode {m!r}"))
            if key in params:
                raise ValueError(f"({m}, fold {key[1]}) is given twice")
            params[key] = p
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "fallbacks", {str(k): str(v) for k, v in dict(self.fallbacks).items()})
        object.__setattr__(self, "run_offsets", {str(r): {str(a): _offset(x) for a, x in dict(v).items()}
                                                 for r, v in dict(self.run_offsets).items()})  # fmt: skip
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta)))
        if not self.params:
            raise ValueError("a parameter set needs at least one mode's parameters")
        for (m, f), p in self.params.items():
            if not isinstance(p, LadderParameters):
                raise TypeError(f"({m}, fold {f}): parameters must be LadderParameters")
        windows = {p.window_ppm for p in self.params.values()}
        gs = {p.g for p in self.params.values()}
        objectives = {p.objective for p in self.params.values()}
        if len(windows) > 1 or len(gs) > 1 or len(objectives) > 1:
            raise ValueError("every mode of a parameter set must share its window, its g and its objective")
        for mode, to in self.fallbacks.items():
            if not any(k[0] == to for k in self.params):
                raise ValueError(f"mode {mode!r} falls back to {to!r}, which has no parameters")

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
        if isinstance(entry, dict) and entry.get("status") == "skipped":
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
            if isinstance(v, dict) and v.get("source") == source and v.get("analyzer") == analyzer and "fold" in v:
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
        """Everything but the arrays, as plain data: what the metadata holds."""
        return {
            "window_ppm": float(self.window_ppm),
            "g": self.g,
            "objective": self.objective,
            "edges": {"intensity": INT_EDGES.tolist(), "percentile": PCT_EDGES.tolist(), "supply": G_EDGES.tolist(),
                      "position": POS_EDGES.tolist()},  # fmt: skip
            "mu": {f"{m}|{f}": float(p.mu) for (m, f), p in sorted(self.params.items())},
            "notes": {f"{m}|{f}": p.note for (m, f), p in sorted(self.params.items()) if p.note},
            "extra": {f"{m}|{f}": p.extra for (m, f), p in sorted(self.params.items()) if p.extra},
            "fallbacks": dict(sorted(self.fallbacks.items())),
            "run_offsets": {r: {a: float(x) for a, x in sorted(v.items())} for r, v in sorted(self.run_offsets.items())},
            "meta": self.meta,
        }

    def key(self) -> str:
        """A ``core.stages`` key over the arrays and everything else."""
        from constellation.core.stages import stage_key

        return stage_key(kind="ladder-parameters", values=_rows_digest(self._rows()),
                         describe=json.loads(json.dumps(self.describe(), default=str)))  # fmt: skip

    def snapshot(self) -> ParameterSet:
        """A copy of the set, read back from its own table: what a scorer
        holds, so nothing a caller changes afterwards reaches it (#6)."""
        return ParameterSet.from_table(self.table())

    def table(self) -> pa.Table:
        t = self._rows()
        meta = dict(t.schema.metadata or {})
        meta[_META_KEY] = json.dumps(self.describe(), default=str, sort_keys=True).encode()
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
        a window, a fallback or a run offset edited in the description)."""
        meta = table.schema.metadata or {}
        raw = meta.get(_META_KEY)
        if raw is None:
            raise ValueError("not a ladder parameter table: its metadata has no parameter description")
        version = meta.get(b"schema_version")
        if version != LADDER_PARAMETER_TABLE.metadata[b"schema_version"]:
            raise ValueError(f"a ladder parameter table of schema version {version!r}; this code reads "
                             f"{LADDER_PARAMETER_TABLE.metadata[b'schema_version']!r}")  # fmt: skip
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
                mu=float(d["mu"][k]), sigma=vals["sigma"], window_ppm=float(d["window_ppm"]), g=d["g"],
                objective=d["objective"], lam=vals.get("lam"), note=d.get("notes", {}).get(k, ""),
                extra=d.get("extra", {}).get(k, {}),
            )  # fmt: skip
        out = cls(params=params, fallbacks=dict(d.get("fallbacks", {})),
                  run_offsets={r: {a: float(x) for a, x in v.items()} for r, v in d.get("run_offsets", {}).items()},
                  meta=d.get("meta", {}))  # fmt: skip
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


def _rows_digest(t: pa.Table) -> str:
    """BLAKE2b of a parameter table's rows: every value, its mode, fold,
    parameter and index, in the table's canonical order."""
    digest = hashlib.blake2b(t.column("value").to_numpy().tobytes(), digest_size=16)
    for name in ("mode", "parameter"):
        digest.update("\x00".join(t.column(name).to_pylist()).encode())
    digest.update(t.column("fold").to_numpy().tobytes())
    digest.update(t.column("index").to_numpy().tobytes())
    return digest.hexdigest()
