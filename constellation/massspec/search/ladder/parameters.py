"""A set of ladder parameters: one :class:`LadderParameters` per
(fragmentation mode, fold), the fallbacks between modes, and the runs'
offsets, kept as :data:`LADDER_PARAMETER_TABLE` with everything else in its
metadata and a ``core.stages`` key over all of it (ladder-evidence plan
§3.2, §3.6)."""

from __future__ import annotations

import json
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

__all__ = ["ParameterSet", "mode_key", "ALL_FOLDS"]

#: The fold of parameters fitted on every fold, which score any pair.
ALL_FOLDS = -1
_ARRAYS = ("a", "beta", "kappa", "f_real", "f_null", "sigma", "lam")
_META_KEY = b"x.massspec.ladder.parameters"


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
        if not self.params:
            raise ValueError("a parameter set needs at least one mode's parameters")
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
        """The parameters that score a pair of ``mode`` in ``fold``. The
        candidates, in order: the mode itself, its fallback
        (``fallbacks[mode]``), the fallback of every other mode
        (``fallbacks["*"]``, which also scores a scan whose mode is unknown:
        ``mode`` None or ``"*"``); the first with parameters for the fold
        (fitted on the other), else for every fold, is taken. The fold is
        resolved per candidate (Codex's review of PR A, M1): a mode fitted
        in one fold only borrows its fallback's in the other. Raises for a
        mode with none of them."""
        mode = "*" if mode is None else str(mode)
        fold = int(fold)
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
            for f in (fold, ALL_FOLDS):
                if (to, f) in self.params:
                    return to, self.params[(to, f)]
        known = sorted({k[0] for k in self.params})
        if not any(any(k[0] == m for k in self.params) for m in seen):
            raise KeyError(f"no ladder parameters for mode {mode!r} and no fallback for it (modes: {known})")
        raise KeyError(f"no ladder parameters for mode {mode!r} (or its fallbacks {seen[1:]}) in fold {fold} nor "
                       f"for every fold")  # fmt: skip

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
        so such a run needs a fold given or its offset added (``fit_offsets``)."""
        fold = int(fold)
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

        t = self.table()
        values = t.column("value").to_numpy()
        import hashlib

        digest = hashlib.blake2b(values.tobytes(), digest_size=16)
        for name in ("mode", "parameter"):
            digest.update("\x00".join(t.column(name).to_pylist()).encode())
        digest.update(t.column("fold").to_numpy().tobytes())
        digest.update(t.column("index").to_numpy().tobytes())
        return stage_key(kind="ladder-parameters", values=digest.hexdigest(),
                         describe=json.loads(json.dumps(self.describe(), default=str)))  # fmt: skip

    def table(self) -> pa.Table:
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
        meta = dict(t.schema.metadata or {})
        meta[_META_KEY] = json.dumps(self.describe(), default=str, sort_keys=True).encode()
        return t.replace_schema_metadata(meta)

    @classmethod
    def from_table(cls, table: pa.Table) -> ParameterSet:
        """The set a :meth:`table` holds. Refused (Codex's review of PR A,
        M3): another schema version, edges other than this code's (a model
        binned otherwise would be read as this one), a row given twice, and
        an array with an index missing or one it has no name for."""
        meta = table.schema.metadata or {}
        raw = meta.get(_META_KEY)
        if raw is None:
            raise ValueError("not a ladder parameter table: its metadata has no parameter description")
        version = meta.get(b"schema_version")
        if version != LADDER_PARAMETER_TABLE.metadata[b"schema_version"]:
            raise ValueError(f"a ladder parameter table of schema version {version!r}; this code reads "
                             f"{LADDER_PARAMETER_TABLE.metadata[b'schema_version']!r}")  # fmt: skip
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
        return cls(params=params, fallbacks=dict(d.get("fallbacks", {})),
                   run_offsets={r: {a: float(x) for a, x in v.items()} for r, v in d.get("run_offsets", {}).items()},
                   meta=d.get("meta", {}))  # fmt: skip

    def save(self, path) -> None:
        import pyarrow.parquet as pq

        pq.write_table(self.table(), path)

    @classmethod
    def load(cls, path) -> ParameterSet:
        import pyarrow.parquet as pq

        return cls.from_table(pq.read_table(path))
