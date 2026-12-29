"""A record of an iterative fit (ladder-evidence plan §3.2, §3.8): every
iteration's parameters and objective, and every bracketed solve's result,
residual, final bracket width and whether it ended pinned at a bracket end,
in one long table (:data:`FIT_TRACE_TABLE`) any fit in the package can write.

A :class:`FitTrace` collects rows as a fit runs; :func:`trace_key` digests a
trace in canonical order, so a parameter set can name the trace it came
from and a stage key cover it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.io.schemas import register_schema

__all__ = ["FIT_TRACE_TABLE", "FitTrace", "trace_key"]

#: One row per (fit, stage, group, iteration, parameter, index).
FIT_TRACE_TABLE: pa.Schema = pa.schema(
    [
        pa.field("fit", pa.string(), nullable=False),
        # The fit's stage ("chance", "em", "pi", ...) and the group it fits
        # (a mode and fold, a class, ...).
        pa.field("stage", pa.string(), nullable=False),
        pa.field("group", pa.string(), nullable=False),
        pa.field("iteration", pa.int32(), nullable=False),
        pa.field("parameter", pa.string(), nullable=False),
        pa.field("index", pa.int32(), nullable=False),
        pa.field("value", pa.float64(), nullable=True),
        # The objective after the iteration, and the largest relative change
        # of a parameter in it; null where they do not apply.
        pa.field("objective", pa.float64(), nullable=True),
        pa.field("max_rel_change", pa.float64(), nullable=True),
        # A bracketed solve's final Σ − target, bracket width, and whether it
        # ended within one bracket width of an end (the target unreachable).
        pa.field("residual", pa.float64(), nullable=True),
        pa.field("bracket", pa.float64(), nullable=True),
        pa.field("pinned", pa.bool_(), nullable=True),
        # On a stage's last row: whether it converged, and why it stopped.
        pa.field("converged", pa.bool_(), nullable=True),
        pa.field("stop_reason", pa.string(), nullable=True),
    ],
    metadata={b"schema_name": b"FitTraceTable", b"schema_version": b"1"},
)
register_schema("FitTraceTable", FIT_TRACE_TABLE)


def _arr(value) -> np.ndarray:
    """A parameter's values, flattened in C order (a [k, n] array is
    recorded as k·n indices)."""
    return np.asarray(value, np.float64).reshape(-1)


@dataclass
class FitTrace:
    """Rows of :data:`FIT_TRACE_TABLE` for one fit (module docstring)."""

    fit: str
    _cols: dict[str, list] = field(default_factory=lambda: {f.name: [] for f in FIT_TRACE_TABLE})

    def _add(self, stage: str, group: str, iteration: int, parameter: str, values: np.ndarray, **scalars: Any) -> None:
        n = values.size
        c = self._cols
        c["fit"] += [self.fit] * n
        c["stage"] += [stage] * n
        c["group"] += [group] * n
        c["iteration"] += [int(iteration)] * n
        c["parameter"] += [parameter] * n
        c["index"] += list(range(n))
        c["value"] += [None if np.isnan(v) else float(v) for v in values]
        for name in ("objective", "max_rel_change", "residual", "bracket", "pinned", "converged", "stop_reason"):
            v = scalars.get(name)
            if isinstance(v, np.ndarray):
                v = v.reshape(-1)
                if v.size == 1:
                    v = np.broadcast_to(v, (n,))
                elif v.size != n:
                    raise ValueError(f"{name} has {v.size} values for {n} recorded values")
                c[name] += [None if (isinstance(x, float) and np.isnan(x)) else x for x in v.tolist()]
            else:
                c[name] += [v] * n

    def record(self, stage: str, group: str, iteration: int, *, objective: float | None = None,
               max_rel_change: float | None = None, **parameters) -> None:  # fmt: skip
        """An iteration: each parameter's values, and the iteration's
        objective and largest relative change (on a row of its own,
        parameter ``"objective"``)."""
        for name, value in parameters.items():
            self._add(stage, group, iteration, name, _arr(value))
        self._add(stage, group, iteration, "objective", _arr(np.nan if objective is None else objective),
                  objective=None if objective is None else float(objective),
                  max_rel_change=None if max_rel_change is None else float(max_rel_change))  # fmt: skip

    def solve(self, stage: str, group: str, iteration: int, parameter: str, value, *, residual, bracket,
              lower: float, upper: float) -> None:  # fmt: skip
        """A bracketed solve (one or several at once): its result, the
        final Σ − target, the final bracket width, and whether it ended
        pinned (within one bracket width of ``lower`` or ``upper``)."""
        value = _arr(value)
        bracket = np.broadcast_to(_arr(bracket), value.shape).astype(np.float64)
        residual = np.broadcast_to(_arr(residual), value.shape).astype(np.float64)
        pinned = (value - lower <= bracket) | (upper - value <= bracket)
        self._add(stage, group, iteration, parameter, value, residual=residual, bracket=bracket,
                  pinned=pinned)  # fmt: skip

    def end(self, stage: str, group: str, iteration: int, *, converged: bool, stop_reason: str) -> None:
        self._add(stage, group, iteration, "end", _arr(np.nan), converged=bool(converged), stop_reason=stop_reason)

    def table(self) -> pa.Table:
        return pa.table({f.name: pa.array(self._cols[f.name], f.type) for f in FIT_TRACE_TABLE},
                        schema=FIT_TRACE_TABLE)  # fmt: skip


def trace_key(table: pa.Table) -> str:
    """A BLAKE2b digest of a trace's rows in canonical order (by fit, stage,
    group, iteration, parameter, index): the same for the same values
    however the rows were collected. A trace with two rows of one identity
    is refused (their order would decide the digest)."""
    keys = ["fit", "stage", "group", "iteration", "parameter", "index"]
    # Canonical order needs one row per identity: two rows of one identity
    # and different values sort in the order they came, and the digest of
    # one trace depended on it.
    n_ids = table.group_by(keys, use_threads=False).aggregate([]).num_rows
    if n_ids != table.num_rows:
        raise ValueError(f"a trace has {table.num_rows - n_ids} row(s) sharing a (fit, stage, group, iteration, "
                         "parameter, index) with another: its digest would depend on row order")  # fmt: skip
    t = table.select([f.name for f in FIT_TRACE_TABLE]).take(pc.sort_indices(table, [(k, "ascending") for k in keys]))
    digest = hashlib.blake2b(digest_size=16)
    for f in FIT_TRACE_TABLE:
        col = t.column(f.name)
        if pa.types.is_string(f.type):
            # Length-framed: ("a", "bc") and ("ab", "c") differ; null is −1.
            for v in col.to_pylist():
                b = b"" if v is None else v.encode()
                digest.update((-1 if v is None else len(b)).to_bytes(8, "little", signed=True) + b)
        else:
            values = col.to_numpy(zero_copy_only=False)
            mask = col.is_null().to_numpy(zero_copy_only=False)
            digest.update(np.where(mask, 0, values).astype(np.float64).tobytes())
            digest.update(np.packbits(mask).tobytes())
    return digest.hexdigest()
