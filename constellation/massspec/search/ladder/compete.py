"""Competition per spectrum (ladder-evidence plan §3.5, §3.10): every
eligible candidate of a spectrum scored with E, ranked, and given margins
over its best alternatives, exactly across the sweep's partitions.

**Pass 1** (:class:`LadderCompetitor`, a sweep reducer). Each reduce call
is a partition, and a query belongs to one partition (the sweep reduces a
query whole). Per scan it keeps:
- its top K candidates by E;
- the best member of each of its two best identity families;
- its best decoy;
and it counts the candidates and decoys it scored, and names the queries it
scored (``ladder_scored_queries``: what proves the partitions disjoint, the
counts' precondition; Codex's review of PR C, M3). Order: E descending,
then precursor id (a null one after every value), target id and query
ascending, so every tie breaks the same way in every partition and layout.

**The merge** (:func:`merge_partials`) groups the partitions' rows by scan:
- the global top K is exact, because each partition kept its own top K;
- the two best identity families are exact: a family among the global two
  best is among the two best of the partition holding its best member
  (only the global best can rank above it there);
- so the identity margin of every top-K candidate, E minus the best E of
  another identity family (targets and decoys alike), is exact;
- the best decoy is exact.
Keeping is associative (the keep of kept partitions is the keep of their
union), so the driver merges the partitions as a stream, part by part, held
to about the result's own size (H2). A candidate with no other identity
family at its scan gets a null margin and the reason ``none eligible``.

**Pass 2** (:class:`LadderLocalizer`, optional) sweeps the members of the
top-K candidates' identity families again, on the pass-1 plan narrowed to
them (``QueryPlan.take``, so every query keeps its pass-1 number: H1), and
keeps, per requested (scan, identity family), the best member of each of
its two best localization families: by the same argument, exactly what
:func:`localize` needs to give each candidate its localization margin, E
minus the best E of a member of its identity family with another
localization family at the same scan. Positional isomers share a precursor
mass, so pass 1 scored them too; pass 2 exists because a partition need not
have kept them. It writes ion rows for the rank-1 candidates only
(``ladder_leader_ions``).

Families come from ``library.families.peptide_families`` (§2), joined to
targets by ``peptide_id``. A target without a family is refused, and so is
a family table whose identity family holds targets and decoys or whose
localization family spans identities.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.chem.elements import PROTON_MASS
from constellation.massspec.library.families import check_family_population
from constellation.massspec.search.ladder.evidence import LadderContext, ladder_cells
from constellation.massspec.search.ladder.schemas import (
    LADDER_CANDIDATE_TABLE,
    LADDER_ION_TABLE,
    LADDER_PARTIAL_TABLE,
    LADDER_SCAN_COUNT_TABLE,
    LADDER_SCORED_QUERY_TABLE,
)
from constellation.massspec.search.ladder.scorer import (
    _check_max_queries,
    _chunks,
    _co_isolation,
    _evidence_rows,
    _ion_rows,
    _check_unchanged,
    _ladder_run,
    _ladder_setup,
    _plan_digest,
    check_population,
    check_sweep,
)

__all__ = [
    "Competition",
    "FamilyIndex",
    "LadderCompetitor",
    "LadderLocalizer",
    "compete_ladder",
    "localize",
    "merge_partials",
]

_PAIR = np.dtype([("a", "<i8"), ("b", "<i8")])


def _pairs(a, b) -> np.ndarray:
    """``(a, b)`` as one structured key per row (sorted and searched as
    tuples)."""
    a = np.asarray(a, np.int64)
    out = np.empty(a.size, _PAIR)
    out["a"] = a
    out["b"] = np.asarray(b, np.int64)
    return out


def _isin_sorted(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    """Whether each of ``keys`` is in ``sorted_keys`` (ascending)."""
    if not keys.size or not sorted_keys.size:
        return np.zeros(keys.size, bool)
    at = np.searchsorted(sorted_keys, keys)
    ok = at < sorted_keys.size
    ok[ok] = sorted_keys[at[ok]] == keys[ok]
    return ok


def _check_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be an integer >= 1; got {k!r}")
    return int(k)


@dataclass(frozen=True)
class FamilyIndex:
    """Each target's identity and localization family, by ``target_id``."""

    target_id: np.ndarray
    identity: np.ndarray
    localization: np.ndarray

    @classmethod
    def of(cls, targets: pa.Table, families: pa.Table) -> FamilyIndex:
        """Join ``targets`` (``target_id``, ``peptide_id``, ``is_decoy``) to
        ``families`` (``PEPTIDE_FAMILY_TABLE``) by ``peptide_id``, refusing
        what would merge a decoy into a target's family or make a false
        rival (Codex's review of PR C, M7): a null family, an identity
        family of targets and decoys, a localization family in two
        identity families."""
        for name in ("target_id", "peptide_id"):
            if name not in targets.column_names or targets.column(name).null_count:
                raise ValueError(f"every competing target needs a {name}: its family is its peptide's")
        for name in ("peptide_id", "identity_family", "localization_family"):
            if name not in families.column_names:
                raise ValueError(f"the families table has no {name!r} column")
            if families.column(name).null_count:
                raise ValueError(f"the families table has a null {name}: every peptide has a family of its own")
        pid = np.asarray(families.column("peptide_id").to_numpy(), np.int64)
        if np.unique(pid).size != pid.size:
            raise ValueError("the families table names a peptide twice")
        order = np.argsort(pid, kind="stable")
        pid = pid[order]
        want = np.asarray(targets.column("peptide_id").to_numpy(), np.int64)
        at = np.searchsorted(pid, want)
        ok = at < pid.size
        ok[ok] = pid[at[ok]] == want[ok]
        if not ok.all():
            missing = np.unique(want[~ok])[:5].tolist()
            raise ValueError(f"targets of peptides with no family (e.g. {missing}): compute the families of the "
                             f"library the targets came from")  # fmt: skip
        tid = np.asarray(targets.column("target_id").to_numpy(), np.int64)
        if np.unique(tid).size != tid.size:
            raise ValueError("targets name a target_id twice")
        ident = np.asarray(families.column("identity_family").to_numpy(), np.int64)[order][at]
        loc = np.asarray(families.column("localization_family").to_numpy(), np.int64)[order][at]
        if "is_decoy" in targets.column_names:
            if targets.column("is_decoy").null_count:
                raise ValueError("a competing target's is_decoy is null")
            decoy = targets.column("is_decoy").to_numpy(zero_copy_only=False).astype(np.int64)
            fam = np.unique(_pairs(ident, decoy))["a"]
            if fam.size and (fam[1:] == fam[:-1]).any():
                bad = fam[1:][fam[1:] == fam[:-1]][:3].tolist()
                raise ValueError(f"identity families of targets and decoys alike (e.g. {bad}): a decoy is a family of "
                                 f"its own, or its margin is no target-decoy competition")  # fmt: skip
        lf = np.unique(_pairs(loc, ident))["a"]
        if lf.size and (lf[1:] == lf[:-1]).any():
            bad = lf[1:][lf[1:] == lf[:-1]][:3].tolist()
            raise ValueError(f"localization families in two identity families (e.g. {bad}): a localization family "
                             f"refines one identity")  # fmt: skip
        o2 = np.argsort(tid, kind="stable")
        return cls(tid[o2], ident[o2], loc[o2])

    def lookup(self, target_id) -> tuple[np.ndarray, np.ndarray]:
        target_id = np.asarray(target_id, np.int64)
        at = np.searchsorted(self.target_id, target_id)
        ok = at < self.target_id.size
        ok[ok] = self.target_id[at[ok]] == target_id[ok]
        if not ok.all():
            raise KeyError("a target the family index does not hold")
        return self.identity[at], self.localization[at]


def _family_digest(target_id: np.ndarray, identity: np.ndarray, localization: np.ndarray) -> str:
    """A digest of the families the competing targets were given (M2): a
    change of family scheme or assignment changes the competition's key."""
    h = hashlib.blake2b(digest_size=16)
    o = np.argsort(target_id, kind="stable")
    for a in (target_id[o], identity[o], localization[o]):
        h.update(np.ascontiguousarray(a, np.int64).tobytes())
    return h.hexdigest()


# ── order and selection ───────────────────────────────────────────────


def _tie(t: pa.Table) -> tuple[np.ndarray, ...]:
    """The rank keys, least significant first, for ``np.lexsort``: query,
    target id, precursor id, whether it is null (after every value, which
    a sentinel cannot be: Codex's review of PR C, L1), −E."""
    prec = t.column("precursor_id")
    null = prec.is_null().to_numpy(zero_copy_only=False).astype(np.int8)
    value = pc.fill_null(prec, 0).to_numpy()
    return (t.column("query").to_numpy(), t.column("target_id").to_numpy(), value, null,
            -t.column("evidence").to_numpy())  # fmt: skip


def _group_rank(key: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Each row's rank within its ``key`` group, in ``order``."""
    k = key[order]
    start = np.ones(k.size, bool)
    start[1:] = k[1:] != k[:-1]
    idx = np.arange(k.size)
    first = np.maximum.accumulate(np.where(start, idx, 0))
    rank = np.empty(k.size, np.int64)
    rank[order] = idx - first
    return rank


def _check_finite(t: pa.Table, what: str) -> None:
    """Refuse a non-finite E or m/z (M8, M1): an invalid calculation is
    never a ranked identification, and NaN orders after every number."""
    if t.num_rows == 0:
        return
    ev = t.column("evidence").to_numpy()
    if not np.isfinite(ev).all():
        bad = t.filter(pa.array(~np.isfinite(ev))).slice(0, 1).to_pylist()[0]
        raise ValueError(f"{what}: a candidate's E is not finite (scan {bad['scan']}, target {bad['target_id']}): "
                         f"the parameters or its values are out of their domain")  # fmt: skip
    if "precursor_mz" in t.column_names:
        mz = t.column("precursor_mz")
        if mz.null_count or not np.isfinite(mz.to_numpy()).all():
            raise ValueError(f"{what}: a candidate's precursor m/z is not finite")


def _select(t: pa.Table, k: int) -> dict[str, np.ndarray]:
    """Per scan: rank (by the order above), the top-K mask, each identity
    family's best row and its rank among the scan's families, the best
    decoy mask."""
    scan = t.column("scan").to_numpy()
    fam = t.column("identity_family").to_numpy()
    decoy = t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    tie = _tie(t)
    order = np.lexsort((*tie, scan))
    rank = _group_rank(scan, order)
    order_f = np.lexsort((*tie, fam, scan))
    fam_rank = _group_rank(_pairs(scan, fam), order_f)
    fam_best = fam_rank == 0
    # Families of a scan ranked by their best members.
    fb = np.flatnonzero(fam_best)
    family_rank = np.full(t.num_rows, -1, np.int64)
    if fb.size:
        o = np.lexsort((*(x[fb] for x in tie), scan[fb]))
        family_rank[fb] = _group_rank(scan[fb], o)
    dec = np.flatnonzero(decoy)
    decoy_best = np.zeros(t.num_rows, bool)
    if dec.size:
        o = np.lexsort((*(x[dec] for x in tie), scan[dec]))
        decoy_best[dec[_group_rank(scan[dec], o) == 0]] = True
    return {"rank": rank, "top": rank < k, "fam_best": fam_best, "family_rank": family_rank,
            "decoy_best": decoy_best}  # fmt: skip


def _keep(t: pa.Table, k: int) -> pa.Table:
    """What a partition keeps of its rows (module docstring), in row order."""
    if t.num_rows == 0:
        return t
    s = _select(t, k)
    keep = s["top"] | (s["fam_best"] & (s["family_rank"] >= 0) & (s["family_rank"] < 2)) | s["decoy_best"]
    return t.filter(pa.array(keep))


def _keep_localization(t: pa.Table) -> pa.Table:
    """Per (scan, identity family): the best row of each of its two best
    localization families (pass 2's sufficient statistic), in row order."""
    if t.num_rows == 0:
        return t
    scan = t.column("scan").to_numpy()
    ident = t.column("identity_family").to_numpy()
    loc = t.column("localization_family").to_numpy()
    tie = _tie(t)
    o = np.lexsort((*tie, loc, ident, scan))
    s_, i_, l_ = scan[o], ident[o], loc[o]
    start = np.ones(o.size, bool)
    start[1:] = (s_[1:] != s_[:-1]) | (i_[1:] != i_[:-1]) | (l_[1:] != l_[:-1])
    best = o[start]
    o2 = np.lexsort((*(x[best] for x in tie), ident[best], scan[best]))
    r = _group_rank(_pairs(scan[best], ident[best]), o2)
    return t.take(pa.array(np.sort(best[r < 2])))


# ── pass 1 ────────────────────────────────────────────────────────────


def _partial_rows(ev: pa.Table, plan, local: np.ndarray, families: FamilyIndex) -> pa.Table:
    tid = ev.column("target_id").to_numpy()
    ident, loc = families.lookup(tid)
    if ev.column("is_decoy").null_count:
        raise ValueError("a competing target's is_decoy is null")
    col = {
        **{f.name: ev.column(f.name) for f in LADDER_PARTIAL_TABLE if f.name in ev.column_names},
        # The compiled m/z: a target's own column may be null or absent
        # (computed from its sequence and charge; M1).
        "precursor_mz": pa.array(np.asarray(plan.precursor_mz, np.float64)[local]),
        "identity_family": pa.array(ident.astype(np.int64)),
        "localization_family": pa.array(loc.astype(np.int64)),
    }  # fmt: skip
    out = pa.table({f.name: col[f.name] for f in LADDER_PARTIAL_TABLE}, schema=LADDER_PARTIAL_TABLE)
    _check_finite(out, "competition")
    return out


def _counts(t: pa.Table) -> pa.Table:
    if t.num_rows == 0:
        return LADDER_SCAN_COUNT_TABLE.empty_table()
    g = t.group_by(["acquisition_id", "scan"]).aggregate([("evidence", "count"), ("is_decoy", "sum")])
    return pa.table({
        "acquisition_id": g.column("acquisition_id"),
        "scan": g.column("scan"),
        "n_candidates": pc.cast(g.column("evidence_count"), pa.int64()),
        "n_decoys": pc.cast(pc.fill_null(g.column("is_decoy_sum"), 0), pa.int64()),
    }, schema=LADDER_SCAN_COUNT_TABLE)  # fmt: skip


def _sum_counts(t: pa.Table) -> pa.Table:
    """Counts summed per (acquisition, scan)."""
    if t.num_rows == 0:
        return LADDER_SCAN_COUNT_TABLE.empty_table()
    g = t.group_by(["acquisition_id", "scan"]).aggregate([("n_candidates", "sum"), ("n_decoys", "sum")])
    return pa.table({
        "acquisition_id": g.column("acquisition_id"),
        "scan": g.column("scan"),
        "n_candidates": pc.cast(g.column("n_candidates_sum"), pa.int64()),
        "n_decoys": pc.cast(g.column("n_decoys_sum"), pa.int64()),
    }, schema=LADDER_SCAN_COUNT_TABLE)  # fmt: skip


def _scored_queries(t: pa.Table) -> pa.Table:
    if t.num_rows == 0:
        return LADDER_SCORED_QUERY_TABLE.empty_table()
    g = t.group_by(["acquisition_id", "query"]).aggregate([])
    return pa.table({"acquisition_id": g.column("acquisition_id"), "query": g.column("query")},
                    schema=LADDER_SCORED_QUERY_TABLE)  # fmt: skip


@dataclass(frozen=True)
class LadderCompetitor:
    """Pass 1 as a sweep reducer (module docstring). ``k`` is the number of
    candidates kept per scan; ``totals`` as for ``LadderScorer``;
    ``pass_`` / ``role`` the search's (M9)."""

    context: LadderContext
    families: FamilyIndex
    totals: Any = None
    acquisition_id: int = 0
    k: int = 20
    max_queries: int = 2048
    pass_: int = 1
    role: str = "search"
    _key: str = field(default="", init=False, repr=False, compare=False)
    name: ClassVar[str] = "ladder_partials"
    schema: ClassVar[pa.Schema] = LADDER_PARTIAL_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True

    @property
    def joins_by_run(self) -> bool:
        """The sweep reads the run's identity (``sweep.engine.joins_by_run``)
        when a batch is joined to the run's window totals by scan number, or
        when the parameters look the run up by it (its fitted offset or its
        fold, ``LadderContext.needs_run``): as ``LadderScorer`` (D47)."""
        return self.totals is not None or self.context.needs_run

    def __post_init__(self) -> None:
        if self.context.parameters is None:
            raise ValueError("competition scores with parameters")
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        object.__setattr__(self, "k", _check_k(self.k))
        # The reducer's own copy of the parameters and its key, checked again
        # before every batch, as LadderScorer does (Codex's second re-review
        # of PR A, B; D36).
        snapshot = self.context.parameters.snapshot()
        object.__setattr__(self, "context", replace(self.context, parameters=snapshot))
        object.__setattr__(self, "_key", snapshot.key())
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        return {"ladder_partials": LADDER_PARTIAL_TABLE, "ladder_scan_counts": LADDER_SCAN_COUNT_TABLE,
                "ladder_scored_queries": LADDER_SCORED_QUERY_TABLE}  # fmt: skip

    def reduce(self, batch) -> dict[str, pa.Table]:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        kept, counts, queries = [], [], []
        # Each chunk on a batch of its own, as LadderScorer scores (Codex's
        # review of PR A, M9), its populations checked where rows are made,
        # and kept as it is made (keeping is associative).
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            ev = _evidence_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role, self._key)
            rows = _partial_rows(ev, sub.plan, lc.query, self.families)
            kept.append(_keep(rows, self.k))
            counts.append(_counts(rows))
            queries.append(_scored_queries(rows))
        if not kept:
            return {"ladder_partials": LADDER_PARTIAL_TABLE.empty_table(),
                    "ladder_scan_counts": LADDER_SCAN_COUNT_TABLE.empty_table(),
                    "ladder_scored_queries": LADDER_SCORED_QUERY_TABLE.empty_table()}  # fmt: skip
        return {"ladder_partials": _keep(pa.concat_tables(kept), self.k),
                "ladder_scan_counts": _sum_counts(pa.concat_tables(counts)),
                "ladder_scored_queries": pa.concat_tables(queries)}  # fmt: skip


# ── the merge ─────────────────────────────────────────────────────────


_NP = {pa.int64(): np.int64, pa.int8(): np.int8, pa.float64(): np.float64}


def _opt(values, typ: pa.DataType, mask: np.ndarray) -> pa.Array:
    """``values`` where ``mask``, null elsewhere."""
    mask = np.asarray(mask, bool)
    return pa.array(np.where(mask, values, 0).astype(_NP[typ]), typ, mask=~mask)


def _neutral(mz: np.ndarray, z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(z > 0, (mz - PROTON_MASS) * z, np.nan)


def _check_disjoint(queries) -> None:
    """The partitions' scored queries (``ladder_scored_queries`` of every
    partition) name no query twice: what makes the counts additive (M3)."""
    q = queries.column("query") if isinstance(queries, pa.Table) else queries
    if isinstance(q, pa.ChunkedArray):
        q = q.combine_chunks()
    if isinstance(q, pa.Array):
        q = q.to_numpy(zero_copy_only=False)
    q = np.asarray(q, np.int64)
    if np.unique(q).size != q.size:
        raise ValueError("a query was scored in two partitions: the counts would count it twice (partials of two "
                         "sweeps mixed, or overlapping partitions)")  # fmt: skip


def _check_counts(t: pa.Table, counts: pa.Table, acquisition: int) -> pa.Table:
    """``counts`` summed per scan, checked against the partials (M4): one
    acquisition, every partial scan counted, no count without partials, no
    scan with more kept rows or decoys than it counted."""
    if counts.num_rows:
        acq = np.unique(counts.column("acquisition_id").to_numpy())
        if acq.size != 1 or int(acq[0]) != acquisition:
            raise ValueError(f"counts of acquisition(s) {acq.tolist()} for partials of acquisition {acquisition}: "
                             f"give the same sweep's ladder_scan_counts")  # fmt: skip
    cnt = _sum_counts(counts)
    cs = cnt.column("scan").to_numpy()
    co = np.argsort(cs, kind="stable")
    cs = cs[co]
    n_cand = cnt.column("n_candidates").to_numpy()[co]
    n_dec = cnt.column("n_decoys").to_numpy()[co]
    scan = t.column("scan").to_numpy()
    us, n_rows = np.unique(scan, return_counts=True)
    at = np.searchsorted(cs, us)
    ok = at < cs.size
    ok[ok] = cs[at[ok]] == us[ok]
    if not ok.all():
        raise ValueError(f"scan {int(us[~ok][0])} has partial rows and no count: give the same sweep's "
                         f"ladder_scan_counts")  # fmt: skip
    extra = np.setdiff1d(cs, us)
    if extra.size:
        raise ValueError(f"scan {int(extra[0])} is counted and has no partial rows: counts of another sweep?")
    decoy = t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    n_dec_rows = np.bincount(np.searchsorted(us, scan[decoy]), minlength=us.size)
    if (n_rows > n_cand[at]).any() or (n_dec_rows > n_dec[at]).any() or (n_dec > n_cand).any():
        raise ValueError("counts below what the partials hold: counts of another sweep?")
    return pa.table({"scan": pa.array(cs), "n_candidates": pa.array(n_cand), "n_decoys": pa.array(n_dec)})


_REGIME_COLUMNS = ("parameters", "fold", "feature_version")


def _regime(t: pa.Table, what: str) -> tuple | None:
    """The one regime (parameters' key, fold, feature version) of ``t``'s
    rows, None for no rows. Competition ranks candidates against each other,
    so rows of two regimes (a held-out fold's and pooled deployment's, two
    parameter sets, two feature versions) are refused, never ranked together
    (D42; C18: pass 1's partials carried no regime, and two sweeps of one
    acquisition merged whatever they were scored in)."""
    if t.num_rows == 0:
        return None
    seen = t.select(list(_REGIME_COLUMNS)).group_by(list(_REGIME_COLUMNS)).aggregate([])
    if seen.num_rows > 1:
        raise ValueError(f"{what} holds rows of {seen.num_rows} regimes (parameters, fold, feature version): "
                         "candidates scored in different regimes are not ranked together; compete them apart")  # fmt: skip
    return tuple(seen.column(c)[0].as_py() for c in _REGIME_COLUMNS)


def merge_partials(partials: pa.Table, counts: pa.Table, queries, *, k: int = 20) -> pa.Table:
    """:data:`LADDER_CANDIDATE_TABLE` from pass 1's partitions (module
    docstring): their ``ladder_partials``, ``ladder_scan_counts`` and
    ``ladder_scored_queries`` (a table, or the queries), with localization
    fields null and reason ``not scored``. The partitions must be disjoint,
    and ``queries`` is what proves it (M3)."""
    k = _check_k(k)
    _check_disjoint(queries)
    return _merge(partials, counts, k)


def _merge(partials: pa.Table, counts: pa.Table, k: int) -> pa.Table:
    if partials.num_rows == 0:
        if counts.num_rows and pc.sum(counts.column("n_candidates")).as_py():
            raise ValueError("counts without partial rows: give the same sweep's ladder_partials")
        return LADDER_CANDIDATE_TABLE.empty_table()
    t = partials.combine_chunks()
    _check_finite(t, "the merge")
    _regime(t, "the merge's partials")
    acq = np.unique(t.column("acquisition_id").to_numpy())
    if acq.size > 1:
        raise ValueError("partials of several acquisitions: merge one acquisition at a time")
    dup = t.group_by(["scan", "query"]).aggregate([("evidence", "count")])
    if pc.max(dup.column("evidence_count")).as_py() > 1:
        raise ValueError("a (scan, query) pair is in two partitions: partials of two sweeps mixed?")
    cnt = _check_counts(t, counts, int(acq[0]))
    s = _select(t, k)
    scan = t.column("scan").to_numpy()
    ev = t.column("evidence").to_numpy()
    fam = t.column("identity_family").to_numpy()
    # The two best families per scan: their best rows.
    first = np.flatnonzero(s["fam_best"] & (s["family_rank"] == 0))
    second = np.flatnonzero(s["fam_best"] & (s["family_rank"] == 1))
    us = np.unique(scan)
    f1 = np.full(us.size, -1, np.int64)
    f2 = np.full(us.size, -1, np.int64)
    f1[np.searchsorted(us, scan[first])] = first
    f2[np.searchsorted(us, scan[second])] = second
    dbest = np.full(us.size, -1, np.int64)
    db = np.flatnonzero(s["decoy_best"])
    dbest[np.searchsorted(us, scan[db])] = db

    top = np.flatnonzero(s["top"])
    top = top[np.lexsort((s["rank"][top], scan[top]))]
    si = np.searchsorted(us, scan[top])
    a, b = f1[si], f2[si]
    comp = np.where(fam[top] != fam[np.maximum(a, 0)], a, b)
    has = comp >= 0
    ci = np.maximum(comp, 0)

    mz = t.column("precursor_mz").to_numpy()
    z = pc.fill_null(t.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    mass = _neutral(mz, z)

    cs = cnt.column("scan").to_numpy()
    at = np.searchsorted(cs, scan[top])
    n_cand = cnt.column("n_candidates").to_numpy()[at]
    n_dec = cnt.column("n_decoys").to_numpy()[at]
    rows = t.take(pa.array(top))
    db_i = dbest[si]
    db_has = db_i >= 0
    prec = pc.fill_null(t.column("precursor_id"), 0).to_numpy()
    prec_null = t.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    dm = mass[ci] - mass[top]
    col = {f.name: rows.column(f.name) for f in LADDER_PARTIAL_TABLE}
    col.update({
        "rank": pa.array((s["rank"][top] + 1).astype(np.int32)),
        "n_candidates": pa.array(n_cand.astype(np.int64)),
        "n_decoys": pa.array(n_dec.astype(np.int64)),
        "identity_margin": _opt(ev[top] - ev[ci], pa.float64(), has),
        "identity_competitor_query": _opt(t.column("query").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_target_id": _opt(t.column("target_id").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_precursor_id": _opt(prec[ci], pa.int64(), has & ~prec_null[ci]),
        "identity_competitor_evidence": _opt(ev[ci], pa.float64(), has),
        "identity_competitor_charge": _opt(z[ci], pa.int8(), has & (z[ci] > 0)),
        "identity_competitor_delta_mass": _opt(dm, pa.float64(), has & np.isfinite(dm)),
        "identity_competitor_is_decoy": pa.array(t.column("is_decoy").to_numpy(zero_copy_only=False)[ci],
                                                 mask=~has),
        "identity_reason": pa.array(np.where(has, None, "none eligible").tolist(), pa.string()),
        "localization_reason": pa.array(["not scored"] * top.size, pa.string()),
        "best_decoy_target_id": _opt(t.column("target_id").to_numpy()[np.maximum(db_i, 0)], pa.int64(), db_has),
        "best_decoy_evidence": _opt(ev[np.maximum(db_i, 0)], pa.float64(), db_has),
    })  # fmt: skip
    for n, typ in (("query", pa.int64()), ("target_id", pa.int64()), ("precursor_id", pa.int64()),
                   ("evidence", pa.float64()), ("charge", pa.int8()), ("delta_mass", pa.float64())):  # fmt: skip
        col[f"localization_competitor_{n}"] = pa.nulls(top.size, typ)
    col["localization_margin"] = pa.nulls(top.size, pa.float64())
    return pa.table({f.name: col[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE)


class _Running:
    """A running reduction of a stream of tables by an associative
    ``prune`` (a keep, a sum): pieces are held until they pass ``limit``
    rows or twice what the last prune kept, then pruned together, so what
    is held is bounded by the result's size and not by the stream's (H2)."""

    def __init__(self, prune: Callable[[pa.Table], pa.Table], empty: pa.Table, limit: int = 1 << 20):
        self.prune, self.kept, self.limit = prune, empty, int(limit)
        self.held: list[pa.Table] = []
        self.n = 0
        self.peak = 0

    def add(self, t: pa.Table) -> None:
        if t.num_rows == 0:
            return
        self.held.append(t)
        self.n += t.num_rows
        self.peak = max(self.peak, self.n + self.kept.num_rows)
        if self.n > max(self.limit, 2 * self.kept.num_rows):
            self._prune()

    def _prune(self) -> None:
        if self.held:
            # A bounded working set (above), not a whole dataset.
            self.kept = self.prune(pa.concat_tables([self.kept, *self.held]).combine_chunks())
            self.held, self.n = [], 0

    def result(self) -> pa.Table:
        self._prune()
        return self.kept


def _stream(result, name: str) -> Iterator[pa.Table]:
    """A sweep output's tables, part by part on disk (record batches of
    each), without filling the result's whole-table cache (H2)."""
    import pyarrow.parquet as pq

    schema = result.schemas[name]
    if name in result.tables:
        yield result.tables[name]
        return
    for f in result.parts.get(name, []):
        for batch in pq.ParquetFile(f).iter_batches():
            yield pa.table({c.name: batch.column(c.name).cast(c.type) for c in schema}, schema=schema)


def _merge_result(first, k: int, n_queries: int) -> pa.Table:
    """Pass 1's outputs merged as a stream (H2): partials kept and counts
    summed as they come, and the scored queries checked disjoint against a
    bitmap of the plan's queries (M3)."""
    seen = np.zeros(int(n_queries), bool)
    for t in _stream(first, "ladder_scored_queries"):
        q = t.column("query").to_numpy()
        if np.unique(q).size != q.size or seen[q].any():
            raise ValueError("a query was scored in two partitions: the counts would count it twice")
        seen[q] = True
    partials = _Running(lambda t: _keep(t, k), LADDER_PARTIAL_TABLE.empty_table())
    for t in _stream(first, "ladder_partials"):
        partials.add(t)
    counts = _Running(_sum_counts, LADDER_SCAN_COUNT_TABLE.empty_table())
    for t in _stream(first, "ladder_scan_counts"):
        counts.add(t)
    return _merge(partials.result(), counts.result(), k)


# ── pass 2 ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LadderLocalizer:
    """Pass 2 as a sweep reducer (module docstring): rows of the requested
    (scan, identity family) groups only, kept to each group's two best
    localization families, and the ion rows of the leaders, (scan,
    target_id), only (H2)."""

    context: LadderContext
    families: FamilyIndex
    group_scan: np.ndarray
    group_family: np.ndarray
    leader_scan: np.ndarray
    leader_target: np.ndarray
    totals: Any = None
    acquisition_id: int = 0
    pass_: int = 1
    max_queries: int = 2048
    _key: str = field(default="", init=False, repr=False, compare=False)
    _groups: Any = field(default=None, init=False, repr=False, compare=False)
    _leaders: Any = field(default=None, init=False, repr=False, compare=False)
    name: ClassVar[str] = "ladder_localization"
    schema: ClassVar[pa.Schema] = LADDER_PARTIAL_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True
    role: ClassVar[str] = "localization"

    @property
    def joins_by_run(self) -> bool:
        """The sweep reads the run's identity (``sweep.engine.joins_by_run``)
        when a batch is joined to the run's window totals by scan number, or
        when the parameters look the run up by it (its fitted offset or its
        fold, ``LadderContext.needs_run``): as ``LadderScorer`` (D47)."""
        return self.totals is not None or self.context.needs_run

    def __post_init__(self) -> None:
        if self.context.parameters is None:
            raise ValueError("competition scores with parameters")
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        # The reducer's own copy of the parameters and its key, checked again
        # before every batch, as LadderScorer does (Codex's second re-review
        # of PR A, B; D36).
        snapshot = self.context.parameters.snapshot()
        object.__setattr__(self, "context", replace(self.context, parameters=snapshot))
        object.__setattr__(self, "_key", snapshot.key())
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")
        object.__setattr__(self, "_groups", np.unique(_pairs(self.group_scan, self.group_family)))
        object.__setattr__(self, "_leaders", np.unique(_pairs(self.leader_scan, self.leader_target)))

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        return {"ladder_localization": LADDER_PARTIAL_TABLE, "ladder_leader_ions": LADDER_ION_TABLE}

    def reduce(self, batch) -> dict[str, pa.Table]:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        rows, ions = [], []
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            ev = _evidence_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role, self._key)
            part = _partial_rows(ev, sub.plan, lc.query, self.families)
            want = _isin_sorted(_pairs(part.column("scan").to_numpy(), part.column("identity_family").to_numpy()),
                                self._groups)  # fmt: skip
            rows.append(_keep_localization(part.filter(pa.array(want))))
            lead = _isin_sorted(_pairs(ev.column("scan").to_numpy(), ev.column("target_id").to_numpy()),
                                self._leaders)  # fmt: skip
            if lead.any():
                ions.append(_ion_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role,
                                      candidates=False, parameters=self._key, pairs=lead))  # fmt: skip
        held = pa.concat_tables(rows) if rows else LADDER_PARTIAL_TABLE.empty_table()
        return {"ladder_localization": _keep_localization(held),
                "ladder_leader_ions": pa.concat_tables(ions) if ions else LADDER_ION_TABLE.empty_table()}  # fmt: skip


def localize(candidates: pa.Table, second: pa.Table) -> pa.Table:
    """Localization margins for ``candidates`` (from :func:`merge_partials`)
    from ``second``, pass 2's rows (``LADDER_PARTIAL_TABLE``: every member
    of the candidates' identity families scored at their scans, or what
    :class:`LadderLocalizer` kept of them). Refuses a candidate pass 2 did
    not score (L2): its (scan, identity family) missing, a better E in pass
    1 than any of the group's, or its own row with another E."""
    if candidates.num_rows == 0:
        return candidates
    second = second.combine_chunks()
    _check_finite(second, "pass 2")
    first, other = _regime(candidates, "the candidates"), _regime(second, "pass 2")
    if other is not None and other != first:
        raise ValueError(f"pass 2 was scored in another regime than pass 1's candidates ({other} against {first}): "
                         "localize with the same parameters, fold and feature version")  # fmt: skip
    kept = _keep_localization(second)
    scan2 = kept.column("scan").to_numpy()
    ident2 = kept.column("identity_family").to_numpy()
    loc2 = kept.column("localization_family").to_numpy()
    ev2 = kept.column("evidence").to_numpy()
    tid2 = kept.column("target_id").to_numpy()
    # Groups in key order, each with its (at most two) rows by the tie order.
    o = np.lexsort((*_tie(kept), ident2, scan2))
    key = _pairs(scan2[o], ident2[o])
    start = np.ones(o.size, bool)
    start[1:] = key[1:] != key[:-1]
    pos = np.flatnonzero(start)
    gkeys = key[pos]
    g_first = o[pos]
    nxt = pos + 1
    has2 = nxt < o.size
    has2[has2] = ~start[nxt[has2]]
    g_second = np.where(has2, o[np.minimum(nxt, max(o.size - 1, 0))], -1)

    cs = candidates.column("scan").to_numpy()
    ci = candidates.column("identity_family").to_numpy()
    cl = candidates.column("localization_family").to_numpy()
    ctid = candidates.column("target_id").to_numpy()
    ev = candidates.column("evidence").to_numpy()
    ck = _pairs(cs, ci)
    found = _isin_sorted(ck, gkeys)
    if not found.all():
        j = int(np.flatnonzero(~found)[0])
        raise ValueError(f"pass 2 did not score candidate target {int(ctid[j])} at scan {int(cs[j])}: give pass 2's "
                         f"rows of every candidate's family")  # fmt: skip
    g = np.searchsorted(gkeys, ck)
    g1 = g_first[g]
    if (ev2[g1] < ev).any():
        raise ValueError("a candidate's family scored below the candidate in pass 2: the passes disagree")
    # Where pass 2 kept the candidate's own row, its E is pass 1's.
    k2 = _pairs(scan2, tid2)
    ko = np.argsort(k2, kind="stable")
    kc = _pairs(cs, ctid)
    own = _isin_sorted(kc, k2[ko])
    if own.any() and (ev2[ko[np.searchsorted(k2[ko], kc[own])]] != ev[own]).any():
        raise ValueError("a candidate's E in pass 2 is not its E in pass 1: the passes disagree")
    g2 = g_second[g]
    comp = np.where(loc2[g1] != cl, g1, g2)
    has = comp >= 0
    c = np.maximum(comp, 0)
    q2 = kept.column("query").to_numpy()
    prec2 = pc.fill_null(kept.column("precursor_id"), 0).to_numpy()
    prec_null = kept.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    z2 = pc.fill_null(kept.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    mz2 = kept.column("precursor_mz").to_numpy()
    zc = pc.fill_null(candidates.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    dm = _neutral(mz2[c], z2[c]) - _neutral(candidates.column("precursor_mz").to_numpy(), zc)
    out = {name: candidates.column(name) for name in candidates.column_names}
    out.update({
        "localization_margin": _opt(ev - ev2[c], pa.float64(), has),
        "localization_competitor_query": _opt(q2[c], pa.int64(), has),
        "localization_competitor_target_id": _opt(tid2[c], pa.int64(), has),
        "localization_competitor_precursor_id": _opt(prec2[c], pa.int64(), has & ~prec_null[c]),
        "localization_competitor_evidence": _opt(ev2[c], pa.float64(), has),
        "localization_competitor_charge": _opt(z2[c], pa.int8(), has & (z2[c] > 0)),
        "localization_competitor_delta_mass": _opt(dm, pa.float64(), has & np.isfinite(dm)),
        "localization_reason": pa.array(np.where(has, None, "none eligible").tolist(), pa.string()),
    })  # fmt: skip
    return pa.table({f.name: out[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE)


# ── the driver ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Competition:
    """What :func:`compete_ladder` gives: the candidate table, the leaders'
    per-ion rows (empty without pass 2), both stamped with the competition's
    provenance (M2), and each pass's sweep result (outputs on disk stay in
    their parts: nothing is read whole into them)."""

    candidates: pa.Table
    leader_ions: pa.Table
    first: Any
    second: Any = None

    def write(self, out: Path | str) -> Path:
        """``candidates.parquet`` and ``leader_ions.parquet`` in ``out``,
        each with its stamps: the terminal outputs, bounded by scans × K."""
        import pyarrow.parquet as pq

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (("candidates", self.candidates), ("leader_ions", self.leader_ions)):
            dest = out / f"{name}.parquet"
            tmp = dest.with_name(f".{dest.name}.tmp")
            pq.write_table(table, tmp)
            tmp.replace(dest)
        return out


def _stamp(table: pa.Table, result, name: str, record: dict) -> pa.Table:
    """``table`` with its pass's ladder stamps (``result``'s for ``name``)
    and the competition's record and ``core.stages`` key (M2)."""
    from constellation.core.stages import stage_key

    meta = {k: v for k, v in result.metadata.get(name, {}).items() if k.startswith(b"x.massspec.")}
    rec = json.loads(json.dumps(record, default=str))
    meta[b"x.massspec.ladder.competition"] = json.dumps(rec).encode()
    meta[b"x.massspec.ladder.competition.key"] = stage_key(**rec).encode()
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})


def compete_ladder(
    bundle: Path | str,
    targets: pa.Table,
    families: pa.Table,
    parameters,
    *,
    k: int = 20,
    localization: bool = True,
    acquisition_id: int = 0,
    fold: int | None = None,
    mu_run: float | None = None,
    mu_source: str = "given",
    parity_offset=None,
    raw_ppm: float = 30.0,
    channels=None,
    rt_window: float | None = None,
    isolation=None,
    layout: str = "precursor_major",
    workers: int = 1,
    work_dir: Path | str | None = None,
    spill_dir: Path | str | None = None,
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
    pass_: int = 1,
    role: str = "search",
    max_queries: int = 2048,
) -> Competition:
    """Every target eligible at each MS2 scan of ``bundle`` scored and
    ranked (module docstring). ``families`` is ``PEPTIDE_FAMILY_TABLE`` of
    the library ``targets`` came from; the other settings are
    ``score_ladder``'s (``parity_offset`` among them, for the parity
    configuration: M6), and pass 2 uses the same. ``pass_`` / ``role`` are
    the search's, on every candidate (M9); pass 2's rows have a role of
    their own, ``localization``."""
    k = _check_k(k)
    # Families are closed over a whole population (§2, H6 of Codex's
    # second review): only a table that records the population it was
    # computed over is taken, and that population goes into the stamp, so
    # two competitions over differently computed families never compare.
    population = check_family_population(families)
    index = FamilyIndex.of(targets, families)
    common = dict(configuration=None, acquisition_id=acquisition_id, raw_ppm=raw_ppm, channels=channels,
                  rt_window=rt_window, isolation=isolation, mu_run=mu_run, mu_source=mu_source,
                  parity_offset=parity_offset, fold=fold, ms1_tolerance=ms1_tolerance)  # fmt: skip
    setup = _ladder_setup(bundle, targets, parameters, **common)
    plan = setup.plan
    plan_tid = np.asarray(plan.targets.column("target_id").to_numpy(), np.int64)
    plan_ident, plan_loc = index.lookup(plan_tid)
    competition = {"k": k, "families": _family_digest(plan_tid, plan_ident, plan_loc), "family_population": population,
                   "localization": bool(localization), "max_queries": int(max_queries)}  # fmt: skip
    reducer = LadderCompetitor(context=setup.context, families=index, totals=setup.totals,
                               acquisition_id=acquisition_id, k=k, max_queries=max_queries, pass_=pass_,
                               role=role)  # fmt: skip
    first = _ladder_run(bundle, setup, reducer, layout=layout, workers=workers, work_dir=work_dir,
                        spill_dir=spill_dir,
                        extra={"pass": pass_, "role": role, "competition": {**competition, "stage": 1}})  # fmt: skip
    first_key = first.metadata["ladder_partials"][b"x.massspec.ladder.key"].decode()
    cands = _merge_result(first, k, plan.n_queries)
    record = {"competition": competition, "first": first_key, "second": None}
    if not localization or cands.num_rows == 0:
        return Competition(_stamp(cands, first, "ladder_partials", record),
                           _stamp(LADDER_ION_TABLE.empty_table(), first, "ladder_partials", record), first)  # fmt: skip
    # Pass 2 on the pass-1 plan narrowed to the candidates' families: every
    # query keeps its number (QueryPlan.take; H1) and its compiled m/z (M1).
    wanted = np.unique(cands.column("identity_family").to_numpy())
    plan2 = plan.take(np.flatnonzero(np.isin(plan_ident, wanted)))
    setup2 = replace(setup, plan=plan2, record={**setup.record, "targets": _plan_digest(plan2)})
    lead = cands.filter(pc.equal(cands.column("rank"), 1))
    localizer = LadderLocalizer(
        context=setup.context, families=index, totals=setup.totals, acquisition_id=acquisition_id, pass_=pass_,
        group_scan=cands.column("scan").to_numpy(), group_family=cands.column("identity_family").to_numpy(),
        leader_scan=lead.column("scan").to_numpy(), leader_target=lead.column("target_id").to_numpy(),
        max_queries=max_queries,
    )  # fmt: skip
    second = _ladder_run(bundle, setup2, localizer, layout=layout, workers=workers, work_dir=work_dir,
                         spill_dir=spill_dir,
                         extra={"pass": pass_, "role": LadderLocalizer.role,
                                "competition": {**competition, "stage": 2, "first": first_key}})  # fmt: skip
    kept = _Running(_keep_localization, LADDER_PARTIAL_TABLE.empty_table())
    for t in _stream(second, "ladder_localization"):
        kept.add(t)
    cands = localize(cands, kept.result())
    # The leaders' ions only (bounded by the leaders), in a canonical order
    # (L3): by scan, query, channel.
    pieces = list(_stream(second, "ladder_leader_ions"))
    ions = pa.concat_tables(pieces) if pieces else LADDER_ION_TABLE.empty_table()
    ions = ions.sort_by([("scan", "ascending"), ("query", "ascending"), ("channel", "ascending")])
    record["second"] = second.metadata["ladder_localization"][b"x.massspec.ladder.key"].decode()
    return Competition(_stamp(cands, first, "ladder_partials", record),
                       _stamp(ions, second, "ladder_leader_ions", record), first, second)  # fmt: skip
