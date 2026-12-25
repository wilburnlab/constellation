"""Competition per spectrum (ladder-evidence plan §3.5, §3.10): every
eligible candidate of a spectrum scored with E, ranked, and given margins
over its best alternatives, exactly across the sweep's partitions.

**Pass 1** (:class:`LadderCompetitor`, a sweep reducer). Each reduce call
is a partition. Per scan it keeps:
- its top K candidates by E;
- the best member of each of its two best identity families;
- its best decoy;
and it counts the candidates and decoys it scored. Order: E descending,
then precursor id, target id and query ascending (a null precursor id
last), so every tie breaks the same way in every partition and layout.

**The merge** (:func:`merge_partials`) groups the partitions' rows by scan:
- the global top K is exact, because each partition kept its own top K;
- the two best identity families are exact: a family among the global two
  best is among the two best of the partition holding its best member
  (only the global best can rank above it there);
- so the identity margin of every top-K candidate, E minus the best E of
  another identity family (targets and decoys alike), is exact;
- the best decoy is exact.
A candidate with no other identity family at its scan gets a null margin
and the reason ``none eligible``.

**Pass 2** (:func:`localize`, optional) sweeps the top-K candidates'
identity families again, at their scans only, and gives each candidate
its localization margin: E minus the best E of a member of its identity
family with another localization family at the same scan. Positional
isomers share a precursor mass, so pass 1 scored them too; pass 2 exists
because a partition need not have kept them. It also gives the rank-1
candidates' per-ion rows (``ladder_leader_ions``).

Families come from ``library.families.peptide_families`` (§2), joined to
targets by ``peptide_id``. A target without a family is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.massspec.search.ladder.evidence import LadderContext, ladder_cells
from constellation.massspec.search.ladder.schemas import (
    LADDER_CANDIDATE_TABLE,
    LADDER_ION_TABLE,
    LADDER_PARTIAL_TABLE,
    LADDER_SCAN_COUNT_TABLE,
)
from constellation.massspec.search.ladder.scorer import (
    _check_max_queries,
    _chunks,
    _co_isolation,
    _evidence_rows,
    _ladder_run,
    _ladder_setup,
    check_population,
    check_sweep,
)

__all__ = ["FamilyIndex", "LadderCompetitor", "compete_ladder", "localize", "merge_partials"]

#: The proton's mass (Da), CODATA 2018, for neutral masses from m/z.
PROTON = 1.007276466621
_NULL_ID = np.iinfo(np.int64).max


@dataclass(frozen=True)
class FamilyIndex:
    """Each target's identity and localization family, by ``target_id``."""

    target_id: np.ndarray
    identity: np.ndarray
    localization: np.ndarray

    @classmethod
    def of(cls, targets: pa.Table, families: pa.Table) -> FamilyIndex:
        """Join ``targets`` (``target_id``, ``peptide_id``) to ``families``
        (``PEPTIDE_FAMILY_TABLE``) by ``peptide_id``."""
        if targets.column("peptide_id").null_count:
            raise ValueError("every competing target needs a peptide_id: its family is its peptide's")
        fam = families.select(["peptide_id", "identity_family", "localization_family"])
        pid = fam.column("peptide_id").to_numpy()
        if np.unique(pid).size != pid.size:
            raise ValueError("the families table names a peptide twice")
        order = np.argsort(pid, kind="stable")
        pid = pid[order]
        want = targets.column("peptide_id").to_numpy()
        at = np.searchsorted(pid, want)
        ok = (at < pid.size) & (pid[np.minimum(at, pid.size - 1)] == want)
        if not ok.all():
            missing = np.unique(want[~ok])[:5].tolist()
            raise ValueError(f"targets of peptides with no family (e.g. {missing}): compute the families of the "
                             f"library the targets came from")  # fmt: skip
        tid = targets.column("target_id").to_numpy()
        if np.unique(tid).size != tid.size:
            raise ValueError("targets name a target_id twice")
        o2 = np.argsort(tid, kind="stable")
        ident = fam.column("identity_family").to_numpy()[order][at]
        loc = fam.column("localization_family").to_numpy()[order][at]
        return cls(tid[o2], ident[o2], loc[o2])

    def lookup(self, target_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.searchsorted(self.target_id, target_id)
        if not np.all((at < self.target_id.size) & (self.target_id[np.minimum(at, self.target_id.size - 1)] == target_id)):
            raise KeyError("a target the family index does not hold")
        return self.identity[at], self.localization[at]


# ── order and selection ───────────────────────────────────────────────


def _tie(t: pa.Table) -> tuple[np.ndarray, ...]:
    """The rank keys, least significant first, for ``np.lexsort``: query,
    target id, precursor id (null last), −E."""
    prec = pc.fill_null(t.column("precursor_id"), _NULL_ID).to_numpy()
    return (t.column("query").to_numpy(), t.column("target_id").to_numpy(), prec,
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
    fam_rank = _group_rank(np.stack([scan, fam], 1).view([("s", np.int64), ("f", np.int64)]).ravel(), order_f)
    fam_best = fam_rank == 0
    # Families of a scan ranked by their best members.
    fb = np.flatnonzero(fam_best)
    family_rank = np.full(t.num_rows, -1, np.int64)
    if fb.size:
        sub = t.take(pa.array(fb))
        o = np.lexsort((*_tie(sub), scan[fb]))
        family_rank[fb] = _group_rank(scan[fb], o)
    dec = np.flatnonzero(decoy)
    decoy_best = np.zeros(t.num_rows, bool)
    if dec.size:
        sub = t.take(pa.array(dec))
        o = np.lexsort((*_tie(sub), scan[dec]))
        decoy_best[dec[_group_rank(scan[dec], o) == 0]] = True
    return {"rank": rank, "top": rank < k, "fam_best": fam_best, "family_rank": family_rank,
            "decoy_best": decoy_best}  # fmt: skip


def _keep(t: pa.Table, k: int) -> pa.Table:
    if t.num_rows == 0:
        return t
    s = _select(t, k)
    keep = s["top"] | (s["fam_best"] & (s["family_rank"] >= 0) & (s["family_rank"] < 2)) | s["decoy_best"]
    return t.filter(pa.array(keep))


# ── pass 1 ────────────────────────────────────────────────────────────


def _partial_rows(ev: pa.Table, plan, local: np.ndarray, families: FamilyIndex) -> pa.Table:
    tid = ev.column("target_id").to_numpy()
    ident, loc = families.lookup(tid)
    if ev.column("is_decoy").null_count:
        raise ValueError("a competing target's is_decoy is null")
    col = {
        **{f.name: ev.column(f.name) for f in LADDER_PARTIAL_TABLE if f.name in ev.column_names},
        # The compiled m/z: a target's own column may be null (computed).
        "precursor_mz": pa.array(np.asarray(plan.precursor_mz, np.float64)[local]),
        "identity_family": pa.array(ident.astype(np.int64)),
        "localization_family": pa.array(loc.astype(np.int64)),
    }  # fmt: skip
    return pa.table({f.name: col[f.name] for f in LADDER_PARTIAL_TABLE}, schema=LADDER_PARTIAL_TABLE)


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


@dataclass(frozen=True)
class LadderCompetitor:
    """Pass 1 as a sweep reducer (module docstring). ``k`` is the number of
    candidates kept per scan; ``totals`` as for ``LadderScorer``."""

    context: LadderContext
    families: FamilyIndex
    totals: Any = None
    acquisition_id: int = 0
    k: int = 20
    max_queries: int = 2048
    _key: str = field(default="", init=False, repr=False, compare=False)
    name: ClassVar[str] = "ladder_partials"
    schema: ClassVar[pa.Schema] = LADDER_PARTIAL_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.context.parameters is None:
            raise ValueError("competition scores with parameters")
        object.__setattr__(self, "max_queries", _check_max_queries(self.max_queries))
        object.__setattr__(self, "_key", self.context.parameters.key())
        if int(self.k) < 1:
            raise ValueError("k must be >= 1")
        if self.context.g == "purity" and self.totals is None:
            raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        return {"ladder_partials": LADDER_PARTIAL_TABLE, "ladder_scan_counts": LADDER_SCAN_COUNT_TABLE}

    def reduce(self, batch) -> dict[str, pa.Table]:
        check_sweep(batch, self.context)
        parts = []
        # Each chunk on a batch of its own, as LadderScorer scores (Codex's
        # review of PR A, M9), its populations checked where rows are made.
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            ev = _evidence_rows(sub, lc, self.context, self.acquisition_id, 1, "search", self._key)
            parts.append(_partial_rows(ev, sub.plan, lc.query, self.families))
        rows = pa.concat_tables(parts) if parts else LADDER_PARTIAL_TABLE.empty_table()
        return {"ladder_partials": _keep(rows, int(self.k)), "ladder_scan_counts": _counts(rows)}


# ── the merge ─────────────────────────────────────────────────────────


_NP = {pa.int64(): np.int64, pa.int8(): np.int8, pa.float64(): np.float64}


def _opt(values, typ: pa.DataType, mask: np.ndarray) -> pa.Array:
    """``values`` where ``mask``, null elsewhere."""
    mask = np.asarray(mask, bool)
    return pa.array(np.where(mask, values, 0).astype(_NP[typ]), typ, mask=~mask)


def _neutral(mz: np.ndarray, z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    return np.where(z > 0, (mz - PROTON) * z, np.nan)


def merge_partials(partials: pa.Table, counts: pa.Table, *, k: int = 20) -> pa.Table:
    """:data:`LADDER_CANDIDATE_TABLE` from pass 1's partitions (module
    docstring); localization fields null with reason ``not scored``."""
    k = int(k)
    if partials.num_rows == 0:
        return LADDER_CANDIDATE_TABLE.empty_table()
    t = partials.combine_chunks()
    dup = t.group_by(["acquisition_id", "scan", "query"]).aggregate([("evidence", "count")])
    if pc.max(dup.column("evidence_count")).as_py() > 1:
        raise ValueError("a (scan, query) pair is in two partitions: partials of two sweeps mixed?")
    if len(set(t.column("acquisition_id").to_pylist())) > 1:
        raise ValueError("partials of several acquisitions: merge one acquisition at a time")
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

    opt = _opt
    cnt = counts.group_by(["acquisition_id", "scan"]).aggregate([("n_candidates", "sum"), ("n_decoys", "sum")])
    cs = cnt.column("scan").to_numpy()
    co = np.argsort(cs)
    cs = cs[co]
    at = np.searchsorted(cs, scan[top])
    if not np.all((at < cs.size) & (cs[np.minimum(at, cs.size - 1)] == scan[top])):
        raise ValueError("a scan with partial rows has no count: give the same sweep's ladder_scan_counts")
    n_cand = cnt.column("n_candidates_sum").to_numpy()[co][at]
    n_dec = cnt.column("n_decoys_sum").to_numpy()[co][at]
    rows = t.take(pa.array(top))
    db_i = dbest[si]
    db_has = db_i >= 0
    prec = pc.fill_null(t.column("precursor_id"), 0).to_numpy()
    prec_null = t.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    col = {f.name: rows.column(f.name) for f in LADDER_PARTIAL_TABLE}
    col.update({
        "rank": pa.array((s["rank"][top] + 1).astype(np.int32)),
        "n_candidates": pa.array(n_cand.astype(np.int64)),
        "n_decoys": pa.array(n_dec.astype(np.int64)),
        "identity_margin": opt(ev[top] - ev[ci], pa.float64(), has),
        "identity_competitor_query": opt(t.column("query").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_target_id": opt(t.column("target_id").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_precursor_id": opt(prec[ci], pa.int64(), has & ~prec_null[ci]),
        "identity_competitor_evidence": opt(ev[ci], pa.float64(), has),
        "identity_competitor_charge": opt(z[ci], pa.int8(), has & (z[ci] > 0)),
        "identity_competitor_delta_mass": opt(mass[ci] - mass[top], pa.float64(),
                                              has & np.isfinite(mass[ci] - mass[top])),
        "identity_competitor_is_decoy": pa.array(t.column("is_decoy").to_numpy(zero_copy_only=False)[ci],
                                                 mask=~has),
        "identity_reason": pa.array(np.where(has, None, "none eligible").tolist(), pa.string()),
        "localization_reason": pa.array(["not scored"] * top.size, pa.string()),
        "best_decoy_target_id": opt(t.column("target_id").to_numpy()[np.maximum(db_i, 0)], pa.int64(), db_has),
        "best_decoy_evidence": opt(ev[np.maximum(db_i, 0)], pa.float64(), db_has),
    })  # fmt: skip
    for n, typ in (("query", pa.int64()), ("target_id", pa.int64()), ("precursor_id", pa.int64()),
                   ("evidence", pa.float64()), ("charge", pa.int8()), ("delta_mass", pa.float64())):  # fmt: skip
        col[f"localization_competitor_{n}"] = pa.nulls(top.size, typ)
    col["localization_margin"] = pa.nulls(top.size, pa.float64())
    return pa.table({f.name: col[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE)


# ── pass 2 ────────────────────────────────────────────────────────────


def _family_targets(targets: pa.Table, families: FamilyIndex, wanted: np.ndarray) -> pa.Table:
    ident, _ = families.lookup(targets.column("target_id").to_numpy())
    return targets.filter(pa.array(np.isin(ident, wanted)))


def localize(candidates: pa.Table, second: pa.Table, families: FamilyIndex) -> pa.Table:
    """Localization margins for ``candidates`` (from :func:`merge_partials`)
    from ``second``, the evidence rows of pass 2 (every member of the
    candidates' identity families, scored at every eligible scan)."""
    if candidates.num_rows == 0:
        return candidates
    tid2 = second.column("target_id").to_numpy()
    ident2, loc2 = families.lookup(tid2) if tid2.size else (tid2, tid2)
    scan2 = second.column("scan").to_numpy()
    ev2 = second.column("evidence").to_numpy()
    prec2 = pc.fill_null(second.column("precursor_id"), _NULL_ID).to_numpy()
    q2 = second.column("query").to_numpy()
    # Best per (scan, identity, localization): the order of pass 1.
    order = np.lexsort((q2, tid2, prec2, -ev2, loc2, ident2, scan2))
    s_, i_, l_ = scan2[order], ident2[order], loc2[order]
    start = np.ones(order.size, bool)
    start[1:] = (s_[1:] != s_[:-1]) | (i_[1:] != i_[:-1]) | (l_[1:] != l_[:-1])
    best = order[start]
    # For each candidate: the best row at its scan, of its identity family,
    # of another localization family (rows per (scan, identity) by E
    # descending, then the tie order).
    by: dict[tuple[int, int], list[int]] = {}
    sub_order = np.lexsort((q2[best], tid2[best], prec2[best], -ev2[best]))
    for r in best[sub_order]:
        by.setdefault((int(scan2[r]), int(ident2[r])), []).append(int(r))
    cs = candidates.column("scan").to_numpy()
    ci = candidates.column("identity_family").to_numpy()
    cl = candidates.column("localization_family").to_numpy()
    comp = np.full(candidates.num_rows, -1, np.int64)
    for j in range(candidates.num_rows):
        for r in by.get((int(cs[j]), int(ci[j])), ()):
            if loc2[r] != cl[j]:
                comp[j] = r
                break
    has = comp >= 0
    c = np.maximum(comp, 0)
    ev = candidates.column("evidence").to_numpy()
    z = pc.fill_null(second.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    mz_c = candidates.column("precursor_mz").to_numpy()
    zc = pc.fill_null(candidates.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    # pass 2's rows carry no m/z; take the competitor's from its target.
    out = {name: candidates.column(name) for name in candidates.column_names}

    opt = _opt
    prec_null = second.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    out.update({
        "localization_margin": opt(ev - ev2[c], pa.float64(), has),
        "localization_competitor_query": opt(q2[c], pa.int64(), has),
        "localization_competitor_target_id": opt(tid2[c], pa.int64(), has),
        "localization_competitor_precursor_id": opt(prec2[c], pa.int64(), has & ~prec_null[c]),
        "localization_competitor_evidence": opt(ev2[c], pa.float64(), has),
        "localization_competitor_charge": opt(z[c], pa.int8(), has & (z[c] > 0)),
        "localization_reason": pa.array(np.where(has, None, "none eligible").tolist(), pa.string()),
    })  # fmt: skip
    mz2 = second.column("precursor_mz").to_numpy() if "precursor_mz" in second.column_names else None
    if mz2 is not None:
        dm = _neutral(mz2[c], z[c]) - _neutral(mz_c, zc)
        out["localization_competitor_delta_mass"] = opt(dm, pa.float64(), has & np.isfinite(dm))
    return pa.table({f.name: out[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE)


# ── the driver ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Competition:
    """What :func:`compete_ladder` gives: the candidate table, the leaders'
    per-ion rows (empty without pass 2), and each pass's sweep result."""

    candidates: pa.Table
    leader_ions: pa.Table
    first: Any
    second: Any = None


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
    raw_ppm: float = 30.0,
    channels=None,
    rt_window: float | None = None,
    isolation=None,
    layout: str = "precursor_major",
    workers: int = 1,
    work_dir: Path | str | None = None,
    spill_dir: Path | str | None = None,
    ms1_tolerance: tuple[float, str] = (10.0, "ppm"),
) -> Competition:
    """Every target eligible at each MS2 scan of ``bundle`` scored and
    ranked (module docstring). ``families`` is ``PEPTIDE_FAMILY_TABLE`` of
    the library ``targets`` came from; the other settings are
    ``score_ladder``'s, and pass 2 uses the same."""
    from constellation.massspec.search.ladder.scorer import LadderScorer

    index = FamilyIndex.of(targets, families)
    common = dict(configuration=None, acquisition_id=acquisition_id, raw_ppm=raw_ppm, channels=channels,
                  rt_window=rt_window, isolation=isolation, mu_run=mu_run, mu_source=mu_source, parity_offset=None,
                  fold=fold, ms1_tolerance=ms1_tolerance)  # fmt: skip
    setup = _ladder_setup(bundle, targets, parameters, **common)
    reducer = LadderCompetitor(context=setup.context, families=index, totals=setup.totals,
                               acquisition_id=acquisition_id, k=k)  # fmt: skip
    first = _ladder_run(bundle, setup, reducer, layout=layout, workers=workers, work_dir=work_dir,
                        spill_dir=spill_dir, extra={"competition": {"k": int(k), "pass": 1}})  # fmt: skip
    cands = merge_partials(first.table("ladder_partials"), first.table("ladder_scan_counts"), k=k)
    if not localization or cands.num_rows == 0:
        return Competition(cands, LADDER_ION_TABLE.empty_table(), first)
    wanted = np.unique(cands.column("identity_family").to_numpy())
    sub = _family_targets(targets, index, wanted)
    setup2 = _ladder_setup(bundle, sub, parameters, **common)
    scorer = LadderScorer(context=setup2.context, totals=setup2.totals, acquisition_id=acquisition_id, pass_=2,
                          role="localization", per_ion=True)  # fmt: skip
    second = _ladder_run(bundle, setup2, scorer, layout=layout, workers=workers, work_dir=work_dir,
                         spill_dir=spill_dir, extra={"competition": {"k": int(k), "pass": 2}})  # fmt: skip
    ev2 = second.table("ladder_evidence")
    # Only the candidates' (scan, identity family) pairs; their m/z from
    # their targets.
    t_ident, _ = index.lookup(ev2.column("target_id").to_numpy()) if ev2.num_rows else (np.zeros(0, np.int64),) * 2
    want = set(zip(cands.column("scan").to_pylist(), cands.column("identity_family").to_pylist(), strict=True))
    keep = np.fromiter(((s, f) in want for s, f in zip(ev2.column("scan").to_pylist(), t_ident.tolist(), strict=True)),
                       bool, ev2.num_rows)  # fmt: skip
    ev2 = ev2.filter(pa.array(keep))
    tid_all = sub.column("target_id").to_numpy()
    o = np.argsort(tid_all)
    mz_all = sub.column("precursor_mz").to_numpy(zero_copy_only=False)[o]
    mz2 = mz_all[np.searchsorted(tid_all[o], ev2.column("target_id").to_numpy())] if ev2.num_rows else np.zeros(0)
    ev2 = ev2.append_column("precursor_mz", pa.array(np.asarray(mz2, np.float64)))
    cands = localize(cands, ev2, index)
    # Leader ions: rank 1's (target, scan).
    ions = second.table("ladder_ions")
    lead = cands.filter(pc.equal(cands.column("rank"), 1))
    lk = set(zip(lead.column("target_id").to_pylist(), lead.column("scan").to_pylist(), strict=True))
    mask = np.fromiter(((t, s) in lk for t, s in zip(ions.column("target_id").to_pylist(),
                                                      ions.column("scan").to_pylist(), strict=True)),
                       bool, ions.num_rows)  # fmt: skip
    return Competition(cands, ions.filter(pa.array(mask)), first, second)
