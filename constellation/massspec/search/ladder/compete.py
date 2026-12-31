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
A candidate with no channel in range (E 0 by convention) is counted apart
and never ranked: an absent ladder is no score (C20).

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
One decoy set competes with the targets (``library.decoys``: set 0, unless
another is named; C21).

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
(``ladder_leader_ions``), merged into their canonical order as a stream.

Families come from ``library.families.peptide_families`` (§2), joined to
targets by ``peptide_id``. A target without a family is refused, and so is
a family table whose identity family holds targets and decoys or whose
localization family spans identities.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from constellation.core.chem.elements import PROTON_MASS
from constellation.massspec.library.families import _as_table, check_family_population
from constellation.massspec.search.ladder.evidence import LadderContext, ladder_cells
from constellation.massspec.search.ladder.schemas import (
    LADDER_CANDIDATE_TABLE,
    LADDER_ION_TABLE,
    LADDER_PARTIAL_TABLE,
    LADDER_SCAN_COUNT_TABLE,
    LADDER_SCORED_QUERY_TABLE,
)
from constellation.massspec.search.ladder.scorer import (
    _batch_experimental,
    _check_acquisition,
    _check_experimental,
    _check_max_queries,
    _check_role,
    _chunks,
    _co_isolation,
    _evidence_rows,
    _ion_rows,
    _check_unchanged,
    _ladder_run,
    _ladder_setup,
    _metadata_of,
    _output_experimental,
    _plan_digest,
    _stamped,
    _sweep_record,
    _warn_fitted,
    check_feature_set,
    parameter_experimental,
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
    "read_competition",
]

#: Pass 2's role (C13): reserved for it, refused as a search's.
_LOCALIZATION = "localization"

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
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= 2**31 - 1:
        raise ValueError(f"k must be an integer in 1..2^31-1; got {k!r}")
    return int(k)


def _check_decoy_set(value) -> int:
    """The decoy set that competes (C21): an integer in 0..32767, the range
    of ``PEPTIDE_TABLE.decoy_set``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= int(value) <= 32767:
        raise ValueError(f"decoy_set must be an integer in 0..32767; got {value!r}")
    return int(value)


def _integers(values, what: str) -> np.ndarray:
    """``values`` as int64, refused unless integers exactly (C24: a float id
    21.7 was truncated to 21, and a bool is no id) and one-dimensional."""
    a = np.asarray(values)
    if a.ndim != 1:
        raise ValueError(f"{what} must be one-dimensional; got shape {a.shape}")
    if a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{what} must be integers; got {a.dtype}")
    if a.dtype == np.uint64 and a.size and int(a.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{what} does not fit int64")
    return a.astype(np.int64)


def _int_column(table: pa.Table, name: str, what: str) -> np.ndarray:
    """An integer column (dictionary-encoded or not, as a hive partition is
    read back) as int64; a float column is refused, never truncated (C24).
    Nulls are refused before."""
    col = table.column(name)
    if pa.types.is_dictionary(col.type):
        col = col.cast(col.type.value_type)
    if not pa.types.is_integer(col.type):
        raise ValueError(f"{what}: {name} must be integers; got {col.type}")
    return np.asarray(col.to_numpy(), np.int64)


# ── families ──────────────────────────────────────────────────────────


def _check_families(identity: np.ndarray, localization: np.ndarray, is_decoy: np.ndarray) -> None:
    """C10: no identity family of targets and decoys, no localization family
    in two identity families."""
    fam = np.unique(_pairs(identity, is_decoy.astype(np.int64)))["a"]
    if fam.size and (fam[1:] == fam[:-1]).any():
        bad = fam[1:][fam[1:] == fam[:-1]][:3].tolist()
        raise ValueError(f"identity families of targets and decoys alike (e.g. {bad}): a decoy is a family of "
                         f"its own, or its margin is no target-decoy competition")  # fmt: skip
    lf = np.unique(_pairs(localization, identity))["a"]
    if lf.size and (lf[1:] == lf[:-1]).any():
        bad = lf[1:][lf[1:] == lf[:-1]][:3].tolist()
        raise ValueError(f"localization families in two identity families (e.g. {bad}): a localization family "
                         f"refines one identity")  # fmt: skip


def _index_digest(arrays) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a, np.int64).tobytes())
    return h.hexdigest()


#: A spilled index, loaded once per process (C24): a sweep job unpickles a
#: path and a digest, not the arrays.
_LOADED: dict[tuple[str, str], tuple[np.ndarray, ...]] = {}

_INDEX_FIELDS = ("target_id", "identity", "localization", "is_decoy")


def _load_index(path: str, digest: str) -> tuple[np.ndarray, ...]:
    key = (path, digest)
    if key not in _LOADED:
        stacked = np.load(path)
        arrays = (stacked[0], stacked[1], stacked[2], stacked[3].astype(bool))
        if _index_digest(arrays) != digest:
            raise ValueError(f"the family index at {path} is not the one the competition wrote")
        for a in arrays:
            a.flags.writeable = False
        _LOADED[key] = arrays
    return _LOADED[key]


@dataclass(frozen=True, eq=False)
class FamilyIndex:
    """Each target's identity and localization family, and whether it is a
    decoy, by ``target_id``. Every construction is checked (C10, C24): the
    arrays are integers of one length, a target is named once, and no family
    mixes targets and decoys or spans identities. :meth:`spill` writes it
    beside the plan, after which a sweep job unpickles its path, not its
    arrays (C24)."""

    target_id: np.ndarray
    identity: np.ndarray
    localization: np.ndarray
    is_decoy: np.ndarray
    _file: str | None = field(default=None, init=False, repr=False)
    _digest: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        tid = _integers(self.target_id, "the family index's target_id")
        ident = _integers(self.identity, "the family index's identity families")
        loc = _integers(self.localization, "the family index's localization families")
        dec = np.asarray(self.is_decoy)
        if dec.ndim != 1 or dec.dtype != np.bool_:
            raise ValueError(f"the family index's is_decoy must be booleans; got {dec.dtype}")
        if not tid.size == ident.size == loc.size == dec.size:
            raise ValueError("the family index's arrays must be of one length, one entry per target")
        o = np.argsort(tid, kind="stable")
        tid, ident, loc, dec = tid[o], ident[o], loc[o], dec[o]
        if tid.size and (tid[1:] == tid[:-1]).any():
            raise ValueError("targets name a target_id twice")
        _check_families(ident, loc, dec)
        for name, a in zip(_INDEX_FIELDS, (tid, ident, loc, dec), strict=True):
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        object.__setattr__(self, "_digest", _index_digest((tid, ident, loc, dec)))

    @classmethod
    def of(cls, targets: pa.Table, families) -> FamilyIndex:
        """Join ``targets`` (``target_id``, ``peptide_id``, ``is_decoy``) to
        ``families`` (``PEPTIDE_FAMILY_TABLE``: a table, or a dataset of its
        partitions, C24) by ``peptide_id``, refusing what would merge a decoy
        into a target's family or make a false rival (Codex's review of PR
        C, M7): a null family, an identity family of targets and decoys, a
        localization family in two identity families. Stale tables are
        refused here too (C36; Codex's review of PR C at d84c3cc, M2: the
        exported constructor built an index of two layout-3 tables), every
        part of a dataset judged (M1); tables that record no search space
        (made by hand) are not judged."""
        _check_provenance(targets, "targets")
        _check_provenance(families, "families")
        families = _as_table(families)
        for name in ("target_id", "peptide_id", "is_decoy"):
            if name not in targets.column_names or targets.column(name).null_count:
                raise ValueError(f"every competing target needs a {name}: its family is its peptide's, and a "
                                 f"family is of targets or of decoys")  # fmt: skip
        for name in ("peptide_id", "identity_family", "localization_family"):
            if name not in families.column_names:
                raise ValueError(f"the families table has no {name!r} column")
            if families.column(name).null_count:
                raise ValueError(f"the families table has a null {name}: every peptide has a family of its own")
        pid = _int_column(families, "peptide_id", "the families table")
        if np.unique(pid).size != pid.size:
            raise ValueError("the families table names a peptide twice")
        order = np.argsort(pid, kind="stable")
        pid = pid[order]
        want = _int_column(targets, "peptide_id", "the targets")
        at = np.searchsorted(pid, want)
        ok = at < pid.size
        ok[ok] = pid[at[ok]] == want[ok]
        if not ok.all():
            missing = np.unique(want[~ok])[:5].tolist()
            raise ValueError(f"targets of peptides with no family (e.g. {missing}): compute the families of the "
                             f"library the targets came from")  # fmt: skip
        ident = _int_column(families, "identity_family", "the families table")[order][at]
        loc = _int_column(families, "localization_family", "the families table")[order][at]
        decoy = targets.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
        return cls(_int_column(targets, "target_id", "the targets"), ident, loc, decoy)

    def _at(self, target_id) -> np.ndarray:
        target_id = np.asarray(target_id, np.int64)
        at = np.searchsorted(self.target_id, target_id)
        ok = at < self.target_id.size
        ok[ok] = self.target_id[at[ok]] == target_id[ok]
        if not ok.all():
            raise KeyError("a target the family index does not hold")
        return at

    def lookup(self, target_id) -> tuple[np.ndarray, np.ndarray]:
        at = self._at(target_id)
        return self.identity[at], self.localization[at]

    def decoys(self, target_id) -> np.ndarray:
        """Whether each of ``target_id`` is a decoy, as the index holds it."""
        return self.is_decoy[self._at(target_id)]

    def subset(self, target_id) -> FamilyIndex:
        """The index of ``target_id`` alone (pass 2's, narrowed to its plan)."""
        target_id = np.unique(_integers(target_id, "a subset's target_id"))
        if not _isin_sorted(target_id, self.target_id).all():
            raise KeyError("a target the family index does not hold")
        at = np.searchsorted(self.target_id, target_id)
        return FamilyIndex(target_id, self.identity[at], self.localization[at], self.is_decoy[at])

    def spill(self, directory: Path | str) -> FamilyIndex:
        """This index written to ``directory`` (once per content), returned
        file-backed: pickled as its path and digest, loaded once per worker
        process and checked against the digest (execution F2: every sweep job
        pickled every target's index)."""
        directory = Path(directory).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"family-index-{self._digest}.npy"
        if not path.exists():
            tmp = directory / f".{path.name}.tmp"
            with open(tmp, "wb") as fh:
                np.save(fh, np.stack([self.target_id, self.identity, self.localization,
                                      self.is_decoy.astype(np.int64)]))  # fmt: skip
            tmp.replace(path)
        out = object.__new__(FamilyIndex)
        out.__dict__.update(self.__dict__)
        object.__setattr__(out, "_file", str(path))
        return out

    def __getstate__(self) -> dict:
        if self._file is not None:
            return {"_file": self._file, "_digest": self._digest}
        return dict(self.__dict__)

    def __setstate__(self, state: dict) -> None:
        if "target_id" not in state:
            arrays = _load_index(state["_file"], state["_digest"])
            state = {**dict(zip(_INDEX_FIELDS, arrays, strict=True)), **state}
        for name, value in state.items():
            object.__setattr__(self, name, value)


def _family_digest(target_id: np.ndarray, identity: np.ndarray, localization: np.ndarray) -> str:
    """A digest of the families the competing targets were given (M2): a
    change of family scheme or assignment changes the competition's key."""
    o = np.argsort(target_id, kind="stable")
    return _index_digest((target_id[o], identity[o], localization[o]))


def _check_provenance(src, what: str) -> None:
    """Every part of ``src`` (a table; a dataset's own schema and each of
    its files' or children's, ``scorer._metadata_of``) records one search
    space, and not a stale one (C36; Codex's review of PR C at d84c3cc, M1:
    a dataset of a current and a stale family partition passed or failed by
    file order, since only the first file's metadata survived reading it
    whole). Parts with and without a record are refused together; a table
    with none at all (made by hand) is not judged. Tables concatenated in
    memory keep their first's metadata only: with ``library=``, the targets
    are checked row by row against the library instead (H1)."""
    from constellation.massspec.library.search_space import SEARCH_SPACE_PROVENANCE_KEY, check_table_provenance

    key = SEARCH_SPACE_PROVENANCE_KEY.encode()
    metas = [m or {} for m in _metadata_of(src)] if not isinstance(src, pa.RecordBatch) else [src.schema.metadata or {}]
    if len({m.get(key) for m in metas}) > 1:
        raise ValueError(f"the {what} are parts of more than one search space's tables (or parts with and without "
                         f"a record of one): make them again, together, from one current search space")  # fmt: skip
    for m in metas:
        check_table_provenance(pa.table({}).replace_schema_metadata(m), what)


def _context_base(ctx, settings, plan_key: str | None) -> str:
    """What moves E besides the regime (parameters, fold, feature version)
    and the offset applied (each row's, :func:`_row_context`): the context's
    configuration, window, supply covariate, header and tight tolerances and
    parity grid, the sweep's matching settings (``scorer._sweep_record``,
    less layout and its own stamps), and the pass-1 plan's key (C36; Codex's
    review of PR C at d84c3cc, H2 and H3)."""
    d = {k: v for k, v in ctx.describe().items() if k not in ("parameters", "fold", "mu_run", "mu_source")}
    sweep = {k: v for k, v in _sweep_record(settings, {}).items() if k not in ("stamps", "mz_axis_digest")}
    raw = json.dumps({"context": d, "sweep": sweep, "plan": plan_key}, sort_keys=True, default=repr)
    return hashlib.blake2b(raw.encode(), digest_size=16).hexdigest()


def _row_context(base: str, mu_run: pa.Array, mu_source: pa.Array) -> pa.Array:
    """Each row's context: ``base`` and the offset applied to it and where
    it came from (two sweeps of one acquisition at offsets 0 and 9 ppm
    merged into a margin neither had: H2)."""
    mu = np.asarray(mu_run.to_numpy(zero_copy_only=False), np.float64)
    src = mu_source.to_pylist()
    memo: dict = {}
    out = []
    for m, s_ in zip(mu.tolist(), src, strict=True):
        key = (float(m).hex(), s_)
        if key not in memo:
            memo[key] = hashlib.blake2b(f"{base}|{key[0]}|{s_}".encode(), digest_size=16).hexdigest()
        out.append(memo[key])
    return pa.array(out, pa.string())


# ── the rows a competition reads ──────────────────────────────────────


def _conform(t: pa.Table, schema: pa.Schema, what: str) -> pa.Table:
    """``t`` as ``schema``, its columns in its order: refused if it records
    another version of it (C25: an older table failed with a KeyError), lacks
    a column, or holds a null in a non-nullable column or a negative count
    (F6: a null ``is_decoy`` was ranked as a target, a null family made a
    garbage key, counts of −3 were summed)."""
    name, version = schema.metadata[b"schema_name"], schema.metadata[b"schema_version"]
    md = t.schema.metadata or {}
    have_name, have = md.get(b"schema_name", name), md.get(b"schema_version", version)
    if have_name != name or have != version:
        raise ValueError(f"{what} is {have_name.decode()} v{have.decode()}; this code reads {name.decode()} "
                         f"v{version.decode()}: make it again with this version")  # fmt: skip
    missing = [f.name for f in schema if f.name not in t.column_names]
    if missing:
        raise ValueError(f"{what} has no {missing}: not a {name.decode()} v{version.decode()}")
    cols = []
    for f in schema:
        col = t.column(f.name)
        if col.type != f.type:
            col = col.cast(f.type)
        if not f.nullable and col.null_count:
            raise ValueError(f"{what} has a null {f.name}, which {name.decode()} never holds")
        if f.name.startswith("n_") and len(col) and pc.min(col).as_py() < 0:
            raise ValueError(f"{what} has a negative {f.name}")
        cols.append(col)
    return pa.table(cols, schema=schema)


def _one(t: pa.Table, name: str, what: str):
    """The one value of ``t``'s column ``name``, refused if several."""
    seen = pc.unique(t.column(name)).to_pylist()
    if len(seen) != 1:
        raise ValueError(f"{what} holds rows of {len(seen)} {name} values ({seen[:4]}): one competition is of one")
    return seen[0]


def _decoy_sets(t: pa.Table) -> np.ndarray:
    """Each row's decoy set: a decoy's, 0 where it records none (as
    ``quant.targets`` writes a decoy of no set); −1 for a target."""
    decoy = t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    sets = pc.fill_null(t.column("decoy_set"), 0).to_numpy().astype(np.int64)
    # A decoy's set in its own range before −1 marks the targets (C36;
    # Codex's review of PR C at d84c3cc, L1: a decoy of set −1 was taken for
    # a target's sentinel and passed the one-set check).
    if (decoy & (sets < 0)).any():
        raise ValueError(f"a decoy's decoy_set is {int(sets[decoy & (sets < 0)][0])}: a set is an integer in "
                         f"0..32767")  # fmt: skip
    return np.where(decoy, sets, -1)


def _check_decoy_sets(*tables: pa.Table, what: str) -> None:
    """One decoy set competes with the targets (C21; ``library.decoys``: the
    extra sets are entrapment, and which compete is the FDR's choice): rows
    of decoys of two sets are refused, never ranked together."""
    seen = np.unique(np.concatenate([_decoy_sets(t) for t in tables]))
    seen = seen[seen >= 0]
    if seen.size > 1:
        raise ValueError(f"{what} holds decoys of sets {seen.tolist()}: one decoy set competes with the targets; "
                         f"compete each set apart (compete_ladder(decoy_set=))")  # fmt: skip


def _check_ranked(t: pa.Table, what: str) -> None:
    """C20: a candidate with no channel in range has no score to rank."""
    if t.num_rows and pc.min(t.column("n_in_range")).as_py() < 1:
        raise ValueError(f"{what} ranks a candidate with no channel in range: its E of 0 is no evidence (count it "
                         f"in n_uninformative)")  # fmt: skip


def _ranked(t: pa.Table) -> pa.Table:
    """The rows with a channel in range (C20)."""
    return t.filter(pc.greater_equal(t.column("n_in_range"), 1))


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
    """What a partition keeps of its rows (module docstring), in row order,
    each marked with the K it was kept at (C22). Rows already kept at a
    smaller K cannot be kept at a larger one."""
    if t.num_rows == 0:
        return t
    kept_at = t.column("k")
    if kept_at.null_count < t.num_rows and pc.min(kept_at).as_py() < k:
        raise ValueError(f"rows kept at K={pc.min(kept_at).as_py()} cannot be kept at k={k}: their partitions "
                         f"dropped what ranks below K")  # fmt: skip
    s = _select(t, k)
    keep = s["top"] | (s["fam_best"] & (s["family_rank"] >= 0) & (s["family_rank"] < 2)) | s["decoy_best"]
    out = t.filter(pa.array(keep))
    i = out.schema.get_field_index("k")
    return out.set_column(i, out.schema.field(i), pa.array(np.full(out.num_rows, k, np.int32), pa.int32()))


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


def _partial_rows(ev: pa.Table, plan, local: np.ndarray, families: FamilyIndex, *, context: str,
                  decoy_set: int) -> pa.Table:  # fmt: skip
    """Pass 1's (or pass 2's) rows of a chunk's evidence, each with its
    families and context (C36), refused where a row's population is not the
    index's (M2: a decoy scored as a target in a target's family) or a
    decoy's set is not the one that competes (H4: a partition's pruning
    dropped a decoy of another set before the merge could see it, so the
    outcome depended on the partitions)."""
    tid = ev.column("target_id").to_numpy()
    ident, loc = families.lookup(tid)
    if ev.column("is_decoy").null_count:
        raise ValueError("a competing target's is_decoy is null")
    decoy = ev.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    if (decoy != families.decoys(tid)).any():
        raise ValueError("a scored target's is_decoy is not the family index's: the index was made of another "
                         "population")  # fmt: skip
    sets = _decoy_sets(ev)
    if (sets[decoy] != decoy_set).any():
        raise ValueError(f"a scored decoy of set {int(sets[decoy][sets[decoy] != decoy_set][0])} where set "
                         f"{decoy_set} competes: one decoy set competes with the targets (C21); leave the others "
                         f"out of the plan (compete_ladder(decoy_set=))")  # fmt: skip
    col = {
        **{f.name: ev.column(f.name) for f in LADDER_PARTIAL_TABLE if f.name in ev.column_names},
        # The compiled m/z: a target's own column may be null or absent
        # (computed from its sequence and charge; M1).
        "precursor_mz": pa.array(np.asarray(plan.precursor_mz, np.float64)[local]),
        "identity_family": pa.array(ident.astype(np.int64)),
        "localization_family": pa.array(loc.astype(np.int64)),
        "k": pa.nulls(ev.num_rows, pa.int32()),
        "context": _row_context(context, ev.column("mu_run"), ev.column("mu_source")),
    }  # fmt: skip
    out = pa.table({f.name: col[f.name] for f in LADDER_PARTIAL_TABLE}, schema=LADDER_PARTIAL_TABLE)
    _check_finite(out, "competition")
    return out


def _counts(t: pa.Table) -> pa.Table:
    """Per (acquisition, scan): the ranked candidates and decoys, and the
    eligible with no channel in range (C20), of every row scored."""
    if t.num_rows == 0:
        return LADDER_SCAN_COUNT_TABLE.empty_table()
    ranked = pc.greater_equal(t.column("n_in_range"), 1)
    x = pa.table({
        "acquisition_id": t.column("acquisition_id"), "scan": t.column("scan"),
        "c": pc.cast(ranked, pa.int64()),
        "d": pc.cast(pc.and_(ranked, t.column("is_decoy")), pa.int64()),
        "u": pc.cast(pc.invert(ranked), pa.int64()),
    })  # fmt: skip
    g = x.group_by(["acquisition_id", "scan"]).aggregate([("c", "sum"), ("d", "sum"), ("u", "sum")])
    return pa.table({
        "acquisition_id": g.column("acquisition_id"),
        "scan": g.column("scan"),
        "n_candidates": g.column("c_sum"),
        "n_decoys": g.column("d_sum"),
        "n_uninformative": g.column("u_sum"),
    }, schema=LADDER_SCAN_COUNT_TABLE)  # fmt: skip


def _sum_counts(t: pa.Table) -> pa.Table:
    """Counts summed per (acquisition, scan)."""
    if t.num_rows == 0:
        return LADDER_SCAN_COUNT_TABLE.empty_table()
    names = ("n_candidates", "n_decoys", "n_uninformative")
    g = t.group_by(["acquisition_id", "scan"]).aggregate([(n, "sum") for n in names])
    return pa.table({
        "acquisition_id": g.column("acquisition_id"),
        "scan": g.column("scan"),
        **{n: pc.cast(g.column(f"{n}_sum"), pa.int64()) for n in names},
    }, schema=LADDER_SCAN_COUNT_TABLE)  # fmt: skip


def _scored_queries(t: pa.Table) -> pa.Table:
    """Each query scored and at how many scans (C22), of every row scored."""
    if t.num_rows == 0:
        return LADDER_SCORED_QUERY_TABLE.empty_table()
    g = t.group_by(["acquisition_id", "query"]).aggregate([("scan", "count")])
    return pa.table({"acquisition_id": g.column("acquisition_id"), "query": g.column("query"),
                     "n_scans": pc.cast(g.column("scan_count"), pa.int64())},
                    schema=LADDER_SCORED_QUERY_TABLE)  # fmt: skip


def _mark(batch, given: tuple[str, ...] | None, parameters) -> str | None:
    """The experimental mark of a competition reducer's rows, as
    ``LadderScorer`` makes it (D51, D60; C29): the paths the sweep's plan
    takes, then those the parameters' fit took, as a JSON list; None for
    none."""
    paths = _batch_experimental(batch, given, parameter_experimental(parameters))
    return json.dumps(list(paths)) if paths else None


def _union_mark(*tables: pa.Table, metadata: tuple[list[str], ...] = ()) -> str | None:
    """The competition's mark (C29): the sorted union of the experimental
    paths any row of ``tables`` names (``canonical_experimental``) and those
    its inputs' metadata named (``metadata``, :func:`_metadata_marks`; C30:
    a mark held only in an input's metadata was dropped with it), as a JSON
    list; None where none names any. A margin is a difference of two
    scores, so a candidate ranked against an experimental row is as
    experimental as that row: the mark is the competition's, not the
    row's. The rows are those the merge kept (``_keep``; C30, the Claude
    review's F5): within one sweep every row carries the sweep's mark, so a
    dropped row names nothing a kept one does not."""
    from constellation.massspec.sweep.queries import canonical_experimental, experimental_paths_of

    marks = set()
    for t in tables:
        if t.num_rows and "experimental" in t.column_names:
            marks.update(m for m in pc.unique(t.column("experimental")).to_pylist() if m is not None)
    rows = [experimental_paths_of(m, "a competition row") for m in sorted(marks)]
    paths = canonical_experimental(*rows, *metadata)
    return json.dumps(paths) if paths else None


def _metadata_marks(*named: tuple[pa.Table, str]) -> tuple[list[str], ...]:
    """The experimental paths each input's schema metadata names
    (:data:`EXPERIMENTAL_KEY`, what a sweep's outputs are stamped with), read
    before :func:`_conform` rebuilds the input under the bare schema (C30,
    the Claude review's F2: ``merge_partials`` and ``localize`` lost a mark
    held only there, which ``ladder_precursor_scores`` keeps, D51)."""
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY, experimental_paths_of

    return tuple(experimental_paths_of((t.schema.metadata or {}).get(EXPERIMENTAL_KEY), f"{what}'s metadata")
                 for t, what in named)  # fmt: skip


def _marked(table: pa.Table, mark: str | None) -> pa.Table:
    """``table`` with its competition's mark in its schema metadata too
    (:data:`EXPERIMENTAL_KEY`; C30), as a sweep's outputs and
    ``ladder_precursor_scores`` carry it (D51, D52)."""
    from constellation.massspec.sweep.queries import EXPERIMENTAL_KEY

    if mark is None:
        return table
    return table.replace_schema_metadata({**(table.schema.metadata or {}), EXPERIMENTAL_KEY: mark.encode()})


def _check_reducer(reducer, pass_, role) -> None:
    """What both competition reducers check of themselves (C25): parameters
    of this code's feature set (as the scorer's reducers), warned of where
    their fit was experimental, the experimental paths given (C29), a checked family
    index, an acquisition id, a pass and role as the scorer checks them (one
    implementation, ``scorer._check_role``); then their own copy of the
    parameters and its key (D36)."""
    if reducer.context.parameters is None:
        raise ValueError("competition scores with parameters")
    check_feature_set(reducer.context.parameters)
    # Parameters fitted on labelled rows mark every score made with them,
    # and are warned of, as the scorer's are (D60; C29).
    _warn_fitted(reducer.context.parameters)
    object.__setattr__(reducer, "experimental", _check_experimental(reducer.experimental))
    if not isinstance(reducer.families, FamilyIndex):
        raise TypeError(f"families must be a FamilyIndex; got {type(reducer.families).__name__}")
    object.__setattr__(reducer, "acquisition_id", _check_acquisition(reducer.acquisition_id))
    pass_, role = _check_role(pass_, role)
    object.__setattr__(reducer, "pass_", pass_)
    object.__setattr__(reducer, "max_queries", _check_max_queries(reducer.max_queries))
    object.__setattr__(reducer, "decoy_set", _check_decoy_set(reducer.decoy_set))
    if reducer.plan_key is not None and not isinstance(reducer.plan_key, str):
        raise ValueError(f"plan_key must be a string (the pass-1 plan's digest) or None; got {reducer.plan_key!r}")
    # The reducer's own copy of the parameters and its key, checked again
    # before every batch, as LadderScorer does (Codex's second re-review of
    # PR A, B; D36).
    snapshot = reducer.context.parameters.snapshot()
    object.__setattr__(reducer, "context", replace(reducer.context, parameters=snapshot))
    object.__setattr__(reducer, "_key", snapshot.key())
    if reducer.context.g == "purity" and reducer.totals is None:
        raise ValueError("these parameters' g is the purity's: give the run's window totals (totals=...)")


@dataclass(frozen=True)
class LadderCompetitor:
    """Pass 1 as a sweep reducer (module docstring). ``k`` is the number of
    candidates kept per scan; ``totals`` as for ``LadderScorer``;
    ``pass_`` / ``role`` the search's (M9; ``localization`` is pass 2's)."""

    context: LadderContext
    families: FamilyIndex
    totals: Any = None
    acquisition_id: int = 0
    k: int = 20
    max_queries: int = 2048
    pass_: int = 1
    role: str = "search"
    #: As ``LadderScorer``'s: the paths the sweep's whole plan takes (what
    #: ``compete_ladder`` gives), or None for each batch's plan's (C29).
    experimental: tuple[str, ...] | None = None
    #: The decoy set that competes (C21): a scored decoy of another is
    #: refused before any row is kept, in every partition alike (C36, H4).
    decoy_set: int = 0
    #: The pass-1 plan's digest (``scorer._plan_digest``), in every row's
    #: context (C36, H3); ``compete_ladder`` gives it.
    plan_key: str | None = None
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
        _check_reducer(self, self.pass_, self.role)
        if self.role == _LOCALIZATION:
            raise ValueError("role 'localization' is pass 2's (LadderLocalizer): a search's candidates have a role "
                             "of their own")  # fmt: skip
        object.__setattr__(self, "k", _check_k(self.k))

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        # Stamped as the scorer's outputs are, so that its part files carry
        # the mark (D52; C29).
        named = _output_experimental(self.experimental, parameter_experimental(self.context.parameters))
        return {"ladder_partials": _stamped(LADDER_PARTIAL_TABLE, named),
                "ladder_scan_counts": _stamped(LADDER_SCAN_COUNT_TABLE, named),
                "ladder_scored_queries": _stamped(LADDER_SCORED_QUERY_TABLE, named)}  # fmt: skip

    def reduce(self, batch) -> dict[str, pa.Table]:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        kept, counts, queries = [], [], []
        mark = _mark(batch, self.experimental, self.context.parameters)
        # Each chunk on a batch of its own, as LadderScorer scores (Codex's
        # review of PR A, M9), its populations checked where rows are made,
        # and kept as it is made (keeping is associative). Every row scored
        # is counted; only those with a channel in range are ranked (C20).
        context = _context_base(self.context, batch.settings, self.plan_key)
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            ev = _evidence_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role, self._key, mark)
            rows = _partial_rows(ev, sub.plan, lc.query, self.families, context=context, decoy_set=self.decoy_set)
            kept.append(_keep(_ranked(rows), self.k))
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


_NP = {pa.int64(): np.int64, pa.int8(): np.int8, pa.int16(): np.int16, pa.float64(): np.float64}


def _opt(values, typ: pa.DataType, mask: np.ndarray) -> pa.Array:
    """``values`` where ``mask``, null elsewhere."""
    mask = np.asarray(mask, bool)
    return pa.array(np.where(mask, values, 0).astype(_NP[typ]), typ, mask=~mask)


def _neutral(mz: np.ndarray, z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    with np.errstate(invalid="ignore"):
        return np.where(z > 0, (mz - PROTON_MASS) * z, np.nan)


@dataclass(frozen=True)
class _Scored:
    """What the partitions' ``ladder_scored_queries`` say (M3, C22): which
    queries were scored, at how many (query, scan) pairs in all, and in
    which acquisitions."""

    contains: Callable[[np.ndarray], np.ndarray]
    n_scans: int
    acquisitions: frozenset


def _check_counts(t: pa.Table, counts: pa.Table, acquisition: int, kept: int | None = None) -> pa.Table:
    """``counts`` summed per scan, checked against the partials (M4): one
    acquisition, every partial scan counted, no ranked count without
    partials, no scan with more kept rows or decoys than it counted; and,
    given the K the partitions ``kept`` (C36; Codex's review of PR C at
    d84c3cc, M3: one partial row of three merged at k=3 as a scan of three
    candidates, the other two lost), at least min(K, candidates) rows per
    scan, a decoy wherever one was counted, and no more targets than the
    scan's targets."""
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
    n_unin = cnt.column("n_uninformative").to_numpy()[co]
    scan = t.column("scan").to_numpy()
    us, n_rows = np.unique(scan, return_counts=True)
    at = np.searchsorted(cs, us)
    ok = at < cs.size
    ok[ok] = cs[at[ok]] == us[ok]
    if not ok.all():
        raise ValueError(f"scan {int(us[~ok][0])} has partial rows and no count: give the same sweep's "
                         f"ladder_scan_counts")  # fmt: skip
    # A scan whose every candidate had no channel in range is counted and
    # has no partial rows (C20); one with ranked candidates must have some.
    extra = ~_isin_sorted(cs, us) & (n_cand > 0)
    if extra.any():
        raise ValueError(f"scan {int(cs[extra][0])} is counted and has no partial rows: counts of another sweep?")
    decoy = t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    n_dec_rows = np.bincount(np.searchsorted(us, scan[decoy]), minlength=us.size)
    if (n_rows > n_cand[at]).any() or (n_dec_rows > n_dec[at]).any() or (n_dec > n_cand).any():
        raise ValueError("counts below what the partials hold: counts of another sweep?")
    if kept is not None:
        short = n_rows < np.minimum(kept, n_cand[at])
        no_decoy = (n_dec[at] > 0) & (n_dec_rows == 0)
        targets_over = (n_rows - n_dec_rows) > (n_cand[at] - n_dec[at])
        if (bad := short | no_decoy | targets_over).any():
            j = int(np.flatnonzero(bad)[0])
            raise ValueError(f"scan {int(us[j])} counts {int(n_cand[at][j])} candidates ({int(n_dec[at][j])} "
                             f"decoys) and its partials hold {int(n_rows[j])} rows ({int(n_dec_rows[j])} decoys) "
                             f"kept at K={kept}: partials lost, or counts of another sweep")  # fmt: skip
    return pa.table({"scan": pa.array(cs), "n_candidates": pa.array(n_cand), "n_decoys": pa.array(n_dec),
                     "n_uninformative": pa.array(n_unin)})  # fmt: skip


_REGIME_COLUMNS = ("parameters", "fold", "feature_version", "context")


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
        raise ValueError(f"{what} holds rows of {seen.num_rows} regimes (parameters, fold, feature version, "
                         f"scoring context): candidates scored in different regimes are not ranked together; "
                         f"compete them apart")  # fmt: skip
    return tuple(seen.column(c)[0].as_py() for c in _REGIME_COLUMNS)


def _check_partials(t: pa.Table, what: str, like: tuple | None = None) -> tuple | None:
    """One pass, one role, one regime and scoring context (C36; Codex's
    review of PR C at d84c3cc, H2: a calibrant's pass-2 row and a search's,
    and two sweeps at different offsets, merged into one ranking), families
    as C10 has them (M2), and, given ``like``, the same as another table's:
    judged on each table of a stream before a prune could drop the odd rows."""
    if t.num_rows == 0:
        return like
    got = (_one(t, "pass", what), _one(t, "role", what), _regime(t, what))
    if like is not None and got != like:
        raise ValueError(f"{what} holds rows of another pass, role or regime ({got} against {like}): one "
                         f"competition is of one search's rows")  # fmt: skip
    _check_families(t.column("identity_family").to_numpy(), t.column("localization_family").to_numpy(),
                    t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool))  # fmt: skip
    return got


def _check_scored(counts: pa.Table, scored: _Scored) -> None:
    """The scored queries account for every (query, scan) pair the counts
    count (C22): a query left out of them, or named in a table deduplicated
    after two partitions both scored it, no longer sums."""
    counted = sum(int(pc.sum(counts.column(n)).as_py() or 0) for n in ("n_candidates", "n_uninformative"))
    if counted != scored.n_scans:
        raise ValueError(f"the scored queries account for {scored.n_scans} (query, scan) pairs and the counts for "
                         f"{counted}: a query scored in two partitions, or queries left out of "
                         f"ladder_scored_queries")  # fmt: skip


def merge_partials(partials: pa.Table, counts: pa.Table, queries: pa.Table, *, k: int = 20) -> pa.Table:
    """:data:`LADDER_CANDIDATE_TABLE` from pass 1's partitions (module
    docstring): their ``ladder_partials``, ``ladder_scan_counts`` and
    ``ladder_scored_queries``, with localization fields null and reason
    ``not scored``. The partitions must be disjoint, and ``queries`` is what
    proves it (M3): a query named twice is refused, and so is a table that
    leaves a query out (its pairs no longer sum to the counts', C22), names
    another acquisition, or lacks a query a partial row names. ``k`` may
    not exceed the K the partitions kept (C22)."""
    k = _check_k(k)
    marks = _metadata_marks((partials, "the merge's partials"), (counts, "the merge's counts"),
                            (queries, "the scored queries"))  # fmt: skip
    q = _conform(queries, LADDER_SCORED_QUERY_TABLE, "the scored queries")
    qq = q.column("query").to_numpy()
    if np.unique(qq).size != qq.size:
        raise ValueError("a query was scored in two partitions: the counts would count it twice (partials of two "
                         "sweeps mixed, or overlapping partitions)")  # fmt: skip
    sq = np.sort(qq)
    scored = _Scored(lambda x: _isin_sorted(np.asarray(x, np.int64), sq),
                     int(pc.sum(q.column("n_scans")).as_py() or 0),
                     frozenset(pc.unique(q.column("acquisition_id")).to_pylist()))  # fmt: skip
    return _merge(partials, counts, k, scored, marks)


def _merge(partials: pa.Table, counts: pa.Table, k: int, scored: _Scored,
           marks: tuple[list[str], ...] = ()) -> pa.Table:  # fmt: skip
    partials = _conform(partials, LADDER_PARTIAL_TABLE, "the merge's partials")
    counts = _conform(counts, LADDER_SCAN_COUNT_TABLE, "the merge's counts")
    if partials.num_rows == 0:
        if counts.num_rows and pc.sum(counts.column("n_candidates")).as_py():
            raise ValueError("counts without partial rows: give the same sweep's ladder_partials")
        _check_scored(counts, scored)
        return _marked(LADDER_CANDIDATE_TABLE.empty_table(), _union_mark(metadata=marks))
    t = partials.combine_chunks()
    _check_finite(t, "the merge")
    _check_ranked(t, "the merge")
    if _LOCALIZATION in pc.unique(t.column("role")).to_pylist():
        raise ValueError("the merge's partials hold pass 2's rows (role 'localization'): they are localize's")
    _check_partials(t, "the merge's partials")
    _check_decoy_sets(t, what="the merge's partials")
    acq = np.unique(t.column("acquisition_id").to_numpy())
    if acq.size > 1:
        raise ValueError("partials of several acquisitions: merge one acquisition at a time")
    if scored.acquisitions - {int(acq[0])}:
        raise ValueError(f"scored queries of acquisition(s) {sorted(scored.acquisitions - {int(acq[0])})} for "
                         f"partials of acquisition {int(acq[0])}: give the same sweep's ladder_scored_queries")  # fmt: skip
    if not scored.contains(t.column("query").to_numpy()).all():
        raise ValueError("a partial row's query is not among the scored queries: give the same sweep's "
                         "ladder_scored_queries")  # fmt: skip
    kept_at = t.column("k")
    if kept_at.null_count:
        raise ValueError("partial rows no partition kept (k null): keep them at K (pass 1's) before merging")
    lo, hi = pc.min(kept_at).as_py(), pc.max(kept_at).as_py()
    if lo != hi:
        raise ValueError(f"partials kept at K from {lo} to {hi}: merge partitions kept at one K")
    if k > lo:
        raise ValueError(f"partials kept at K={lo} cannot be merged at k={k}: their partitions dropped what ranks "
                         f"below K")  # fmt: skip
    dup = t.group_by(["scan", "query"]).aggregate([("evidence", "count")])
    if pc.max(dup.column("evidence_count")).as_py() > 1:
        raise ValueError("a (scan, query) pair is in two partitions: partials of two sweeps mixed?")
    cnt = _check_counts(t, counts, int(acq[0]), kept=lo)
    _check_scored(counts, scored)
    s = _select(t, k)
    scan = t.column("scan").to_numpy()
    ev = t.column("evidence").to_numpy()
    fam = t.column("identity_family").to_numpy()
    is_decoy = t.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    dset = _decoy_sets(t)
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
    rows = t.take(pa.array(top))
    db_i = dbest[si]
    db_has = db_i >= 0
    dbi = np.maximum(db_i, 0)
    prec = pc.fill_null(t.column("precursor_id"), 0).to_numpy()
    prec_null = t.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    dm = mass[ci] - mass[top]
    col = {f.name: rows.column(f.name) for f in LADDER_PARTIAL_TABLE}
    col.update({
        "k": pa.array(np.full(top.size, k, np.int32), pa.int32()),
        "rank": pa.array((s["rank"][top] + 1).astype(np.int32)),
        "n_candidates": pa.array(cnt.column("n_candidates").to_numpy()[at].astype(np.int64)),
        "n_decoys": pa.array(cnt.column("n_decoys").to_numpy()[at].astype(np.int64)),
        "n_uninformative": pa.array(cnt.column("n_uninformative").to_numpy()[at].astype(np.int64)),
        "identity_margin": _opt(ev[top] - ev[ci], pa.float64(), has),
        "identity_competitor_query": _opt(t.column("query").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_target_id": _opt(t.column("target_id").to_numpy()[ci], pa.int64(), has),
        "identity_competitor_precursor_id": _opt(prec[ci], pa.int64(), has & ~prec_null[ci]),
        "identity_competitor_evidence": _opt(ev[ci], pa.float64(), has),
        "identity_competitor_charge": _opt(z[ci], pa.int8(), has & (z[ci] > 0)),
        "identity_competitor_delta_mass": _opt(dm, pa.float64(), has & np.isfinite(dm)),
        "identity_competitor_is_decoy": pa.array(is_decoy[ci], mask=~has),
        "identity_competitor_decoy_set": _opt(dset[ci], pa.int16(), has & is_decoy[ci]),
        "identity_reason": pa.array(np.where(has, None, "none eligible").tolist(), pa.string()),
        "localization_reason": pa.array(["not scored"] * top.size, pa.string()),
        "best_decoy_target_id": _opt(t.column("target_id").to_numpy()[dbi], pa.int64(), db_has),
        "best_decoy_evidence": _opt(ev[dbi], pa.float64(), db_has),
        "best_decoy_set": _opt(dset[dbi], pa.int16(), db_has),
    })  # fmt: skip
    for n, typ in (("query", pa.int64()), ("target_id", pa.int64()), ("precursor_id", pa.int64()),
                   ("evidence", pa.float64()), ("charge", pa.int8()), ("delta_mass", pa.float64())):  # fmt: skip
        col[f"localization_competitor_{n}"] = pa.nulls(top.size, typ)
    col["localization_margin"] = pa.nulls(top.size, pa.float64())
    # Every candidate names the competition's mark: the union over every
    # partial row, any of which may be a competitor or the best decoy (C29).
    mark = _union_mark(t, metadata=marks)
    col["experimental"] = pa.array([mark] * top.size, pa.string())
    return _marked(pa.table({f.name: col[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE),
                   mark)  # fmt: skip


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


def _cast(table, schema: pa.Schema) -> pa.Table:
    return pa.table({c.name: table.column(c.name).cast(c.type) for c in schema}, schema=schema)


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
            yield _cast(batch, schema)


def _merge_result(first, k: int, n_queries: int) -> pa.Table:
    """Pass 1's outputs merged as a stream (H2): partials kept and counts
    summed as they come, and the scored queries checked disjoint against a
    bitmap of the plan's queries (M3), their pairs summed (C22)."""
    seen = np.zeros(int(n_queries), bool)
    n_scans, acquisitions = 0, set()
    for t in _stream(first, "ladder_scored_queries"):
        q = t.column("query").to_numpy()
        if q.size and (q.min() < 0 or q.max() >= seen.size):
            raise ValueError("a scored query outside the plan: outputs of another sweep?")
        if np.unique(q).size != q.size or seen[q].any():
            raise ValueError("a query was scored in two partitions: the counts would count it twice")
        seen[q] = True
        n_scans += int(pc.sum(t.column("n_scans")).as_py() or 0)
        acquisitions.update(pc.unique(t.column("acquisition_id")).to_pylist())

    def contains(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.int64)
        ok = (x >= 0) & (x < seen.size)
        ok[ok] = seen[x[ok]]
        return ok

    partials = _Running(lambda t: _keep(t, k), LADDER_PARTIAL_TABLE.empty_table())
    like = None
    for t in _stream(first, "ladder_partials"):
        # Each part judged before the running keep prunes it (C36, H2).
        like = _check_partials(t, "pass 1's partials", like)
        partials.add(t)
    counts = _Running(_sum_counts, LADDER_SCAN_COUNT_TABLE.empty_table())
    for t in _stream(first, "ladder_scan_counts"):
        counts.add(t)
    marks = _metadata_marks(*((pa.table({}).replace_schema_metadata(first.metadata.get(n) or {}), n)
                              for n in ("ladder_partials", "ladder_scan_counts", "ladder_scored_queries")))  # fmt: skip
    return _merge(partials.result(), counts.result(), k, _Scored(contains, n_scans, frozenset(acquisitions)), marks)


# ── pass 2 ────────────────────────────────────────────────────────────


def _requests(a, b, what: str) -> np.ndarray:
    """Pass 2's requests as unique pairs: integer arrays of one length (C24:
    a short array was broadcast, a float truncated)."""
    a = _integers(a, f"{what}'s first array")
    b = _integers(b, f"{what}'s second array")
    if a.size != b.size:
        raise ValueError(f"{what}: arrays of {a.size} and {b.size} entries; one per request")
    return np.unique(_pairs(a, b))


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
    #: As :class:`LadderCompetitor`'s (C29).
    experimental: tuple[str, ...] | None = None
    #: As :class:`LadderCompetitor`'s (C36): the set that competes, and the
    #: pass-1 plan's digest (pass 2 runs on that plan narrowed, and its rows
    #: carry pass 1's key, so ``localize`` refuses another plan's rows).
    decoy_set: int = 0
    plan_key: str | None = None
    _key: str = field(default="", init=False, repr=False, compare=False)
    _groups: Any = field(default=None, init=False, repr=False, compare=False)
    _leaders: Any = field(default=None, init=False, repr=False, compare=False)
    name: ClassVar[str] = "ladder_localization"
    schema: ClassVar[pa.Schema] = LADDER_PARTIAL_TABLE
    gated: ClassVar[bool] = False
    zero_fills: ClassVar[bool] = True
    role: ClassVar[str] = _LOCALIZATION

    @property
    def joins_by_run(self) -> bool:
        """The sweep reads the run's identity (``sweep.engine.joins_by_run``)
        when a batch is joined to the run's window totals by scan number, or
        when the parameters look the run up by it (its fitted offset or its
        fold, ``LadderContext.needs_run``): as ``LadderScorer`` (D47)."""
        return self.totals is not None or self.context.needs_run

    def __post_init__(self) -> None:
        _check_reducer(self, self.pass_, self.role)
        object.__setattr__(self, "_groups", _requests(self.group_scan, self.group_family, "the requested groups"))
        object.__setattr__(self, "_leaders", _requests(self.leader_scan, self.leader_target, "the leaders"))

    @property
    def outputs(self) -> dict[str, pa.Schema]:
        named = _output_experimental(self.experimental, parameter_experimental(self.context.parameters))
        return {"ladder_localization": _stamped(LADDER_PARTIAL_TABLE, named),
                "ladder_leader_ions": _stamped(LADDER_ION_TABLE, named)}  # fmt: skip

    def reduce(self, batch) -> dict[str, pa.Table]:
        _check_unchanged(self.context.parameters, self._key)
        check_sweep(batch, self.context)
        rows, ions = [], []
        mark = _mark(batch, self.experimental, self.context.parameters)
        context = _context_base(self.context, batch.settings, self.plan_key)
        for sub in _chunks(batch, self.max_queries):
            check_population(sub.plan, sub.queries)
            lc = ladder_cells(sub, self.context, co_isolation=_co_isolation(sub, self.totals))
            ev = _evidence_rows(sub, lc, self.context, self.acquisition_id, self.pass_, self.role, self._key, mark)
            part = _ranked(_partial_rows(ev, sub.plan, lc.query, self.families, context=context,
                                         decoy_set=self.decoy_set))  # fmt: skip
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


def _own_rows(second: pa.Table, scan: np.ndarray, key: np.ndarray, by: str) -> tuple[np.ndarray, np.ndarray]:
    """Each candidate's own row in ``second`` by (scan, ``by``): whether
    there is one, and its index. ``second`` holds each pair once."""
    k2 = _pairs(second.column("scan").to_numpy(), second.column(by).to_numpy())
    o = np.argsort(k2, kind="stable")
    if k2.size and (k2[o][1:] == k2[o][:-1]).any():
        raise ValueError(f"pass 2 holds a (scan, {by}) twice: rows of two sweeps mixed?")
    kc = _pairs(scan, key)
    own = _isin_sorted(kc, k2[o])
    idx = np.zeros(kc.size, np.int64)
    idx[own] = o[np.searchsorted(k2[o], kc[own])]
    return own, idx


def _check_query_targets(candidates: pa.Table, second: pa.Table) -> None:
    """Pass 2's queries name pass 1's targets (C36; Codex's review of PR C
    at d84c3cc, H3: pass 2 of the targets permuted gave a competitor whose
    query, in pass 1, was another target): every (query, target) pair the
    candidates know, their own and their identity competitors', is pass 2's
    where pass 2 names either."""
    q = np.concatenate([candidates.column("query").to_numpy(),
                        candidates.column("identity_competitor_query").drop_null().to_numpy()])  # fmt: skip
    tid = np.concatenate([candidates.column("target_id").to_numpy(),
                          candidates.column("identity_competitor_target_id").drop_null().to_numpy()])  # fmt: skip
    known = np.unique(_pairs(q, tid))
    q2, t2 = second.column("query").to_numpy(), second.column("target_id").to_numpy()
    for a, b, a2, b2 in ((known["a"], known["b"], q2, t2), (known["b"], known["a"], t2, q2)):
        o = np.argsort(a, kind="stable")
        if a.size and (a[o][1:] == a[o][:-1]).any():
            raise ValueError("the candidates name a query with two targets (or a target at two queries)")
        at = np.searchsorted(a[o], a2)
        hit = at < a.size
        hit[hit] = a[o][at[hit]] == a2[hit]
        if (b[o][at[hit]] != b2[hit]).any():
            raise ValueError("pass 2 names a query of pass 1 with another target: pass 2 of another plan")


def _check_sufficient(candidates: pa.Table, kept: pa.Table, g1: np.ndarray, g2: np.ndarray) -> None:
    """Pass 2's kept rows are a sufficient statistic of what pass 1 knew
    (C36; Codex's review of PR C at d84c3cc, H3): every candidate's
    localization family is among its group's two kept families with a best
    E at least the candidate's, or both kept families score at least as
    well (a known member of a family pass 2 dropped, the margins otherwise
    taken against one family alone); and no kept row pass 1 did not rank
    among its candidates scores above them where they are the scan's top
    ranks (rank 1 to m with nothing missing): above the m-th, or at all
    where m is every target the scan counted (a foreign competitor)."""
    cl = candidates.column("localization_family").to_numpy()
    ev = candidates.column("evidence").to_numpy()
    loc2 = kept.column("localization_family").to_numpy()
    ev2 = kept.column("evidence").to_numpy()
    has2 = g2 >= 0
    g2c = np.maximum(g2, 0)
    in1 = loc2[g1] == cl
    in2 = has2 & (loc2[g2c] == cl)
    ok = (in1 & (ev2[g1] >= ev)) | (in2 & (ev2[g2c] >= ev)) | (~in1 & ~in2 & has2 & (ev2[g2c] >= ev))
    if not ok.all():
        j = int(np.flatnonzero(~ok)[0])
        raise ValueError(f"pass 2 kept no row of candidate target {int(candidates.column('target_id')[j].as_py())}'s "
                         f"localization family at scan {int(candidates.column('scan')[j].as_py())} and fewer than two "
                         f"families scoring as well: pass 2 lost a family pass 1 knew")  # fmt: skip
    cs = candidates.column("scan").to_numpy()
    rank = candidates.column("rank").to_numpy()
    n_cand = candidates.column("n_candidates").to_numpy()
    us, first, m = np.unique(cs, return_index=True, return_counts=True)
    top = np.zeros(us.size, np.int64)
    np.maximum.at(top, np.searchsorted(us, cs), rank)
    complete = top == m
    floor = np.full(us.size, np.inf)
    np.minimum.at(floor, np.searchsorted(us, cs), ev)
    every = complete & (m >= n_cand[first])
    known = np.unique(_pairs(cs, candidates.column("target_id").to_numpy()))
    s2 = kept.column("scan").to_numpy()
    foreign = ~_isin_sorted(_pairs(s2, kept.column("target_id").to_numpy()), known)
    at = np.searchsorted(us, s2)
    hit = at < us.size
    hit[hit] = us[at[hit]] == s2[hit]
    a = np.minimum(at, max(us.size - 1, 0))
    bad = foreign & hit & complete[a] & (every[a] | (ev2 > floor[a]))
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise ValueError(f"pass 2 kept target {int(kept.column('target_id')[j].as_py())} at scan {int(s2[j])}, "
                         f"which pass 1 did not rank among its candidates and which scores above them: pass 2 "
                         f"scored another population")  # fmt: skip


def localize(candidates: pa.Table, second: pa.Table) -> pa.Table:
    """Localization margins for ``candidates`` (from :func:`merge_partials`)
    from ``second``, pass 2's rows (``LADDER_PARTIAL_TABLE``, role
    ``localization``: every member of the candidates' identity families
    scored at their scans, or what :class:`LadderLocalizer` kept of them).
    Refuses a pass 2 of another acquisition, pass, regime or decoy set
    (C23), and a candidate pass 2 did not score (L2): its (scan, identity
    family) missing, a better E in pass 1 than any of the group's, or its
    own row with another E, query, m/z or family (C23: the candidate had
    become its own localization competitor)."""
    marks = _metadata_marks((candidates, "the candidates"), (second, "pass 2"))
    candidates = _conform(candidates, LADDER_CANDIDATE_TABLE, "the candidates")
    if candidates.num_rows == 0:
        return _marked(candidates, _union_mark(metadata=marks))
    second = _conform(second, LADDER_PARTIAL_TABLE, "pass 2").combine_chunks()
    _check_finite(candidates, "the candidates")
    _check_finite(second, "pass 2")
    _check_ranked(candidates, "the candidates")
    _check_ranked(second, "pass 2")
    acq = _one(candidates, "acquisition_id", "the candidates")
    pass_ = _one(candidates, "pass", "the candidates")
    if _one(candidates, "role", "the candidates") == _LOCALIZATION:
        raise ValueError("the candidates are pass 2's rows (role 'localization'): localize pass 1's candidates")
    if second.num_rows:
        if (other := _one(second, "acquisition_id", "pass 2")) != acq:
            raise ValueError(f"pass 2 of acquisition {other} for candidates of acquisition {acq}")
        if (other := _one(second, "pass", "pass 2")) != pass_:
            raise ValueError(f"pass 2 of pass {other} for candidates of pass {pass_}")
        if (other := _one(second, "role", "pass 2")) != _LOCALIZATION:
            raise ValueError(f"pass 2's rows have role {other!r}, not 'localization': pass 1's partials are not "
                             f"pass 2's sufficient statistic (a partition dropped positional isomers)")  # fmt: skip
    # The sets the candidates record of their competitors and best decoys
    # count too (C36; Codex's review of PR C at d84c3cc, L1).
    recorded = [candidates.column(n).drop_null() for n in ("identity_competitor_decoy_set", "best_decoy_set")]
    rec = pa.table({"is_decoy": pa.array([True] * sum(len(r) for r in recorded)),
                    "decoy_set": pa.concat_arrays([r.combine_chunks().cast(pa.int16()) for r in recorded])})  # fmt: skip
    _check_decoy_sets(candidates, second, rec, what="the candidates and pass 2")
    first, other = _regime(candidates, "the candidates"), _regime(second, "pass 2")
    if other is not None and other != first:
        raise ValueError(f"pass 2 was scored in another regime than pass 1's candidates ({other} against {first}): "
                         "localize with the same parameters, fold, feature version and scoring context (the "
                         "offset, settings and pass-1 plan, C36)")  # fmt: skip
    cs = candidates.column("scan").to_numpy()
    ci = candidates.column("identity_family").to_numpy()
    cl = candidates.column("localization_family").to_numpy()
    ctid = candidates.column("target_id").to_numpy()
    cq = candidates.column("query").to_numpy()
    cmz = candidates.column("precursor_mz").to_numpy()
    ev = candidates.column("evidence").to_numpy()
    # Where pass 2 scored a candidate's own pair it is the candidate's: one
    # query, target, E, m/z and pair of families (C23).
    own, at = _own_rows(second, cs, ctid, "target_id")
    for name, want in (("query", cq), ("evidence", ev), ("precursor_mz", cmz), ("localization_family", cl),
                       ("identity_family", ci)):  # fmt: skip
        if (second.column(name).to_numpy()[at[own]] != want[own]).any():
            raise ValueError(f"a candidate's own row in pass 2 has another {name} than in pass 1: the passes "
                             f"disagree")  # fmt: skip
    own_q, at_q = _own_rows(second, cs, cq, "query")
    if (second.column("target_id").to_numpy()[at_q[own_q]] != ctid[own_q]).any():
        raise ValueError("a candidate's query names another target in pass 2: the passes disagree")
    # C10 over both passes, and pass 1's queries in pass 2 (C36: M2, H3).
    _check_families(np.concatenate([candidates.column("identity_family").to_numpy(),
                                    second.column("identity_family").to_numpy()]),
                    np.concatenate([candidates.column("localization_family").to_numpy(),
                                    second.column("localization_family").to_numpy()]),
                    np.concatenate([candidates.column("is_decoy").to_numpy(zero_copy_only=False),
                                    second.column("is_decoy").to_numpy(zero_copy_only=False)]).astype(bool))  # fmt: skip
    _check_query_targets(candidates, second)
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
    g2 = g_second[g]
    _check_sufficient(candidates, kept, g1, g2)
    comp = np.where(loc2[g1] != cl, g1, g2)
    has = comp >= 0
    c = np.maximum(comp, 0)
    q2 = kept.column("query").to_numpy()
    prec2 = pc.fill_null(kept.column("precursor_id"), 0).to_numpy()
    prec_null = kept.column("precursor_id").is_null().to_numpy(zero_copy_only=False)
    z2 = pc.fill_null(kept.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    mz2 = kept.column("precursor_mz").to_numpy()
    zc = pc.fill_null(candidates.column("precursor_charge"), 0).to_numpy().astype(np.int64)
    dm = _neutral(mz2[c], z2[c]) - _neutral(cmz, zc)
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
        # Pass 2's rows are localization competitors: their marks join pass 1's (C29).
        "experimental": pa.array([_union_mark(candidates, second, metadata=marks)] * candidates.num_rows,
                                 pa.string()),
    })  # fmt: skip
    table = pa.table({f.name: out[f.name] for f in LADDER_CANDIDATE_TABLE}, schema=LADDER_CANDIDATE_TABLE)
    return _marked(table, table.column("experimental")[0].as_py())


# ── the leaders' ions, in their canonical order ───────────────────────

_ION_ORDER = [("scan", "ascending"), ("query", "ascending"), ("channel", "ascending")]
_ION_KEY = np.dtype([("scan", "<i8"), ("query", "<i8"), ("channel", "<i8")])
#: Rows held across the sorted runs while merging them (C26), and the
#: least a run's batch holds.
_ION_MERGE_ROWS = 1 << 18
_ION_MIN_BATCH = 256
#: Runs open at once in a merge (C36; Codex's review of PR C at d84c3cc,
#: M4: every run was opened at once, 65 of them past a limit of 64 open
#: files): more are merged a group at a time into intermediate runs first.
_ION_FAN_IN = 64


def _ion_key(t: pa.Table) -> np.ndarray:
    out = np.empty(t.num_rows, _ION_KEY)
    for name in _ION_KEY.names:
        out[name] = t.column(name).to_numpy()
    return out


def _sorted_runs(files, directory: Path, batch_rows: int) -> list[Path]:
    """Each part sorted by (scan, query, channel) on its own and written to
    ``directory`` as an Arrow file of ``batch_rows``-row batches: one part
    held at a time (a reduce call's output), never the whole output."""
    import pyarrow.parquet as pq

    runs = []
    for i, f in enumerate(files):
        t = _cast(pq.read_table(f), LADDER_ION_TABLE)
        if t.num_rows == 0:
            continue
        t = t.sort_by(_ION_ORDER)
        path = directory / f"run-{i:05d}.arrow"
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, LADDER_ION_TABLE) as writer:
            for b in t.to_batches(max_chunksize=batch_rows):
                writer.write_batch(b)
        runs.append(path)
        del t
    return runs


def _fan_in() -> int:
    """:data:`_ION_FAN_IN`, or half the files this process may still open
    where that is fewer (at least 2): the limit is the process's, not the
    merge's (Codex's probe ran it under 64)."""
    fan_in = _ION_FAN_IN
    try:
        import os
        import resource

        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        if soft != resource.RLIM_INFINITY:
            fan_in = min(fan_in, max(2, (soft - len(os.listdir("/proc/self/fd"))) // 2))
    except (ImportError, OSError, ValueError):
        pass
    return fan_in


def _merge_runs(runs: list[Path], fan_in: int | None = None) -> Iterator[pa.Table]:
    """The sorted runs merged into one sorted stream: at most ``fan_in``
    runs open at once (C36, M4), more merged a group at a time into
    intermediate sorted runs (beside the first, removed once merged) until
    ``fan_in`` or fewer remain, which are merged as they are read."""
    fan_in = _fan_in() if fan_in is None else int(fan_in)
    if fan_in < 2:
        raise ValueError(f"fan_in must be at least 2; got {fan_in}")
    runs = [Path(r) for r in runs]
    made: list[Path] = []
    level = 0
    try:
        while len(runs) > fan_in:
            nxt = []
            for g in range(0, len(runs), fan_in):
                group = runs[g : g + fan_in]
                if len(group) == 1:
                    nxt.append(group[0])
                    continue
                path = Path(tempfile.mkstemp(dir=runs[0].parent, prefix=f"merge-{level}-", suffix=".arrow")[1])
                made.append(path)
                with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, LADDER_ION_TABLE) as writer:
                    for piece in _merge_open(group):
                        for b in piece.to_batches():
                            writer.write_batch(b)
                nxt.append(path)
            for r in runs:
                if r in made and r not in nxt:
                    r.unlink()
                    made.remove(r)
            runs, level = nxt, level + 1
        yield from _merge_open(runs)
    finally:
        for r in made:
            r.unlink(missing_ok=True)


def _merge_open(runs: list[Path]) -> Iterator[pa.Table]:
    """The sorted runs merged into one sorted stream (a k-way merge, C26):
    each run's next batch held, and at each step every held row up to the
    least of the runs' last held keys given, sorted. What is held is a batch
    per run, and every run is open: :func:`_merge_runs` bounds how many."""
    files = [pa.OSFile(str(p), "rb") for p in runs]
    try:
        readers = [pa.ipc.open_file(f) for f in files]
        nxt = [0] * len(readers)
        held: list[pa.Table | None] = [None] * len(readers)
        keys: list[np.ndarray | None] = [None] * len(readers)
        while True:
            for i, r in enumerate(readers):
                while (held[i] is None or held[i].num_rows == 0) and nxt[i] < r.num_record_batches:
                    held[i] = pa.Table.from_batches([r.get_batch(nxt[i])], schema=LADDER_ION_TABLE)
                    keys[i] = _ion_key(held[i])
                    nxt[i] += 1
            active = [i for i in range(len(readers)) if held[i] is not None and held[i].num_rows]
            if not active:
                return
            bound = np.array([min((keys[i][-1] for i in active), key=lambda x: tuple(x.tolist()))], _ION_KEY)
            pieces = []
            for i in active:
                n = int(np.searchsorted(keys[i], bound, side="right")[0])
                if n:
                    pieces.append(held[i].slice(0, n))
                    held[i], keys[i] = held[i].slice(n), keys[i][n:]
            piece = pa.concat_tables(pieces).combine_chunks()
            yield piece.take(pa.array(np.argsort(_ion_key(piece), kind="stable")))
    finally:
        for f in files:
            f.close()


class _LeaderIons:
    """The leaders' ion rows in canonical order (L3: scan, query, channel),
    given as a stream: from the sweep's parts, each sorted on its own and
    merged (C26: the parts were read whole, concatenated and sorted, the
    competition's peak at scale), or from a table in memory."""

    def __init__(self, schema: pa.Schema, *, table: pa.Table | None = None, runs=()):
        self.schema, self._table, self._runs = schema, table, list(runs)

    @classmethod
    def of(cls, result, name: str, schema: pa.Schema, directory: Path | None) -> _LeaderIons:
        files = [] if name in result.tables else list(result.parts.get(name, []))
        if not files:
            table = result.tables.get(name)
            if table is None or table.num_rows == 0:
                return cls(schema, table=schema.empty_table())
            return cls(schema, table=_cast(table, LADDER_ION_TABLE).sort_by(_ION_ORDER))
        base = directory if directory is not None else Path(files[0]).resolve().parent
        out = Path(tempfile.mkdtemp(dir=base, prefix="leader-ions-"))
        batch = max(_ION_MIN_BATCH, _ION_MERGE_ROWS // min(len(files), _ION_FAN_IN))
        return cls(schema, runs=_sorted_runs(files, out, batch))

    def pieces(self) -> Iterator[pa.Table]:
        if self._table is not None:
            if self._table.num_rows:
                yield self._table.replace_schema_metadata(self.schema.metadata)
            return
        for piece in _merge_runs(self._runs):
            yield piece.replace_schema_metadata(self.schema.metadata)

    def table(self) -> pa.Table:
        pieces = list(self.pieces())
        if not pieces:
            return self.schema.empty_table()
        return pa.concat_tables(pieces)


# ── the driver ────────────────────────────────────────────────────────

_COMPETITION_KEY = b"x.massspec.ladder.competition.key"


@dataclass(frozen=True)
class Competition:
    """What :func:`compete_ladder` gives: the candidate table, the leaders'
    per-ion rows (empty without pass 2), both stamped with the competition's
    provenance (M2), and each pass's sweep result (outputs on disk stay in
    their parts: nothing is read whole into them). The leaders' ions are a
    stream (:meth:`iter_leader_ions`, what :meth:`write` writes);
    :attr:`leader_ions` reads them whole, each time it is asked (C26)."""

    candidates: pa.Table
    first: Any
    second: Any = None
    ions: Any = field(default=None, repr=False)

    @property
    def leader_ions(self) -> pa.Table:
        return self.ions.table()

    def iter_leader_ions(self) -> Iterator[pa.Table]:
        return self.ions.pieces()

    def write(self, out: Path | str) -> Path:
        """``candidates.parquet`` and ``leader_ions.parquet`` in ``out``,
        each with its stamps, the leaders' ions written as they stream. Both
        are written before either replaces what is there, and both carry the
        competition's key, which :func:`read_competition` compares (C27)."""
        import pyarrow.parquet as pq

        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        dest = {name: out / f"{name}.parquet" for name in ("candidates", "leader_ions")}
        tmp = {name: path.with_name(f".{path.name}.tmp") for name, path in dest.items()}
        pq.write_table(self.candidates, tmp["candidates"])
        with pq.ParquetWriter(tmp["leader_ions"], self.ions.schema) as writer:
            for piece in self.iter_leader_ions():
                writer.write_table(piece)
        for name in ("candidates", "leader_ions"):
            tmp[name].replace(dest[name])
        return out


def read_competition(out: Path | str) -> tuple[pa.Table, pa.Table]:
    """The candidates and leader ions :meth:`Competition.write` wrote to
    ``out``, refused unless both are one competition's (C27: a failure
    between the two replacements, or files of two competitions side by
    side)."""
    import pyarrow.parquet as pq

    out = Path(out)
    tables = [pq.read_table(out / f"{name}.parquet") for name in ("candidates", "leader_ions")]
    # Each of this code's schema and version (C30, the Claude review's F1:
    # a competition written before C29, v4 and without ``experimental``,
    # was returned as if current).
    for t, schema, name in zip(tables, (LADDER_CANDIDATE_TABLE, LADDER_ION_TABLE), ("candidates", "leader ions")):
        want = (schema.metadata[b"schema_name"], schema.metadata[b"schema_version"])
        md = t.schema.metadata or {}
        have = (md.get(b"schema_name"), md.get(b"schema_version"))
        if have != want:
            raise ValueError(f"{out}'s {name} are {have[0]!r} v{have[1]!r}; this code reads {want[0].decode()} "
                             f"v{want[1].decode()}: make the competition again with this version")  # fmt: skip
    keys = [(t.schema.metadata or {}).get(_COMPETITION_KEY) for t in tables]
    if keys[0] is None or keys[0] != keys[1]:
        raise ValueError(f"{out}'s candidates and leader ions are not one competition's (keys {keys[0]!r} and "
                         f"{keys[1]!r}): write the competition again")  # fmt: skip
    return tables[0], tables[1]


def _stamp(table: pa.Table, result, name: str, record: dict) -> pa.Table:
    """``table`` with its pass's ladder stamps (``result``'s for ``name``)
    and the competition's record and ``core.stages`` key (M2). The record
    is plain JSON, never coerced (C25: a numpy pass was written as a string,
    under another key)."""
    from constellation.core.stages import stage_key

    meta = {k: v for k, v in result.metadata.get(name, {}).items() if k.startswith(b"x.massspec.")}
    rec = json.loads(json.dumps(record, allow_nan=False))
    meta[b"x.massspec.ladder.competition"] = json.dumps(rec).encode()
    meta[_COMPETITION_KEY] = stage_key(**rec).encode()
    return table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})


def _competing(targets: pa.Table, decoy_set: int) -> pa.Table:
    """The targets and the decoys of ``decoy_set`` (C21): the other sets'
    decoys are left out before the sweep, so they cost nothing and rival
    nothing. Targets holding decoys of other sets and none of this one are
    refused: the set named is not theirs."""
    if "is_decoy" not in targets.column_names or targets.column("is_decoy").null_count:
        raise ValueError("every competing target needs is_decoy: a family is of targets or of decoys")
    decoy = targets.column("is_decoy").to_numpy(zero_copy_only=False).astype(bool)
    sets = (pc.fill_null(targets.column("decoy_set"), 0).to_numpy().astype(np.int64)
            if "decoy_set" in targets.column_names else np.zeros(targets.num_rows, np.int64))  # fmt: skip
    other = decoy & (sets != decoy_set)
    if other.any() and not (decoy & (sets == decoy_set)).any():
        raise ValueError(f"the targets hold decoys of sets {np.unique(sets[other]).tolist()} and none of set "
                         f"{decoy_set}: name the set that competes (decoy_set=)")  # fmt: skip
    return targets.filter(pa.array(~other)) if other.any() else targets


def _version(schema: pa.Schema) -> str:
    return schema.metadata[b"schema_version"].decode()


def _check_current(library, families: pa.Table, targets: pa.Table) -> None:
    """Refuse a stale search space (C35; §2 decision 124, which refuses one
    everywhere): ``library`` where given, and the space ``families`` and
    ``targets`` record they came from (``SEARCH_SPACE_PROVENANCE_KEY``). A
    table that records no space (made by hand, or targets from no search
    space) is not judged; families made before the record are refused by
    their fingerprint's version."""
    from constellation.massspec.library.search_space import check_search_space_layout, check_table_provenance

    if library is not None:
        check_search_space_layout(library)
    check_table_provenance(families, "families")
    check_table_provenance(targets, "targets")


def _check_library_targets(library, targets: pa.Table) -> None:
    """The competing targets are ``library``'s precursors (C36; Codex's
    review of PR C at d84c3cc, H1: a target given another peptide's id, or
    its is_decoy flipped, was competed in that peptide's family, the
    families being looked up by peptide): each target's ``precursor_id`` is
    one of the library's, with its peptide, modified sequence, charge,
    is_decoy and (a decoy's) decoy set. A subset of the library, and any
    other column (a retention time given for the run), are the caller's."""
    from constellation.massspec.quant.targets import _attach_modseq

    need = ("precursor_id", "peptide_id", "modified_sequence", "precursor_charge", "is_decoy")
    missing = [c for c in need if c not in targets.column_names]
    if missing:
        raise ValueError(f"targets competed against a library need {missing}: make them with targets_from_library")
    lib = _attach_modseq(library.precursors.select(["precursor_id", "peptide_id", "charge"]), library.peptides)
    if "is_decoy" not in lib.column_names:
        lib = lib.append_column("is_decoy", pa.array(np.zeros(lib.num_rows, bool)))
    if "decoy_set" not in lib.column_names:
        lib = lib.append_column("decoy_set", pa.nulls(lib.num_rows, pa.int16()))
    lib = pa.table({"precursor_id": lib.column("precursor_id").cast(pa.int64()),
                    **{f"lib_{c}": lib.column(c) for c in ("peptide_id", "modified_sequence", "charge", "is_decoy",
                                                            "decoy_set")}})  # fmt: skip
    if pc.count_distinct(lib.column("precursor_id")).as_py() != lib.num_rows:
        raise ValueError("the library names a precursor twice")
    if targets.column("precursor_id").null_count:
        raise ValueError("a target without a precursor_id is no precursor of the library")
    sets = targets.column("decoy_set") if "decoy_set" in targets.column_names else pa.nulls(targets.num_rows, pa.int16())
    t = pa.table({"precursor_id": targets.column("precursor_id").cast(pa.int64()),
                  "peptide_id": targets.column("peptide_id"), "modified_sequence": targets.column("modified_sequence"),
                  "charge": targets.column("precursor_charge"), "is_decoy": targets.column("is_decoy"),
                  "decoy_set": sets, "__row__": pa.array(np.arange(targets.num_rows, dtype=np.int64))})  # fmt: skip
    j = t.join(lib, keys="precursor_id", join_type="left outer")
    found = pc.is_valid(j.column("lib_is_decoy"))
    if not pc.all(found).as_py():
        bad = j.filter(pc.invert(found)).column("precursor_id")[0].as_py()
        raise ValueError(f"target precursor {bad} is not the library's: compete the library's own precursors")

    def same(a, b) -> pa.ChunkedArray:
        a, b = (x.cast(pa.int64()) if pa.types.is_integer(x.type) else x for x in (a, b))
        both_null = pc.and_(pc.is_null(a), pc.is_null(b))
        return pc.or_(pc.fill_null(pc.equal(a, b), False), both_null)

    decoy = pc.fill_null(j.column("lib_is_decoy"), False)
    checks = {
        "peptide_id": same(j.column("peptide_id"), j.column("lib_peptide_id")),
        "modified_sequence": same(j.column("modified_sequence"), j.column("lib_modified_sequence")),
        "precursor_charge": same(j.column("charge"), j.column("lib_charge")),
        "is_decoy": same(j.column("is_decoy"), j.column("lib_is_decoy")),
        "decoy_set": pc.or_(pc.invert(decoy), same(pc.fill_null(j.column("decoy_set").cast(pa.int64()), 0),
                                                   pc.fill_null(j.column("lib_decoy_set").cast(pa.int64()), 0))),
    }  # fmt: skip
    for name, ok in checks.items():
        if not pc.all(ok).as_py():
            bad = j.filter(pc.invert(ok)).slice(0, 1).to_pylist()[0]
            col = name.replace("precursor_", "")
            raise ValueError(f"target precursor {bad['precursor_id']} has another {name} than the library's "
                             f"({bad[col]!r} against {bad['lib_' + col]!r}): a target is its library precursor's, "
                             f"families and decoys alike")  # fmt: skip


def compete_ladder(
    bundle: Path | str,
    targets: pa.Table,
    families,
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
    decoy_set: int = 0,
    library=None,
    expected: str | None = None,
) -> Competition:
    """Every target eligible at each MS2 scan of ``bundle`` scored and
    ranked (module docstring). ``families`` is ``PEPTIDE_FAMILY_TABLE`` of
    the library ``targets`` came from (a table, or a dataset of its
    partitions), checked against ``library`` (that library) or ``expected``
    (its population fingerprint) where given: without either, families
    computed over another population pass on their own stamp (C24). The
    other settings are ``score_ladder``'s (``parity_offset`` among them, for
    the parity configuration: M6), and pass 2 uses the same. ``pass_`` /
    ``role`` are the search's, on every candidate (M9); pass 2's rows have a
    role of their own, ``localization``. The targets compete with the decoys
    of ``decoy_set`` alone (C21)."""
    k = _check_k(k)
    pass_, role = _check_role(pass_, role)
    if role == _LOCALIZATION:
        raise ValueError("role 'localization' is pass 2's: a search's candidates have a role of their own")
    acquisition_id = _check_acquisition(acquisition_id, required=True)
    max_queries = _check_max_queries(max_queries)
    decoy_set = _check_decoy_set(decoy_set)
    if not isinstance(localization, (bool, np.bool_)):
        raise ValueError(f"localization must be True or False; got {localization!r}")
    # Families are closed over a whole population (§2, H6 of Codex's
    # second review): only a table that records the population it was
    # computed over is taken, against the search's library where given, and
    # that population goes into the stamp, so two competitions over
    # differently computed families never compare.
    # Every part of a dataset judged before it is read whole (C36, M1).
    _check_provenance(families, "families")
    _check_provenance(targets, "targets")
    families = _as_table(families)
    if not isinstance(targets, pa.Table):
        targets = targets.to_table() if hasattr(targets, "to_table") else pa.table(targets)
    population = check_family_population(families, library=library, expected=expected)
    # A search space made by older code is refused here (PI, 2026-12-28;
    # C35; refused by every reader, §2 decision 124): its decoys and routes are not
    # what the families and margins assume. Judged on the library where
    # given, and on what the families and targets record of the space they
    # came from, so that tables saved over a stale space and competed in a
    # later process are refused too.
    _check_current(library, families, targets)
    if library is not None:
        _check_library_targets(library, targets)
    targets = _competing(targets, decoy_set)
    index = FamilyIndex.of(targets, families)
    common = dict(configuration=None, acquisition_id=acquisition_id, raw_ppm=raw_ppm, channels=channels,
                  rt_window=rt_window, isolation=isolation, mu_run=mu_run, mu_source=mu_source,
                  parity_offset=parity_offset, fold=fold, ms1_tolerance=ms1_tolerance)  # fmt: skip
    setup = _ladder_setup(bundle, targets, parameters, **common)
    plan = setup.plan
    plan_tid = np.asarray(plan.targets.column("target_id").to_numpy(), np.int64)
    plan_ident, plan_loc = index.lookup(plan_tid)
    # Pass 1's plan, query by query: in both passes' contexts, so pass 2's
    # rows bind to this plan (C36, H3).
    plan_key = _index_digest([plan_tid])
    # What the rows depend on, and nothing else (C25): not max_queries (a
    # chunk size), and whether pass 2 runs only in the record of both.
    checked = [n for n, v in (("library", library), ("expected", expected)) if v is not None]
    competition = {"k": k, "decoy_set": decoy_set, "families": _family_digest(plan_tid, plan_ident, plan_loc),
                   "family_population": population, "population_checked": checked,
                   "outputs": {"candidates": _version(LADDER_CANDIDATE_TABLE),
                               "leader_ions": _version(LADDER_ION_TABLE)}}  # fmt: skip
    # The family index travels to sweep jobs as a file beside the plan,
    # where there is a work directory (C24).
    store = None
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
        store = Path(tempfile.mkdtemp(dir=Path(work_dir).resolve(), prefix="competition-"))
    reducer = LadderCompetitor(context=setup.context, families=index.spill(store) if store else index,
                               totals=setup.totals, acquisition_id=acquisition_id, k=k, max_queries=max_queries,
                               pass_=pass_, role=role, experimental=setup.experimental, decoy_set=decoy_set,
                               plan_key=plan_key)  # fmt: skip
    first = _ladder_run(bundle, setup, reducer, layout=layout, workers=workers, work_dir=work_dir,
                        spill_dir=spill_dir,
                        extra={"pass": pass_, "role": role, "competition": {**competition, "stage": 1}})  # fmt: skip
    first_key = first.metadata["ladder_partials"][b"x.massspec.ladder.key"].decode()
    cands = _merge_result(first, k, plan.n_queries)
    record = {"competition": {**competition, "localization": bool(localization)}, "first": first_key,
              "second": None}  # fmt: skip
    if not localization or cands.num_rows == 0:
        schema = _stamp(LADDER_ION_TABLE.empty_table(), first, "ladder_partials", record).schema
        return Competition(_stamp(cands, first, "ladder_partials", record), first,
                           ions=_LeaderIons(schema, table=schema.empty_table()))  # fmt: skip
    # Pass 2 on the pass-1 plan narrowed to the candidates' families: every
    # query keeps its number (QueryPlan.take; H1) and its compiled m/z (M1),
    # and its family index is narrowed with it (C24).
    wanted = np.unique(cands.column("identity_family").to_numpy())
    plan2 = plan.take(np.flatnonzero(np.isin(plan_ident, wanted)))
    setup2 = replace(setup, plan=plan2, record={**setup.record, "targets": _plan_digest(plan2)})
    index2 = index.subset(plan2.targets.column("target_id").to_numpy())
    lead = cands.filter(pc.equal(cands.column("rank"), 1))
    localizer = LadderLocalizer(
        context=setup.context, families=index2.spill(store) if store else index2, totals=setup.totals,
        acquisition_id=acquisition_id, pass_=pass_,
        group_scan=cands.column("scan").to_numpy(), group_family=cands.column("identity_family").to_numpy(),
        leader_scan=lead.column("scan").to_numpy(), leader_target=lead.column("target_id").to_numpy(),
        max_queries=max_queries, experimental=setup.experimental, decoy_set=decoy_set, plan_key=plan_key,
    )  # fmt: skip
    second = _ladder_run(bundle, setup2, localizer, layout=layout, workers=workers, work_dir=work_dir,
                         spill_dir=spill_dir,
                         extra={"pass": pass_, "role": LadderLocalizer.role,
                                "competition": {**competition, "stage": 2, "first": first_key}})  # fmt: skip
    kept = _Running(_keep_localization, LADDER_PARTIAL_TABLE.empty_table())
    for t in _stream(second, "ladder_localization"):
        kept.add(t)
    cands = localize(cands, kept.result())
    record["second"] = second.metadata["ladder_localization"][b"x.massspec.ladder.key"].decode()
    # The leaders' ions only (bounded by the leaders), in a canonical order
    # (L3: by scan, query, channel), merged from sorted parts (C26).
    schema = _stamp(LADDER_ION_TABLE.empty_table(), second, "ladder_leader_ions", record).schema
    ions = _LeaderIons.of(second, "ladder_leader_ions", schema, store)
    return Competition(_stamp(cands, first, "ladder_partials", record), first, second, ions=ions)
