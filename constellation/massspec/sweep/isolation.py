"""Which MS2 scans a query can be matched in: its precursor's isotope
envelope through each scan's isolation window (ladder-evidence plan §1.2).

A query is eligible in a scan when an isotope of its precursor with a share
of at least ``epsilon`` is transmitted by the scan's window. Until
2026-12-24 only the monoisotopic m/z (M0) was asked about, so a DDA scan
triggered on M+1 or M+2, whose window can exclude M0, was never looked at
(181 of 8,221 confident Orbitrap PSMs in the prototype's pool), and a DIA
precursor near a window's upper edge was never looked for in the next
window, which transmits its M+1 (PI: the envelope for every sweep).

What a window transmits is a :class:`TransmissionFilter`, a registered,
interchangeable stage (``TRANSMISSION_FILTERS``) named in a plan's
:class:`Isolation` and so in its description and every key taken over it.
The first and default is the :class:`Rectangle`: 1 inside the window's
bounds, inclusive at both ends, 0 outside, so an envelope of M0 alone is
the old gate exactly. A smooth edge can be added later without a caller
changing; fitting its width belongs to the Counter, the one model that can
identify it.

Everything that decides eligibility goes through :func:`window_pairs`: the
map's window groups, counting, sizing, precursor-major reads, replay, the
dense and cell views, and a compile's acquired ranges.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa

from constellation.massspec.peptide.channels import UNBOUND_SOURCE, check_source
from constellation.massspec.sweep.schedule import ragged_arange

__all__ = [
    "ENVELOPES",
    "TRANSMISSION_FILTERS",
    "Isolation",
    "IsolationEnvelope",
    "Rectangle",
    "TransmissionFilter",
    "isolation_envelopes",
    "iter_window_pairs",
    "make_filter",
    "transmission",
    "transmitting_windows",
    "window_pairs",
    "windows_per_query",
]


@runtime_checkable
class TransmissionFilter(Protocol):
    """What an isolation window passes of each m/z: ``weight(lower, upper,
    mz)`` in [0, 1], elementwise, and ``support(lower, upper)``, the closed
    interval outside which the weight is 0 (what eligibility searches).

    An isotope is transmitted where its weight is above 0, so eligibility
    is the weight's, not the support's: a filter with
    ``positive_on_support`` declares its weight above 0 everywhere in its
    support (the rectangle), and eligibility is then the range search
    alone; for any other (a smooth edge reaching 0 at the support's ends,
    a notch) every isotope the range search finds is weighed and kept only
    where its weight is above 0, so a scan is never eligible with nothing
    transmitted (review by Codex, 2026-12-24)."""

    name: ClassVar[str]
    positive_on_support: ClassVar[bool]

    def identity(self) -> dict[str, Any]: ...

    def support(self, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def weight(self, lower: np.ndarray, upper: np.ndarray, mz: np.ndarray) -> np.ndarray: ...


TRANSMISSION_FILTERS: dict[str, type] = {}


def _register(cls: type) -> type:
    TRANSMISSION_FILTERS[cls.name] = cls
    return cls


@_register
@dataclass(frozen=True)
class Rectangle:
    """1 inside the window, its bounds included, and 0 outside: the
    instrument's nominal window, with nothing known of its edges."""

    name: ClassVar[str] = "rectangle"
    positive_on_support: ClassVar[bool] = True

    def identity(self) -> dict[str, Any]:
        return {"name": self.name}

    def support(self, lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(lower, np.float64), np.asarray(upper, np.float64)

    def weight(self, lower: np.ndarray, upper: np.ndarray, mz: np.ndarray) -> np.ndarray:
        return ((mz >= lower) & (mz <= upper)).astype(np.float64)


def make_filter(identity: dict[str, Any] | str) -> TransmissionFilter:
    """A filter from its ``identity()`` (or its name alone)."""
    if isinstance(identity, str):
        identity = {"name": identity}
    params = dict(identity)
    name = params.pop("name")
    if name not in TRANSMISSION_FILTERS:
        raise ValueError(f"unknown transmission filter {name!r}; known: {sorted(TRANSMISSION_FILTERS)}")
    return TRANSMISSION_FILTERS[name](**params)


#: What a query's isolation envelope holds (``Isolation.envelope``).
ENVELOPES = ("isotopes", "monoisotopic")


@dataclass(frozen=True)
class Isolation:
    """How a plan's queries are isolated: the window's ``transmission``
    filter, the share ``epsilon`` an isotope needs to make its query
    eligible (small, because an isotope under 1 % can be the only one
    transmitted for an abundant precursor), and the ``tail`` at which a
    query's envelope stops (its cumulative share reaching 1 - tail; the
    rest is recorded as truncated, never dropped silently). Eligibility
    decides which scans are looked at; it removes no probability: the
    transmitted share is taken over the whole envelope.

    ``envelope`` is ``"isotopes"`` (the default, the precursor's isotopes)
    or ``"monoisotopic"``: M0 alone with share 1, which is the gate every
    sweep used before 2026-12-24 (a window holds a query when its bounds
    hold the precursor m/z), kept so that the gate can still be compared
    with what was measured under it (the frozen XIC oracle)."""

    transmission: TransmissionFilter = field(default_factory=Rectangle)
    epsilon: float = 1e-3
    tail: float = 1e-6
    envelope: str = "isotopes"

    def __post_init__(self) -> None:
        if self.envelope not in ENVELOPES:
            raise ValueError(f"envelope is one of {ENVELOPES}; got {self.envelope!r}")
        if not 0.0 < self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in (0, 1]; got {self.epsilon}")
        if not 0.0 < self.tail < 1.0:
            raise ValueError(f"tail must be in (0, 1); got {self.tail}")
        # The envelope stops once what is left is at most ``tail``, so an
        # isotope left out has a share of at most ``tail``: below epsilon,
        # none of them could have made its query eligible. With tail 0.4
        # and epsilon 1e-3 an envelope stopped at M+1 and dropped an M+2
        # of 12 % (review by Codex, 2026-12-24).
        if not self.tail < self.epsilon:
            raise ValueError(
                f"tail ({self.tail}) must be below epsilon ({self.epsilon}): an isotope beyond the "
                "envelope's end could otherwise have made its query eligible"
            )

    def describe(self) -> dict[str, Any]:
        return {"transmission": self.transmission.identity(), "epsilon": self.epsilon, "tail": self.tail,
                "envelope": self.envelope}  # fmt: skip

    @classmethod
    def from_description(cls, described: dict[str, Any]) -> Isolation:
        return cls(transmission=make_filter(described["transmission"]), epsilon=float(described["epsilon"]),
                   tail=float(described["tail"]), envelope=str(described["envelope"]))  # fmt: skip


#: Isotopes computed at once per envelope; rows that need more (a peptide
#: of over about 120 residues) are computed again, twice as wide.
ENVELOPE_WIDTH = 40


@dataclass(frozen=True)
class IsolationEnvelope:
    """Each query's precursor isotopes from M0 up to a cumulative share of
    1 - tail, ragged: query ``q``'s are ``mz`` / ``share``
    ``[offsets[q]:offsets[q + 1]]``. ``truncated`` is the share beyond the
    last; ``modelled`` is False for a query whose envelope is not known (a
    bare m/z, or no charge), which has M0 alone with share 1, and a query
    without a precursor m/z has none (it is in every window)."""

    offsets: np.ndarray  # int64, (n + 1,)
    mz: np.ndarray  # float64
    share: np.ndarray  # float64
    truncated: np.ndarray  # float64, (n,)
    modelled: np.ndarray  # bool, (n,)
    #: Per query, a digest of what its envelope was computed from, set by
    #: the first query plan it is part of (``Channels.source``'s rule:
    #: ``UNBOUND_SOURCE`` until then, never None).
    source: Any = field(default=UNBOUND_SOURCE, repr=False, compare=False)

    def __post_init__(self) -> None:
        check_source(self.source)

    @property
    def n_queries(self) -> int:
        return int(self.truncated.size)

    def counts(self, queries: np.ndarray | None = None) -> np.ndarray:
        """Each query's count, or that of ``queries`` alone (their offsets
        subtracted, not the whole plan's diffed and indexed: Codex's
        re-review of §1.3 found that done for every window group)."""
        if queries is None:
            return np.diff(self.offsets)
        queries = _query_numbers(queries, self.n_queries)
        return self.offsets[queries + 1] - self.offsets[queries]

    def query_of(self) -> np.ndarray:
        """Each isotope's query."""
        return np.repeat(np.arange(self.n_queries, dtype=np.int64), self.counts())

    def take(self, queries: np.ndarray) -> IsolationEnvelope:
        queries = _query_numbers(queries, self.n_queries)
        n = self.counts(queries)
        at = ragged_arange(self.offsets[queries], n)
        offsets = np.zeros(queries.size + 1, np.int64)
        np.cumsum(n, out=offsets[1:])
        return IsolationEnvelope(offsets, self.mz[at], self.share[at], self.truncated[queries],
                                 self.modelled[queries],
                                 self.source if self.source is UNBOUND_SOURCE else self.source[queries])  # fmt: skip

    @staticmethod
    def concat(parts: Sequence[IsolationEnvelope]) -> IsolationEnvelope:
        counts = np.concatenate([p.counts() for p in parts]) if parts else np.empty(0, np.int64)
        offsets = np.zeros(counts.size + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        return IsolationEnvelope(
            offsets,
            np.concatenate([p.mz for p in parts]) if parts else np.empty(0),
            np.concatenate([p.share for p in parts]) if parts else np.empty(0),
            np.concatenate([p.truncated for p in parts]) if parts else np.empty(0),
            np.concatenate([p.modelled for p in parts]) if parts else np.empty(0, bool),
            _joined_sources([p.source for p in parts]),
        )

    def table(self) -> pa.Table:
        """One row per isotope: its query, number, m/z and share, with the
        query's ``truncated`` and ``modelled`` (a query with no row has no
        precursor m/z: nothing truncated, not modelled)."""
        q = self.query_of()
        return pa.table({
            "query": pa.array(q, pa.int64()),
            "isotope": pa.array(np.arange(q.size, dtype=np.int64) - self.offsets[q], pa.int16()),
            "mz": pa.array(self.mz, pa.float64()),
            "share": pa.array(self.share, pa.float64()),
            "truncated": pa.array(self.truncated[q], pa.float64()),
            "modelled": pa.array(self.modelled[q], pa.bool_()),
        })

    @classmethod
    def from_table(cls, table: pa.Table, n_queries: int) -> IsolationEnvelope:
        """The envelope :meth:`table` wrote, for a plan of ``n_queries``."""
        q = table.column("query").to_numpy().astype(np.int64)
        if q.size and (int(q.min()) < 0 or int(q.max()) >= n_queries):
            raise ValueError(f"an isolation envelope naming query {int(q.max())} for a plan of {n_queries} queries")
        if q.size and (np.diff(q) < 0).any():
            raise ValueError("an isolation envelope's rows are not in query order")
        offsets = np.zeros(n_queries + 1, np.int64)
        np.cumsum(np.bincount(q, minlength=n_queries), out=offsets[1:])
        truncated = np.zeros(n_queries)
        modelled = np.zeros(n_queries, bool)
        truncated[q] = table.column("truncated").to_numpy()
        modelled[q] = table.column("modelled").to_numpy(zero_copy_only=False)
        return cls(offsets, table.column("mz").to_numpy().astype(np.float64),
                   table.column("share").to_numpy().astype(np.float64), truncated, modelled)  # fmt: skip

    @classmethod
    def monoisotopic(cls, precursor_mz: np.ndarray) -> IsolationEnvelope:
        """M0 alone, share 1, for every query with a precursor m/z: the
        gate before 2026-12-24, and what a plan with no envelope has."""
        pmz = np.asarray(precursor_mz, np.float64)
        finite = ~np.isnan(pmz)
        offsets = np.zeros(pmz.size + 1, np.int64)
        np.cumsum(finite, out=offsets[1:])
        return cls(offsets, pmz[finite], np.ones(int(finite.sum())), np.zeros(pmz.size), np.zeros(pmz.size, bool))

    def points(self, epsilon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What eligibility searches: every isotope with a share of at least
        ``epsilon`` as (query, m/z), sorted by m/z (stably, so by query
        within an m/z), and the queries with no isotope (no precursor m/z),
        which every bounded window holds."""
        keep = self.share >= epsilon
        q = self.query_of()[keep]
        mz = self.mz[keep]
        by = np.argsort(mz, kind="stable")
        none = np.flatnonzero(self.counts() == 0)
        return _Points((q[by], mz[by], none), self, epsilon)

    def points_of(self, queries: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`points` of ``queries`` (ascending) alone, gathered from
        their own isotopes: the same arrays, in the same order (by m/z,
        then query, then isotope), at the cost of ``queries``, not the
        plan."""
        # Query numbers, ascending, as :meth:`counts` and :meth:`take` hold
        # theirs (the second Claude review of §1.3, L-7: ``[-1]`` died on a
        # negative size, and descending, float and bool numbers were read).
        queries = _query_numbers(queries, self.n_queries)
        if queries.size and (np.diff(queries) < 0).any():
            raise ValueError("points_of takes query numbers in ascending order")
        n = self.offsets[queries + 1] - self.offsets[queries]
        at = ragged_arange(self.offsets[queries], n)
        q = np.repeat(queries, n)
        keep = self.share[at] >= epsilon
        q, mz = q[keep], self.mz[at][keep]
        by = np.argsort(mz, kind="stable")
        return q[by], mz[by], queries[n == 0]


def _joined_sources(sources: list) -> Any:
    """Parts' sources joined: every one stamped, or none (mixed is refused,
    as ``concat_channels`` refuses it)."""
    bound = [x is not UNBOUND_SOURCE for x in sources]
    if not sources or not any(bound):
        return UNBOUND_SOURCE
    if not all(bound):
        raise ValueError("envelopes stamped by a query plan joined with envelopes not yet stamped: compile them "
                         "together")  # fmt: skip
    return np.concatenate(sources)


def _query_numbers(queries, n: int) -> np.ndarray:
    from constellation.massspec.peptide.channels import _query_numbers as check

    return check(queries, n)


class _Points(tuple):
    """:meth:`IsolationEnvelope.points`, a ``(query, mz, none)`` tuple that
    remembers its envelope, so a subset of queries is gathered from their
    own isotopes (:func:`_restrict`) rather than found by a mask over every
    query's (one byte per isotope of the plan for every batch, until Codex's
    third review of §1.5)."""

    def __new__(cls, parts, envelope: IsolationEnvelope, epsilon: float):
        out = super().__new__(cls, parts)
        out.envelope, out.epsilon = envelope, epsilon
        return out

    def __reduce__(self):
        return (_Points, (tuple(self), self.envelope, self.epsilon))


def isolation_envelopes(
    peptidoforms: Sequence[Any],
    peptide: np.ndarray,
    charge: np.ndarray,
    precursor_mz: np.ndarray,
    isolation: Isolation,
) -> IsolationEnvelope:
    """Each query's :class:`IsolationEnvelope`: for a query with a peptide
    (``peptide[q]`` into ``peptidoforms``), a charge and a precursor m/z,
    its binned envelope (``peptide.envelope.neutral_envelopes``, each
    isotope's share of the whole) placed at ``precursor_mz + (M_k - M_0) /
    z``, the plan's precursor m/z as M0 whatever gave it; M0 alone (share
    1, not modelled) for one with a precursor m/z but no peptide or charge,
    or whose binned envelope is not known (``neutral_envelopes``' NaN rows:
    an element such as selenium whose lightest isotope is not its
    monoisotopic one); nothing for one without a precursor m/z. With ``isolation.envelope ==
    "monoisotopic"``, M0 alone for every query with a precursor m/z."""
    from constellation.massspec.peptide.envelope import neutral_envelopes

    if isolation.envelope == "monoisotopic":
        return IsolationEnvelope.monoisotopic(precursor_mz)
    peptide = np.asarray(peptide, np.int64)
    charge = np.asarray(charge, np.int64)
    pmz = np.asarray(precursor_mz, np.float64)
    n = pmz.size
    finite = ~np.isnan(pmz)
    modelled = finite & (peptide >= 0) & (charge >= 1)
    used = np.unique(peptide[modelled])
    masses = np.zeros((used.size, ENVELOPE_WIDTH))
    shares = np.zeros((used.size, ENVELOPE_WIDTH))
    keep = np.zeros(used.size, np.int64)
    if used.size:
        masses, shares = neutral_envelopes([peptidoforms[p] for p in used.tolist()], n_peaks=ENVELOPE_WIDTH)
        # A peptide whose binned envelope is not known (``neutral_envelopes``'
        # NaN: selenium, iron, an impossible substitution) has M0 alone, not
        # modelled, as a bare m/z has.
        known = ~np.isnan(shares).any(axis=1)
        if not known.all():
            modelled &= np.isin(peptide, used[known])
            shares = np.where(known[:, None], shares, 0.0)
            shares[~known, 0] = 1.0
        width = ENVELOPE_WIDTH
        # A row that holds no share, or NaN, never reaches the tail, and the
        # widening below would double without end (the Claude review of §1.3:
        # with the line above removed, a selenium plan exhausted memory rather
        # than failing); so would a fault elsewhere, which the cap stops.
        if np.isnan(shares).any() or (shares.sum(axis=1) <= 0).any():
            raise RuntimeError("an envelope with no share, or a NaN one, after the unknown envelopes were set aside: "
                               "a fault")  # fmt: skip
        while True:
            reached = np.cumsum(shares, axis=1) >= 1.0 - isolation.tail
            short = ~reached.any(axis=1)
            if not short.any():
                break
            if width >= _ENVELOPE_WIDTH_CAP:
                raise RuntimeError(f"an envelope does not reach 1 − tail within {_ENVELOPE_WIDTH_CAP} isotopes: a fault")
            width *= 2
            wide_m, wide_s = neutral_envelopes([peptidoforms[p] for p in used[short].tolist()], n_peaks=width)
            masses = np.pad(masses, ((0, 0), (0, width - masses.shape[1])))
            shares = np.pad(shares, ((0, 0), (0, width - shares.shape[1])))
            masses[short], shares[short] = wide_m, wide_s
        keep = np.argmax(np.cumsum(shares, axis=1) >= 1.0 - isolation.tail, axis=1) + 1
    counts = np.where(finite, 1, 0).astype(np.int64)
    row = np.searchsorted(used, peptide)
    counts[modelled] = keep[row[modelled]]
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    mz = np.empty(total)
    share = np.empty(total)
    truncated = np.zeros(n)
    # M0 alone where the envelope is not known.
    alone = finite & ~modelled
    mz[offsets[:-1][alone]] = pmz[alone]
    share[offsets[:-1][alone]] = 1.0
    qs = np.flatnonzero(modelled)
    if qs.size:
        k = counts[qs]
        at = ragged_arange(offsets[qs], k)
        r = np.repeat(row[qs], k)
        iso = ragged_arange(np.zeros(qs.size, np.int64), k)
        z = np.repeat(charge[qs], k).astype(np.float64)
        mz[at] = np.repeat(pmz[qs], k) + (masses[r, iso] - masses[r, 0]) / z
        share[at] = shares[r, iso]
        sums = np.zeros(n)
        np.add.at(sums, np.repeat(qs, k), share[at])
        truncated[qs] = np.maximum(0.0, 1.0 - sums[qs])
    return IsolationEnvelope(offsets, mz, share, truncated, modelled)


#: The widest envelope :func:`isolation_envelopes` widens to: far wider than
#: a peptide's needs, a bound on a fault rather than a model.
_ENVELOPE_WIDTH_CAP = 1 << 14


def _restrict(points, queries: np.ndarray):
    """``points`` of ``queries`` (ascending) alone."""
    pt_q, pt_mz, none = points
    if queries.size == 0:
        return pt_q[:0], pt_mz[:0], none[:0]
    envelope = getattr(points, "envelope", None)
    if envelope is not None and queries.size * 8 < envelope.n_queries:
        return envelope.points_of(queries, points.epsilon)
    top = max(int(queries.max()), int(pt_q.max()) if pt_q.size else -1, int(none.max()) if none.size else -1) + 1
    wanted = np.zeros(top, bool)
    wanted[queries] = True
    sel = wanted[pt_q]
    return pt_q[sel], pt_mz[sel], none[wanted[none]]


@dataclass(frozen=True)
class _Windows:
    """Windows' bounds as eligibility reads them: ``free`` (no bounds),
    the filter's support ``lo`` / ``hi`` (NaN where free) and the bounds
    themselves, which a filter's weight is taken against."""

    free: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def __getitem__(self, s: slice) -> _Windows:
        return _Windows(self.free[s], self.lo[s], self.hi[s], self.lower[s], self.upper[s])


def _supports(lower, upper, isolation: Isolation) -> _Windows:
    lower = np.asarray(lower, np.float64)
    upper = np.asarray(upper, np.float64)
    free = np.isnan(lower) | np.isnan(upper)
    lo = np.full(lower.size, np.nan)
    hi = np.full(lower.size, np.nan)
    if (~free).any():
        lo[~free], hi[~free] = isolation.transmission.support(lower[~free], upper[~free])
    return _Windows(free, lo, hi, lower, upper)


def _hits(windows: _Windows, restricted, isolation: Isolation) -> tuple[np.ndarray, np.ndarray]:
    """Every (bounded window, eligible isotope) hit of ``restricted``'s
    points: window numbers and point positions, by window. A filter not
    positive on its support has each hit weighed and those at 0 dropped."""
    pt_mz = restricted[1]
    bounded = np.flatnonzero(~windows.free)
    a = np.searchsorted(pt_mz, windows.lo[bounded], side="left")
    b = np.searchsorted(pt_mz, windows.hi[bounded], side="right")
    n = np.maximum(b - a, 0)
    hit_w = np.repeat(bounded, n)
    hit_p = ragged_arange(a, n)
    if not _positive_on_support(isolation) and hit_w.size:
        keep = isolation.transmission.weight(windows.lower[hit_w], windows.upper[hit_w], pt_mz[hit_p]) > 0
        hit_w, hit_p = hit_w[keep], hit_p[keep]
    return hit_w, hit_p


def _positive_on_support(isolation: Isolation) -> bool:
    return bool(getattr(isolation.transmission, "positive_on_support", False))


def _pairs(windows: _Windows, restricted, queries: np.ndarray, isolation: Isolation) -> tuple[np.ndarray, np.ndarray]:
    pt_q, pt_mz, none = restricted
    empty = np.empty(0, np.int64)
    free = windows.free
    if queries.size == 0 or free.size == 0:
        return empty, empty
    bounded = np.flatnonzero(~free)
    hit_w, hit_p = _hits(windows, restricted, isolation)
    free_w = np.flatnonzero(free)
    pair_w = np.concatenate([hit_w, np.repeat(bounded, none.size), np.repeat(free_w, queries.size)])
    pair_q = np.concatenate([pt_q[hit_p], np.tile(none, bounded.size), np.tile(queries, free_w.size)])
    if pair_w.size == 0:
        return empty, empty
    span = np.int64(int(queries.max()) + 1)
    key = np.unique(pair_w.astype(np.int64) * span + pair_q.astype(np.int64))
    return key // span, key % span


def window_pairs(
    lower: np.ndarray,
    upper: np.ndarray,
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
    queries: np.ndarray,
    isolation: Isolation,
) -> tuple[np.ndarray, np.ndarray]:
    """Every (window, query) pair of ``queries`` (ascending) a window
    transmits: the one rule of eligibility. ``lower`` / ``upper`` are the
    windows' bounds (NaN in either: a window without bounds, which holds
    every query); ``points`` are :meth:`IsolationEnvelope.points` (the
    plan's, every query's), of which only ``queries``' count. A bounded
    window holds the queries with an eligible isotope in its filter's
    support, each once however many isotopes are there, and the queries
    with no precursor m/z. Returned sorted by (window, query)."""
    queries = np.asarray(queries, np.int64)
    return _pairs(_supports(lower, upper, isolation), _restrict(points, queries), queries, isolation)


def transmitting_windows(
    lower: np.ndarray,
    upper: np.ndarray,
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
    queries: np.ndarray,
    isolation: Isolation,
) -> np.ndarray:
    """The windows (ascending) holding at least one of ``queries``
    (ascending) by :func:`window_pairs`' rule, found without building the
    pairs: a window without bounds holds them all, a bounded one holds
    them when one of their eligible isotopes is in its filter's support
    (weighed, for a filter not positive on it) or one of them has no
    precursor m/z. What a precursor-major read asks; building every pair
    to keep only their windows held queries × windows in memory, 10⁹
    pairs for 10,000 queries without an m/z on 100,000 DDA windows
    (review by Codex, 2026-12-24)."""
    queries = np.asarray(queries, np.int64)
    windows = _supports(lower, upper, isolation)
    held = np.zeros(windows.free.size, bool)
    if queries.size == 0 or held.size == 0:
        return np.flatnonzero(held)
    restricted = _restrict(points, queries)
    held[windows.free] = True
    if restricted[2].size:
        held[:] = True
        return np.flatnonzero(held)
    bounded = np.flatnonzero(~windows.free)
    pt_mz = restricted[1]
    if _positive_on_support(isolation):
        n = (np.searchsorted(pt_mz, windows.hi[bounded], side="right")
             - np.searchsorted(pt_mz, windows.lo[bounded], side="left"))  # fmt: skip
        held[bounded[n > 0]] = True
        return np.flatnonzero(held)
    # Weighed hits a block of windows at a time, as iter_window_pairs cuts.
    hits = np.zeros(held.size, np.int64)
    hits[bounded] = np.maximum(np.searchsorted(pt_mz, windows.hi[bounded], side="right")
                               - np.searchsorted(pt_mz, windows.lo[bounded], side="left"), 0)  # fmt: skip
    for start, stop in _blocks(hits, 1 << 22):
        hit_w, _ = _hits(windows[start:stop], restricted, isolation)
        held[hit_w + start] = True
    return np.flatnonzero(held)


def _blocks(cost: np.ndarray, budget: int):
    """``[start, stop)`` blocks of consecutive items, each costing about
    ``budget`` at most (one item at least)."""
    cum = np.cumsum(np.maximum(cost, 1))
    start = 0
    while start < cost.size:
        base = cum[start - 1] if start else 0
        stop = max(int(np.searchsorted(cum, base + budget, side="right")), start + 1)
        yield start, stop
        start = stop


def iter_window_pairs(
    lower: np.ndarray,
    upper: np.ndarray,
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
    queries: np.ndarray,
    isolation: Isolation,
    budget: int = 1 << 22,
):
    """:func:`window_pairs` a block of windows at a time, each block
    building about ``budget`` pairs at most (one window at least): on a
    DDA run every scan is a window, and building every pair at once does
    not fit. Yields ``(pair_w, pair_q)`` with window numbers of the whole
    ``lower`` / ``upper``, blocks in window order."""
    queries = np.asarray(queries, np.int64)
    windows = _supports(lower, upper, isolation)
    restricted = _restrict(points, queries)
    pt_mz, none = restricted[1], restricted[2]
    free = windows.free
    hits = np.where(free, queries.size, 0).astype(np.int64)
    bounded = np.flatnonzero(~free)
    hits[bounded] = (np.searchsorted(pt_mz, windows.hi[bounded], side="right")
                     - np.searchsorted(pt_mz, windows.lo[bounded], side="left")) + none.size  # fmt: skip
    for start, stop in _blocks(hits, budget):
        w, q = _pairs(windows[start:stop], restricted, queries, isolation)
        if w.size:
            yield w + start, q


def windows_per_query(
    lower: np.ndarray, upper: np.ndarray, points: tuple[np.ndarray, np.ndarray, np.ndarray],
    queries: np.ndarray, isolation: Isolation,
) -> np.ndarray:
    """For each of ``queries`` (ascending), how many (window, isotope) hits
    building its pairs costs: an isotope in two windows counts twice, two
    isotopes in one window twice (what :func:`window_pairs` builds before
    it removes duplicates). Counted from the windows' sorted supports
    alone."""
    lower = np.asarray(lower, np.float64)
    upper = np.asarray(upper, np.float64)
    queries = np.asarray(queries, np.int64)
    free = np.isnan(lower) | np.isnan(upper)
    lo, hi = isolation.transmission.support(lower[~free], upper[~free])
    lo, hi = np.sort(lo), np.sort(hi)
    out = np.full(queries.size, int(free.sum()), np.int64)
    pt_q, pt_mz, none = points
    position = np.searchsorted(queries, pt_q)
    position = np.minimum(position, max(queries.size - 1, 0))
    mine = (queries.size > 0) & (queries[position] == pt_q) if queries.size else np.zeros(pt_q.size, bool)
    inside = np.searchsorted(lo, pt_mz[mine], side="right") - np.searchsorted(hi, pt_mz[mine], side="left")
    np.add.at(out, position[mine], inside)
    if none.size and queries.size:
        at = np.searchsorted(queries, none)
        at_c = np.minimum(at, queries.size - 1)
        hit = queries[at_c] == none
        out[at_c[hit]] += lo.size
    return out


def transmission(
    envelope: IsolationEnvelope, isolation: Isolation, queries: np.ndarray, lower: np.ndarray, upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (query, scan) pair (``queries[i]`` in a window ``lower[i]`` /
    ``upper[i]``): each isotope's transmission T_k, ragged by pair
    (``offsets``), and the transmitted share S = Σ_k p_k T_k. A window
    without bounds transmits everything (T = 1); a query with no
    precursor m/z has no isotopes and S = 1."""
    queries = np.asarray(queries, np.int64)
    # The queries' own counts, gathered (the whole plan's were made for each
    # call until Codex's third review of §1.5).
    k = envelope.offsets[queries + 1] - envelope.offsets[queries]
    offsets = np.zeros(queries.size + 1, np.int64)
    np.cumsum(k, out=offsets[1:])
    at = ragged_arange(envelope.offsets[queries], k)
    lo = np.repeat(np.asarray(lower, np.float64), k)
    hi = np.repeat(np.asarray(upper, np.float64), k)
    free = np.isnan(lo) | np.isnan(hi)
    weight = np.where(free, 1.0, isolation.transmission.weight(np.where(free, 0.0, lo), np.where(free, 0.0, hi),
                                                               envelope.mz[at]))  # fmt: skip
    share = np.zeros(queries.size)
    np.add.at(share, np.repeat(np.arange(queries.size), k), weight * envelope.share[at])
    share[k == 0] = 1.0
    return weight, offsets, share
