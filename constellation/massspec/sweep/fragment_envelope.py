"""Each fragment channel's isotope share given what each eligible scan's
window transmitted (ladder-evidence plan §1.3): the sweep's access to
``massspec.peptide.fragment_envelope``.

:meth:`QueryBatch.fragment_envelope` gives, per eligible (query, scan) pair,
sorted as :meth:`QueryBatch.eligible` and :meth:`QueryBatch.transmission`
sort them, and per fragment channel of the query, the joint share J of the
channel's isotope (``Channels.isotope``, 0 for a monoisotopic channel) and
the pair's transmitted share S. It is computed from the batch's plan as it
stands, its targets' ``modified_sequence`` (each distinct one parsed once a
call), its fragment channels and its isolation envelope, so nothing new is
written with a plan: plan IO, ``QueryPlan.take``, workers and layouts give
every query the same values, bit for bit, because each value depends on its
own query, channel and window alone.

What is not modelled is NaN, with the reason (``peptide.fragment_envelope.
REASONS``): a query whose precursor envelope is not modelled (a bare m/z,
no charge, an ``Isolation(envelope="monoisotopic")`` plan), and a channel
that is not a b or y ion without a loss.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from constellation.massspec.peptide.fragment_envelope import (
    MODELLED,
    NO_ENVELOPE,
    _distinct_rows,
    fragment_compositions,
    fragment_envelopes,
    joint_shares,
)
from constellation.massspec.sweep.schedule import ragged_arange

if TYPE_CHECKING:
    import torch

    from constellation.massspec.sweep.dense import Dense
    from constellation.massspec.sweep.reduce import QueryBatch

__all__ = ["FragmentEnvelopeRows", "fragment_envelope_rows"]

#: Entries (pair × channel) given to ``joint_shares`` at once.
_CHUNK = 1 << 18


@dataclass(frozen=True)
class FragmentEnvelopeRows:
    """:meth:`QueryBatch.fragment_envelope`. Per pair (``query``, ledger
    ``row``, the transmitted share ``share``), ragged by ``offsets``, one
    entry per fragment channel of the query, in channel order: its
    ``channel`` (ordinal among the query's fragment channels), ``joint``
    (J at the channel's isotope, per incident precursor; NaN where not
    modelled), ``reason`` (a code into ``peptide.fragment_envelope.REASONS``,
    0 where modelled), ``past_extent`` (the isotope lies past the cut of the
    fragment's own envelope at 1 − ``Isolation.tail``) and ``truncated``
    (the fragment envelope's share past that cut). ``query`` is the batch's
    numbering; ``global_query`` the plan's."""

    level: int
    query: np.ndarray
    global_query: np.ndarray
    row: np.ndarray
    share: np.ndarray
    offsets: np.ndarray
    channel: np.ndarray
    joint: np.ndarray
    reason: np.ndarray
    past_extent: np.ndarray
    truncated: np.ndarray

    @property
    def n_pairs(self) -> int:
        return int(self.query.size)

    def pair_of(self) -> np.ndarray:
        """Each entry's pair."""
        return np.repeat(np.arange(self.n_pairs, dtype=np.int64), np.diff(self.offsets))

    def conditional(self) -> np.ndarray:
        """J / S, the share among transmitted precursors (NaN where S is 0:
        nothing transmitted, the zero-transmission mask)."""
        s = self.share[self.pair_of()]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(s > 0, self.joint / np.where(s > 0, s, 1.0), np.nan)

    def to_dense(self, dense: Dense, *, conditional: bool = False) -> torch.Tensor:
        """J (or J / S) laid onto ``dense``'s ``[Q, S, C]`` axes, float64,
        NaN in padding, where not modelled, and on any slot or query these
        rows do not hold. ``dense`` is a view of the same batch at the same
        level (``QueryBatch.dense``)."""
        import torch

        if dense.level != self.level:
            raise ValueError(f"rows of MS{self.level} laid onto a dense view of MS{dense.level}")
        n_q, n_s, n_c = dense.shape
        out = np.full((n_q, n_s, n_c), np.nan)
        rows = dense.row.numpy()
        qi, si = np.nonzero(rows >= 0)
        if qi.size and self.n_pairs:
            span = int(max(rows.max(), self.row.max())) + 1
            have = qi.astype(np.int64) * span + rows[qi, si]
            by = np.argsort(have, kind="stable")
            qpos = np.searchsorted(dense.queries, self.query)
            qpos_c = np.minimum(qpos, max(n_q - 1, 0))
            mine = (qpos < n_q) & (dense.queries[qpos_c] == self.query)
            want = qpos_c.astype(np.int64) * span + self.row
            at = np.minimum(np.searchsorted(have[by], want), have.size - 1)
            found = mine & (have[by][at] == want)
            slot_q, slot_s = qi[by][at], si[by][at]
            pair = self.pair_of()
            keep = found[pair] & (self.channel < n_c)
            values = self.conditional() if conditional else self.joint
            out[slot_q[pair[keep]], slot_s[pair[keep]], self.channel[keep]] = values[keep]
        return torch.from_numpy(out)


def fragment_envelope_rows(batch: QueryBatch, level: int = 2, queries: np.ndarray | None = None) -> FragmentEnvelopeRows:
    """:meth:`QueryBatch.fragment_envelope` (module docstring). It builds an
    entry for every eligible cell, so the batch must be sized by its cells
    (a reducer declaring ``zero_fills``) and ``queries`` a strictly
    ascending subset of the batch's: checked here, the exported entry point
    (until Codex's re-review of §1.3 only the method checked, and this
    function built 288 entries for a batch sized by matches alone)."""
    from constellation.massspec.sweep.queries import _peptides, _peptidoform

    if level < 2:
        raise ValueError(f"a fragment envelope is a fragment level's (MS2 and above), not MS{level}'s")
    batch._check_sized_for_cells("fragment_envelope")
    queries = batch._subset(queries, "fragment_envelope")
    plan = batch.plan
    channels = plan.channels_for_level(level)
    if channels is None:
        raise ValueError(f"the plan has no channels at MS{level}")
    t = batch.transmission(level, queries)
    env = plan.isolation_envelope
    n_pairs = t.query.size
    qs = np.unique(t.query)
    # The ions: every fragment channel of the queries with a pair (their
    # counts gathered: the whole plan's were made for each call).
    n_ch = channels.counts(qs)
    ion_start = np.zeros(qs.size + 1, np.int64)
    np.cumsum(n_ch, out=ion_start[1:])
    ch_at = ragged_arange(channels.offsets[qs], n_ch)
    ion_q = np.repeat(qs, n_ch)
    modelled_q = env.modelled[qs]
    _, distinct, peptide = _peptides(plan.targets.column("modified_sequence").take(pa.array(qs)))
    parsed = [_peptidoform(m) for m in distinct]
    # A query whose precursor envelope is not modelled has no fragment
    # envelope. Why is the composition's reason where it has one (selenium:
    # ``isotope_reference``, an impossible substitution:
    # ``composition_unknown``), found for queries that have a sequence and a
    # charge under an envelope of isotopes; ``no_envelope`` otherwise (a bare
    # m/z, an ``Isolation(envelope="monoisotopic")`` plan). Until Codex's
    # re-review of §1.3 the sweep said ``no_envelope`` where the pure API
    # said ``isotope_reference``.
    explain = ~modelled_q & (peptide >= 0) & (plan.precursor_charge[qs] >= 1) & (plan.isolation.envelope != "monoisotopic")
    ion_peptide = np.repeat(np.where(modelled_q | explain, peptide, -1), n_ch)
    ion_modelled = np.repeat(modelled_q, n_ch)
    ion_width = np.where(ion_peptide >= 0, env.counts(ion_q), 0)
    # Each distinct ion (peptide, series, bond, loss, width) once: one ion
    # recurs at every isotope channel and in every query of its peptide
    # (Codex's review: compositions and distributions were made for each).
    key = np.column_stack([ion_peptide, channels.ion_type[ch_at].astype(np.int64),
                           channels.position[ch_at].astype(np.int64), channels.loss[ch_at].astype(np.int64),
                           ion_width, ion_modelled.astype(np.int64)])  # fmt: skip
    ions, ion_of = _distinct_rows(key)
    compositions = fragment_compositions(parsed, ions[:, 0], ions[:, 1], ions[:, 2], ions[:, 3])
    reason = compositions.reason.copy()
    # No envelope where the query has none and its composition says no more.
    reason[(ions[:, 0] < 0) | ((ions[:, 5] == 0) & (reason == MODELLED))] = NO_ENVELOPE
    width = np.where(reason == MODELLED, ions[:, 4], 0)
    envelopes = fragment_envelopes(replace(compositions, reason=reason), width, tail=plan.isolation.tail)

    # One entry per (pair, channel of its query).
    pq = np.searchsorted(qs, t.query)
    per = n_ch[pq] if n_pairs else np.zeros(0, np.int64)
    offsets = np.zeros(n_pairs + 1, np.int64)
    np.cumsum(per, out=offsets[1:])
    e_pair = np.repeat(np.arange(n_pairs, dtype=np.int64), per)
    e_ion = ragged_arange(ion_start[:-1][pq], per) if n_pairs else np.zeros(0, np.int64)
    channel = e_ion - ion_start[pq][e_pair] if e_ion.size else np.zeros(0, np.int64)
    isotope = channels.isotope[ch_at[e_ion]].astype(np.int64) if e_ion.size else np.zeros(0, np.int64)

    # T per pair and P per ion, padded alike: zero past a row's own width
    # (NaN for an ion not modelled), which adds nothing to a row's sum.
    k_t = np.diff(t.offsets)
    k = max(int(k_t.max()) if k_t.size else 0, envelopes.fragment.shape[1])
    weight = np.zeros((n_pairs, k))
    weight[np.repeat(np.arange(n_pairs), k_t), ragged_arange(np.zeros(n_pairs, np.int64), k_t)] = t.weight
    p_f, p_c = (_pad(a, k, envelopes.modelled) for a in (envelopes.fragment, envelopes.complement))
    e_distinct = ion_of[e_ion]
    joint = np.empty(e_ion.size)
    for lo in range(0, e_ion.size, _CHUNK):
        sl = slice(lo, lo + _CHUNK)
        joint[sl] = joint_shares(p_f[e_distinct[sl]], p_c[e_distinct[sl]], weight[e_pair[sl]], isotope[sl])
    e_reason = envelopes.reason[e_distinct]
    # NaN where not modelled, whatever the padding: with no modelled query
    # in the call the arrays had no columns and gave 0 (Codex's review: a
    # precursor-major unit of unmodelled queries gave 0 where scan-major,
    # beside a modelled one, gave NaN).
    joint[e_reason != MODELLED] = np.nan
    return FragmentEnvelopeRows(
        level=int(level),
        query=t.query,
        global_query=plan.global_query(t.query),
        row=t.row,
        share=t.share,
        offsets=offsets,
        channel=channel.astype(np.int64),
        joint=joint,
        reason=e_reason.astype(np.int8),
        past_extent=(e_reason == MODELLED) & (isotope >= envelopes.extent[e_distinct]),
        truncated=envelopes.truncated[e_distinct],
    )


def _pad(a: np.ndarray, k: int, modelled: np.ndarray) -> np.ndarray:
    out = np.full((a.shape[0], k), np.nan)
    out[:, : a.shape[1]] = a
    out[modelled, a.shape[1]:] = 0.0
    return out
