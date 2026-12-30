"""The ladder scorer's tables (ladder-evidence plan §3.4, §3.6): evidence per
(query, MS2 scan), ion rows, and the parameters a scorer reads."""

from __future__ import annotations

import pyarrow as pa

from constellation.core.io.schemas import register_schema

__all__ = [
    "LADDER_EVIDENCE_TABLE",
    "LADDER_ION_TABLE",
    "LADDER_PARAMETER_TABLE",
    "LADDER_PARTIAL_TABLE",
    "LADDER_SCAN_COUNT_TABLE",
    "LADDER_SCORED_QUERY_TABLE",
    "LADDER_CANDIDATE_TABLE",
]

_PPM = {b"unit": b"ppm"}

_IDENTITY = [
    pa.field("acquisition_id", pa.int64(), nullable=False),
    pa.field("query", pa.int64(), nullable=False),
    pa.field("target_id", pa.int64(), nullable=False),
    pa.field("precursor_id", pa.int64(), nullable=True),
    pa.field("peptide_id", pa.int64(), nullable=True),
    # The sequence, charge and population a precursor score is written
    # under (``PRECURSOR_SCORE_TABLE`` requires them): never null from v3
    # (Codex's second re-review of PR A, F: a null one passed the roll-up
    # and failed its Parquet write).
    pa.field("modified_sequence", pa.string(), nullable=False),
    pa.field("precursor_charge", pa.int8(), nullable=False),
    pa.field("is_decoy", pa.bool_(), nullable=False),
    pa.field("decoy_set", pa.int16(), nullable=True),
    pa.field("pass", pa.int8(), nullable=False),
    pa.field("role", pa.string(), nullable=False),
]

#: One row per eligible (query, MS2 scan): E and what it was made from.
LADDER_EVIDENCE_TABLE: pa.Schema = pa.schema(
    [
        *_IDENTITY,
        pa.field("scan", pa.int64(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        # The scan's fragmentation mode (analyzer/activation/energy) and the
        # parameters' mode it was scored with (a fallback where they differ).
        pa.field("mode", pa.string(), nullable=True),
        pa.field("parameter_mode", pa.string(), nullable=True),
        # The fold the pair was scored in: k (≥ 0) by the parameters held
        # out of it, -1 pooled (deployment). Never null from v3.
        pa.field("fold", pa.int8(), nullable=False),
        # E = Σ LLR / ln 10 over the ions in range (0 with none).
        pa.field("evidence", pa.float64(), nullable=False),
        # The ladder's ions, those with a cell (in the scan's acquired range),
        # those matched (|e| ≤ W), those within the ladder score's tight raw
        # window (|x| ≤ 10 ppm), and those whose point another ion of the
        # query took in the scan (each still counted, as the prototype does).
        pa.field("n_ions", pa.int32(), nullable=False),
        pa.field("n_in_range", pa.int32(), nullable=False),
        pa.field("n_matched", pa.int32(), nullable=False),
        pa.field("n_tight", pa.int32(), nullable=False),
        pa.field("n_shared", pa.int32(), nullable=False),
        # The share of the precursor the window transmitted (§1.2).
        pa.field("transmitted_share", pa.float64(), nullable=True),
        # The co-isolation share (§1.5): as used (clipped), unclipped, and
        # whether a total covered part of its window; null without MS1.
        pa.field("purity", pa.float64(), nullable=True),
        pa.field("purity_unclipped", pa.float64(), nullable=True),
        pa.field("purity_partial", pa.bool_(), nullable=True),
        # Whether every isotope of the share's set had a channel, acquired,
        # at the brackets used (``CoIsolation.complete``); false where the
        # plan gave an isotope none even when the purity is null (Codex's
        # review of PR A, H3); null without MS1.
        pa.field("purity_complete", pa.bool_(), nullable=True),
        # The header flag (§1.2): 1 names the query, 0 another, null unknown;
        # the isotope it names.
        pa.field("header_match", pa.int8(), nullable=True),
        pa.field("header_isotope", pa.int8(), nullable=True),
        # The supply covariate g (log10; −inf for a measured 0), its bin, and
        # what it was made from: "scan" (TIC·iit), "purity" (purity·TIC·iit),
        # under a purity g "scan:unknown" / "scan:partial" /
        # "scan:incomplete" (the scan's own supply in the fallback bins, and
        # why the purity was not used), or "missing" (no TIC or injection
        # time: g null, the missing bin).
        pa.field("g", pa.float64(), nullable=True),
        pa.field("g_bin", pa.int8(), nullable=False),
        pa.field("g_source", pa.string(), nullable=False),
        # The offset the errors were corrected by (ppm), the one applied (0
        # where none was: "none"), and where it came from: "fitted", "given"
        # (or a caller's own name), "parity" (the prototype's grid of RT).
        pa.field("mu_run", pa.float64(), nullable=False, metadata=_PPM),
        pa.field("mu_source", pa.string(), nullable=False),
        # The key of the parameters that scored the row (``ParameterSet.key``):
        # what a precursor score names its engine by, row by row, so rows of
        # several parameter sets are never relabelled (Codex's review, M4).
        pa.field("parameters", pa.string(), nullable=False),
        # The version of the feature definition the row's E is of
        # (``scorer.FEATURE_SET``), row by row: a precursor score reduces
        # rows of one version only, whatever file they came from (Codex's
        # second re-review of PR A, A: rows of feature sets 1 and 2 under one
        # parameters key were reduced as one).
        pa.field("feature_version", pa.int16(), nullable=False),
        # The experimental paths the row's sweep took (a labelled plan, §1.3;
        # ``sweep.queries.EXPERIMENTAL_KEY``), as their JSON list; null where
        # it took none. Row by row, so the mark survives what schema metadata
        # does not: ``pa.concat_tables`` and an in-memory dataset keep only
        # their first table's (the Claude review of PR A after the §1.3
        # merge, F3, D51).
        pa.field("experimental", pa.string(), nullable=True),
    ],
    # v2 (Codex's review of PR A): ``purity_complete``, ``parameters``, and
    # ``mu_run`` the offset applied (0, not null, under "none"). v3 (its
    # second re-review, A and F): ``feature_version``; the sequence, charge,
    # population and fold never null. v4 (D51): ``experimental``.
    metadata={b"schema_name": b"LadderEvidenceTable", b"schema_version": b"4"},
)

#: One row per (query, MS2 scan, ion) with a cell; for the ion-row reducer,
#: one per candidate point within the sweep's raw tolerance, and one for an
#: in-range cell with none.
LADDER_ION_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("query", pa.int64(), nullable=False),
        pa.field("target_id", pa.int64(), nullable=False),
        # The pair's identity, as the evidence table has it (Codex's review
        # of PR A, M5): rows of two populations or passes never share a key;
        # and the sequence and charge whose ladder the rows are (its
        # re-review, #1: two peptides without library ids gave equal rows).
        pa.field("precursor_id", pa.int64(), nullable=True),
        pa.field("peptide_id", pa.int64(), nullable=True),
        pa.field("modified_sequence", pa.string(), nullable=False),
        pa.field("precursor_charge", pa.int8(), nullable=False),
        pa.field("is_decoy", pa.bool_(), nullable=False),
        pa.field("decoy_set", pa.int16(), nullable=True),
        pa.field("pass", pa.int8(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        pa.field("scan", pa.int64(), nullable=False),
        # The scan's fragmentation mode (null where its scan records none).
        pa.field("mode", pa.string(), nullable=True),
        pa.field("channel", pa.int32(), nullable=False),
        pa.field("ion_type", pa.int8(), nullable=False),
        pa.field("ion_number", pa.int16(), nullable=False),
        pa.field("fragment_charge", pa.int8(), nullable=False),
        pa.field("ion_class", pa.int16(), nullable=False),
        pa.field("mz_theoretical", pa.float64(), nullable=False),
        # The candidate: its point (null for a cell with none), raw error x
        # (ppm), intensity and percentile; ``selected`` where it is the cell's
        # (all rows of the scorer's per-ion output are).
        pa.field("point_index", pa.int32(), nullable=True),
        pa.field("mz_observed", pa.float64(), nullable=True),
        pa.field("error_raw", pa.float64(), nullable=True, metadata=_PPM),
        pa.field("intensity", pa.float64(), nullable=True),
        pa.field("percentile", pa.float64(), nullable=True),
        pa.field("selected", pa.bool_(), nullable=False),
        # The residual e (ppm, after the offset) and whether |e| ≤ W.
        pa.field("error", pa.float64(), nullable=True, metadata=_PPM),
        pa.field("matched", pa.bool_(), nullable=False),
        # Whether another ion of the pair selected the same point (each still
        # counted; the flag is of the selection, matched or not).
        pa.field("shared", pa.bool_(), nullable=False),
        # The cell's chance count h: how many of its 40 shadow positions
        # held a measured point, less those on the ion's own isotopes where
        # the sweep excluded them (production; under parity none is
        # excluded, so h is the pilot's, out of all 40: D50); null where the
        # sweep gave the cell none (an empty cell under matched shadows: not
        # a count of 0). Then how many positions its scan acquired, own
        # isotopes never among them where excluded, and how many of those
        # held a point (``shadow_exposed_hits``, which is h where the scan
        # acquired every position): production's chance rate is
        # (h + ½)/(exposed + 1), parity's (h + ½)/41 (D26, the Claude review
        # of PR A after the §1.3 merge, science F5).
        pa.field("chance_count", pa.int16(), nullable=True),
        pa.field("shadow_exposed", pa.int16(), nullable=True),
        pa.field("shadow_exposed_hits", pa.int16(), nullable=True),
        # The most positions the cell could expose, every position acquired:
        # the 40 less those on its ion's own isotopes where the sweep excludes
        # them (all 40 under parity); null where ``shadow_exposed`` is. What a
        # fit judges low exposure against: under production most cells
        # expose fewer than 40 with every position acquired (the Claude
        # review of PR B after the PR A merge, F6 and science F3, D61).
        pa.field("shadow_exposable", pa.int16(), nullable=True),
        # The pair's covariates: its supply bin and what g was made from, the
        # fold it was scored in (never null from v4), and the offset applied
        # (ppm).
        pa.field("g_bin", pa.int8(), nullable=False),
        pa.field("g_source", pa.string(), nullable=False),
        pa.field("fold", pa.int8(), nullable=False),
        pa.field("mu_run", pa.float64(), nullable=False, metadata=_PPM),
        # The ion's LLR (nats); null in the ion-row reducer's rows.
        pa.field("llr", pa.float64(), nullable=True),
        # The row's regime, as the evidence table has it (plan §3.7, D42):
        # the key of the parameters that scored it (null in rows made
        # without parameters, for a fit) and the feature definition's
        # version, row by row, so rows of two are told apart in one dataset.
        pa.field("parameters", pa.string(), nullable=True),
        pa.field("feature_version", pa.int16(), nullable=False),
    ],
    # v2: ``mode`` (the fit is keyed by it), the pair's identity and
    # covariates (Codex's review of PR A, M5). v3: the sequence and charge,
    # and the shadows' exposure (its re-review, #1 and #4). v4 (D42):
    # ``parameters`` and ``feature_version``; ``fold`` never null. v5 (D61):
    # ``shadow_exposable``.
    metadata={b"schema_name": b"LadderIonTable", b"schema_version": b"5"},
)

#: Long form: one row per (mode, fold, parameter, index). Metadata holds the
#: windows, edges, objective, fallbacks, run offsets and provenance
#: (``search.ladder.parameters``), and from v2 a digest of the rows, so a
#: table that lost a group or an array is refused (Codex's re-review of PR
#: A, #2); from v3 the set's whole key, so one whose description was edited
#: is refused too (its second re-review, G).
LADDER_PARAMETER_TABLE: pa.Schema = pa.schema(
    [
        pa.field("mode", pa.string(), nullable=False),
        # The fold whose pairs the parameters score (they were fitted on the
        # other); -1 for parameters fitted on every fold.
        pa.field("fold", pa.int8(), nullable=False),
        pa.field("parameter", pa.string(), nullable=False),
        pa.field("index", pa.int32(), nullable=False),
        pa.field("value", pa.float64(), nullable=False),
    ],
    # v4 (the Claude review of PR B after the PR A merge, F1, D55): a
    # production fit's table is of a fit recording its rows' feature version;
    # a v3 table is read only when it is not a production fit's.
    metadata={b"schema_name": b"LadderParameterTable", b"schema_version": b"4"},
)

#: Competition (§3.5, §3.10): what each partition keeps of a spectrum's
#: candidates, for an exact merge by scan. One row per kept (scan, query):
#: its top K, the best member of each of its two best identity families,
#: and its best decoy (a row kept for several reasons is one row).
LADDER_PARTIAL_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("scan", pa.int64(), nullable=False),
        pa.field("rt", pa.float64(), nullable=False),
        pa.field("query", pa.int64(), nullable=False),
        pa.field("target_id", pa.int64(), nullable=False),
        pa.field("precursor_id", pa.int64(), nullable=True),
        pa.field("peptide_id", pa.int64(), nullable=True),
        pa.field("modified_sequence", pa.string(), nullable=True),
        pa.field("precursor_charge", pa.int8(), nullable=True),
        pa.field("precursor_mz", pa.float64(), nullable=False),
        pa.field("is_decoy", pa.bool_(), nullable=False),
        pa.field("decoy_set", pa.int16(), nullable=True),
        # The search's pass and role (Codex's review of PR C, M9): pass 2's
        # rows are role ``localization``.
        pa.field("pass", pa.int8(), nullable=False),
        pa.field("role", pa.string(), nullable=False),
        # The regime the evidence was scored in (D42; C18): the fold, the
        # parameters' key and the feature version. One per competition.
        pa.field("fold", pa.int8(), nullable=False),
        pa.field("parameters", pa.string(), nullable=False),
        pa.field("feature_version", pa.int16(), nullable=False),
        # The scoring context (C36; Codex's review of PR C at d84c3cc, H2/H3):
        # a digest of everything else that moves E (the offset applied and
        # where it came from, the configuration, window, supply covariate,
        # header and tight tolerances, the sweep's matching settings) and of
        # the pass-1 plan's query → target mapping. One per competition: two
        # sweeps scored at other offsets, or a pass 2 of another plan, are
        # never merged or localized together. Null in rows made by hand.
        pa.field("context", pa.string(), nullable=True),
        # The experimental paths its score took, as the evidence row names
        # them (D51): a labelled plan's, then the parameters' fit's (D60);
        # null for none. In ``LADDER_CANDIDATE_TABLE``, the competition's:
        # the sorted union over every row ranked or localized with it, since
        # a margin is as experimental as its competitor (§3.10, C29).
        pa.field("experimental", pa.string(), nullable=True),
        pa.field("identity_family", pa.int64(), nullable=False),
        pa.field("localization_family", pa.int64(), nullable=False),
        # The K the partition kept this row at (pass 1; C22): a merge at a
        # larger k than its partitions kept is refused. Null in pass 2's
        # rows, which are kept by localization family, not by rank. In
        # ``LADDER_CANDIDATE_TABLE``, the k of the ranking.
        pa.field("k", pa.int32(), nullable=True),
        # E is ranked only with a channel in range (n_in_range ≥ 1; C20).
        pa.field("evidence", pa.float64(), nullable=False),
        pa.field("n_in_range", pa.int32(), nullable=False),
        pa.field("n_matched", pa.int32(), nullable=False),
        pa.field("header_match", pa.int8(), nullable=True),
    ],
    # v2: ``pass`` and ``role`` (Codex's review of PR C, M9). v3: the
    # regime, ``fold`` / ``parameters`` / ``feature_version`` (C18). v4:
    # ``k`` (the Claude review of PR C, C22). v5: ``experimental`` (C29, PR C
    # on the merged stack). v6: ``context`` (C36).
    metadata={b"schema_name": b"LadderPartialTable", b"schema_version": b"6"},
)

#: Each partition's count of the eligible candidates it scored at a scan;
#: the merge sums them. ``n_candidates`` and ``n_decoys`` count the ranked
#: (a channel in range); ``n_uninformative`` the eligible with no channel in
#: range, E 0 by convention, never ranked (C20).
LADDER_SCAN_COUNT_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("scan", pa.int64(), nullable=False),
        pa.field("n_candidates", pa.int64(), nullable=False),
        pa.field("n_decoys", pa.int64(), nullable=False),
        pa.field("n_uninformative", pa.int64(), nullable=False),
    ],
    # v2: ``n_uninformative`` (C20).
    metadata={b"schema_name": b"LadderScanCountTable", b"schema_version": b"2"},
)

#: Each partition's scored queries, one row per query: the proof that the
#: partitions are disjoint, without which their counts are not additive
#: (Codex's review of PR C, M3).
LADDER_SCORED_QUERY_TABLE: pa.Schema = pa.schema(
    [
        pa.field("acquisition_id", pa.int64(), nullable=False),
        pa.field("query", pa.int64(), nullable=False),
        # The scans the partition scored the query at: summed, the counts'
        # total, so a table with a query left out (or deduplicated) is
        # refused (C22).
        pa.field("n_scans", pa.int64(), nullable=False),
    ],
    # v2: ``n_scans`` (C22).
    metadata={b"schema_name": b"LadderScoredQueryTable", b"schema_version": b"2"},
)

_COMPETITOR = [
    # The competitor: its query, target, precursor, E, charge and neutral
    # mass difference (Da, competitor − candidate); the margin E − E_comp
    # (log10 units); null with a reason where there is none.
    ("query", pa.int64()),
    ("target_id", pa.int64()),
    ("precursor_id", pa.int64()),
    ("evidence", pa.float64()),
    ("charge", pa.int8()),
    ("delta_mass", pa.float64()),
]

#: One row per (scan, candidate) of a spectrum's global top K: its rank,
#: identity margin (over the best candidate of another identity family,
#: targets and decoys alike), localization margin (over the best member of
#: its identity family at other positions, from the targeted second pass),
#: and the spectrum's best decoy and candidate counts.
LADDER_CANDIDATE_TABLE: pa.Schema = pa.schema(
    [
        *[f for f in LADDER_PARTIAL_TABLE if f.name not in ("header_match",)],
        pa.field("header_match", pa.int8(), nullable=True),
        pa.field("rank", pa.int32(), nullable=False),
        pa.field("n_candidates", pa.int64(), nullable=False),
        pa.field("n_decoys", pa.int64(), nullable=False),
        pa.field("n_uninformative", pa.int64(), nullable=False),
        pa.field("identity_margin", pa.float64(), nullable=True),
        *[pa.field(f"identity_competitor_{n}", t, nullable=True) for n, t in _COMPETITOR],
        pa.field("identity_competitor_is_decoy", pa.bool_(), nullable=True),
        # A decoy's set (0 where a decoy records none, as targets_from_library
        # writes it); null for a target. One set competes (C21).
        pa.field("identity_competitor_decoy_set", pa.int16(), nullable=True),
        # "none eligible": no candidate of another identity family at the scan.
        pa.field("identity_reason", pa.string(), nullable=True),
        pa.field("localization_margin", pa.float64(), nullable=True),
        *[pa.field(f"localization_competitor_{n}", t, nullable=True) for n, t in _COMPETITOR],
        # "none eligible": the family has no other localization at the scan;
        # "not scored": the second pass was not run.
        pa.field("localization_reason", pa.string(), nullable=True),
        pa.field("best_decoy_target_id", pa.int64(), nullable=True),
        pa.field("best_decoy_evidence", pa.float64(), nullable=True),
        pa.field("best_decoy_set", pa.int16(), nullable=True),
    ],
    # v2: ``pass`` and ``role`` from the partials (M9). v3: the regime from
    # the partials (C18). v4: ``k``, ``n_uninformative`` and the decoy sets
    # (the Claude review of PR C: C20–C22). v5: ``experimental``, from the
    # partials (C29). v6: ``context``, from the partials (C36).
    metadata={b"schema_name": b"LadderCandidateTable", b"schema_version": b"6"},
)


register_schema("LadderEvidenceTable", LADDER_EVIDENCE_TABLE)
register_schema("LadderIonTable", LADDER_ION_TABLE)
register_schema("LadderParameterTable", LADDER_PARAMETER_TABLE)
register_schema("LadderPartialTable", LADDER_PARTIAL_TABLE)
register_schema("LadderScanCountTable", LADDER_SCAN_COUNT_TABLE)
register_schema("LadderScoredQueryTable", LADDER_SCORED_QUERY_TABLE)
register_schema("LadderCandidateTable", LADDER_CANDIDATE_TABLE)
