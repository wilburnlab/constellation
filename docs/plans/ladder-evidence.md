# Ladder Evidence (E): an MS2 proposal score, and a joint MS1+MS2 Counter that accepts

Status: draft, 2026-12-21. Reviewed adversarially 2026-12-22
([`docs/reviews/ladder-evidence-plan-2026-12-22.md`](../reviews/ladder-evidence-plan-2026-12-22.md)),
then restructured 2026-12-23 after the PI's decisions on the Counter's scope, the mass offset and the
isolation filter. Reviewed again 2026-12-24 by Codex
([`docs/reviews/ladder-evidence-plan-2026-12-24.md`](../reviews/ladder-evidence-plan-2026-12-24.md));
all thirteen findings accepted by the PI and answered here the same day. Not yet reviewed by the PI as
a build plan. Written against `constellation@a193003`.

The plan has six parts. Two carry the science: the E scorer (§3) and the Counter's joint MS1+MS2 fit
(§4). Two feed them: shared inputs in the sweep (§1) and the candidate space (§2). Two connect and
check the whole: the handoff from E to the Counter (§5), and validation and scale (§6). Each numbered
subsection is about one PR.

## Why

protostar re-analyses about 4,200 ProteomeTools runs: synthetic pools of about 1,000 known peptides
each. Its curation began from MS1. It now begins from MS2, with this division of labour (PI, revised
2026-12-22):

> **E proposes; the Counter's joint MS1+MS2 fit accepts.** The MS2 score decides where (and whether)
> to look. A peptide is called present when one precursor ion-count trace N(t) explains both its MS1
> isotope envelope and its fragment counts in the MS2 scans that isolated it. A high E whose fragments
> imply a precursor flux that MS1 does not show is not trusted; it goes on a secondary list, usable at
> most as a spectrum reference.

The Counter has always been meant as a joint MS1+MS2 model
([`cartographer-counter-port.md`](cartographer-counter-port.md): "N_total estimates with credible
intervals from joint MS1+MS2 likelihood"). Only its first prototype, and the code today, are MS1-only.
Counting ions is what lets each fragment be treated as the product of a gas-phase reaction whose input
amount is known. Acceptance is therefore one joint fit, not an MS1 fit followed by an MS2 check:
interference is far more likely at MS1 (a wide m/z range, every co-eluting envelope) than at MS2
(isolated and fragment-specific), and an MS1-only first pass would let an interferer set the peak
shape that MS2 is then judged against.

No external identifications and no fragment or retention predictors trained on ProteomeTools enter E
or its training.

**E** ("Ladder Evidence", called S in older protostar records) is a log-likelihood ratio over a
peptide's b/y ladder in one MS2 scan, per (peptide × charge, scan). A peptide × run's value is the
maximum over its scans, with charges merged and each Met-ox form kept apart. The prototype in protostar
works well enough to port:
- **Trained without a search engine:** refit on ladder-score pairs instead of MaxQuant PSMs, E moved
  very little (Spearman 0.998 per peptide × run).
- **Agreement:** E ≥ E\* on 97.6 % of in-pool, unmodified peptide × runs where MaxQuant has a PSM
  (20 DDA runs, Met-ox forms searched). Of the 298 cases where MaxQuant has a PSM and E < 0, almost all
  are scans E never scored: ion trap (197), or a scan whose header does not name the peptide (74,
  §1.2).
- **Wrong calls:** 36 of 6,460 control parent × runs pass E\* (0.56 %), against 81 % of in-pool ones
  (how the earlier "about 0.1 %" was derived is protostar's to state).

The PI's review of 48 gallery cases found almost every failure in **localization, triggering or
acceptance**, not in the per-ion scoring. That is what this plan builds around.

## Decisions taken (2026-12-22 to 24)

- **The Counter's scope is joint MS1+MS2, fitted once** (above). The MS1→MS2 conversion, today CR-D3
  in Tier D of [`counter-pt-reconciliation.md`](counter-pt-reconciliation.md), becomes the core of the
  Counter's revision, in a new Counter plan (§4) that supersedes the MS2 parts of that document.
- **The m/z offset is a per-run nuisance parameter in the fits.** `massspec.mz_axis` cannot measure an
  Orbitrap axis: on 256 ProteomeTools runs it read 10–30 ppm of composition bias against true errors of
  1–3 ppm, and made every run worse (protostar `docs/mz_axis_orbitrap_test.md`). The true errors are
  small and nearly constant within a run: 1.5 ppm RMS uncorrected, the worst run +8 ppm, drift
  0.18 ppm SD across the gradient. So E fits one offset per (run, analyzer) in a fitting sweep that
  keeps every candidate, then scores in a second sweep (§3.2); the Counter does the same at MS1 (§4);
  the PROCAL standards are the independent check, not a calibrant pass the pipeline depends on (§6.2).
- **Isolation is a swappable transmission filter, a rectangle first** (§1.2). Edge roll-off is small
  on current hardware; the interface lets a smooth filter replace it later.
- **The fragment isotope envelope given what was isolated is computed exactly** (§1.3), as a joint
  quantity that already carries the transmission.
- **Yields conserve charge** (§4). A precursor's charge is shared among its survivor, its fragments and
  what is lost, so a 2+ precursor that always gives a detected b⁺ and y⁺ has yields 1 and 1.
- **The remainder's prior is uniform at each level** (§4): the lost charge fraction is Uniform(0, 1),
  and the observed channels share the rest under a uniform Dirichlet. This keeps the PI's "uniform"
  without making the lost fraction depend on how many channels are modelled.
- **Yields are shared** per (precursor, mode) across windows and acquisitions, each window held out of
  its own estimate (§4). Where nothing independent constrains them, the flux comparison is reported as
  indeterminate with a one-sided bound.
- **The MS2 likelihood models amplitude**, per channel in ions through α(z) (gamma-Poisson), not
  composition alone (§4). MS1 observations carry a latent contamination term (§4).
- **A losing candidate seeds no proposal** unless its identity margin passes a gate (§3.5, §5.1).

## Place in the package

- **Modules.**
  - `massspec.sweep`: the scan description, isolation, point features, shadow and window channels,
    and per-level match rules (§1.1, §1.2, §1.4, §1.5).
  - `massspec.peptide`: a ladder channel preset and the joint fragment envelope (§1.3, §3.1).
  - `massspec.library.search_space`: deletions and family keys (§2).
  - `massspec.search.ladder` (new): the E scorer, its fit and competition (§3). E is a second scorer
    beside `search.score`'s `KlScorer`, built the same way: a sweep reducer, a `score_*` entry point,
    and a `FEATURE_SET`, settings and parameter-table identity stamped under a `core.stages` key.
  - `massspec.counter`: the joint fit (§4), in a new plan of its own.
  - `core.signal`: a generic gap merge (§5.1), shared with GE-1.
  - `core.stats`: a generic fit-trace schema, the persisted form of `FitResult` (§3.2), for E's fit and
    the Counter's.
  - `massspec.workflows`: the driver from proposals to the Counter (§5.2).
- **Import direction.** `search` may import `sweep`, `library` and `peptide`. `counter` imports nothing
  from `search`; what it needs from §1 (shadow counts, window totals) comes from the sweep. The driver
  lives in `workflows`, which may import both.
- **Tables** are registered with `core.io.schemas`, each with a `schema_version`: `LADDER_EVIDENCE_TABLE`
  and `LADDER_ION_TABLE` (§3.4), `LADDER_PARAMETER_TABLE` and its fit trace (§3.2),
  `LADDER_CANDIDATE_TABLE` (§3.5), `PROPOSAL_TABLE` and its members (§5.1), and the acceptance table
  with its children (§5.2). Two grains:
  - **per query** (evidence, ion, candidate and member rows): `acquisition_id`, `query`, `target_id`,
    `precursor_id`, `peptide_id`, `modified_sequence` (ProForma), `precursor_charge`, `is_decoy`,
    `decoy_set`, `pass` and `role`, as `CANDIDATE_TABLE` does;
  - **per window** (proposal and acceptance rows): the composite key (`acquisition_id`, `window_id`),
    `target_id`, `is_decoy`, `decoy_set`, `pass` and `role`, with child tables for what varies by
    query, precursor, mode, scan or channel.

  Decoys are a population in this package even where protostar uses no target–decoy FDR. E does not
  feed `results`; it is written to `PRECURSOR_SCORE_TABLE` as one engine's score (§3.4).
- **Arrow and torch (invariants 3, 4).** No pandas. Fits read rows as a partitioned `pa.dataset` and
  accumulate sufficient statistics batch by batch; runs are never concatenated. Every tie has a stated,
  stable rule (content id, then scan), never an unstable sort.
- **CLI.** The library API is the deliverable until protostar's SLURM use settles the verbs (open,
  decided later). Each PR adds a bench script (`scripts/bench-ladder-<part>.py`, as
  `bench-scorer-v1.py`) reporting time and bytes per run on a real bundle.

### Units

| Quantity | Unit | Note |
|---|---|---|
| Retention time (every table and API) | s | as the sweep; the Counter takes seconds once CR-A6 lands, a prerequisite |
| Injection time in the ledger and `SWEEP_SCAN_TABLE` | ms | as recorded |
| Injection time inside E and the Counter | s | converted at one named place |
| N(t), the Counter's precursor trace | ions/s | multiplied by injection time to give ions |
| g, E's supply covariate | log10(ions-equivalent) | §3.3 |
| Yields | ions per transmitted precursor ion | charge-conserving (§4) |
| Errors, tolerances, offsets | ppm | the unit carried beside each value, per the package rule |

### Order

```
§1.1 scan description ─┬─► §1.2 isolation ─┬─► §3 E scorer ──────────┐
                       └─► §1.4, §1.5 ─────┤                         ├─► §5 handoff ─► acceptance
§1.3 fragment envelope ────────────────────┴─► §4 Counter (joint) ───┘
§2 candidate space ──────────────────────────► §3.5 competition
§6 validation: alongside every part
```

In the order Codex's review recommends:
1. Units, the conservation law and what is identifiable are settled first (done above), before yield
   tables become a training contract.
2. The sweep's ragged-to-selected data path (§1.5) and its single eligibility function with a
   brute-force oracle (§1.2) come before any layout change.
3. The three parity fixtures (§6.1) are frozen before EM is ported, and production changes are kept
   apart from the port in every comparison.
4. Global margins (§3.5), proposal grouping (§5.1) and end-to-end validation (§6.7) are proven on
   adversarial fixtures before corpus-scale runs.

Beside that:
- §1.1, §1.2, §1.4 and §1.5 come first; both §3 and §4 read them. §1.3 and §2 proceed in parallel.
- The `core.stats` fit-trace schema is a small prerequisite of §3.2 and of §4.
- §3 and §4 proceed in parallel. The Counter does not need E to be developed: the pools' known
  peptides give targets to fit MS1+MS2 against, and keeping E out of the Counter's validation keeps
  E's errors out of it.
- §5 joins them once both exist.
- Mixed-analyzer runs (2xIT_2xHCD) are refused with a clear message until GE-3 adds analyzer-keyed
  tolerances. Orbitrap HCD first.

---

## 1. Shared inputs in the sweep

What any fragment model needs to know about a scan and its points, computed once and given to every
reducer. A reducer sees only its queries' matches and cells (`sweep/reduce.py`, the `Reducer`
protocol). What it can know comes in four kinds:
- **scan scalars** (TIC, injection time, analyzer, energy): the ledger (§1.1);
- **which precursor isotopes a window let through**: isolation (§1.2), and what that does to each
  fragment's isotopes (§1.3);
- **features of an observed point**, from the instrument or normalized by its scan, carried with the
  point from match to cell (§1.4);
- **counts from matching reduced in the map**: shadow channels around each ion (how crowded the scan
  is there) and one window channel per MS2 scan (the MS1 it let through) (§1.5).

Every part of §1 is held to the sweep's standing rule: identical outputs across scan-major in memory,
scan-major on disk and precursor-major, and across worker counts. Layout equality alone allows every
path to be equally wrong, so each part also has a brute-force oracle test.

### 1.1 The scan description in the ledger

- **Problem:** the ledger (`sweep/engine.py`, `_SCAN_CONTEXT`) drops fields the Thermo reader already
  writes to `scan_metadata` (`readers/thermo/_scans.py`).
- **Change:** carry `analyzer`, `activation_type`, `collision_energy`, `precursor_mz`,
  `precursor_charge` and `monoisotopic_mz_override` into the ledger and `SWEEP_SCAN_TABLE` (version
  bump). All nullable.
  - A `.dia` import records only `precursor_mz`, and there it is the isolation target, not an
    instrument assignment; header-derived flags are null there, not false.
  - The **fragmentation mode** is (analyzer, activation_type, round(collision_energy)). It replaces the
    prototype's mode parsed from the file name.
  - Confirm and document what the ledger's isolation bounds are: the nominal width about the target, or
    with Thermo's isolation offset applied. A test on a real scan records it.
- **Test:** a Thermo bundle carries the fields; a `.dia`-imported bundle gives nulls; a mixed-analyzer
  run is refused.

### 1.2 Isolation by the isotope envelope, through a transmission filter

Supersedes GE-4's text in [`global-extraction.md`](global-extraction.md).

- **Problem:** a query is MS2-eligible only when its M0 m/z is inside the isolation window. DDA often
  isolates M+1 or higher: a 2+ peptide at M0 = 600.30 triggered at M+2 with a 1.3 Th window has the
  window [600.65, 601.95], which holds M+1 (600.80), M+2 (601.30) and M+3 (601.81) but not M0. The
  sweep never looks.

  Among 8,221 in-pool, unmodified, Orbitrap best MaxQuant PSMs, 181 fail the prototype's header rule;
  in 176 of them an isotope of the peptide was inside the window; E < 0 for 36 % of those 181, against
  0.07 % when the header matches. These are most of gallery stratum C.

  **The gate is applied in several places, all on M0.** The map groups scans with `isolation_groups`
  (`sweep/schedule.py`, called from `sweep/engine.py`). The reduce side rebuilds eligibility on its own
  path (`_eligible_ranges` and `eligible_pairs` in `sweep/reduce.py` and `sweep/schedule.py`), and window
  counts and sizing count windows per query from M0 (`_windows_per_query`). Fixing the map alone would
  give hits with no eligible slot, or drop an unmatched slot and its negative LLR.
- **Change:**
  - **One eligibility function**, used by scheduling, counting, sizing, the map, replay and the dense
    and cell axes alike. Nothing else decides which (query, scan) pairs are eligible.
  - **A transmission filter** `T(window, m/z) → [0, 1]`, a registered, interchangeable stage named in
    the settings and the stage key (the pattern of `core.signal.peaks`). The first and default is the
    **rectangle**: 1 inside the window's bounds, 0 outside. A smooth-edged filter can be added later
    without changing a caller; fitting an edge width belongs to the Counter (§4), the one model that
    can identify it.
  - **The isolation envelope is the query's own**, independent of the MS1 channels a sweep reports
    (`for_scoring()` reports M−1 to M+2 only). It runs from M0 to the isotope where the cumulative share
    reaches 1 − 10⁻⁶; the mass beyond is recorded as truncated, never silently dropped.
  - **Eligibility:** a query is eligible in a scan when any isotope k of the envelope with share
    p_k ≥ ε_elig has T > 0. ε_elig is a setting, small (10⁻³ by default) because an isotope below 1 %
    can be the only isotope transmitted for an abundant precursor. The eligibility cutoff decides which
    scans are considered; it does not remove probability: S and T are computed over the whole envelope.
    The gate expands each query into one point per isotope above ε_elig, sorts them by m/z, and runs a
    `searchsorted` per window, each query taken once.
  - **Transmission weights:** per (query, MS2 scan), the vector T_k over the envelope's isotopes, and
    the **transmitted share** S = Σ_k p_k·T_k. The vector is kept, not only the sum, because §1.3 needs
    it. Both reach reducers beside the cells.
  - **Precursor-major** widens each unit's read by the envelope's extent so both layouts give the same
    rows.
  - **The header** is kept as a reported flag (the header precursor within 10 ppm of the query's M0,
    M+1 or M+2 m/z, at an equal or unknown charge), never a gate. Known only in a data-dependent scan;
    one without an assignment is compared by the m/z it isolated, as the prototype does (built:
    `sweep.header`, [sweep.md](sweep.md), "The header flag").
- **Test:**
  - **an oracle:** a brute-force eligibility over every (query, scan) pair agrees exactly with what
    scheduling, counting, the map and replay each use, including zero-hit scans and several isotopes in
    one window;
  - the M+2-triggered example is eligible, with T = (0, 1, 1, 1, 0, …) and S = p_1 + p_2 + p_3;
  - a window holding M0 only gives S = p_0;
  - isotopes on both sides of ε_elig, and a heavy peptide eligible only through M+3;
  - identical rows across layouts and worker counts;
  - the cost of the gate against today's, on a real run.

### 1.3 The fragment isotope envelope given what was isolated

- **Problem:** when heavier precursor isotopes are transmitted, their extra neutrons end up in either
  the fragment or its complement. A fragment's monoisotopic peak then carries less than the transmitted
  share, and some signal moves to the fragment's M+1. The error grows with peptide mass and is
  systematic for any model that treats fragment counts as products of a known input (§4).
- **Change:** a fragment-abundance mode in the channel generator (`massspec.peptide.channels`).
  Natural isotopes are distributed independently over atoms, so a fragment F and its complement C
  (F + C = the precursor) carry extra neutrons independently, and the precursor's envelope is their
  convolution. Given transmission weights T_k, the **joint** share of fragment isotope i, per incident
  precursor, is

    **J_F(i) = P_F(i) · Σ_k T_k · P_C(k − i)**

  where P_F and P_C are the isotope distributions of the fragment's and the complement's neutral
  compositions (from the labelled peptide's composition, as the fragment ladder already has it).
  - **J already carries the transmission:** Σ_i J_F(i) = Σ_k T_k·p_k = S. The distribution among
    transmitted precursors is J_F(i) / S. A consumer uses one or the other, never J and S together
    (§3.3, §4).
  - The distributions come from `core.chem.isotopes.isotope_distributions`, batched over many
    compositions at once.
  - Binned by neutron count; isotopic fine structure (13C against 15N) is ignored, which is exact enough
    at these resolutions. Isotope-labelled modifications enter through composition, as elsewhere.
  - Neutral losses are out of scope, as they are for E.
  - Three masks are kept apart: zero transmission (S = 0), tail truncation (the fragment envelope cut
    at its own cumulative 1 − 10⁻⁶), and observation (an isotope outside the scan's range is unobserved,
    not absent).
  - This is the standard result (OpenMS has a conditional fragment isotope function on this principle;
    averagine approximations exist for when compositions are not known). With compositions in hand, no
    approximation is needed.
- **Consumers:** the Counter's MS2 term (§4) uses J. E's port (§3) does not use it, so parity is
  unaffected.
- **Test:**
  - Σ_i J_F(i) = S before any mask, for M0 only, M+1 only, partial and whole transmission;
  - transmitting M0 alone with p_0 = 0.4 gives J = (0.4, 0, …), and J / S is purely monoisotopic;
  - transmitting the whole envelope gives each fragment its own unconditional envelope;
  - on small compositions, J equals a brute-force enumeration of isotopologues;
  - batched results equal one-at-a-time results.
- **Design (2026-12-24).** Accepted before the build; kept true to what was built.
  1. **A pure module, `massspec.peptide.fragment_envelope`**, which imports nothing of the sweep.
     - `fragment_compositions(peptidoforms, peptide, ion_type, position, loss)`: the neutral
       natural-abundance element counts of each ion's fragment F and complement C, protons excluded as
       the precursor envelope excludes them. Bond `position` is the ladder's: b holds residues
       0..position, y the rest. F is read from prefix sub-peptidoforms (`sequence[:position + 1]`, its
       residue modifications, the N-terminal ones, the same global labels; fixed modifications placed
       first), all prefixes of all peptides in one `natural_abundance_compositions` call: b's F is the
       prefix less H₂O, y's F is the whole less b's, and C is the whole less F, so F + C is the
       precursor's natural composition exactly. A global label on H or O (D, T, ¹⁸O) is refused, with
       the reason: the water a b ion loses is taken from natural atoms, and deuterium on exchangeable
       hydrogens is not fixed. Ion types other than b and y, neutral-loss ions, and a peptide whose
       composition is not known (a bare mass delta) are not modelled: NaN, with the reason as a code.
     - `fragment_envelopes(compositions, width, tail)`: P_F and P_C per ion from
       `isotope_distributions`, one call for each, zero past the ion's `width` K (its query's
       isolation-envelope length). J_F(i) = 0 for i ≥ K, so K columns are exact. Each row is computed
       at a fixed width (40, doubled for rows that need more), never the batch's, so a row's values
       do not depend on what it is computed beside.
     - `joint_shares(P_F, P_C, T, isotope=None)`: J per ion (or at one isotope per row), a loop over the
       isotope shift d = k − i (at most K steps), never over ions.
     - **Three masks, kept apart.** Zero transmission (S = 0; J is then 0 and J / S undefined);
       the fragment envelope's own tail, cut at its cumulative 1 − `tail` (its `extent`, and the
       `truncated` mass beyond it, are reported; J is not changed); and observation (an isotope outside
       the scan's acquired range is unobserved, not absent), which is the cell view's and so the
       consumer's.
  2. **Fragment isotope channels.** `ChannelSettings.fragment_isotopes` (default 1: today's
     monoisotopic channels and nothing else). With n > 1, every fragment channel kept by the selection
     (minimum m/z, precursor exclusion, acquired range and top N, all decided on the monoisotopic ion,
     unchanged) is followed in ladder order by channels for its isotopes 1..n − 1 at
     m/z + i · 1.0033548378 / z_f (`ISOTOPE_MASS_DIFF`, the ¹³C − ¹²C spacing the MS1 isotope channels
     are placed at), `Channels.isotope = i`, the same `evidence_key` (one ion is one piece of
     evidence) and abundance NaN for i > 0 (not modelled; J is the model). It enters the settings'
     JSON and every key over them only when it is not 1, so a plan without fragment isotopes is the
     same bytes as before. Every table that names a fragment channel (the plan's channel table, cells,
     claims, the XIC trace) writes a fragment's isotope when the plan makes fragment isotope
     channels, and null otherwise, as before. The KL scorer refuses n > 1 (its fragment table has no
     isotope column and its model is the monoisotopic ladder).
  3. **Sweep access.** `QueryBatch.fragment_envelope(level=2, queries=None)`: per eligible (query,
     scan) pair, sorted as `QueryBatch.eligible` and `transmission` sort them, and each of the query's
     fragment channels, J at that channel's isotope, with S per pair; from `plan.targets`'
     `modified_sequence` (each distinct one of the batch parsed once) and the plan's fragment
     channels. No new plan column, so plan IO, `take()`, workers and layouts are unchanged. A query
     without a modelled envelope, or a channel without a model, gets NaN. `.to_dense(dense)` lays it
     onto a dense view's `[Q, S, C]` axes; it is not built with every dense view, which would cost every
     scorer the compositions whether it reads them or not.
- Built: `peptide.fragment_envelope`, `ChannelSettings.fragment_isotopes`,
  `channels.with_fragment_isotopes`, `QueryBatch.fragment_envelope` (`sweep.fragment_envelope`)
  ([sweep.md](sweep.md), "The fragment isotope envelope"). As designed, with two choices the design
  left open: the oracle for J enumerates each atom's isotopes one atom at a time (the joint
  distribution of extra neutrons in F and in C, exact, with the abundances rounded to float32 as
  `core.chem.isotopes` holds them, which otherwise differ by 7 × 10⁻⁸ relative), and a ProForma global
  label together with an isotopic substitution (SILAC), which the package refuses everywhere, is not
  a case here either.

- **As built, revised after Codex's review (2026-12-25).** Codex's review of 766f510 found three
  high, eight medium and three low findings and one inherited parser defect; each fixed below has a
  test in `tests/test_massspec_fragment_envelope.py` (section "Codex's review of §1.3") that fails
  on 766f510. Decisions for the PI, numbered; where one departs from the design above it says so.
  1. **No envelope is NaN whatever it is computed beside (H1).** `joint_shares` on arrays of no
     columns gave 0, so a precursor-major unit of unmodelled queries gave 0 where scan-major, beside
     a modelled query, gave NaN. K = 0 now holds no modelled row (a modelled row has a width of at
     least 1) and gives NaN in both forms, and the sweep sets J to NaN wherever the reason is not
     `modelled`, independently of padding.
  2. **A fragment isotope the window could not send is no evidence (H2; departs from design 2,
     which let isotope channels count like any other under their ion's key).** Fragment isotope i
     needs a precursor isotope k ≥ i that the window transmitted; three scans of PEPTIDEMK's eight
     M+1 y ions passed the default gate in a window of M0 alone, where J of each is 0. The gate now
     counts an isotope channel only where the window transmits (weight above 0) an isotope k ≥ i of
     the query's modelled envelope (`sweep.evidence.possible_channels`, applied per window group in
     the map); a query whose envelope is not modelled keeps every channel its ion can carry, nothing
     being known of its window (the reach part since the Claude review, decision 21). The criterion is the review's minimum, not J > 0: J is exactly 0 then, and
     otherwise positive for every natural fragment. Matches, cells and claims are unchanged (the
     raw matches stay for diagnostics), and with one fragment isotope nothing changes (a monoisotopic
     channel is not judged; it is not always possible, which decision 21 records and leaves). The map's call site is a few lines in
     `sweep/engine.py`, which §1.5 also edits; the hunks do not overlap.
  3. **Selenium and iron are not modelled, rather than modelled on a common reference (H3).**
     `isotope_distributions`' bin 0 is every atom's lightest natural isotope, the ladder's M0 its
     most abundant: they differ by six bins a selenium atom (⁷⁴Se against ⁸⁰Se), two an iron atom,
     and so for 38 other elements (`core.chem.isotopes.reference_offsets`). A selenomethionine
     peptide's M0 was given 0.0077 where it holds 0.43. A common reference needs negative isotope
     offsets through the envelope, the channels and J, and is not built; instead such a peptide is
     not modelled anywhere the binned envelope is read: `peptide.envelope.neutral_envelopes` gives
     NaN shares (so its MS1 isotope channels have NaN abundance, "not modelled"), its isolation
     envelope is M0 alone, not modelled (as a bare m/z's: eligible by M0 alone), and its fragments
     have the new reason `isotope_reference` (appended to `REASONS`, so the earlier codes keep their
     numbers). The one-at-a-time `peptide_envelope` / `neutral_envelope` and
     `core.chem.isotopes.isotope_distribution` still put such a peptide's lightest bin at M0
     (inherited, unchanged here).
  4. **Fragment isotope channels sit at their bin's mean mass (M1; departs from design 2, which
     placed them at m/z + i · 1.0033548378 / z_f).** At 20 ppm the ¹³C spacing missed real peaks:
     PEPTIDEMK's y2 M+2 (C₁₁H₂₃N₃O₃S, mostly ³⁴S) lies at 280.15143 Th, the spacing put it at
     280.16000, 31 ppm off, and `<13C>RK`'s b1 M+1 (¹⁵N, carbon being labelled) 33 ppm off. Channel i
     is now at m/z + (i · Δ + δ_i) / z_f, δ_i being the bin's abundance-weighted mean mass less
     the spacing, from the fragment's natural composition (`peptide.fragment_envelope.isotope_defects`
     over `core.chem.isotopes.isotope_mass_defects`, equal to an atom-by-atom sum of isotopologues to
     10⁻¹² Da; built as a float64 power series and rebuilt as a truncated convolution after the
     re-review, decision 13). An ion with no
     model there (another series, a loss, an unknown composition, selenium, a peptide labelled on H
     or O) keeps the spacing. The mean is where a bin is seen when its fine structure is not
     resolved; at resolving powers that split it (³⁴S from ¹³C₂ at 280 Th needs about 26,000) it lies
     between the peaks, nearer the abundant one, so a resolution-aware placement mode is left open.
     MS1 isotope channels keep the spacing (the same approximation), a candidate follow-up. For
     typical tryptic precursors that is a few ppm (LVNELTEFAK ≤ 2.2 ppm, PEPTIDEMK ≤ 6.8 ppm at
     M+4), but not for small sulphur-rich or labelled ones: CMCMK's M+2, M+3 and M+4 bins lie
     −14.2, −17.1 and −27.9 ppm from the spacing, <13C><15N>CMCMK's −16.1, −19.8 and −31.5 ppm
     (the Claude review's independent oracle). The same offsets reach the isolation envelope's
     m/z, which feeds T.
  5. **Compositions from residue units, each distinct distribution once (M3).** A peptide is cut
     into units (each residue with its modifications, the first with the N-terminal ones, the last
     with the C-terminal ones, under the peptide's labels), each distinct unit composed once,
     unclamped, and a prefix is its units' cumulative sum less a water a bond: the same integers the
     prefix peptide gave (tested on labelled, heavy, fixed and terminally modified peptides), with
     no prefix peptidoform built. Fragment and complement rows are pooled and each distinct
     composition at its computing width is distributed once (a b ion's fragment is the y ion's
     complement; one ion recurs at every isotope, charge and query of its peptide), and the sweep
     composes each distinct (peptide, series, bond, loss, width) once. The values are the same bits
     (`isotope_distributions` rows are independent of their batch). On Codex's benchmark (distinct
     human tryptic peptides of 8–24 residues at charges 2 and 3, five eligible scans a query, three
     fragment isotopes, in 3,000-query calls): 3,000 queries with full ladders 12.7 → 1.8 s
     (compositions 3.69 → 0.05 s, distributions 7.38 → 0.24 s, J 1.23 → 1.10 s), peak RSS 3.6 →
     1.0 GB; 60,000 queries with the top 10 49.6 → 9.4 s. Placing the channels (decision 4) costs
     the compile: 60,000 queries 4.3 → 6.0 s, with fragment isotopes only.
  6. **A fixed mass alone is judged where it is placed, and refused where it applies (M5).**
     `<[+57]@C>PEPTIDEK` (no C) is modelled, and an explicit modification on the C wins; on
     PEPCIDEK the core composition (`peptide_compositions`, `natural_abundance_compositions`) now
     refuses the applied fixed mass as it refuses an explicit one: it had added the mass and no
     atoms, so the isolation envelope was the unmodified peptide's. The sweep's treatment of an
     unknown composition is therefore one: such a plan is refused at compile, as `PEPC[+57]IDEK`
     already was; the pure API reports `composition_unknown`.
  7. **An impossible substitution is found residue by residue (M6).** ¹³C₆¹⁵N₂ on glycine names
     more atoms than it has; the composition clamped the deficit to zero and took it from the
     complement. Units are composed unclamped (`natural_abundance_compositions(clamp=False)`, new),
     and a peptide with a negative unit is `composition_unknown`, also where its other residues
     would hide the deficit in a prefix (`AAAG[Label:13C(6)]K`). For the precursor, `neutral_envelopes`
     marks a negative unclamped whole as not modelled; a deficit hidden by other residues is not
     looked for there (the precursor's total atoms are those stated).
  8. **Plans hold their settings and channels to agree (M8, L2; revised after the re-review, below:
     a chemistry revision is now recorded, decision 12).** `QueryPlan` refuses fragment
     channels that are not those of its `fragment_isotopes` (each ion's isotopes 0..n − 1 in order);
     `from_tables` refuses a null fragment isotope in a plan that makes them, and targets whose
     `target_id` or `modified_sequence` differ from the query table's, row by row; the KL scorer
     reads the plan's channels as well as its settings. A plan format marker is declined: a reader
     from before §1.3 ignores metadata it does not know, so no marker can stop it rewriting an
     expanded plan with null isotopes; readers from now on check the channels against the settings.
     §1.5's fix commit (27f82fb) adds a `QueryPlan.__post_init__` at the same place, so the two
     conflict textually when the branches meet: the resolution is one `__post_init__` running both
     checks.
  9. **Strict counts, subsets and budgets (L1, L3, M2).** `fragment_isotopes` is checked by one rule
     (`channels.check_fragment_isotopes`: an integer, not a bool or a float, 1 to 127) in the
     constructor, `from_dict` (which made 2.5 into 2 and True into 1) and `with_fragment_isotopes`
     (which took 129 and wrote isotope −128). `QueryBatch.fragment_envelope` and `transmission` take
     `queries` only as a strictly ascending subset of the batch (−1 had given rows of query 0); this
     also holds §1.5's `co_isolation`, which passes its `queries` to `transmission`. And
     `fragment_envelope` requires a batch sized by its cells (`zero_fills`), as the dense view does.
  10. **The signed formula parser (inherited).** `Formula:H-2` was read as one hydrogen added, so
      `A[Formula:H-2]K` had six hydrogens on b1 where three are left; counts are now signed (ProForma
      2.0 writes losses so), and a formula with anything else (an isotope in brackets, `[13C2]`) is
      refused instead of being misread.
  11. **Shadows over a fragment's own isotopes (M7): declined at first, made here after the
      re-review (decision 18).** With five or more fragment isotopes, the M+4 channel's shadow at −4
      lands on the ion's own M0 (counts [1, 1], background 100,000 for an isolated ion). It was left
      to §1.5, which rewrote `sweep.shadows`; with §1.5 merged into this branch, this branch now owns
      it.

- **Revised after Codex's re-review (2026-12-25).** Codex re-reviewed ca22613 (85d9744 with §1.5
  merged) and found two high, nine medium and two low findings, among them decisions 2, 3, 7, 8 and
  9 to be revised or extended and M7 still open; it confirmed decisions 1, 5, 6 and 10. Each fix has
  a test in `tests/test_massspec_fragment_envelope.py` (section "Codex's re-review of §1.3") that
  fails on ca22613, except one control that says so. The earlier section's header claimed every test
  in it failed on 766f510; two do not (the prefix-equivalence check and the 0.7 Th window's positive
  control are controls), and the header now says so.
  12. **A plan records its chemistry (H4; revises decision 8).** Plans written by 766f510 read
      under ca22613 mixed chemistries: `A[Formula:H-2]K/2` kept its old precursor m/z (110.0825 Th,
      now 108.5708) with a conditional M0 share of 1.000345, a selenium plan kept its ⁷⁴Se-binned
      envelope as modelled (M0 0.0077), and PEPTIDEMK's isotope channels kept their spacing. A plan
      now records `x.massspec.sweep.chemistry` (`CHEMISTRY_REVISION`, 2) and a plan of another
      revision is refused, to be compiled again. A plan written before revisions were recorded is
      read only where nothing since changes it, else refused (`queries._check_legacy`): one with
      fragment isotope channels (placed otherwise then), one with a formula holding a sign, a
      bracket or a group (read otherwise then; replaced by a recomputation, decision 19), and one
      whose fragment channels are not distinct ions (an older reader rewrites an expanded plan's
      isotopes as null). A stored envelope that
      is not the one computed now from the plan's queries is refused (the selenium case); a default
      plan reads as it was, and Codex found ordinary default plans, cells, traces, claims and KL
      keys byte-identical across revisions. Decision 8's "no format marker" stands for readers from
      before §1.3, which ignore it; readers from now on check it.
  13. **Isotope masses do not depend on what they are compiled beside (H5, M1's high bins).**
      `isotope_mass_defects` was a power series through two matrix products: their blocking changed
      with the batch, so GK's b1 M+1 moved by 2 × 10⁻¹⁴ Da between chunkings and a point on that
      boundary matched in one and not the other; and a far bin was a difference of much larger terms
      (PEPTIDEMK's b2 M+26 and M+27 ran backwards, `A[Formula:Br]K`'s M+33 was −2.9 × 10²⁶ Th). It is
      now the abundance polynomial and its first mass moment, each element's (element, count) pair
      taken once by squaring (`np.convolve` and the product rule), the elements multiplied in
      `ELEMENT_SYMBOLS` order by an elementwise truncated product: every probability term is a sum
      of products of non-negative numbers, a bin no isotopologue reaches is exactly 0 (its channel at
      the nominal spacing), and each row is its own composition's bit for bit. Every mean is held to
      its physical bound (k times the largest defect a neutron can add, any element's) and a value
      outside it is a fault raised, not a channel placed. Tested: singleton chunks against one call,
      byte for byte, with the boundary point, and monotone channels within the bound to M+27 and M+33.
  14. **A fragment isotope its ion cannot carry is no evidence (H2 again; extends decision 2).** The
      window-only rule let six M+20 channels of ions that can carry at most 19 extra neutrons (their
      atoms and their complements' together) pass the gate. `QueryPlan.fragment_reach` (computed
      once per plan, for the ions of its isotope channels; since decision 22 per query asked,
      `fragment_reach_at`) gives each fragment channel the most
      neutrons its fragment and its complement can carry (`peptide.fragment_envelope.isotope_reach`,
      from the elements' isotopes); a channel at isotope i is possible only if i ≤ the fragment's
      reach and the window transmits some k in [i, i + the complement's reach]. Where the reach is not
      known the earlier window rule holds, and an unmodelled envelope keeps every channel (its
      reach held to since decision 21).
  15. **Internal H and O are counted in the chain (M6 again; extends decision 7).** A unit's
      composition held a whole residue's water, so `AAAG[Label:18O(2)]K` and `AAAG[Label:2H(4)]K`
      (an internal glycine holds one O and three H in the chain) were modelled. A unit is now judged
      in the chain (its residue less the water, plus the N-terminal H on the first and the C-terminal
      OH on the last), for fragments (`composition_unknown`) and for the precursor envelope
      (`peptide.fragment_envelope.substitution_deficits`, which `neutral_envelopes` now reads: NaN).
  16. **Plan integrity covers what is read (M8, L2 again; extends decision 8).** `QueryPlan` now
      also refuses targets of another charge than their query's; channels of a kind out of query
      order or not numbered 0, 1, … in each query (the channels are read by position: two M+1 rows
      swapped gave evidence keys 0, 7, 0); an isotope block whose rows are not one ion (type,
      position, charge, loss, evidence key and precursor charge the same, m/z rising); a channel
      value that does not fit its schema's type (an isotope of 256 was narrowed to 0); and an
      envelope that is not the plan's own (WWWWWWWW's anchored at PEPTIDEK's m/z gave a conditional
      share of 1.69): a given envelope is held to the digest `write` records with it, or else to the
      one its queries give now. `read` also holds a plan's files to a digest over the query and
      channel tables and their metadata, so files of two plans are not read as one; tables handed
      to `from_tables` may have been edited, and are checked for what they hold. A per-query digest
      of target id, sequence and charge (`QueryPlan.source_digest`, xxh64 per distinct sequence)
      refuses targets swapped in memory. Checked arrays are read-only once a plan is made, so the KL
      scorer checks the plan's settings alone and no longer rescans every fragment isotope a
      reduction (1.84 s for a hundred checks over 52.6M entries).
  17. **The share is unknown where the envelope is (purity), the reason is kept, and costs are the
      batch's (M2, M9, M10, L; extends decisions 3 and 9).** A selenium query, its envelope M0
      alone and not modelled, read a co-isolation share of 0.5, not partial; its isotopes beside M0
      are not known, so under `envelope="isotopes"` the share is unknown (under `"monoisotopic"` it is
      M0's by design, as before). The sweep says why a selenium fragment is not modelled
      (`isotope_reference`, as the pure function does, not `no_envelope`), from the compositions it
      already builds for unmodelled envelopes. `fragment_envelope_rows`, exported, refuses a batch not
      sized by its cells itself (only the method did). `Channels.counts` and
      `IsolationEnvelope.counts` take the queries asked for, so an evidence window and one query's
      envelope cost their queries (one query in a plan of 100,000 held 0.8 MB of counts). Compositions
      hold the elements their ions hold (`FragmentCompositions.fragment_counts` /
      `complement_counts` over `columns`; `fragment` / `complement` / `precursor` give the 118-column
      arrays): 20,000 ions peak at 7.6 MB, from 43.8. And a formula group is read whole or refused:
      `(H-)2`, `([13C2])2H4` and `(C!H)2` had been read as H₂, C₄H₄ and a modelled envelope.
  18. **An ion's own isotopes are not its shadows (M7, made here).** A shadow position on one of the
      ion's own isotopes, `0 ≤ isotope + k ≤` the highest isotope the plan places for that ion (its
      fragment block, or the query's MS1 channels; `sweep.shadows.isotope_tops`,
      `QueryPlan.isotope_top`, since replaced by `isotope_bounds` and extended to both ends and to
      the ion's physical isotopes, decision 20), is neither a hit nor exposed (`sweep.shadows.own_positions`), in the
      map, the cell view and the dense view: PEPTIDEMK's y8⁺ in five isotopes now gives its M0 and
      M+4 39 exposed positions and no hits, not one each. With isotopes up to M+3 nothing changes (the
      shifts begin at |k| = 4), so a default plan's shadows are as they were; an MS1 plan of more
      than four isotope channels now leaves its own isotopes out (`n_isotopes=8` leaves +4 to +7 out
      of M0's, and a §1.5 test planted at +4 was moved to +8). Its ion's isotopes past the plan's
      channels (a large fragment's real M+4 seen from a plan of one isotope) still count; the pilot's
      |k| ≥ 4 is kept for parity.
  - **Open questions for the PI** (behaviour kept as it is; Codex's tables and recommendations).
    - **Decision 2, partial transmission.** The gate is a permissive physical screen: a channel
      counts wherever its isotope can have been sent at all. Codex reran the eight-y-ion example
      with the M+1 transmission set by hand:

      | M+1 transmission | Best evidence | Default gate | M+1 joint shares |
      |---:|---:|---|---|
      | 0 | 0 | Fail | 0 |
      | 10⁻¹² | 8 | Pass | 4.0 × 10⁻¹⁴ to 2.6 × 10⁻¹³ |
      | 0.5 | 8 | Pass | 0.020–0.131 |
      | 1 | 8 | Pass | 0.040–0.262 |

      The arithmetic scales correctly; the gate treats arbitrarily weak transmission as full
      evidence. Should it stay a physical screen, or should evidence strength depend on
      detectability under the transmission model? Codex recommends keeping the screen, repairing
      impossible structural support, and calibrating strength separately; the repair is made
      (decisions 14 and 21), and the recommendation is Codex's, not an endorsement of it. Context
      (the Claude review): the only registered transmission filter is the rectangle
      (`sweep/isolation.py`), whose weights are 0 or 1, so the arbitrarily weak transmission Codex
      built (a custom filter) cannot arise from a registered filter today; it becomes live when a
      smooth-edged filter is added.
    - **Decision 4, resolution and overlapping channels.** Channels sit at their bin's mean mass.
      HK's b1 M+1 is 39.23 ppm from its resolved ¹⁵N component; a window ending at PEPTIDEMK's
      M0 + 1.000 Th includes the real ³⁴S isotopologue at 531.252880 Th but not the modelled M+2 at
      531.258337, so the gate gives no evidence; and at a tolerance of 0.3 Da one point midway
      between y2²⁺'s channels at 139.580283 and 140.081636 Th matched both (the gate counted one
      key). Which instrument resolutions and quadrupole-edge assumptions justify the centroid
      approximation? Codex recommends establishing them before quantitative scoring relies on it,
      and that quantitative consumers reconcile shared point identities before summing
      intensities. Evidence from the Claude review (an independent oracle): where the fine
      structure is resolved, the share of each bin within 20 ppm of a channel at the bin's mean is

      | Fragment | M+1 | M+2 | M+3 |
      |---|---:|---:|---:|
      | PEPTIDEMK y2 (280 Th) | 92 % | 78 % | 79 % |
      | HK b1 | 85 % | 82 % | 65 % |
      | fragments above about 600 Th | 100 % | 100 % | 100 % |

      so at high MS2 resolution J overstates what a small fragment's isotope channel collects by up
      to about 35 % (65–92 % captured below about 600 Th). The 26,000 resolving power quoted for
      ³⁴S against ¹³C₂ at 280 Th checks out (25,700).
    - **Decision 20, the chance count without the ion's own isotopes.** Below.
    - **Decision 21, the monoisotopic channel and its complement.** Below.

- **Revised after the Claude review (2026-12-25).** Three Claude reviewers read §1.3 (00800cb's
  parent; boundaries `f13-boundaries.md`, science `f13-science.md`, execution `f13-execution.md`;
  probes under `/var/tmp/claude-review/f13-*`): one high (H1), four medium (M1–M4), five low
  (L1–L5) at the boundaries; one medium and two low (F1–F3) and two record corrections from the
  science; one high, two medium and three low (F1–F6) from execution, with 8 of 39 mutations of
  the earlier fixes surviving and one caught only by a crash. Every finding is fixed or decided
  below; each fix has a test in `tests/test_massspec_fragment_envelope_claude_review.py` (and the
  updated shadow tests in `test_massspec_fragment_envelope.py` and `test_massspec_sweep_ragged.py`)
  that fails on 00800cb, except the controls and pins the table names. On 00800cb (`git archive`
  overlaid with this branch's tests): of the new file's 81 items, 68 fail and 13 pass: the H1
  control's three plans that were read before (one, a signed formula of this chemistry, was
  refused by its spelling and is the false refusal fixed), Ex F2's older-reader pin, M1's modelled
  case and its unmodelled-keeps control, five tests that pin behaviour 00800cb already had so that
  its surviving mutants die (`gate_reach_complement`, `deficit_no_termini`, the selenium envelope,
  `mz_rising`, `defects_no_bound`), L3's NaN m/z (refused since §1.5's S5) and the L2/L3 controls.
  Of the 68, 5 fail on an API that changed (`own_positions`' signature, `isotope_bounds`) and the
  rest by assertion or by the defect itself (science F1: the H/O label's raise). Of the updated
  tests elsewhere, 10 fail and 5 pass (the points-mode shadow tests and three legacy tests,
  unchanged in substance; recorded as 9 and 6 until the second Claude review recounted them). **Mutations:** 44 of the fixes, each run against the new file and the
  shadow tests (`mutate.py` in the session scratchpad): all 44 killed by an assertion or a
  refusal, none by a crash; six needed a test added after a first run (`own_bottom`,
  `verify_fragment_mz`, `bounds_ms1_charge`, `subset_header`, `subset_cells`, and
  `isolation_unknown_rows`, which hung the test process until the widening refuses an empty or
  NaN envelope and stops at a cap).

  | # | Finding | Fix | Test |
  |---|---|---|---|
  | H1 | A legacy plan revision 2 changed was read when its formula tag was spelled `formula:` / `FORMULA:`, or when it held MS1 channels only (Se, Fe, ¹⁸O, ²H: shares of a composition now unmodelled), then written back as revision 2 (by `write`, and by the sweep for its workers) | Decision 19: a legacy plan (or one of other chemistry data) is recomputed and refused where it differs | `test_h1_…` (5) |
  | M2 | An isotope placed below 0 was not the ion's own: M0 counted the plan's M−4 (counts [0, 1]) | Decision 20 | `test_m2_…` |
  | S2 (§1.5) | Shadow positions within ±20 ppm of the ion's physical isotopes beyond the plan's | Decision 20 | `test_s2_…` (2) |
  | M1 | The reach rule was dropped wherever the envelope is not modelled (6 M+20 channels passed under `envelope="monoisotopic"`) | Decision 21 | `test_m1_…` (2) |
  | Sci F2 | M0 is not always possible (y(n−1) of G + 30 W + K at 4+, complement b1 = G reaching 8, in a window sending M+9..M+17) | Decision 21: recorded, not checked | — |
  | Ex F1 | The gate composed the whole plan in every scan-major worker: 9.6 KiB a query | Decision 22 | `test_f1_…` |
  | M3 | `targets.parquet` was not bound to its plan | Decision 23 | `test_m3_…` (3) |
  | Ex F3 | The source digest was a field a caller could give: `replace(…, source_digest=None)` and the constructor took other targets (a conditional share of 1.267) | Decision 23 | `test_f3_…` |
  | M4 | Pickle and deepcopy gave writable arrays; cached results were writable; `replace` froze the caller's array | Decision 23 | `test_m4_…` (3) |
  | Ex F2 | The older-reader duplicate-ion check had no test | Test (a pin) | `test_f2_…` |
  | L2 | `eligible`, `header`, `cells`, `shadows_of` took queries outside the batch | Decision 23 | `test_l2_…` (10) |
  | L3 | `from_tables` took channel rows contradicting their query | Decision 23 | `test_l3_…` (7) |
  | Sci F1 | A global H/O label raised in `fragment_envelope` for the whole sweep | Decision 24 | `test_science_f1_…` (4) |
  | Sci F3 | P_F, P_C and J were FFT noise (≤ 1.2 × 10⁻¹⁶) past the reach | Decision 24 | `test_science_f3_…` |
  | L4 | Pure functions truncated or extrapolated impossible inputs | Decision 25 | `test_l4_…` (13) |
  | L5 | Duplicate ion types compiled duplicate ions | Decision 25 | `test_l5_…` |
  | L1 | Shadow meaning changed under one schema version; the scorer's key had no chemistry | Decision 25 | `test_l1_…`; `test_massspec_search_score` |
  | Ex F4 | Six surviving mutations and one caught by a crash | A test each (the crash now a raised fault: `isolation_envelopes` refuses an envelope with no share or a NaN one and caps its widening) | `test_the_gate_holds_…`, `test_a_global_label_s_deficit_…`, `test_a_selenium_envelope_…`, `test_mutant_…` (2), `test_m1_an_unmodelled_…` |
  | Ex F5 | `_units` called `np.unique` per peptide; `isotope_mass_defects` is quadratic in its width | Decision 25 | (parity) |
  | Ex F6 | The plan digest takes 7.1 s at 1M queries, at every read | Decision 25: recorded | — |

  19. **A legacy plan is judged by what it holds (H1; revises decision 12).** A plan read without a
      chemistry revision, or with one whose chemistry data differ from this code's (a BLAKE2b of
      `elements.json`, `unimod.json` and `neutral_losses.json`, recorded since in
      `x.massspec.sweep.chemistry_data` and bound by the plan digest where present, so plans written
      before keep their digests), is recomputed from its query table and refused where anything
      differs (`queries._verify_chemistry`): each derived precursor m/z (as the compile derives it,
      to 10⁻⁹ relative), every MS1 channel (their number per query, charges, isotopes, m/z, and
      abundances to 10⁻⁶ with NaN where not modelled), and every fragment channel's m/z (each joined
      to the ladder of its peptide, series, bond, charge and loss; an ion the ladder does not make
      is refused); its envelope is recomputed and compared, as before. So the formula pattern
      (`_LEGACY_FORMULA`) is gone, and with it the case-sensitivity: what the parser reads now is
      what is compared, whatever the tag's spelling. Once verified, the plan holds this code's
      chemistry, so writing it as revision 2 is true (the review's (c): no route can stamp an
      unverified plan, since every read of one verifies it). Against the review's own plans written
      by 06326b7 and ca22613 (40 plans, the boundaries review's H1 probes): 24 are read, each
      identical to the plan compiled now, and 16 are refused, among them all five classes the review
      found read (lower- and upper-case `formula:`, Se, Fe, ¹⁸O and ²H at MS1 alone); none that
      differs is read. Kept from decision 12:
      fragment isotope channels in a legacy plan are refused (`fragment_isotopes` above 1), and so
      are fragment channels naming one ion several times (an older reader's rewrite). Also
      corrected: a legacy plan holding a signed formula of this chemistry was refused by its
      spelling alone; it is now read. Chemistry data are in the identity because UNIMOD's or an
      element's mass changes every derived m/z as a code change does; `CHEMISTRY_REVISION` stays
      for changes of the code's reading.
  20. **A lone ion holds nothing of its own among its shadows (M2, and §1.5's S2; extends decision
      18). PI decision: this departs from the prototype's chance count.** A position k of a channel
      of isotope i is the ion's own isotope i + k, neither a hit nor exposed (in the map, the cell
      view and the dense view; `sweep.shadows.own_positions`): wherever the plan places that isotope
      for the ion (`bottom ≤ i + k ≤ top`, from `isotope_bounds`: a fragment's block 0..n − 1, or
      the query's MS1 channels at that charge, now with their lowest as well as their highest, M2);
      and wherever else the ion has it physically (from 0 up, or below the plan's lowest when the
      plan places negative isotopes, incomplete labelling's lighter forms) if the isotope, at the
      channel's m/z + k·δ/z (δ the ¹³C − ¹²C spacing), lies within the position's tolerance:
      |k|·|Δ − δ|/z ≤ 20 ppm of the position. That is the §1.5 fork's measured table
      (`docs/plans/sweep.md`, "Decisions after the Claude review of §1.5"; a test holds it): 0 to 11
      of the 40 positions at 1+ from 200 to 2000 Th, 2 to 20 at 4+. No upper cap on the isotope (one
      past the envelope's visible end is faint for a small ion and far for |k| ≥ 15 below 2000 Th);
      `count="points"` (the bench's parity mode) and every parity test are unchanged. The prototype
      counted these positions as chance: an ion alone with its envelope at 1000 Th 2+ read h = 11,
      rising with its own intensity; now 0. The pilot's numbers therefore need the positions kept,
      which `hits` (the bit mask) still allows for the positions not excluded, and a ladder
      `feature_version` that counts shadows must bump: **PR A's must bump on merge.**
      `SWEEP_SCHEMA_VERSION` is 13 (the shadow table's values changed, its columns not). Revised
      by decision 26: the lighter forms are the labels', the physical isotopes are judged at their
      own m/z, and the exclusion ends at the ion's reach.
  21. **The reach rule holds wherever it is known (M1; extends decisions 2 and 14), and M0 is not
      judged (science F2; corrects decision 2).** A fragment's reach is its atoms', not the
      window's: a query whose envelope is not modelled has no window test, but its isotope channels
      past their fragment's reach are no evidence (six M+20 channels of ions that carry at most 19
      passed under `envelope="monoisotopic"`; best 6 → 0). Decision 2 said M0 "is always possible in
      a window that made the query eligible"; it is not: by the same rule fragment isotope 0 needs
      a transmitted k in [0, its complement's reach], and y(n−1) of G + 30 W + K at 4+ (complement
      b1 = G, reach 8) has none in a window sending M+9..M+17. **Decided, for the PI: not checked.**
      Checking it would compose every ion of every plan, fragment isotopes or none, for windows that
      cut away a precursor's lightest nine isotopes, where only an ion whose complement is one G, A
      or S residue can fall out; the record is corrected instead (`possible_channels`' docstring).
  22. **The gate composes the queries it is asked about (execution F1; revises decision 14).** The
      first gated window group computed the reach of every ion of the plan, once in each scan-major
      worker and in the in-memory sweep. `QueryPlan.fragment_reach_at(channel_at, channel_query)`
      composes the asked queries' ions alone (one row an ion, each composition once), keeps them in
      an int16 per channel (4 bytes a channel of the whole plan, made lazily and not pickled: 41 MiB
      a worker at 400,000 queries, whatever is asked, where this record said +0 MiB; since decision
      30 it costs the queries asked), and `possible_channels`
      asks for the window group's channels; `fragment_reach` (the whole plan) is still there, frozen.
      Measured (`reach_cost.py`, a written plan of distinct human tryptic peptides at charges 2 and 3,
      three fragment isotopes, top 10, read in a fresh process as a worker reads it; before is
      00800cb's `fragment_reach`, the gate's first ask there):

      | Queries | Fragment channels | Before: the gate's first ask | After: a window group of 50 queries |
      |---:|---:|---:|---:|
      | 100,000 | 3.0M | 3.03 s, peak RSS +480 MiB | 0.009 s, +0 MiB |
      | 200,000 | 6.0M | 5.99 s, +1,912 MiB | 0.012 s, +0 MiB |
      | 400,000 | 12.0M | 17.7 s, +2,236 MiB | 0.017 s, +0 MiB |

      (Two runs of the after side: 0.008–0.017 s, +0 MiB at every size.) The whole plan, asked
      through the cache (no sweep path asks for it), takes 2.07, 4.21 and 10.9 s with +614, +1,407
      and +2,118 MiB at 100,000, 200,000 and 400,000 queries, against 3.03, 5.99 and 17.7 s with +480,
      +1,912 and +2,236 MiB before: the same work, keyed on one row an ion rather than every
      isotope's (RSS peaks of one run each; at 100,000 the whole-plan peak is above 00800cb's).
      The plan's read itself: peak RSS 2,796 MiB before and 2,705 after at 400,000.
  23. **What a plan is bound to (M3, execution F3, M4, L2, L3).** `write` records a digest of
      `targets.parquet` (`x.massspec.sweep.targets_digest`, in the plan digest) and `read` requires
      it of a plan of a chemistry revision: a plan written before it (on the ladder branches only,
      since 2026-12-24) is compiled again; given tables are also held to every column both the
      targets and the query table carry (`precursor_id`, `peptide_id`, `is_decoy`, `decoy_set`, and
      a target's own precursor m/z). The source digest is no longer a field a caller gives: the
      channels and the envelope carry it (`Channels.source`, `IsolationEnvelope.source`, stamped by
      the first plan they are made part of), so other targets under them are refused by `replace`,
      the constructor and `from_tables` alike, and another plan's channels under these targets too.
      A plan is frozen again when unpickled or deep-copied (`__setstate__`), carries none of its
      caches in a pickle, freezes its cached results (`fragment_reach`, `isolation_points`,
      `precursor_order`, the monoisotopic envelope) and copies a caller's per-query arrays rather
      than freezing them. `eligible`, `header`, `cells`, `shadows_of` and `eligible_cells_of` take
      `queries` only as an ascending subset of the batch, as `transmission` did. `from_tables`
      refuses channel rows that contradict their query or cannot be (a fragment of another
      precursor charge, an MS1 channel of another where no `charge_range` asks, an m/z not finite
      and positive, an MS1 abundance outside [0, 1], a null MS1 isotope, fragment evidence keys not
      the compile's), checked a million rows at a time: a read at 200,000 queries takes 2.3 → 3.1–3.4
      s, its peak RSS unchanged (1,745–1,752 → 1,718–1,722 MiB).
  24. **A global H or O label is not modelled, with its reason (science F1), and an envelope is
      exactly 0 past its reach (science F3).** `fragment_compositions` gave a peptide labelled on H
      or O (`<D>`, `<2H>`, `<T>`, `<18O>`) a raise, which the sweep's `fragment_envelope` passed on
      for the whole batch; it now gives the appended reason `label_refused` (NaN), as every other
      entry point treated it, and the other queries' rows are the same bits as in a plan without
      it. P_F and P_C are set to 0 past `isotope_reach` before they are used (their extent, their
      truncation and J), so the envelope, the gate and the defects agree on support (J was up to
      10⁻¹⁶ where the gate says impossible, a finite log J of about −39).
  25. **Inputs, versions and costs (L1, L4, L5, execution F5, F6).** `core.validate` (new, numpy
      only) holds one rule for whole numbers and probabilities: `isotope_mass_defects` and
      `isotope_distributions` take whole, non-negative atom counts and widths (10.7 atoms had been
      read as 10, `n_peaks=True` as 1); `fragment_compositions`, `fragment_envelopes` and
      `joint_shares` take whole indices and widths and probabilities in [0, 1] (T = 5 gave J = 4.14);
      `Channels.counts` / `take` and their envelope's take query numbers in range (`counts([-1])`
      was −168). `ChannelSettings` refuses an ion series named twice. `SWEEP_SCHEMA_VERSION` is 13,
      and the KL scorer's record (and so its key) holds the chemistry revision and data digest.
      `_units` looks up a label set's residues at once rather than one `np.unique` per peptide; the
      quadratic cost of `isotope_mass_defects` in its width is documented (3.6 s for 100,000
      compositions at 12 peaks, 290 s at 96). The plan digest's cost (7.1 s and 0.5–0.9 GB at 1M
      queries, at every read) is recorded, not changed.
  - **What PR A needs on merge-up:** its ladder `feature_version` bumps (decision 20: the shadow
    counts of lone ions change); its reducers' use of `plan.isotope_top` (if any) becomes
    `shadows.isotope_bounds`; `plan.fragment_reach` callers on a hot path ask `fragment_reach_at`
    for their channels; `own_positions` takes `(isotope, bottom, top, mz, charge, settings)`.

- **Revised after the second Claude review (2026-12-26).** Two Claude reviewers read §1.3 at
  1b6a0ed (boundaries `f13b-boundaries.md`: two medium, M-A and M-B, and eight low, L-1 to L-8;
  science and execution `f13b-science-exec.md`: five low, F1 to F5, F3 being M-A; probes under
  `/var/tmp/claude-review/f13b-*`). Every finding is fixed; one question went to the PI and was
  decided (decision 26). Each fix has a test in
  `tests/test_massspec_fragment_envelope_claude_review2.py`, or among the updated shadow tests in
  `test_massspec_fragment_envelope.py`, `test_massspec_fragment_envelope_claude_review.py`,
  `test_massspec_sweep_ragged.py` and `test_massspec_sweep_review.py`, that fails on 1b6a0ed except
  the pins named below. Own-isotope positions are held to an independent oracle
  (`tests/_own_isotope_oracle.py`: the review's atom-by-atom isotopologue bins, no production
  imports), not to this code's own formula. On 1b6a0ed (`git archive` overlaid with this branch's
  tests): of the new file's 49 items, 46 fail and 3 pass: L-6's two "position 0"
  cases (a block moved to another bond was refused before too, by its evidence key: kept as
  controls) and F4's T = 1.001 pin. Of the 46, 5 fail on an API this review added
  (`own_positions_at` four times, `fragment_reach_at` without `channel_query`; F1, F2 and L-8 also
  have tests that fail by assertion, F5 has not), the rest by assertion or by the defect itself. Of the
  updated tests elsewhere, 9 fail and 4 pass (the points-mode brute-force counts, h9's
  precursor-major case, which reads no MS1 shadows, and m13, whose refusal moved earlier). **Mutations:** 22 of 22 killed, each by an assertion or a refusal (`/var/tmp/f13-fix2/mut/mutate.py`, one or more
  a fix, each against the tests that name it); `L6_charge_ceiling` survived a first run, since
  given tables are now recompiled and a charge of 5 changes no stored m/z, and is killed by a test
  of a written plan read under its own digest, where nothing is recompiled.

  | # | Finding | Fix | Test |
  |---|---|---|---|
  | M-A (= Sci F3) | A plan of other chemistry data was held to this code's chemistry at its monoisotopic fragments alone: isotope rows placed with another ¹⁵N or ³⁴S mass were read and stamped as current | Decision 27 | `test_ma_…` (2) |
  | M-B | Tables given to `from_tables` were checked only when legacy or of other data: GGGGGGGK's channels under PEPTIDEK's queries, and m/z moved by +0.5 Th, were read | Decision 27 | `test_mb_…` (7) |
  | Sci F1 = L-8 | Below M0, everything within tolerance was the ion's own wherever the plan placed a negative isotope: `for_scoring`'s M−1 hid a chance hit 6 steps below an unlabelled peptide (0 of 30 for 1 of 35), and a SILAC M−4 excluded M−9..M−17 | Decision 26 | `test_f1_…` (3), `test_l8_…` (2), `test_m2_…` (2, updated) |
  | Sci F2 | Isotopes the plan does not place were judged on the ¹³C spacing: S-rich M+4 at 1–2 % of the apex, 5–17 ppm from their positions, read as 21–29 ppm and counted as chance | Decision 26 | `test_f2_…` (2), and the updated shadow tests |
  | PI | Exclusion past an ion's reach (where its envelope is exactly 0) | Decision 26 | `test_pi_a_placed_…` |
  | PI (follow-up) | Exclusion of isotopes below 10⁻⁶ of the ion's apex | Decision 26 (floor), after `dcf62e5` | `test_pi_an_own_isotope_below_the_floor_is_chance` (2) |
  | L-1 | A runtime modification (`UNIMOD.register_custom`) was not in the chemistry identity | Decision 28 | `test_l1_…` |
  | L-2 | A plan written by main (no targets digest) read another plan's targets of the same ids, and a targets digest bound nothing without a plan digest | Decision 28 | `test_l2_…` (2) |
  | L-3 | A refused construction left its fresh parts stamped; `replace(part, source=None)` unbound a part | Decision 28 | `test_l3_…` (4) |
  | L-4 | Making a plan froze the caller's channel and envelope arrays | Decision 28 | `test_l4_…` |
  | L-5 | The gated XIC trace changed under one schema version | Decision 30 | `test_l5_…` (a pin of the bump) |
  | L-6 | Fragment charges 0, −1, 5 (of a 2+), another bond, abundance 7 or −1 were read | Decision 29 | `test_l6_…` (14) |
  | L-7 | `joint_shares` rows summing past 1; wrong-width counts; `fragment_reach_at` 1.5, −1 and a foreign `channel_query`; `points_of` −1 and descending; `dense_view` [1.0, 2.0] | Decision 29 | `test_l7_…` (6) |
  | Sci F4 | Mutants of the isotope bounds in the dense and cell views survived at 5 isotopes; T slightly above 1 untested | One computation for every view (decision 26), and tests | `test_f4_…` (2; T = 1.001 a pin) |
  | Sci F5 | Decision 22's "+0 MiB": the reach cache was 4 bytes a channel of the whole plan | Decision 30 | `test_f5_…` |

  26. **An ion's own isotopes are its own physically, per ion, bounded by its reach and by an
      abundance floor (science F1, F2, L-8; revises decision 20). Decided by the PI (2026-12-26):
      bounded by the reach, and, on top of it, a floor of 10⁻⁶ of the ion's apex.** A shadow
      position k of a channel of isotope i is the ion's own isotope i + k, neither a hit nor
      exposed, when the ion can have that isotope (from its lightest form to its reach, and at
      least the floor of its apex) and either the plan places it or its own m/z lies within the
      position's tolerance:
      - **Lightest form:** 0 for an unlabelled ion, whatever isotope offsets the plan places; for a
        labelled one, minus its fixed heavy atoms' spans (`FragmentCompositions.lightest`, and
        `fragment_envelope.precursor_compositions` at MS1): SILAC K's y ions −8 and its b ions 0,
        a `<13C>` b1 of PEPTIDEK −5. Since the third Claude review (decision 32) each heavy atom
        counts its isotope's excess over its element's lightest (³⁴S 2, ¹⁸O 2), and a selenium ion
        has its natural lighter isotopologues (⁷⁴Se at M−6). An ion whose composition is not known
        (a bare mass, a global H or O label) has no lighter form and no upper bound, and keeps the
        ¹³C spacing.
        This is new for labelled fragments, whose plan places no negative isotope: their lighter
        forms within tolerance are now their own too.
      - **Reach:** the most extra neutrons its natural atoms carry (`isotope_reach`, and at MS1 the
        peptide's natural atoms). Past it the envelope is exactly 0, so a position there is chance
        **even where the plan places the isotope**: `<13C><15N>GGG…`'s b1⁺ (natural H₃O, reach 5)
        with 21 fragment isotopes had M+4..M+20 as its own, 23 of 40 positions exposed; the reach
        leaves M+4 and M+5 (38), and the floor neither (40). **On the reviewer's case the reach
        frees nothing**: YLYEIARRHPYFYAPELLYYANK at 3+
        and 4+ (2.9 kDa) has a reach of 448, so its excluded positions are bounded by tolerance,
        not by reach. There the reviewer counted 7 of 40 positions excluded below 10⁻⁶ of the apex
        (17 excluded, on the spacing); judged at their own m/z (below) 20 are excluded, 10 of them
        below 10⁻⁶ and 7 below 10⁻⁹ (the oracle, `floor_count.py`); LVNELTEFAK 2+: 8 excluded, 3
        below 10⁻⁶; DAEFRHDSGYEVHHQK 3+: 17, 10. Hence the floor.
      - **Floor (PI, 2026-12-26):** an isotope whose predicted share is below
        `shadows.OWN_ISOTOPE_FLOOR` (10⁻⁶) of the ion's apex is not its own, wherever the plan
        places it; a position on it is chance. The share is of the ion's own envelope (at MS1 the
        peptide's; a fragment's natural atoms until the third Claude review, its joint J since:
        decision 31), the apex taken over the
        envelope far enough to hold it (its mean plus six standard deviations); lighter forms and
        ions not modelled have no floor. The floor is `ShadowSettings.own_floor` (default the
        constant; 0 keeps every isotope to the reach), so it is in the shadow settings every sweep
        output records (`x.massspec.sweep.shadows`) and in the plan's own-position cache key.
        Positions it frees (`floor_frees.py`, the MS1 M0 channel, the oracle agreeing on each):
        YLYEIARRHPYFYAPELLYYANK 3+ and 4+, 20 → 10 excluded (M+4..M+13 left); DAEFRHDSGYEVHHQK
        3+, 17 → 7; PEPTIDEMK 2+, 12 → 6; LVNELTEFAK 2+, 8 → 5. PEPTIDEMK y8⁺ with five fragment
        isotopes: its M0 exposes 34 positions (29 without the floor), its M+4 37 (29). On
        `dcf62e5` (the commit before the floor) its test fails by assertion (2 of 2), and so do
        the updated shadow tests (8 items; h9's precursor-major case, which reads no MS1 shadows,
        passes); four mutants (the floor off, the constant at 10⁻⁹, the cache key without it, an
        apex from four bins) are killed, 26 of 26 with the review's. The cost of the own positions
        is unchanged within noise (0.8–1.1 ms a query at MS2 the first time).
      - **Own m/z:** each isotope at its abundance-weighted mean
        (`core.chem.isotopes.isotope_mass_defects`, every distinct ion composition once), from the
        ion's M0 (a fragment's isotope 0 channel; an MS1 channel less i ¹³C steps, as
        `neutral_envelopes` places MS1 channels), lighter forms on the ¹³C spacing. Isotope means
        drift onto the averagine lattice (`MASS_CLUSTER_SPACING`), so more is excluded than on the
        spacing: before the floor PEPTIDEMK y8⁺ M0 excluded M+4..M+14 (M+4..M+6 on the spacing),
        PEPTIDEK 2+ MS1 M+8 and M+9 (17 and 19 ppm; M+9, at 2 × 10⁻⁷ of the apex, falls below the
        floor). CMCMK 1+'s M+4 (2.3 %) is now its own. The §1.5 measured table
        (`docs/plans/sweep.md`) still holds where nothing is known of the ion.
      - One computation serves the map, the cell view and the dense view
        (`QueryPlan.own_positions_at(level, channel_at, settings)`, kept per plan for the queries
        asked), so the views cannot part (science F4's surviving mutants). Cost
        (`own_cost.py`, a 100,000-query plan of random tryptic peptides at 2+ and 3+, three
        fragment isotopes): at MS2 0.8–1.3 ms a query the first time (2,000 queries, 314,292
        channels: 1.63 s; 50 queries: 67 ms), 27 ms cached; at MS1 62–350 µs a query; peak RSS
        unchanged. Its own work is the per-channel mask (45 %) and the isotope means (27 %).
        `_truncated_product` runs coefficient-major for it, 5–7× faster and bit-identical.
  27. **Every plan not read whole under its own digest is recompiled (M-A, M-B; extends decision
      19).** `from_tables` verifies a plan's chemistry unless it was read from its own files under
      its plan digest with this code's chemistry data, and the check covers every fragment channel,
      isotope rows included (each at its ladder m/z plus its isotope's mean defect over its charge,
      the isotopes running 0, 1, … in each ion's block). What the channels are (a null isotope, a
      block that does not rise) is checked before whether this chemistry gives them, so those keep
      their own messages.
  28. **Identity (L-1 to L-4).** The chemistry data digest covers the modifications and losses
      registered in the process beyond the packaged data (canonical JSON of each), so a plan of
      `CUSTOM:1` = C2H2O is recompiled where it is C3H4O. A targets digest binds wherever it is
      recorded, with or without the plan digest; a plan with none (written by main) is refused if
      its targets hold anything its query table cannot vouch for (`rt_center`, `rt_start`,
      `rt_end`, `scan`, `rt_library`, `rt_scale` not null). A part's `source` is
      `UNBOUND_SOURCE` until a plan stamps it (`None` refused, so it cannot be cleared), and a plan
      stamps its parts only after every check passed. A plan copies a caller's writable arrays and
      freezes its copies; its own constructions freeze in place.
  29. **Inputs (L-6, L-7).** `from_tables` refuses a fragment charge below 1 or above what the
      precursor's charge allows (`ChannelSettings.fragment_charge_ceiling`), a negative bond, a
      negative fragment abundance, and one above 1 where the source gives shares (unmodelled,
      uniform, library; others are any non-negative scale). Position 0 is the first bond (b1, or
      y(n−1)), not an impossible row as the review read it; a block moved to another bond is
      refused by its m/z. `core.validate.probability_array(..., distribution=True)` holds each
      row's sum to 1 (P_F and P_C; T stays elementwise); `isotope_distributions` refuses counts not
      `(N, len(ELEMENT_SYMBOLS))`; `fragment_reach_at` takes whole channel numbers of the plan
      and refuses a `channel_query` that is not theirs (now optional); `points_of` takes ascending
      query numbers; `dense_view(queries=)` takes integer query numbers as the batch does.
  30. **Versions and costs (L-5, F5).** `XIC_TRACE_SCHEMA_VERSION` 4: a gated trace follows the
      gate, which the reach rule changed (M1's case: 18 rows → 0). `SWEEP_SCHEMA_VERSION` 14: the
      shadow values changed again (decision 26), no column. The reach cache is kept per query
      asked (`_PerQuery`: 8 bytes a query of the plan and the asked channels' values; 50 queries
      of 200 cost one 1,024-row block), where it was 4 bytes a channel of the whole plan.
  - **The fails-before accounting of the first review** read 9 fail and 6 pass for the updated
    tests elsewhere; a machine recount gives 10 and 5 (corrected above).
  - **What PR A needs on merge-up:** its ladder `feature_version` bumps again (decision 26: shadow
    counts change for S-rich, labelled and high-isotope cells, and with the abundance floor, which
    the version must name: a change of `OWN_ISOTOPE_FLOOR` or `own_floor` moves it too);
    `ShadowSettings.own_floor` and `describe()["own_floor"]`; `shadows.own_positions` takes
    `(isotope, bottom, top, mz, charge, settings, *, lightest, reach, own_mz, m0, own_share)` and a
    sweep path
    asks `QueryPlan.own_positions_at(level, channel_at, settings)` instead;
    `fragment_reach_at(channel_at, channel_query=None)`; `Channels.source` /
    `IsolationEnvelope.source` default to `UNBOUND_SOURCE` and refuse `None`;
    `FragmentCompositions.fragment_lightest` / `.lightest`; `precursor_compositions`; given tables
    are recompiled (a test that builds a plan by hand from edited tables now meets the chemistry
    check); `SWEEP_SCHEMA_VERSION` 14 and `XIC_TRACE_SCHEMA_VERSION` 4.

**The third Claude review of §1.3 (2026-12-26)** (`f13c-boundaries.md`: M-1, M-2, L-1 … L-12;
`f13c-science-exec.md`: S2 … S6, E1 … E5). Each fix has a test in
`tests/test_massspec_fragment_envelope_claude_review3.py`, and the oracle is fixed (S2: ¹⁸O lacks 4
neutrons for two atoms, not 2; `Dimethyl:2H(4)` added) and cross-checked against the reviewer's on its
random set (seed 7 and the extras: 1,216 MS1 and 15,354 MS2 channels, 0 disagreements). Against the
fixed oracle, production agrees on 7 fixed and 300 random peptides (SILAC, `<13C><15N>`, ¹⁸O(2),
Dimethyl-d4, M₁₀, Se): 1,228 MS1 channels and 9,984 MS2 b/y channels under each isolation, at the
floor and at 0, with 0 disagreements (`prod_vs2.py`; a selenium peptide's fragment isotope channels
are placed on the ¹³C spacing by the compile and read so).

  31. **A fragment's own isotopes follow what its precursor's isolation sends (S5; the parent's
      decision, for the PI to confirm).** A fragment carries no more extra neutrons than the
      highest precursor isotope the envelope sends: none above M0 under
      `Isolation(envelope="monoisotopic")`, the envelope's last isotope where it is modelled, no
      bound where it is not. Its floor is on its joint share J(b) = P_F(b)·Σ_K P_C(K − b) over the
      sent K (exact series products, `core.chem.isotopes._bin_series`, the sum a difference of
      cumulative sums), not P_F. Positions this frees, as the reviewer counted them (fragment M0
      channels under the monoisotopic isolation, positions on isotopes ≥ M+4): PEPTIDEMK 2+
      94 of 1,280 → 0, LVNELTEFAK 2+ 82 of 1,440 → 0, YLYEIARRHPYFYAPELLYYANK 3+ 491 of 3,520 → 0,
      M₁₆K 3+ 552 of 2,560 → 0; the gate and the own positions now agree. **Revised by decisions
      38–40:** the floor is on J only under the monoisotopic isolation; over a modelled envelope
      it is on P_F, the bound computed at an internal tail (these counts hold under the
      monoisotopic isolation only; under the default envelope a narrow window frees nothing:
      decision 40).
  32. **Lighter forms at their own spacing (S6, S3, S4).** A labelled ion's lighter forms are
      enumerated per label isotope (²H, ¹³C, ¹⁵N, ¹⁸O, ³⁴S, …: `fragment_envelope.heavy_isotopes`,
      `lighter_steps`), each way of lacking s neutrons at its own mass, near if any way lies
      within tolerance; ³⁴S lacks 2 (it counted 4); a selenium ion (whose M0 is ⁸⁰Se) has its
      natural lighter isotopologues and upper isotopes at their means (`OwnIons.reference`;
      `isotope_mass_defects(from_lightest=True)`), so a SeMet peptide alone with its isotopes
      counts 0 chance hits at M0, M+1, M+2 (3, 4, 5 before). Lighter forms stayed unfloored here
      (a heavy SILAC partner's M0 exposed 30 of 40 positions, K8, and 28, R10, where its light
      partner exposes 35); **superseded by decision 35** (the PI's purity floor, 2026-12-26: each
      way's share from 99 atom % enrichment, the 10⁻⁶ floor on it, convolved with the natural
      bins: K8 and R10 expose 35, as their light partners). Dimethyl-d4 ×2
      now excludes nothing below M0 (its D-loss forms lie 23–34 ppm away); ¹⁸O(2) excludes k = −4.
  33. **Plans are verified once, wherever made (M-1, L-4, L-7, M-2).** A plan is `verified` when
      compiled, read whole under its digest, read and verified from given tables, taken or
      pickled from a verified plan, or moved by `_with_where` (RT and MS1 bounds and assigned
      scans: `with_ms1_brackets`); `replace` and the constructor make an unverified plan, whose
      channel values are checked where it is made, and which `write` and `sweep` hold to its
      queries' chemistry (`_verify`: the `from_tables` checks) or refuse, so a sweep in memory and
      on disk take and refuse the same plans. A caller's part without a stamp (a fresh
      `Channels`, or `replace(part, source=UNBOUND_SOURCE)`) is verified against the targets it
      joins. A fragment isotope row above M0 carries no abundance (NaN). A fragment abundance
      source gives shares only where its `describe()` names one of the share sources; one that
      names none gives intensities (its plan was refused on read and by every worker). **Revised
      by decisions 41–43:** the mark is the chemistry it was given under, not a bool; what it
      covers is each channel's values and the selection's bounds, not that the selection is
      whole.
  34. **Identity and inputs (L-1, L-2, L-5, L-6, L-9, L-10, L-12).** The chemistry digest of a
      plan covers only the registrations its sequences (id, name or alias, case ignored) and loss
      ids can name, each with what its names resolve to here; a sweep hands its spawned workers
      the caller's registrations (`custom_registrations`, `_init_worker`), so a worker neither
      re-verifies a plan for an unused one nor fails on a used one. A recorded targets digest
      binds given tables too. `own_positions_at` takes a level of the plan (whole, ≥ 1, not a
      bool); `own_floor` is canonical (−0.0 is 0.0, a float32 1e-6 is 1e-6);
      `reference_offsets` takes whole non-negative counts; refusals print plain numbers.

  - **Costs (E1, E2; `cost.py` on the reviewer's plans, a 100,000- and a 400,000-query plan of
    random tryptic peptides at 2+ and 3+, MS1 + MS2, three fragment isotopes; each ask a fresh
    process, the plan read from disk; measured while other sessions' test suites ran, load 4–6, so
    times are high by up to 2×).** Own positions are computed in bounded calls
    (`OWN_CHANNELS`: 2¹⁶ fragment channels, 2¹⁴ MS1), pairs of (cell, isotope) only for physical
    isotopes in reach of a shift, 2¹⁸ pairs at a time, narrow composition columns; kept as 5 bytes
    a channel (a bit a shift), the reach one int16 pair an ion.

    | Ask (MS2, 100k plan) | Channels | First ask | Cached | Peak added | 1b6a0ed (same machine) | 66ba85b (reviewer) |
    |---|---|---|---|---|---|---|
    | 2,000 queries | 375k | 0.93–1.02 s | 20–29 ms | +47–48 MiB | 0.65 s, +603 MiB | 2.55 s |
    | 5,000 | 923k | 2.1–3.4 s | 70–97 ms | +61–66 MiB | 1.64 s, +1,485 MiB | 5.7 s, +2.7 GB |
    | 10,000 | 1.85M | 4.0–7.4 s | 124–214 ms | +85–101 MiB | 3.23 s, +2,989 MiB | 11.5 s, +4.7 GB |
    | 20,000 | 3.72M | 12.0 s | 332 ms | +207 MiB | 7.12 s, +6,002 MiB | 43.7 s, +9.5 GB |

    The 1b6a0ed column is corrected by the fourth Claude review (E1): it was measured in-process after
    `compile_queries` without resetting the high-water mark, so its transient hid under the compile's
    peak (+0, +126–340 MiB, +4.3–4.4 GB); each ask in a fresh process, the plan read and the peak reset
    (`/proc/self/clear_refs`), 1b6a0ed adds +603, +1,485, +2,989 and +6,002 MiB (the reviewer's
    `x/cost_1b6.py`, unloaded). At 400,000 queries: 2,000 asked 1.47 s (+45 MiB), 20,000 13.5 s (+135 MiB). MS1: 2,000 queries
    189 ms (+2 MiB), 20,000 1.31 s (+21 MiB). The peak no longer grows with the window group; the
    time is 2.3–2.9× 1b6a0ed's at 2,000 queries (the review asked ≤ 2×), the difference being the
    joint J (decision 31: P_F and P_C to the envelope's last isotope, 0.37 of 1.5 s profiled) and
    the lighter forms; 1b6a0ed computed neither. E2 (every query asked in groups of 2,000, as an unscheduled
    worker): at 100,000 queries the own cache 104 MiB and the reach 28 MiB (57 s); at 400,000, 396 and
    108 MiB, 504 MiB in all (231 s), against 726 + 364 MiB before. The review's 284 MiB (1b6a0ed's
    reach cache alone) is not reached: the own positions are a cache 1b6a0ed did not keep, and at 40
    bits they are 5 bytes a channel of the 74.4M asked (the store's growth slack is 11 %).
  - **L-1:** a worker's read of a 20,000-query plan (MS1 + MS2, three fragment isotopes) written
    where an unused `CUSTOM:9` was registered: 2.6–3.3 s and no chemistry check, where 66ba85b's
    read by a process that saw the registration took 2.7 s under the same load (the reviewer: 1.70
    s seeing it, 8.00 s not, unloaded). A plan using a custom modification sweeps with 2 workers
    (it failed in them before, at 1b6a0ed too).
  - **Fails-before, by machine** (an archive of 66ba85b with this round's test files overlaid, junit
    classification): of the 68 new items, 67 fail; the `_truncated_product` pin passes (a pin: it
    kills the reversed-sum mutant). L-11's test fails with 66ba85b's own review-2 file (the overlay
    carries the fix). Of 14 updated items, 10 fail; the 4 that pass are pins (`test_l1_a_…`, which
    L-11 changed, m2[−8], and the brute-force counts by points ×2).
  - **Mutants** (`/var/tmp/f13-fix3/mut/mutate.py`, 40 on this round's lines and the review's nine
    survivors mapped onto them, each against seven test files with `-x`): 37 killed, the nine among
    them. Three survive and are equivalent: the floor's cut of an ion's table (the engine drops a
    pair below the floor whatever the table's extent), the width's clamp at 0 (the pair engine
    allocates nothing by it; it only bounds `top`), and `near = True` for a lighter form's pair
    (overwritten by `_lighter_near` on the next line; the same line's tolerance doubled is killed).
  - **E3, the second review's accounting, corrected:** of the 51 items of
    `test_massspec_fragment_envelope_claude_review2.py`, 47 fail on 1b6a0ed (45 of the 49 that are not
    the floor test); `test_f1_…[plain]` became a pin with the floor (1b6a0ed already gives 1 of 35),
    so F1 is held by `[m-1]` alone; on `dcf62e5` 9 updated items fail elsewhere, not 8 (h9's
    scan-major case among them).
  - **What PR A needs on merge-up (in addition to the above):** `shadows.own_positions(isotope,
    bottom, top, mz, charge, settings, *, lowest, highest, m0, ion, ions, budget)` with
    `shadows.OwnIons` (the floor from `settings.own_floor`, shares required where it is above 0);
    `FragmentCompositions.fixed_isotopes` / `.fixed_counts` (`.fragment_lightest` is gone,
    `.lightest` is computed); `precursor_compositions` returns `(natural, isotopes, fixed, ok)`;
    `QueryPlan.verified`; `chemistry_data_digest(modified_sequences=None, loss_ids=None)`; its ladder
    `feature_version` bumps again (S5 and S6 move shadow counts). No schema changes:
    `SWEEP_SCHEMA_VERSION` 14 stands.

**The fourth Claude review of §1.3 (2026-12-26)** (`f13d-boundaries.md`: M-1, M-2, L-1 … L-8;
`f13d-boundaries-2.md`, a second instance: M-A, M-B, L-A … L-F; `f13d-science-exec.md`: F1 … F4, E1,
N1; `f13d-science-exec-3.md`: S-A … S-E, E1), with the PI's decisions of the same day. Each fix has a
test in `tests/test_massspec_fragment_envelope_claude_review4.py`; the oracle
(`tests/_own_isotope_oracle.py`) takes the purity floor, the convolution, the internal tail and P_F,
and TMT6plex / TMTpro.

  35. **A purity floor for labelled lighter forms (PI, 2026-12-26).** Each labelled atom has an
      enrichment (`ShadowSettings.enrichment`, 99 atom % by default; `label_enrichment={"13C": 0.98,
      ...}` per label isotope), and a way of lacking m of a label's n atoms has the share
      C(n, m)·((1 − p)/p)^m of the fully labelled form's, its ways multiplied across label isotopes.
      Each way is convolved with the ion's natural bins (F1 of the duplicate science review: a form
      lacking s neutrons carries the natural isotopes too, so ¹⁸O(2) M−3 and M−1 were counted as
      chance), each component at M0 + (natural offset − lost mass)/z, and the 10⁻⁶ floor applies to
      the component's share (the way's ratio times its natural bin's share of the apex; for a
      fragment an upper bound, P_F). Below the floor a form is chance like any natural isotope.
      **Since the fifth Claude review of §1.3 (decision 49) the floor is on the sum** of an
      isotope's components (and any natural bin there), near on those within the position's
      tolerance and placed on all of them, as a natural isotope is floored on its bin; at 93a741d
      it was on each way. Above M0 only the natural bin is judged (decision 49's restriction, S-1
      of the sixth review: for the PI). Exposure (default settings; MS1 M0 channel: own positions below M0 of
      20, exposed of 40; fragment M0 channels: own positions below M0, mean and most;
      `probes/exposure.py`, rerun for the fifth review as `/var/tmp/f13-fix5/probes/exposure.py`):

      | Peptide | e29988d | 93a741d | Fifth review |
      |---|---|---|---|
      | PEPTIDEK 2+ | 0 / 35; 0, 0 | 0 / 35; 0, 0 | 0 / 35; 0, 0 |
      | PEPTIDEK[Label:13C(6)15N(2)] 2+ (K8) | 5 / 30; 2.0, 5 | 0 / 35; 0, 0 | 0 / 35; 0, 0 |
      | LVNELTEFAK 2+ | 0 / 35; 0, 0 | 0 / 35; 0, 0 | 0 / 35; 0, 0 |
      | LVNELTEFAR[Label:13C(6)15N(4)] 2+ (R10) | 7 / 28; 3.5, 7 | 0 / 35; 0, 0 | 1 / 34; 0.4, 1 |
      | TMT6plex ×2, 2+ | 7 / 27; 1.9, 2 | 1 / 33; 0, 0 | 1 / 33; 0, 0 |
      | TMTpro ×2, 2+ | 15 / 19; 5.5, 6 | 1 / 33; 0, 0 | 1 / 33; 0.8, 1 |
      | TMTpro ×3, 3+ | 20 / 13; 9.6, 15 | 2 / 31; 0.5, 1 | 2 / 31; 0.8, 1 |
      | ¹⁸O(2), 1+ | 1 / 34; 0.4, 1 | 1 / 34; 0.4, 1 | 1 / 34; 0.4, 1 |

      SILAC partners now expose what their light partners do (R10 2+ one position fewer since the
      fifth review: its M−4, 2.2·10⁻⁶ of the apex summed over 25 ways, none of them above the
      floor alone, is its own, as TMT6plex ×2's at the same sum already was): a K8 or R10 form lacking one ¹³C is
      at 6 % (K8: 6·0.01/0.99) of the apex and is the ion's own, but it lies 1.003 Da below M0,
      where no shadow is (shadows start at |k| = 4), and the forms lacking 4 or more neutrons are
      below 10⁻⁶. TMT keeps one or two positions (its ¹³C(4)¹⁵N or ¹³C(7)¹⁵N(2) per tag, 10 to 27
      labelled atoms an ion). At `own_floor=0` every way stays (K8 owns k = −8..−4, as before).
  36. **Label paths are experimental (PI, 2026-12-26: "anything related to SILAC probably needs a
      big flashing warning light").** There is no labelled test data, so wherever a plan takes a
      label-specific path (`QueryPlan.labelled`: a bracketed name resolving to a modification with
      heavy atoms, or a global label `<13C>`): a sweep warns once
      (`constellation.core.warnings.ExperimentalWarning`, a `UserWarning`, new; its message starts
      "EXPERIMENTAL; needs SILAC test data"), its workers do not warn again, and every output's
      metadata carries `x.massspec.sweep.experimental` (a JSON list of the paths:
      lighter forms and their purity floor among shadow positions' own isotopes; labelled precursor
      and fragment envelopes). `own_positions_at` outside a sweep warns once a plan. The §2 branch
      uses the same class and module.
  37. **(a) confirmed (PI):** a fragment's shadow reach is bounded by its envelope with the 10⁻⁶
      floor (decisions 26, 31); the time (2.2–2.9× 1b6a0ed) is accepted for about 30× less peak.
  38. **Own positions do not depend on `Isolation.tail` (the author's decision (d), for the PI to
      confirm; L-5).** Over a modelled envelope, a fragment's limit is its precursor's last isotope
      before what is left is at most the floor × 10⁻⁶ (`_precursor_tops`), whatever tail the user
      gives the isolation (338 of 624 masks moved at a tail of 10⁻⁴; now equal at 10⁻⁴, 10⁻⁶ and
      10⁻¹²); at floor 0 there is no bound. It binds only an ion of unknown composition (a loss):
      a known ion's own P_F floor holds it below already (decision 47). The gate's envelope still
      follows `Isolation.tail`.
  39. **P_F over a modelled envelope, J under the monoisotopic one (the author's decision (e), for
      the PI to confirm; S-C).** J over a modelled envelope differed from P_F only by the envelope's
      own tail cut, and 108 of 1,562 channels lost a position at 1.0–2.3·10⁻⁶ of the apex; the floor
      is now on the fragment's own P_F there, and on J (exact, the plan's value) where the isolation
      sends M0 alone. Decision 31's counts hold under the monoisotopic isolation.
  40. **No per-window cap (the author's decision (f), for the PI to confirm; S-B).** No code change:
      the envelope-bounded reach is the most any window can send, so in a window narrower than the
      envelope it over-excludes about 5.4 positions per fragment M0 channel (the reviewer's DDA
      windows: 94 / 80 / 485 / 542 positions, as before decision 31). A cap per window from the
      gate's transmission would remove them, at a cache per (query, window) instead of per query.
  41. **The verified mark is the chemistry it was given under (M-1, M-A).** `verified` is true only
      while `(CHEMISTRY_REVISION, chemistry_data_digest(sequences, losses))` recorded at verification
      equals the process's now; pickle carries the recorded key, not a verdict. A plan unpickled
      where a modification it names is another formula, whose alias a later registration re-bound,
      or under other package data, is unverified, so `write` and `sweep` verify it or refuse it
      (it had been written as current, its MS1 7.0 Th off). An old pickle's bool is dropped.
  42. **Plans read without partitioning, and the same sources in and out of workers (M-2, M-B,
      L-1, L-2, L-3).** Every `pq.read_table` of the sweep's own files passes `partitioning=None`
      (a `work_dir` path holding `=` was read as a hive key, and every on-disk sweep there failed;
      a branch regression). A compile whose source names a share source and gives more than 1 is
      refused (it ran in memory and failed in workers); a description is held to plain JSON with a
      string `source`, so what a worker reads is what the compile took. `sweep_precursor_major`,
      exported, verifies as `sweep` does.
  43. **Settings that choose channels are held to them (L-4).** A plan's fragment channels must be
      of its settings' ion series, at or above `min_fragment_mz`, outside `precursor_exclusion_th`,
      and no more than `top_fragments` a query; an edit to any of those without its channels is
      refused where the plan is read or verified. **Scope:** `verified` covers each channel's values
      and these bounds; it does not say the selection is whole (a loss or series the settings now
      name that the plan lacks, or which ions an abundance source ranks first): only a compile with
      that source can.
  44. **Bounds, immutability, names (L-6, L-7, L-E, L-8, L-B, L-A, L-F).** `QueryPlan.with_bounds`
      changes RT, MS1 bounds and assigned scans and keeps the mark (`replace` re-verified the whole
      plan: 19.2 s at 20,000 queries); the constructor and it hold one value a query, no lower bound
      above its upper, and a scan a whole number in [−1, 2³¹ − 1] (2⁴⁰ was written as int32 and read
      back 0). A plan with MS1 channels has level 1 and one with fragments a level ≥ 2 (they were
      dropped on write). `fragment_abundance` is a frozen dict (its lists frozen lists, equal to
      lists); arrays are sealed (a read-only view
      of a read-only owner, so `setflags(write=True)` is refused) and `query_ids` with them. The
      digest's names match under Unicode case folding, as `ModVocab` resolves them.
      `shadows.own_positions` checks its settings first and an ion's row, and `OwnIons` its shapes.
  45. **Chemistry (F1, S-A / F3, S-D / L-C, S-E / F4).** Lighter forms are convolved (decision 35).
      A fragment's cap is its limit plus its complement's natural lighter isotopologues (a b ion
      opposite SeMet carries M+4 under the monoisotopic isolation, J 10⁻³ of its apex); the gate is
      unchanged (modelled envelopes hold no Se, and the monoisotopic gate already keeps a fragment's
      isotopes to its reach). Se and a label together: the lightest is their sum (−label − ref),
      and the forms are judged in addition to Se's tabled bins. `ModVocab.register_custom` refuses
      heavy atoms whose excess the given mass does not carry (within 5·10⁻⁴ Da; every packaged label
      agrees within 2·10⁻⁶; the third round's S3 test registered ³⁴S at the ³²S mass, and now gives
      its mass). **Not modelled:** a complement's label lighter forms widen neither a fragment's cap
      nor J; fragment compositions carry no complement fixed counts. Left unmodelled under the
      experimental label paths (the fifth Claude review of §1.3, Q, measured by its science
      reviewer against an oracle that adds them to P_C): it binds in two places only. (1) A
      complement holding both selenium and a label: its ⁷⁶Se and ⁷⁷Se bins with the label lacking
      one or two neutrons triple P_C(−5), and 6 of 268 MS2 channels at the default
      `fragment_isotopes=1` (`PEPTIDEM[Se]K[K8]` b5–b7, 1+ and 2+) lose one own position at
      k = +5. (2) `fragment_isotopes` of 6 or more under the monoisotopic isolation: at 8, 360 of
      2,144 channels (17 %) lose one to three own positions, all on channels at M+5..M+7 (k ≤ −4
      reaches j = +1..+3 only from there), whose own J is 10⁻⁹ or less of the apex (an empty
      cell). For a label-only complement at the default settings it changes nothing: J(4) needs
      the complement to lack four neutrons, about 10⁻⁹ of the apex for K8.
  46. **Versions (L-D).** `SWEEP_SCHEMA_VERSION` stays 14: no output of the earlier own counts left
      this unpushed branch, the stack numbers from 14, and `ShadowSettings.describe()` now carries
      `enrichment` and `label_enrichment`, which name the rule in every output.
  47. **Cost (E1).** The result is gathered straight into the int64 output a chunk at a time; the
      asked channels are not copied and their queries are found a chunk at a time (a uint8 buffer,
      an int64 copy, the call's queries and the gather's index arrays were 39 B a channel).
      tracemalloc's peak of one ask (`x/cost_tm.py`, 100k plan): 2,000 queries 55 → 55 MiB, 20,000
      178 → 106 MiB (16 B a further channel: the output and the cache). Of the time, decision 39's P_F
      (computed for every modelled row, where e29988d computed J there) costs more than J; the
      envelope's bound itself is computed only for queries holding an ion of unknown composition
      (a known ion's P_F floor already holds it: its isotope j above the precursor's last has
      P_F(j) ≤ P(precursor ≥ j) ≤ floor × 10⁻⁶; 0 masks of 1.1M differ, `probes/eq_bound.py`, SILAC,
      losses, `<13C>`, both isolations, floors 10⁻⁶, 10⁻⁴ and 0). Each ask in a fresh process, the
      plan read and the peak reset (`x/cost.py`, `x/cost_1b6.py`, the three revisions back to back,
      load 4–7):

      | MS2 ask, 100k plan | Channels | This round: first / cached / peak | e29988d | 1b6a0ed |
      |---|---|---|---|---|
      | 2,000 | 375k | 1.45 s / 30 ms / +48 MiB | 0.88 s, +48 MiB | 0.54 s, +603 MiB |
      | 5,000 | 923k | 2.78 s / 61 ms / +62 MiB | 2.47 s, +63 MiB | 1.28 s, +1,485 MiB |
      | 10,000 | 1.85M | 6.37 s / 143 ms / +72 MiB | 4.96 s, +83 MiB | 2.86 s, +2,989 MiB |
      | 20,000 | 3.72M | 12.4 s / 301 ms / +130 MiB | 9.87 s, +129 MiB | 7.87 s, +6,002 MiB |

      1.6–2.7× 1b6a0ed's time (the PI accepted 2.2–2.9×) and 1.1–1.65× e29988d's, at 12–46× less
      peak than 1b6a0ed. At 400,000 queries: 2,000 asked 1.88 s (+45 MiB), 20,000 13.2 s (+128 MiB).
      MS1 (100k plan): 2,000 queries 155 ms (+2 MiB), 20,000 1.24 s (+23 MiB).

  - **Fails-before, by machine** (`git archive e29988d` with this round's test files and oracle
    overlaid, and `core/warnings.py`, which only defines the class; junit classification,
    `/var/tmp/f13-fix4/fb_base.xml`, and the two items added after it run alone): 86 of 218 items fail. Of the 64 new items, 56 fail (12 of them only on a name the round adds: `with_bounds` ×8, `label_enrichment`, `EXPERIMENTAL_KEY`, `labelled` and `own_positions` given a dict; the fifth review's N-1); the 8
    that pass are pins: the MS1 lighter forms at floor 0 for SILAC K8, R10, TMT6plex, TMTpro ×2 and
    ×3 and for Se + K8 at the floor (every way kept at floor 0, as before; F1 is held by the ¹⁸O(2)
    cases and the floor by the floored ones), the pair budget's equality (N1), and precursor-major
    workers seeing a custom modification (the duplicate review's E1: a gap in tests, the code was
    right). Of the 31 edited items elsewhere, 23 fail; the 8 that pass are pins (Dimethyl-d4 and Se
    MS2 cases the round does not move, the S3 test now giving ³⁴S its mass, and the points-mode
    brute-force counts). 7 unedited items fail with the changed oracle (`test_s6_s4_…` for SILAC
    K8 / R10, ¹⁸O(2), ¹⁵N and ¹³C¹⁵N at the floor, and review 2's l8[−4]): labelled cases the
    purity floor moves.

  - **Mutants** (`/var/tmp/f13-fix4/mut/mutate.py`, 34 on this round's lines, each against eight
    test files with `-x`): 33 killed, among them the reviewers' gaps (the precursor-major verify,
    the Se + label sum, the chunked gather) and an unknown ion's bound (`bound_never`). Two survived
    the first pass and were killed once the round's last two tests were added (the envelope's
    bound for an ion of unknown composition; E1's bytes a channel at 1.8M asked, now < 13 B). One
    survives and is equivalent: J in place of P_F where the bound is computed (only queries holding
    an unknown ion now), since at the internal tail of 10⁻¹² the two differ by at most 10⁻¹² of the
    total.

  - **What PR A needs on merge-up (in addition to the above):** `OwnIons(..., form_ratio,
    natural_offset, natural_share)`; `ShadowSettings.enrichment`, `.label_enrichment`,
    `.enrichment_of`, and `describe()` with both; `QueryPlan.with_bounds`, `.labelled`,
    `.experimental_paths`; `verified` keyed by chemistry; `fragment_abundance` a frozen dict
    (`dict(...)` to edit); `_own_tables(..., joint=)`; `constellation.core.warnings.
    ExperimentalWarning` and `x.massspec.sweep.experimental` in sweep metadata (a ladder output
    of a labelled plan should carry it too); `register_custom` refuses heavy atoms its mass does not
    carry; its ladder `feature_version` bumps again (labelled ions' own counts move, and the
    enrichment must be named with the floor).

**The fifth Claude review of §1.3 (2026-12-26)** (`f13e-boundaries.md`: M-1, M-2, L-1 … L-8;
`f13e-science-exec.md`: F-1, F-2, Q, N-1), with the session lead's decisions for the PI to confirm.
Each fix has a test in `tests/test_massspec_fragment_envelope_claude_review5.py`; the science
reviewer's oracle is vendored as `tests/_own_isotope_oracle_f13e.py` (numpy and math only, its
`summed` rule added) and is the reference for MS1 (16 peptides, offsets down to −6, floors 10⁻⁶, 0
and 10⁻⁴) and MS2 (b and y of nine peptides, four fragment isotopes, both isolations, floors 10⁻⁶
and 0); `tests/_own_isotope_oracle.py` takes the summed rule too.

  48. **Where a plan looks is its own (M-1, L-2).** `rt_lo`, `rt_hi`, `assigned_scan`,
      `ms1_rt_lo` and `ms1_rt_hi` are copied and sealed before they are checked, in the
      constructor and in `with_bounds` alike (`_own_where`, then `_check_where`): plans made in a
      loop from one buffer held the last window, a scan of 2⁴⁰ written after the check was read
      back as 0, and an `rt_hi` set below its `rt_lo` after the call was written and could not be
      read. Each is one real number a query of the plan's targets (one value for two queries was
      verified, `n_queries` 1; complex, str and bool times are refused), and a list scan becomes an
      int64 array.
  49. **A labelled isotope below M0 is floored on its sum (F-1, F-2; for the PI to confirm).** An
      isotope j < 0 of a labelled ion is its lighter forms' components there (every way of lacking
      s neutrons convolved with natural bin j + s), beside any natural bin it has (selenium's). It
      is near where the components within the position's tolerance, with that bin where it is
      within tolerance, sum to the floor, and placed-own where the plan places it and all of them
      sum to the floor: as a natural isotope is floored on its bin, which sums every fine-structure
      isotopologue at its nominal mass. Before, the floor was per way and bound only `near`: a
      placed M−4 of K8 2+ was its own at 7.3·10⁻⁷ of the apex (48 of 144 MS1 channels at offsets
      −6..2 disagreed with the oracle), and R10 2+ and TMT6plex ×2 2+, whose M−4 both sum to
      2.2·10⁻⁶, got opposite verdicts by how their atoms split between ¹³C and ¹⁵N (largest ways
      9.4·10⁻⁷ and 1.17·10⁻⁶). The ways are kept down to `FORM_TAIL` (10⁻⁹) of the floor, cut only
      once a way is whole (a later atom's factor C(n, m)·((1 − p)/p)^m can exceed 1, the review's
      note on pruning partial ways), so a way below the floor still counts in its isotope's sum.
      At floor 0 nothing changes. Exposure moves for R10 2+ (decision 35's table).
      **Restriction (S-1 of the sixth Claude review; for the PI, decision 68):** only isotopes
      below M0 sum their lighter forms' components. At j ≥ 0 only the natural bin counts, so a
      lighter form's component there (the ion's own isotopologue: the form lacking s neutrons at
      its own M+(j+s)) is never judged, and where it alone lies within a position's tolerance
      above the floor that position is called chance. It binds only for channels at isotope −3
      or below: 11 of 144 MS1 channels at offsets −6..2 (6 of 80 at −4..0) at floor 10⁻⁶, 3 of 144
      at 10⁻⁴; K8 2+ (channel −3, shift +8, j = +5) 5.0·10⁻⁶ of the apex, R10 2+ (−4, +10, j = +6)
      2.1·10⁻⁶, Dimethyl-d4 ×2 2+ (−4, +8, j = +4) 1.0·10⁻⁴. Not new (93a741d's per-way rule did
      the same) and left as it is.
  50. **Labelled is the resolved chemistry (M-2; the session lead's decision).**
      `QueryPlan.labelled` is true where a sequence's precursor holds fixed heavy atoms once
      `precursor_compositions` resolves it (each distinct bracketed sequence once, 4,096 at a
      time), or, where its composition is not known, where it names a modification with heavy atoms
      or a global label (`[Label:13C(6)15N(2)]-PEPTIDEK`: the label is in its m/z, its atoms are not
      the first residue's, and no path models it). Only candidates are resolved: a sequence with
      `<`, or a bracket any `|`-separated part of which names a modification with heavy atoms or
      nothing the vocabulary knows (light modifications, INFO tags and masses are not); a few
      first, then more, since the grammar parses a label's name at about 25 ms a sequence (100,000
      SILAC peptides took 116 s resolved whole; now 0.33 s, and 0.03 s for 100,000 unlabelled).
      `[Label:13C(6)15N(2)|INFO:x]` and
      `…|Obs:+8.0142]` took the label path with no warning and no mark: names had been matched by a
      regular expression. **ProForma (core):** `[INFO:x|Oxidation]` was read as the INFO tag alone
      (464.73474 for `PEPTIDEK[INFO:x|Label:…]`, the label dropped); a modification's primary
      entry is now its first that is not an INFO tag (`core.sequence.proforma._ModInternal`), as
      ProForma 2.0 reads `|`-separated tags as one modification. Because a sequence so spelled now
      names other chemistry, `CHEMISTRY_REVISION` is 3 and a plan written under 2 is refused, to be
      compiled again.
  51. **`sweep_precursor_major` warns and marks as `sweep` does (L-1).** One helper,
      `queries.begin_experimental(plan, shadows)`, gives the warning once for the run, sets
      `_EXPERIMENTAL_WARNED` (so the units' taken plans and the workers do not warn again) and returns
      the paths every output names under `x.massspec.sweep.experimental`; both functions call it
      (called directly, precursor-major warned 0, 4 or 0 times by shadows and workers and marked
      nothing). A plan's `_warned` is not pickled: a plan loaded in a later process warns there.
  52. **A share source's values are finite or refused at compile (L-3).** Any source giving ±inf
      (or a value that is inf in float32, 1e308) or a negative abundance is refused when it is
      compiled, as the read refuses it (it ran with one worker and failed with two).
  53. **Loss channels are held to `neutral_losses` (L-4).** A fragment channel of a loss that the
      plan's settings do not make (with a library source, the library's own model losses too) is
      refused where the plan is made, read or verified; scope: the sources whose channels the
      compile makes (`unmodelled`, `uniform`, `library`), since another may add losses its
      description does not list.
  54. **`label_enrichment` names real heavy isotopes (L-5).** Each key is read as an isotope label,
      its element resolved case-sensitively, and must be a heavier-than-lightest isotope of it
      (`13c`, `12C` and `99C` are refused; `D` is `2H`, and a key given twice under any spelling is
      refused). An enrichment is in [`MIN_ENRICHMENT`, 1] (0.01: 5·10⁻³²⁴ overflowed the odds and
      dropped every lighter form), and the odds are `log1p(−q) − log(q)`.
  55. **Heavy atoms are checked wherever a modification is made (L-6).** `Modification.__post_init__`
      checks them (so `ModVocab.add`, `register_custom` and the packaged vocabulary alike): a
      mapping of real isotopes, not the monoisotopic one, each count a whole number other than 0 (a
      bool, 6.7 or "6" refused), each named once, and the mass carrying their excess; a
      `mass_override` must be finite. **Deviation from the directive (negative counts):** a negative
      count is kept where the modification's composition removes at least as many atoms of its
      element, because the packaged UNIMOD:1419 (loss of ammonia, ¹⁵N) is `{"15N": -1}` with `N-1`;
      a negative count with nothing removed (−6 ¹³C on an empty composition, which put a peptide 8 Da
      light with no label path to say so) is refused. All 132 packaged labels pass.
  56. **The chemistry key is kept while the registries stand (L-7).** `QueryPlan._chemistry_key`
      caches its key beside a cheap state (`_registry_state`: the revision, the data digest, a count
      of registrations in each of `modifications` and `neutral_losses`, and the registries' tables
      by identity and size), so a registration, an alias re-bound, a table swapped and a data change
      each recompute it. At 200,000 MS1 queries with one unused custom modification registered:
      `verified` 0.0 ms a call and `take(10)` 1.6 ms (173 and 201 ms at 93a741d; 0.9 ms with no
      registration).
  57. **The six-field `OwnIons` is migrated (L-8).** Given without natural tables, an ion with
      lighter forms is convolved with its M0 alone (offset 0, share 1), so each form is judged at
      M0 − mass/z as at e29988d (it silently had none); `natural_share` without `natural_offset` is
      refused.
  58. **Q is left unmodelled** (decision 45 records where it binds), and **N-1** is corrected in the
      fourth round's fails-before line.

  - **Fails-before, by machine** (`git archive 93a741d` with this round's test files and both
    oracles overlaid; `core/warnings.py` is unchanged; junit `/var/tmp/f13-fix5/fb_base.xml`):
    of the 84 new items, 70 fail. 7 of the 70 fail only on a name the round adds
    (`_resolves_labels` ×6, `MIN_ENRICHMENT`). The 14 that pass are pins: the oracle at floor 0
    (MS1 three offset sets, MS2 both isolations), R10 and TMT6plex both chance at 3·10⁻⁶, the
    layout and worker parity of the shadows under both isolations, the unpiped N-terminal label
    (found by name before), `assigned_scan=[None, None]` and a library source's inf (refused
    before), ³⁴S at the ³²S mass through `register_custom` (S-E), and UNIMOD:1419 kept. Of the four
    edited items elsewhere, 3 fail (review 4's exposure record, now 1 for R10; review 1's
    M2[−4], whose M−4 is now chance; and its M2[−8] through the oracle); the fourth
    (`test_m11_…`, sealed arrays) passes, its edit only to stop writing a sealed array. 9 unedited
    items fail with the changed oracles (labelled cases the summed floor moves: review 4's R10,
    per-label enrichment and TMTpro MS2; review 3's R10 and ¹³C¹⁵N MS2; review 2's L-8 at −4 and
    −8).

  - **Mutants** (`/var/tmp/f13-fix5/mut/mutate.py`, 22 on this round's lines, each against
    review 5 and review 4 with `-x`): all 22 killed, `placed_nofloor` among them (the science
    reviewer's survivor: a placed lighter form not held to the floor), with a per-way maximum in
    place of the sum, the ways pruned at the floor, the natural bin left out of the sum, the
    where-fields unsealed or uncopied, the shape check, the INFO primary, the unknown-composition
    label, the candidate filter, precursor-major's mark, a pickled `_warned`, the inf, loss,
    duplicate-isotope and least-enrichment checks, the heavy-atom check in `Modification`, its
    negative-count and NaN-mass rules, the chemistry key uncached or never invalidated, and the
    six-field `OwnIons` migration.

  - **Cost** (`/var/tmp/f13-fix5/probes/cost.py`, the science reviewer's; MS2 asks of a 100k plan,
    each in a fresh process, back to back, load 2–3; the plan compiled anew under each revision,
    since `CHEMISTRY_REVISION` 3 refuses the old file): unlabelled, 2,000 asked 0.95 s against
    0.87 s at 93a741d (+50 / +49 MiB), 20,000 8.56 s against 8.13 s (+110 / +111 MiB). The same
    peptides with K8 / R10 labels: 2,000 asked 83.7 s against 86.7 s (+273 / +247 MiB), 20,000
    849 s against 836 s (+327 / +276 MiB). **Outside this round, for the PI:** a labelled ask costs
    about 42 ms a query at both revisions, and the compile of that plan took about 15 minutes.
    **Corrected by the sixth Claude review (E-1, E-2; decisions 66, 67):** this said the ask's
    cost was almost all ProForma's grammar. It was not: 78 % of a 2,000-query ask (78.7 of
    101.6 s) was the lighter forms' natural tables, computed to the ion's whole natural reach
    (some 464 bins, at a cost quadratic in it), and 19.1 s the grammar; on a SILAC search space,
    spelled `[UNIMOD:259]` and never parsed by the grammar, the ask was 76.9 ms a query all the
    same. The grammar is the compile's cost (96 %, about 10 ms a target). A per-plan cache would
    gain nothing in the compile, which parses each distinct sequence once. Before the candidate
    filter of decision 50 the label test alone added 38 s to a labelled plan's first ask.

  - **Parity:** the MS2 shadows of K8, R10, TMT6plex ×2 and Se + K8 (four fragment isotopes) are
    identical scan-major and precursor-major with 1 and 2 workers under both isolations (in the
    review 5 file); the boundary reviewer's probes rerun on this tree (warnings: 1 and marked on
    every route, layout and worker count).

  - **Versions:** `SWEEP_SCHEMA_VERSION` stays 14 (no output schema changes; the own counts move on
    an unpushed branch, decision 46). `CHEMISTRY_REVISION` 2 → 3 (decision 50).

  - **What PR A needs on merge-up (in addition to the above):** its ladder `feature_version` bumps
    again (labelled ions' own counts move with the summed floor, and `FORM_TAIL` joins the rule);
    `queries.begin_experimental` for any entry point that sweeps (a ladder output of a labelled
    plan should carry the mark); `shadows._lighter_shares` (it replaces `_lighter_near`);
    `OwnIons` without natural tables is migrated, not refused. **Core files this round touches**
    (the §2 branch touches core files too; merge with care): `core/chem/modifications.py`
    (`_checked_heavy_atoms` in `Modification.__post_init__`, `REGISTRATIONS`),
    `core/sequence/proforma.py` (the primary entry), and `massspec/peptide/neutral_losses.py`
    (`REGISTRATIONS`). `core/warnings.py` is unchanged and byte-identical to the §2 branch's.

**The sixth Claude review of §1.3 (2026-12-27)** (`f13f-boundaries.md`: M-1, M-2, L-1 … L-5;
`f13f-science-exec.md`: E-1, E-2, E-3, S-1, T-1), with the session lead's decisions for the PI to
confirm. Each fix has a test in `tests/test_massspec_fragment_envelope_claude_review6.py`. The
science reviewer found the fifth round's science right: its independent summed rule agreed with
production on 1,360 MS1 and 6,432 MS2 channels, and the vendored oracle had not drifted.

  59. **A registered modification cannot change unseen (M-1).** `Modification.heavy_atoms` is a
      read-only mapping (`modifications.HeavyAtoms`, a `dict` that refuses every write, pickled
      and copied as itself; with none as with some), so `mod.heavy_atoms["13C"] = 2` is refused,
      where it changed a registered label in place past decision 55's mass check. A composition's
      counts are a torch tensor, which cannot be frozen, so the chemistry key's cheap state
      (`_registry_state`) now also holds what every registration beyond the packaged data is, with
      what each of its names resolves to (`_custom_chemistry()` of them all: the custom entries'
      formulas, masses, heavy atoms, aliases and their resolution). A composition edited in place
      (C2H2O to C3H2O), an alias written into `_by_alias` or an entry replaced in `_by_id` no
      longer leaves a plan verified: one was written and read back verified 6 Th off (485.74
      against 491.74). `write` stamps the key it verified under (revision and data digest), not a
      digest computed again. Cost: `verified` 0.33 ms a call at 200,000 MS1 queries with one
      custom modification registered, and `take(10)` 4.0 ms (0.00 and 2.9 ms at a1cb7b0; 90 ms
      before decision 56): the state now walks the vocabulary for its custom entries. An in-place
      edit of a *packaged* entry's composition is still unseen, by the uncached digest as by the
      key (it digests the package's files): the same reach as before. **Narrowed by the seventh
      review (decisions 69–72), to what is guaranteed:** *seen* are a custom registration's
      chemistry however it was changed (its composition in place, its names re-pointed or its
      entry replaced, by any route) and every registration; *refused* are writes through a
      vocabulary's or loss registry's tables (`RegistryTable`) and through `heavy_atoms`, an
      unpickled modification included; *not seen* are `dict` methods called on a packaged name or
      entry (`dict.__setitem__(UNIMOD._by_alias, …)`), `object.__setattr__` on a frozen field, and
      an in-place tensor edit of a packaged composition. Each of those goes around Python's own
      guards, and none is how the package is used. **Narrowed again by the eighth review
      (decisions 80–81; the PI: the guards stop where they are).** *Seen*, by content: a custom
      modification's composition (through torch, `numpy()`, `.data` or its counts replaced), name,
      aliases, `mass_override`, heavy atoms and specificities, and a custom loss's composition and
      triggers, its fields set again by `__setstate__` included; and every registration. *Not
      guarded* (listed, not chased; each goes around the registry or Python's guards, and none is
      how the package is used): `dict` methods called on a packaged table, name or entry; a table
      replaced by assignment (`UNIMOD._by_alias = {...}`, which `ModVocab.__setattr__` wraps and
      takes: R-2) or refilled by `RegistryTable.__init__` (G2); a packaged composition's counts
      replaced or edited, or `Composition.__init__` called again on it (G2); `__setstate__` on a
      live *packaged* modification (G2); `object.__setattr__` on a frozen field; an entry
      registered under a packaged id after the table was swapped, which counts as packaged and is
      neither digested nor sent to workers (G3); the sweep's own frozen fragment-abundance
      description refilled by `__init__` (G7). A custom loss's changed triggers, once listed here,
      are judged since decision 88. Also not guarded (Codex's review of §1.3, H1; decision 122): a
      target's Arrow string data rewritten in place after compile, through a caller's `bytearray`
      behind the buffer (`WWWWWWWK` made `GGGGGGGK` under a verified plan, its conditional shares
      reaching 2.03). An Arrow buffer is immutable by contract; rewriting one is a bypass.
  60. **A labile label is a label (M-2).** The prefilter and the candidate scan read braces too:
      `{Label:13C(6)15N(2)}PEPTIDEK`, `{TMT6plex}PEPTIDEK` and `{Dimethyl:2H(4)}PEPTIDEK` took the
      label envelopes at MS1 with no warning and no mark, and now warn once and are marked.
  61. **What cannot name heavy atoms is not a candidate (L-1, E-3).** A part of a bracket or braces
      is not a candidate when it is a known light modification, an INFO tag, a mass (CV-tagged
      too: `U:+15.995`), a glycan, a formula with no isotope (one with an isotope stays a
      candidate; the example given here before, `Formula:[13C2]H4`, is refused by the grammar,
      decision 79), or an accession the vocabulary does not hold (`MOD:00719`, `RESID:…`:
      the compile resolves accessions through it alone, so such a sequence cannot be labelled
      here). A name after a CV name prefix (`U:`, `M:`, `R:`, `X:`, `G:`, any case) is looked up as
      the name itself, as the compile does (`_modref_lookup_key`), and a group label and its score
      (`#g1`) are set aside. An unknown name stays a candidate, for the resolution to decide.
      `labelled` on 100,000 unlabelled sequences now takes 0.15–0.17 s in every spelling (plain,
      `[U:Oxidation]`, `[M:Oxidation]`, `[MOD:00719]`, `[Formula:HPO3]`, `[Glycan:Hex]`), against
      15.9 s for 2,000 `[U:…]` or `[M:…]` at a1cb7b0 (8 ms a sequence through the grammar), 17 s
      for 2,000 formulas, and a raised error for a glycan or a PSI-MOD accession
      (`NotImplementedError`, `KeyError` from `precursor_compositions`). Decision 50's "0.03 s for
      100,000 unlabelled" measured fewer distinct sequences; with 100,000 distinct ones plain
      spelling takes 0.15 s at both revisions.
  62. **A tiny floor (L-2).** The tail is `log(floor) + log(FORM_TAIL)`, not
      `log(floor · FORM_TAIL)`, which raised "math domain error" for a floor below about
      4.9·10⁻³¹⁵.
  63. **One definition of a heavy isotope (L-3; the session lead's decision).**
      `Element.is_heavy_isotope`: an isotope the element has, heavier than its monoisotopic (most
      abundant) one, so a label of it carries a positive excess over the element's monoisotopic
      mass. `Modification` and `ShadowSettings.label_enrichment` both hold to it: the former
      refused only the monoisotopic isotope (⁷⁴Se, ⁷⁶Se and ⁵⁴Fe labels were taken, with negative
      excess), the latter only the lightest (⁸⁰Se and ⁵⁶Fe enrichments were taken that no label
      can carry). For H, C, N, O and S the lightest isotope is the monoisotopic one, so no real
      label moves; all 132 packaged labels pass. **For the PI:** a label of a heavier isotope of
      such an element (⁸²Se, ⁵⁷Fe) has lighter forms modelled as the element's lightest isotope
      (`lighter_steps`), not its natural mixture: exotic, and outside this round.
  64. **A vocabulary's counts are judged as given (L-4).** `ModVocab._from_doc` passes heavy-atom
      counts through, so `Modification` refuses 6.7, "6", 6.0 and `true`, where `int()` had made
      each 6.
  65. **A group label on any entry of a bracket (L-5; core).** `_ModInternal.first_label` is the
      primary entry's label, else the first label any entry carries:
      `PEPTIDES[INFO:x#g1|Phospho]K[#g1]` had become a definite phospho on S (its `#g1` dropped,
      `K[#g1]` dangling) once decision 50 made the INFO tag not primary, and
      `[Phospho|INFO:x#g1]` lost `#g1` at every revision. Ids do not move
      (`canonical_peptide_key` refuses group labels); a fragment's placement can, so
      `CHEMISTRY_REVISION` is 4 (with decision 63's refusals) and a plan written under 3 is
      refused, to be compiled again. At MS2 `PEPTIDES[INFO:x#g1|Phospho]K` is now refused as an
      ambiguity group, where under revision 3 it compiled with a definite phospho (tested in the
      seventh review, decision 78).
  66. **A lighter form's natural tables stop at its label (E-1).** A way lacks at most the ion's
      `labelled` neutrons, so a component below M0 comes from natural bin t ≤ `labelled` − 1; the
      tables were computed to the ion's whole natural reach past the deepest shift (`deepest − 1`,
      some 464 bins a tryptic ion, at a cost quadratic in it). Bit-identical: own positions of 12
      labelled and selenium ions (K8, R10, TMT6plex, TMTpro ×3 on a 41-mer, ¹⁸O(2), dimethyl-d4,
      SeMet + K8, `<13C>`, `<15N>`), MS1 at offsets −6..2 and −1..2, floors 10⁻⁶, 0, 10⁻⁴ and
      10⁻¹², enrichment 0.99, 0.9, 0.5 and 0.02, and MS2 at four and eight fragment isotopes,
      both isolations, floors 10⁻⁶ and 0, with and without ¹³C 99.9 % / ¹⁵N 2 %: 48 arrays,
      61,248 channels, against a1cb7b0 (`/var/tmp/f13-fix6/vcap_cmp6.py`). The bound is the
      derivation's, not a measured one: one bin fewer (`labelled` − 2) gave the same bits on 76
      arrays (63,432 channels, enrichments down to 0.01 and floors to 10⁻³⁰), since the one
      component it drops (every labelled neutron lacking, at natural bin `labelled` − 1) lies at
      M−1 beside larger ones. **Corrected by the seventh review (decision 77):** the cap is the
      exact bound, not one bin wide. `labelled` − 2 changes bits: a single ¹⁸O's M−1 is its own
      only through that component, and a fragment of `W[UNIMOD:995]CFCTSR` lost an own bit alone
      (111 → 110) yet kept it beside a K8, whose row widened the tables for both (in 11 of the
      reviewer's 150 cases an ion's bits depended on what else its plan held). Neither had been
      asked here.
  67. **ProForma reads a name with element counts without the grammar (E-2; core).** The simple
      form takes `Name:` followed by element counts (`Label:13C(6)15N(2)`, `Dimethyl:2H(4)`,
      `Delta:S(-1)Se(1)`), which the grammar reads as one name, as written; a prefix the grammar
      reserves (`U`, `M`, `R`, `X`, `G`, `Obs`, `UNIMOD`, `MOD`, `RESID`, `XLMOD`, `GNO`,
      `Formula`, `Glycan`, `INFO`, any case) goes to the grammar as before. The fast path gives
      exactly the grammar's result or defers to it on 430 strings (the review's 404 plus braces,
      group labels, INFO tags, each reserved prefix, signed and zero-padded counts, lower-case
      residues, charges and stacked modifications). Compiling 3,000 SILAC targets spelled
      `Label:` takes 0.9 s, against 24.5 s at a1cb7b0 (0.7 s plain at both).
  68. **S-1 is left as it is (for the PI).** Lighter-form components above M0 are not judged; the
      restriction and its sizes are recorded under decision 49.

  - **Fails-before, by machine** (`git archive a1cb7b0` with this round's test file overlaid;
    `core/warnings.py` unchanged; junit `/var/tmp/f13-fix6/fb_base.xml`): of 53 items, 30 fail,
    one of them only on the name the round adds (`Element.is_heavy_isotope`). The 23 that pass are
    the other sides and the pins: light labile modifications not labelled (×3), what can name heavy atoms staying a
    candidate (×6) and CV-prefixed labels labelled (×2), ¹²C and ³²S enrichments refused (both
    before), the primary entry's label first, the four low-enrichment oracle cases (decision 66's
    bound holds at a1cb7b0 too, uncapped), and the T-1 pins below.
  - **T-1 pins:** `FORM_TAIL` is 10⁻⁹ and a K8 way at 6.3·10⁻¹⁰ of the labelled form (below 10⁻³ of
    a 10⁻⁶ floor) is kept; a way is cut only once whole (K8 at ¹³C 99.9 % and ¹⁵N 2 %: all six ¹³C
    lacking is 10⁻¹⁸, both ¹⁵N then raise it to 2.4·10⁻¹⁵, above the 10⁻¹⁵ tail, and it is kept);
    a migrated six-field `OwnIons` holds its form at its whole share under a floor of 0.6; and the
    MS2 shadow parity runs fanned out (small shards, units, batches and blocks: several parts on
    every route with two workers), identical scan-major and precursor-major with 1 and 2 workers
    under both isolations. The review's three survivors (`FORM_TAIL` at 10⁻³, partial pruning, the
    L-8 share at 0.5) are killed by these.
  - **Mutants** (`/var/tmp/f13-fix6/mut/mutate.py`, 28 on this round's lines, each against the
    review 6 file, the E-1 ones against review 5 too): 27 killed. The survivor is decision 66's
    `labelled` − 2, equivalent on everything run (above).
  - **Cost** (fresh processes, back to back; `/var/tmp/f13-fix6/timing/`): the 3,000-target SILAC
    compile 24.5 → 0.9 s; an MS2 own-positions ask of 2,000 of those queries read from disk 78.8 →
    2.4 s (39.4 → 1.2 ms a query; unlabelled 0.9 and 1.1 s); the science reviewer's SILAC search
    space (300 proteins, 116,838 queries, ask of 500) 34.9 → 0.7 s (69.8 → 1.4 ms a query).
  - **Outside this round, for the PI:** a SILAC search-space build is 12× slower than a plain one
    (33 s against 2.8 s for 300 proteins; by extrapolation about 25 minutes for 20,000 proteins):
    `Composition.atoms` (a Python loop over a tensor, 86,550 calls) reached through
    `Modification.is_isotopic_substitution` in `_plan_modforms.layer_of`, whose `layer_cache`
    lives for one call. On main, unrelated to this branch; caching `is_isotopic_substitution` per
    modification would remove it. And `_resolves_labels` raises where one candidate's composition
    cannot be resolved (`precursor_compositions` takes a batch); no compiled plan holds one.
  - **Versions:** `CHEMISTRY_REVISION` 3 → 4 (decision 65). `SWEEP_SCHEMA_VERSION` unchanged.
  - **What PR A needs on merge-up (in addition to the above):** nothing new in its interfaces;
    its plans compiled under revision 3 are refused, to be compiled again. **Core files this
    round touches:** `core/chem/elements.py` (`Element.is_heavy_isotope`),
    `core/chem/modifications.py` (`HeavyAtoms`, the predicate, `_from_doc`) and
    `core/sequence/proforma.py` (the fast path, `first_label`). `core/warnings.py` is unchanged.

**The seventh Claude review of §1.3 (2026-12-27)** (at 8042aa1: the boundaries reviewer's X-1,
F1–F6 and N-1, N-2; the science reviewer's T-1 and T-2), with the session lead's decisions for the
PI to confirm. Each fix has a test in `tests/test_massspec_fragment_envelope_claude_review7.py`.
The science reviewer found the science of the sixth round right; its findings were tests that did
not hold what the round said.

  69. **The chemistry check costs a few lookups a registration (X-1).** Decision 59's state
      serialised every custom registration (its formula from its counts, its placements and names,
      as JSON) on every `verified` and every `take`: 0.35 ms a registration, 9.2 s of a 27.7 s
      precursor-major sweep with 50 registered. The state now holds stamps
      (`queries._custom_stamps`): each custom entry by identity, its composition and that
      composition's counts by identity and torch's version (which an in-place edit bumps), and what
      each of its names resolves to; the custom ids are found once per registration count
      (`_custom_ids`), and each entry's document is computed once and kept while its stamp holds
      (`_CUSTOM_DOCS`). The stamps were said to see everything the serialisation saw; they did not
      (the eighth review, G1 / R-1: an edit through `numpy()` or `.data` bumps no torch version,
      `__setstate__` keeps an entry's identity, and a loss's triggers were not stamped), and since
      decision 80 they are the entries' content. Twenty takes of a plan naming five of 50
      registrations serialise none of them again. Cost (200,000 MS1 queries, median of 20,
      `/var/tmp/f13-fix7/take_cost.py`), 8042aa1 → this round:

      | custom registrations | `verified` | `take(10)` |
      |---|---|---|
      | 0 | 0.08 → 0.00 ms | 4.65 → 3.26 ms |
      | 1 | 0.47 → 0.00 ms | 5.04 → 3.25 ms |
      | 50 | 12.57 → 0.20 ms | 30.14 → 3.52 ms |
      | 200 | 48.48 → 0.39 ms | 106.88 → 5.77 ms |

      **A departure from the brief:** a taken unit computes its own key rather than receiving its
      parent's. The key digests only the custom registrations a plan's sequences name
      (`chemistry_data_digest`), so a child's can differ from its parent's, and a unit pickled to a
      worker would then read as unverified. With the stamps its own key costs the lookups above.
  70. **A registry's tables are written by its `add` alone (F1).** The key digests custom
      registrations only, so `UNIMOD._by_alias["Oxidation"] = "UNIMOD:21"` (or a packaged entry
      replaced in `_by_id`) left a plan of `PEPTIDEM[Oxidation]K` verified, written and read back
      32 Th off. A vocabulary's `_by_id`, `_by_alias` and `_by_folded` and the loss registry's
      `_by_id` are `RegistryTable`s (`core.chem.modifications`), a `dict` whose eight write methods
      refuse; `add` writes through `dict`'s own, and a table assigned to the attribute is wrapped.
      A vocabulary and its tables pickle as themselves.
  71. **`heavy_atoms` is a read-only mapping, not a `dict` (F2, N-2).** `HeavyAtoms` subclassed
      `dict`, so `__init__` and `dict`'s own methods still wrote it:
      `k8.heavy_atoms.__init__({"13C": 2, "15N": 2})` changed the packaged SILAC lysine (M0 0.6183
      against the plan's 0.6455) and the plan still verified. It is now a `Mapping` over a
      `MappingProxyType`, sealed after construction, with every write route (eleven tested)
      refused; it equals a `dict` of the same items, and copies and pickles as itself.
  72. **An unpickled modification is checked (F3).** The dataclass's `__setstate__` set its fields
      without `__post_init__`, so a pickle holding a plain `dict` (from before `HeavyAtoms`, or made
      by hand) came back mutable and unchecked. `Modification.__setstate__` sets the fields and runs
      `__post_init__`: the mass check, and `heavy_atoms` made read-only.
  73. **The fast path reads at most two modifications on a terminus (F4; core).** The grammar takes
      at most two (`nterm: mod_or_label mod_or_label? "-"`, `cterm` alike); the fast path took any
      number, and 42 of 236 fast reads on the boundaries review's corpus were strings the grammar
      refuses (three `[Label:13C(6)]`, which decision 67 began to read). `_SIMPLE` reads `{1,2}`;
      a third defers to the grammar, which refuses it. Every string of the corpus (and 48 terminal
      shapes besides) is read as the grammar reads it.
  74. **A heavy-atom count fits an int32 (F5; core).** A ¹³C count of 2³² + 6 was taken (its
      precursor at m/z 2.15·10⁹) and counted as 6 in `heavy_atom_compositions`' int32; 2³¹ became
      −2³¹, and 2⁶³ raised `OverflowError`. `Modification` refuses a count beyond 2³¹ − 1
      (`MAX_HEAVY_ATOM_COUNT`) either way, so `register_custom` and a vocabulary file do too.
  75. **A mass number is a whole number (F6; core).** `Element.is_heavy_isotope` took `int()` of
      what it was given, so 13.9 and `"13"` were a heavy ¹³C, `True` mass number 1, and NaN raised.
      It now judges a whole number of any numeric type (13, 13.0, `numpy.int64(13)`) and calls
      anything else not heavy.
  76. **A global label is held to decision 63's definition (N-1).** `<74Se>`, `<54Fe>` and `<6Li>`
      were taken, their unlabelled atoms heavier than the label, which no lighter form models.
      `compile_queries` refuses a global label lighter than its element's monoisotopic isotope, as
      a modification's heavy atoms are refused. The monoisotopic isotope itself (`<12C>`, `<32S>`)
      is a depleted label: taken, and it now warns `ExperimentalWarning` on the label path as any
      label does, where the warning had come only from lighter forms, which a depleted label has
      none of (`QueryPlan._global_labelled`). **Superseded by decision 82:** a depleted label is
      refused too, in core, as is a lighter one at every entry point (this refused it in
      `compile_queries` alone).
  77. **The lighter-form cap is the exact bound (T-1).** Decision 66 called `labelled − 1` one bin
      wider than needed, since the mutant `labelled − 2` survived; no test asked M−1 of an ion
      alone. It is exact: `PEPTIDEK-[UNIMOD:258]` 2+ at isotopes 0..3 asks a single ¹⁸O's M−1 (its
      one component at natural bin 1), and a fragment of `W[UNIMOD:995]CFCTSR` keeps 111 own bits
      alone as beside a K8. Both are now tested, the first against the oracle; decision 66 is
      corrected in place. No production line changes.
  78. **Revision 5, and the revision tested (T-2; versions).** Reverting `CHEMISTRY_REVISION` left
      every test passing. It is 5 (decisions 73 and 76 refuse what revision 4 compiled), it is
      pinned, and a plan stamped 3 or 4 is refused, to be compiled again. Decision 65's MS2 case is
      tested: `PEPTIDES[INFO:x#g1|Phospho]K` is refused at MS2 as an ambiguity group.
  79. **Decision 61's formula example is dropped.** `Formula:[13C2]H4` is refused by the grammar
      (`ProFormaSyntaxError`), so it illustrated nothing; decision 61 and `_label_candidates` say
      only that a formula with an isotope stays a candidate.

  - **Decision 59, narrowed** (amended in place): seen are custom registrations, changed by any
    route; refused are writes through the tables and through `heavy_atoms`; not seen are `dict`
    methods called on a packaged name or entry, `object.__setattr__` on a frozen field, and an
    in-place tensor edit of a packaged composition.
  - **Fails-before, by machine** (`git archive 8042aa1` with this round's test file overlaid;
    `core/warnings.py` unchanged; junit `/var/tmp/f13-fix7/fb.xml`): of 127 items, 101 fail, each
    on its defect. The 26 that pass are pins: the X-1 stamps (×5, which the serialisation also
    caught), the six `heavy_atoms` write routes a `dict` subclass already refused and the mapping
    pin, two terminal modifications read fast (×3), `True` and the whole-number pins (×6), the
    heavy and unlabelled plans of N-1, T-1 (×2), the revision-3 plan and the MS2 group (T-2).
  - **Mutants** (`/var/tmp/f13-fix7/mut/mutate.py`, 21 on this round's lines, each against the
    review 6 and 7 files): 20 killed. `stamps_no_entry_id` first survived (an entry replaced also
    brought a new composition); the case of one sharing its composition kills it. The survivor,
    `heavy_no_bool_check`, is equivalent: `True` is mass number 1, never heavier than an element's
    monoisotopic isotope.
  - **E-1 bit identity:** the reviewer's random corpus recomputed at this round against 8042aa1:
    2,560 arrays, 221,376 channels, none differ.
  - **Versions:** `CHEMISTRY_REVISION` 4 → 5. `SWEEP_SCHEMA_VERSION` unchanged.
  - **Core files this round touches:** `core/chem/modifications.py` (`HeavyAtoms` as a mapping,
    `RegistryTable`, `MAX_HEAVY_ATOM_COUNT`, `Modification.__setstate__`), `core/chem/elements.py`
    (`is_heavy_isotope`) and `core/sequence/proforma.py` (`_SIMPLE`); and
    `massspec/peptide/neutral_losses.py` (its table). `core/warnings.py` is unchanged.
  - **Outside this round, for the PI:** the unseen routes of decision 59 (each goes around Python's
    own guards); a heavier isotope's lighter forms (⁸²Se, ⁵⁷Fe; decision 63); S-1 (decision 68);
    and whether depleted global labels (`<12C>`) should be supported beyond the experimental path
    they take now.

**The eighth Claude review of §1.3 (2026-12-27)** (at 0e93656: the boundaries reviewer's G1–G7,
the science reviewer's R-1, R-2, S-1, S-2 and T-1–T-3), with the session lead's decisions for the
PI to confirm. Each fix has a test in `tests/test_massspec_fragment_envelope_claude_review8.py`.
The PI's direction for this round: fix what ordinary use reaches, and stop chasing deliberate
bypasses of Python's guards (listed as not guarded in decision 59 instead).

  80. **The stamps are the entries' content (G1 / R-1; a regression of decision 69).** Decision 69
      stamped each custom entry by identity and its counts by torch's version counter. An edit
      through `counts.numpy()` or `counts.data` bumps no version, `__setstate__` sets an entry's
      fields again under its identity, and a loss's triggers were not stamped, so a plan stayed
      verified and was written and read back 6 Th off (485.74 against a fresh 491.74; a loss read
      back at 80.05 against 64.05; 26 loss channels against 21), where 8042aa1's serialisation saw
      each. `_custom_stamps` now holds, for a modification, its id, name and aliases, its counts as
      bytes, its `mass_override`, heavy atoms and specificities, and what each of its names
      resolves to; for a loss, its id, its counts as bytes and its three triggers: values compared
      by equality, so an entry put in place at a reused `id()` is told apart by what it holds.
      Each stamped entry, loss as modification, is kept alive while stamped
      (`queries._CUSTOM_NAMES`). Cost (200,000 MS1 queries, median of 20, the science reviewer's
      `l7_cost.py`, alternated in fresh processes), 0e93656 → this round:

      | custom registrations | `verified` | `take(10)` |
      |---|---|---|
      | 0 | 0.00 → 0.00 ms | 2.72 → 3.48 ms |
      | 1 | 0.00 → 0.01 ms | 2.93 → 3.34 ms |
      | 50 | 0.08 → 0.19 ms | 3.53 → 3.74 ms |
      | 200 | 0.37 → 0.81 ms | 5.17 → 5.62 ms |

      (8042aa1: 48.5 ms and 106.9 ms at 200; `take(10)` at 0 and 1 is within the run-to-run noise.)
  81. **No new guards (R-2, G2, G3, G7; the PI).** `ModVocab.__setattr__`, `RegistryTable.__init__`,
      `Composition.__init__` and `counts`, `Modification.__setstate__` on a live entry, a packaged
      id registered after a table swap and the sweep's frozen description are left as they are and
      listed in decision 59 as not guarded, with a custom loss's triggers judged by value on
      `write` (pre-existing).
  82. **A depleted global label is refused, in core (S-1). Interim.** `<12C>`, `<32S>`, `<14N>`,
      `<16O>`, `<1H>`, `<80Se>`, `<56Fe>`: any label not heavier than its element's monoisotopic
      isotope (`Element.is_heavy_isotope`, decision 63). A depleted label was modelled as 100 %
      pure whatever the enrichment (`<12C>PEPTIDEK` M+1 0.043, where 99 % ¹²C gives 0.278 and
      99.9 % gives 0.077, by an oracle of IUPAC abundances), `label_enrichment` refused ¹²C, and the
      marker named lighter forms, which it has none of: its impurity is heavier than it, decision
      76's reason for refusing `<74Se>`. **Refused until the follow-up PR that models a label as
      reweighted natural abundance (after the ladder-evidence stack)**: the PI's rule, a
      multinomial per labelled site whose label isotope's weight is boosted to the enrichment and
      whose remaining 1 − e is shared among the element's other isotopes in proportion to natural
      abundance. It covers enriched, depleted and multi-isotope (Se, Fe) labels alike, gives the
      present results for C, N, H and O, and will replace this refusal and decision 63's lighter
      forms of a heavier isotope. The rule is `core.sequence.proforma.check_global_isotopes`, called
      wherever a global label is applied: `core.sequence.protein._check_peptidoform` (every mass,
      composition and envelope; `labelled_compositions`, `natural_abundance_compositions`,
      `heavy_atom_compositions`, `peptide_mass`, `peptide_envelope`), the fragment ladder's residue
      masses (`massspec.peptide.ions._residue_masses`) and `compile_queries`
      (`_check_global_labels`, the sequence named). Decision 76 had refused a lighter label in
      `compile_queries` alone; the reviewer found `peptide_envelope` took `<74Se>`. A ProForma
      string with such a label still parses: the grammar is syntax, the refusal is chemistry. An
      isotope that does not exist (`<99C>`) is a `ValueError` (it was a `KeyError`).
  83. **One global label an element (S-2 / G4; pre-existing; core).** Each label shifted every atom
      of its element once more: `<13C><13C>PEPTIDEK` at 504.87 (one label: 484.80), `<D><2H>` at
      530.14, `<15N><15N>` at 473.71, `<D><T>` at 641.79 (`PEPTIDEMK`); `<13C><12C>` contradicted
      itself and was read as ¹³C. Two labels naming one element (`D` is ²H and `T` ³H) are refused
      by the same rule, before a label's isotope is judged, so a contradictory pair is named as
      one.
  84. **A peptide's summed heavy-atom count fits its int32 (G5; core).** Decision 74 bounds each
      modification's count; two modifications of 1.2·10⁹ ¹³C each were counted as −1,894,967,296
      by `heavy_atom_compositions`. The int64 sums are refused where they do not fit, wherever
      `core.sequence.protein` casts them to int32 (`_int32_counts`: compositions, labelled, heavy
      and natural atoms). A compile was not affected (its envelope's natural atoms fit).
  85. **One test of a whole number (G6; core).** `getattr(dtype, "kind", "") in "iu"` took any
      object whose dtype has no `kind`: `torch.tensor(5.9)` was counted as 5 and
      `torch.tensor(True)` as 1; `is_heavy_isotope` raised `OverflowError` for 10**400, `TypeError`
      for `np.array([13])` and `ValueError` for `torch.tensor([13, 14])`.
      `core.chem.elements.whole_number` is the one test: a Python, NumPy or 0-d torch integer
      (never a `bool`), and with `floats=True` a finite whole float; anything else `None`, never
      raising. A heavy-atom count must be a whole number by it; `is_heavy_isotope` takes a whole
      mass number by it (13.0 included, as before) and is `False` for anything else.
  86. **Tests that held less than they said (T-1, T-2, T-3).** T-1: the review-6 low-enrichment
      test now holds a single-¹⁸O ion (`PEPTIDEK-[Label:18O(1)]` 2+, added to the vendored oracle's
      table as `{"18O": 1}`), which kills the `labelled − 2` mutant (2 of its 4 cases). T-2: the
      review-7 F5 test gives a mass the atoms carry, so only the bound refuses it. T-3: a custom
      loss is tested (numpy, `.data`, torch, triggers set again, one at the same `id()`, kept
      alive), as are a modification's counts replaced and its fields set again.
  87. **Revision 6 (versions).** What compiles changed (decisions 82 and 83), so plans written under
      5 are refused, to be compiled again. Pinned.
  88. **A plan's loss channels are held to their triggers (the PI, after the eighth review).** Verifying
      a plan by its values (`from_tables`: what `write` and a sweep do with an unverified plan, and
      what a read does under other chemistry data) checked each fragment channel against a ladder of
      every loss at every bond, so a loss's channels were never held to its rules. A plan compiled
      while a custom loss had other triggers was read, written and swept as verified with the
      channels those triggers licensed: written under E and read where the same loss is registered
      with K (a kernel restarted, a worker), 26 channels where a compile now gives 21; K then E, 21
      against 26; K then E and K, 21 against 27; and triggers set again in this process, 26 against
      21 on `write`. `register_custom` refuses an id it holds, so a cell run again cannot change a
      loss; another process registering it otherwise can. Now, where the abundance source says
      which losses it placed by rule (the settings' losses, less a library's model losses, which it
      places at every bond), the check's one ladder is laid out as the compile lays it out: those
      losses by their rules now, the rest at every bond; a source that does not describe its model
      losses keeps every loss at every bond, unjudged. A channel of a rule loss that its rule does
      not license is then an ion the ladder lacks, refused with the loss named. Where every
      licensed ion is made (no `top_fragments`), a query must also hold every licensed ion the
      compile would have kept: within its fragment charge ceiling, not near the precursor, and
      inside the m/z its own fragment channels span (the acquired range is one interval a query,
      holds every channel made, and is not recorded, so an ion outside that span may have been left
      out as not acquired and is not judged; every channel is at or above `min_fragment_mz`, so the
      span covers that rule too). Every channel kept is licensed and passes those tests, so this is
      a count of M0 rows a query (`_verify_loss_completeness`), not a second join. A plan this code
      compiles passes it: what it refuses is a plan whose channels are not what the rules give, so
      no revision is needed (`CHEMISTRY_REVISION` stays 6). The loss of each channel is now looked
      up by value set, not a Python loop over its rows, which pays for the check: on 200,000
      random tryptic precursors at MS2 (`/var/tmp/f13-losstrig-scratch/cost.py`, one run each, base
      then this code), verifying by values took 28.9 → 23.6 s with no losses (10.4M channels) and
      72.4 → 57.9 s with H2O and NH3 (26.2M), and `write` of the unverified plan 34.2 → 28.9 s and
      83.9 → 74.5 s. Tests: 23 in the review-8 file (`d88`), 11 of which fail on 67077c0 (five
      trigger pairs read in another process, the same with fragment isotopes ×2, triggers set again on `write` and in both
      layouts' sweeps, and a licensed channel removed); the 12 that pass are pins (the same
      triggers ×4, ions left out below `min_fragment_mz`, near the precursor, outside the acquired
      range or all three, above the charge ceiling, a library's model losses with and without top
      N, and a source that does not describe its losses). Mutants
      (`/var/tmp/f13-losstrig-scratch/mutate.py`, 14 on these lines against the review-6 and -8,
      fragment-abundance and query files): 11 killed. Three survive, none reachable: the span
      widened by 1e-9 for float rounding; the settings' ion types added to the ladder's (a plan's
      types are already held to the settings', so they differ only for a type with no channel); and
      the refusal of a loss name the ladder does not hold, which `_channels_from_table` refuses
      first (the check it replaces was as unreachable). A filter by ion type, which the second made
      dead, and a `min_fragment_mz` test, which the span implies, were first written into the check
      and are removed.

  - **Fails-before, by machine** (`git worktree` of 0e93656 with this round's test file overlaid;
    `/var/tmp/f13-fix8/fb.txt`): of 137 items, 114 fail, each on its defect. The 23 that pass are
    pins: a modification's counts replaced and edited through torch, and a loss's edited through
    torch (×3, which identity and version saw); whole-number counts of four kinds (×4); four values
    `is_heavy_isotope` already called not heavy; whole mass numbers of five kinds (×5); and heavy
    global labels as they were (×7).
  - **Mutants** (`/var/tmp/f13-fix8/mut/mutate.py`, 19 on this round's lines, each against the
    review 6, 7 and 8 files): 17 killed. `mod_no_names_fields` (a modification's id, name and
    aliases left out of its stamp) first survived; a name set again by `__setstate__` kills it. The
    two survivors were dead code, now removed: an `OverflowError` caught in `is_heavy_isotope`
    (`whole_number` gives an `int`, and the isotope lookup compares integers) and the count
    replaced by its whole value in `_checked_heavy_atoms` (every later use takes `int()` of it,
    the same value).
  - **E-1 bit identity:** the reviewer's random corpus (2,560 arrays, 221,376 channels) at this
    round against 0e93656: none differ.
  - **Versions:** `CHEMISTRY_REVISION` 5 → 6. `SWEEP_SCHEMA_VERSION` unchanged.
  - **Core files this round touches:** `core/chem/elements.py` (`whole_number`,
    `is_heavy_isotope`), `core/chem/modifications.py` (the count test),
    `core/sequence/proforma.py` (`check_global_isotopes`) and `core/sequence/protein.py` (the
    call, `_int32_counts`); and `massspec/peptide/ions.py`. `core/warnings.py` is unchanged.
  - **Outside this round, for the PI:** the not-guarded routes of decision 59; the follow-up PR
    that models a label as reweighted natural abundance (decision 82), which also answers decision
    63's lighter forms of a heavier isotope; S-1 of the fifth review (decision 68).

  89. **A fragment's own water and ammonia losses: implemented, off by default
      (`ShadowSettings.own_losses`).** The PI asked on 2026-12-27 to "exclude the water and ammonia
      losses now" (the science review's F3, `/var/tmp/ladder-review/claude/prA-m-science-exec.md`),
      and that was built (92ce2e6). Measured on real data, it buys no separation, and the PI then
      chose, the same day, to "keep it off by default". So the default is the code before
      (aa50766), and the exclusion is an option.

      **What the option does.** A fragment's [M−H₂O] lies within ±20 ppm of its shift −18 from
      about 101/z Th (the fragment's m/z at charge z; 18 steps are 18.0089 Da, the loss 18.0106,
      1.7 mDa/z apart). Its isotopes lie on −17, −16, …, and its [M−NH₃] on −17 (1+ above about
      900 Th, 2+ above 450). With `ShadowSettings(own_losses=("H2O", "NH3"))`, or either one alone,
      `QueryPlan.own_positions_at` (the one source of `own` for the engine, the dense view and the
      reduce) ORs in `shadows.own_loss_positions`, for MS2 fragment channels only:
      - each named loss of `shadows.OWN_LOSSES`, its mass from `core.chem.Composition`, is taken
        from the ion's natural atoms;
      - its loss form's natural isotopes are placed at their exact positions (bin means less M0,
        as decision 26's own isotopes);
      - each must lie within the loss form's reach and not below `own_floor` (10⁻⁶) of the loss
        form's own apex (the loss form's intensity is not modelled, so it is taken as possibly as
        intense as the ion);
      - each lies no more above its M0 than the ion's isolation lets the ion carry (its M0 alone
        under the monoisotopic isolation, or what its complement's lighter selenium adds; no bound
        where nothing bounds the isolation).

      Set, the option is recorded in `ShadowSettings.describe()` (so in each output's shadow
      settings and the sweep's stage key) and keys `own_positions_at`'s cache. Unset, it appears in
      neither, so every output and key is what aa50766 wrote, and `SWEEP_SCHEMA_VERSION` stays 14
      (92ce2e6 had moved it to 15).

      Choices recorded for the option:
      - **Unconditional.** Every b and y ion is treated alike, whatever the loss rules license.
      - **An ion of unknown composition** (a loss channel) has each loss form's M0 alone.
      - **Labelled ions (experimental, as every label path).** The loss is from the ion's natural
        atoms, placed from its labelled M0. Its lighter forms are not modelled. An ion with no
        natural atoms to lose (`<15N>`'s ammonia, `<18O>`'s water) has no such loss form, though it
        may lose ¹⁵NH₃ or H₂¹⁸O. Both wait on the reweighted-natural-abundance follow-up.
      - **Single losses only.** A double loss (2 H₂O 36.02 Da, H₂O + NH₃ 35.04, 2 NH₃ 34.05) has its
        M0 near shift −36..−34, past |k| ≤ 23 at every m/z and charge (tested). Its deep isotopes
        can reach −23 and −22 (below).
      - **Not in scope:** a loss channel's intact parent at about +18 from it (the ladder makes no
        loss channels), and MS1 (a precursor's losses).

      **Why it is off (the loss science review, `/var/tmp/ladder-review/claude/f13-loss-science.md`,
      on the GPF data).**
      - Loss signal is real but confined. The excess over the mirror shift (a difference in
        differences against null cells) is +0.175 at −18, +0.075 at −17, +0.024 at −16, +0.006 at
        −15, and none at −14..−9 (every interval there excludes a positive value).
      - It follows any matched point, not the ion's identity: null fragments that match a real
        point carry the same −18 excess (+0.125 against unmatched null cells). Excluding the
        losses therefore raises a decoy's E as much as a target's.
      - E with the option, against without (refitted, out of fold, paired bootstrap): AUC of the
        best E 0.9438 against 0.9444; TPR at 1 % null 0.623 against 0.655 (−0.031 [−0.057,
        −0.007]); mean exposure 26.73 against 35.82 positions. Narrower rules (a 10⁻³ floor, or
        −18..−15 or −18..−17 only) gave the same E.
      - "A position excluded that holds no loss removes nothing from the chance rate" (the first
        text of this decision) is false: in unmatched cells the positions the option excludes are
        hit about 7 % less often than the kept ones (the lattice rate is periodic in k and the
        exclusion one-sided), so an absent ion's chance rate rises about 4 % (κ absorbs it
        globally, −2.5 %).

      Measured on synthetic precursors with the option on (`/var/tmp/f13-losses/measure.py`: 2,000
      random tryptic precursors, 7–25 residues, 2+ and 3+, MS2 at the default `ChannelSettings`,
      124,072 fragment channels): mean own positions per channel under the default isolation 4.98 →
      14.76 (exposed 35.02 → 25.24), under the monoisotopic one 0 → 1.54; `own_positions_at`'s
      first call 0.88 → 2.69 s (cached after). The default pays none of this.

      **Low findings that apply only with the option on; not fixed** (the loss boundaries review,
      `/var/tmp/ladder-review/claude/f13-loss-boundaries.md`, F1–F4, and the loss science review,
      F4–F5):
      - boundaries F1: under negative-only shifts, the monoisotopic isolation and a SeMet
        complement, the loss bound uses the unfloored depth (6/32 and 6/44 channels off the
        oracle); the `no_cap_fallback` mutant survives the tests for the same reason;
      - boundaries F2: under `<18O>` or `<2H>`, where every ion is of unknown composition, the
        natural water's M0 at −18 is owned and the real labelled loss at −20 is not;
      - boundaries F3: the loss tables' width grows as 1/`spacing`, so a tiny spacing costs seconds
        and hundreds of MB;
      - boundaries F4 (fixed in the text): −18 is owned from about 101/z Th, not "about 150 Th";
      - science F4: a 2H₂O form's M+13 and M+14 land on −23 and −22 above 10⁻⁶ of its apex for
        fragments of about 3.5 kDa and up (none on the GPF data, at most 2.87 kDa);
      - science F5: under `<15N>`, ¹⁵NH₃'s isotope tail adds deep positions (−14..−11, shares
        about 10⁻⁶) that are not owned; left for the reweighting follow-up.

      Tests: `tests/test_massspec_fragment_envelope_own_losses.py`, run with the option on. Of the
      18 written for 92ce2e6, 10 fail on aa50766 on their assertions and 8 because the API they call
      is new (not 12 and 6, as first written). Three more hold the default: it owns no loss and
      gives a fragment its isotopes' bits alone, a planted own water loss is a chance hit at −18
      without the option, and the option is described and keyed only when set. The older tests are
      back to aa50766's literals (y8⁺ of PEPTIDEMK exposed 34/37, W[UNIMOD:995]CFCTSR 111 own bits,
      the b2²⁺ with all 40 positions planted 39/39). The older oracle keeps `own_loss_shifts`,
      `ion_highest` and `own_shifts_and_losses` for the option's tests. Byte identity of the
      default with aa50766 (`/var/tmp/f13-losses-off/ident.py`, run on both checkouts): the own
      bits of 160 peptides (150 random, ten with modifications and a label) at MS1 and MS2, under
      both isolations, two fragment-isotope settings and four `ShadowSettings`, 32 arrays; the
      shadow tables of a fanned-out sweep under both isolations, scan-major and precursor-major, one
      worker and two, 8 tables; and `ShadowSettings().describe()`: all byte-identical.
      `CHEMISTRY_REVISION` unchanged (the own bits are computed when asked, never stored).
  122. **Codex's review of §1.3 (2026-12-28, at 5a2cfb7;
      `/var/tmp/ladder-review/codex/f13-review.md`).** 3 High, 5 Medium, 3 Low and two further
      observations, all reproduced. Each fix has a test in
      `tests/test_massspec_fragment_envelope_codex_review.py`.
      - **H1, not fixed:** listed under decision 59.
      - **H2:** `Modification.mass_override` is kept as a Python float. A NumPy 0-d array was
        kept as given, so changing it changed the registration and its stamp together, and the
        plan stayed verified at the old mass. Text is refused.
      - **H3:** a compile refuses a channel at a non-positive or non-finite m/z, naming the target
        and the ion, before the plan is verified. `G[Formula:C-5]K`'s b1 was at m/z −1.97: it
        swept with one worker and was refused by two. The constructor holds a positive m/z too,
        as a read does.
      - **M1:** a plan's fragment channels name each ion (series, position, charge, loss, isotope)
        once, in every revision; a duplicated loss block had stood in for a missing one in
        decision 88's count. `ChannelSettings` refuses a loss named twice. A test removes the
        second loss's block (the "first loss only" mutant passed every decision-88 test).
      - **M2:** `load_xic` refuses a trace of another schema version, or of none
        (`OutdatedXicError`), as a bundle of another format is refused. A trace without metadata
        had been stamped with the current version and read.
      - **M3:** the evidence gate holds an ion whose fragment or complement might skip an isotope
        to the extra neutrons it can carry (`fragment_envelope.isotope_support`), not the run up to
        its reach. A lone bromine's M+1 passed; so did y1 M+1 beside it in a window sending M+2
        alone. A cheap test (`isotope_gapped`: steps of one build a run, a gappier atom extends it
        when its steps fit) flags no ion with a few carbons, so peptides keep the run; only flagged
        ions are composed again. Cost: the gate over 20 windows of 5,000 random tryptic peptides
        (781k fragment channels, three isotopes each, caches cold) went from 0.165 to 0.185 s
        (best of four; `/var/tmp/f13-codexfix/bench_gate.py`), for the reach cache's third column
        and its second read.
      - **M4:** a residue under a global label is judged on its whole inventory as well as its
        natural atoms (`_UnitTable.deficit`, read by precursor and fragments alike).
        `<13C>G[Formula:C-3]K` was modelled where `G[Formula:C-3]K` was not.
      - **M5:** `QueryPlan.from_tables` casts the query table safely (`_cast_queries`), and checks
        `query` 0, 1, ... and `source_query` present and not negative. The constructor holds
        `query_ids` to int32. `assigned_scan` 1.8 had become scan 1, and `source_query` 2³² was
        written as 0.
      - **L1:** a shadow spacing equal to the isotopes' owns every position; the division had given
        inf and an invalid integer.
      - **L2:** heavy atoms a modification removes are counted per element.
      - **L3:** `isotope_defects` checks its ions through `fragment_compositions`' helper before
        making its key.
      - **Further observations:**
        - `ChannelSettings` refuses MS1 charges, isotope offsets and isotope counts that int8
          cannot store (charge 128 was stored as −128, offset 256 as 0).
        - `isotope_bounds` gathers before widening, so it no longer costs the whole plan
          (1.6 MB at 50,000 queries for one channel).
      - **Versions:** `CHEMISTRY_REVISION` 6 → 7. M4 changes what a plan stores for such a peptide
        (envelopes and MS1 abundances), and H3 changes what compiles. The XIC trace version is
        unchanged: nothing a trace holds changed.

**Confirmed by the PI, 2026-12-28 (§1.3).** Decision 89 stands: a fragment's own H₂O / NH₃ losses
are an option, off by default. Decisions 63 and 68 (a heavier isotope's lighter forms, ⁸²Se and ⁵⁷Fe;
S-1) and decision 82's refusal of a depleted global label (`<12C>`) are deferred to the
isotope-reweighting follow-up after this stack, in which an enrichment is a per-site reweighting of
natural abundance (the label's isotope weighted e, the others sharing 1 − e in their natural
proportions). Decision 59's routes that the guards cannot see are accepted as they stand.

### 1.4 Point features

- **Problem:** the sweep reduces a point to (m/z, intensity). The bundle holds more, and E needs more:
  - the Thermo reader writes `peak_resolution`, `peak_noise` and `peak_baseline` for every centroid
    of an Orbitrap centroid stream (`massspec/schemas.py`, nullable), and the sweep and the
    precursor-major copy drop them;
  - E's f_R / f_N read each matched point's rank within its scan;
  - a model of ion counts wants the intensity in physical terms.
- **Change:** a point is (m/z, intensity, features), with its **point id**. The kernels still match on
  m/z alone, as today, and carry the point id and the features a sweep asks for to its matches and
  cells. A cell with no match has null features.
  - **Features are named and registered.** The settings name the features a sweep carries, the stage
    key records them, and a reducer asks for them by name. A feature nobody asks for costs nothing.
    Two kinds:
    - **instrument:** `peak_noise`, `peak_baseline`, `peak_resolution`, read as stored. They are null
      where the reader had none (ion-trap and profile scans, `.dia` imports).
    - **derived, normalized by the scan:** computed per scan as its points are read, never stored:
      - `percentile`: `(rank by intensity + 1) / n_points` over every point in the scan, ascending, ties
        to the lower m/z as the evidence gate's rank (`sweep/evidence.py`); the pilot's unstable ties are
        a parity matter (§6.1);
      - `tic_share`: I / TIC;
      - `intensity_x_iit`: I × injection time (s);
      - `snr`: (I − baseline) / noise, null where noise is.
  - **Whole-scan features need the whole scan.** Every MS2 scan is read whole within its window group,
    in both layouts, so `percentile` is exact at MS2. Precursor-major reads MS1 by m/z range, not by
    scan, so an MS1 `percentile` is either written by the precursor-major build or refused there; E needs
    it at MS2 only, so the refusal comes first.
  - **Precursor-major copies the instrument columns** when the bundle has them (layout version bump),
    and the build reports what they add to its size.
  - Built: `sweep.features`, `SweepSettings.point_features`, layout version 3 ([sweep.md](sweep.md),
    "Point features"). A sweep that asks for features stamps its outputs with them; the stage key that
    records them is the scorer's (§3.4). What the copied columns cost where they hold values (Orbitrap)
    is unmeasured.
- **Test:**
  - on a synthetic scan with known points, every derived feature is exact, including ties;
  - features and point ids are identical across layouts and worker counts;
  - `snr` is null on a bundle without noise; an MS1 `percentile` under precursor-major is refused;
  - a sweep asking for no features gives today's rows and costs today's time.
- **Not the Counter's ion count.** `snr` is a feature for reducers that ask for it. The Counter takes its
  ion counts from its α(z) gain model, which preliminary data support as robust
  ([`counter-real-data-deconstruction.md`](counter-real-data-deconstruction.md), D4), not from S/N
  (PI, 2026-12-24).

### 1.5 Ragged matches, shadow channels and window channels

Three inputs that the sweep cannot give today: every candidate point of an ion, how crowded a scan is
around an ion's m/z, and how much MS1 an isolation window let through. All three are matching, by the
sweep's own kernels and rules, so they inherit its guarantees.

- **Rules per level.** The rule is sweep-wide today, and the dense view refuses `all`
  ([`sweep/dense.py`](../../constellation/massspec/sweep/dense.py), which holds one value per cell), so a
  sweep with `all` at MS2 has no dense MS1 view for its brackets either. The settings give each level
  its own rule: `all` for E's fragments, `nearest` or `sum` at MS1.
- **The ion's own channel: a ragged match set.** E's fragment channels are matched with `AllWithin` at
  a raw tolerance R ≥ W + the largest offset expected (the prototype used 30 ppm). E reads the **cell
  view** (`QueryBatch.cells`), never the dense view: per cell, every candidate point with its point id,
  raw error and features, and empty eligible cells kept as cells. The scorer reduces each cell to one
  selected point explicitly (§3.1). Two ions served by one centroid are detected by **point id**: overlap
  groups describe overlapping tolerance windows, not shared points.
- **Shadow channels: chance counts** (E's q, the Counter's background).
  - An ion channel at m/z m and fragment charge z_f carries 40 shadow channels at m + k·Δ/z_f,
    |k| = 4..23, matched within ±20 ppm. Its chance count h is the number of shadows with at least one
    point: 0–40, the pilot's definition, which E's λ formula assumes. The bench's variant (points within
    ±20 ppm of the ion, capped at 40) is a setting, for parity with bench rows only. Each cell also
    gets the mean intensity of its shadow hits, so a model of background counts (§4) has an intensity
    scale and not only a probability.
  - Δ = 1.000495 Da, the peptide mass-cluster spacing, a named constant with its source. Shifting by
    whole periods of the lattice samples the same on-lattice density as the ion's own position;
    positions between clusters are mostly empty and would understate it. |k| ≥ 4 skips the ion's own
    isotopes; |k| ≤ 23 keeps the count local.
  - **A new rule**, `AnyWithin`: whether any point is within tolerance. Both kernels implement it and
    are held equal, as for the other rules.
  - **Reduced in the map.** Shadow matches are counted per (query, scan, channel) and discarded; they
    never become cells or match rows. An option keeps them, for diagnostics.
  - **Which cells get shadows** is a setting: every cell with a candidate within R (scoring), or every
    in-range cell, matched or not (fitting, because κ is set so that Σq over the null ions equals their
    matches).
- **Window channels: the MS1 transmitted by an MS2 window.**
  - One MS1 query per MS2 scan, compiled from the ledger: a single channel at the centre of the scan's
    isolation window, tolerance its half-width in Th, rule `SumWithin`, restricted in RT to the two MS1
    scans that bracket it. With the rectangle filter (§1.2) the sum is exactly the transmitted MS1
    total. A smooth filter would need a weighted-sum rule, added with that filter.
  - **The one engine extension is tolerance per channel.** Tolerance is set per MS level today, and
    windows differ in width (and offset) from scan to scan. The per-channel tolerance carries its unit
    explicitly.
  - **It runs before the search's sweep**, as a short MS1 sweep of its own. Its result, the total at the
    previous and next bracketing MS1 scan, is joined into the ledger by those scans' ids. It depends on
    no search query, so it is stage-keyed by the bundle, the filter and the rule, and reused across
    searches.
  - **The co-isolation share ("purity")** is the reducer's: the query's own transmitted MS1 intensity
    (Σ_k I_k·T_k over its isotope cells) over the window total. Both are taken at the **same bracketing
    scan ids** (joined by id, not through `Dense.brackets`, whose axis is the query's own and loses a
    flank at an RT boundary), each interpolated in RT to the MS2 scan, and then divided. Between 1/1 and
    0/99 the midpoint is 0.01, not the 0.5 of interpolated ratios. The unclipped value is recorded; the
    value used is clipped to ≤ 1 and flagged when the clip acted. Null where there is no MS1.
- **Test:**
  - candidates at raw −1 and +7 ppm, both kept, so that an offset of +8 ppm changes which one is
    selected (§3.1);
  - two distinct points in overlapping windows, one point shared by two ions, and both empty, across
    layouts;
  - both chance-count definitions equal a brute-force count, for matched and unmatched cells, and no
    shadow reaches the output unless asked;
  - `AnyWithin` and per-channel tolerances give identical results under both kernels;
  - window totals equal a brute-force sum over the MS1 points, including points straddling the window's
    edge;
  - purity: a lone peptide gives 1, two planted at 70 / 30 give 0.7 / 0.3, the 1/1 and 0/99 case gives
    0.01, and a query whose RT window cuts a flank still gets both brackets;
  - identical across layouts and worker counts.
- **Bench:** the time and memory §1.4 and §1.5 add to a sweep, and the window sweep's time, per run.
- Built: `SweepSettings.rules`, `AnyWithin`, `Channels.tolerance`, `sweep.shadows`, `sweep.windows`
  ([sweep.md](sweep.md), "Ragged matches, shadow channels and window channels"). Four departures
  from the text above, each for a reason given there: the option to keep shadow matches is a mask per
  cell of which shadows hit; the window totals are joined to a search's pairs by scan id in
  `co_isolation` rather than written into the ledger every sweep shares; a query's MS1 reaches both
  brackets through an MS1 interval of its own (`with_ms1_brackets`), which leaves its MS2 cells as
  they were; and, after Codex's review of the branch, the totals are summed over each window's own
  bounds, not matched as a channel at its centre with its half-width (which cannot hold the bounds in
  floating point; `Channels.tolerance` stays, a general per-channel tolerance), and the purity's
  numerator is the precursor's points over its transmitted envelope, each once, not Σ I_k·T_k over
  the reporting channels (unknown where a transmitted isotope has no channel). MS1 shadows are
  refused precursor-major. After Codex's second and third reviews, two more: shadows are looked for
  in each cell's own scan by a search of their own (`shadows.shadow_cells`), not by either kernel,
  and a test holds it to `AnyWithin` through `match_group` (ties, NaNs, gaps, exact bounds); and each
  cell carries the positions its scan acquired and the hits among them (`exposed`, `exposed_hits`),
  the denominator a chance rate needs, beside the pilot's h. The bench is
  `scripts/bench-ladder-ragged.py`.

## 2. Candidate space

What is scored against each spectrum when the question is "what is this?" rather than "is this peptide
here?". The package already has one enumerator, `library.search_space`, with provenance tables, content
ids, I/L-twin decoys, `Oxidation@M:max=3` and the pseudo-reversed decoys (`reverse-c-fixed`). This part
adds what it lacks.

- **Single-residue deletions** as a search-space stage, each keyed to its parent peptidoform with the
  deleted residue and position in a provenance table. The prototype's rules become settings:
  - deletions only from parents of length ≥ 6;
  - a deletion inside a run of one residue (PPP) is one candidate;
  - a deletion equal to a target is dropped;
  - Met-ox applies to targets and deletions alike;
  - decoys are deduplicated against both.

  Identical sequences collapse by content id. The prototype's label-priority rule for parents is
  protostar's, applied to its labels outside Constellation.
- **Reuse across runs** through GE-8's compiled plan. The prototype spent 85–116 s per run building
  candidates.
- **Family keys** (what §3.5's margins compare):
  - **identity family:** the parent span with I and L made one, plus the multiset of edits by type
    (modifications by name, deletions by residue), positions dropped;
  - **localization family:** members of one identity family that differ only in where their edits sit.

  Examples:
  - `PEPTLDEK` and `PEPTIDEK`: one identity family (I = L), not each other's competitors;
  - `PEPTIDEM[Oxidation]K` and `PEPTIDEMK` with the oxidation elsewhere: one identity family, different
    localization;
  - a deletion and its parent: different identity families (that is the question asked);
  - deletions of the same residue type at two positions: one identity family, different localization;
  - an unrelated permutation of the same residues (same elemental composition, different sequence):
    different identity families, so it counts against the identity margin;
  - candidates of different precursor charge, or of different isotope windows of the same spectrum:
    compared like any other eligible candidate, with the relation (charge, mass difference) recorded.
- **Test:** a synthetic FASTA gives the expected deletions, collapses, provenance and family keys for
  every example above; a run of one residue gives one candidate; a deletion equal to a target is absent;
  the counts on the prototype's pools match protostar's, apart from listed, intended differences.

### Design (2026-12-24)

**Deletions.**
- **A setting, off by default.** `SearchSpaceSettings.deletions` is `None` or
  `Deletions(min_parent_length=6)`; `min_parent_length` is at least 2. `as_dict()` holds no `deletions`
  key when it is `None`, so the settings recorded in the metadata and the stage key
  (`search_space_key`) are those of a search space made before. `SEARCH_SPACE_LAYOUT` stays 2: what a
  space without deletions holds is unchanged.
- **Where they enter: spans, before modification.** Every span of length ≥ `min_parent_length`, of a
  target or a decoy protein, gives one deletion per maximal run of one residue: the run's first position
  and its length are recorded, so `PPP` gives one candidate. Each deletion sequence is enumerated with
  the same rules, the same label states and the same enumeration call as a span's sequence, and its
  forms share the form index (content id) with every other form. Modification placement, masses,
  precursors and decoys need nothing new.
- **Termini.** A deletion keeps its parent span's protein-terminal context. The deletion is a change
  inside the molecule, and the molecule's ends are still its protein's ends. Licensing that depends on
  a residue (pyro-Glu from an N-terminal Q, any `Protein N-term` rule's residue) is judged on the
  deletion's own first and last residue, as `enumerate_modforms` does for any sequence. Deleting the
  first residue of a protein-N-terminal span therefore keeps `Acetyl@Protein N-term` licensed. A
  deletion of an internal span never gets a Protein N-term modification. Neither the protease rule nor
  `Digestion.min_length` applies to a deletion: `min_parent_length` bounds it.
- **A deletion equal to a target is dropped.** Equal means equal to a target span's sequence with I
  and L made one. Same sequence means same molecule, and an I/L twin has the target's masses and
  fragments. Counted as `deletions_equal_to_target` (distinct sequences). A deletion of a decoy
  protein's span (`reverse-protein`) is dropped when it equals any span's sequence in that sense.
  Deletions of two I/L-twin parents are kept, as I/L-twin targets are.
- **Collapse by content id.** One deletion sequence from several spans or parents is one peptidoform
  per modification state, with a provenance row for each (span, run).
- **Provenance: `PEPTIDE_DELETION_TABLE`** (new, `schema_version` 1), one row per (peptidoform, parent
  span, deleted run), as `SPAN_PEPTIDE_EDGE` is per peptidoform. Columns: `peptide_id`; `protein_id`,
  `start`, `end` (the parent span, keyed as in `PEPTIDE_SPAN_TABLE`); `parent_sequence`; `position`
  (0-based in the parent, the run's first residue); `run_length`; `residue`. A parent span is written to
  `PEPTIDE_SPAN_TABLE` even when it makes no kept peptidoform (all its forms outside the m/z range).
  `Library` validates the rows. In every row the run is maximal and of `residue`. A row with a span
  must name a span that exists with `parent_sequence` as its sequence, and removing `position` from
  the parent must give the peptide's sequence. A row without a span is allowed only on a decoy.
  `PROTEIN_PEPTIDE_EDGE` is now the projection of the span edges and of the deletion rows. The
  subsets, `with_content_ids` and the Parquet directory carry the table. Written only when it has rows,
  so other libraries' directories are unchanged.
- **Marking.** A deletion is a peptide with rows in `PEPTIDE_DELETION_TABLE`. It is a hypothesis, not a
  decoy, so `is_decoy` is false and `decoy_set` is null. `PEPTIDE_TABLE` gains no column, because a
  column there would change every library's bytes. Consumers read `is_deletion` from the family table
  (below), beside `is_decoy`, to tell target, deletion and decoy apart.
- **Decoys of deletions: yes, their own, under the same decoy settings.** Decoys measure what the
  searched population finds by chance. A deletion stage multiplies the candidates about L-fold per
  parent. A decoy population sized to the targets alone would leave the deletions' chance matches
  unmeasured.
  - Peptide-level methods: one `peptide_decoys` call over targets and deletions together. The call is
    settled in sorted order, so the result is deterministic. It is deduplicated by I/L against every
    span and deletion sequence. With deletions on, a target's decoy can therefore differ from the
    deletions-off one where its first candidate is a deletion.
  - A decoy of a deletion inherits its deletion's provenance rows with a null span: the same parent
    sequence, position, run and residue. This is a record of what it was made from, as its permuted
    modification rows are. It takes no span or protein of its own, because its parent's coordinates
    belong to the decoy of the parent. `subset_proteins` keeps it with its deletion by `decoy_of`, the
    rule that already holds for decoys without protein edges.
  - `reverse-protein`: deletions are made from the decoy proteins' spans as from the targets'. Decoy
    forms that equal (I/L) a target or a target deletion are dropped, as decoy forms equal to targets
    already were.
- **Budgets and counts.** Deletion forms are counted by `count_modforms` into `peptidoforms_planned`
  before any is built. Their precursors, and their decoys' precursors, count towards `max_precursors`.
  The new counts are written only when deletions are on: `deletions` (rows before collapse),
  `deletion_parents_too_short`, `deletion_sequences`, `deletions_equal_to_target`,
  `deletion_peptidoforms`, `deletion_precursors` and `decoy_deletion_peptidoforms`. `peptidoforms` and
  `precursors` still count targets only; decoys of deletions are in `decoy_peptidoforms` and
  `decoy_precursors`.
- **Older code** reading a space with deletions does not read `peptide_deletions.parquet`. Its
  validation then refuses the library (`PROTEIN_PEPTIDE_EDGE` is not the projection of the span edges),
  so the space is not silently misread.
- **CLI.** `--deletions` and `--deletion-min-parent-length N` (default 6). The second is refused
  without the first, and values below 2 are refused. `--count` prints the deletion counts.

**Family keys.**
- **Computed, not stored:** `massspec.library.families.peptide_families(library) -> PEPTIDE_FAMILY_TABLE`.
  Its columns are `peptide_id`, `is_deletion`, `identity_family` and `localization_family`, and the
  table is new (`schema_version` 1). The keys are functions of the library's own tables: the peptide's
  modified sequence, its decoy columns and its deletion rows.
  - A library without deletions therefore stays byte-identical.
  - Any library, a `.dlib` included, has keys.
  - The table joins by `peptide_id` to `XIC_TARGET_TABLE` and the sweep's queries, which carry it.
  - The recipe is versioned (`FAMILY_SCHEME = "family-v1"`, inside every key string). Ids are
    `core.ids.content_id` (xxh64) of the strings.
- **Identity family.** The string is `family-v1|NAMESPACE|PARENT|EDITS`:
  - NAMESPACE is `target`, or `decoy:SET` for a decoy. A peptide whose `is_decoy` is null is in the
    target namespace.
  - PARENT is the peptide's own sequence, or for a deletion (and a decoy made from one) its
    `parent_sequence`, with I and L made one.
  - EDITS is the sorted multiset of edits by type. Modifications are named by canonical accession,
    terminal and side-chain alike, so positions are dropped; a global label counts as `label:13C`, a
    deletion as `del:E`.
  - A deletion that several parents explain takes the smallest of its identity strings, and its
    provenance keeps every parent. This is conservative: its localization siblings from another parent
    then count against its identity margin rather than its localization margin.
- **Localization family:** the identity string, then `|`, then the peptidoform's own canonical key
  (`canonical_peptide_key`) with I and L made one in its residues. Within an identity family it names
  the exact positions of the edits. The deletion sequence names the deleted run once the parent is
  fixed. I/L twins share both keys, so they are not each other's competitors of either kind.
- **Charge** is not in either key. The family is a peptide property, and a precursor gets it through
  `peptide_id`.
- **A decoy's keys** follow the same rule in the decoy's namespace.
  - A plain decoy's parent is its own sequence, so decoys relate to each other as their targets do:
    I/L-twin targets get I/L-twin decoys, which form one family, and Met-ox placements move with their
    residues, giving one identity with different localizations.
  - A decoy of a deletion inherits its deletion's parent and edit, so two decoys of deletions of one
    residue type from one parent are one family, as the deletions are.
  - A decoy never shares a family with a target, so it competes with every target on the identity
    margin, as a population.
- **Examples, each tested:**
  - `PEPTLDEK` and `PEPTIDEK`: one identity family and one localization family.
  - Two placements of one Met-ox: one identity family, different localization.
  - A deletion and its parent: different identity families.
  - Deletions of E at two positions of one parent: one identity family, different localization.
  - A permutation of the same residues: a different identity family.
  - The precursors of one peptide at charges 2 and 3: one family.
- **Not here:** the prototype's pool counts (§2's last test) need protostar's pools and are left to the
  E scorer's parity work (§6.1). §2's "reuse across runs" is GE-8's.
- Built: `library.search_space` (`Deletions`, `deletions_of`), `library.families` (`peptide_families`,
  `FAMILY_SCHEME`), `PEPTIDE_DELETION_TABLE` and `PEPTIDE_FAMILY_TABLE` (both v1), `Library.peptide_deletions`,
  `--deletions` / `--deletion-min-parent-length` ([search-space.md](search-space.md), "Single-residue
  deletions and family keys"; tests in `tests/test_search_space_deletions.py`). The three configurations
  of the byte-identity test give main's tables and stage keys exactly. Unmeasured: build time and size
  on a pool of ProteomeTools' size, and any proteome-scale run.

### §2 as built, revised after Codex's review (2026-12-25)

Codex reviewed `6c58c43` adversarially (3 High, 8 Medium, 5 Low; request changes). Every finding is
fixed or declined below, each fix with a test that fails on `6c58c43`
(`tests/test_search_space_deletions_review.py`, with Codex's own cases among them; the older file's tests
are strengthened). Where the design above says otherwise, the numbered decisions here replace it; they
are for the PI to review.

**Decisions**

1. **Families are closed over shared molecules and shared explanations** (H1, M1). The design keyed a
   peptide's identity by the smallest of its parents. Codex showed two failures. First,
   indistinguishable molecules got different families: `PEPITAK` and `PEPLTAK` from `PEPILTAK` (the
   deleted residue was written literally), and `PEPTIDEK` and `PEPTLDEK` from two different parents.
   Second, the smallest-parent choice was arbitrary for a deletion two parents explain. Now:
   - A peptide's **molecule** is its namespace and canonical key, with I and L made one in its residues
     and a global label dropped where the chain has no atom of its element (decision 2).
   - Its **explanations** are `family-v2|NAMESPACE|PARENT|EDITS`, one per parent (its own residues if it
     is no deletion). The deleted residue is written with I and L made one (`del:L`).
   - Peptides sharing a molecule or an explanation are one **identity family**, closed transitively (a
     union-find). Its id is of the smallest explanation in the family, so it does not depend on the
     table's order.
   - The **localization family** is of the identity string and the molecule.
   - Every family has one elemental composition: members sharing an explanation are one parent less one
     residue type with one set of edits, and members sharing a molecule are one molecule.

   For Codex's example, `PEPATIDEAGK` and `PEPGTIDEAGK` give `PEPTIDEAGK` (either parent),
   `PEPATIDEGK` and `PEPGTIDEAK`. All three are now one identity family and three localization families.
   Codex's alternatives were also weighed:
   - **Explanation sets:** a candidate's identity competitors are those sharing none of its explanations.
     This is faithful but not transitive, so it needs set-valued families. It also breaks §3.5's exact
     partition merge, which holds only for an equivalence relation with one id per candidate.
   - **A marker of ambiguous multi-parent products**, with margins per explanation.

   The closure keeps one id per candidate (PR C's `LADDER_CANDIDATE_TABLE` and its merge are unchanged)
   and adds the marker: `PEPTIDE_FAMILY_TABLE` gains `family_explanations`, the number of distinct
   explanations its family joins.

   The cost is one-sided. In a family joining several explanations, `PEPATIDEGK` and `PEPGTIDEAK` (one
   parent each) are each other's localization competitors, though no single parent explains both. Their
   identity margins are therefore larger, and their localization margins smaller, than explanation sets
   would give. This happens only among candidates of one composition. A deletion's margin over its parent
   and over every other composition is unaffected.

   `FAMILY_SCHEME` is `family-v2`, and every family id changes.
2. **A label that changes no atom is no edit** (M4). `<34S>PEPTIDEK`, a deletion of `PEPMTIDEK`'s only
   sulfur-bearing residue, is the molecule `PEPTIDEK`. The two keep their own peptide ids and rows, as
   I/L twins do, but share both families. The label stays in `PEPTIDE_MODIFICATION_TABLE` as provenance.
   A global label covers the chain, not a modification's atoms (PI, 2026-11-05), so effectiveness is
   judged on the chain's residues. C, H, N and O are always present.
3. **A deletion is compared with the targets as a molecule, after its forms are made** (M3; the design
   compared sequences before modification).
   - A target deletion form is dropped when it is a target form's molecule (one form, I/L twins, or a
     label changing no atom).
   - `<13C>PEPTIDEK` (from heavy `APEPTIDEK`) beside light `PEPTIDEK`, and `[Acetyl]-HEPTIDEK` (a
     protein N-terminus less its first residue) beside an internal `HEPTIDEK`, are now kept.
   - `deletions_equal_to_target` now counts peptidoforms, not sequences, and `deletion_sequences` counts
     every distinct sequence of a target span's deletions, those later dropped included.
   - A form any span makes is that span's peptide and keeps no deletion rows, for decoy spans as for
     target spans.
   - A deletion of a reversed protein's span is still dropped by sequence (I = L) against every span,
     as decoys colliding with targets are.
4. **A target's form that a reversed protein also makes is not the decoy protein's** (H2).
   - The decoy protein's span edge to a hypothesis (a target or a target deletion) is dropped, as a
     reversed protein's deletion rows already were.
   - The set's `dropped` count includes these forms (it counted only the I/L-equal ones).
   - This changes the output with deletions off where a reversed protein makes a target's exact
     sequence (`PEPTIDEK` and `EDITPEP`: `EDITPEP` had an edge to `DECOY_` of the first). Main had the
     defect too.
   - No configuration of the byte-identity test, and none of Codex's 25-configuration matrix, has such a
     collision. All 915 of that matrix's files were rerun and are identical to `7a7674b`'s (Parquet by
     bytes, `.dlib` by content).
   - `Library` refuses a target on a decoy protein only in deletion rows. Refusing it in span edges would
     refuse search spaces made before this fix.
5. **A decoy of a deletion names its decoy protein** (H3, M2; the design gave it no protein and kept it
   with its deletion through `decoy_of`).
   - Its rows are its deletion's, each with `protein_id` the decoy protein of its set made from the
     parent's protein (`DECOY_<accession>`, made if no other decoy made it), and `start` and `end` null.
   - The rows are projected into `PROTEIN_PEPTIDE_EDGE`, so `subset_proteins` keeps such a decoy by its
     own protein after its deletion is gone, and keeps only the parents of the proteins kept.
   - `PEPTIDE_DELETION_TABLE` is v2 (this change, and `run_length` int32; v1 was never on main).
   - A row naming no protein is still accepted on a decoy, for libraries made otherwise.
   - Declined: Codex's check that a held decoy's records equal its deletion's. A protein subset naming a
     decoy protein without its target's protein rightly leaves them different, because a decoy stands
     on its own (PI, 2026-11-07). Decision 6 checks the decoy against its own sequence instead.
6. **Validation** (M5):
   - The parent sequence, position, run length and residue are present.
   - `start` and `end` are set together, and only with a protein.
   - A row without a span is a decoy's.
   - A row's protein is a decoy exactly when its peptide is.
   - A decoy's row without a span names a parent whose deletion its sequence permutes.
7. **`min_parent_length` is an integer of at least 3** (M7, L4). The alternative was to keep
   one-residue products as MS1-only queries, but such a product is no candidate anyone searches. A
   *target* of length 1 (`Digestion(min_length=1)`) still fails MS2 compilation; that is out of scope
   and was so before.
8. **Provenance is not lost without a word** (M6):
   - The Parquet reader refuses a directory whose manifest lists a table that is missing.
   - A `.dlib` export of a library with deletion rows warns that they, and the families they make, are
     lost.
   - The old-reader guarantee is qualified. A reader that ignores `peptide_deletions.parquet` refuses
     any library holding a span or a span edge: every search space as built, and every protein subset
     keeping a target, because a deletion row always projects a pair no span edge gives.
   - It cannot refuse a library holding only decoys of deletions and no span table. That library has
     no provenance an older reader checks. Declined, since released readers cannot be changed.
9. **The peptidoform budget is checked as each group is counted** (M8). Before, every deletion row,
   group and count was made first. Measured on Codex's synthetic 20,000-protein FASTA, default digestion:
   - With a budget of 1, the build is refused in 19.5 s at 1.5 GB (digestion alone). Before, it reached
     3.1 GB at 19.3 s and had not yet been refused.
   - With the default budget of 5M, it is refused in 115 s at 3.6 GB, after 3.24M deletion rows, not the
     deletion population (27.6M). *Withdrawn after the second review (M11, decision 17):* this is no
     general memory bound. A parent's deletions were all made before any was planned, and deletion rows
     scale with a parent's occurrences, which no budget counts.
   - The enumeration groups are chained lazily.
   - Declined as scale work, for GE-8's partitioned candidate spaces: streaming or partitioned
     generation, and family keys in bounded batches. The family closure is global by nature. The stage
     remains for synthetic pools and purified proteins (search-space.md).
   - The CLI's `--max-peptidoforms` help now says that it is an enumeration bound, and that
     peptide-level decoys come on top.
10. **Smaller fixes:**
    - L1: which labels a file's name or path binds is in the stage key, only when one does. Other keys
      are unchanged.
    - L2: a global fixed declaration is expanded onto its sites before a family is keyed. A modification
      of unknown position, on a range or in an ambiguity group is an edit with no position, and its
      molecule is marked unplaced. Residues come from the canonical key, so `sequence="peptidek"` is
      `PEPTIDEK`. Only a cross-link is refused.
    - L3: `attach_predictions` keeps the source's metadata. The prediction adds its
      `x.massspec.prediction.*` keys (replacing the source's) and keys the source lacks.
    - L4: a NaN m/z bound is refused, and a decoy set's index is at most 32766 (`decoy_set` is int16;
      32767 is the builder's sentinel).
11. **Tests** (L5):
    - The pool test's deletion set comes from an oracle independent of `deletions_of`.
    - Deletion and decoy-deletion counts are explicit.
    - A four-Met parent reaches three oxidations on its deletion.
    - Content ids are derived from a genuine permutation of every id.
    - Decoy-only protein subsets are tested.
    - The byte-identity digest now covers each table's schema: nullability and field and schema
      metadata. It was regenerated on `7a7674b`'s code, and both trees give identical digests.
    - Declined: Parquet bytes in the suite, since they depend on the writer's version. The matrix of
      decision 4 compared them outside the suite.

**For PR C** (`feat/ladder-competition`, which merged `6c58c43`):
- `FAMILY_SCHEME` is `family-v2`, so every `identity_family` / `localization_family` id differs from
  v1's.
- `PEPTIDE_FAMILY_TABLE` is v2 and gains `family_explanations` (int32, not null). Its other columns are
  unchanged, and `compete.py` selects them by name.
- `PEPTIDE_DELETION_TABLE` is v2: a deletion decoy's rows name a decoy protein, and `run_length` is
  int32.

**Cost**, measured on Codex's synthetic 300-protein FASTA (861,201 peptides, 808,815 deletion rows, the
same counts as `6c58c43`): the build took 88.9 s against 80.2 s, the families 24.7 s against 24.5 s
(one machine, one run each). Unmeasured: a pool of ProteomeTools' size.

### §2 after Codex's second review (2026-12-25)

Codex re-reviewed `f3834a3` (3 High, 5 Medium, 5 Low; request changes;
`/var/tmp/ladder-codex/s2check.npz3/review.md`). Every finding is fixed, or decided below, with a test in
`tests/test_search_space_deletions_second_review.py`.
- 33 of its 39 tests fail on `f3834a3`. The other six pin behaviour that did not change: the fixture's own
  difference, a charge of 0, a label that still covers an atom, subsets that validate, L8's row counts and
  L10's four-methionine case.
- The first review's strengthened tests (L10) also fail or pass as stated there.
- Codex also qualified the first round's count: five of its 42 new cases already passed on `6c58c43`
  (table order, the simulated older reader, the shortest valid parent, the content-id permutation and the
  four-methionine case).

**Decisions**

12. **A search space made in a changed mode is rebuilt, not resumed** (H4).
    - `MODE_REVISIONS` (`deletions` 1, `reverse_protein` 1) enter the stage key and the metadata record
      (`revisions`), but only for a space made in that mode. Every other space keeps main's key and bytes,
      except a labelled one: decision 21 puts its labels' file bindings in its key, so a labelled space
      main made is rebuilt once (its tables and metadata are main's).
    - `check_search_space_layout` warns when a space made in such a mode records an older revision, or
      none.
    - `Library` refuses a `PEPTIDE_DELETION_TABLE` that says it is version 1, instead of casting it to
      version 2 without the decoy proteins.
    - Three finished spaces made by `7a7674b`, `6c58c43` and `f3834a3` are test fixtures
      (`tests/data/search_space_resume/`, 128 KB). `--resume` rebuilds each into what a fresh build gives.
    - The alternative, bumping `SEARCH_SPACE_LAYOUT` globally, was declined. It would rebuild, and warn
      about, every space ever made, though only these modes changed.
    - Consequence: a reverse-protein space's metadata now differs from main's by its `revisions` entry,
      as do its key and its resume. `test_without_deletions_the_output_is_mains` says so.
13. **A label's effect is judged on the chain as its modifications leave it** (H5).
    - `families.observable_keys` (batched) drops a global label only when
      `core.sequence.protein.labelled_compositions` gives its element no atom of the chain. That function
      takes negative modification deltas off the labelled chain. Both the target exclusion and the
      families use it.
    - `PEC[Cys->Dha]PTIDEK` and its `<34S>` spelling (Dha removes the only sulfur) are now one molecule,
      in one family, and the duplicate deletion beside a light target is dropped.
    - Where the chemistry cannot be computed (an unknown residue such as `X`, or a modification of no
      known composition), the label is kept as an edit rather than assumed to change nothing (L6).
    - `observable_key` keeps its signature. Its second argument is no longer needed.
    - `FAMILY_SCHEME` stays `family-v2`. Its ids change only for such labelled, atom-removing forms, and
      no family id has been stored or published.
14. **The closure stays; families carry the population they were computed over** (H6). *Open question
    for the PI.*
    - Codex's case: every permutation of `ACDEFG`+K, with parents that insert one repeated residue. That
      gives 1,800 parents and 720 products, all joined into one identity family (1,800 explanations).
      `ACDEFGK` and `GFEDCAK` share no explanation, yet they are each other's localization competitors.
    - Computed over those two alone, they are two families with five explanations each. So with
      hypothetical scores of 100, 99 and 60, the runner-up's identity margin is +39 over the whole
      population and −1 over the pair.
    - Prevalence in a random 20,000-peptide pool: 196 of 982,548 peptide rows join more than one
      explanation, and none more than two. Experimental pools are unmeasured.
    - Codex's qualification (third review): those 196 count members of multi-explanation components,
      not indirect competitions. The same pool has 112 such components (72 with one localization, 34
      with two, six with three), and **only six unordered localization pairs share no explanation**:
      six actual indirect competitions. And the closure depends on the population boundary, not only
      on the pool: a predictor refusing one bridging peptide (`ACDEK` between `CADEK` and `CDAEK`)
      splits a family, and z = 2-only and z = 3-only populations have one peptide mapping but are not
      one search.
    - Options:
      - **(a) Keep the transitive closure** (one id per candidate; PR C's exact partition merge holds).
        Add a population fingerprint so that families computed over different populations are never
        mixed.
      - **(b) Explanation-set competition:** a candidate's identity competitors are those sharing none
        of its explanations. That needs set-valued families, so the compact pass-1 summary no longer
        merges exactly. It could be done in PR C's second, targeted pass for the global top K, which
        would compute both margins exactly for the candidates that matter.
    - **Recommendation: (a) now, and measure the prevalence on a real pool (ProteomeTools) before §3.5's
      margins gate proposals; take up (b) only if multi-explanation families are common there.**
    - Codex's recommendation (third review), adopted as the rule until the PI decides: the closure
      is for **exploratory use with a frozen global mapping**: families computed once over the
      search's whole candidate population, stamped, and checked against that stamp wherever they are
      used (decision 22). Margins over closed families **do not gate proposals** until the PI has
      approved the population boundary (including whether a candidate a predictor refused still
      bridges) and the indirect-competition rule. To inform that decision, report direct and closure
      margins side by side, and measure, on actual top-scoring queries, how often an indirect
      competitor is the runner-up and whether margins change sign, by target and decoy class.
    - Built: `PEPTIDE_FAMILY_TABLE`'s schema metadata carries `x.constellation.family_population`, its
      fingerprint: since decision 22 the population digest and digests of the table's own rows, in the
      form decision 29 gives (`v3.<population>.<families>.<is_deletion>.<family_explanations>`).
      Functions: `population_fingerprint(library)`, `stamp_families(table, population)`,
      `family_population(table)` and `check_family_population(*tables, expected=, library=)`, which
      checks each table's rows against its stamp and the population against the library at hand.
    - Families are to be computed once over the whole candidate population and joined by `peptide_id`,
      never recomputed over a subset or partition.
15. **A prediction never supplies the source's identity metadata** (M9). `attach_predictions` takes the
    id scheme and the search-space record from the source only, even when the source has none. Without
    that, a sequentially numbered source read as content-keyed, and `with_content_ids` trusted a dangling
    `decoy_of`. It now refuses it.
16. **Deletion provenance must agree with itself** (M10). These are refused:
    - a peptide that both a span makes and a deletion row records;
    - a decoy's spanless row whose parent, less its run's residue, is not exactly its held deletion's
      sequence (before, only a permutation of the decoy's was required);
    - in a search space, a decoy's row on a protein that is not a decoy protein of the decoy's own set
      (`DECOY_`, `DECOY<n>_`);
    - a decoy's row naming a run its deletion has no row of on the source protein.

    The last two are checked only where the source protein and the deletion are held, so subsets still
    validate (tested). The protein checks are joins; the parent check is in the per-edit loop that was
    already there.
17. **A parent's deletions are made one at a time** (M11). Each is planned, with the budget checked,
    before the next is made. A long unrestricted parent over budget now makes one deletion string, where
    before it made 8,000 strings (64 MB) before the refusal. Per-occurrence rows are not budgeted:
    deletion rows, like span rows, scale with how often a parent occurs (200 copies of `PEPTIDEK` give
    1,600 rows for 9 forms). This is documented, not bounded. Decoy rows of a parent a protein holds
    twice are one per distinct (decoy protein, parent, run), documented in the schema (L8).
18. **A `.dlib` export warns when it would merge proteins by sequence** (M12). Forms of one sequence
    from different proteins (an acetylated protein-N-terminal deletion beside an internal span) are each
    read back on the union of the proteins. The writer now says so; the Parquet library keeps the native
    edges.
19. **Integers where integers are meant** (M13):
    - `DecoySet` index and seed;
    - charges, which must also fit int32 and be at least 1;
    - `max_variable`, which must be at least 0;
    - the two budgets, which must be at least 0, with None for no budget.

    Each is refused unless it is a non-bool integer, and normalized to a Python int. Before, index 0.5
    beside set 0 wrote 17 decoys as set 0, and a NaN budget turned its check off.
20. **Smaller fixes:**
    - L6: an `INFO:` tag is a note, not an edit.
    - L7: an unplaced modification's possible sites (`MOD@?`, `MOD@START-END`, `MOD@I,J` for an
      ambiguity group) are part of its molecule. Forms of disjoint possible sites are then one identity
      but different localizations.
    - L9: with deletions off, no molecule key is made.
    - L10: the CLI help, the module docstring and the massspec guide describe the molecule comparison and
      the narrowed byte-identity promise. The validation tests match their intended errors, and the
      budget test counts deletions made, not calls. A new test: `AMMMMPEK` less its A, under
      `Oxidation@M:max=3` with `max_variable=4`, gives 15 forms, four of them triples.

**Still for the PI** (Codex's two questions):
- Decision 14's option (a) or (b), above, and the population boundary: which candidates are the
  population families are closed over (every candidate of the search, or those a predictor kept).
  Until then, closed-family margins are exploratory and gate nothing (decision 14).
- Whether the molecular exclusion of target deletions (a label or terminal modification that changes
  the molecule keeps it) beside the sequence-level exclusion of a reversed protein's deletions
  (I = L, as decoys colliding with targets are) leaves an appropriate decoy population. Codex
  recommends assessing the target/decoy balance before interpreting calibrated results.

**Prototype parity exceptions** (Codex reran protostar's generator):
- On the mixed pool, 226 of 226 candidates match.
- On `PEPTIDEK` + `EDITPEPK`, the prototype makes 20 candidates and this branch 36, because Constellation
  retries a decoy's shuffle where the prototype keeps a colliding one.
- On `PEPTIDEK` + `WPEPTLDEK`, the prototype makes 38 and this branch 36, from the I/L exclusion.

Both are candidate-population differences to set aside before §3.5's parity is read.

**Cost**, on Codex's synthetic 300-protein FASTA with default digestion and deletions: the same 861,201
peptides and 808,815 deletion rows; build 69.6 s against 74.1 s on `f3834a3`, families 26.2 s against
19.3 s (the fingerprint and the batched chemistry), peak RSS 3.39 GB against 3.23 GB. One run each, with
the test suite running beside the second.

**For PR C** (rewritten after the Claude review of the third fix round; decisions 22 and 29):
- The family table carries its fingerprint (schema metadata key `x.constellation.family_population`;
  read it with `families.family_population`).
- Competition checks the family table it is given **whole**: `check_family_population(table)`, or
  `check_family_population(dataset)` for a table written as partitions (the dataset of all of them,
  never part by part: a partition is a slice, and its rows are refused), with `library=` the library the
  queries were made from where it is at hand. It carries the fingerprint into its own stamp and never
  recomputes families per partition. A schema is refused: it holds no rows to check.
- `cast_to_schema` keeps the key; a table rebuilt from bare columns or Python rows under
  `PEPTIDE_FAMILY_TABLE` would not, so keep the table's own schema.

### §2 after Codex's third review (2026-12-25)

Codex reviewed `f50a2b7` (2 High, 6 Medium, 3 Low; request changes;
`/var/tmp/ladder-codex/s2third/review.md`). Its audit of the second round: all 39 of that round's tests
pass at `f50a2b7` and exactly 33 fail on `f3834a3`, as recorded; every deletions-off, non-reverse-protein
configuration matched main byte for byte (732 files); the sweep agreed across every layout tested. Each
finding is fixed with a test in `tests/test_search_space_deletions_third_review.py` (and two budget
tests rewritten), which fail on `f50a2b7` except where a test's comment says it pins what did not
change. Codex's seven adversarial tests (`test_third.py`) and its six earlier ones pass.

**Decisions**

21. **Every labelled space's key holds its labels' file bindings** (H7). Which labels each input's name
    binds entered the key in the first review (L1) only where one did, so a space main made from a file
    whose name a label bound (main's key held no binding) had the key a byte-identical file of another
    name has now, and `--resume` took it: every protein labelled, where a fresh build labels the one
    whose accession the label names. The binding vector, even when empty, is now in the key of every
    space with a label; a space with no label keeps main's key and bytes. A fourth fixture
    (`label-7a7674b`, main's code, 44 KB) is resumed from a file of either name and rebuilt both ways.
    Consequence: a labelled space made by main is rebuilt once on `--resume` (one made by `f3834a3` or
    `f50a2b7` whose label binds its file keeps its key, and its tables are a fresh build's: the Claude
    boundaries review's 40-case resume matrix), and
    `test_without_deletions_the_output_is_mains` now expects `labelled_windowed`'s key to differ from
    main's (its tables and metadata are main's).
22. **A family table's fingerprint is of its families, and its rows are checked against it** (H8, M14).
    - `f50a2b7`'s fingerprint was of the population alone, so families of one population computed
      under another vocabulary (without UNIMOD, Cys->Dha's sulfur loss is unknown and the heavy form is
      another identity) carried the same one and were accepted together.
    - Now `v2.<population>.<mapping>`: the population digest as before, and an xxh3-128 of the table's
      own rows in peptide-id order (identity, localization, deletion flag, explanation count; nulls and
      repeated peptides refused). `stamp_families(table, population)` makes it; `peptide_families`
      stamps with `population_fingerprint(library)`, and a table made otherwise (by hand in a test)
      names its population. `FAMILY_FINGERPRINT_VERSION` = 2.
    - `check_family_population(*tables, expected=None)` (name and positional signature unchanged) now
      also recomputes each table's row digest and refuses a table whose rows are not those it records:
      a slice, a concatenation (which keeps the first table's metadata: Codex's mixed partition passed
      before) or an edit. `expected` checks against a fingerprint got elsewhere. A schema is compared
      by its fingerprint only.
    - Arrow is not made to carry the stamp through joins (it cannot; a join drops it). The rule is
      documented instead: a family table is used whole, as computed; check it, then join it by
      `peptide_id`; a table cut into partitions is checked before it is cut. Codex's checked
      join-and-merge helper was not built: the table is never merged from parts in this design.
    - Cost: stamping or checking 2M rows takes about 1.1 s each (sort and hash in Arrow and NumPy).
      Decision 29 replaces this form and its costs.
23. **A generated space's deletion decoys carry their whole provenance** (M15). In a search space,
    every spanless deletion row (a deletion decoy's) must name its decoy protein, its `decoy_of` and its
    decoy set; a null in any of them passed every comparison below it, and a protein subset then lost
    the decoy or its family took another namespace. An absent source row after a subset is still
    accepted (`decoy_of` is a record), and generic libraries keep their nullable fields.
24. **A label beside unknown chemistry is kept; impossible chemistry is refused** (M16). A
    modification of no known composition (a bare mass, a glycan) leaves the label in place: the
    chemistry, computed in mass mode, counted a bare mass as no atoms and let `<34S>PEP[+12.3]TIDEK`
    lose its label. A chain left with negative atoms of a labelled element (two Cys->Dha on one
    cysteine) is refused as no molecule, distinct from a valid removal to zero.
25. **An `INFO:` note does not hold a site against a fixed modification** (M17), in
    `core.sequence.protein` (masses and compositions: `occupies_site`) and in the families' own
    expansion. `<[Carbamidomethyl]@C>AC[INFO:note]DEK` had 564.22 Da against 621.24 Da without the note.
26. **The `.dlib` warning compares every form, in Arrow** (M18). Each form's accessions as the file will
    hold them (an unmapped form's own `UNMAPPED_` one) are compared, only for sequences held by more
    than one form. A mapped and an unmapped form of one sequence now warn. On Codex's 100,000-edge
    probe the writer's traced Python allocations peak at 15.0 MB, against 116.5 MB at `f50a2b7` and
    37.3 MB before the warning (Arrow's own buffers are not traced). The rows written are as before.
    Whole-process (the Claude execution review, F8; SQLite stubbed): growth is linear, and main's on
    unique and repeated sequences (241 against 309 MB at 400,000 unique), but 1.45–1.7× main's on
    libraries of many proteins per peptide (1,280 against 881 MB at 2M edges; `f50a2b7` 2,068 MB), from
    the per-edge `forms` table and the sorted rows. Not bounded further here.
27. **Charges the queries can hold; integer rule limits** (M19). A charge is at most 127
    (`MAX_CHARGE`: `XIC_TARGET_TABLE.precursor_charge` is int8; 128 built and then failed in
    `targets_from_library`). The CLI checks `--min-charge`..`--max-charge` before making the range.
    `ModRule` refuses a non-integer `max_per_peptide` (1.5 and True were a limit of one) and a kind
    other than fixed or variable.
28. **Smaller fixes:**
    - L11: every deletion's string is made in `_deleted`, below the iterator; the two budget tests
      count those, so an iterator over a list made whole first (Codex's mutation) fails them.
    - L12: the deletion table's comment no longer says both one row per deletion row and one per
      distinct protein, parent and run; the second-review test file no longer claims every test failed
      before.
    - L13: an ambiguity group declaring its modification on two members is refused, as core refuses
      its mass; before, the family counted two.

### §2 after the Claude review of the third fix round (2026-12-25)

Three Claude reviewers (boundaries, science, execution; `scratchpad/review/claude/s2-*.md`) reviewed
`e92ed30`: no High in the fix diff; one regression all three found (the fragment ladder, below), two
Medium neighbours of the fixes and a High in core that predates the branch. Each finding is fixed with a
test in `tests/test_search_space_deletions_fourth_review.py`, which fail on `e92ed30` except the nine
marked pins. Overlaid on `e92ed30` (`git archive`), 35 of 44 fail, 34 on behaviour: an assertion or a
refusal not raised, or a crash of the old code (a dataset read as a schema, twice; a population of 5;
`expected=` a population); none on a missing symbol. One, `test_a_column_the_stamp_was_made_without_is_refused`,
fails there only on its message: `e92ed30` refused the table already, by another rule (corrected after
the second Claude review, science F5). The nine pins pass there.

**Decisions**

29. **A family table's fingerprint is a digest per column of canonical values, and is checked against
    the rows and the library** (boundaries F2, execution F2, F3, F5). `FAMILY_FINGERPRINT_VERSION` 3:
    `v3.<population>.<families>.<is_deletion>.<family_explanations>`.
    - The families' digest covers peptide id, identity and localization together; each optional column
      has its own (`-` where the table was stamped without it). A projection without an optional column
      passes; a column the stamp was made without is refused; an edit of any covered column is refused
      (the execution review's surviving mutants: a digest without `localization_family` or without the
      optional columns).
    - Values are made canonical before hashing: dictionaries decoded, integers widened to int64 (a value
      that does not fit refused), a hive partition's `true` / `false` text read as the flag. A widened
      `family_explanations`, a hive round trip and a projection were refused as "an edit" before.
    - `check_family_population` takes a Table, a RecordBatch or a `pyarrow.dataset` (read whole in the
      covered columns; a family table is a few narrow integer columns) and refuses a `pa.Schema`, which
      holds no rows: a partition swapped for another population's passed as a schema before. `expected=`
      takes the whole fingerprint or its population part (a `population_fingerprint`, which always
      failed against the v2 form), and `library=` checks the population against the library at hand
      (families computed over a subset passed alone). A population name is letters, digits, `-` and `_`.
    - Repeated peptides are found by comparing neighbours after the sort, not `count_distinct`
      (460 MB at 2M rows). `population_fingerprint` hashes Arrow buffers, length-framed, with nulls
      framed, in place of a `repr` of every value.
    - Measured (one process each, load ~3.5 on 10 cores): stamp / check 0.53 / 0.45 s at 2M rows and
      3.6 / 3.6 s at 8M with 135 / 529 MB peak growth, against 1.1 / 1.2 s and 7.7 / 6.4 s with 541 /
      1,750 MB at `e92ed30`; `population_fingerprint` 1.5 s / 145 MB at 1M peptides and 4.1 s / 369 MB at
      2M, against 5.5 s / 229 MB and 16.7 s / 474 MB.
    - Every fingerprint changes (version 3, new population digest). None is stored: families are
      computed, not kept, and PR C's competition record is not merged.
30. **One rule for where a fixed modification lands** (F1, all three reviewers). M17's fix reached core's
    masses and the families but not the fragment ladder, which kept a copy in which an `INFO:` note held
    its site: `<[Carbamidomethyl]@C>AC[INFO:note]DEK` had a carbamidomethylated precursor and unmodified
    fragments (b + y 57.02 Da short of M + 2p, in `fragment_ladder` and the query plan's
    `fragment_ladder_arrays_batch` alike). `core.sequence.protein.fixed_mod_residue_indices` and
    `fixed_mod_on_terminal` are now that rule, and core's counts, the ladder and the families'
    expansion all call them. Two more disagreements went with the copies: core matched a location rule's
    residue case-sensitively and the families did not (a hand-built `@c` had a family's carbamidomethyl
    and no mass's), and the families placed a terminal-residue rule (`<[Acetyl]@N-term:K>`) nowhere
    where core refuses it; both now follow core (case-insensitive, refused). The MaxQuant reader's
    fixed-modification placement is MaxQuant's own convention and is not this rule.
31. **A formula's negative counts keep their sign** (science F3, in core, older than the branch).
    `parse_formula` read `N-1` as one nitrogen, so ProForma's own `[Formula:HN-1O2]` was 28.006 Da heavy
    and `[Formula:H-2S-1]` 66.968 Da; it now reads signed counts (and signed group multipliers) and
    refuses text that is not a formula, which it read in part before (`N-`, `H2O]`, `[13C2]H2N`).
    `Composition.formula`'s own output (`HNO-1`) now reads back. Its only production caller is a
    ProForma `Formula:` modification (`core.sequence.protein`), so what changes is the mass, composition
    and envelope of an imported or hand-written ProForma peptide whose formula has a negative count, and
    a library whose formula text is not a formula is now refused where it was read in part. Search
    spaces (UNIMOD rules only), content ids (of the canonical text) and the bundled data are unaffected.
    `[Formula:H-2S-1]` and `[UNIMOD:368]` remain different identity families (the same molecule spelled
    two ways); left for the canonical key, not done here.
32. **Impossible chemistry is refused once, in core** (science F4). A peptidoform whose modifications
    take more atoms off its chain than it holds (two Cys->Dha on one cysteine) has no mass and no
    composition: `core.sequence.protein._batched` raises `ImpossibleCompositionError` (a `ValueError`),
    so every mass, composition and label computation refuses it, and the families refuse it by that
    error instead of a check of their own. The families compute chemistry only for labelled keys, so an
    unlabelled impossible form still has a family; it has no mass, so it never becomes a query.
33. **An `INFO:` alternative does not hide the modification** (science F5). Of a `|` list (ProForma
    §4.2.10, alternative names of one entity), the parser takes the first entry that is not an `INFO:`
    note (else the first), with its group label: `AC[INFO:x|Oxidation]DEK` read as a bare note before,
    lost its oxidation and, after M17, took a fixed carbamidomethyl in its place.
34. **A cross-link or branch within one chain has no family** (science F2, older). A `#XL` / `#BRANCH`
    group was read as an ambiguity group with each declaration an edit, so
    `PEPK[UNIMOD:1#XL1]TIDEK[UNIMOD:1#XL1]R` (one acetyl's mass, by core) shared a family with two
    acetyls, 42.01 Da heavier; it is now refused (`NoCanonicalKeyError`), as the module docstring said.
    L13's refusal no longer needs its exemption.
35. **A decoy's deletion row is on a protein whose target holds its parent** (boundaries F3). M15's
    comparison ran only where `decoy_of` named a held peptide, so a dangling `decoy_of` (999) with the
    rows moved to `DECOY_B` passed and a subset of A lost the decoy. Where the target protein the decoy
    protein names is held, its sequence must contain the row's parent, whatever `decoy_of` says. A
    dangling `decoy_of` alone (its deletion subset away) is still a record.
36. **The `.dlib` warning compares accession sets** (boundaries F4, execution F4). The forms of a
    sequence agree iff every accession any of them has, all of them have, computed from distinct
    (sequence, form, accession) rows: a `\x1f`-joined list let an accession holding `\x1f` pass for
    two, and a protein row twice under one accession warned of a divergence that was not there. The rows
    written and the whole-process memory are as at `e92ed30` (400,000 peptides on 5 proteins:
    1,274 against 1,278 MB).
37. **A rule names its sites** (boundaries F5). `ModRule` takes a non-empty tuple (or list) of residue
    letters and the four terminal sentinels; a bare string was read one character at a time (`'N-term'`
    placed nothing, `'MK'` two sites) and `()` placed nothing. A fixed rule takes no `max_per_peptide`
    when built directly, as `ModRule.parse` already refused.
38. **Documentation.** Decision 12 says a labelled space main made is rebuilt once (decision 21);
    decision 21 says which earlier spaces are rebuilt; decision 14's "Built:" bullet and the PR C note
    describe the current fingerprint and the whole-table check; decision 26 records whole-process
    memory; massspec's guide says a labelled space's key differs from main's; the third-review test
    file says which four of its failures before were missing symbols.

**Still for the PI**, added: structurally one molecule, different identity families (science F6).
pyro-Glu made from Q (`[UNIMOD:28]-Q…`) and from E (`[UNIMOD:27]-E…`) is one structure,
pyroglutamate; deamidated N against D and deamidated Q against E are near-identical (isoAsp and Asp,
γ-Glu and Glu). They are the same kind of case as the I/L twins (decision 1), and the target-deletion
exclusion uses the same molecule key, so a deletion whose cyclised form is a target's is kept as its own
candidate. Options: normalise pyro-Glu in the molecule key (both spellings one molecule), and decide
whether deamidation is one with its acid (it is not one molecule: isoAsp differs; Codex and the PI to
judge whether a search can tell). Nothing changed here.

**Not done** (noted by the reviewers, outside this round): the charge set's order and repeats change the
stage key without changing the output (a rebuild only); a long parent without a budget costs quadratic
time and memory (budgets count peptidoforms, not residues).

### §2 after the second Claude review of the fourth fix round (2026-12-26)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2b-*.md`)
reviewed `5976ab1`. The chemistry fixes held: an independent oracle agreed on 4,605 cases, 6,800 ordinary
peptidoforms were bit-identical to `e92ed30` in 19 outputs, and the family fingerprint held under every
storage form tried. They found two Medium defects the fourth round made (a rule-site regression and a
sequence joined per row), the ladder and per-site gaps in decision 32, three Low holes, and 15 untested
behaviours. Each is fixed or recorded below, with a test in
`tests/test_search_space_deletions_fifth_review.py`. Overlaid on `5976ab1` (`git archive`), 50 of its 68
cases fail: 48 on behaviour (35 of them one test of 7 forms × 5 ladder entry points; 14 tests in all) and
two on their message only, both marked pins (`5976ab1` refused `@U` as an unknown site, and refused
`AA[UNIMOD:368]DEK` by its whole-chain check); none on a missing symbol. The 18 other marked pins pass
there; they hold the science reviewer's surviving mutants and neighbours of this round's fixes. A mutation
check (`/var/tmp/s2-fix3/probes/mutate.py`, 16 test files) removed each fix and each pinned behaviour in
turn: 36 of 37 mutants are killed, and the one survivor is equivalent (decision 47).

**Decisions**

39. **A rule's sites are one set, and `U` is dropped from UNIMOD's** (boundaries F1, a regression of
    decision 37). Decision 37's check admitted the 20 canonical residues and the terminal sentinels, while
    `_sites_of` gave UNIMOD's sites, which include `U` (selenocysteine) for 8 modifications: 16 parses
    that worked at `e92ed30` were refused, among them `--variable Oxidation@*`, `Carbamidomethyl@*` and
    `Label:2H(4)` (the CLI exited 2). One set (`_RULE_SITES`) is now used by `_site`, `_sites_of` and
    `ModRule`. `U` is **dropped**, not admitted: a span holding any letter outside the 20 is skipped
    (`spans_noncanonical_skipped`), so a `U` site is never placed on, and admitted it would have made
    spurious conflicts between two fixed rules (or two limits) "on residue U". A rule naming `U` is
    refused with that reason. Every UNIMOD entry, in both forms and as either kind, parses to the sites
    UNIMOD lists less `U`; none lists `U` alone. (As built here this was not so: the filter also dropped
    the terminal sites five entries write at position "Anywhere", and the test that "computed them
    independently" used the same filter; both are corrected by decision 53. Since then the one entry a
    rule refuses is UNIMOD:1971, whose listed placement on D takes more hydrogens than D holds, decision
    52.) The
    settings of a space made with `@*` or with a rule from UNIMOD's `U` list no longer hold `U`, so its key
    differs from `e92ed30`'s and `--resume` rebuilds it once (the same peptidoforms).
40. **A rule however made is checked against the vocabulary** (boundaries F4). `check_rule(rule, vocab)`
    (the modification is held, every site is one it lists, shown or hidden, and it links no two residues)
    is called by `ModRule.parse` and by `build_search_space` / `count_search_space` for every rule. A
    directly built rule at a site UNIMOD never lists (Phospho on L) placed nothing without a word.
    (The review's example, Oxidation on K, is listed, hidden, and parses.) `max_per_peptide` is at least 1:
    0 placed nothing without a word, as an empty site list did.
41. **Decision 35 compares distinct pairs, not rows** (boundaries F2, science F1). The check joined each
    target protein's whole sequence onto every decoy deletion row. Load peak memory rose 21–35 % at 300–900
    proteins, linearly in rows × protein length. Now the distinct (accession, parent) pairs are taken
    first, and each accession's sequence is read once. Measured with the reviewer's `scale_load.py` on its
    libraries (one process each, peak RSS of `load_library`): 300 proteins 1,399 MB against 1,375 at
    `e92ed30` and 1,673 at `5976ab1`; 900 proteins 2,655 against 2,593 and 3,445; the check's time
    1.55 s against 1.53 and 2.85. A test holds Arrow's peak allocation of loading one 8,000-residue
    protein's space (9,522 deletion rows; a fresh process, so the peak is the load's, which validates)
    under half of rows × length: 17 MB, against 127 MB at `5976ab1` and 16 MB at `e92ed30`.
42. **Impossible chemistry is one check, per site, and the ladders call it** (boundaries F3, science F2;
    decision 32 extended). `core.sequence.protein.refuse_impossible_composition` compares the atoms
    modifications take off (their negative counts) with what holds them:
    - each residue, against the modifications written on it and the fixed ones landing there:
      `ACC[UNIMOD:368][UNIMOD:368]DEK` (two Cys->Dha on one cysteine) was accepted, its y5 with −1 S;
    - each terminus (its `H` or `OH`) with its terminal residue, against both their modifications (a
      cyclization takes its atoms from the residue): `[Formula:S-1]-ACDEK` takes a sulfur off an alanine;
    - the whole chain, where a modification that takes atoms has no site (an ambiguity group's, an
      unknown position's, a range's or a labile one): `[UNIMOD:368]^2?ACDEK`, `(AC)[Formula:S-2]DEK`.
      Where every such modification has a site, the checks above imply it (the N-terminal group, the
      C-terminal group and the residues between are disjoint and make up the chain).
    `_batched` calls it wherever a modification takes atoms off, and so does the fragment ladder
    (`_prepare_linear_inputs`, under all four ladder functions and `fragment_channels`), which gave ions
    of molecules whose mass was refused. Each site's verdict (its residue and the modifications on it) is
    kept for the batch. Cost, process time per 13-residue row on a loaded machine (`/var/tmp/s2-fix3/probes/`):
    masses as at `5976ab1` within noise (33 against 36 µs with a deamidation, 26 against 33 with an
    oxidation); the ladder's input preparation 2.4 against 2.7 µs unmodified, 8.7 against 7.8 with an
    oxidation, and 18.9 against 6.2 with a deamidation (about +30 % of such a row's whole ladder). A first
    version, which compared the whole chain on every row, tripled the mass of such rows (85 against
    24 µs). A batch still aborts on its first impossible row: the package has no convention for refusing
    one row of a mass batch (an imported library holding one is refused whole, as one with an unknown
    residue is), and the error now names the row (`(item i)`) and the ProForma. (Corrected by the third
    Claude review: the search space *did* make such forms, from rules UNIMOD lists, UNIMOD:1971@D among
    them, and stopped part way; such a rule is now refused before the build, decision 52. The cost figures
    above were not reproduced, and decision 60 replaces them. The per-site model judged a terminal
    residue's own modifications without its terminus, decision 49, and groups and ranges against the chain,
    decision 50.)
43. **`check_family_population(library=)` checks the rows are the library's** (boundaries F5). A subset's
    families stamped with the library's population passed; the table's peptide ids must now equal the
    library's.
44. **Integer text in a family table is its value** (boundaries F6). A hive partition by
    `identity_family` reads back as text (63-bit ids do not fit pyarrow's inferred int32) and was refused.
    Text that casts to int64 is read; any other text, and floats, are refused.
45. **A library peptide is one chain** (science F6, older). `assign_ids` raised `AttributeError` on
    `PEPKTIDE//KR`; it now refuses several chains with a `ValueError`.
46. **A bare group label holds no site** (boundaries, pre-existing). `<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK`
    carried no carbamidomethyl at all (a mass no placement gives, 57.02 Da light), because the bare label
    `C[#g1]` occupied its cysteine. A bare label names another place the group's one modification may be
    and holds none; the modification is counted where it is written, so the composition is that of the
    written placement. Where a group's members are different residues and only some take the fixed
    modification, the mass depends on which member holds the group's modification; the written one is
    taken (for the PI, below). Masses and families of grouped forms with a fixed rule on a member change;
    the ladders refuse groups.
47. **Tests for the last round's untested behaviour** (science F4). Of the 15 surviving mutants the
    reviewer judged real, 11 now have a test (the pins above) and are killed. Four are equivalent, and
    still survive with every test in place: `population_fingerprint`'s int64 cast and dictionary decode
    cannot be reached through a `Library`, which casts its tables to its schema; the families' batch-level
    `except ImpossibleCompositionError: raise` is followed by a row-by-row pass that raises it again; and
    the families' case-insensitive `#XL` / `#BRANCH` test sees labels the ProForma parser has already
    upper-cased (`#xl1` is read as `XL1`), so a lower-case cross-link is refused either way (a test pins
    that).
48. **Documentation.** The fourth round's fails-before count is 34 on behaviour, not 35 (science F5).

**Recorded, not changed**
- Boundaries F7 (hostile edit only): where two proteins share a parent, removing a decoy's `DECOY_A` row and
  pointing `decoy_of` at a missing id is accepted, and `subset_proteins([A])` then keeps the target deletion
  but loses its decoy. It cannot be detected without regenerating the decoys.
- Pre-existing: the ProForma grammar refuses isotope formulas (`[Formula:[13C2][12C-2]H2N]`), which the
  spec allows (§4.2.6). A library saved before decision 31 with a negative-count `Formula:` keeps its
  stored `precursor_mz` while recomputed masses differ, and nothing marks it; no producer of one was
  found (search spaces use UNIMOD only).

**Still for the PI**, added:
- pyro-Glu written on the terminus or on its residue (`[UNIMOD:28]-QPEP…` and `Q[UNIMOD:28]PEP…`; the
  same for `UNIMOD:27` on E) is one molecule, sharing an identity family but with two localization
  families, so a localization competition would treat two spellings of one molecule as positional
  isomers (science F3). One fix is to normalise an N-terminal cyclization onto its residue (or the
  reverse) in the molecule key.
- Decision 46's convention for a group whose members differ in whether a fixed rule applies to them.

### §2 after the third Claude review of the fifth fix round (2026-12-26)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2c-*.md`)
reviewed `8fce7ad`. Decision 46 and the ladder's refusals held on the inputs they named; around them they
found a regression (a terminal residue's own modification judged without its terminus), a rule UNIMOD
lists that the build accepted and then stopped on, group and range sites not used, isotopes folded into
their elements, a cost claim the reviewer could not reproduce, 13 untested behaviours and six Low holes.
Each is fixed or recorded below, with a test in `tests/test_search_space_deletions_sixth_review.py`.
Overlaid on `8fce7ad` (`git archive`), 53 of its 76 cases fail: 51 on behaviour and 2 on their message only
(a group and a fixed terminal modification `8fce7ad` refused by the chain or the terminus alone; both marked
pins); none on a missing symbol. The 23 that pass there are marked pins: the reviewer's surviving mutants,
and neighbours of this round's fixes. Two older tests changed
their messages (decision 49) and three their fingerprint version (decision 58); the fifth review's UNIMOD
rule test now maps terminal "Anywhere" sites by hand and expects UNIMOD:1971's refusal (decision 53).
A mutation check (`/var/tmp/s2-fix4/mutate.py`, 24 test files) removed or bent each new rule in turn:
71 of 72 mutants are killed; the survivor (the fast path never taken, decision 60) changes only time.
The reviewer's own `mutate.py`, re-run on this code: 23 of its 47 patterns no longer exist (the code they
mutated was replaced; each has an analogue in the check above), 19 of the rest are killed, and 5 survive,
all equivalent: the four the reviewer judged so (the alphabet early return, the ladder's memo, the parent
check's early return, library rows as sets), and the build's first `check_rule` pass, which the pass under
the proteins' label states (decision 52) repeats. The reviewer's bit-identity probe (`o3_bitident.py`):
of its 6,000 random forms that take atoms, this tree accepts exactly the 5,978 `8fce7ad` accepts, and its
26 outputs (masses, compositions, ladders, channels, ids, family strings and tables) over them and 20,000
search-space forms are byte-identical to `8fce7ad`'s.

**Decisions**

49. **A terminal residue is judged with its terminal group** (science F1, a regression of decision 42).
    `PEPTIDEGG[UNIMOD:822]` (Gly-loss+Amide, C2H2O2 off a C-terminal glycine and its OH),
    `PEPTIDEG[Formula:O-2]` and `G[Formula:H-4]PEPTIDEK` were refused, while their terminal spellings, the
    same molecules, were not. A modification on the first or last residue is now compared with the
    residue and its terminus (`H` / `OH`) together, with the terminus's own modifications, wherever each
    is written; a one-residue chain is one site with both. The masses are the oracle's (855.397412,
    824.391599, 980.445091) for both spellings, and so are the ladders.
50. **A group or a range is held by its own sites** (boundaries F3, science F6). `(AA)[Formula:S-1]CK`,
    `AA[UNIMOD:368#g1]A[#g1]CK` and `T[UNIMOD:368#g1]K[#g1]MDEK` were accepted because the chain held a
    sulfur no candidate site holds. An ambiguity group's modification is refused only where no member's
    site (with what is placed there) can hold it; a cross-link's or branch's against its members' sites
    pooled; a range's against its residues pooled. The whole chain is still compared whenever any of
    these, an unknown position or a labile modification takes atoms (two groups may each fit on one
    member, `AC[UNIMOD:368#g1][UNIMOD:368#g2]A[#g1][#g2]DEK`). Not checked: an assignment of several
    groups to distinct members (a matching), where each fits alone and the chain holds enough elsewhere.
    The public function refuses several chains and glycans (`NotImplementedError`) and an index out of
    range (`IndexError`, with the masses' message), as the masses do; it raised `AttributeError` and a
    bare `IndexError` (boundaries Info I2).
51. **Heavy atoms are counted apart from light ones** (science F5, older than the branch). A
    modification's composition counts its heavy atoms under their element (`Label:13C(6)` is C−6 13C6,
    which takes nothing), so six 13C on a glycine, two 13C6 on one lysine and four 18O on a carboxyl were
    accepted. `taken_atoms` is now one vector of three parts: what the composition removes (any isotope),
    the light atoms an isotopic substitution makes heavy, and the heavy atoms a modification adds or
    removes; a site holds its atoms, its light atoms and its heavy ones (those of elements a global label
    makes heavy). UNIMOD:1419 (Loss of ammonia (15N), H−3 15N−1) is not a bad entry: its composition is the
    light skeleton by the vocabulary's convention, and it loses a 15N, which an unlabelled chain does not
    have (its mass was 0.997 Da off the composition the package reports). It is refused on an unlabelled
    chain and kept under `<15N>`.
52. **A rule placing what its site cannot hold is refused before the build** (boundaries F1, science F9).
    `check_rule` now places each of a rule's sites on its least molecule (the residue in `G·G`, or the
    terminus beside each residue UNIMOD lists it with) and refuses the rule where that is no molecule,
    with the reason. Alone (`ModRule.parse`, `check_rule(rule)`) a placement passes if it is a molecule
    unlabelled or with every element labelled; `build_search_space` and `count_search_space` check again
    under each label state its proteins have, after the refusals that say more (labels beside isotopic
    substitutions), so `--variable UNIMOD:1419` is refused on a light proteome and built under `<15N>`.
    `SearchSpaceSettings` refuses a terminal rule and a residue rule that together leave no molecule on
    their shared terminal residue (`check_rule_combinations`: Met-loss and Dethiomethyl on the initiator
    methionine). Of UNIMOD's 1,560 entries only UNIMOD:1971 (Unknown:177, Fe3 H−7 O, on D, whose 5 H it
    exceeds) is refused, as `@D`, `@*` and bare; `@E` is kept. 8fce7ad parsed and counted it, and the build
    stopped on its first such peptide. The reviewer's 10,285 terminal pairs (`term_pairs.py`): the 500
    that `8fce7ad` newly refused stay refused (422 are UNIMOD:1971; 63 put a modification on a residue
    Lys-, Arg- or Met-loss removes; 13 are UNIMOD:1355's heterocycle, which takes atoms from the preceding
    residue's backbone, with an ammonia loss, iron or ISD ion; 2 are a C-terminal a-ion beside proline
    oxidations), and 81 more are refused, all UNIMOD:1419 on an unlabelled chain (decision 51); none is
    accepted that `5976ab1` or `8fce7ad` refused. A space an older code built with such a rule is never
    resumed: the rule is refused at parse, before the key is read (`--resume` said "already built" and
    the masses then raised). No key changed for it. *Corrected after the fourth Claude review
    (decisions 65–68): the resume claim held for UNIMOD:1971 only (the proteins are now checked before
    `--resume`); UNIMOD:313 is refused at parse too; the 63 residue-loss pairs are rule sets, the loss
    taking the residue's modifications; and UNIMOD:1971's terminal rules are kept beside the residues that
    hold them.*
53. **UNIMOD's terminal sites written at "Anywhere" are placed** (boundaries F2; decision 39's text
    corrected). Five entries write site `N-term` or `C-term` at position "Anywhere" (298, 811, 1251, 1252,
    2140). Decision 39 dropped them: 298 and 2140 lost a site without a word, 811, 1251 and 1252 were
    refused, and no commit had ever placed them. They now mean that terminus of any peptide, in
    `_sites_of`, `_listed_anywhere` and `Modification.licenses`, and a build places them
    (`…K-[UNIMOD:298]`). The settings of a space made with one change, so `--resume` rebuilds it once.
54. **A rule names its modification by its id** (boundaries F8). `ModRule("Oxidation", ("M",))` passed
    `check_rule` and the build then raised a raw `KeyError`; the limit and fixed-rule checks compare ids,
    so a name was another modification to them. `check_rule` refuses it, naming the id; `ModRule.parse`
    takes names and gives ids.
55. **One ambiguity, one localization family** (boundaries F4, science F2). Decision 46 placed a fixed
    modification on the members a group's modification is not written on, so
    `<[Carbamidomethyl]@C>EMEVTC[Oxidation#g1]SC[#g1]PEK` and `…C[#g1]SC[Oxidation#g1]PEK`, one statement,
    had two localization families. Where every member of a group is a residue of one letter and none
    holds another modification, the families write the group's modification on its first member before
    the fixed rules are expanded; the two writings now have one identity and one localization family.
    Members of different residues, or one holding another modification, change mass with the written
    member and are left as they are (decision 46's question for the PI stands for them). Masses were
    already equal; only the family keys change.
56. **The families refuse what the masses refuse** (boundaries F5, older). They refused impossible
    chemistry only on labelled peptides, through the labels' compositions; unlabelled
    `AC[UNIMOD:368][UNIMOD:368]DEK` and `[Formula:S-1]-ACDEK` got families. `peptide_families` now calls
    the one check on every form whose modifications could fail it (one memo per call; a form whose
    modifications together fit a glycine is skipped by its tokens, unparsed), naming the peptide id. A
    modification unknown to the vocabulary is left to the families' own handling, as before.
57. **A library peptide is one chain, its sequence supplied or not** (boundaries F6). With `sequence=`,
    `assign_ids` took `PEPKTIDE//KR`, `PEPTIDE+ACDEK` and `PEPTIDE//`. A modified sequence with `/` or
    `+` outside brackets is now parsed even when a sequence is supplied, and refused as several chains or
    as invalid; the supplied sequence must then equal the parsed one. Other rows are not parsed (an
    unparsed comparison of every supplied sequence is left out: readers supply sequences for
    modifications written in their own notations).
58. **A population's fingerprint names its peptides** (boundaries F7; family fingerprint v4). A subset's
    families restamped with `population_fingerprint(L)` passed `check_family_population(expected=…)`
    (only `library=` compared ids). The population part is now `<digest>-<ids digest>` (xxh3-128 of the
    sorted canonical peptide ids), and every route checks a table stamped with one holds exactly those
    peptides; a hand-made population's name is held to its own rows only. Integer text is decimal only:
    `"0x10"` was read as 16 (boundaries Info I1). Tables stamped v3 are refused as another version, and
    recomputed.
59. **Smaller fixes.** `[Formula:H-2#g1]` parses as a formula with a group, not a name `Formula:H-2`
    (science F7: the grammar's formula and glycan text now stop at `#`). The ladder functions name the row
    they refuse (`(item i)`), and `fragment_channels` the caller's (`(peptidoforms[i])`), not its
    distinct peptides' (science F8).
60. **Cost** (science F3; decision 42's figures replaced). The check runs on a row only where it could
    fail: where a modification takes an isotope's atoms, or where what all of a row's modifications take
    does not fit a glycine (`fits_every_site`; every site holds a glycine's atoms or more, so one
    deamidation, pyro-Glu or oxidation never runs it). The ladder, whose peptidoforms have no groups,
    ranges or unknown positions, judges each site's own sum instead (a terminus counts with its terminal
    residue), gathered in the loops that already read each modification, with what a modification takes
    and whether it fits alone kept in the same cache entry as its mass. Process time per row (the
    reviewer's `x4_micro.py`: rows of its 207,501-form population with one variable modification, the
    minimum of 7 repetitions):

    | Rows (one variable modification) | masses, µs | ladder (`fragment_ladder_arrays_batch`), µs |
    |---|---|---|
    | CAM only | 3.66 against 5.05 (−28 %) | 27.9 against 27.5 (+2 %) |
    | one oxidation | 6.04 against 13.12 (−54 %) | 28.2 against 26.2 (+8 %) |
    | one deamidation | 7.09 against 14.12 (−50 %) | 35.3 against 31.5 (+12 %) |
    | one pyro-Glu | 6.78 against 12.58 (−46 %) | 18.8 against 17.9 (+5 %) |
    | one phospho | 6.74 against 14.06 (−52 %) | 32.9 against 33.2 (−1 %) |

    Minimum of 5 alternating rounds on one pinned core, this tree against `5976ab1`. The machine was
    shared, and the ladder's figures moved by up to ±8 % between two such runs (the previous run gave
    +7, +2, +9, +3 and +3 %; medians +3, +2, +3, 0 and +5 %); the masses' gain is far outside that. The
    masses are faster because a row no longer builds an atoms-taken vector unless two modifications take
    atoms, and a single one is judged by a flag computed once per modification. Over the whole
    population (the reviewer's `x1_time.py`, three rounds, too noisy for more than a direction: rounds
    of one tree differed by up to 2×), the minimum per row was 13.1 against 20.7 µs of masses and 29.6
    against 30.3 µs of ladder. 8fce7ad ran the whole check on every row with two atom-taking
    modifications (15 % of deamidated rows, 25 % of pyro-Glu rows); the ladder now runs it on none of
    the population's rows, because it judges each site's own sum against a glycine, and the masses on
    the same 15 and 25 %. Decision 42's figures (33 against 36 µs with a deamidation, an oxidation's
    ladder input 8.7 against 7.8) were not reproduced by the reviewer (+40–52 % on deamidated masses and
    ladders) and are replaced by these.

**Recorded, not changed**
- The terminal combinations above are refused as configurations: a space wanting Met-loss and
  Dethiomethyl@M has to be two spaces. Skipping the impossible pairs during enumeration instead is the
  PI's call (below). *Since decisions 65 and 67 a residue loss's pairs are built (the loss takes the
  residue's modifications) and a terminal rule's impossible placements are skipped; a pair impossible
  for another reason is still refused as a configuration.*
- A mixed proteome (labelled and light proteins) with a rule possible under one state only is refused
  whole (decision 52), not placed on the proteins whose state allows it.
- Several ambiguity groups competing for one member are compared with the chain, not matched
  (decision 50).

**Still for the PI**, added:
- UNIMOD:1355 (a five-membered heterocycle formed with the preceding residue's backbone) and similar
  modifications take atoms beside their site; at a peptide's N-terminus there is no preceding residue in
  the peptide, and 13 of its terminal pairs are refused (decision 52). Keep the per-site model for them,
  or let such modifications take from a neighbour?
- Refuse impossible terminal combinations as configurations (now) or skip those pairs in enumeration?
  *Answered for residue losses by the PI's decision (a) of 2026-12-26 (decision 65).*

### §2 after the fourth Claude review (2026-12-26)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2d-*.md`)
reviewed `9eacac0`. The round's named fixes held, and an independent oracle agreed with the per-site
model on 10,000 random forms, apart from the classes below. They found two regressions (a cross-link's
modification written on both ends, and families aborting on a glycan or a charged formula), a
`--resume` claim of decision 52 that was false for UNIMOD:1419, two mass errors in configurations the
round had blessed (UNIMOD:1419 under `<15N>`, and a modification on a residue a residue loss removes),
older label errors, and smaller holes. The PI decided two things the same day:
- **(a)** A residue that a residue loss removes takes its modifications with it: SILAC K8 with Lys-loss,
  R10 with Arg-loss and Met-loss with Oxidation@M get the molecule's mass, and with Oxidation@M fixed
  the Met-loss product itself is built. A modification on a removed residue is never written into a
  form.
- **(b)** SILAC and label-specific behaviour is **experimental; needs SILAC test data**. Where the search
  space or the masses take a label's path, they warn once a run
  (`constellation.core.warnings.ExperimentalWarning`, the category §1.3 adds too, in an identical
  file).

Each finding is fixed or recorded below, with a test in
`tests/test_search_space_deletions_seventh_review.py`. Of its 81 tests, 68 fail on `9eacac0` (counted by machine; one, the warning's,
on the module it adds). The 13 that pass there pin what the fixes keep: the labelled count, two combined labels
kept, the group spelling's refusal, an unknown position kept, the built forms' masses, Lys-loss at its terminus,
the S7–S9 tests, the second spelling of the 1419 molecule, and two spaces without a revision.

**Checks.** The reviewer's oracle (`oracle3.py`, no production import), on 10,000 random forms (seeds 11–14):
every form it calls possible under combined labels is accepted, apart from 44 that put something on a residue a
residue loss removes (decision 65); every refusal it makes is made; the label-combination class (315 rows in
seed 11 at `9eacac0`) is gone, as are the negative-heavy-count, combined-label and no-placement classes. The
masses still differ from it on 29 rows, all a removal from a labelled residue that it prices light and
decision 62 prices heavy. On the reviewer's 6,000-form chemistry population, 5,958 are accepted against 5,978
(the 20 are `[UNIMOD:765]-M[Oxidation]…`); on the 5,958 every one of 26 outputs (masses, compositions,
ladders, channels, ids, families) is byte-identical to `9eacac0`. On the reviewer's 2,432 fuzz-accepted
forms, 2,319 are accepted (the 113 refused are decisions 63 and 65); 21 of 26 outputs are byte-identical, and
the masses differ on 77 rows, every one UNIMOD:1419 under `<15N>` (decision 61) or a removal from a labelled
residue (decision 62). A mutation check of 43 mutants of these fixes kills 40 with the tests; three
survivors, M2 (a residue loss keeping the N-terminal label), M22 (a C-terminal site without its terminus)
and S5 (a pair judged beside a residue never placed), got tests that kill them. Three more are equivalent:
a guarded slot's candidates not dropped from the plan, the walk not pruning a terminus over filled slots
(both are pruning; the forms are filtered on output), and the excess not capped at what a label made heavy
(the per-site check refuses first).

**Decisions**

61. **A heavy atom a modification removes is priced once under a global label** (boundaries F2, science
    F1). UNIMOD:1419 removes a 15N. Under `<15N>` its removal came off the label's count and was priced
    heavy again by the modification's mass, so `<15N>[UNIMOD:1419]-GG` was 0.997035 Da light, its b ions
    too, and a `<15N>` space put its precursor 0.4985 Th low at 2+. The masses now count such atoms back
    into the label's shift (`_batched(lost=…)`), and the ladder leaves them out of a modification's label
    shift. `<15N>[UNIMOD:1419]-GG` is 116.023979; `<15N>[UNIMOD:1419]-CAPTSGGK` 710.276955 with b1 / b2 /
    b7 86.989912 / 159.024061 / 563.184634 (y unchanged); its built precursor 356.145754 at 2+; and
    `<15N>[UNIMOD:1419]-CAGELLSEAFR` and `<15N>[UNIMOD:385]-CAGELLSEAFR`, one molecule, have one mass
    (1190.505213). The labelled counts were right and are unchanged.
62. **A removal from a residue an isotope label made heavy takes heavy atoms** (science F2, older). Where
    a site's modifications remove more atoms of an element than the site holds light, the excess is
    removed heavy, at the label's isotope (`_heavy_excess`, used by the masses, the compositions'
    heavy-atom counts and the ladder): ornithine from heavy arginine,
    `GGGR[Label:13C(6)15N(4)][UNIMOD:372]K`, is 438.260076 (it was 441.257501), and keeps 13C5 15N2.
    Only modifications with a site of their own are counted (written on a residue or a terminus, or a
    fixed declaration's); a group's, a range's, an unknown position's or a labile one's are not. The
    reviewer's two other cases are labels on a residue a loss removes, which decision 65 refuses; the
    forms the search space builds instead have the masses of the residue gone (`GGGRK-[UNIMOD:313]`
    345.176067, `GGGKR-[UNIMOD:1287]` 317.169919).
63. **A label combined with chemistry takes light atoms** (science F3). A modification with a `Label:`
    alias over a skeleton that is not empty makes heavy the light atoms its formula takes: per element,
    its heavy count less what its skeleton adds (UNIMOD's light count where negative). Nine for
    `Label:13C(9)+Phospho`, four for `Label:13C(6)+Acetyl`. `AG[UNIMOD:185]K`, `Y[185][185]GK`,
    `K[Label:13C(6)][UNIMOD:835]GGK`, `AM[1267][1267]K`, `AG[1267]K` and `AR[1006][1006]K` are refused;
    `Y[UNIMOD:185]GK` and `K[UNIMOD:835]GGK` are kept. The rule reaches 17 entries, not the reviewer's 13:
    834 (`Label:2H(4)+Acetyl`), 1370 (`Label:2H(3)+Oxidation`), 2122 and 2123 (`Label:…+TMT6plex` /
    `+TMTpro`, one 15N each) take light atoms by the same reading. Each site holds far more H than they
    take, and the four are refused beside a global label anyway (decision 64), so nothing that was
    possible is refused by them.
64. **One rule for a global label beside an isotope label** (science F7, boundaries F7, older). The
    masses refused `<15N>PEPTIDEK[UNIMOD:188]`, `<15N>L[Label:13C(6)]QNH` and `<18O>K[UNIMOD:835]`; the
    four ladders, `fragment_channels` and the families gave ions and families. All of them now call
    `_refuse_label_with_heavy_modification` (the ladder with a per-batch memo), and the search space
    refuses a `Label:` combination rule beside whole-protein labels with the settings, as it refused an
    isotopic substitution (it stopped part way through the masses before). The families judge a fixed
    declaration as written: the key drops one that lands nowhere, so `<15N><[Label:13C(6)]@K>Y`, which the
    masses refuse, had a family (91 rows of the oracle fuzz's seeds 11 and 12).
65. **A removed residue takes its modifications with it** (the PI's decision (a); boundaries F5).
    `core.sequence.protein.RESIDUE_LOSSES` holds UNIMOD's five residue losses (313 Lys-loss, 765
    Met-loss, 766 Met-loss+Acetyl, 822 Gly-loss+Amide, 1287 Arg-loss: every `<Xxx>-loss` alias of a
    residue). `enumerate_modforms` treats one at a terminus as it treated an N-terminal cyclization, now
    generalised to both ends and both layers (`_Conflict`): a form with the loss carries nothing on the
    residue it removes, a fixed modification there dropped and a variable one never chosen with it, and
    `count_modforms` counts exactly what is built (a DP with two bits a conflict). Random spaces without a
    loss (3,800 cases, three seeds, limits, cyclizations, labels, fixed rules) give byte-identical forms
    to `9eacac0`. `check_rule_combinations` no longer refuses a rule on the residue a loss removes (the 63
    pairs decision 52 refused are rule sets now: Met-loss with Dethiomethyl@M gives `[UNIMOD:765]-MPEP…`
    and `MPEP…` with or without it). A hand-written form that writes a modification on a removed residue,
    or whose fixed declaration lands there, is refused (`ImpossibleCompositionError`, "… which UNIMOD:765
    … removes: a removed residue takes its modifications with it") by the one check, so by the masses,
    the ladders and the families alike: `[UNIMOD:765]-M[UNIMOD:35]PEPTIDEK`,
    `GGGRK[Label:13C(6)15N(2)][UNIMOD:313]`, `GGGKR[Label:13C(6)15N(4)]-[UNIMOD:1287]`,
    `<[UNIMOD:35]@M>[UNIMOD:765]-MPEPTIDEK`. The decision says the form never holds them; refusing a
    form that does is the reading taken here, rather than computing it as though they were absent (the
    reviewer's masses for the two labelled forms are those of the forms the search space builds,
    decision 62). Content ids do not judge chemistry, as for any impossible form (below).
66. **Lys-loss on a residue is refused with the rule to name** (boundaries F6). UNIMOD lists 313 on K
    "Anywhere" and at "Protein C-term", so bare `UNIMOD:313` and `@*` placed it on the lysine and on its
    terminus, which was refused as "rules 'UNIMOD:313' and 'UNIMOD:313' together place …; give them to
    separate search spaces". A residue loss on a residue site is now refused by `check_rule`: "places
    UNIMOD:313 (Loss of Lysine), which removes its residue, on a terminal residue and on its terminus at
    once; name 'UNIMOD:313@Protein C-term'" (`@K`: "on residue K, removing it from a peptide's
    interior"). Decision 52's tally is corrected: of UNIMOD's 1,560 entries, UNIMOD:1971 (`@D`, `@*`,
    bare) and UNIMOD:313 (`@K`, `@*`, bare) are refused at parse.
67. **A terminal rule is refused only where no residue can hold it** (science F8). `UNIMOD:1971@C-term`
    and `@N-term` were refused for aspartate, though possible beside 15 residues. What is refused now: a
    rule on a residue whose least molecule (`G·G`) is impossible; a terminal rule impossible beside every
    residue UNIMOD lists it with. A terminal rule possible beside some is kept, and the build leaves out
    the placements beside the others (`_skipped_placements` → `enumerate_modforms(skip_placements=…)`,
    shared by the count, so count = build: no `…D-[UNIMOD:1971]`). Under several label states a placement
    is left out where it is impossible under any of them (the enumeration is shared by the states).
    `check_rule_combinations` skips the residues a terminal rule is never placed beside.
68. **`--resume` is checked against the proteins first** (boundaries F1). Decision 52's "a space an older
    code built with such a rule is never resumed: the rule is refused at parse" held for UNIMOD:1971 only;
    UNIMOD:1419 is refused only under the proteins' label states, and a light space with it, made by
    older code, was "already built" and its masses then raised. The checks that need the proteins
    (labels, the states' rule checks, the combinations) are now `check_search_space(fastas, settings)`,
    which the build calls and the CLI calls before it takes a finished space.
69. **A cross-link's modification written on both ends counts once** (boundaries F3, a regression of
    decision 50). `AC[UNIMOD:368#XL1]A[UNIMOD:368#XL1]K` was refused; it is one modification, as in the
    masses (`_walk_modrefs`), and has the one-sided spelling's mass (357.20122).
70. **The families: glycans, charged formulas and labile modifications alone** (boundaries F4, science F5
    and F6). A glycan or a charged formula raised out of `peptide_families` (a regression of decision 56)
    and stopped a library's families; they are of no composition the families judge, as before.
    A key whose only modifications are labile (`{Formula:S-1}AAAK`, `{UNIMOD:368}{UNIMOD:368}ACK`,
    `{UNIMOD:1419}V`) was skipped; it is judged now, as the masses judge it.
71. **An unknown position or a labile modification is judged by every site** (science F4). They were
    compared with the chain only, so `[Formula:O-4]?GGGGK` (no site holds four oxygens; the chain holds
    six) was accepted while its group spelling, `G[Formula:O-4#g1]G[#g1]G[#g1]G[#g1]K[#g1]`, was refused.
    Each is now a group over every site of the chain, refused where none holds it; the chain is still
    compared for the joint case.
72. **Smaller fixes.**
    - `fragment_channels` takes the row from the exception (`exc.item`) and renames only the name after
      the form; it rewrote the first `(item i)` of the message, an INFO note's among them (boundaries F8).
    - The terminal predicates (`has_n_term_specificity`, `has_c_term_specificity`,
      `has_only_terminal_specificity`) read an "Anywhere" placement at `N-term` / `C-term` as terminal,
      as `licenses` does (science F10). They read shown placements, and UNIMOD shows none of the five
      entries' (298, 811, 1251, 1252, 2140): their answers for UNIMOD are unchanged (below).
    - `assign_ids` refuses a charge in a peptide's modified sequence (`PEPTIDEK/2`, boundaries I2).
    - The science reviewer's surviving mutants have tests: a C-terminal pair is judged (S7), a glycan's
      text stops at its group label (S8), a supplied sequence is compared (S9).
73. **Label paths warn as experimental** (the PI's decision (b)). `peptide_masses` and the compositions,
    on a batch with a global label or an isotope-label modification, and the search space, with labels
    or an isotope-label rule, warn once a process each (`warn_experimental`): "EXPERIMENTAL; needs SILAC
    test data: …".
74. **A revision for the spaces these change.** `MODE_REVISIONS["residue_chemistry"] = 1`, recorded in
    the key and the metadata of a space whose rules hold a residue loss, a heavy atom's loss under a
    label, or an isotope label beside a rule that takes atoms; such a space made before is rebuilt on
    `--resume` and warned about when read. Every other space keeps its key and its bytes.
75. **Cost** (science F12). Decision 60's table is of one-modification rows; on a realistic population
    the ladder of multi-modification rows costs more. The reviewer's measurement at `9eacac0`, the human
    population (600 SwissProt proteins, 215,513 forms: CAM fixed, Ox M, protein N-term acetyl, pyro-Glu,
    deamidated N), process time per row against `5976ab1`:

    | Rows | masses, µs | ladder arrays, µs |
    |---|---|---|
    | human, deamidated (87,802; often with oxidation, acetyl or pyro-Glu) | 18.07 against 16.27 (+11 %) | 27.30 against 22.70 (+20 %) |

    The ladder runs the whole check on none of these rows; the cost is the per-row fast path on a summed
    vector. This round's fixes against `9eacac0`, on the same population
    (`x1_time.py`, three alternating rounds on one pinned core of a shared machine at load 4–6, the minimum per
    row): masses 12.7 against 10.9 µs over all rows (+17 %) and 22.6 against 19.8 µs on the deamidated (+14 %);
    ladder arrays 28.0 against 25.3 µs over all (+11 %) and 30.8 against 29.1 µs on the deamidated (+6 %).
    Rounds of one tree differed by up to 30 %, so these give a direction only; not yet profiled.

**Recorded, not changed**
- Content ids judge no chemistry: a hand-written form with a modification on a removed residue, like any
  impossible form, gets an id from its spelling, and is refused where its mass, ladder or family is asked
  for. The search space never writes one.
- The terminal predicates read shown placements only. Reading hidden ones too (as `licenses` does, and
  as `ModRule.parse` does for an entry that shows none) would make UNIMOD's five "Anywhere" termini
  terminal there, and change the answer for 231 entries, which the EncyclopeDIA reader's N-terminal
  disambiguation uses; left as it is.
- Boundaries I1 (a hand-made population named like `<32 hex>-<32 hex>` is held to an ids digest), I3
  (`{Glycan:Hex#g1}` drops its group label; `[Formula:#g1]` parses as the name `Formula:`), I4 (a
  vocabulary id without a CV prefix raises `KeyError: 'MyTag:'` at parse, as `register_custom` warns)
  and I5 (several groups competing for one member, decision 50) stand.
- `_heavy_excess` counts only modifications with a site of their own (decision 62).

**Still for the PI**, added (UNIMOD:1355 stays, with the reviewer's examples):
- UNIMOD:1355: `GGGKC[UNIMOD:1355]-[UNIMOD:140]` (a C-terminal azole a-ion) is refused, though taking
  the ring's O from the preceding lysine's carbonyl, as the chemistry does, it is possible;
  `C[UNIMOD:1355]GGGK` and `S[UNIMOD:1355]GGGK` are accepted, though an N-terminal azole has no
  preceding carbonyl in the peptide. Keep the per-site model, or let such modifications take from a
  neighbour?
- A hand-written form with a modification on a removed residue: refused (decision 65), or computed as
  the residue gone and given the id of the form without it?
- SILAC needs labelled test data before any of decisions 61–64 is trusted (decision 73).

### §2 after the fifth Claude review (2026-12-26)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2e-*.md`)
reviewed `400f44c`. Most of the round's named fixes held on their inputs and their neighbours. They found:
- **one regression:** a label and UNIMOD:1419 on one site were priced 0.997 Da light;
- **one class the round left part-built:** a SILAC label and a `Label:` combination on one residue stopped
  the build, and `--resume` kept an older space holding them;
- **two readings that gave one molecule two answers:**
  - a combination made heavy fewer of its residue's atoms than its title names;
  - a combined residue loss under a global label was priced on its net composition;
- **older holes:**
  - phantom ions beside a removed residue;
  - forms with no residue left;
  - a Met-loss form duplicating initiator-Met excision;
  - a residue loss written as a fixed declaration;
  - unneeded rebuilds;
  - ladders that did not warn on label paths.

Each finding is fixed or recorded below, with a test in
`tests/test_search_space_deletions_eighth_review.py`. Of its 100 tests, 79 fail on `400f44c` (counted by
machine, on an archive of `400f44c` with the new file). The 21 that pass there are marked `pin`. They hold:
- the label pairs that share no slot;
- a declared Met-loss alone;
- the revision's other direction;
- the plain residue losses under a label;
- the reviewer's four survivors (E2, E6, L3, W1), which were right at `400f44c`;
- the corrected helper;
- the quiet ladders;
- the unlabelled metadata;
- a Met-loss with no excised twin.

Two tests of the seventh review's file change:
- its `ions()` helper named y ions by bond (`y{p+1}`); it now uses `ion_number` (science F4);
- `UNIMOD:313@Protein C-term` alone no longer carries a revision (decision 78).

`tests/test_search_space_deletions.py`'s main-digest test leaves out the new experimental record, and expects
the `labels` revision for the labelled space.

**Checks.**
- **Mutation.** 19 mutants of these fixes, at least one per fix, are each killed by the new file:
  - the label-pair refusal;
  - the fixed declarations;
  - the narrowed revision, both directions;
  - the chain's take;
  - the split of named removals;
  - the title reading;
  - the dead bonds;
  - the dipeptide conflict and its key;
  - the one-residue licence;
  - the all-removed refusal;
  - the ladder warning;
  - the experimental record;
  - the labels revision;
  - the Met-loss twin, for spans and for deletions;
  - the fixed Met-loss refusal;
  - the excision clause of the revision.

  The reviewer's survivors E2, E6, L3 and W1, applied to this tree, are killed too.
- **The reviewer's fuzz against its oracle** (`f1_labelfuzz.py`, seeds 1–3, 2,500 forms each):
  - **The label + UNIMOD:1419 class is gone.** It had 152, 206 and 189 mass rows at `400f44c`. One row is left
    in seed 3; its 1.003 Da is an acetyl's carbon that the oracle lets a removal take (its convention).
  - **The verdicts are unchanged.**
  - **The other mass rows are the oracle's convention, as the reviewer found.** One to five rows per seed are
    new. Every new row is `K[UNIMOD:835][Formula:C-1]`, where the oracle keeps the old reading of 835 (four C
    heavy) and production now takes the title's six (decision 82). The separate spelling, `K[Label:13C(6)][Acetyl][Formula:C-1]`,
    has production's mass.
- **Self-consistency** (`f2_consist.py`, seeds 1 and 2): batch equals single for masses and natural counts on
  every accepted form.
- **The enumeration against the reviewer's oracle** (`e1_enum.py`, seeds 1 and 2, 400 cases each): no
  disagreement. Seed 2's one `ValueError` is a generated fixed spec with two fixed modifications on one
  terminus; `400f44c` raises it too.
- **Short peptides.** 1,404 rule sets on `M`, `R`, `MR`, `MK` and `MRR` give count = build, no duplicate, no
  form losing every residue, and a mass for every form. Against `400f44c`, 21,696 rule sets on eight peptides
  and three contexts differ only on one- and two-residue peptides, and only by:
  - the forms that lost every residue;
  - on a one-residue peptide, a fixed loss left unplaced;
  - on a dipeptide, a variable N-terminal loss taking the place of a fixed C-terminal one.
- **Bit-identity on the reviewer's chemistry population.** The reviewer's `o3_bitident.py` dumps 26 outputs: masses, the four compositions, the ladders (arrays,
indices, tables), both channel generators, ids and families. It runs over 20,000 search-space forms and the
6,000-form chemistry population, which includes Met-loss, Gly-loss+Amide and label rows.
- **Acceptance:** 5,958 of 6,000 are accepted at both trees, the same forms.
- **Byte-identical to `400f44c`:** 17 of the 26 outputs, including every output on the search-space
  population.
- **What changes, all on the chemistry population:**
  - **Masses, labelled counts and natural counts** differ on 51 rows. Every one is UNIMOD:822 under a label
    whose element it re-prices (decision 79):
    - `<2H>`: −1.006277 on 23 rows;
    - `<15N>` or `<13C><15N>`: −0.997035 on 28 rows.

    Its 93 other rows have no label or a `<13C>`, `<18O>` or `<34S>` label, and are unchanged.
  - **The ladders** (arrays, indices, tables) and both channel generators differ only on Met-loss and
    Gly-loss+Amide rows: the dead bond (decision 83), and the re-priced chain (decision 79).
- **Cross-version keys** (the boundaries reviewer's `keydiff.py`, extended to 45 rule × label sets, at
  `9eacac0`, `400f44c` and head):
  - **The bytes rule holds.** No set keeps its key while any table or the metadata changed, against either
    tree.
  - **Unlabelled spaces the fixes did not change keep `9eacac0`'s key.** These are Met-loss with acetyl and
    excision off, `cam_ox`, `ox` and light 385.
  - **Every labelled space gets a new key**, from its new experimental record (decision 85).
  - **Spaces the fixes changed are revised:**
    - a Met-loss beside excision;
    - a residue loss beside a rule on its residue;
    - 1419 under `<15N>`;
    - 766 / 822 under a label;
    - R10 with ornithine.
  - **Rebuilt though their bytes are unchanged:** against `400f44c` only, three unlabelled sets that
    `400f44c` revised (`metloss_acetyl` and `metloss_ox` with excision off, Lys-loss with acetyl on K).
    `400f44c` is unmerged, and a rebuild is the safe direction.
  - **Revised for chemistry though its tables are unchanged:** `15N_822`, whose FASTA has no
    protein-C-terminal glycine. Its key changes anyway, through its experimental record. The revision is
    decided from the rules and cannot see the proteins.

**Decisions**

76. **A `Label:` combination holds its residue's one isotope slot** (boundaries F1). A combination is an
    isotope label, and a residue holds one: a substitution and a combination on one residue are refused
    with the settings, by `check_rule_combinations`, naming both rules ("rules 'UNIMOD:188@K' and
    'UNIMOD:835@K' both label K: … are isotope labels, and a residue holds one").
    - **Refused:** 188 + 835, 259 + 835, 184 + 185 on Y, 267 + 1006, and 481 + 834 (possible by atoms, and
      built at `400f44c`, but still two labels for one slot).
    - **Not refused:** two substitutions or two combinations on one residue are alternatives in one slot.
    - **When:** the refusal comes when the settings are made, so the CLI refuses on `--resume` before it takes a finished space.
      The test simulates the older build: `400f44c` said "already built" with exit 0.
    - **What is unchanged:** a hand-written form with two labels on one residue is still judged by atoms
      (`K[481][834]`, a D8 lysine, is a molecule).
77. **A residue loss written as a fixed terminal declaration is a remover** (boundaries F2).
    - `core.sequence.protein.removed_residues(peptidoform)` is the one definition of what a form's residue
      losses remove. It covers:
      - losses written at a terminus;
      - a fixed `N-term` / `C-term` declaration that lands (`fixed_mod_on_terminal`);
      - a loss written on a residue.
    - Every check reads it, so `<[UNIMOD:765]@N-term>M[Oxidation]PEPTIDEK` and its two siblings are refused
      everywhere: masses, `precursor_mz`, the four ladders, the compositions, the envelopes, both channel
      generators and the families. At `400f44c` the masses accepted the first, 15.995 Da heavy.
    - `<[UNIMOD:765]@N-term>MPEPTIDEK` is `PEPTIDEK`.
78. **A revision only where the bytes change** (boundaries F3). `_chemistry_revised` now asks whether the
    rules can meet on a site and an element.
    - **What revises a space** (each clause is one change of the fourth or fifth review):
      - a residue loss beside a rule placed on the residue it removes;
      - an isotope label's rule beside a rule taking atoms of an element it makes heavy, on a residue both
        reach. A combination meets a residue rule only from the terminus: on the residue they are
        alternatives in one slot.
      - a heavy atom's loss under a whole-protein label of its element;
      - a combined residue loss under a whole-protein label of an element it adds or keeps;
      - a residue loss where a peptide (or deletion) of one or two residues can be made;
      - a Met-loss beside initiator-Met excision.
    - **The revision number.** `MODE_REVISIONS["residue_chemistry"]` is 2, so a space `400f44c` made that this
      round changes is stale.
    - **What keeps its key.** A space none of these reaches keeps `9eacac0`'s key and gets no "older code"
      warning. Two are tested with their `9eacac0` keys pinned.
    - **The commonest SILAC set gets a new key anyway.** K8 R10 with deamidation has no chemistry revision now,
      but it gets a new key from decision 85's `labels` revision, because its metadata now says it is
      experimental. The PI's bytes rule and the reviewer's "keep its key" conflict here. The bytes rule is
      followed (for the PI to confirm).
79. **A combined residue loss under a global label prices the residue heavy and its chemistry light**
    (boundaries F4).
    - **The fix.** The chain's take of a residue loss is now its whole residue, less the light atoms its
      chemistry adds (`_chain_taken`, in the masses and the ladder). Until now it was the net composition.
    - **UNIMOD:766:**
      - `<13C>[UNIMOD:766]-MPEPTIDEK` = `<13C>[Acetyl]-PEPTIDEK` = 1009.599685. It was +2.00671.
      - `<2H>[UNIMOD:766]-MPEPTIDEK` = `<2H>[Acetyl]-PEPTIDEK` = 1034.873480. It was +2.01255.
      - `<15N>` is unchanged.
    - **UNIMOD:822:** `<15N>PEPTIDEG-[UNIMOD:822]` = `<15N>PEPTIDE-[Amidated]` = 805.355193. It was +0.99703.
      `<13C>` and `<2H>` agree too.
    - **Unchanged:** 765, 313 and 1287 remove exactly their residue.
    - **Ions:** b + y agree with the mass on every form tried.
80. **Acetyl under `<2H>` keeps the net convention** (boundaries F4's note). `[Acetyl]` adds 42.01056 under
    `<2H>` as without it: the H it replaces is counted as a D lost and a light H added, net nothing. The
    replaced amine H is exchangeable, so in solvent it is H anyway. Deamidation under `<15N>` already prices
    the lost N heavy (−0.013019 Da against light), which is right. Not changed; for the PI.
81. **A named heavy removal comes from the label once** (science F1, a regression of decision 62).
    - **The fix.** `_heavy_excess` splits a site's explicit heavy removals (UNIMOD:1419's 15N) out of its
      element removals and takes them from the label-made pool for the heavy counts, at no extra mass. The
      modification's own mass already removes a 15N.
    - **Masses:**
      - `K[Label:15N(2)][UNIMOD:1419]GG` and `[UNIMOD:1419]-K[Label:15N(2)]GG` are 244.118941.
      - `[UNIMOD:1419]-C[Label:15N(1)]GG` is 218.036128, b1 86.989912.
      - `GGR[Label:13C(6)15N(4)][UNIMOD:1419]K` is 408.234251.

      Each was 0.997035 light at `400f44c`.
    - **Heavy counts.** `K[Label:15N(1)][UNIMOD:1419]GG` has heavy N 0 and natural N 3. It had 1 and 2 at both
      trees. Its envelope and isotope channels are those of `K[UNIMOD:385]GG`, the same molecule.
    - **Search spaces are unaffected:** they cannot build these forms (`check_rule` refuses 1419 on light
      proteins).
82. **A combination makes heavy what its title names** (science F2).
    - **The reading.** A `Label:` combination's residue part is read from its title (`Label:13C(6)` of
      `Label:13C(6)+Acetyl`). Its chemistry is light or carries isotopes of its own. Until now it was "heavy
      count less what the skeleton adds".
    - **Entries it changes:** 835, 836, 799, 864, 853, 834, 986, 987, 1004–1007, 2122 and 2123.
    - **Two spellings now agree, in mass and in verdict:**
      - `AK[864][Formula:N-1]GGK` = `AK[259][121][Formula:N-1]GGK` = 566.337549;
      - `AK[835][Formula:C-1]GGK` = its separate spelling = 494.307871;
      - `AR[1005][372]GGK` = `AR[267][36][372]GGK` = 480.307026;
      - `AK[864][864]GGK`, `AK[Label:15N(2)][864]GGK` and `AK[799][799]GGK` are refused, as their separate
        spellings are.
    - **UNIMOD:923** (`Label:13C(4)15N(2)+GG`) is kept on the old reading, as its heavy atoms are probably the
      GG's (`_HEAVY_CHEMISTRY`). For the PI.
83. **No phantom ions, and no form with no residue left** (science F3).
    - **The ladders.** The ladders leave out the bond beside a removed residue: bond 0 for an N-terminal loss,
      bond L−2 for a C-terminal one, NaN there in every ladder. Each form's ions are then its molecule's:
      `[765]-MPEPTIDEK`'s are `PEPTIDEK`'s, `GGGKR-[1287]`'s are `GGGK`'s, `[766]-MPEPK`'s are
      `[Acetyl]-PEPK`'s.
    - **Ion names** still count from the written sequence: the b at bond 1 of `[765]-MPEPTIDEK` is named b2.
      For the PI; not changed.
    - **Refusals.** A form whose losses remove every residue (`[765]-M`, `[765]-MK-[313]`) is refused at every
      entry point ("residue losses remove every residue …, so no peptide is left").
    - **The enumeration never builds one:**
      - a residue loss is not placed on a one-residue peptide;
      - on a dipeptide an N-terminal loss excludes a C-terminal one, and nothing else there. `_Conflict`
        gains `only`, the keys a guarded slot refuses. The count's DP and the build's walk both read it, so
        count = build.

      At `400f44c` a min-length-1 space built `[765]-MR-[1287]`, water.
84. **The surviving mutants have tests** (science F4): E2 (the N-terminus's light H), E6 (the excess on
    its own residue: b4 of `GGGR[13C6 15N4][372]K` 293.161825), L3 (a fixed 1419 at every site) and W1 (a
    global label alone warns). The seventh review's `ions()` helper named y ions `y{p+1}` with `p` the
    bond; it now names them `y{L-1-p}` through `ion_number`.
85. **Label paths are marked everywhere** (F5 of both reviews).
    - **Warnings.** `fragment_ladder`, `fragment_ladders_batch`, `fragment_ladder_arrays_batch`,
      `fragment_ladder_indices_batch` ("fragment ladders") and `fragment_channels` ("fragment channels") warn
      `ExperimentalWarning` once a process on a global label or a modification making a residue's atoms
      heavy.
    - **The record.** A labelled search space records `x.massspec.search_space.experimental`
      (`EXPERIMENTAL_METADATA_KEY`): `what`, `labels` (whole-protein, `target=isotopes`), `rules` (the label
      rules) and `reason`. `MODE_REVISIONS["labels"] = 1`, so a labelled space made before has a new key
      and is rebuilt on `--resume` or warned about when read.
    - **`core/warnings.py`** is unchanged, and byte-identical to §1.3's.
86. **Peptide keys carry no charge** (boundaries F6). The finding: `canonical_peptide_key("PEPTIDEK/2")` gives
    `PEPTIDEK`, and families merge it with `PEPTIDEK`. This is by design and not changed. A peptide is
    charge-naive, and a charge in a peptide's modified sequence is refused where peptides are made
    (`assign_ids`, decision 72).
87. **A Met-loss is not built where initiator-Met excision makes its molecule** (science F7).
    - **The rule.** With excision on, a protein-N-terminal span whose Met-clipped twin is a span too gets no
      Met-loss: `skip_placements` takes `(UNIMOD:765, N-term, M)` for its group, which is kept apart. The
      group key and the count's cache carry the flag, so count = build.
    - **Deletions.** A deletion keeping the Met gets no Met-loss where its clipped sequence is a deletion of
      the twin.
    - **What is kept.** The excised form is kept, as the tables cannot give one peptide row two spellings'
      provenance. A Met-loss whose clipped span is too short to be made is kept, as its only route.
    - **Refused.** A fixed Met-loss with excision on is refused with the settings ("turn excision off … or
      make it variable"): every protein N-terminal span would come twice and none with its Met.
    - **Not changed:** UNIMOD:766 duplicates `[Acetyl]-PEPTIDEK` the same way where an acetyl rule exists.
      For the PI.

**Recorded, not changed**
- Science F6 (cost): the reviewer measured masses +4–8 % against `9eacac0` at steady load, and the ladder
  within noise. Decision 75's +17 % / +11 % was a direction, not a measurement. The masses' extra time is
  `refuse_impossible_composition`'s per-row checks (ablation C).
- Boundaries I1–I4 stand, as recorded:
  - single-member groups and ranges are not counted;
  - an interior residue loss is accepted;
  - a cross-link with different modifications on its ends drops one;
  - `Formula:` on a cross-link's second end.
- The revision is decided from the rules, not the proteins, so a FASTA with no site for a rule can be
  revised though its tables are unchanged (`15N_822`).

**Still for the PI**, added:
- Decision 78: a labelled space gets a new key because its metadata now says it is experimental, which
  rebuilds the commonest SILAC space once. Keep the strict bytes rule, or leave the experimental record
  out of what decides reuse?
- Decision 80: hydrogen that a modification replaces under `<2H>` (net convention, and the replaced H
  exchangeable).
- Decision 82: UNIMOD:923's heavy atoms, the GG's or the lysine's?
- Decision 83: number ions of a residue-loss form from the written sequence (b2 first) or from the
  molecule (b1)?
- Decision 87: UNIMOD:766 beside an acetylated excised twin.
- Dipeptides: a variable N-terminal loss takes the place of a fixed C-terminal one (as a variable
  modification at a terminus replaces a fixed one on a residue it guards).

### §2 after the sixth Claude review (2026-12-26)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2f-*.md`)
reviewed `2c9e0df`. They found:
- **two regressions:**
  - decision 83's dead bonds made `predict_onto` raise for a whole library on any residue-loss form, and the
    Koina assembler kept phantom rows;
  - decision 79 priced UNIMOD:822's amide nitrogen light under ¹⁵N, but that nitrogen is the glycine's;
- **neighbours of fixes:**
  - a residue loss declared fixed on a residue (`<[UNIMOD:765]@M>`) removed nothing;
  - a loss written on an interior residue left duplicate ions;
  - a Met-loss form duplicated the deletion of its Met;
  - decision 87 dropped a Met-loss where a fixed N-terminal modification makes another molecule;
  - on a dipeptide, a variable N-terminal loss displacing a fixed C-terminal one built the kept residue
    without its modifications;
- **two readings of a label:** a light-only `--label` revised and marked a space, and UNIMOD:923 was a label
  to the search space but chemistry to the masses;
- **info:** forms whose molecule is shorter than `min_length`, a refusal naming the wrong terminus, six
  surviving mutants, and the cost.

The session lead decided each fix (decisions 88–99, for the PI to confirm). Each has a test in
`tests/test_search_space_deletions_ninth_review.py`. Of its 64 tests, 50 fail on `2c9e0df` (counted by
machine, on an archive of `2c9e0df` with the new file and an oracle copy of `dead_bonds`, which `2c9e0df`
lacks). The 14 that pass there are marked `pin`:
- the seven `dead_bonds` table rows (a new function, checked against its oracle);
- D2's channel count (right at `2c9e0df`, wrong under the mutant);
- an explicit modification overriding a fixed loss;
- a target Met-loss not yielding to a decoy's route;
- one seed of the random builds;
- 822 under ²H, ¹³C and ¹⁸O (the ¹⁸O row kills C1).

Earlier files that pinned what this round changes:
- `tests/test_search_space_deletions_eighth_review.py`:
  - its key test for residue-loss spaces now expects revision 3 and a new key; a space with no residue
    loss keeps its key (`UNCHANGED_NO_LOSS`);
  - `MODE_REVISIONS["residue_chemistry"]` is 3, and `313` under ¹³C is revised;
  - the 822 rows: ¹⁵N leaves the equality with `[Amidated]` and is 806.352228;
  - the Met-loss without a twin: `[765]-MPEPTK` is absent at `min_length` 6 (its molecule, PEPTK, is too
    short; decision 96) and present at 5.
- `tests/test_search_space_deletions_seventh_review.py`: `UNIMOD:313@Protein C-term` alone is revised again
  (decision 99).

**Checks.**
- **Mutation.** 34 mutants, at least one per fix, among them the reviewer's C1, D2, T2, S8 and S10. 33 are
  killed by the new file. S12 (a heavy atom removed by name ignored in the revision) is equivalent on
  UNIMOD: the only modification removing a heavy atom by name is UNIMOD:1419, whose composition already
  removes an N. Four mutants first survived and got tests: the displaced conflict's inverse (it made
  `MK-[313]` twice), the reported-m/z NaN (the run's `max` hid it), deletions' `min_length`, and a decoy's
  route taking a target's Met-loss.
- **Fails-before**, above.
- **Bit identity** against `2c9e0df` and **cost** against `400f44c`: below.

**Decisions**

88. **Prediction looks ions up by bond, NaN at dead bonds** (boundaries F1, science F6).
    - **The fix.** `Ladders` and `_loss_mz` read a dense ladder (`fragment_ladder_arrays_batch(dense=True)`,
      every grid row, NaN where there is no ion), so a residue-loss form no longer raises "a ladder is
      missing intact ions". `fragment_table` drops a predicted row on a dead bond and counts it
      (`PredictionReport.fragments_on_dead_bonds`). `reported_mz_error_ppm` compares only live ions.
    - **Koina.** `assemble_library` drops such a row too, and counts it (`AssemblyStats.n_dead_bond_fragments`),
      rather than keeping it as a partial-ID row.
    - **Nothing aborts.** A residue-loss precursor never stops `predict_onto` or the `.dlib` export. Tested
      through `predict_onto` with a predictor of every b and y, and through the `.dlib` writer and reader.
    - **`PREDICTION_LAYOUT` is 3**, so a prediction made before is not reused.
89. **A fixed residue loss on a residue removes it** (boundaries F2).
    - `removed_residues` counts a fixed declaration at a residue location (`<[UNIMOD:765]@M>`,
      `<[UNIMOD:313]@K>`) on every residue it lands on, as one written there.
    - **So it is priced or refused as the per-site form is**, at every entry point, families included:
      `<[765]@M>MM`, `<[765]@M><[35]@M>MPEPTIDEK` and `<[313]@K><[1]@K>PEPTIDEK` are refused. Its ladder
      has no phantom ions and equals the written form's.
    - **An explicit modification there overrides the fixed one**, as on any residue (pin).
90. **One molecule, built once, by its physical identity** (boundaries F3; science F3 and F6). This revises
    decision 87.
    - **The rule.** A Met-loss form (`[UNIMOD:765]-M…`) is the molecule its sequence less the methionine is.
      Where other routes of the build make every one of a group's Met-loss molecules (spans, excision's
      included, and deletions: of the Met itself, or of anything), with the same label state, the
      Met-loss spelling is not placed. This holds in the count and the build alike, and the plain spelling
      stands.
    - **Compared exactly.** Routes are compared by the canonical keys of the molecules they make, not by
      their contexts. So under a fixed Acetyl@Protein N-term or TMT@N-term, `[765]-MPEPTIDEK` is another
      molecule than `[Acetyl]-PEPTIDEK` and is built (science F3). A C-terminal context that differs is
      handled the same way.
    - **A target yields only to a target's route**, so no Met-loss becomes a decoy's alone.
    - **Fixed Met-loss with deletions.** A fixed Met-loss is never skipped. Its deletions are compared with
      the targets as the molecules they are, so the deletion `PEPTIDEK` beside `[765]-MPEPTIDEK` is counted
      among `deletions_equal_to_target`.
    - **Tests.** Count = build, and random builds hold no molecule twice: three seeds × four builds of
      residue-loss, acetyl, TMT and deletion rules.
    - **Left.**
      - **A fixed Met-loss target beside a target span of its rest** (`[765]-MR` and `R` at `min_length` 1)
        is one molecule built twice: a fixed rule's forms are never skipped.
      - **One compound dipeptide case under-generates.** With a fixed C-terminal loss, a variable non-loss
        C-terminal modification, a variable modification on the C residue and a variable N-terminal loss,
        `[765]-MK[Acetyl][259]` is not built; its amidated form is. Count = build.

      Both are recorded, not fixed.
91. **Labels** (boundaries F4).
    - **A light-only `--label`** (`X=light`, no isotope) labels nothing. It no longer gets the `labels`
      revision or an experimental record.
    - **UNIMOD:923** (`Label:13C(4)15N(2)+GG`) has one reading everywhere, decided by its UNIMOD
      classification, "Isotopic label". So it is a label: four carbons and two nitrogens of its lysine are
      heavy. `_HEAVY_CHEMISTRY` is gone.
      - Masses, ladders and channels warn on it.
      - `K[188][923]` is refused, as two labels on one lysine.
      - `AK[923][Formula:C-3]GGK` is 542.327594; it was 543.330949.
    - **For the PI.** Read by classification, 853, 885, 2122 and 2123 would move the other way, to
      chemistry. They are left as they are.
92. **UNIMOD:822 keeps its glycine's nitrogen** (science F1, a regression of decision 79).
    - `_chain_taken` takes the glycine less the atoms the loss leaves on the chain (`_LOSS_KEEPS`: 822
      keeps its N, as `-NH-CH2-CO-OH` becomes `-NH2`).
    - **Masses:**
      - `<15N>PEPTIDEG-[822]` is 806.352228; it was 805.355193.
      - `<13C><15N>` is 840.466292.
      - `<2H>` (851.708616), `<13C>` (832.490013) and `<18O>` (826.435378) are unchanged.
    - **Ions.** Its y ions carry the heavy nitrogen.
93. **A displaced fixed C-terminal loss leaves its residue's modifications** (science F2).
    - **The case.** On a dipeptide, a variable N-terminal loss displaces a fixed C-terminal one. The kept
      residue keeps its fixed modification and its variable candidates.
    - **How.** The N→C loss rule is planned first. The C-terminal conflict is not counted, and its inverse
      (the C loss stands unless the N-terminus holds a loss) is.
    - **Masses:**
      - `[765]-MR[267]` is 184.119945 under a fixed `1287@C-term` and `R[267]`;
      - `[765]-MK[259]` is 154.119727;
      - `[765]-MK[Acetyl][259]` is 196.130291.

      At `2c9e0df` these were built light, and the acetyl form not at all. Every form appears once.
94. **The surviving mutants have tests** (science F4).
    - C1: `<18O>PEPTIDEG-[822]`.
    - D2: no loss channel at a dead bond; `fragment_channels` gives 28 for `[765]-MPEPTIDEK`, as for its
      twin.
    - T2: the 923 mass.
    - S8 and S10: the revision of 765 with excision, and of `1287@C-term` at `min_length` 2.
    - S12: equivalent (above).
95. **Dead bonds cover every removed residue** (science F5).
    - **The rule.** `dead_bonds(length, removed)`: bond j gives a fragment only if residue j remains and a
      residue after it does.
    - **Interior losses are covered**, so `PEPM[765]TIDEK` no longer gives b3 and b4 at one m/z. No ladder
      has a duplicate ion.
    - **Loss channels too.** A neutral loss is not placed at a dead bond.
96. **A built molecule meets `min_length`** (boundaries I2).
    - **The rule.** A residue loss is placed only where at least `min_remaining` residues are left
      (`enumerate_modforms` / `count_modforms(min_remaining=)`).
    - **Settings.** The search space passes `min_length` for spans. For deletions it passes
      `min(min_length, min_parent_length − 1)`, a deletion's own floor.
    - **Examples.** `[765]-MAK-[313]` (A) and `[765]-MK` (K) are not built at `min_length` 2. Count = build.
    - **For the PI:** `min_length` now bounds the molecule, not the written span.
97. **Cost.** `_modref_take` caches each modref's take with whether it makes atoms heavy and whether it is a
    residue loss, so the per-row label test and the dead-bond test read the cache. Measured against
    `400f44c` below.
98. **The fixed Met-loss refusal names its rule's sites** (boundaries I3): "is a fixed Met-loss on N-term,
    which UNIMOD places only at a protein's N-terminal methionine; …".
99. **Every residue-loss space is revised** (`MODE_REVISIONS["residue_chemistry"] = 3`).
    - **Why every one.** Decisions 90, 92, 93 and 96 change which residue-loss forms are built or what they
      weigh, and which spaces they touch depends on the proteins.
    - **What it covers.** The revision is decided from the rules, so any residue-loss rule takes it. This
      covers every earlier residue-loss clause.
    - **The cost.** Some spaces get a new key with the same tables, the safe direction of boundaries I1.
      A space with no residue loss keeps its key.

**Bit identity against `2c9e0df`.** The reviewers' oracles, run at both trees:
- **`o3_bitident.py`.** It covers masses, the four compositions, envelopes, the three ladders, both channel
  kinds, keys, ids and families.
  - **The search-space population** (20,000 forms of the human space): identical in every output.
  - **The chemical population** (5,958 accepted forms at both trees, the same set): keys, ids, families,
    compositions and heavy counts are identical.
  - **What changes:** the masses of 28 forms, all UNIMOD:822 under ¹⁵N, each +0.997035 (decision 92). Their
    labelled and natural compositions, ladders (27 forms carry a changed ion), envelopes and channels follow.
- **`p6_named.py`:** only `<15N>` and `<13C><15N>PEPTIDEG-[822]` change, to 806.352228 and 840.466292.
- **`e2_enum.py`** (seeds 1–3, 3,000 cases each): count = build and the oracle's sets agree in every case.
  The 24 refusals are two fixed N-terminal modifications, refused at both trees.
- **`t1_twin.py`** (seeds 1–3, 40 cases each): count = build everywhere. The builds hold no molecule twice;
  `2c9e0df` held 3, 3 and 5.
- **What else changes by design:**
  - residue-loss spaces: decisions 90, 93 and 96, and the new key of decision 99;
  - the keys of light-only-label spaces;
  - UNIMOD:923's atoms and warnings;
  - prediction layout 3.

**Cost against `400f44c`** (decision 97; the reviewer's `x4_time.py`; 215,513 human forms for masses,
30,000 for ladders; one pinned core; best of 5, or 3 for the slow pair; seven alternating rounds, on a
machine other sessions were loading, so single rounds are noisy):

| µs per row | head, median | `400f44c`, median | ratio per round: median (range) |
|---|---|---|---|
| masses | 13.02 | 12.60 | 1.07 (0.93–1.16) |
| natural-abundance compositions | 13.40 | 14.00 | 1.05 (0.87–1.20) |
| ladder, b/y 1+ | 26.14 | 27.21 | 0.98 (0.83–1.14) |
| ladder, 3+ with H2O and NH3 | 94.97 | 95.72 | 0.95 (0.89–1.24) |

The ladders are back within noise of `400f44c`; the reviewer measured +9–21 % (intact) at `2c9e0df`. The
masses are +3 % by the medians and +7 % by the median round's ratio, inside the rounds' spread (−7 to
+16 %). The reviewer found them flat. A difference this small is not resolved on this machine.

**Still for the PI**, added:
- Decision 90: a fixed Met-loss target beside a target span of its rest is built twice. One compound
  dipeptide case under-generates.
- Decision 91: UNIMOD:923 read as a label by its classification. Move 853, 885, 2122 and 2123 to chemistry
  by the same rule?
- Decision 96: `min_length` bounds the molecule, not the written span.

### §2 after the tenth Claude review (2026-12-27)

Two Claude reviewers (boundaries; science and execution; `/var/tmp/ladder-review/claude/s2g-*.md`)
reviewed the ninth fix round at `924c1db`. They found:
- **decision 90's skip was too narrow and too coarse.** It joined only UNIMOD:765 to the molecule it makes, so
  `[766]-M…` stood beside `[Acetyl]-…` (32,829 human protein-N-terminal spans), and 1287, 313 and 822 forms
  beside the shorter span, the deletion of their residue, or `[Amidated]`. Skipping a whole Met-loss group
  also lost the protein that made it (8 molecules of 3,000 human proteins), kept duplicates where only part
  of a group was made elsewhere, and turned a target Met-loss into a deletion with no span. Its fixed form
  stood beside another protein's span of its rest (232 human forms);
- **a fixed residue loss that `min_length` forbids left the residue on** (`MK`, `MSK`, `GGK`, `MAGK`), and
  `[765]-MK[Acetyl][259]` was not built beside a variable Amidated;
- **the deletion floor** let a Met-loss deletion molecule fall below a deletion's own floor;
- **neutral losses** were licensed by a residue a residue loss had removed (`PEPTIDEK-[313]`: 58 ions with
  NH3 and H2O against PEPTIDE's 46);
- **decoys** whose molecule was a target's (15 human pairs, excision off);
- **smaller:** Koina's assembly statistics reported no dead-bond fragments, a light entry beside a label kept
  an old key, `min_remaining` took NaN, and an old prediction's refusal did not name its layout;
- **for the PI:** UNIMOD:923 read as a label (decision 91) refused `PEPK[259][923]R`.

The PI made this the last fix round of §2: what a default or common build can produce is fixed; what is
left under the experimental label warning is listed below. The session lead decided each fix (decisions
100–112, for the PI to confirm). Each has a test in `tests/test_search_space_deletions_tenth_review.py`.

**How `min_length` bounds a space** (stated once; decisions 96, 103 and 106): every molecule the space
holds, written without its residue losses, has at least `min_length` residues, or, for a deletion, at
least `max(min_length, min_parent_length) − 1`. A fixed residue loss that would leave fewer makes no form
of that span or deletion; a variable modification offered at its slot may stand in for it.

**Decisions**

100. **One molecule, one peptide row, with every route's edges** (science F1–F3 and (a), boundaries F2 and
     F6). This replaces decision 90's skip.
     - **The rule.** Every form is filed under the canonical key of the molecule it is: a residue loss is
       written as its residue's absence and what it leaves (765: nothing; 766: an N-terminal Acetyl; 313 and
       1287: nothing; 822: a C-terminal Amidated, but see decision 104). Spans, excised spans and deletions,
       of targets and decoys, all file there, in the count's groups and the build alike.
     - **One row.** A molecule has one peptidoform row. Its spelling is its best route's: a target span's,
       then a target deletion's, then a decoy span's, then a decoy deletion's; then the fewest residues
       removed; then the canonical key. Only the spelling's modification rows are kept.
     - **Every route's edge.** Every span and deletion that makes the molecule keeps its edge, so no protein
       loses a peptide another route spells first (decision 101 records how).
     - **Deletions and decoys** are compared with the targets as molecules: a deletion that is a target's
       molecule is dropped and counted (`deletions_equal_to_target`); I/L twins are judged on the molecules'
       sequences; a peptide-level decoy whose molecule is a target's, or one another set made, is not made.
     - **Measured.** The reviewers' probes find no molecule twice (`t3_dupe.py`: 0 of 150 cases, 65 at
       `924c1db`; `molfuzz`-style random builds in the new test, which held them at `924c1db`), no decoy
       equal to a target on the whole human proteome (`humdec.py`, excision off: none; 16 decoy/target
       pairs at `2c9e0df`), and every protein's claim kept (`g7_attrib.py` on 3,000 human proteins: the 8
       molecules `924c1db` gave one protein have both again; nothing else changes).
101. **An edge says which residue loss leaves its span's peptide** (with decision 100).
     `SPAN_PEPTIDE_EDGE` and `PEPTIDE_DELETION_TABLE` gain nullable `n_loss` / `c_loss`: the span (or the
     parent less the run), less the residue each removes, is the peptide (`[UNIMOD:765]` on `MPEPTIDEK` →
     `PEPTIDEK`). `Library` checks it, as it checks a plain edge's sequence. Null on every edge of a space
     with no residue loss; with them dropped, main's tables are byte-identical. A route spelled through a
     loss the row's spelling cannot express (`[765]-MX` beside `XK-[313]`) is not recorded and is counted
     (`routes_unrecorded`); none occurs on 3,000 human proteins under 765 + 313, or under 765, 766,
     Protein-N-term Acetyl, 1287, 822 and Amidated, with or without excision.
102. **The planned count is an upper bound.** `count_search_space` and the budget count forms as written;
     merging can only reduce them. The build's exact count is `peptidoforms_enumerated`. An exact count
     needs every form's molecule key, which is the build. Tested: planned equals the build's planned and
     is at least its enumerated count, in random builds of every loss.
103. **A fixed residue loss that `min_length` forbids makes no form** (boundaries F1; science (b)).
     - **How.** Its slot is *required*: each form fills it with a variable modification offered there, or
       the span has none. The count is an inclusion–exclusion over the required groups.
     - **Both termini.** Where a loss at each end would leave too little, the plan splits in two: no
       N-terminal loss; or an N-terminal loss and no C-terminal one, a fixed C-terminal loss becoming
       required where the span has more than two residues (on a dipeptide it is displaced, decision 93).
       This replaces rule A, "N excludes C" and the displacement's counting (`_Conflict.counted` is gone).
     - **Examples.** Fixed 765: no `MK` at `min_length` 2, no `MSK` at 3. Fixed 313: no `GGK` at 3; `MAGK`
       gives only `MAGK-[313]` at 3 and nothing at 4. `[765]-MK[Acetyl][259]` is built beside a variable
       Amidated (196.130291).
104. **UNIMOD:822 and Amidated are one molecule where they weigh the same** (with decisions 92 and 100). Its
     amide keeps the glycine's nitrogen and hydrogen; whether a label makes them heavy is measured for each
     label set (`_amide_differs`): under ¹⁵N they differ by 0.997035 and both are built; under ¹³C, ²H or
     ¹⁸O they are one row. 766 equals its Acetyl spelling under every label set.
105. **UNIMOD:923 is chemistry again** (science F6, for the PI; this reverses decision 91). It adds heavy
     GlyGly to a lysine as it is, its classification notwithstanding, so it changes no atom of the chain:
     `PEPK[259][923]R` = 753.419376, `PEPK[188][923]R` = 751.425306, `PEPK[923]R` = 745.405177, with no
     experimental warning and no experimental record. 853, 885, 2122 and 2123 stay labels.
106. **The deletion floor is `max(min_length, min_parent_length) − 1`** (boundaries F3): a deletion's
     residue loss leaves at least that. At (7, 6) the shortest deletion molecule is 6 residues, a Met-loss
     on a 7-residue deletion is built, and none is 5.
107. **Neutral losses see the molecule's residues** (science F4). A residue a residue loss removes licenses
     no loss: its residue and modification triggers are cleared (`_LinearInputs.removed`). `d2_losses.py`:
     0 of 214 forms differ from their molecule written plainly (124 with losses at `924c1db`).
108. **Koina's statistics count dead-bond fragments** (boundaries F4): `AssemblyStats.n_dead_bond_fragments`
     is the report's `fragments_on_dead_bonds`.
109. **Revisions.** `MODE_REVISIONS["residue_chemistry"]` is 4 (decisions 100, 103, 104 and 106 change which
     forms are built); `["labels"]` is 2 (boundaries F5: a light entry beside a label left the experimental
     record, so such a space is rebuilt; and decision 105).
110. **`min_remaining` is an integer ≥ 1** (boundaries F7): a bool, a float (NaN included) or a string is
     refused; NumPy integers are accepted.
111. **A prediction records its layout** (boundaries I2): `x.massspec.prediction.layout`. A library whose
     fragments describe other molecules than the query, predicted at another layout or with none recorded,
     says so and asks for a new prediction.
112. **A regression the fixer's own adversarial pass found.** `g7_attrib.py` on 3,000 human proteins built
     a library that refused itself: an edge's loss was looked up by its row's index after rows out of m/z
     range were dropped, so `MARGKAK`'s edge to `ARGKAK` said no loss. The loss is now looked up by the
     form; tested with and without dropped rows.

**Tests.** `tests/test_search_space_deletions_tenth_review.py` holds 47 tests; 37 fail on
`924c1db` (counted by machine on an archive of it with the new file). The 10 that pass there are marked
`pin`: a decoy Met-loss not a target's molecule, a fixed Met-loss target beside its Met's deletion, 822
beside Amidated under ¹⁵N (two tests), two seeds of the random builds, a modification on the Met-loss rest
(mutant V4), a neutral loss an R licenses, and two TMT ladders (mutant W1). The two of decision 112 fail on
`924c1db` only because its tables lack the columns, so 35 fail there for the defect they test. Earlier files that pinned what this round changes:
- `tests/test_search_space_deletions_ninth_review.py`: its random molecule-twice test now normalises every
  residue loss (it fails on `924c1db`, seed 0); the Met-loss beside its Met's deletion, the deletion's
  minimum, and the target not yielding to a decoy now expect one row per molecule; UNIMOD:923 is chemistry
  (`AK[923][Formula:C-3]GGK` 543.330949) and the revision is 4.
- `tests/test_search_space_deletions_eighth_review.py`: revision 4 and labels 2; enumerated may be fewer
  than planned.
- `tests/test_search_space_deletions.py`: the new edge columns are null without deletions and main's
  digests hold with them dropped; a labelled space has labels revision 2.

**Checks.**
- **Mutation.** 21 mutants of the new lines, all killed: one or more per decision
  (the molecule's 766 and 822 leaves and its index shift, the route ranking, the deletion floor (and the
  reviewer's L3), the decoy's molecule check, I/L collisions by molecule, required slots, the
  inclusion–exclusion's sign, the split's required C slot and its threshold, 923, `min_remaining`'s bool
  check, both neutral-loss trigger masks, Koina's count, the layout record, the labels revision, the edge
  validator's residue check), with the reviewer's V4, L3 and W1 (applied as they wrote W1). V2's mechanism,
  the all-or-nothing skip, is gone; the form it dropped is asserted present. Decision 112's pre-fix code
  fails its test.
- **The reviewers' probes, rerun at this head.** None shows a defect of the kinds reported.
  - Boundaries: `fixedshort.py` and `displace.py` (no form a fixed loss forbids), `metdel.py` (the target
    Met-loss is a target with a span edge, variable and fixed), `ilgone.py` (`[765]-MSEPTLDEK` built for
    A), `delmin.py` (floors as decision 106), `koinalib.py` (`n_dead_bond_fragments` 2 = the report),
    `minrem.py`, `lightkey.py` (labels 2), `humdec.py` on the whole human proteome without excision (no
    molecule twice among 2,525,549 peptides; 191 s, 7.8 GB).
  - Science: `t3_dupe.py` (0 of 150), `t4_testpool.py` (none), `t1_twin.py` (no molecule twice; "count !=
    build" in 23 of 34 cases is decision 102), `d2_losses.py` (0 of 214), `g1_822.py`, `g3_923.py`,
    `g4_compound.py`, `g2_spell.py` (one row per molecule for 765 + Amidated and 766 + Acetyl), `g5_edges.py`
    and `g7_attrib.py` (decision 100's claims; `g7` found decision 112). `e3_enum.py` (3 × 3,000 cases)
    differs from its oracle in 2 cases, both a lone `R` under a fixed 1287: the oracle expects `R`, and
    decision 103 builds nothing, as boundaries F1 asked.
- **Bit identity against `924c1db`** (`o3_bitident.py`, `p9_rowdiff.py`). On the 20,000-form search-space sample and the 5,958-form chemistry
  sample, every output (masses, the four compositions, heavy counts, the three ladders with H2O, NH3 and
  H3PO4, both channel kinds, keys, ids and families, and per form) is byte-identical; the accepted
  chemistry set is the same. Neither sample holds a form whose removed residue licensed a neutral loss or a
  923 beside a SILAC lysine. What changes by design: every search space's `span_peptide` gains two
  columns (null without a residue loss), `peptide_deletions` likewise, residue-loss spaces' rows
  (decisions 100, 103, 104, 106), the ladders of forms like `PEPTIDEK-[313]` with losses, 923 beside a
  label modification, and the keys of decision 109.
- **Cost against `924c1db`** (the reviewer's `x6_build.py`: variable 765, 766, Protein-N-term Acetyl and
  Oxidation; four pinned cores; alternating rounds on a machine other sessions were loading):

  | build | head (s) | `924c1db` (s) | ratio per round | peak RSS |
  |---|---|---|---|---|
  | 3,000 human proteins, 3 rounds | 112.7, 100.7, 93.8 | 103.5, 83.2, 92.7 | 1.09, 1.21, 1.01 | 3.54 against 3.70 GB |
  | 300 proteins with deletions, 2 rounds | 145.8, 141.4 | 149.0, 140.6 | 0.98, 1.01 | 5.76 against 5.86–5.93 GB |

  The 3,000-protein build is about 9 % slower by the median round, inside the rounds' spread; a profile
  puts the new work in every form's molecule key (made once per decoy since this round's own check: it
  had been made three times, 21 s of 174 under the profiler). It holds 487,538 target peptidoforms
  against 493,458, the 766 forms that are their Acetyl spelling now one row each. The deletion build is
  unchanged.

#### Known limits under the experimental warning (§2)

Under labels, nothing a test could show wrong is left: 766, 313, 1287 and 765 weigh as their plain
spellings under ¹³C, ¹⁵N, ²H, ¹⁸O and their combinations, and 822 beside Amidated is decided by mass for
each label set (decision 104). What is left is outside the labels:
- **A route through another loss than its row's spelling is not recorded** (decision 101). Example:
  `[UNIMOD:765]-MX…` from one protein's N-terminus and `X…K-[UNIMOD:313]` from another's C-terminus are
  the one molecule `X…`; the row is spelled through one loss, and the other route's edge cannot say which
  residue leaves which, so that protein's claim is dropped and counted in `routes_unrecorded`. Reach:
  none on 3,000 human proteins under 765 + 313, or 765, 766, Acetyl, 1287, 822 and Amidated, with and
  without excision.
- **The planned count is an upper bound** (decision 102). Example: 765 + 313 on 3,000 human proteins with
  excision plans 344,642 forms and builds 339,761. A budget refuses at the planned count, so a space just
  over its budget by forms that would merge is refused.

**Still for the PI**, added:
- Decision 102: the planned count, and the budget, are an upper bound; the build's count is exact.
- Decision 105: UNIMOD:923 is chemistry again (decision 91 reversed).
- Decision 104: 822 beside Amidated is one row or two by mass, per label set.

#### The PI's decisions of 2026-12-28 (§2): molecular identity, every route, no cap

The PI, reviewing decisions 102 and the deletion competitor (PR C's science F4): the search space is the
mass spectrometrist's prior over the molecules that may be in a sample, so there should be no caps, the
degeneracies should be known (one reference spelling per molecule from its assumed primary route), and
degeneracy is judged on molecular identity, never on composition or mass: I/L twins are different
molecules and are never collapsed in any way. Deletions stay (they are protostar's synthesis products; to
the PI, independent peptides rather than alleles).

113. **A deletion that is a target's molecule is a route of that target.** Until now it was dropped and
     counted. It now has no peptide row of its own; its `PEPTIDE_DELETION_TABLE` rows are written on the
     target's peptide, the target's spelling primary, with the residue loss it was spelled through. A row
     whose deletion, less that loss, is not the target's spelled sequence (a plain `PEPTIDEK` deletion of
     `MPEPTIDEK` beside a target spelled `[UNIMOD:765]-MPEPTIDEK`) cannot say how it makes the row; it is
     left out and counted in `routes_unrecorded`, as decision 101 does for edges.
     `deletions_equal_to_target` counts the deletion molecules recorded so. `Library` no longer refuses a
     peptide both span-made and recorded as a deletion (Codex's second review of §2, M10): a subset
     without the span's protein holds it as a deletion only, which under this rule is so. Families read
     both routes: such a peptide has its own explanation and each parent's, and is not `is_deletion`; its
     parent's other deletions join its identity family, so they are its localization alternatives
     (PR C's science F4: `APPTIDEK`'s localization family holds `APEPTIDK`, both `APEPTIDEK` less an E).
     A peptide-level decoy of such a target carries mirrored deletion rows on its decoy protein, as every
     decoy of a deletion does.
114. **An I/L twin of a target is a peptide of its own.** A deletion was compared with the targets as
     `observable_keys` gives molecules, I and L made one, so `WPEPTLDEK` less W (`PEPTLDEK`) was dropped
     beside the target `PEPTIDEK`. It is now compared as the molecule itself (`observable_keys(...,
     il=False)`: a label changing no atom of the chain is still dropped, being the same molecule), and
     kept. Where I and L were still made one, all decoy-validity or family rules, see the audit below
     (all changed since, decision 117).
115. **No budget by default.** `max_peptidoforms` and `max_precursors` default to None (the CLI's too);
     given, they refuse as before. The counts before and after the build are recorded either way. A
     budget is not in the stage key (it refuses a build or changes nothing of it), so every space's key
     changes once and one made before is rebuilt on `--resume`; main's digests hold with the budget
     fields set back to main's default in the recorded settings.
116. **Revisions.** `MODE_REVISIONS["deletions"]` is 2 (decisions 113 and 114 change which rows and
     provenance a deletion space holds). Families need no version: a library without target deletion rows
     gives the families it gave.

**Where I and L were still made one (audit, for the PI; every row changed since, decision 117).** Every
place the search space and families made I and L one, after decisions 113–116:

| Where | What it does | Class | Changed? |
|---|---|---|---|
| `search_space.py`, deletion vs target (decision 114) | dropped a deletion that was a target's I/L twin | degeneracy filter | **yes**: exact molecule |
| `search_space.py:1604, 1624` (`any_il`) | a decoy protein's deletion equal to any span with I = L is not made | decoy validity | no |
| `search_space.py`, `target_il` / `collides` | a reversed protein's peptide equal to a target's (or a target deletion's) with I = L is dropped as a decoy | decoy validity | no |
| `search_space.py`, `taken` (peptide-level decoys) | a peptide-level decoy is not made where it equals any span, deletion or molecule with I = L | decoy validity | no |
| `decoys.py:285, 303` (`peptide_decoys`) | I/L-twin targets take one permutation, so their decoys are I/L twins; a candidate decoy is checked against `taken` with I = L | decoy validity | no |
| `families.py:580` (`_il_residues` on the molecule) | I/L twins share the molecule token, so they share an identity and a localization family: neither is the other's competitor | family key | no |
| `families.py:517, 588` (`_identity`) | a deletion's parent and deleted residue are written with I = L, so deletions of I/L-twin parents (or of an I and an L) share an explanation and join one family | family key | no |

The decoy rules keep a decoy from being a target's twin in the instrument's eyes (it would match the
target's spectra exactly). The family keys are a scoring choice: two I/L twins are two candidates with
identical fragments, and competition does not set one against the other. Both are left for the PI.

**Tests.** `tests/test_search_space_molecular_identity.py` (7 tests, every one failing on `38a38b0`):
the reviewer's example (`MAGKAPEPTIDEKAPEPTIDKAG`, `MAGKAPEPTLDEKGG`: `APEPTIDK` has the row (APEPTIDEK,
position 7, E) beside its span edge; its family and `APPTIDEK`'s), the decoy's mirrored rows, the I/L-twin
deletion's own row, and no budget by default (settings, CLI, key). Changed pins, each failing on
`38a38b0`: main's digests and keys (`test_search_space_deletions.py`), the deletion equal to a target
(now its route), the revision (2), M10's refusal (now both routes), and the ninth review's Met-loss
beside its Met's deletion.

**Measured** (`/var/tmp/s2-identity/measure/m.py`, the cost table's 300 human proteins with deletions,
variable 765, 766, Protein-N-term Acetyl and Oxidation): 7,482 targets now carry 8,622 deletion routes
(and their decoys mirrored ones: deletion rows 1,423,834 → 1,441,097); 11 I/L-twin deletions are now
peptides (with their 11 decoys, 1,428,105 → 1,428,127 peptides); 6 routes unrecorded (decision 113's
case); `deletions_equal_to_target` 7,510 → 7,499 (the 11 twins); 133.6 → 135.6 s, 5.71 → 5.76 GB.

#### I and L apart everywhere, and the review of decisions 113–116 (2026-12-28)

The PI, on the audit above: "I/L are different amino acids and need to be thought of as such. They will
produce different fragment ions and RTs; any decoy generation should be working from predictions off of a
NN anyway (JChronologer, Koina, or what will be the model built from the revised protostar data)", and,
asked which rules that covers, "Treat I and L apart everywhere": every row of the audit changes, decoy
validity and family keys alike. The same round fixes the High and Medium findings of the two Claude
reviews of `aa9c170` (`/var/tmp/ladder-review/claude/s2id-boundaries.md`, `s2id-science-exec.md`).

117. **I and L are two residues everywhere** (PI). No code in the search space, its decoys or its families
     makes them one any more; `decoys.il_key`, `families._il_residues` and `observable_keys(..., il=)` are
     gone. A decoy whose sequence is a target's I/L twin is made (it gives way only to a target's exact
     sequence); I/L-twin targets get decoys by the method's own rule, each its own (they shared one
     order); a reversed protein's deletion that is a span's I/L twin is made; I/L twins share no family by
     being twins, so two I/L-twin targets are each other's identity competitors and E measures the margin
     between them; a deletion's parent and deleted residue keep I and L, so the deletion of an I and of an
     L are two explanations. **EncyclopeDIA** makes I and L one in its decoy collision test; this departs
     from it. `SEARCH_SPACE_LAYOUT` is 3 (every space with decoys may change); `FAMILY_SCHEME` is
     `family-v3`, so every family id changes.

     | Where (now) | Before | After |
     |---|---|---|
     | `search_space.py:1627` (deletions of a decoy protein's spans) | dropped where equal to any span with I = L (`any_il`) | kept, compared as molecules once made (decision 119) |
     | `search_space.py:1949` (`target_seqs`, `collides`) | a reversed protein's peptide equal to a target's with I = L dropped | dropped only where equal to a target's sequence |
     | `search_space.py:1972` (`taken`) | peptide-level decoys checked with I = L | checked by sequence |
     | `decoys.py:280, 298` (`peptide_decoys`) | one order per I/L class of targets; candidates checked with I = L | one order per target sequence; candidates checked by sequence (since decision 123: one order per I/L class again, and a candidate of its own target's class refused; collisions by sequence) |
     | `families.py:592` (the molecule token) | I and L made one (`_il_residues`) | the molecule as written |
     | `families.py:523, 601` (`_identity`) | parent and deleted residue with I = L | as written |
     | `families.observable_keys` | `il=True` by default | no switch; I and L apart |

118. **A deletion row's residue loss is part of its explanation** (science F1, High). A row records the loss
     through which its parent less the run makes the peptide (`n_loss` / `c_loss`, the tenth review), but
     the families wrote its explanation as (parent, the peptide's edits, `del:X`), so `AEPTMDEK` (the
     target, with the row (`MMAEPTMDEK`, the MM run, M, `UNIMOD:765`)) shared an explanation with
     `MMAEPTDEK`, one methionine heavier, and was set beside it as a localization alternative while its
     true one, `[UNIMOD:765]-MMAEPTDEK`, was an identity competitor. The row's loss is now an edit of the
     explanation, by its accession, as a spelled loss is. A property test holds every identity family to
     one mass on random builds with a variable Met-loss and reverse-protein decoys (6 of 12 fail on
     `aa9c170`).
119. **Routes in a decoy set's own namespace** (boundaries F1, High; science F4). Decisions 113 and 114
     applied to targets only: a reversed protein's deletion equal to any span (I = L) was dropped before
     its forms were made, and a decoy span peptide kept none of its deletion rows. So under reverse-protein
     on human300, 5,054 target peptides were both cut and a deletion against 0 decoys, and `APPTIDEK` and
     `APEPTIDK` were localization alternatives as targets and identity competitors as decoys. A reversed protein's deletion is now kept and compared as a molecule with its own set's decoy
     spans: one that is a decoy span's molecule is a route of that decoy (its rows on the decoy's peptide,
     counted in `decoy_deletions_equal_to_decoy`); one that is a target's sequence is still dropped. Built
     from `reverse(P1)`, the decoys hold P1's targets' routes, `is_deletion` and family structure (test).
     On human300 the decoys now hold 4,661 such peptides and 4,677 routes; the 300 reversed proteins built
     as targets hold 4,669 and 4,685, and the 8 peptides between them are exactly the reversed peptides
     that are a target's sequence (`DRERDR`, `SRSRSR`, ...), which no decoy may be. (Reversal cuts a
     protein elsewhere, so the decoys' count is not the targets' 5,054.) `MODE_REVISIONS["deletions"]`
     is 3.
120. **The rest of the review.**
     - **The population covers what the families read** (boundaries F2, Medium). The families read which
       peptides a span makes and each deletion row's loss; the population fingerprint did not, so a
       protein subset that kept every peptide and deletion row and dropped a span edge passed
       `check_family_population` with other families. It now covers both (where there are deletions);
       `FAMILY_FINGERPRINT_VERSION` 5.
     - **An older space is warned about where families and targets are read** (boundaries F3, Medium):
       `peptide_families` and `targets_from_library` call `check_search_space_layout`, as `subset_proteins`
       and `predict-library` do (a warning, the convention).
     - **`deletions_equal_to_target` counts only routes recorded** (science F2b): a deletion whose every
       route onto the target went unrecorded was counted there too. Its routes are in `routes_unrecorded`.
     - **`--resume` holds a finished space to a budget given** (boundaries F6): a budget is not in the key
       (decision 115), so `--resume --max-precursors 1` on a 662-precursor space said "already built"; it
       now refuses from the recorded counts, as a fresh build does.
     - **0 as a budget** (boundaries F7, Low): documented, not changed. In `SearchSpaceSettings` 0 is a
       budget of none and refuses every build; on the command line `--max-peptidoforms 0` and
       `--max-precursors 0` mean no limit, as they always have.
     - **Tests** (boundaries F4, F5; science F5): the label-equal route (`<34S>APECPTIDEK` under Cys->Dha,
       less its A, onto the light `PECPTIDEK`) has a test, which a mutation of its remap fails; PR C's
       routes test is split so decision 113 and decision 114 are each held alone (C33).

121. **The Claude review of decisions 117–120** (2026-12-28; reports
     `/var/tmp/ladder-review/claude/s2il-{boundaries,science-exec}.md`). No defect in what 865e88c does;
     the findings were tests that passed on wrong code, one order dependence, and documentation.
     - **Tests that held nothing** (boundaries F1 Medium, F2–F4; `tests/test_search_space_il_routes_review.py`
       and the strengthened pair in `test_search_space_il_and_routes.py`, each failing under the mutation
       named): the decoy-set route onto a decoy span of the same molecule in another form, by a label
       (`<34S>APECPTIDEK` less its A onto `PEC[UNIMOD:368]PTIDEK`) and through a Met loss (M8, which
       turned that path off and passed all 851 search-space tests); `--resume` against both budgets at N
       and N−1, beside a fresh build (M10–M12); `decoy_deletions_equal_to_decoy` mirroring the targets'
       count across `build(P)` and `build(reverse P)` (M13); `FAMILY_SCHEME` pinned at `family-v3` (M20).
     - **Decoy sets settled by index** (science F4, Low, also on `aa9c170`): peptide-level sets shared what
       earlier ones took in the order given, so set 0's decoys (the FDR's) changed with an entrapment set
       listed first; they are now settled by index and `counts["decoy_sets"]` listed by set. The CLI
       numbers sets in order, so only the API changes. No stage key changes (the order given stays in the
       settings).
     - **The CLI prints** `decoy_deletions_equal_to_decoy` and `routes_unrecorded` (boundaries F4), both
       already in the manifest.
     - **Documentation:** the reach of unrecorded routes (science F2, below); the search-space module
       docstring, which still said a deletion equal to a target is dropped with I and L made one
       (boundaries F5); the test file's fails-before claim (41 of 50, science F5); `decoys.py`'s citation of
       a plan that does not exist (science F6).
     - **Left for the PI:** science F1 (shuffle-interior decoys of I/L-twin targets are not twins) and F3
       (a decoy that is its own target's I/L twin), with the lead's recommendations; boundaries F6 (stale
       spaces warned, not refused), in the PI list below.

123. **I/L classes in decoy making** (PI, 2026-12-28, on the Claude review of decisions 117–120, science
     F1 and F3; `SEARCH_SPACE_LAYOUT` 4). I and L stay two residues everywhere (decision 117); decoy
     making alone takes a sequence's I/L class (`decoys.il_class`: every I written L), for two rules:
     - **I/L-twin targets get I/L-twin decoys.** A peptide-level set settles each class of target
       sequences with one residue order, the first every member can take, its shuffles seeded by the
       class's first sequence in sorted order (so a target with no twin keeps the decoy it had, and the
       decoys of a space without twins are unchanged). Under decision 117 each twin had its own seeded
       shuffle, so under shuffle-interior (the entrapment method) the decoys lacked the near-identical
       competitor the targets have. Where no order suits every member, each takes the first of the
       class's orders it can, and the class is counted (`counts["decoy_sets"][i]["il_twins_split"]`,
       recorded where non-zero, printed by `massspec search-space`).
     - **A decoy is never its own target's I/L twin.** Reverse-interior of `VALYIAR` is `VAIYLAR`, with the
       target's precursor and every b/y m/z: such a candidate is a collision and gives way, like a
       target's sequence. A decoy may still be *another* target's I/L twin (decision 117).

     Measured on human300 (`Deletions()`, one set of each method; `/var/tmp/s2-pi3/measure.py`, before
     `54a8bd8` and after; of 4,772 target I/L-twin groups):

     | | shuffle-interior before | after | reverse-interior before | after | reverse-c-fixed before | after |
     |---|---|---|---|---|---|---|
     | groups whose decoys are twins | 51 | 4,743 | 4,712 | 4,743 | 4,735 | 4,753 |
     | groups whose decoys are not | 4,696 | 4 | 36 | 4 | 23 | 4 |
     | groups with a member without a decoy | 25 | 25 | 24 | 25 | 14 | 15 |
     | decoys that are their own target's I/L twin | 126 | 0 | 109 | 0 | 42 | 0 |
     | decoys that are another target's I/L twin (reported only) | 310 | 294 | 305 | 304 | 308 | 295 |
     | classes split (`il_twins_split`) | — | 29 | — | 29 | — | 19 |

     What remains split are short, crowded classes (`IQILK` / `LQILK` / `LQLIK`, `KQLIK` / `KQLLK` /
     `KLLIK` / `KLLLK`): every order of a three-residue interior is some target, or some member's own
     twin. Build on human300 under shuffle-interior, one after the other: 85.0 s before, 83.7 s after (a
     class's orders are drawn lazily, as before). Every space with peptide-level decoys whose targets hold
     an I may change, hence the layout. The family fingerprint needs no version: it digests the
     population, decoys included, so a family table of a space made before is refused by its contents.
     Tests: `tests/test_search_space_il_decoys.py` (16) and the twin test of
     `test_search_space_il_and_routes.py` rewritten (it held decision 117's each-its-own rule); 9 of the
     17 fail on `54a8bd8`, each on an assertion (the other 8 are pins: the reversals already gave most
     twins twin decoys, order independence, and the first twin's decoy). Pins changed: the layout (4).

124. **A stale search space is refused everywhere** (PI, 2026-12-28: "require fresh search spaces
     everywhere, its cleaner"; the Claude review of decisions 117–120, boundaries F6). A search space whose
     layout is older than `SEARCH_SPACE_LAYOUT`, or which records an older revision (or none) of a mode it
     was made in (`MODE_REVISIONS`), is refused by every reader with `search_space.StaleSearchSpaceError`
     (a `ValueError`), whose message says to rebuild it (`massspec search-space` with its FASTA files and
     settings; `--resume` rebuilds a stale one in place). Until now `peptide_families`,
     `targets_from_library`, `subset_proteins` and the `predict-library` CLI warned, and `load_library`,
     `save_library`, `subset_precursors`, `with_content_ids`, `predict_onto` and the sweep said nothing.
     - **One check:** `check_search_space_layout(library)` (on `search_space_provenance`, which also takes a
       library's manifest metadata, and `search_space_staleness`), called by `load_library`,
       `save_library`, `subset_proteins`, `subset_precursors`, `with_content_ids`, `peptide_families`,
       `targets_from_library` (so `load_targets`, the `chromatogram extract --targets` path),
       `predict_onto` (after its predictors are checked), the `predict-library` CLI of every backend, and
       `LibraryFragments.from_directory` (the `--fragment-library` path, which streams a prediction's files
       without `load_library`). A library that is no search space (a jar's prediction, a `.dlib`) is not
       judged.
     - **Tables made from a space carry its provenance.** `peptide_families` and `targets_from_library`
       record it in their schema metadata (`SEARCH_SPACE_PROVENANCE_KEY`), and
       `check_table_provenance(table, what)` refuses a table from a stale space in a later process, without
       the space; `compile_queries` checks its targets with it. A table recording none (built by hand, or
       from no search space) is not judged. Family tables made before the record are refused by their
       fingerprint's version: `FAMILY_FINGERPRINT_VERSION` 6.
     - **Judgement call (`load_library(..., allow_stale=True)`):** reading a stale space is refused too,
       unless the caller asks for it; then it is read with a warning, for tooling that only inspects a
       space, and every use of it (subset, families, targets, prediction, writing it) refuses it again.
       Nothing in the package passes it. `massspec search-space --resume` never reads the old space: its
       stage key holds the layout and the revisions, so a stale space fails the key and is rebuilt (the
       resume fixtures of `tests/data/search_space_resume/` are rebuilt this way, and read with
       `allow_stale=True` only to show how they differ).
     - **Competition** refuses a stale space and tables made from one by the same check (PR C, C35).

     Tests: `tests/test_search_space_stale_refused.py` (24: each of 11 readers refuses a stale space and
     passes a current one, `allow_stale`, a non-search-space library); all 11 refusals fail on `54a8bd8`
     (5 took the space without a word, 4 only warned, the sweep's and the fragment library's had no check).
     Warnings pinned before are refusals now (`test_jchronologer_cli.py`,
     `test_search_space_deletions_{second,eighth}_review.py`, `test_search_space_il_and_routes.py`,
     `test_search_space_pre_scoring.py`).

**Not fixed: an unrecorded route still breaks M1** (science F2, Medium; a departure from the brief, which
preferred recording it). With excision off and a variable Met-loss, the target `AEPTMDEK` is spelled
`[UNIMOD:765]-MAEPTMDEK` (its span route ranks first), and its plain deletion route (`AMEPTMDEK` less its
first M) cannot be written: a deletion row says the parent less the run (less the row's loss) *is* the
peptide's spelled sequence, and here the spelling carries a residue the deletion lacks. So `AMEPTDEK`, the
other placement, is the target's identity competitor rather than its localization alternative. Recording
it needs a third kind of row (a loss the *spelling* makes that the route does not) or the families to see
routes the tables do not hold; changing decision 100's spelling order instead would make a deletion spell
a target. The PI has accepted unrecorded routes as long as they are counted ("if the counts are at least
recorded, I think that's fine"); the case is counted in `routes_unrecorded`, and its effect on competition
is this one.

*Its reach, corrected by the Claude review of decisions 117–120 (science F2; decision 121).* It is wider
than the Met-loss case with excision off, and the "6" above was one build's count, not its reach:
- **Met loss with excision off.** Every protein-N-terminal span that starts with a single M has its
  "delete the first M" route unrecorded; M1 breaks wherever such a parent has another M. On human300 with
  a variable UNIMOD:765 only: 500 routes unrecorded and 100 target parents with M1 broken (3 and 0 with
  excision on). In 400 random sets, every M1 break found (189 target, 7 decoy) was this case.
- **C-terminal residue losses, whatever excision is set to.** Lys-loss (UNIMOD:313) and Arg-loss
  (UNIMOD:1287) do the same at the C-terminus: `APEKAMDLK-[UNIMOD:313]` (the molecule `APEKAMDL`) is also
  `APEKAMDLK` less its last K, a route that cannot be written, so `APEAMDLK`, the other placement, is its
  identity competitor. On human300 with excision on and variable 313 and 1287 at Protein C-term: 50
  routes unrecorded and M1 broken for 26 target parents (e.g. `CKDKQAAAK`, `DKQAAAK`).
Every such route is counted in `routes_unrecorded` (now printed by `massspec search-space`, decision 121),
as the PI asked; none of it touches a space without a variable residue loss, which is protostar's.

**For the PI (boundaries F8, Low, not changed):** a span-made target now gains the protein edges of its
deletion routes (`PROTEIN_PEPTIDE_EDGE` is their projection), so a `.dlib` export's `peptidetoprotein`
lists `APEPTIDK` under P1 and P2 though P2 only makes it as a deletion of `APEPTIDEK`, and the export's
deletion warning counts such targets among deletion peptides. The `.dlib` has no field to say which edge
is a deletion route; our own tables do (`SPAN_PEPTIDE_EDGE` against `PEPTIDE_DELETION_TABLE`), so the
recommendation is to leave the export as it is, its warning saying so.

**Measured on human300** (300 human proteins, `Deletions()`, the branch before (`aa9c170`) and after;
`/var/tmp/s2-fix11/h300.py`):

| | reverse-protein before | after | reverse-interior before | after |
|---|---|---|---|---|
| peptides | 940,643 | 940,960 | 944,711 | 944,869 |
| span + deletion peptides, targets / decoys | 5,054 / 0 | 5,054 / 4,661 | 5,054 / 5,052 | 5,054 / 5,053 |
| `deletions_equal_to_target` / `decoy_deletions_equal_to_decoy` | 5,070 / — | 5,070 / 4,677 | 5,070 / — | 5,070 / 0 |
| I/L-twin groups / sharing an identity family | 9,501 / 9,501 | 9,536 / 696 | 9,510 / 9,510 | 9,521 / 695 |
| identity families of several masses | 0 | 0 | 0 | 0 |
| build / families (s) | 90.5 / 19.0 | 93.5 / 19.0 | 74.5 / 19.4 | 75.4 / 19.2 |

The I/L-twin groups that still share a family are all deletions with one explanation, not twins made
one: `GLILISPQNPLG...` less one L is `GILISPQNPLG...` or `GLIISPQNPLG...`, two placements of one deletion,
so one identity family and two localizations (695 of 695 under reverse-interior, by inspection). `routes_unrecorded` is absent from human300's counts:
the measurement has no variable Met-loss.

**Tests.** `tests/test_search_space_il_and_routes.py`: 50 tests, 41 failing on `aa9c170` (the other 9 are
the label route, a pin a mutation fails, and oracle and mass cases that pass there too). Among them an
independent oracle (no production imports; from the science review's `oracle.py`, I and L apart) on 24
random protein sets: one row per molecule, every route recorded, the oracle's identity families (so M1
holds), one composition per family and one molecule per localization. Changed pins: I/L twins two
families (`test_search_space_deletions.py`, `test_search_space_deletions_review.py`), their decoys each
the method's own (`test_massspec_search_readiness.py`), a decoy that is a target's I/L twin made
(`test_search_space_review.py`), the layout (3), the deletions revision (3), the fingerprint version (5),
and `deletions_equal_to_target` (the ninth review's Met-loss tests).

#### Codex's review of §2 at `21b0705` (2026-12-29)

Codex's review (`/var/tmp/ladder-review/codex/s2-review.md`) found five high and five medium defects,
and traced H1–H5 and M1 to one cause: the enumeration, the routes, the families and the decoys each
normalised chemistry their own way.

125. **One physical-molecule key, and the stale guards at the lowest entry points.**
     - **The key** (`search_space._MoleculeKeys`, on `_molecule_trims` / `_effective_losses`): a form's
       residue loss written plainly, each terminus judged on its own (decision 104's labelled UNIMOD:822
       stays written, and no longer keeps an N-terminal Met-loss written beside it), and every global
       label dropped that has no atom of its element left on the chain (`families.observable_keys`, the
       families' own rule). The enumeration files every form under it (`index_of`), so one molecule is
       one row; the routes are reconstructed from it; the families and the decoys use it.
     - **The spelling** is the best route's, ranked `(route kind, residues a loss removes, writes a label
       that changes nothing, canonical key)`: deterministic, so the FASTA's order decides nothing, and a
       label's provenance stays in the edges from the labelled protein's spans. The second deletion
       comparison (a key the enumeration did not use, its owner the FASTA's first) is gone.
     - **Decoys are of molecules.** A peptide-level method acts on each target's molecule and the decoy is
       written plainly (`[UNIMOD:765]-MAIQDEFK`'s decoy is `AFEDQIK`, the twin of `ALQDEFK`'s `AFEDQLK`),
       at the molecule's place on its decoy protein, its modification rows its target's on the residues
       kept, and what a loss leaves (766's acetyl) in the loss's place; a decoy deletion row records the
       losses its target's spelling writes. I/L classes are therefore classes of molecules. Targets are
       settled in the order of their keys and written in the table's (so a space without residue losses
       or labels keeps its bytes: the main-digest test). A candidate whose molecule's sequence is taken
       falls back to the method's next order, as a taken sequence always did; a decoy whose molecule is a
       target's, labels included, is dropped.
     - **Families:** a deletion route's explanation is its parent, the peptide's edits less what each of
       the route's losses leaves, the losses, and the deletion (`families._route_edits`), so UNIMOD:766's
       acetyl is counted once.

     | Finding | Fix | Tests (`tests/test_search_space_codex_molecules.py` unless named) |
     |---|---|---|
     | H1 766's acetyl counted twice in a family | `_route_edits` | `test_h1_a_766_route_counts_its_acetyl_once` |
     | H2 a decoy that is a target through a label with nothing left | the key in decoy settlement | `test_h2_…`, the oracle |
     | H3 `<34S>PEPTIDEK` beside `PEPTIDEK`; deletion owner by FASTA order | the key in `index_of`, ranked spelling, no second comparison | `test_h3_…` (2), the oracle's permutations |
     | H4 a labelled 822 undid an N-terminal Met-loss | `_effective_losses` per terminus | `test_h4_…` |
     | H5 decoy collisions settled in input order | targets in key order, molecules as units | `test_h5_…`, `test_ids_do_not_change_with_the_fasta_order` |
     | M1 I/L classes of written sequences | classes of molecules | `test_m1_twin_molecules_get_twin_decoys` |
     | M2 a subset saved over a finished space kept `_SUCCESS` | `ParquetDirWriter.write` invalidates first; `--resume` holds the tables to the recorded counts (`_not_as_recorded`) | `test_m2_…` (2) |
     | M3 a plan read with stale or other targets | `QueryPlan.from_tables` checks provenance and each identity column row for row | `test_m3_…` (2) |
     | M4 guards above the entry points | `targets_from_precursor_quant` (checks and records), `family_strings`, `check_family_population` (families' own provenance and the library's), `LibraryFragments.from_library`, `build_requests`, `attach_predictions` (both); `load_library` refuses a search-space directory without `manifest.json` | `test_m4_…` (9) |
     | M5 reverse-protein decoys silently lost declared termini | refused with the settings: `reverse-protein` beside `protein_termini` | `test_m5_…_are_refused`; the symmetry without termini, `test_reverse_protein_decoys_are_the_reversed_proteins_targets` (3: plain, terminal modifications, deletions; pins, passing before) |

     **M5 refused (PI, 2026-12-29).** No convention (same positions or mirror) maps a processed terminus
     onto a reversed protein: M5 is an artefact of whole-protein reversal. Reverse-interior (the default,
     EncyclopeDIA's rule) is the preferred strategy precisely because it keeps each peptide's first and
     last residue, so the protease's cleavage residues stay at the decoy's termini (no tryptic, or any
     protease's, cleavage-site bias) and processed termini need no special case: a decoy is made from a
     peptide its target's protein yields. So `reverse-protein` decoys beside declared mature-chain termini
     (`--protein-terminus`, `SearchSpaceSettings.protein_termini`) raise a `ValueError` naming
     reverse-interior and why; `reverse-protein` stays for comparison only. No stored value changes (the
     combination made nothing before that is kept), so `reverse_protein` stays at revision 1.

     **The oracle** (`test_the_build_is_the_molecule_oracles`, 6 seeds × 3 FASTA orders, 18 builds; an
     independent molecule function: a loss written plainly where the mass allows, a label dropped where it
     changes no mass). Each seed's five proteins hold the same chains twice (one protein without its
     initiator M and unlabelled; a single-span protein without its M under the same label), so Met-loss
     molecules, 34S peptides with no sulfur and 822 forms meet plain spans: 173 forms, 28 each through 765
     and 766, 36 through 822 (17 under 15N), 12 with an N- and a C-terminal loss on one peptide, 17 labelled
     34S with no sulfur left. All 519 span routes the oracle expects are recorded (0 unrecorded), one row
     per molecule, no decoy a target's molecule, and every FASTA order gives the same rows, edges,
     deletion rows, population fingerprint and families; on `21b0705` all six seeds fail (two rows of one
     molecule). A deletion run over the six orders of three proteins with 765/766/822 and 34S/15N labels
     gives one population. Codex's own oracle (24 random sets, deletions, oxidation, reverse-protein)
     matches all 4,183 of its routes; its last case, reverse-protein beside a declared terminus, is now
     refused.

     **Fails before:** 26 of the file's 32 tests fail on `21b0705`; the 6 that pass are pins (the three
     reverse-protein symmetry cases, `attach_predictions` with a stale source, which `subset_precursors`
     refused already, the deletion permutations and the id test). Codex's probes (`family.py`,
     `labels.py`, `loss.py`, `check.py`, `resume.py`, `oracle.py`) each show its finding fixed.

     **Revisions:** `MODE_REVISIONS` `residue_chemistry` 5, `labels` 3 (4 on PR C, whose merge of PR B had
     made it 3 already; so a labelled space either branch made before is rebuilt); `SEARCH_SPACE_LAYOUT` stays 4,
     `deletions` 3 and `reverse_protein` 1 (a space without a residue loss or a global label keeps its
     bytes, held by the main digests); `FAMILY_FINGERPRINT_VERSION` stays 6
     (a family table records its space's provenance, and one of a space these revisions make stale is
     refused by it). Pins changed: the revisions (`test_search_space_deletions{,_eighth_review,
     _ninth_review,_tenth_review}.py`), and two label tests that held `<34S>PEPTIDEK` (or a
     34S deletion) as a row beside its light molecule now hold one row
     (`test_search_space_deletions_review.py`, `test_search_space_deletions_second_review.py`).

     **Measured on human300** (`Deletions()`, one set; `/var/tmp/s2-pi3/measure.py` on `21b0705` and after,
     one build at a time). Default rules (no residue loss, no label): the same 472,534 targets and the same decoy
     counts under every method, the I/L counts unchanged (reverse-interior / shuffle-interior /
     reverse-c-fixed: 4 / 4 / 4 twin groups whose decoys are not twins, 0 own-twin decoys, 29 / 29 / 19 classes
     split); reverse-interior builds in 72.5 s before and 75.1 s after (shuffle-interior 95.4 s, reverse-c-fixed
     81.5 s after). With variable UNIMOD:765 and 766 at Protein N-term and excision off
     (`/var/tmp/s2-codexfix/loss_measure.py`): 94.5 s before, 83.6 s after; 479,072 decoys before and
     479,090 after, of which 13,957 were spelled through a loss before and none after; 0 own-twin decoys,
     29 classes split, 500 routes unrecorded (decision 121's count) before and after.

#### The Claude review of decision 125 (2026-12-29)

A Claude review of `21b0705..4c35f39` (`/var/tmp/ladder-review/claude/s2-d125.md`, probes in
`/var/tmp/claude-review/s2-d125/probes/`) found one high, two medium and three low defects. Its
independent oracle found the molecule key sound on about 400 random builds; the defects are where a
target's spelling and its decoy's had come apart.

126. **Every row written as its molecule; reverse-protein refused beside excision and residue losses.**
     - **H-1, M-1, L-1: a target is written as its molecule, as its decoy is.** Decision 125 wrote a
       decoy as its target's molecule but kept the target's spelling through its residue loss, so the
       two were written differently: JChronologer refused `[UNIMOD:766]-MSEPTIDEK` and
       `[UNIMOD:765]-MPEPTIDEGAAGR` (`unsupported_modification`) and kept their plainly written decoys
       (3 targets dropped, 0 decoys; 13,964 targets spelled through a loss on human300 with 765 and
       766), and the positional isomers `[UNIMOD:766]-MSEPTIDEK` and `SEPTIDEK[UNIMOD:1]` were two
       families of one while their decoys were one family of two. Now the enumeration writes every form
       as its molecule (`_residue_loss_molecule`, each terminus by its own rule) and keeps the loss on the
       edge or deletion row of each route that takes it (`SPAN_PEPTIDE_EDGE.n_loss` / `c_loss`,
       `PEPTIDE_DELETION_TABLE.n_loss` / `c_loss`), so every route is still recorded. Its modification
       rows are placed on the molecule (`_placed_on_molecule`: a residue's at its place, a loss's as what
       it leaves, under the loss's rule). The spelling's rank is `(route kind, writes a label that
       changes nothing, canonical key)`, which also fixes L-1 (the light protein's Met-loss molecule had
       been written `<34S>[UNIMOD:765]-MPEPTIDEK`, since `<` sorts before `[`). A labelled UNIMOD:822
       that makes another molecule (under 15N, decision 104) stays written. Decoys need no trims or
       moved rows now: `_molecule_trims` and `_with_spelled` are gone. The routes decision 121 counted as
       unrecorded (a deletion or a loss beside a target spelled through another loss) are recorded:
       `routes_unrecorded` 500 → 0 on human300. The counter and its CLI line stay, for a route that
       cannot be written.
     - **M-2: reverse-protein refused beside initiator-Met excision and residue-loss rules.** Excision
       (on by default in `Digestion()`) and a residue loss make a target without its terminal residue
       that the reversed protein has no counterpart of (`MPEPTIDEK` and `PEPTIDEK`, but only
       `EDITPEPM`: 6 targets, 4 decoys). By the PI's rule for M5 (refuse reverse-protein's edge cases,
       do not engineer conventions; reverse-interior is preferred), `SearchSpaceSettings` refuses
       `reverse-protein` beside `excise_initiator_met=True` (the message names
       `Digestion(excise_initiator_met=False)` and `--no-initiator-met-excision`) and beside any rule
       of `RESIDUE_LOSSES` (765, 766, 313, 822, 1287), each named, as beside declared termini, with
       reverse-interior recommended and why.
     - **L-2:** every peptide's modification rows are its spelling (the test the review asked for, with
       loss-made molecules carrying Oxidation, labelled and not, with deletions); the mutant that left
       residue rows at the loss spelling's positions, which passed all of decision 125's tests, is
       killed.
     - **L-3:** a directory holding a search space's spans, edges or deletion rows whose `manifest.json`
       has no search-space record (deleted, or the metadata emptied) is refused as one without
       `manifest.json` is (`io._refuse_a_space_without_its_record`). No producer writes spans without
       the record: only `build_search_space` makes spans, and the subsets and `with_content_ids` keep
       its metadata. A library made by hand with span tables and saved is refused on reading too
       (`test_massspec_library_provenance.py::test_parquet_dir_round_trip` now stamps a record, and
       checks the bare one is refused): fail-closed, since such a directory cannot say it is current.

     | Finding | Fix | Tests (`tests/test_search_space_d126.py`) |
     |---|---|---|
     | H-1 a predictor dropped loss-spelled targets, kept their decoys | rows written as molecules | `test_h1_a_predictor_refuses_a_target_and_its_decoy_together` (JChronologer's real tokenizer, `FakeBundle`), `test_h1_no_row_is_written_through_a_residue_loss` (5 losses × 3 methods), `test_h1_a_labelled_822_stays_written` (pin) |
     | M-1 families of different shapes | the same | `test_m1_targets_and_decoys_have_families_of_the_same_sizes` |
     | M-2 reverse-protein beside excision or a residue loss | refused with the settings | `test_m2_…_refused_…` (4), `test_m2_reverse_protein_without_excision_is_built_and_symmetric` (pin) |
     | L-1 a label that changes nothing written through a loss | the rank | `test_l1_…` (2 FASTA orders) |
     | L-2 decoy modification rows untested | — | `test_l2_every_peptides_modification_rows_are_its_spelling` (6 seeds) |
     | L-3 a manifest without its record accepted | refused | `test_l3_…` (2), a current bundle read (pin) |

     **Fails before:** 31 of the file's 34 tests fail on `4c35f39`; the 3 that pass are pins (the
     labelled 822, reverse-protein without excision, a current bundle read). The L-2 tests fail there on
     their check that a loss-made molecule carries its oxidation on a route (rows spelled through the
     loss had none to check); their row check passes on `4c35f39`, whose rows were right. Mutants, each
     killed by the file: the spelling through the loss, no position shift (killed by the L-2 test
     alone), no leaving written for a loss, no label rank, no excision refusal, no loss refusal, and the
     manifest check alone. The review's oracles (`p7_oracle.py`, `p8_oracle2.py`) on 220 random builds
     (reverse-interior 80, shuffle-interior 40, reverse-c-fixed 40, two sets 60, three FASTA orders
     each): 0 defects; their reverse-protein runs with residue losses are now refused. The probes:
     `p16_predict.py` 0 targets and 0 decoys dropped (3 and 0 before); `p10_famsym.py` targets and
     decoys of one family shape; `p5_labeltie.py` `PEPTIDEK` and `PEDITPEK` with no label row;
     `p14_rpexc.py` refused; `p13_manifest.py` all four variants refused.

     **Revisions:** `MODE_REVISIONS` `residue_chemistry` 6 (every space with a residue loss changes its
     rows) and `reverse_protein` 2 (a reverse-protein space made with excision is no longer buildable,
     and every one is rebuilt or refused); `SEARCH_SPACE_LAYOUT` stays 4, `labels` 3, `deletions` 3 and
     `FAMILY_FINGERPRINT_VERSION` 6 (a family table records its space's provenance, and these revisions
     make an older one stale). Pins changed, each now asking for the molecule and its route's loss
     (`tests/_search_space_routes.loss_routes`) where it asked for a loss spelling:
     `test_search_space_deletions{,_second_review,_seventh_review,_eighth_review,_ninth_review,
     _tenth_review}.py`, `test_search_space_il_and_routes.py`, `test_search_space_il_routes_review.py`,
     `test_search_space_codex_molecules.py`, `test_search_space.py`, `test_search_space_pre_scoring.py`,
     `test_massspec_library_provenance.py`.
     The reverse-protein baseline of `test_search_space_deletions.py` is built without excision, its
     digests main's (`7a7674b`) for that configuration. Two prediction tests that counted the dead bonds
     of a loss-spelled search-space row now find none (a search space has no such row), and Koina's
     dead-bond count is tested on a library written through the loss by hand. Unrecorded-route tests
     now find the routes recorded; the reverse-protein tests with a Met-loss now expect the refusal.

     **Measured on human300** (`Deletions()`, reverse-interior; one build at a time,
     `/var/tmp/s2-d126/{measure,loss_measure}.py`). Default rules: 78.1 s on `4c35f39`, 74.3 s after,
     the same 472,534 targets and 472,321 decoys and the same I/L counts. Variable UNIMOD:765 and 766,
     excision off: 80.4 s before and after, the same 479,090 decoys; targets spelled through a loss
     13,964 → 0; `routes_unrecorded` 500 → 0.

#### Confirmed by the PI, 2026-12-28

The PI accepted, as documented where each is decided:
- **§2:** decision 102 (the planned count, and so a budget, is an upper bound; the build's count is
  exact); decision 104 (UNIMOD:822 and Amidated one row or two by mass, per label set); decision 105
  (UNIMOD:923 is chemistry, decision 91 reversed); the build about 9 % slower on 3,000 proteins (the tenth
  review's cost table).
- **§1.3:** decision 89 (a fragment's own H₂O / NH₃ losses an option, off by default); decisions 63 and 68
  (a heavier isotope's lighter forms, ⁸²Se and ⁵⁷Fe, and S-1) and the refusal of a depleted global label
  (`<12C>`), all deferred to the isotope-reweighting follow-up (an enrichment as a per-site reweighting of
  natural abundance); decision 59's routes the guards cannot see, accepted as they stand.
- **PR C's merge of §2 and §1.3:** a label naming atoms its residue lacks is refused; TMT's experimental
  mark (the sweep's, not core's) and the two experimental-warning helpers are left as they are, for the
  reweighting follow-up.
- **Today's decisions:** no budget by default (decision 115); every route to a molecule recorded, one
  reference spelling from the primary route (decision 113); unrecorded routes acceptable as long as they
  are counted; I and L two residues everywhere (decision 117).
- **On the Claude review of decisions 117–120 (science F1, F3; boundaries F6):** I/L-twin targets get
  I/L-twin decoys, and a decoy that is its own target's I/L twin is a collision (decision 123); a
  stale search space is refused everywhere, not only by competition ("require fresh search spaces
  everywhere, its cleaner"; decision 124, and PR C's C35).

**Answered by the PI (2026-12-28): refuse everywhere** (decision 124; and C35 for competition). The
question, from the Claude review of decisions 117–120, boundaries F6: a space of an older layout or
deletions revision was warned about, never refused, by `peptide_families`, `targets_from_library` and
`subset_proteins`, and was silent through `load_library`, `subset_precursors`, `with_content_ids`,
`save_library` and `predict_onto` (the `predict-library` CLI warned); `compete` did not check it at all,
so targets and families saved over a stale space and competed in a later process were not warned about,
though such a space's decoys lack I/L twins and decoy routes. Every reader now refuses one, competition
included (§2 decision 124; §3.10, C35).

## 3. The E scorer

A port of the prototype, held to it by parity (§6.1), with departures decided above: eligibility is
§1.2's, the offset is fitted per run, and the fit's objective is made exact. Parity and production are
kept as two named configurations, never mixed in one comparison.

### 3.1 The model

For ion i of class c, with residual error e, intensity I and within-scan percentile r (§1.4):
- **The error.** Raw error x = 10⁶·(m_obs − m_theo)/m_theo, in ppm.
  - **Production:** e = x − μ_run (§3.2), and e ~ N(0, σ(I)) for a real match.
  - **Parity:** e = x − offset_grid(RT) as the prototype supplies it, and e ~ N(μ_mode, σ(I)).
- **present:** matched with probability π_{c,g} = sigmoid(a_c + β_g); error as above; percentile
  ~ f_R(r). Otherwise a chance point may sit in the window with probability q.
- **absent:** a chance point with probability q; error uniform on ±W; percentile ~ f_N(r).
- **q = 1 − exp(−κ_c·λ)**, with λ = −ln(1 − (h + 0.5)/41) · W/20 from the ion's chance count h
  (§1.5), and κ_c a per-class factor fitted on null queries, which absorbs fragments shared across
  peptides (y1 of every …K peptide is the same ion).
- **LLR:** matched, log[π·N(e)·f_R(r) + (1−π)·q·U·f_N(r)] − log[q·U·f_N(r)] with U = 1/(2W);
  unmatched, log(1 − π); outside the scan's acquired m/z range, 0 (a missing range counts as inside, as
  in the prototype). **E = Σ LLR / ln 10** over the ladder.
- **Selecting a point.** From the cell's ragged candidates (§1.5): in production, the nearest after the
  offset correction, then the ±W test; in parity, the nearest on the raw error, ties to the lower m/z,
  then the ±W test on the corrected error (among points of one m/z, the last below the theoretical m/z
  or the first above it, as the pilot's `searchsorted`; D18). A setting that sums the likelihood over
  every candidate within ±W is deferred until a multiplicity model exists (D25). Two ions that select
  one point (by point id) are each counted, as in the prototype, and both flagged, matched or not (D24).
- **Ions: a ladder preset**, `ChannelSettings.for_ladder()` (new), not `for_scoring()`. `for_scoring()`
  drops fragments below 200 Th and within ±10 Th of the precursor and keeps a library's top 10, which
  loses y1 of a K-terminal peptide near 147 Th even in a scan starting at 100 Th. The ladder preset is
  the pilot's: every loss-free b and y ion, b1 and y1 included, no precursor ion, no floor, no
  exclusion, no top-N, at fragment charge `min(2, max(1, z − 1))` (a 2+ precursor gets 1+ fragments
  only).
- **Constants:** q clipped to [1e-4, 0.98], π to [1e-3, 0.98]. f_R and f_N are 10-bin percentile
  histograms with a pseudocount of 1e-3 × total. σ(I) is free in 11 bins of log10 I, edges 2.5 to 7.0
  in steps of 0.5.
- **Classes:** terminal basic residue × b/y × fragment charge × precursor charge (1..5+; 6 clipped to
  5) × position = 360. Terminal basic residue: C-terminal K/R, else N-terminal K/R, else neither.
  Position: ion 1, ion 2, then quarters of n/L (n the ion number from its own terminus, L the length),
  **right-closed**, as the pilot's `searchsorted` makes them: ion 3 of 12 (n/L = 0.25) is in the first
  quarter.
- **Known limits, not fixed here:** ions are treated as independent; π is a class average, so
  non-tryptic pools (AspN, HLA) lose ions to it. A detectability model is out of scope for
  Constellation for now; protostar's ledger #26 makes it a condition for promoting E beyond
  proposals.

### 3.2 The fit

Per fragmentation mode (§1.1), cross-fitted across two folds. **Folds are grouped by pool**, as the
pilot's are: the caller gives a grouping key (protostar's pool), and the fold is a content hash of the
key (xxh64). Hashing acquisitions instead would put replicates of one pool in both folds and measure a
different generalization. Transfer across pools is claimed only with pool-held-out results, and
run-held-out results are reported beside them where both are measured.

**Two sweeps per run in production.** As μ moves, the selected point and ±W membership can change, so
one persisted nearest row cannot be refitted. A **fitting sweep** over the training and null queries
writes ion rows with every candidate within R (raw errors, point ids) and shadow counts for every
in-range cell; μ_run and the mode parameters are fitted on those rows; a **scoring sweep** then scores
with μ_run known. The scoring output's stage key includes the fitting sweep's key, so a score is never
reused under another offset.

1. **Mixture EM** over training ions, real against chance, with per-class mixing weights λ_c
   (360, with the pilot's pseudocounts, +1 / +2), μ, σ in 11 bins and f_R in 10 bins. Start λ_c = 0.5,
   μ = 0, σ = 3, f_R uniform; σ² clipped to [0.25, 100].
   - **Parity** reproduces the pilot's updates exactly, including its μ, which is the
     responsibility-weighted mean of errors, not weighted by 1/σ², and its f_R estimate. With unequal σ
     that update is not an M-step and can lower the likelihood (errors 0 and 8 ppm at widths 1 and 4:
     the optimum is 8/17 ppm, the pilot's update gives 4), so parity makes no monotonicity claim. Sixty
     iterations, as the pilot.
   - **Production** uses the exact M-step (μ weighted by responsibility / σ²) on a **fixed objective**:
     the data are every candidate within the raw window ±R, chosen before iteration and not reselected;
     at most one candidate per ion is real; the chance density is uniform over the window it is
     normalized on, stated in the parameter table. It iterates to convergence.
2. **π by bisection**, matching the posterior real mass over every in-window training channel,
   hierarchically: 24 coarse classes (b/y × fragment charge × position) with β_g; then 120 classes;
   then 360, each shrunk toward its parent with 100 pseudo-channels (`prior_k`).
3. **κ by bisection** on log κ in [−6, 6] (60 steps) over the null ions. The global κ makes Σq equal
   the null matches. A class with ≥ 2,000 null ions gets its own κ_c, making Σq equal its matches + 0.5;
   every other class takes the global κ. f_N comes from the null ions.
4. **Fallbacks:** a mode with < 500 training pairs takes a named reference mode's parameters (DDA/28 in
   the prototype); a mode with < 50,000 null ions borrows κ and f_N.

**The offset μ_run** is one constant per (run, analyzer), shared by every mode of that analyzer in the
run (the activation type and energy change the fragments, not the m/z axis). For a run in the scored
fold, the mode parameters come from the other fold, and μ_run alone is fitted on that run's own fitting
rows (E-step with the parameters fixed, including the λ_c the pilot never returned, M-step for μ only).
- **Anchors are points, not candidates:** a centroid that several candidate rows share counts once.
- **Weak or empty runs:** below a minimum of anchors (a setting), μ_run is 0 and flagged, never a fit
  to a handful of points.
- Fitting a nuisance with one or two degrees of freedom on thousands of anchors moves any one
  candidate's score by about 1/N; cross-fitting μ is cheap and is reported as a check (§6.2). What
  must stay out of sample are claims of accuracy: wrong-call rates are never reported on the pairs that
  fitted π and κ.

**Training and null sets** are supplied by the caller; the fit does not choose them. protostar uses
in-pool pairs with s ≥ 4 for training and triggers on control-pool peptides (absent by design) as
nulls. A label-free choice (high-s pairs; decoy or off-window triggers) is a setting, so that E is
usable outside ProteomeTools.

**The ladder score s**, which selects training pairs: s = −log10 `binom.sf(n_tight − 1, n_channels,
p0)`, clipped at 1e-300; n_tight counts ions within ±10 ppm raw error; p0 is one rate per run, pooled
over the null set's triggers, falling back to off-target pairs below 1,000 null channels, or a pooled
p0 given by the caller.

**`LADDER_PARAMETER_TABLE`** replaces `params.json`: long-form, one row per (mode, fold, parameter,
index), keyed by mode and fold, holding everything needed to score a new run, the 360 λ_c included.
Its metadata holds W, R and every bin edge, the objective that was optimized (parity or production),
the fallback each mode took, the digests of the training and null sets, the grouping key and fold rule,
the run ids and their μ_run with provenance, and the code version. A `core.stages` key is taken over
all of it, and the scorer's outputs name it.

**The fit trace and convergence.** The prototype records nothing about its optimization and runs a
fixed 60 EM iterations with no convergence test, so whether 60 is enough is unknown. Every fit here
writes a trace beside the parameter table, in the generic fit-trace schema of `core.stats` (below),
long-form so that it joins the parameter table on (mode, fold, parameter, index):
- **EM:** one row per iteration and parameter (360 λ_c, μ, σ in 11 bins, f_R in 10 bins), and per
  iteration the objective actually optimized and the largest relative change in any parameter.
- **Bisections** (π at each level of the hierarchy; κ global and per class): one row per solve, not
  per step: the final residual (for κ, Σq − target), the steps taken, the final bracket width, and
  whether the solution sits at a bracket end (log κ at ±6). A pinned value looks like a fitted one in
  the parameter table; only the trace tells them apart.
- **μ_run:** per run, the anchors, the iterations, the final change, the objective and the value (what
  §6.2 compares against PROCAL).

Convergence is a recorded fact:
- **Parity** keeps the prototype's fixed 60 iterations, and the trace reports how much was still
  changing at the 60th.
- **Production** iterates until the objective's relative change and the largest relative parameter
  change are both below stated tolerances, under an iteration cap. `converged` is recorded per (mode,
  fold) in the parameter table's metadata. A mode that did not converge is warned about by default and
  refused under a strict setting.

**Test:**
- **production only:** the objective never decreases;
- the widths example: errors 0 and 8 ppm at widths 1 and 4 give μ = 8/17 ppm in production, and the
  pilot's value in parity;
- +8 ppm with narrow peaks, the candidate reselection case of §1.5, and duplicated candidates sharing a
  centroid (counted once);
- a weak run and an empty run fall back and are flagged;
- on the parity fixtures and a synthetic fit, every bisection ends within tolerance and none is pinned
  at a bracket end;
- the trace's last row equals the parameter table, and the trace's key is under the parameter table's
  stage key.

**The generic fit-trace schema** (`core.stats`, a small item §3.2 depends on). `core.stats.FitResult`
already holds `loss_history`, `n_iter`, `converged` and `final_loss`, in memory and for one loss. The
schema is its persisted, long-form counterpart: (fit, stage, iteration, parameter, index, value) rows,
with per-iteration objective, change and per-stage `converged`, `n_iter` and stop reason, registered
with `core.io.schemas` and versioned. E's fit is its first user; the Counter's fits (§4) are the next,
with a summary per fit by default (iterations, converged, final objective) and the full trace on
request, since it fits per window.

### 3.3 Eligibility and the supply covariate

- **Eligibility** is §1.2's: every MS2 scan whose window transmits an isotope of the peptide.
- **The supply covariate.** The prototype's g is log10(max(TIC × iit_s, 1)) in six fixed bins (edges
  [4.3, 4.7, 5.0, 5.3, 5.6]; NaN to bin 2): the scan's total supply, which over-penalizes missing ions
  in a chimeric spectrum where the peptide supplies only part of them. The production g is the
  peptide's own share of what the scan acquired:

    **g = log10(purity × TIC_MS2 × iit_s)**

  binned the same way. The MS2 TIC already measures what got through isolation, and purity's numerator
  is already transmitted MS1 (§1.5), so the transmitted share S does not enter: multiplying by S again
  would drop g by a decade when S goes from 1 to 0.1 at the same acquired supply. A missing purity (no
  MS1) gives the prototype's g with a flag; a purity of 0 gives the lowest bin.
- The parity port keeps the prototype's g. The production g is a refit with a different feature set,
  recorded in the parameter table; a fit under one g is never applied under the other.
- **Test:** g directly, not through E: at fixed TIC_MS2 × time and purity 1, changing S leaves g
  unchanged; two ladders planted at purities 0.7 / 0.3 get g differing by log10(0.7/0.3). E's shift
  under the new g is measured and reported, not tested to a tolerance, because the other ladder also
  changes ranks and shadows. On real data, the 176 header-off MaxQuant scans are scored and reported
  back.

### 3.4 Outputs

- **One feature function, two callers.** The scorer reducer computes E where it reads, from the cell
  view, §1.4's point features and §1.5's counts, and writes `LADDER_EVIDENCE_TABLE`, one row per
  (query, MS2 scan): E, s, ion counts (expected, matched, in range), S, purity (used and unclipped),
  the header flag, the mode and μ_run. With `per_ion=True` it also writes per-ion LLRs.
- **A precursor score** (PI, 2026-12-24). Each (precursor, acquisition) also gets one row of
  `PRECURSOR_SCORE_TABLE`:
  - `score` is the maximum E over the precursor's scans;
  - `engine` names the ladder scorer and its parameter table's stage key;
  - `qvalue` and `pep` are null, since there is no FDR;
  - `pass`, `role`, `is_decoy` and `decoy_set` are carried from the evidence rows.

  The peptide × run value (charges merged, Met-ox forms apart) is derived from these rows, not stored.
  `results` is unchanged.
- **The ion-row reducer** writes `LADDER_ION_TABLE`, one row per (query, MS2 scan, ion, candidate
  point), through the same function: point id, raw error, intensity, percentile, chance count and the
  scan covariates, with empty eligible cells as rows of their own. It feeds the fitting sweep (§3.2)
  and diagnostics; nothing at search scale writes ion rows by default.
- **Test:** on a synthetic scan with a planted ladder and a known point density, the rows are exact,
  empty cells included; E separates planted ladders from chance; the production EM recovers planted μ
  and σ; the π stage recovers planted class rates, including a sparse class shrunk toward its parent.

### 3.5 Competition per spectrum

- **Problem:** targeted scoring asks only "is this peptide's ladder in its own triggers?". Deletions
  and off-pool sequences need every candidate whose isotopes the window transmits (§2), scored on the
  same spectrum and ranked. A deletion's confidence is its margin over the best alternative; the PI
  prefers margins to site-specific priors at this stage.
- **Margins over every eligible candidate, before any cut** (PI, 2026-12-24), under §2's family keys:
  - **identity margin:** over the best candidate of another identity family, whatever its mass or
    charge;
  - **localization margin:** over the best candidate of the same identity family at other positions.

  A candidate with no competitor of a kind gets a null margin and a reason (none eligible; none scored
  above the floor). An absent competitor is not evidence of a confident identity.
- **Exact across partitions.** A spectrum's candidates can fall in different reducer batches and
  precursor-major units, so each partition keeps, per spectrum:
  - its top K candidates (default 20);
  - its best candidate of each of its two best identity families;
  - its best decoy.

  A merge by spectrum then gives the exact global top K and exact identity margins: a family in the
  global top two is in the top two of the partition holding its best member. Localization margins for
  the global top K come from a second, targeted pass that scores only those candidates' families at
  those spectra. `LADDER_CANDIDATE_TABLE` holds the merged result: rank, both margins with their
  competitors' ids, scores and relations, per-ion detail for the leaders, and the best decoy. Ties break
  stably by content id.
- **A losing candidate seeds no proposal** unless its identity margin passes a gate (a setting), so two
  indistinguishable alternatives cannot each reuse the same evidence (§5.1).
- **Narrowing** is the isolation gate (§1.2). No fragment index is planned; if the bench shows the
  sweep too slow, one is designed then, inside the sweep, with its own accepted design.
- **Scale:** the prototype's brute force is 21.9M candidates per run without Met-ox, 34.6 CPU-ms per
  spectrum, about 1,200 CPU-h and 0.3 TB for the corpus (ledger #29). Figures with Met-ox (28.9M, 76 ms,
  2,600 CPU-h) are protostar's to confirm.
- **Evidence for Met-ox:** with the forms searched, MaxQuant's Met-ox PSMs agree with E's RT (median
  0 s, 93 % within 30 s, n = 3,011, against a median +301 s before); the Met-ox cases with a PSM and
  E < 0 go from 516 to 0; 720 more in-pool parents reach E\* (+4.9 %) against 4 more controls.
- **Calibration under a large search** (ledger #29: a decoy is the best candidate with S ≥ 10 on
  2.6 % of spectra) is protostar's question, not Constellation's for now. Constellation reports the
  margins and keeps the decoy population that measures it (§6.4).
- **Test:**
  - the rank-21 case: the identity runner-up of the top candidate is 21st and in another partition, and
    the merged margin is exact;
  - a positional isomer far below the cut still sets the localization margin;
  - two candidates from different isotope windows of one spectrum are each other's competitors;
  - a synthetic run with planted parent, deletion and Met-ox spectra ranks each first with the expected
    margins; every §2 example gets the expected margins;
  - on one real run, rank-1 calls match the prototype's (protostar supplies `percand`) apart from
    listed, intended differences.

### 3.6 Design for the implementation (2026-12-24)

Written before coding, as the process at the end of this plan asks. Three PRs, stacked on §1.5:
**A**, the scorer (§3.1, §3.3, §3.4); **B**, the fit and its trace (§3.2); **C**, competition
(§3.5). The prototype was re-read for it (`pool_dda_frag_score.py`, `pool_confident_replicate.py`,
`pool_dda_frag_ions.py`, `pool_dda_features.py`, `pool_ms2_ms1.py`); where it and the text above
differ, the prototype's rule is listed under parity and the text's under production.

**Package.** `massspec.search.ladder`:
- `model.py`: the constants, the ion classes, `LadderParameters` and the per-ion LLR;
- `evidence.py`: the one feature function, from a batch's cells to per-ion rows;
- `schemas.py`: `LADDER_EVIDENCE_TABLE`, `LADDER_ION_TABLE` and `LADDER_PARAMETER_TABLE`;
- `scorer.py`: the reducers and `score_ladder`;
- `fit.py` (B) and `compete.py` (C).

The arithmetic is torch float64 (invariant 4); the parity path reproduces the prototype's float32
steps where it has them.

**A. The scorer.**
- **The sweep a scorer runs.**
  - `ChannelSettings.for_ladder()`: b and y, no losses, `max_fragment_charge` 2 with
    `fragment_charge_below_precursor` 1 (charges 1..min(2, max(1, z − 1))), no floor, no exclusion,
    no top-N, unmodelled abundance.
  - MS2 matched by `all` at a raw tolerance R (30 ppm by default), shadows on MS2 with
    `cells="matched"` (the pilot's 40-shift count at ±20 ppm), and the point feature `percentile` at
    MS2.
  - Production adds MS1 (`nearest`, isotope channels covering the isolation envelope, widened by
    `with_ms1_brackets`) for purity, and the window totals.
  - A run measuring MS2 with several analyzers is refused (`Ledger.one_analyzer`).
- **The one feature function** (`ion_rows(batch, config)`) turns the batch's MS2 cells into one row
  per (query, scan, channel) that has a cell, plus the selected candidate where one is selected.
  - **Production:** the candidate nearest after the offset, |x − μ_run|; ties go to the lower
    observed m/z, then the lower point index.
  - **Parity:** the candidate nearest on the raw error |x| (the prototype's `nearest`: ties to the
    lower m/z); then e = float64(float32(x) − float32(offset)), the prototype's float32 rows and
    subtraction.
  - In both, an ion is matched when |e| ≤ W. The row carries x, e, intensity, the percentile, the
    cell's chance count h and the point id, and is flagged where the point serves two of the query's
    ions in that scan.
  - A channel with no cell (outside the scan's acquired range) contributes LLR 0 and is counted as
    out of range; a cell with no candidate within R is unmatched.
- **Classes**, as §3.1 and the prototype's `ion_class`: `term·120 + ((t·2 + (z_f − 1))·5 + (clip(z,
  1, 5) − 1))·6 + pos`.
  - term is 0 for a C-terminal K/R, 1 for an N-terminal K/R, 2 for neither, read from the unmodified
    sequence.
  - t is 1 for y.
  - pos is 0 for ion 1, 1 for ion 2, else 2 + searchsorted([¼, ½, ¾], n/L) (left, so the quarters are
    right-closed).
  - A fragment charge above 2 is refused.
- **Bins.**
  - Intensity: `clip(searchsorted(arange(2.5, 7.01, 0.5), log10(max(I, 1))), 0, 10)`.
  - Percentile: `clip(searchsorted(linspace(0, 1, 11), r, right) − 1, 0, 9)`.
  - Supply: `searchsorted([4.3, 4.7, 5.0, 5.3, 5.6], g)`, a NaN g in bin 2.
- **The LLR**, as §3.1 with the prototype's arithmetic:
  - λ = −log1p(−(h + 0.5)/41)·W/20, q = clip(1 − exp(−κ_c λ), 1e-4, 0.98) and π = clip(sigmoid(a_c +
    β_g), 1e-3, 0.98);
  - matched: log(π·N(e; μ, σ_b)·f_R + (1 − π)·q·f_N/(2W)) − log(q·f_N/(2W));
  - unmatched: log1p(−π);
  - E = Σ/ln 10.
  - In parity μ is the mode's μ; in production e is already corrected and μ is 0.
- **The supply covariate g** (§3.3).
  - Parity: log10(max(TIC·iit_s, 1)).
  - Production: log10(purity·TIC·iit_s), where purity is `co_isolation`'s value as used (clipped).
    It is −inf (bin 0) at purity 0, and falls back to the parity g with `g_source = "scan"` where
    purity is null.
  - A `partial` purity is used as it is and flagged on the row.
- **Eligibility.**
  - Production: every §1.2-eligible pair.
  - Parity (`eligibility="header"`): only pairs whose header flag matches at 10 ppm (M0, M+1 or M+2,
    the charge equal or unknown), as the prototype's `ms2_targeted`. Its FTMS-only rule is the
    one-analyzer refusal above.
- **Parameters.** `LadderParameters` per fragmentation mode: a_c (360), β_g (6), κ_c (360), f_R and
  f_N (10), μ, σ (11), W, the g definition and the objective.
  - Written long-form to `LADDER_PARAMETER_TABLE`: (mode, fold, parameter, index, value), with
    metadata for edges, W, R, the objective, the fallback each mode took, the run offsets μ_run, the
    digests of the training and null sets, and the code version.
  - A `core.stages` key is taken over all of it.
  - Scoring looks a scan's mode up in the table. A mode the table lacks is refused unless the table
    names a fallback mode for it (B writes those). A run's μ_run comes from the table, keyed by the
    run identity (`engine.run_identity`), or is given; with neither it is 0, with
    `mu_source = "none"` on every row.
  - Parity takes an offset function of RT per run (the prototype's grid of medians, `np.interp`,
    flat beyond the ends) and a fold per pair, supplied with its fixtures.
- **Outputs.**
  - `LADDER_EVIDENCE_TABLE`, one row per eligible (query, MS2 scan), a pair with no channel in range
    included (E = 0):
    - identity: the query's identity columns as `CANDIDATE_TABLE` has them, with `pass` / `role`;
    - the scan: `scan`, `rt`, the mode, `fold`;
    - the score: E, the ions expected, in range, matched (|e| ≤ W), tight (|x| ≤ 10 ppm raw: the
      ladder score's n_tight) and shared;
    - the scan's covariates: S, purity (used, unclipped, partial), the header flag and its isotope,
      g and its bin and source;
    - the offset: μ_run and `mu_source`.
  - The ladder score s is not computed at scoring time: p0 is a fit quantity. `n_tight` and
    `n_in_range` are kept so s can be computed later from any p0 (`ladder_s`).
  - With `per_ion=True`, `LADDER_ION_TABLE` holds each ion's selected row and its LLR. The ion-row
    reducer (`LadderIonReducer`) writes every candidate within R and every empty in-range cell,
    which is what B's fitting sweep reads; it needs `cells="eligible"` shadows.
  - `ladder_precursor_scores(evidence)` gives `PRECURSOR_SCORE_TABLE` rows: score = max E over the
    precursor's scans, engine `"ladder-evidence:<parameter key>"`, q-value and PEP null.
  - `score_ladder(bundle, targets, parameters, …)` compiles, sweeps and stamps the outputs with the
    feature set, the configuration (parity or production), the sweep and channel settings, the
    isolation and the parameter key, under a `core.stages` key, as `score_acquisition` does.
- **Tests.**
  - The LLR against a direct NumPy transcription of the prototype's `llr` on random rows.
  - Classes at the quartile boundary (ion 3 of 12).
  - Selection under both configurations, including the −1 / +7 ppm case and a shared point.
  - E on a synthetic bundle with a planted ladder and a known point density: exact rows, empty cells
    included, and E separating the planted ladder from chance.
  - Identical outputs across layouts and worker counts.
  - g's S-invariance and its 0.7 / 0.3 case.
  - Mode lookup, a missing mode refused, a mixed-analyzer run refused.

**B. The fit** (§3.2).
- Reads the ion rows of a fitting sweep (A's ion-row reducer) as a partitioned `pa.dataset`. It keeps
  the compact working set the EM iterates over in memory: per candidate, int16 class and bins and
  float32 or float64 errors, for the training and null pairs only. It is never a concatenation of a
  run's tables.
- Training and null pairs are given by the caller as tables of (acquisition_id, query, scan), with a
  grouping key per acquisition. The fold is `xxh64(group key) & 1`.
- **Parity** is the prototype's `fit`, line for line:
  - the chance model from the null ions (κ by bisection, f_N);
  - 60 EM iterations on matched training ions, with the non-M-step μ;
  - the hierarchical π (24 classes with β_g, four alternations of 50 bisection steps, +0.5 on the
    targets; then 120 and 360, each shrunk toward its parent with `prior_k` 100);
  - the fallbacks (fewer than 500 training pairs: the reference mode's parameters; fewer than 50,000
    null ions: its κ and f_N).
- **Production:**
  - the fixed objective §3.2 states (every candidate within ±R, at most one real per ion, chance
    uniform on ±R);
  - the exact M-step (μ weighted by r/σ²);
  - iteration to a relative-change tolerance under a cap;
  - μ_run per (run, analyzer) by an E-step with the mode's parameters fixed and an M-step for μ
    alone over that run's anchor points, each point once;
  - a minimum number of anchors, below which μ_run is 0 and flagged.
- **`core.stats.fit_trace`**: `FIT_TRACE_TABLE` (fit, stage, iteration, parameter, index, value,
  objective, max_rel_change, converged, n_iter, stop_reason), registered and versioned. Every EM
  iteration and every bisection solve writes rows. `LADDER_PARAMETER_TABLE`'s key covers the trace's.
- **The ladder score s** for choosing training pairs: `ladder_s(n_tight, n, p0)` (scipy's binom.sf),
  and p0 from the null set's evidence rows (fallback: off-target pairs below 1,000 null channels, or
  a given pooled p0).

**C. Competition** (§3.5): a reducer over each spectrum's candidates.
- Margins:
  - **identity margin:** best of another identity family;
  - **localization margin:** best of the same family at other positions;
  - both under §2's family keys, null with a reason when there is no competitor.
- **Exactness across partitions:** each partition keeps its top K per spectrum, the best of each of
  its two best identity families, and its best decoy; a merge by spectrum gives the exact global top
  K and identity margins.
- **Localization margins** come from a second, targeted pass.
- **`LADDER_CANDIDATE_TABLE`**, with ties broken by content id. A losing candidate seeds no proposal
  unless its identity margin passes a gate.

### 3.7 Decisions after Codex's design review (2026-12-24, for the PI's review)

Codex reviewed §3.6 before code (8 High, 8 Medium, 2 Low; "Request changes"; its report and probes
are kept with the session's notes). The PI had delegated departures from the design to a judgement made
with Codex and recorded here. Each decision below follows Codex's recommendation unless it says
otherwise.

- **D1. Parity is held on the prototype's frozen rows, not through a sweep** (H1, H2, H4, H5).
  - Why: a sweep cannot reproduce the prototype's E at 1e-6. The prototype's pairs came from an older
    XIC producer (isolation copies M0–M+2, the lowest surviving copy, FTMS scans of mixed runs,
    header matching regardless of scan dependency). Its scan bounds and percentiles are float32, its
    percentile ties follow NumPy's sort, its folds are a pool's index in a sorted list, its modes an
    injection name with ties-to-even rounding, and it skips modes with too few training pairs.
  - What was built: `search.ladder.replay.replay_pilot` applies the ported model to the prototype's own
    pair and ion rows. `scripts/freeze-ladder-pilot-fixture.py` freezes 281 pairs and 11,372 ion rows
    of two DDA runs, one per fold, from protostar's pilot data (read-only) into `tests/data/ladder_pilot/`
    (155 KB). The fixture carries the E the pilot's own `calibrate`, `ion_class`, `strength_bin` and
    `llr` gave for every pair. 54 of the 281 pairs (26 and 28, one run each) are among the pilot's
    exported winners and agree with them within 7e-14; the other 227 are held to the E the pilot's
    functions gave, not to an export (Codex's re-review of PR A, #16; a test requires both runs to keep
    at least 20 such pairs).
  - Result: the replay agrees to under 1e-9. The pair Codex found moved by a float64 percentile is
    included.
  - The sweep path keeps a `parity` configuration of the prototype's rules (raw nearest, float32 offset
    subtraction, float32 bins, unimputed injection times), for measuring departures. It makes no 1e-6
    claim.
  - Still owed by §6.1: the fit's parity (B), and the raw extraction's population (ranks, pair keys)
    against frozen pilot inputs.
- **D2. Production's matched-ion density is normalized on ±W** (H6, H7).
  - Production's real-point error is a zero-centred Gaussian conditioned on |e| ≤ W (`erf`
    normalization), against the chance density 1/(2W), which stays a working approximation to be
    checked on null rows. A miss scores log(1 − π). That is Codex's selected-channel model:
    P₁(miss) = (1 − π)(1 − q), P₀(miss) = 1 − q.
  - Production's residual mean is fixed at 0: the run's offset μ_run carries it, so a mode mean and a
    run mean are not both free (H7).
  - The fit (B) separates the offset calibration on raw ±R candidate groups from the selected-channel
    model, as Codex proposes (its replacement text, "Proposed production model").
- **D3. An uncertain purity takes supply bins of its own** (M3).
  - Production's purity g has 12 bins: 0–5 for log10(purity·TIC·iit) where the purity is certain
    (known, windows acquired whole, every transmitted isotope given a channel); 6–11 for the scan's own
    log10(TIC·iit) where it is not.
  - `g_source` says which, and why (`scan:unknown`, `scan:partial`, `scan:incomplete`).
  - Before this, a partial purity was used as it was (an upper bound), and a missing one fell back to
    the scan's supply in the same bins.
  - Not chosen: one "missing" bin (it loses the scan's supply), or modelling censored purity (left for
    the PI's dedicated discussion).
- **D4. A cell is in range by the theoretical m/z, matched or not** (H3).
  - `Ledger.acquired` is applied to every cell. The sweep keeps a matched row whose point lies inside
    the range for a channel just outside it (the XIC trace's rule, which is left alone). The scorer does
    not count such a match. The synthetic test caught exactly this: y1 at 147 Th, below a 150 Th scan.
- **D5. Every §1.2-eligible pair is scored and written**, with its header flag. The `header`
  eligibility filter is gone, because the ladder score's p0 needs the off-target pairs (M1). A consumer
  wanting the prototype's population filters on `header_match`.
- **D6. R ≥ W + |μ_run|, or the scorer refuses** (H7): a point at raw R + ε could otherwise be the
  window's match.
- **D7. Inputs.**
  - Every target needs a sequence, a positive charge and a non-null `is_decoy` (L1).
  - Precursor scores are grouped by acquisition, pass, role and query.
  - The ion table's chance count is null where the sweep gave the cell none, never −1 as a count (M5).
- **Decisions after Codex's review of PR A's code** (2026-12-25; 8 High, 13 Medium, 4 Low, "Request
  changes"; every finding fixed with a test that fails on the code before, in
  `tests/test_massspec_search_ladder_review.py`, except M12, M13 and L3, which are about the tests).
- **D8. One analyzer, on every path** (H1). Every reducer checks the run's MS2 analyzers
  (`Ledger.one_analyzer`) before it picks an offset or a mode. This covers the scorer, the fit's
  reducer, parity and a given offset; before, only the lookup of a fitted offset checked. A run naming
  its analyzer on some scans only is refused too. The frozen replay is exempt (D1).
- **D9. A sequence's length and terminal class come from `parse_proforma`** (H2). Before, a regex
  read them, and `KM[Oxidation|INFO:x/y]PEPTIDEK` lost residues to the slash. `evidence.sequence_facts`
  caches the last 65,536 distinct strings per process (an LRU: a search of more distinct sequences parses
  some again; corrected after Codex's second re-review, which counted the misses). The replay keeps the
  pilot's bracket rule.
- **D10. MS1 isotopes cover the co-isolation set** (H3). `score_ladder` with its default channels
  compiles as many isotopes as the widest envelope has above the isolation's ε, recompiling only when
  six are too few. A caller's narrower plan is scored as given, and its pairs say so:
  `purity_complete` false and `g_source` `scan:incomplete`, even where the purity is null.
- **D11. The supply's logarithm and its reasons** (M7).
  - Production takes log10(TIC·iit) with no floor: a subunit supply keeps its value, and a measured 0
    is −inf in bin 0 (scan and purity g alike). Parity keeps the prototype's floor at 1.
  - A missing TIC or injection time is `g_source` "missing": g null, the missing bin.
  - "scan:incomplete" means an isotope without a channel or not acquired. "scan:unknown" means no
    bracket, or no total.
  - The parity objective with a purity g is refused (`LadderParameters`, `LadderContext`).
    Production with the scan's g stays, as a documented ablation.
- **D12. The stage key covers what makes the rows** (H4).
  - The targets: every column and null, plus the compiled charges, m/z, RT intervals, assigned scans
    and MS1 brackets.
  - The acquisition id, the run's identity, its analyzer and the offset applied (given, fitted or 0).
  - The sweep's tolerances, rules, point features, shadows, m/z axis and its digest, and the sweep's
    own stamps; the channels by `to_dict()`.
  - The outputs written and their schema versions; the totals key, isolation, RT window, pass, role,
    fold and parameters.
  - Still deferred, as in M6 of the design review: chaining the keys of upstream stages.
- **D13. Precursor scores take the destination's key** (H5, H6, M4, M10).
  - Rows are grouped by `search.PRECURSOR_SCORE_KEY` (sequence, charge, acquisition, engine,
    population, decoy set, pass, role), not by query. Query numbers are a plan's, so two independently
    scored plans both had a query 0 and one was dropped. Two RT windows of one precursor now give one
    score, their best.
  - Refused: a key naming two `precursor_id`s, a row with `is_decoy` null, and rows that name no
    parameters when no `engine` is given.
  - The engine is read row by row from the new `parameters` column of `LADDER_EVIDENCE_TABLE` (v2),
    so tables of two parameter sets are never relabelled as one.
  - The roll-up streams record batches of a table, a dataset or a path, keeping one row per key. Ties
    go to the earlier scan.
  - Codex suggested checking that each source query maps to one identity. Not done: across
    concatenated plans the query number is not an identity. The destination key is checked instead.
- **D14. Populations are checked where rows are made** (H6). Both reducers check, for each batch they
  are given: the sequence parses to residues, the charge is positive, `is_decoy` is not null, and the
  ladder has at least one channel. The wrapper still checks first, and refuses an empty string.
- **D15. The raw window** (H7, D6 tightened). R must be finite, in ppm, and at least
  max(10 ppm tight window, W + |μ|), with no slack. Per-channel tolerances in a plan are refused.
  This is checked in `ladder_cells` itself, the public feature entry point.
- **D16. Parameters are probabilities** (H8). Refused: σ ≤ 0, κ ≤ 0, a non-finite W or μ, f_R or f_N
  negative or not integrating to 1 (to 1e-6), f_N zero anywhere, and λ of the wrong shape or outside
  [0, 1]. Production's `ion_llr` refuses a non-zero `mu` (its density is centred at 0). A non-finite
  LLR or E raises.
- **D17. Fallbacks resolve per fold; an unknown mode is "*"** (M1). Candidates are the mode, then
  `fallbacks[mode]`, then `fallbacks["*"]`. Each is tried in the scoring fold, then for every fold
  (superseded by D28: within the fold asked for only). A
  null mode is `"*"` in the scorer and the replay alike. The replay of skipped modes is PR B's.
- **D18. Parity's offset is a grid of values; the pilot's nearest for duplicates** (M2).
  `parity_offset` must be a `ParityOffset`, which is nonempty, finite and strictly increasing in RT,
  and is pickled and hashed by value. A function is refused: it broke two workers and the key. Among
  points of one m/z, parity takes the last below the theoretical m/z and the first at or above it, as
  the pilot's `searchsorted` does.
- **D19. The parameter table is read whole or refused** (M3).
  - Refused: another schema version, other bin edges, a row given twice, an index missing or an
    unknown name.
  - Scalars are canonical floats before the key, so `mu=0` and `mu=0.0` are one set.
  - `meta` is an open provenance block inside the key. `fit_ladder` (PR B) writes the code version,
    settings, trace key, membership digest, stamps (R among them), folds, groups and runs. Scoring
    reads none of it but `skipped`.
- **D20. Ion rows carry their pair's identity and covariates** (M5): the precursor, the population,
  pass and role, the mode (as PR B's v2), the fold, `g_source` and the offset applied. Ppm columns say
  so in their field metadata. `LADDER_ION_TABLE` is v2.
- **D21. The ladder and the shadows are the model's** (M6). Refused: shadows other than the pilot's
  40 positions at 1.000495/z and ±20 ppm, counted by position (frozen in `model.SHADOW_SHIFTS` /
  `SHADOW_SPACING`); fragment channels other than `ChannelSettings.for_ladder()`'s (series, charges, no
  losses, floor, exclusion or top N); and a query whose ladder compiles to no channel. Keying another
  model to such overrides waits until one is fitted.
- **D22. An unmeasured point is no candidate** (M8). A point whose intensity is not finite and above 0
  is dropped before selection, in both configurations, as the pilot's upstream required. A cell left
  with none is an empty cell.
- **D23. A chunk is scored on a plan of its own** (M9, M11).
  - Each chunk of `max_queries` becomes a batch on `QueryPlan.take` of its queries, with its matches
    and shadows sliced and renumbered. The sweep's per-call work is then the chunk's.
  - Measured on Codex's probe at the reducer (one query; plan of 1 / 10⁴ / 10⁵): 7.3 / 7.6 / 17.1 ms
    and 0.04 / 0.27 / 2.4 MB peak before; 7.3 / 8.9 / 9.7 ms and 0.04 / 0.09 / 0.8 MB after.
  - What remains is in `sweep/*`, which this PR does not touch: `QueryPlan.take` itself, and
    `eligible()` built three times per chunk (transmission, header, cells) plus once for co-isolation.
    So are a budget by cells and candidates, and a pair-aligned split of a long trace.
  - `max_queries` must be an integer ≥ 1 in both reducers. A purity fit reducer needs its totals.
- **D24. Offsets as applied; shared as selected** (L1, L2).
  - `mu_run` records the offset applied, 0 under "none", never null. A `mu_run` given with
    `mu_source` "none" or "parity" is refused.
  - `shared` flags every point two ions of a pair selected, matched or not: a statistic of the
    selection. A fit's anchor ownership is B's.
- **D25. Deferred** (L3, L4).
  - The replay gained pinned edge cases: |e| = W, an infinite error, a NaN window bound, a borrowed
    mode. Frozen pilot inputs for rank ties and sibling modes wait for the fixture's regeneration.
  - Summing over candidates (§3.1) is not offered. It waits for a multiplicity model.
  - `scripts/bench-ladder-scorer.py` measures both reducers (time, peak RSS, output bytes). On RF30
    (ITMS DIA), 2,000 random targets ± 2 min, precursor-major, one worker, on a machine shared with
    other suites: the scorer 732 s, 1.79 GB, 193,419 evidence rows in 5.9 MB; with ion rows 790 s,
    1.93 GB, 5.8M ion rows, 40.8 MB in all; the fit reducer alone 779 s, 1.94 GB, 32.5 MB. At 50
    targets the sweep's reads took about 35 s of the scorer's 41 s.
  - The torch/NumPy boundary is documented in `model.py`: bins, λ and E's sum in NumPy, for float32
    parity.
- **Decisions after Codex's re-review of PR A** (2026-12-25; 4 High, 10 Medium, 4 Low, "Request
  changes"; every finding fixed, with its tests in `tests/test_massspec_search_ladder_rereview.py`
  beside the changes to existing tests the rules below make). Coverage as Codex's second re-review
  measured it, not as first claimed: of the 28 new tests, 26 fail on c6251b2 with the old helpers and
  24 with HEAD's (`T`, `V` copied back); the four that pass there (the fitted-offset selection test,
  the fixture-winners test, and the two oracle tests for equal points at one m/z and a measured zero
  supply) are mutation and oracle coverage of behaviour that was right, not defects found. #17's
  bench was checked by hand; there is no red/green test of it.
- **D26. Production's chance rate is over the shadow positions the scan acquired** (#4; **for the PI's
  review**: it changes the science).
  - What was wrong: λ came from h out of the pilot's 40 positions however many the scan acquired. A
    channel near the edge of a scan's range, every acquired position occupied, read 20 of 40 and scored
    as a channel in the middle with half its positions occupied (both 2.137574 nats in Codex's probe).
    A class-wide κ cannot recover a per-scan exposure from h.
  - Production now takes p = (h_a + ½)/(n_a + 1): h_a the positions hit among the n_a the scan acquired
    (`Cells.shadow_exposed_hits` / `shadow_exposed`, §1.5). At full exposure this is the pilot's
    (h + ½)/41 exactly, so nothing changes away from range edges and gaps.
  - Zero exposure (no position acquired, possible only across gaps or at a very narrow range) gives
    p = ½: the estimator's own prior, no local evidence either way. Not chosen: refusing such a cell (it
    loses a real match), or a class-average rate (no such quantity is fitted yet). The fit (B) should
    check this prior against null cells of low exposure before κ is trusted there.
  - Parity keeps the pilot's h/40 exactly; `ion_llr` refuses an exposure under the pilot's density and
    requires one under production's.
  - Both ion outputs carry `shadow_exposed` and `shadow_exposed_hits` (`LADDER_ION_TABLE` v3), so the
    fit reads the same denominator the scorer uses. `FEATURE_SET` is version 2.
- **D27. Only a point of measured intensity is a shadow hit** (#5). D22 dropped such points as
  candidates, but the shadow count still counted them: twenty zero- or NaN-intensity points at empty
  positions raised h from 20 to 40, exactly as twenty real ones. The sweep's shadows gained `measured`
  (`ShadowSettings.measured`, in its `describe()` and so the stage key): under it a point whose
  intensity is not finite and above 0 is no hit, its scans compacted once per window group. The ladder's
  settings set it, and every reducer refuses shadows without it. It applies to parity too. The claim
  first made here, that the pilot's upstream had no such points, is qualified (Codex's second
  re-review): the pilot's `pool_dda_frag_ions.py` takes the nearest on the scan's m/z with no intensity
  predicate, so a zero-intensity point at a shadow position is a hit there and none here (its case 2:
  parity LLR 4.696328 there, 5.791893 here). The pilot's controls had no such central selection, and
  whether its raw scans held any such point is unconfirmed. D1's frozen replay is unaffected: it reads
  the pilot's stored counts. A raw-extraction parity run would need the historical policy back as an
  explicit setting. The percentile's whole-scan ranking is unchanged (Codex: independent of this).
- **D28. Held-out folds and pooled deployment are kept apart** (#3; supersedes D17's fold order).
  - What was wrong: D17 tried each candidate in the fold, then for every fold. With a mode's pooled
    parameters (fitted on every fold) and its fallback's held-out ones, scoring fold 1 took the pooled
    parameters, trained on fold 1 itself (E −4.578 against −6.464 held out).
  - `ParameterSet.resolve(mode, k)` for a fold k ≥ 0 now searches the whole chain (mode, its fallback,
    the wildcard's) within fold k only, and never takes pooled parameters. `fold=ALL_FOLDS` asks for
    pooled deployment explicitly, and takes pooled parameters only. Either raises, naming the other,
    where the fold asked for has none. The fold recorded on every row is the one used, which is now
    always the one asked for.
  - `score_ladder`'s default (`fold=None`) is deployment (`ALL_FOLDS`), as before. PR B's
    `scoring_fold` gives a known run its own fold, so its pairs never reach pooled parameters. B's fit
    stores per-fold parameters only, so its own replay is unaffected. Tests that scored a pooled-only
    set at a fold now ask for `ALL_FOLDS`.
- **D29. Parameters are snapshots; tables are checked whole** (#2, #6).
  - `LadderParameters` copies its arrays and makes them read-only, and deep-copies `extra`.
    `ParameterSet` copies its mappings and `meta`. Both scorers hold `parameters.snapshot()`, read back
    from the set's own table, and take its key, so a caller who changes the set after making the scorer
    changes neither what it scores nor what its rows name.
  - `LADDER_PARAMETER_TABLE` is v2. Its metadata carries a digest of the rows (the one the key already
    hashed). `from_table` refuses columns of other types or holding nulls (a float index of 0.7 had
    been truncated), groups other than those the description's μ map names (a group removed whole had
    been read as its fallback's), and rows whose digest differs (an optional `lam` removed whole had
    passed). The frozen pilot fixture's `parameters.parquet` was rewritten as v2 from the v1 file; its
    key is unchanged (8227247b…). Both protections were incomplete (D36, D37).
- **D30. Rows name their ladder and their acquisition** (#1, #13). `LADDER_ION_TABLE` v3 carries
  `modified_sequence` and `precursor_charge` (two peptides without library ids had given equal
  32-row tables). A reducer's `acquisition_id` is the sweep's own (`SweepSettings.acquisition_id`, the
  one its claims carry); a reducer given another refuses. Both reducers refuse a null `target_id`
  (`check_population`, `score_ladder`), a `role` that is not a non-empty string and a pass outside
  1..127, in memory as on disk.
- **D31. One validator at the public boundary; one plan for scorer and fit** (#7, #8, #9, #10).
  - `ladder_cells` checks the sweep and the batch's targets (`check_sweep`, `check_population`, now in
    `evidence`) before it scores. Reducers check once per batch and call the unchecked
    `_ladder_cells` per chunk. A nearest-only sweep or shadows at another spacing passed to it are refused.
  - Widths are finite and positive: `tight_ppm`, `header_tolerance_ppm`, the window, the raw and MS1
    tolerances, `rt_window`. The reducers check the MS1 tolerance of a purity sweep too. The tight
    window stays a setting (10 ppm, the model's), recorded in the context and the key.
  - Parity's raw window needs room for float32: R ≥ (W + |μ|)(1 + 2⁻²⁰). A raw +10.0000001 ppm rounds
    to float32 10 and is matched under W = 10, so R = 10 had censored a match. Production keeps
    R ≥ W + |μ| exactly.
  - `ladder_plan` compiles the plan for both the scorer and a fit: MS2, and for a purity g MS1 with the
    isotopes the co-isolation sets need, the brackets and the window totals. The fit's documented preset
    had compiled six isotopes, so one pair took purity bin 3 to score and the incomplete bin 10 to fit.
    The stamp records `isotopes` (needed, compiled, given), so a deliberately narrow plan is told apart
    from the default.
- **D32. The stage key hashes the output's own stamps and canonical scalars** (#15). The record looked
  up the reducer's name, which is not an output, so its sweep stamps were always `{}`. It now takes the
  evidence output's `x.massspec.sweep.*` stamps, less `x.massspec.sweep.layout`, so both layouts give
  one key. `LadderContext` canonicalizes `mu_run`, the window and the tolerances to float and the fold
  to int (`mu_run=0` and `0.0` gave two keys).
- **D33. Bounded work in the roll-up and the chunks** (#11, #12, #14).
  - `ladder_precursor_scores` reads batches of at most `max_rows` (a table went through whole), and
    reduces what it holds again only when that has doubled since the last reduction. Each row is then
    sorted a bounded number of times: 400 keys at `max_rows=4` sort under 8 rows per key, where the
    re-sort of every winner per batch had been quadratic (80k). It refuses an E that is null or not
    finite, an empty parameters key and an empty `engine=`.
  - Chunks index the batch's matches and shadows by query once (a stable order if unsorted, then two
    binary searches a chunk). Before, every chunk diffed the whole column: 100 chunks of one query took
    100 passes. `Channels.take` and `IsolationEnvelope.take` count only the queries taken.
- **D34. Tests and the bench** (#16, #17, #18).
  - The E oracle ranks equal points at one m/z as the sweep documents (the earlier stored ranks above).
    It puts a measured zero supply in bin 0, takes only measured points as candidates and shadow hits,
    and computes production's exposure.
  - The layout test asserts that its spill spilled and that its disk runs wrote several parts, and that
    every fit cell has its chance count and exposure.
  - A fitted offset that flips the selected point is held to the given one and to the oracle, which
    catches Codex's mutation of ignoring fitted offsets in selection. The pinned replay holds a float32
    intensity at a σ bin edge under unequal σ, which catches widening the replay's intensity. A finite
    out-of-window error scores 0. A fold without parameters is refused.
  - `scripts/bench-ladder-scorer.py` reports `peak_tree_rss_gb`, the most the process and its
    workers held at once, sampled every 50 ms with psutil, beside each process's own high-water mark.
    It times the sweep and the writing apart, and benches a purity run (`--supply purity`) through
    `ladder_plan`.
  - `ion_llr` refuses production's μ before its all-miss early return.
  - The `residues` helper removed from `evidence` stays removed. It existed only on this unmerged
    branch, so no released API broke; `sequence_facts` is the one parser.
- **Left for B and C**, from the same review:
  - the fit streams sufficient statistics over bounded batches, with no in-memory working set (H8);
  - folds hash a canonical group key with support checks and recorded membership (M4);
  - κ counts every in-range null cell once, from eligible shadows (M5);
  - stage keys chain the offsets, the folds and the totals, and the stamp reaches the on-disk
    partitions (M6, shared with the KL scorer);
  - competition reads MS1 only at the brackets of eligible MS2 scans (M7);
  - a deletion with several parents has a relation per parent (M8, with §2's review).
- **Decisions after Codex's second re-review of PR A** (2026-12-25; 2 High, 7 Medium, 5 Low, "Request
  changes"; A–N, with tests in `tests/test_massspec_search_ladder_second_rereview.py`: 42 of its 49
  fail on 0ee7d96. Of the seven that pass there, two pin H's arithmetic, which was right; replacing the
  acquired hits with the pilot's count, Codex's surviving mutation, now fails both. One pins M's
  interval convention, which is unchanged. The other four are the permissions and positive controls
  around refusals: different folds for different acquisitions, fold −2 refused, a Parquet round trip,
  and h > n refused.)
- **D35. One regime per precursor score** (A). `ladder_precursor_scores` dropped the fold before it
  reduced. So a held-out score and a pooled one under one parameters key were reduced as one, and the
  pooled 31.14 replaced the held-out 23.56. Two feature definitions under one key were reduced as one
  too.
  - `LADDER_EVIDENCE_TABLE` v3 carries `feature_version` on every row, not only in a file's metadata,
    since a dataset's first schema cannot certify its other fragments. Its sequence, charge, population
    and fold are never null.
  - The roll-up groups by key, precursor and regime (fold, feature version), so rows of two regimes
    survive to the end. There a key holding two is refused, across batches and files. Rows of
    different acquisitions may be of different folds, because the acquisition is in the key.
  - Evidence rows without `fold` and `feature_version` (v2 files) are refused, not reduced. Refusing was
    chosen over putting the fold in the engine's name. A table holding both a held-out and a pooled
    score of one acquisition is more likely a mistake than a wish, and keeping both remains possible:
    reduce them apart.
- **D36. A reducer's parameters are checked against its key before every batch** (B). The snapshot of
  D29 was held in a frozen dataclass's ordinary dicts. Codex replaced a mode's parameters through
  `red.context.parameters.params` and E moved from 20.76 to 24.81 under the old key. A protocol-4
  pickle also made the arrays writable again.
  - Both reducers now take the key again before each batch and refuse a change. Read-only mappings
    were not chosen: they do not pickle, and the recheck covers every route, nested dicts and
    deserialized copies alike.
  - `LadderParameters.__setstate__` makes the arrays read-only again after unpickling.
  - The cost is one key per batch: hashing a few thousand values and the description, small beside the
    batch's sweep.
- **D37. The parameter table carries its whole key** (G). The rows digest of D29 missed edits to the
  description: a window changed from 20 to 5 was read as 5, and E moved. Fallbacks or run offsets
  dropped changed resolution in the same way.
  - `LADDER_PARAMETER_TABLE` v3 stores `ParameterSet.key()`, and `from_table` refuses a table whose
    recomputed key differs, or that has none. The specific structural errors stay.
  - Run offsets must be finite even for runs never scored, and a −0.0 offset is 0.
  - The pilot fixture was rewritten as v3 from the v2 file, its key unchanged (8227247b…).
- **D38. Smaller fixes**:
  - **C:** a window group's measured points are compacted once, and every chunk of its eligible
    shadows reuses them. Before, each budgeted chunk compacted the whole group again: 10, 20 and 40
    passes at 200, 400 and 800 scans.
  - **D:** a purity g requires MS1 matched by `nearest`, the ladder preset's rule. By `all`, six points
    within tolerance gave purity 1 where 1/6 was right.
  - **E:** a fold is checked exactly by `parameters.check_fold`: an integer, not a bool and not a
    float, −1 or 0..127. The check applies in `ParameterSet`, `resolve`, `LadderContext` and the
    replay's fold column. An acquisition id is an integer within int64 (`ladder_sweep_settings`,
    `score_ladder`, and the sweep's own, checked by the reducers).
  - **F:** the roll-up checks every field `PRECURSOR_SCORE_TABLE` requires before it sorts: sequence,
    charge ≥ 1, pass 1..127, role, acquisition, and fold and feature version.
  - **J:** a table is read through `to_reader`, so its batches are no longer listed all at once.
  - **K:** a −0.0 offset is 0 in `LadderContext.mu_run`, `ParityOffset`, `LadderParameters.mu`, run
    offsets and the stamp's applied offset.
  - **L:** `chance_rate` takes whole, finite counts of one shape and a finite positive window.
  - **M:** the interval convention is documented in `evidence`'s module docstring: a shadow position
    s is hit within [s − 20·s·10⁻⁶, s + 20·s·10⁻⁶] in float64, the sweep's. The E oracle now uses that
    interval rather than the pilot's ppm predicate, and a test pins a point on the edge as a hit and
    one 10⁻⁶ Th past it as none.
  - **N** and D9: the coverage claims and the cache's documentation are corrected above.
- **D39. E is a ranking statistic until production controls validate its null** (I and the D26
  science; **a deployment gate, for the PI's review**). Nothing in the model changes here.
  - **The null's error density.** Production scores a selected null point's error as uniform on ±W.
    For a Poisson background that is wrong. Conditional on a hit, the nearest null's |e| follows
    P(|e| ≤ t | hit) = (1 − e^{−rt/W}) / (1 − e^{−r}), with r = κλ. In Codex's simulation (W = 20,
    κ = 1, h_a = n_a = 20) 31.9 % of selected nulls lay within 2 ppm, against 10 % uniform (31.95 %
    analytically). A dense null therefore looks too much like signal near zero, and a scalar κ fitted
    to hit counts cannot correct the shape.
  - **D26's zero-exposure prior.** p = ½ at n_a = 0 gives q = 1 − 2^{−κW/20}: 50 % at W = 20, κ = 1. Its
    plug-in transformation is not the posterior expectation (0.75 against 0.625 at κW/20 = 2). Codex
    refitted κ on 789,910 pilot control ions under the pilot's selection, with exposure reconstructed.
    D26 improved held-out log loss overall (0.15111 to 0.15094), and more at partial exposure (0.271 to
    0.257 below 40, 0.737 to 0.658 at exactly 20). But its aggregate prediction at partial exposure
    moved further from what was observed (8.9 % predicted against 6.8 % observed), and no control had
    an exposure below 20.
  - **The gate.** Until the fit (B) shows, on production's selection and on held-out controls, that
    the selected-error density and the low-exposure rates are calibrated, E is a ranking statistic
    under a stated approximation, not calibrated evidence. B is to check, by occupancy and by range:
    reliability plots and log loss, a properly normalized nearest-point null, and an explicit
    missing-exposure stratum. Codex's list of what B must estimate is with this review. Parity
    (pilot replay) is unaffected.
- **Decisions after the Claude pre-review of PR A at 926333d** (2026-12-25; three reviewers: boundaries,
  science, execution; 1 High, 5 Medium, about a dozen Low; reports under the session's
  `review/claude/prA-*.md`). Tests in `tests/test_massspec_search_ladder_third_rereview.py`: 25 of its 29
  fail on 926333d, counted by overlaying them on it (two of the 25 only on the new `ms1_tolerance`
  argument). Of the four that pass there, three pin refusals and normalisations that had no test (the
  execution reviewer's L1 and L3), and one keeps a permission (held-out folds of different acquisitions
  share an engine). Undoing each of 16 fixes one at a time turns at least one of them red.
- **D40. A parameter set cannot change once made; its invariants are checked again before every batch**
  (S1, High; boundaries 2 and 4). The key describes the window, g and objective once, because every mode
  must share them. The dicts of D36's snapshot could still be written, so a non-first mode replaced by
  one of window 5 ppm moved E from 24.72 to 25.76 under an unchanged key. D36's "the recheck covers every
  route" was therefore wrong, and its reason for not choosing read-only mappings ("they do not pickle")
  is answered here by rebuilding through the constructor.
  - `ParameterSet`'s mappings are `MappingProxyType`. Its `meta` and each `LadderParameters.extra` are
    frozen JSON (`model.freeze_json`). Its arrays are `model.frozen_array`, read-only copies over an
    immutable `bytes`, which `setflags(write=True)` cannot reopen.
  - Both classes pickle through `__reduce__` into their constructors, so a worker's copy is frozen and
    checked as the original was. `LadderParameters.__setstate__` is gone.
  - Before every batch, `_check_unchanged` runs `ParameterSet.check()`: every mode's own invariants, one
    window, g and objective, fallbacks, and read-only mappings. It then compares the set's key with the
    one the reducer took. The key is computed once per set (it cannot change), so the recheck is 2.5 ms
    per batch at 60 groups, where it had been 113 ms.
  - `_ladder_cells` refuses a resolved mode whose window, g or objective is not the context's, so the
    hit test at W and each mode's LLR cannot disagree, even below the reducers.
  - The key's shape is unchanged, and every existing set keeps its key (the pilot fixture's is still
    8227247b…). Hashing each mode's window separately was not chosen: the invariant makes the
    per-mode values one value, and the invariant is now enforced wherever a set exists. What is left is
    a deliberate `object.__setattr__` on a frozen object. That is outside the threat model, but a
    replaced set or a mapping swapped behind the API is still refused by the recheck (tested).
- **D41. The parameter key is canonical** (K's neighbours; boundaries 7, science S6). Zeros lose their
  sign in arrays, `extra` and `meta`, not only in scalars. Provenance must be JSON: a non-string key, a
  path or an object is refused when the set is made. A NumPy scalar becomes its Python value, and an
  array becomes a whole list (`default=str` had printed a 2,000-value array with an ellipsis, so two
  arrays gave one key). The description is serialized with `sort_keys` and no `default`.
- **D42. One regime per acquisition, named in the engine** (S2, S3, S4; boundaries 1 and 8, science S7).
  - `ladder_precursor_scores` requires one (fold, feature version) per (acquisition, parameter set, or
    the given engine), across targets and decoys, passes and roles, batches and files. The per-key check
    of D35 had let a target held out of fold 0 and its decoy scored pooled be ranked together.
  - Each score's engine is `ladder-evidence/v<feature version>/<held-out|pooled>:<parameters key>`
    (`ladder_engine`). Scores reduced apart and joined later therefore never share a name across
    regimes. Held-out scores of different folds share one, as cross-validation pools them. The fold
    number is not in the name, because that would split a cross-fitted experiment into one engine per
    fold.
  - With `engine=` given, rows of more than one parameter set are refused. That predated this PR: the
    rows had been relabelled and the maximum taken across them. The name is the caller's, so the regime
    is checked within the roll-up only.
  - `LADDER_ION_TABLE` v4 carries `parameters` (null in rows made without parameters, for a fit) and
    `feature_version`, and its `fold` is never null.
- **D43. Scalars exactly** (boundaries 5 and 6). `model.check_number` is the one check of a number. It
  refuses a bool or a string (True had been read as 1.0 and "5" as 5.0), returns a float, and drops the
  sign of a zero. It is used for `mu_run`, run offsets, `ParityOffset`'s knots, `window_ppm` and `mu`,
  and by `evidence._finite_positive`. A sweep's acquisition id is required (None had failed deep inside
  the reducer); a reducer's own may still be None, which means the sweep's.
- **D44. A purity g is bound to its MS1 tolerance** (boundaries 3). At 10 and 30 ppm one envelope gave
  purity bins 0 and 2 (E 36.0 and 39.0) under one parameters key, and the roll-up merged them.
  - `ParameterSet.ms1_tolerance` records the tolerance a purity g was fitted at. It defaults to the
    preset's (10, "ppm"), is spelled out in the description (so it is part of the key), and is refused
    for a scan g.
  - `check_sweep` refuses a sweep at another MS1 tolerance, so `LadderScorer`, `LadderIonReducer` with
    parameters, and `ladder_cells` all refuse it.
  - `score_ladder` sweeps MS1 at the parameters' tolerance unless it is given one, which must then be
    the same.
  - `parameters.check_ms1_tolerance` is the one validator.
  - **For PR B:** the fit must record the tolerance its purity rows were swept at
    (`ParameterSet(..., ms1_tolerance=...)`). Otherwise it is recorded as 10 ppm.
- **D45. E is marked a ranking statistic where a user meets it** (D39; science S5; boundaries §3).
  - `FEATURE_SET` gains `"calibrated": false`, stamped on every output.
  - The `model`, `scorer`, `ion_llr` and `ladder_precursor_scores` docstrings and the massspec CLAUDE.md
    `search.ladder` row say E orders candidates and is never a likelihood ratio, a probability or a PEP.
  - The science reviewer's analysis is recorded for the PI under "Still open". The model is unchanged.
- **D46. Feature version 3.** The merged §1.5 rule (an MS2 scan with one MS1 bracket takes its MS1
  there, `with_ms1_brackets`) changes a purity g for those pairs. Evidence written before it carries
  version 2 under the same parameters key, so the version is bumped and the two are never reduced
  together (boundaries 10). Version 2 was never released.
- **D47. The ladder's reducers join by run when they need the run** (on merging §1.5's Claude-review
  fixes, 8073855).
  - Since then a sweep reads the run's identity only for a reducer with a true `joins_by_run`.
  - Both ladder reducers say so when they carry window totals, or when they look a fitted offset up by
    run (`LadderContext.needs_run`: production, no `mu_run`, parameters with `run_offsets`).
  - Without that, the merge read a fitted offset as none, giving mu_source "none" and E at offset 0.
  - Scoring that needs the run and has none is now refused in `_ladder_cells` and in `score_ladder`.
  - A score that needs neither records `"run": null`. The acquisition id names it.
  - On merging into PR B the condition was widened: a run is also looked up by its identity for its
    fold, because a run the parameters know (`meta["runs"]`) is scored in its own fold only
    (`ParameterSet.scoring_fold`). Without the identity, a known run would read as unknown and could
    be scored in a fold trained on it. `needs_run` is therefore true whenever the parameters know runs,
    and `_ladder_cells` refuses before `scoring_fold`. Ion rows always join by run (F26).
  - Feature version 3 (D46) also covers §1.5's two purity changes from that review: the query's own
    signal counted by observed m/z (S1), and brackets chosen among the MS1 scans that acquired the
    window (S3). Version 3 has not been released, so it is not bumped again.
- **Smaller:** the scorer docstring no longer allows `all` at MS1. The second re-review's test module
  states which of its tests pass before (execution L4). The D40 test runs over both reducers (execution
  L2). The roll-up's refusals of an empty role and feature version 0 have tests (execution L3). The
  bundle hashing cost (execution L5) belongs to §1.5 and arrives with its merge.
- **D48. PR A on §1.3's fragment envelope (2026-12-27; merge 0aed855, then the adaptation commit).**
  - **What changed under E.** Since §1.3 (M7, decisions 26, 32 and 35), a shadow position on the ion's
    own isotopes is neither a hit nor exposed. The own positions are those whose summed share passes
    `ShadowSettings.own_floor` (10⁻⁶). A label counts at its enrichment (99 % by default), and every
    form is followed to `FORM_TAIL`.
  - **Unlabelled ions change too.** Upper shifts (k ≥ 4) of a large enough ion are its own. Lower
    shifts never are. On PR A's fixtures, 13 of 64 ions lose 1 to 5 exposed positions, which changes
    the E of 2 of 4 rows (for example 19.577 → 19.662).
  - **Nothing else changed E.** With own positions turned off (own_floor just below 1), the merge's
    rows equal 7955ae2's byte for byte, apart from `feature_version` (three seeds of PR A's run
    fixture, evidence and per-ion rows; a probe outside the repository).
  - **Feature version 4**, so v3 and v4 evidence are never reduced together. Neither version was
    released.
  - **The ladder's key** now records the plan's chemistry: `CHEMISTRY_REVISION` and the data its
    sequences and losses name, as `search.score` records it. The shadows' `own_floor`, `enrichment`
    and `label_enrichment` already entered the key through the sweep's settings.
  - **The test oracles** exclude own shifts. They take them from the independent oracle
    (`tests/_ladder_own.py` over `_own_isotope_oracle_f13e`), not from the code under test. The
    shadow-geometry tests moved their probe points to lower shifts, which are never own.
  - **Labelled plans are experimental.** `score_ladder` inherits §1.3's refusals: depleted global
    labels, two global labels of one element, and loss channels re-verified against their triggers. A
    labelled plan warns once, through `sweep`'s `begin_experimental`. Every ladder output carries
    `x.massspec.sweep.experimental`, and the mark also enters the ladder's key.
  - **`ladder_precursor_scores` keeps the mark.** It used to drop it. It now reads every input file's
    metadata, because a dataset's schema is its first file's.
  - **Not changed.** E's purity g for a labelled precursor uses the sweep's co-isolation share, which
    models the isolation envelope from M0 up. A labelled precursor's lighter forms are not in it. That
    is §1.3's isolation model, and it is experimental like every label path.
  - **Open, for the PI (the Claude review after the merge, science F3).** An ion's own H₂O and NH₃
    losses sit on the lower shadow shifts (−18 to −14 steps for a 1+ ion), which this rule calls never
    own, so a point of the ion's own loss counts as chance. Whether to treat them as own positions is
    the PI's decision; nothing here changes them.
  - **Corrected after the review (D50).** "Nothing else changed E" held for production only: under
    parity the own positions left h while the rate stayed over 40. Parity counts every position again
    (feature version 5).
  - Tests: `tests/test_massspec_search_ladder_merge_f13.py`.

### PR A after the §1.3 merge: the Claude review (2026-12-27)

Two Claude reviewers read 9ba7866 (boundaries and execution, `prA-m-boundaries.md`; science and execution,
`prA-m-science-exec.md`). Each fix has a test in `tests/test_massspec_search_ladder_merge_f13_review.py`
that fails on 9ba7866 (37 of its 39; the other 2 pin fields the old check already compared).

- **D49. The ladder's channels and shadows are compared field by field** (both reviewers' F1;
  boundaries F2).
  - `_check_channels` compares every `ChannelSettings` attribute with `for_ladder()`'s, not `to_dict()`.
    `to_dict()` leaves `fragment_isotopes` out at 1, so 2 and 3 were scored as the ladder: their M+1 and
    M+2 channels took the monoisotopic ions' classes.
  - Only the MS1 fields (`n_isotopes`, `isotope_offsets`, `top_isotopes`, `charge_range`,
    `fallback_charge_range`) are free, so a field added later is refused until it is named there.
  - The channel pass also refuses any fragment channel of isotope above 0, whatever the settings say.
  - The check is reached by `ladder_plan`, `score_ladder`, both reducers and `ladder_cells`
    (`check_sweep`, `check_population`).
  - `check_sweep` holds the MS2 shadows to `evidence.ladder_shadows(configuration)` on every field but
    `cells`, by attribute. Before, `own_floor`, `enrichment`, `label_enrichment` and `cap` were not
    compared, so a fit and a score could count chance under different floors.
- **D50. Parity counts all 40 positions, as the pilot did; feature version 5** (science F2).
  - Under parity, h had lost its own positions (D48) while the rate stayed (h + ½)/41 over all 40, so λ
    was biased low by up to 5/40 for large ions.
  - `ShadowSettings.exclude_own` (default true) is the sweep's option. When false, no position is
    own: `own_positions` and `QueryPlan.own_positions_at` return none, and the sweep's experimental
    mark leaves out the own-isotope path. `describe()` names it only when false, so every existing
    description and key is unchanged.
  - The ladder's parity shadows have `exclude_own=False` (`ladder_shadows("parity")`;
    `ladder_sweep_settings(configuration=...)`, which `score_ladder` passes). Production's are
    unchanged, as is the sweep's default.
  - Parity's rows change, so `FEATURE_SET["version"]` is 5. Production's rows are unchanged apart
    from the version. Version 4 was never released.
  - The test oracle already counted every position under parity; its comment and the schema's
    `chance_count` / `shadow_exposed` comments now say what each counts under each configuration
    (science F5).
- **D51. The precursor scores keep the mark whatever their input** (boundaries F3, science F4).
  - Arrow keeps only the first table's metadata in `pa.concat_tables` and in an in-memory dataset,
    so the mark cannot be read from metadata there.
  - Each evidence row now carries it: `experimental`, the JSON list of paths, null for none
    (`LadderEvidenceTable` v4).
  - `ladder_precursor_scores` takes the paths the rows name, then those in the metadata of every
    table, dataset, union child and file. An empty result is marked from metadata.
  - It also takes a list of tables, datasets and paths, each read with its own metadata.
  - Cost on 2,000 files: the metadata pass is 0.94 s cold (0.89 s at 9ba7866), and the whole call is
    3.4–3.5 s at both.
- **D52. A sweep's part files carry the mark and the feature set** (boundaries F4).
  - The sweep writes parts with each reducer's declared output schema, so both ladder reducers declare
    their outputs with `x.massspec.feature_set` and, when given `experimental` (`score_ladder` gives the
    whole plan's paths), the mark.
  - No change to the sweep was needed. The ladder key (`x.massspec.ladder.key`) is not on the parts,
    because it names the run, its analyzer and the offset applied, which are known only after the
    sweep. It stays on `SweepResult.table` / `write` and `result.metadata`.
  - A reducer used without `experimental` marks its rows from each batch's plan, but not its parts.
- **D53. A parameter set records the feature version it was fitted on** (boundaries F6, science note
  2).
  - `ParameterSet.feature_version` is part of the description, so it is part of the key, when given.
    It survives the table, a pickle and a snapshot.
  - `LadderContext` refuses a set of another version, so every scoring path refuses it.
  - None (the pilot's frozen parity set, a hand-made set) is not checked, and its key is unchanged, so
    the parameter table's schema is not bumped. An older reader refuses a set that records one, by its
    key.
  - **For PR B:** `fit_ladder` should pass `feature_version=` the version of the ion rows it read (at
    fit.py:1823), and refuse rows of several versions.
- **F5 (boundaries).** The directory case of `test_the_precursor_scores_keep_the_experimental_mark`
  puts the marked file first, in the middle of three, and last, and its rows' own mark is dropped, so
  reading only the first or only the last file fails it.
- **D63. A reducer's mark is the sweep's whole plan's, in every layout** (the Claude review of PR C
  after the merges, 2026-12-27: science F1, boundaries F3; the helper is shared, so it is fixed here).
  - `sweep` and `sweep_precursor_major` put the whole plan's experimental paths on the settings every
    batch sees (`SweepSettings._experimental`, like `_run` not a setting: neither compared nor
    recorded). A reducer with `experimental=None` marks its rows by them. It had marked them by its
    batch's plan, which under precursor-major is a unit's: a labelled target in no unit's reach left
    every row unmarked there and marked under scan-major. A batch made outside a sweep still takes its
    own plan's.
  - A given `experimental` must name every path the sweep's plan takes, or the batch is refused: `()`
    or another path wrote unmarked rows of an experimental sweep. A path beyond them only marks more
    and is taken (a fit's own paths are added the same way). `LadderIonReducer` checks it per batch
    too, as its outputs name it.
  - Only a tuple or list of distinct non-empty strings is taken: a generator was consumed by the check
    and became `()`, a dict was taken as its keys, and a set in hash order.
  - **Fails before:** 12 of the 20 tests in `test_massspec_search_ladder_marks_layout.py` fail on
    651705b; the other 8 are refusals the old check already made. The layout test fails with the
    sweep's paths ignored (a mutant).
- **D64. Codex's third review of PR A (2026-12-28, at f50a865): 3 High, 5 Medium, 3 Low, all fixed.**
  Each has a test in `test_massspec_search_ladder_codex_third.py`.
  - **H1, a purity at a channel's own MS1 tolerance.** A channel's own tolerance takes precedence
    over the sweep's (`sweep.engine`). Isotope channels at 30 ppm under a 10 ppm sweep gave purity
    0.5 for 0 under the parameters' key. `check_sweep` now refuses isotope channels with their own
    tolerance for a purity g. This matches the rule `check_raw_tolerance` already applies to
    fragment channels, and covers both reducers and `ladder_cells`.
  - **H2, parameter identities across inputs.** `ladder_precursor_scores` now decides per input
    whether it names its parameters. Before, one input without the column, even an empty one,
    dropped the column from every input, so two parameter sets were reduced under one `engine=`.
    - Each file of a dataset is checked by its physical schema, since a dataset's schema is one
      file's. Files that disagree are refused.
    - Under a caller's engine, rows that name their parameters and rows that name none are refused
      together. Empty inputs carry no weight.
  - **H3, a parameter array's layout.** NumPy lets a read-only array's strides be reassigned. A
    stride of 0 made every class read the first logit and moved E, while the key stayed.
    - `model.check_frozen` now checks every parameter array, `lam` included, when the parameters are
      checked, so before every batch (D40). It checks dtype float64, exact shape, packed strides,
      read-only, and memory that is an immutable `bytes`.
    - The bin edges are frozen arrays and are checked by value and layout (`check_edges`).
    - A pickled copy of a reducer with altered parameters reads the altered values and is refused by
      its key (D36).
  - **M1, the whole ladder per query.** `check_population` now checks each query's channels against
    the ladder `for_ladder()` defines (`_check_inventory`): every b and y ion at every bond and every
    fragment charge 1..min(2, max(1, z − 1)), once each, 2(L − 1)·n_z ions.
    - A plan compiled with `acquired_ranges` had dropped ions under the ladder's settings: 9 of 18
      ions scored under one key. Whether a scan acquired an ion is decided per scan, never at compile.
    - The check also refuses a duplicated ion in place of a missing one. A count alone would not.
  - **M2, a co-isolation share bound to its batch.** `CoIsolation.binding` is a digest of the batch's
    run, its MS1 tolerance, rule and channel-tolerance unit, its isolation, and its pairs by global
    query and scan (`windows.co_isolation_binding`). `ladder_cells` refuses a share bound to another
    batch. A share from a 30 ppm sweep had scored a 10 ppm batch whose local query and row numbers it
    shared.
  - **M3, populations and regimes in their own types.**
    - Targets' `is_decoy` must be boolean before compilation. A NaN had been cast to True, and 2 and 1
      to True, True.
    - The roll-up requires a boolean `is_decoy` and integer acquisition, charge, pass, fold, feature
      version and scan before grouping. A fold of 0.5 had been taken as held-out, and a feature
      version of 1.5 had named an engine "v1.5".
    - The roll-up then refuses two output rows with one `PRECURSOR_SCORE_KEY`.
  - **M4, a reducer's own experimental paths.** A reducer's paths beyond the sweep's (D63) were
    overwritten by the sweep's stamp in `table()` and `write()`. The sweep's final stamp now keeps the
    union: the reducer's own paths, then the sweep's (`engine._merge_experimental`, in both layouts).
    The new test also kills the "discard the extras" mutant, through the evidence rows' own mark.
  - **M5, the frozen replay's inputs.**
    - The replay now uses the scoring context's feature-version check (`evidence.check_feature_version`).
      The pilot's set records no version and is still taken.
    - Folds are checked in their own Arrow type before narrowing. A uint64 2⁶⁴ − 1 had wrapped to −1,
      pooled.
    - `shift_hits` must be whole numbers, refused before truncation. 0.75 added to every count had
      left E unchanged.
  - **L1, `ion_llr`'s inputs.**
    - It refuses inputs that are not one-dimensional or not of one length, `matched` that is not
      boolean, and a class or supply bin out of range.
    - For a matched ion it refuses a non-finite error, intensity or percentile, and a percentile
      outside [0, 1].
    - An unmatched ion's observations are not read and may be missing.
  - **L2, scalars as written.** `LadderParameters.from_dict` and `ParameterSet.from_table` pass
    `window_ppm`, `mu` and run offsets to their checks (D43) without `float()` first. `True`, `"20"`
    and `false` had been read under the written key.
  - **L3, a very broad width.** Production's truncated Gaussian is now taken as exp(−z²/2)/(√π·W·r(x)),
    with r(x) = erf(x)/x by its series, where x = W/(√2σ) < 10⁻⁴. It tends to the uniform 1/(2W).
    - At σ = 1e308 the direct form had underflowed and scored a match as a miss.
    - Every ordinary width keeps the direct form bit for bit, so no stored value changes and no
      version is bumped.
  - **Versions:** none. Ordinary inputs give the same rows and E as before: the frozen pilot replays to
    2.8 × 10⁻¹⁴, and the layout and worker tests are unchanged. Everything changed refuses inputs
    that had been read wrongly.
  - **Not fixed, deferred:** Codex's stage-key observation. With a null run identity (D47: no fitted
    offset, no window totals), the ladder's stage key does not change when the bundle's contents do.
    It is left to the stage-key chaining that will carry the upstream content identity.
  - **Fails before:** 36 of the 38 tests fail on f50a865. The other 2 hold behaviour that is meant to
    stay (an unmatched ion's missing observations; the whole ladder at charges 1, 2, 3 and 6).
    - 33 fail because nothing was refused, or on an assertion.
    - 2 fail with an IndexError instead of a refusal (a class of 360, a supply bin of 6).
    - 1 fails because `_check_inventory` is new. On f50a865 the plan's own evidence-key check already
      refuses an edited duplicate.
- **D65. A float32 log10 that depends on the CPU (2026-12-29, CI on #139).** `intensity_bins` took a
  float32 intensity's log10 with numpy's float32 kernel, whose last bit follows the CPU's SIMD path:
  on the GitHub runner `log10(float32(10000.001))` was one ulp above 4.0 (bin 4), on the workstation
  exactly 4.0 (bin 3, the correctly rounded value). It is now the float64 log10 rounded to float32,
  the same on every machine and equal to the workstation's (and so the frozen pilot's) value. The two
  tests that pin the case (`test_float32_inputs_are_binned_in_float32`,
  `test_pinned_replay_cases_at_the_edges`) failed in CI before and pass after; locally they passed
  either way, so no local test fails before. Every other transcendental in `search.ladder` is float64.
  The tests' own copy of the pilot's score (`_proto_llr`) took the same float32 kernel and failed the
  replay test on #140's runner; it now takes the correctly rounded value too, and PR B's pilot fit
  (`fit_pilot`), which binned with the same kernel, now calls `intensity_bins` (2026-12-30).

### 3.8 Design for the fit, PR B (2026-12-25)

Written before coding, on §3.6 B as revised by §3.7 (Codex's design review). Two fits share one
package, `massspec.search.ladder.fit`, and one trace, `core.stats.fit_trace`.

**The trace (`core.stats.fit_trace`).** Generic: any iterative fit in the package can use it.
- `FIT_TRACE_TABLE` (registered, `schema_version` 1), long form:
  - identity: `fit` (the fit's id), `stage`, `group` (e.g. the mode and fold), `iteration`;
  - values: `parameter`, `index`, `value`;
  - per row, null where it does not apply: `objective`, `max_rel_change`, `residual` (a solve's
    final Σ − target), `bracket` (its final bracket width), `pinned` (it ended at a bracket end),
    `converged`, `stop_reason`.
- `FitTrace`, a recorder: `record(stage, group, iteration, **arrays)`, `solve(...)` for a bisection,
  `end(stage, group, converged, stop_reason)` and `table()`.
- Every EM iteration writes its parameters and objective; every bisection solve its result, residual,
  bracket and pin.
- `trace_key(table)`, a BLAKE2b digest over the table's values in its canonical sort. The parameter
  set's metadata names it, so the parameter set's key covers it.

**Parity (`fit_pilot`).** The prototype's `pool_confident_replicate.fit`, `fit_pi`, `fit_a`,
`fit_kappa` and `hist_density`, ported step for step over the pilot's frozen row shape (the shape
`replay_pilot` reads, plus `label`, `s` and `fold`):
- the chance model from the control pairs' in-window ions: κ by 60-step bisection on log κ in [−6, 6],
  per class with ≥ 2,000 ions with +0.5 on the target, else global; f_N by `hist_density` of matched
  control percentiles;
- 60 EM iterations on the training pairs' matched in-window ions (λ_c, μ, σ_b clipped to
  [0.25, 100], f_R);
- the hierarchical π: four alternations at 24 coarse classes and 6 supply bins (+0.5 on both
  targets), then 120 and 360 classes shrunk toward their parents with k = 100, 50 bisections on
  [−12, 12] each;
- the fallbacks within a training fold: fewer than 500 training pairs takes the reference mode's
  parameters of the same fold (none: the mode is skipped, and the pairs it would score are recorded as
  unscored); fewer than 50,000 control ions borrows κ and f_N from the reference when there is one,
  else estimates them locally;
- modes and folds come from the rows (frozen), not from scan metadata or hashing.

Held to an oracle of the pilot's own code: the freeze script runs the pilot's `fit` on a subset of the
local pilot rows (a few hundred training and control pairs of the two fixture runs) and stores the
rows and the parameters it gave. The test requires the port to reproduce them to 1e-9 relative. A
bench script (`scripts/bench-ladder-fit.py`) refits the full local DDA set and compares the result
with protostar's `params.json` and E. That bench is not a unit test.

**Production (`fit_ladder`).**
- **Inputs.**
  - The ion rows of a fitting sweep (`LadderIonReducer`, eligible shadows, every candidate within ±R,
    one row per empty in-range cell), as one partitioned dataset per run.
  - The caller's membership table: `acquisition_id`, `query`, `scan`, `role` ∈ {`train`, `null`},
    and a canonical group key per acquisition.
  - The ion table gains `mode` and `rt`, so a row carries everything the fit reads.
- **Folds.** fold = xxh64(seed 0, UTF-8 of `<namespace>:<key>`) & 1. A missing or conflicting key is
  refused. The membership, group counts and per-mode support are recorded. A fold whose opposite fold
  has no usable training population is refused, never repaired by borrowing across folds. Parameters
  are stored by the fold they score; `meta` records which fold they were trained on.
- **Stage 1, offset calibration** (the raw candidate groups).
  - Each training cell with candidates in ±R is a group of n candidates.
  - The likelihood relative to all-background is (1 − λ_c) + (λ_c/n) Σ_j A_j/B_j, with:
    - A_j = N(x_j − μ_run; 0, σ_b) normalized on ±R, times f_R(r_j);
    - B_j = f_N(r_j)/(2R).
  - Posterior weights w_j come from the summands.
  - M-steps:
    - λ_c = (Σw + 1)/(groups + 2);
    - μ_run per (run, analyzer), by the precision-weighted mean;
    - σ_b by the weighted truncated-normal MLE on ±R, a bounded scalar solve per intensity bin on its
      sufficient statistics (Σw, Σw·d²);
    - f_R by the weighted histogram.
  - f_N comes from the null cells' candidates and is fixed.
  - The residual mean is 0; each run's offset carries it.
  - Stop: relative change ≤ 1e-6 (with a floor of 1e-9 near zero), or 200 iterations.
  - Each accepted iteration's objective is recorded. A decrease is a warning, and an error under
    `strict`.
  - A point claimed by several theoretical ions of a pair is used once: groups sharing a point within
    a scan are dropped from calibration.
  - A run with fewer than 50 effective anchors (Σw) gets μ_run = 0, flagged.
  - |μ_run| > R − W is an error asking for a wider R.
  - A held-out run's μ_run is solved by an E-step with the shared parameters frozen, over that run's
    anchors (`fit_offsets`).
- **Stage 2, the selected-channel model.** With the offsets frozen, every training and null cell
  selects its nearest candidate after the offset and tests |e| ≤ W (production's scoring rule).
  - κ_c: Σ q = hits over the null cells, one h per cell, misses included. The bisection and the
    2,000-cell rule are parity's.
  - f_N: the null hits' percentiles.
  - EM over the training cells:
    - E-step: r = π A_W f_R / (π A_W f_R + (1 − π) q B_W f_N) on hits, r = 0 on misses. A_W is the
      Gaussian normalized on ±W; B_W = 1/(2W).
    - M-step: π_{c,g} by parity's hierarchy with r as targets, all training cells as channels;
      σ_b by the truncated MLE on ±W; f_R by the weighted histogram.
  - The observed log-likelihood is recorded at every iteration.
  - Supply bins: 6 for a scan g, 12 for a purity g (§3.7 D3).
- **Fallbacks.** Within a training fold, as in parity, with the reference mode named by the caller (no
  default).
- **Outputs.**
  - a `ParameterSet` (objective `production`, μ = 0, `lam` the calibration λ_c);
  - `run_offsets` keyed by each run's `Ledger.source` and its analyzer;
  - `meta`: the membership digest, folds, supports, the code version and the trace key;
  - the trace.

**Streaming** (§3.7, H8).
- A first pass projects the fit's columns from the ion rows into a working dataset under `work_dir`:
  - int16 class, int8 bins and h, float32 x and percentile, the run index and the group boundaries;
  - training and null rows only, sorted by (run, query, scan, channel), one file per input fragment.
- Each EM iteration streams that working dataset fragment by fragment in a canonical (path) order and
  accumulates sufficient statistics in float64:
  - per class and supply bin: Σr and channels;
  - per intensity bin: Σw, Σw·d²;
  - per percentile bin: Σr;
  - per run: Σw·x/σ², Σw/σ².
- A cell's rows never straddle a fragment, since the reducer writes whole queries.
- Memory is bounded by the largest fragment and the statistics. A merge in canonical order makes the
  result independent of workers, layout and spill.

**p0 and s.** `ladder_p0(evidence, null)` is the rate Σ n_tight / Σ n_in_range over the null pairs
when they hold ≥ 1,000 channels; else over the off-target pairs (`header_match == 0`); else a given
pooled rate, else an error. `ladder_s` then gives s per pair, and the training pairs are those of the
caller's rule (the pilot: in-pool with s ≥ 4; offsets anchored on s ≥ 8).

**Tests.**
- The trace: schema, round trip, key stability, solve diagnostics.
- Parity's fit against the pilot's own fit on the frozen subset, to 1e-9 relative.
- κ against a hand-solved case.
- The hierarchy's targets.
- The fallbacks within a fold (fewer than 500 pairs, fewer than 50,000 null ions, a missing
  reference).
- Production on synthetic data drawn from the model, with a planted μ_run per run, σ, π and κ:
  - recovery within sampling error;
  - a non-decreasing objective;
  - two candidates per cell keeping responsibilities ≤ 1;
  - an offset past R − W refused;
  - a weak run flagged;
  - folds by hash, with refusals;
  - the same parameters from one fragment, from many, and from shuffled fragment order.

### 3.9 The production fit as built (2026-12-25, for the PI's review)

`search.ladder.fit` implements §3.8's production half. Where it departs from §3.8, and why (revised
after Codex's review of PR B, 2026-12-25: 9 high, 9 medium and 3 low findings, each fixed with a test
that fails on the code before, except the statistical notes kept at the end):

- **F1. μ_run's M-step is the exact truncated likelihood, not a precision-weighted mean.** The real
  candidate's density is a Gaussian about μ_run truncated to ±R. Its normalizer moves with μ_run, so
  the weighted mean is not the M-step. μ_run is a bounded scalar solve on the per-(fit, intensity bin)
  sufficient statistics, so the calibration is exact ECM and its objective, Beta(2, 2) and
  Dirichlet(2) priors included, cannot fall (tested). **No run is constrained during the ascent:** a
  run is judged weak (Σw < `min_anchors`) once, at the end, and is then selected and scored at
  μ_run = 0. Forcing a weak run's μ to 0 mid-fit had been no M-step, and Codex found the objective
  falling 91 nats (H4). (Revised by F19: a fold with a weak run is then calibrated again from the
  start with it held at 0, an ascent of its own.)
- **F2. Offsets start at the mode of the run's own raw errors.** μ = 0 leaves an offset of several
  ppm beyond the reach of a narrow σ. The start is a smoothed histogram mode within ±(R − W) (a grid
  that stays valid for R − W under the kernel's width, M1). The held-out solve starts there too,
  from the run's own rows: it had started from the joint calibration, which other runs of its fold
  move, and Codex moved a run's held-out offset from −2 to +2 ppm by changing another run (H1).
- **F3. The selected model is generalized EM.** π's hierarchy is a proposal, not an M-step: a
  proposal that lowers the penalized objective (the f_R prior included) is refused for that fit, and
  the step keeps the old π with the new σ and f_R, an exact conditional M-step (revised by F18: π
  then takes its own conditional M-step). The objective cannot
  fall (tested); each parameter's `extra` counts the refusals (`pi_refused`). The trace records each
  objective with the parameters that gave it, and the final parameters are evaluated once more (M5).
- **F4. π's hierarchy runs on (class × supply bin) counts.** It reads Σr and the channel count per
  (class, bin), not per-channel arrays. It equals parity's `_fit_pi` on the channels the counts
  stand for, to 1e-9 (tested). That is what makes streaming possible. **In production** a supply bin
  or coarse class with no channels is not solved toward the bracket end (+12, π = 0.98, which had
  scored a missing ion −3.9 nats, H6): the supply effects are centred (exposure-weighted mean 0, which
  also fixes the a + β ambiguity), an unseen bin takes β = 0, and an unsupported coarse class the
  pooled intercept. Solves left at a bracket end are counted (`pi_pinned`). Parity keeps the
  prototype's arithmetic.
- **F5. The ion table gains `mode`, not `rt`** (`LADDER_ION_TABLE` v2). Production's offset is one
  value per run and analyzer, so the fit reads no RT.
- **F6. `fit_offsets` gives runs the fit never saw their offsets** (protostar's 4,200 runs) by the
  fit's own held-out solve, over the same calibration layout, so on the fit's own rows it gives the
  fit's offsets bit for bit (tested). It resolves only the (mode, fold) its runs' training cells
  need, refuses another fold namespace or a run moved to another group, records the new runs' folds
  and groups, and appends to `offsets_added` (M2, M3).
- **F7. `ladder_ion_rows(bundle, targets, out)`** is the sweep that writes a fit's rows: eligible
  shadows, the same stamps as `score_ladder`, written part by part from a sweep on disk (it had read
  the whole output into memory, against invariant 3, H7). The fit checks a stamp against its R, W
  and supply covariate (M4).
- **F8. The working set is canonical.** The fit re-partitions the training and null rows one file
  per run, in acquisition-id order, sorted by (query, scan, channel, point), and sums in that order,
  so any partition of the input, in any order, with the runs table in any order, gives the same
  parameter key bit for bit (tested; Codex had changed a null hit and κ by reversing the file list,
  H8). Rules this brings:
  - a pair may span files; a row given twice is refused;
  - a cell with both an empty row and candidates is refused, and so are out-of-domain values
    (chance count outside 0–40, a negative point, a class or supply bin out of range, |x| > R); these
    had been clipped, wrapped or read as candidates (L1);
  - each fit runs in a directory of its own under `work_dir`, removed when it ends, and input
    discovery skips `work_dir` (M9).
- **F9. Every stage runs per training fold.** Calibration, selection and chance read only the runs of
  their training fold and converge on their own, so nothing of a scored fold enters the parameters
  that score it (H1's joint stopping test had leaked 5e-8).
- **F10. Anchors are points.** A training candidate whose (scan, point) another training cell of the
  run also holds (another channel or another query) leaves all those cells out of the calibration
  (§3.2). Codex had made one centroid claimed by 100 queries into 100 anchors (H5).
- **F11. The chance model and fallbacks are resolved before the EM.** A fit's κ and f_N are its own
  with `min_null_cells` null cells; else the reference mode's (same training fold), as the
  prototype borrows; else its own if it has a null hit; else none. The EM runs with the model the
  parameters keep: it had fitted with its own κ and then been given the reference's (H2; tested by
  rebuilding the trace's last objective through `ion_llr`). A (mode, scoring fold) without enough
  training pairs or a chance model takes the reference's parameters as an entry of its own
  (`extra["fitted_as"]`; `fallbacks` is no longer used by production); else it is skipped and
  recorded. A scoring fold nothing can score is refused (H3, H9). A κ solve at a bracket end is a
  warning (an error under `strict`).
- **F12. Convergence is the plan's contract.** A stage converges when both the largest relative
  parameter change and the objective's relative change are below `tolerance`; a stage that does
  not is warned about, recorded in each parameter's `extra` and in the metadata's `warnings`, and
  refused under `strict` (M6). The settings are checked when made.
- **F13. Provenance.** The metadata holds the code version, the deduplicated membership's digest,
  the ion rows' stamp keys, each run's anchors, calibration offset and weights, the skipped
  assignments and the warnings.
- **F14. Smaller fixes.** The pilot replay scores a skipped mode and fold 0, as the prototype does
  (an all-skipped pilot fit is refused, documented; M8). `ladder_p0` refuses rows of several
  acquisitions and a rate of 0 or 1 (L3). The fit trace flattens 2-D parameters, broadcasts a solve's
  scalar diagnostics, and frames its strings in the key (L2).

Revised again after Codex's re-review of the fixes (2026-12-25; the review stopped at its usage limit
after nine high findings, each fixed here with a test that fails on the code before):

- **F15. A training fold's calibration is computed in a layout of its own.** Its arrays, priors and
  stopping test run over the fold's own modes (those with training rows in its runs), in fit order,
  and are expanded into the output set afterwards. A mode that appeared only in the other fold had
  widened every reduction with zeros and added constant prior terms to the stopping test; Codex moved
  a fold-1 calibration offset by 2e-10 ppm, and so a null at the window's edge, κ and σ, by giving one
  null scan of a fold-0 run another mode. Now bit-identical (tested with a mode that sorts first, so
  every fit index moves). Within the fold each run's μ is solved over its own modes only.
- **F16. A held-out offset is solved in the layout of its run's own modes.** The slots other runs in
  the same call brought had shaped its sums: Codex's run moved by 3.6e-8 ppm beside a run of the other
  fold, enough to flip a weak decision at a threshold between the two weights. A run's offset and
  weight are now the same, bit for bit, alone or beside any runs, and equal the fit's own (tested).
- **F17. Memory.** The membership is split once by acquisition (a batch slices its acquisitions' pairs:
  0.02 ms at any size, against 0.2 ms at 18k pairs and 7.6 ms at 900k when filtered); the second pass
  reads one run's pieces as NumPy columns and sorts them one column at a time; an EM iteration reads
  only the hit files of fits still iterating (each run's file records the fits it holds). Codex's
  one-run probe (32,000 rows per fragment): peak RSS 22.7 / 143 / 414 MiB at 1 / 8 / 32 fragments
  before, 28.6 / 109 / 239 MiB now. **Deferred:** the second pass still holds one run's training and
  null rows (about 330 bytes a row, measured by the Claude review of PR B, X3: 44 MB per 134k rows
  added to a run, marginal; the 230 first written here was an estimate); bounding it by a batch needs an external merge with complete-cell
  carryover and point ownership partitioned by scan. A run's fitting rows are its training and null
  pairs' cells, so this is O(largest run), not O(dataset), unless one run is the whole job.
  `ladder_ion_rows` still streams the sweep's parts into one file (no memory cost, but one file where
  invariant 3 prefers parts); that is the scorer's side (below).
- **F18 (superseded by F27). The selected model is a safeguarded generalized EM.** π's hierarchy, run on the E-step's
  counts, is a proposal (the prototype's empirical-Bayes shrinkage, which no fixed objective has as
  its maximum). A proposal that lowers the observed penalized objective is refused, and π then takes
  the exact conditional M-step of its binomial Q, Σ r log π + (n − r) log(1 − π) with logit π =
  a_c + β_g, by block coordinate ascent (every class's a given β, every bin's β given a, each a
  monotone one-dimensional solve), from the old π: a GEM step, kept if it raises the objective. The
  guard is on the observed objective, which is what EM theory makes monotone and what convergence is
  judged on; it does not by itself prove Q rose, and an accepted hierarchy proposal is not claimed to
  be a GEM step (Codex measured Q falling 9e-5 on one accepted step while the observed objective rose).
  A fit whose step changes nothing only because the proposal was refused and the M-step did not raise
  the objective, with a non-zero gradient in π, has **stalled**: not converged, a problem (an error
  under `strict`). Codex's case (one class, eleven two-cell supply bins with one hit each, where the
  prototype's +0.5 hit pseudo-count makes the proposal lower the objective at every step) had kept π at
  its start, 0.5, and been reported converged at iteration 2; now bin 0 is at its raw fraction
  260/478, the objective 1.834 nats higher, converged in 3 iterations (tested). Each parameter's
  `extra` counts `pi_refused`, `pi_mstep` and says `stalled`. Consequence for the PI: where the
  hierarchy's shrinkage would cost likelihood, production π moves toward the likelihood's; parity
  keeps the prototype's hierarchy as it is.
- **F19. Weak runs are refitted at μ = 0.** Judging a run weak once, at the end (F1), left its freely
  centred offset in the widths: one training point centred on itself drove its bin's σ to the 0.25 ppm
  floor, which moved a strong run of the other fold from +3 to +5 ppm, and an all-weak fit learned
  nothing (π = 0.001, objective −360.95 where σ = 9.5 gives −356.76). Now weakness is judged on the free
  calibration and frozen; if a fold has a weak run, its calibration is run again from the start with
  its weak runs held at μ = 0, as they are then selected and scored (a fold without one is calibrated
  once, as before). The strong run is at +3.01 ppm, the all-weak fit's objective −307.4 (tested).
  **Open:** a σ bin estimated from a single point (σ = 8.0 from one weak point at +8 ppm) is still its
  maximum-likelihood value; whether sparsely supported widths should be pooled is a question for the PI.
- **F20. Explicit inputs are always read.** An explicit file inside `work_dir` had been dropped without a
  word (one run's training pairs lost, its offset gone, not flagged weak). Each fit now marks its own
  working directory (`.constellation-ladder-work`); a directory input gives every file below it but
  those under a marked directory, an explicit file inside one is refused, and an input that gives no
  file is an error (tested).
- **F21. A run keeps its identity across `fit_offsets` calls.** A new acquisition under a (source,
  analyzer) the parameters know, or a known acquisition under a new source or analyzer, is refused: one
  had overwritten another run's offset. `meta["runs"]` is the live registry (each run's source, analyzer,
  group, fold, offset, weight, weak, and whether the fit or `fit_offsets` made it); `meta["weak_runs"]`
  follows it (a run solved again and now weak had kept its old status); `offsets_added` keeps the
  history by acquisition with its analyzer. `fit.run_fold(parameters, source, analyzer)` gives a known
  run's fold, for the scorer (below). The re-review's test of new runs reused the fit's acquisition ids
  with new sources; it now uses ids of its own.
- **F22. The plan is recorded.** `meta["plan"]` says, for every (mode, scoring fold), whether it is
  scored by its own fit (`own`), the reference's (`reference`, with `fitted_as`), or `skipped`, and why
  (tested). Fallback entries keep `extra["fitted_as"]`.
- **F23. Membership is bound to targets; stamps are required.** The pairs table carries `target_id`, and
  a pair whose ion rows are of another target is refused: reversing a target and its decoy in an
  extraction had kept the stamp and silently trained on the decoy. Ion rows must carry a complete stamp
  (R, W, the supply covariate and its key); rows of another origin are fitted only with
  `unverified=True`, recorded in `meta["ion_rows"]`. A row of a training or null pair without its
  query, target, scan, mode, channel, class or supply bin, an empty mode, or a non-integer key column
  is refused (Codex's probes had fitted a null channel and a class of 0.9).
- **F24. The scorer's side, done with the merge of PR A's fixes** (re-review 3, 6, 7, 9; each tested
  against the code before the merge):
  - A (mode, scoring fold) the plan marks `skipped` is refused by `ParameterSet.resolve` with its
    reason, before any fallback is tried. Choice: refuse rather than leave pairs unscored, because
    production pairs scored 0 would compete as neutral evidence, and a real run is in one mode. The
    pilot replay keeps E = 0 for its skipped pairs, as the prototype did.
  - `parameter_mode` reports `extra["fitted_as"]` where the parameters stand in for another mode;
    dispatch still goes by the stored key.
  - `ParameterSet.run_fold` / `scoring_fold` (`fit.run_fold` delegates): a run the parameters know is
    scored in its own fold, the `fold` column says which, and a `fold=` that names the other fold is
    refused. A run they do not know, under parameters fitted per fold, needs a fold or `fit_offsets`.
    `score_ladder`'s stamp records the scoring fold.
  - `ladder_ion_rows` writes into a directory, one stamped Parquet file per sweep part (no consolidated
    file between stages). Its stamp is `score_ladder`'s: run, analyzer, acquisition, a digest of the
    compiled targets (each query's target id and the rest of its row), channels, sweep settings,
    output version, pass and role, under one key. Swapping a target and its decoy changes the key.
- **F25. The fit adopts PR A's re-review: D26's chance rate and D28's folds** (merge of `0ee7d96`).
  - The fit's chance model is production's: each cell's chance rate is (h + ½)/(n + 1), h its
    `shadow_exposed_hits` among the n `shadow_exposed` positions its scan acquired (ion table v3), not
    the pilot's `chance_count` of 40. Rows without the exposure (ion table before v3) are refused with
    a hint to extract them again; a null exposure, n outside 0..40 or h > n is refused.
  - κ's null-cell histograms and the training misses are indexed by a chance code n(n + 1)/2 + h, 861
    codes, the rate of each from `chance_rate(h, W, n)`. The misses are kept as their two margins,
    [fit, class, g] for π and [fit, class, code] for q (the objective reads nothing else), in place of
    the [fit, class, g, h] array: per fit 2.5 MB each for the null histogram and the code margin, 17 kB
    for the g margin (360 classes, 6 bins).
  - At full exposure every code's rate is the pilot's (h + ½)/41 exactly, so the parity replay and the
    pilot fixture are unchanged; a synthetic fit with half the positions acquired gives a lower κ for
    the same hits (tested).
  - Checked against Codex's second re-review of PR A, "D26 and what PR B must estimate" (its "Fit
    requirements" 1–4):
    - Adopted, as built before: folds by pool (xxh64 of the group) before any estimate, reference
      modes borrowed only from the training fold, skipped folds recorded apart from missing ones; every
      acquired null cell counted once, empty cells and misses included, its rows collapsed and checked
      to agree (now on both exposure fields too), the nearest measured point after the run's offset
      reselected with the stated ties, a hit within ±W; κ by moment calibration Σ q_i(κ) = Σ hits_i,
      +½ in a class of at least `min_kappa_cells` (2,000) null cells, 60 bisections on log κ in
      [−6, 6], the global κ for sparse classes, the reference mode's chance model below
      `min_null_cells` (50,000); f_N refitted from the selected null hits.
    - Added here: λ_i from `shadow_exposed_hits` and `shadow_exposed` (above); q clipped by the
      scorer's own `Q_CLIP`; stamped ion rows of another feature set than `FEATURE_SET` (version 2,
      D26's), or of none, refused; `meta["feature_set"]` and `meta["chance_model"]` (null cells, rate,
      prior, κ rule, clip, thresholds, deployment gates); per parameters `extra["chance"]` from the
      solve that made its κ: null cells and hits, the global log κ, its residual and whether it pinned,
      the classes with a κ of their own, those pinned (a target out of reach under the clip), the null
      cells whose q sits at either clip bound, and the null cells with exposure 0, below 20 and below
      40. Each tested against `bff5379`.
    - Deferred, recorded as deployment gates in `meta["chance_model"]` and not built: validating
      low exposure (n_a < 40, and n_a = 0, where the Jeffreys ½ gives q = 1 − 2^(−κW/20)) against
      held-out null cells, and the conditional selected-error density against production controls
      (Codex's finding I). Codex's pilot-control comparison (D26 loss 0.15094 against the pilot's
      0.15111 overall, 0.25731 against 0.27086 below full exposure, no cell below n = 20) supports D26
      but cannot validate production selection or zero exposure; the alternatives it names (a
      hierarchical prior by mode, local density and m/z; a missing-exposure stratum; q integrated over
      the Beta posterior instead of plugged in) wait for that data. Also deferred to the scorer's side
      (a separate fix of findings A–N): the provenance stamped on each ion-row partition, D27's
      measured-point rule against the pilot's raw shadows, and the acquired numerator in A.
- **F26. The fit after PR A's Claude review** (merge of `7955ae2`: D40–D47).
  - **The frozen parameter set (D41) had silently disabled two of the fit's guards.**
    - `ParameterSet.resolve` and `run_fold` tested `meta["plan"][…]` and `meta["runs"][…]` with
      `isinstance(…, dict)`. A frozen set's mappings are read-only `Mapping`s, so the tests failed.
    - So a mode the fit skipped was scored by its fallback.
    - And a run the parameters know was read as unknown, so it could be scored in a fold trained on it.
    - Both now test `Mapping`. The two tests that held them (Codex's re-review of PR B, #6 and #7) went
      red on the merge, and they are the tests of this fix.
  - **Ion rows always name their run.** Since §1.5's Claude review, a sweep reads the run's identity only
    for a reducer that joins by run. The ion rows' stamp therefore recorded `"run": null`. A fit keys
    every run's offset and fold by that identity, so `LadderIonReducer.joins_by_run` is always true.
    Its cost depends on the layout (the Claude review of PR B, X6, measured): scan-major reads the bundle
    twice for each extraction (939 MiB hashed against 0, 29 s against 30 s warm), precursor-major (the
    default) reads it once with or without it (469 MiB either way).
  - **A purity fit records the MS1 tolerance its rows were swept at (D44).**
    - Purity parameter sets had all said 10 ppm, whatever their rows were swept at, so a scoring sweep
      at 10 ppm was admitted for parameters fitted on rows of 30 ppm.
    - `fit_ladder` now takes the tolerance every stamp records (`ladder_ion_rows` records it). For
      unstamped rows it takes `FitSettings.ms1_tolerance`, which must agree with the stamps when both
      are given.
    - It refuses all of these, so an unknown tolerance never becomes the default:
      - stamps of two tolerances;
      - a purity stamp with none;
      - a setting that contradicts the stamps;
      - unstamped rows with no setting.
    - A scan fit takes none.
  - **`fit_offsets` checks the rows against the set it extends.** It refuses rows of another MS1
    tolerance, or of another supply covariate, than the parameters'. Before, it checked only the window.
  - **Unscored ion rows (a fit's) carry `parameters` null.** They carry the context's fold, never null,
    and the feature version (ion table v4, D42). The fit reads v4. Its guard against another feature set
    is the stamp's, as in F25.
  - **Not done, noted:** the runs table's `source` is the caller's. A stamp's `run` could be checked
    against it per acquisition, a check between a supplied and a derived value, which is left for the
    fit's own review. (Done by F30.)
  - D28: the fit stores per-fold parameters only; `scoring_fold` gives a known run its own fold, so
    under `resolve`'s strict folds its pairs never reach pooled parameters, deployment asked for or
    not. A run the parameters do not know, under per-fold parameters, still needs a fold or
    `fit_offsets`. No change in behaviour, the docstring says so.
- **F27. π is the hierarchy's fixed point; the fit makes no monotonicity claim (the Claude review of
  PR B, S1 and S5; for the PI and Codex's sign-off).**
  - **What F18 did.** The hierarchy is not monotone, so near its own fixed point a proposal could lower the
    observed objective by more than 1e-12 relative and be refused. From the conditional M-step's π every
    later proposal shrinks away from the conditional optimum and lowers the objective, so it was refused
    for good: one refusal put a fit at the MLE, none left it at the hierarchy. On the science review's
    generator, seeds 2 and 3, fold 0's parameters ended at the MLE (14 and 17 refusals) and fold 1's at
    the hierarchy (0 refusals), 0.79 and 0.97 nats apart with max |Δπ| 0.018 and 0.020, both "converged"
    with no warning. Which estimator a fit used depended on its path, and `max_iter` or `tolerance` could
    flip it.
  - **Considered first: a MAP prior** whose maximum is the hierarchy's shrinkage, with a monotone EM. It
    is not clean: the prototype's hierarchy (moment-matched Beta per class, k = 100 pseudo-counts, its +½
    pseudo-count per bin, the production fallbacks of F11) is an empirical-Bayes plug-in that no fixed
    prior on (a, β) has as its maximum. A MAP form would be a new model with its own hyperpriors, which is
    the PI's design question, and would break parity with the prototype's π.
  - **Decided: the hierarchy is accepted unconditionally**, as in the prototype. Every step takes the
    hierarchy's π on the E-step's counts with σ's and f_R's exact M-steps, so a fit ends at the
    hierarchy's fixed point: π equal to the hierarchy of its own E-step. The refusal, the conditional
    M-step (`_pi_mstep`, `_pi_gradient`), `stalled`, `pi_refused` and `pi_mstep` are gone.
  - **What it does not maximize.** The observed penalized objective (the log likelihood of the training
    cells plus the f_R prior) is still computed and traced each step, but not required to rise, and a fall
    is no longer a problem. The hierarchy maximizes no objective; at its fixed point π sits 0.6–1.0 nats
    of objective below the conditional MLE on the generator above. Calibration (stage 1) is unchanged:
    exact ECM, monotone, a fall still a problem.
  - **Recorded per parameters:** `pi_estimator` ("hierarchy") and `pi_fixed_point_gap`, the largest
    |π − hierarchy(E-step at π)| over the (class, bin) cells with exposure.
  - **Convergence (S5).** A fit converges when its parameters and objective stop moving. a and β are
    logits, and their change is now absolute near 0 (relative to max(|x|, 1)): a logit of 0.002 moved by
    the hierarchy's own solve precision (1e-9) had changed 5e-7 relative. `FitSettings` refuses a
    `tolerance` below `MIN_TOLERANCE` = 1e-7, because σ's bounded solve ends within about √ε ≈ 1.5e-8
    relative of its optimum. At 1e-8 a fit at its fixed point (gap 1e-10) had run 1,000 iterations
    unconverged.
  - **Measured** (the science probe `probe_tol.py`, run on this code as
    `scratchpad/fixb/s1_probe.py`, seeds 2 and 3): every fit is at the hierarchy. Fold 0 of seed 2 now
    sits 0.752 nats below the MLE (max |π − π_MLE| 0.018); fold 0 of seed 3 sits 0.620 nats below (0.016).
    Fold 1 is unchanged: 0.794 and 0.972 nats. π agrees to 1e-4 across (tolerance, max_iter) =
    (1e-6, 200), (1e-7, 1000) and (1e-6, 15). Every converging fit takes 28–35 iterations, its gap
    ≤ 3.7e-9. Codex's 12-bin case (F18's test) now ends at the hierarchy, π₀ shrunk from 260/478, and
    converges under strict.
  - **Pilot parity is unaffected.** `fit_pilot` is the prototype's own loop, which takes the hierarchy
    at every step.
  - **For the PI:** whether π should become a MAP estimate with explicit hyperpriors (a monotone EM, an
    objective that is maximized). **For Codex's sign-off:** this replaces F18, which Codex's re-review
    asked for.
- **F28. σ of an intensity bin without data, and σ at a bound (the Claude review of PR B, S2).**
  - A bin with no weight (Σw < 1e-9) had kept σ's start, 3.0 ppm. It now takes the fit's pooled σ, solved
    on every bin's statistics summed, in calibration and in the selected model (one helper,
    `_sigma_bins`). The bin adds nothing to the objective, so no likelihood changes, only what a scorer
    gives a cell of that bin. The bins pooled are recorded (`sigma_pooled` in `extra` and in
    `extra["calibration"]`).
  - A bin with data whose σ ends at a bound of [0.25, 15] ppm keeps its MLE, so the objective is still
    the one maximized. Every σ is now a bracketed solve in the trace (`parameter` "sigma", whose `pinned`
    column marks the bounds; before, no row recorded a σ pin). Bins pinned with data are recorded
    (`sigma_pinned`) and warned. The warning is a note `strict` does not raise: a σ at a bound is its
    bin's MLE, and on the science review's data and the test generator it marks bins of chance points
    alone (real ions planted from log10 I = 4, chance from 3), not a failed fit.
  - Pooling a pinned bin with its neighbours, or a prior on σ(I), would change the model (σ's bounds
    are the prototype's). That is the PI's question; until then the pin is said, not hidden.
- **F29. κ's moment equation is over cells with exposure (the Claude review of PR B, S4).** A null cell
  of n = 0 (chance code 0) has D26's prior rate alone, p = ½, which says nothing of κ. In the equation
  it pulled κ, and so every other cell's q, towards that prior: κ 0.92 → 0.83 → 0.59 at 0 / 5 / 20 %
  of cells with n = 0, a chance match in a full-exposure cell credited 0.42 nats too much at 20 %.
  The fit now drops those cells and their hits (`_Selection.hits_n0`) from the global and per-class
  solves. Scoring still gives an n = 0 cell the prior's rate × κ. Recorded per fit: `kappa_cells`,
  `kappa_hits` and `null_hits_exposure_0` beside `exposure_0`. The Jeffreys/Jensen bias of
  −log(1 − (h + ½)/41) that κ absorbs (0.92 at no contamination) is noted, not changed. It belongs to
  E's null (D39, D45) and is the PI's question.
- **F30. The fit reads only what a sweep of the named run wrote (the Claude review of PR B, H1, S3, X1,
  M2, M3, L4–L9, X2).**
  - **Run identity.** Every stamp must name its run, analyzer, acquisition and fold. Per acquisition the
    stamped (run, analyzer) must equal the runs table's (source, analyzer). The stamp's acquisition must
    equal its rows'. One run under two acquisitions is refused, and so are two runs under one
    acquisition (two bundles swept under `ladder_ion_rows`' default acquisition 0). One check,
    `_check_runs`, serves `fit_ladder` and `fit_offsets`.
    - The registry (`meta["runs"]`) therefore holds the stamped run, so `fit_offsets` (F21's
      `_check_identity`) refuses a known run under a new acquisition or a known acquisition under a new
      source.
    - Each run records `identity_checked`. It is false only for an acquisition no stamped rows name:
      unstamped rows under `unverified`, or a run with no rows.
    - Before, a runs table of file stems lost every fitted offset at scoring (μ = 0, `mu_source`
      "none"), and `scoring_fold` admitted the fold trained on the run (X1, end to end through two bundle
      sweeps: −4.91 ppm fitted, 0 applied).
  - **Rows a scorer wrote** (a stamp of a context with parameters) are refused, and so is any row whose
    `parameters` is not null, whose `feature_version` is not the fit's, or whose `fold` is not its
    stamp's (M2).
  - **Parameters of another feature set** are refused by `LadderScorer`, by `LadderIonReducer` and by
    `fit_offsets` (`scorer.check_feature_set`; a production set without the record is refused too), with
    an "older version; fit them again" message (M3). `meta["code"]` and each `offsets_added` entry record
    `__version__+git.<describe --always --dirty>`, or say the commit is unknown outside a checkout.
  - **Lows.**
    - L4: unstamped purity rows need `FitSettings.ms1_tolerance` even beside stamped rows.
    - L5: `offsets_added` records its settings (`min_anchors` and the rest) and code.
    - L6: `FitSettings` keeps one canonical type per value (floats through `check_number`, counts that
      must be ints, a bool `strict`, a known supply, non-empty names), so 20 and 20.0 give one key and
      True is not 1 ppm.
    - L7: ids must be integer-typed, and an empty pairs table is refused with that said.
    - L8: `fit_pilot` refuses masks that are not boolean (a NaN had become True) and folds other than 0
      or 1 (`check_fold` admits 2..127 and −1, which the pilot's two folds skipped silently).
    - L9: `ladder_p0` refuses null counts and a numeric mask.
  - **X2.** Tests now hold three of F25's pieces that mutations had undone with every test green: a
    cell's rows agreeing on their shadow exposure and hits, the fit's q equal to `model.q_prob` with its
    clip, and `exposure_0`. The second `needs_run` refusals (`evidence.py` in the offset branch,
    `score_ladder`) were unreachable: `_ladder_cells` refuses first, and the sweep reads the identity for
    any reducer that joins by run, reduced or not. They are removed, and the one in `_ladder_cells` kept.
  - **Recorded, not changed.**
    - X5: pass 1 joins each batch to its acquisitions' whole membership, O(rows/1M × pairs) per run:
      65 ms to 2.7 s per 1M-row batch from 0.25M to 16M pairs. That is negligible at plausible training
      plus null sizes. A sorted merge in pass 2 (O(rows + pairs)) is the fix if both grow.
    - X4: about 30 MB and linear time per mode at fixed rows.
    - The science review's parity check of the prototype's driver (mode order, reference fallback, the
      κ/f_N borrow, skipping) against `fit_pilot` gave identical parameters and E to 8.9e-15. It needs
      protostar's source (it imports the pilot read-only from
      `~/projects/protostar/pipelines/experiments/pilots`) and pandas, so it stays a probe and not a test:
      `PYTHONPATH=<this checkout> python /var/tmp/claude-review/prB-science/probe_pilot_driver.py`.
      Promoting it to a test means freezing the prototype driver's outputs as the fit's fixture already
      freezes its `fit` (`scripts/freeze-ladder-pilot-fit-fixture.py`).
- **Not done in PR B.**
  - The bench against protostar's `params.json` (`scripts/bench-ladder-fit.py`) needs the full
    local DDA set and is left for the PI's protostar run.
  - Run identity is `sweep.engine.run_identity`, a content digest since §1.5's second review; the
    runs table's `source` is whatever it gives.
  - Codex's statistical notes kept as open questions for the PI: the selected-channel density is
    uniform for chance points, while the nearest of a Poisson background is not (at t = 2 expected
    points in ±W, 73 % fall in the inner half, not 50 %); and whether the percentile mark may be
    modelled apart from intensity. σ's bounds are [0.25, 15] ppm (the prototype clips σ² to
    [0.25, 100], σ in [0.5, 10]). The arithmetic is NumPy and SciPy (scalar bounded solves and
    bincount reductions), not torch; a benchmark at §6.5's scale decides whether that changes.

### 3.9a The fit on PR A after the §1.3 merge (2026-12-27)

PR A (82d0876) merged in (0ec0ef0): its rows are feature version 5 (own isotopes excluded from the
chance count in production, every position counted under parity, D50), the evidence table v4 (an
`experimental` column, D51), channel and shadow settings held field by field (D49).

- **D54. A fitted set records its feature version and carries the rows' experimental mark.**
  - `fit_ladder` passes `feature_version=FEATURE_SET["version"]` to `ParameterSet` (PR A's D53), so
    `LadderContext` refuses the set for rows of any other version; `meta["feature_set"]` and
    `check_feature_set` stay as they were. One version per fit was already enforced: every stamp's
    feature set must be the code's, and every row's `feature_version` column too (`_check_regime`),
    so rows of version 4 are refused with "extract the rows again".
  - `_stamps` reads each input file's experimental mark (`x.massspec.sweep.experimental`, which PR A's
    reducers put on their outputs and part files, D52), stamped or not, in the order first named.
    A fit of marked rows warns once (`ExperimentalWarning`, the sweep's wording), records the paths
    in `meta["experimental"]` (inside the parameters' key) and marks the trace table. `fit_offsets`
    adds the paths of its rows to the set's own.
  - Not done: a scorer using a marked set does not mark its own rows. An unlabelled plan scored
    with parameters fitted on labelled rows is, strictly, experimental too; left for the PI.
- **Fitted numbers.** No test fixture or pinned number of PR B came from version-4 rows: the pilot
  fixtures (`tests/data/ladder_pilot*`) are the prototype's own rows and parity parameters, and the
  production tests fit synthetic rows made in the test. Any set fitted on version-4 rows must be
  fitted again (it is refused). Corrected by the review below (D62): the figures first given here
  ("mean exposure 39.9 → 34.6, present ions' chance count 2.65 → 0.81, so λ falls for present ions")
  were PR A's simulation (`p5/present.py`), not real rows; the real-row numbers are in D62.

### PR B after the PR A merge: the Claude review (2026-12-27)

Two Claude reviewers read 8bd7615 against a2912b0 (boundaries; science and execution, the latter on
two real Orbitrap DIA runs, 72292 MOCK and PR8, 1,500 EncyclopeDIA identifications each and their
pseudo-reversed decoys). They found two Medium defects and seven Low; all are fixed here, each with a
test in `tests/test_massspec_search_ladder_fit_merge_prA_review.py` that fails on 8bd7615.

- **D55. A set fitted before D54 is refused wherever it would score** (boundaries F1, Medium).
  `LadderContext` checked `feature_version` only when the set recorded one, and every production set
  fitted before D54 records none, so `ladder_cells` (which takes a context and never called
  `check_feature_set`) scored version-5 features with a version-3 fit. `LadderContext.__post_init__`
  now applies `check_feature_set` itself. And `LADDER_PARAMETER_TABLE` is v4: a v3 table of a
  production fit is refused on load ("fitted before fits recorded the feature version of their
  rows"); a v3 table of any other set (the pilot's checked-in `tests/data/ladder_pilot/
  parameters.parquet`, a hand-built set) is read as before, so the pilot fixtures need no rewrite.
- **D56. Experimental paths in one order: sorted** (boundaries F2, science F5). The fit recorded the
  paths in the order its input files were first named, and the list is in the key, so the same rows
  named in another order gave another key. The union is now sorted (`sweep.queries.
  canonical_experimental`) in the fit, in `fit_offsets`' merge of the set's and the rows' paths, and
  in the precursor scores' mark (`_experimental_paths`). A sweep's own mark keeps the plan's order,
  which is fixed by the plan.
- **D57. A mark is checked** (boundaries F3). One reader (`sweep.queries.experimental_paths_of`) for
  the fit and the scorer: a mark is a JSON list of distinct non-empty strings; anything else
  (`"abc"`, which became three paths; `[1, null]`; `{}`; `null`, which raised a TypeError; text that
  is not JSON) is refused with a ValueError naming the file.
- **D58. A stamped file's mark is read from its ladder stamp too** (boundaries F4, science F4). The
  stamp's sweep record holds the stamps the sweep put on the output, the mark among them. A stamped
  file whose stamp and top-level mark name different paths (one of them absent included) is refused
  ("extract the rows again").
- **D59. Rows that record no feature version give a set that records none** (boundaries F5). The fit
  wrote the code's version into every set, so `unverified` rows without a `feature_version` column
  (rows of version 3 or 4 with it dropped, say) gave a set claiming version 5. Such a fit now records
  `feature_version=None`, and `check_feature_set` refuses a production set of no version wherever it
  scores (the context, `LadderScorer`, `LadderIonReducer`). `fit_offsets` still gives it offsets
  (`check_feature_set(..., scoring=False)`). The test fixtures that stand for `ladder_ion_rows`' output
  (`_stamped`, PR B's `_write`) now write the column, as the producer does.
- **D60. Parameters fitted on labelled rows mark every score made with them** (science F2, Medium;
  D54 had left it for the PI, and the session lead decided it). A labelled set scored an unlabelled
  plan with no warning, a null `experimental` column on every evidence row, and no mark in the
  metadata, so downstream FDR could not tell. Now the set's `meta["experimental"]` is added to the
  plan's paths, after them: in every evidence row's `experimental`, in the reducers' output schemas
  (`_output_experimental`), and in `score_ladder`'s output metadata, which the sweep had stamped with
  the plan's paths alone. `LadderScorer` and `LadderIonReducer` warn (`ExperimentalWarning`, "these
  parameters were fitted on labelled rows") when given a marked set, and `fit_offsets` warns for the
  set's paths its rows do not already name.
- **D61. Low exposure is judged against what each cell could expose** (boundaries F6, science F3).
  Since PR A's D50 production excludes an ion's own isotopes from its shadow positions, so most cells
  expose fewer than 40 with every position acquired: on the real Orbitrap rows 88.2 % of cells are
  below 40 at version 5, against 1.7 % at version 3. The diagnostic `exposure_below_40` and the
  deployment gate "n_a < 40" had stopped meaning low exposure. `LADDER_ION_TABLE` is v5 with
  `shadow_exposable`: the shifts less the ion's own isotopes' (`sweep.shadows.exposure` with no
  ledger; 40 under parity), null where `shadow_exposed` is. The fit checks `shadow_exposed ≤
  shadow_exposable ≤ 40` and reports, per κ solve, `exposure_below_exposable` (null cells whose scan
  left some of their exposable positions unacquired) and `exposable_unknown` (null cells whose rows
  have no `shadow_exposable`, which only rows before v5 lack: the column is the diagnostic's alone, so
  such rows are still read). `exposure_0` and `exposure_below_20` stay. The gate reads "low exposure
  (n_a below the cell's exposable positions …; n_a = 0)". The rate itself is unchanged: it was
  always over `shadow_exposed`.
- **D62. The fitted numbers on real rows** (science F1, the plan's text). Measured by the science
  reviewer on MOCK and PR8 (1.75M ion rows and 875k null cells per commit), v3 (a2912b0) against v5
  (8bd7615):
  - Present-hit cells: h 5.15 → 4.83, exposure 39.48 → 36.58, λ mean 0.1573 → 0.1592 (it *rises*),
    median 0.144 → 0.134. Null cells: λ mean 0.1145 → 0.1159.
  - Why so little moves: the shifts are ±4..23 positions, so the own isotopes excluded are M+4 and
    above, which a real Orbitrap spectrum rarely holds; the per-position rate barely moves
    (0.1306 → 0.1313).
  - Fitted: run offsets, calibration λ and f_N identical; κ ×0.987 (fold 0) and ×0.988 (fold 1),
    median 1.70 → 1.68; `a` max |Δ| 0.15 and 0.51; β max |Δ| 0.018; σ 0.009 ppm. The EM ascends and
    converges in both; parameters are bit-identical across layout, worker count and input order; the
    fit's cost is unchanged (24–28 s, 319 MB peak).
  - The scorer's LLR equals an independent recomputation from the fit's own rows to 8.6e-14.

Low, not changed: nothing. Versions: `LADDER_PARAMETER_TABLE` 3 → 4, `LADDER_ION_TABLE` 4 → 5; the
feature set stays version 5 (E is unchanged).

### PR B after the PR A merge: Codex's review (2026-12-28)

At `e9a9e00` Codex (medium) found 3 High, 7 Medium and 4 Low, each reproduced by a probe
(`/var/tmp/ladder-review/codex/prB-review.md`); its independent recomputation of the posterior, π's
hierarchy, κ's moments and f_R agreed to 1e-7 and recovered planted offsets, and the frozen pilot's
parity held. Each fix has a test in `tests/test_massspec_search_ladder_fit_codex_review.py`; all 23
fail on `e9a9e00`.

- **F31. What a fit, its offsets and its traces will take** (session lead's decisions where Codex
  offered a choice).
  - **H1.** A fit needs training pairs of its own whatever `min_train_pairs` says: with 0 a mode of
    null rows alone was fitted, π its hierarchy's upper bracket (0.98). Such a mode now borrows the
    reference mode's parameters of the same fold, as any mode short of pairs does (F22), or is skipped.
  - **H2.** A run is *requested* when the membership names training pairs of it. A requested run
    whose rows gave no training cell is weak, of held-out weight 0, with no offset, in `fit_offsets`
    (its earlier offset is cleared, not kept) and in `fit_ladder` (it had been recorded with zero
    anchors and `weak=False`). Chosen over refusing the recalibration: §3.2 scores a run without
    anchors at μ_run = 0, which is what weak says. A run the runs table lists with no pairs and no
    rows is absent, as before.
  - **H3.** `ladder_ion_rows` writes into a new or empty directory and refuses any other
    (`FileExistsError`), the convention of a bundle's output (`bundle._check_replaceable`), checked
    before the sweep: the surplus parts of an earlier extraction had been read by a fit as its rows.
  - **M1.** `fit_offsets` on rows without a `feature_version` column gives a set that records none (a
    warning; `check_feature_set` refuses it where it scores), as `fit_ladder` does (D59); it had kept
    the set's version.
  - **M2.** The join keys (acquisition, query, scan) are checked for nulls before the membership
    join, which had dropped such rows unseen.
  - **M3.** A row with a measured error, intensity or percentile and no point index is refused
    (null or NaN measures nothing; a row with a point was already required to be finite).
  - **M4.** A class's own κ needs cells of its own whatever `min_kappa_cells` says (0 solved every
    class, a class of none running to κ ≈ 403); a class or supply bin of π's hierarchy with no channels
    keeps its parent's value exactly in production (with `prior_k=0` it ran to −12). With shrinkage the
    parent's value was already the solve's to within its bisection: on the synthetic fit the 72 empty
    classes of 360 move by at most 8.4e-15, and every other parameter and offset is bit-identical.
  - **M5.** A class κ at a bracket end is a problem (an error under `strict`, else a warning), as the
    global κ was (F11); `classes_pinned` still lists them.
  - **M6** (a direct reducer's metadata drops the fitted parameters' experimental paths) is left to the
    merge of PR A's fix of the same defect (its M4), which makes the union at the sweep boundary. After
    that merge, `tests/test_massspec_search_ladder_fit_marks.py` holds it: fitted parameters with a path
    of their own, a labelled plan, both layouts; `table()` and the files `_write_parts` publishes name
    the union (2 of 2 fail on 856c253). The sweep's internal spill parts keep the reducer's own mark;
    nothing reads them but the sweep.
  - **M7.** `fit_pilot_mode` checks its masks as `fit_pilot` does (boolean, one per ion row or pair)
    and both refuse overlapping training and control pairs and `n_iter < 1`.
  - **L1.** `pi_pinned` counts each solve kept, judged where it was solved (before centring): supply
    bins, the coarse and pooled intercepts, and the supported 120- and 360-class intercepts. A
    per-bisection trace record of the production hierarchy is not added (`_fit_pi_weighted` has no
    trace; the pilot's has one).
  - **L2.** `trace_key` refuses a trace with two rows of one identity, and the selected model's final
    σ is recorded once, as its bracketed solve (it was a parameter row too, and the digest depended
    on row order).
  - **L3.** The pilot's EM trace records each iteration's objective with the parameters it was
    evaluated at (before the update), and the returned parameters with their own objective at
    iteration `n_iter`; the prototype's 60 updates and returned parameters are unchanged.
  - **L4.** `ladder_p0` takes integer counts with 0 ≤ `n_tight` ≤ `n_in_range` row by row.
  - **Pair consistency** (Codex's boundary note). The cells of one (query, scan) agree on mode and
    supply bin; a pair split across modes had counted as a training pair of the first only.
  - **Versions:** none. The trace digests in `meta["trace"]` of new fits differ (L2, L3), so a refit
    gives a new parameter key; tables already written are read as before.

### 3.10 Competition, PR C, as built (2026-12-25, for the PI's review)

`search.ladder.compete` implements §3.5, on §2's family keys (`library.families.peptide_families`,
joined to targets by `peptide_id`).

- **Pass 1** is a sweep reducer, `LadderCompetitor`. It scores every eligible (query, MS2 scan) pair
  as `LadderScorer` does, with the same `ladder_cells`, context and setup, shared through
  `scorer._ladder_setup`. For each reduce call (a partition) and each scan it keeps three things in
  `LADDER_PARTIAL_TABLE`:
  - the top K (default 20);
  - the best member of each of its two best identity families;
  - its best decoy.

  It writes the counts of what it scored to `LADDER_SCAN_COUNT_TABLE`, and the queries it scored to
  `LADDER_SCORED_QUERY_TABLE` (C8).
- **Order** is E descending, then precursor id (null last), target id and query, all ascending. The
  same key decides every rank, in every partition and layout.
- **`merge_partials`** gives `LADDER_CANDIDATE_TABLE`: the global top K per scan with their rank, the
  identity margin and its competitor (query, target, precursor, E, charge, Δ neutral mass, decoy or
  not), the scan's best decoy and its candidate and decoy counts. The merge is exact, for the reasons
  §3.5 gives. A property test splits random candidates, ties included, into random partitions and
  compares the merge (and `localize`, on pass-2 rows split again) with brute force. The rank-21 case
  has a test of its own, with the runner-up behind K rows of the leader's family in its own partition.
- **Pass 2** (`localization=True`) is a reducer of its own, `LadderLocalizer`. It rescores the members
  of the top-K candidates' identity families on the pass-1 plan narrowed to them (`QueryPlan.take`, so
  every query keeps its pass-1 number). Per requested (scan, identity family), it keeps the best member
  of each of the two best localization families; `localize` gives each candidate its localization
  margin over the best member of its family with another localization family at that scan (reason
  `none eligible` where there is none). It writes ion rows for the rank-1 candidates alone
  (`leader_ions`), in the order scan, query, channel. Its E equal pass 1's, since it is one scorer
  with one setup, and `localize` refuses a candidate whose group pass 2 did not score or whose E it
  scored otherwise.
- **Decisions.**
  - C1. The identity margin is taken over targets and decoys alike. A decoy is a candidate like any
    other, which is the target–decoy convention. The best decoy is reported apart. *Revised after
    Codex's review of PR C (M5):* a margin over targets alone cannot be derived from what is kept.
    When a decoy is the best other family, the best target of another family may be anywhere below
    it, and two searches that differ only there give the same row. No targets-only statistic is
    added; if one is wanted, the partitions must keep the best members of the two best *target*
    families as well, which is the same merge argument.
  - C2. Multi-parent deletions (§3.7, M8) need nothing here. A deletion and each of its parents are
    different identity families whichever parent names the deletion's family, so every parent
    competes with it. The deletion table keeps every parent.
  - C3. No proposal gate (a losing candidate seeding none) is built. Proposals are §5's.
  - C4. *Revised after Codex's review (H2).* The merge is a stream, not a table. Keeping is
    associative, so pass 1's partials are kept part by part as the driver reads them (`_Running`:
    pieces held until they pass 2^20 rows or twice what was kept, then kept together). Counts are
    summed the same way. Pass 2's rows are kept to two localization families per (scan, family).
    Nothing is read through `SweepResult.table`, whose cache would hold a whole output. What is held
    is bounded by the result (scans × (K + 3) rows), never by the partitions.
  - C5. No floor: the reason "none scored above the floor" waits for a floor setting the PI chooses.
  - C6. Sparse MS1 brackets (§3.7) are untouched; competition inherits the scorer's purity handling.
  - C7. **Pass 2 keeps pass 1's query numbers** (H1). It runs on `setup.plan.take(members)` with the
    pass-1 setup, not a plan compiled again from the filtered targets, whose queries were numbered
    0.. in the filtered table. That renumbering had made every localization competitor's query, and
    the leaders' ion rows, name another peptide on a library-backed search. The tests check every
    query the output names against the scoring sweep's numbering, on §2's real families.
  - C8. **The partitions are proved disjoint** (M3). Pass 1 writes `LADDER_SCORED_QUERY_TABLE`, one
    row per query each reduce call scored. `merge_partials` takes it as a required argument and
    refuses a query named twice; the driver checks it against a bitmap of the plan. A sweep reduces
    each query whole, in one call, so ownership by query is exact. A query that every partition
    discarded could otherwise be counted twice unseen.
  - C9. **Counts are joined by (acquisition, scan) and checked** (M4). Refused: counts of another
    acquisition, a counted scan with no partial rows, a scan with partial rows and no count, and a scan
    with more kept rows or decoys than it counted.
  - C10. **Families are checked** (M7). Refused: a null identity or localization family, an identity
    family holding targets and decoys, and a localization family in two identity families. §2's
    `peptide_families` never makes these, but the table is a public input.
  - C11. **A non-finite E or precursor m/z is refused** (M8), in pass 1's rows, the merge and
    `localize`. Parameters with a zero σ were already refused by `LadderParameters` on this branch,
    since PR A's fixes.
  - C12. **Ties put a null precursor id after every value** through a flag of its own (L1), not an
    `INT64_MAX` sentinel that a real id can equal. The tests' oracle writes the order out by itself.
  - C13. **`pass` and `role`** (M9) are on `LADDER_PARTIAL_TABLE` and `LADDER_CANDIDATE_TABLE`, both
    now v2. A candidate carries its search's pass and role (`compete_ladder(pass_=, role=)`, default
    1, `search`). Pass 2's rows have role `localization` under the *same* pass. Before, they were
    pass 2, but the package's `pass` is a search's pass (calibrant pass 1, main pass 2; the PI's rule
    keeps them apart), and a localization rescoring is not one.
  - C14. **Provenance** (M2). Both passes' stamps record the competition: K, a digest of the
    competing targets' families, whether pass 2 ran and, for pass 2, pass 1's key. The candidates and
    leader ions carry their pass's ladder stamps, the competition's record and a `core.stages` key
    over it. `Competition.write(out)` writes both with those stamps. The sweep's own part files in its
    work directory stay unstamped: they are intermediates, and the stamps need what the sweep read,
    which is known only after it. The same holds for the scorer, whose `_write_parts` (PR B) stamps
    what it writes out.
  - C15. **Parity competes** (M6): `compete_ladder(parity_offset=)` is forwarded to both passes.
  - C16. **The compiled m/z** (M1) is on every row of both passes, from the plan. A target with a
    null or absent `precursor_mz` keeps its mass relations.
  - C17. **One proton mass** (L4): `core.chem.elements.PROTON_MASS`.
  - C18. **Competition is of one regime** (merge of PR B into PR C; D42).
    - Pass 1's partials carried no regime. So two sweeps of one acquisition merged into one ranking:
      one held out of fold 0 and one pooled, or under two parameter sets, or of two feature versions.
    - `LADDER_PARTIAL_TABLE` and `LADDER_CANDIDATE_TABLE` are now v3, with `fold`, `parameters` and
      `feature_version` taken from the evidence rows.
    - `merge_partials` refuses partials of more than one regime. `localize` refuses a pass 2 scored in
      another regime than pass 1's candidates.
    - The competition's outputs also carry the scorer's feature set, with `calibrated: false` (D45).
  - C19. **The competition reducers join by run as the scorer does** (D47).
    - `LadderCompetitor` and `LadderLocalizer` declare `joins_by_run` when they carry window totals
      or their parameters look the run up (its fitted offset or its fold, `LadderContext.needs_run`).
    - Without that, competition with fitted offsets was refused for want of the run's identity.
    - `_ladder_run` refuses a fitted offset the sweep read no run for.
    - The leaders' ion rows name their parameters' key (D42).
- **Decisions after the Claude review of PR C** (three reviewers of 354b034: boundaries, science,
  execution; fixed on 7ab389f, the merge of PR B's fixes). Each has a test that fails on 7ab389f
  unless marked a guard.
  - C20. **A candidate with no channel in range is counted, never ranked** (science F1). Its E is 0 by
    convention (§3.6 keeps such pairs for the ladder score's p0), and as a score it led noise scans
    and set every real candidate's margin. An absent ladder is no score, as an absent competitor is
    no evidence (§3.5).
    - Both reducers drop pairs with `n_in_range = 0` before keeping, so they never lead and are never
      an identity or a localization competitor.
    - `LADDER_SCAN_COUNT_TABLE` (v2) and `LADDER_CANDIDATE_TABLE` count them in `n_uninformative`.
      `n_candidates` and `n_decoys` count the ranked.
    - A scan whose every candidate had none in range is counted and has no candidate rows.
    - The merge and `localize` refuse such a row in their inputs.
    - The general case, few ions in range pulling E toward 0, stays D39's open question.
  - C21. **One decoy set competes with the targets** (science F2, boundaries F11).
    - `library.decoys` says set 0 competes and sets 1 and up are entrapment, and which compete is the
      FDR's choice. A pooled competition had let a set-1 decoy lead, set the targets' margins and be
      the best decoy, after which no choice was left.
    - `compete_ladder(decoy_set=0)` competes the targets with the decoys of that set alone. The other
      sets' decoys are left out of the plan before the sweep, so they cost nothing.
    - Entrapment is a competition of its own: `decoy_set=1`, and so on. Per-set columns in one table
      were the alternative. They would have kept every target row once per set and made each margin
      a function of the set; separate competitions keep the table's meaning unchanged.
    - A decoy that records no set is set 0, as `quant.targets` writes one. Targets that hold decoys
      of other sets and none of the named one are refused.
    - `LADDER_CANDIDATE_TABLE` (v4) adds `best_decoy_set` and `identity_competitor_decoy_set`. The
      competition record names the set, so the key differs per set.
    - The merge and `localize` refuse rows of decoys of two sets.
  - C22. **The merge checks what it is given** (boundaries F2, F5, F6; science F3, F4).
    - **K.** `LADDER_PARTIAL_TABLE` (v4) has a `k` column, the K the partition kept each row at (null
      in pass 2's rows). The merge refuses partials no partition kept, partials kept at two K, and a
      merge at a k above K: kept at 1 and merged at 3, the true rank 4 had been reported as rank 2.
      `_keep` refuses keeping rows at a larger K than they were kept at. The candidates' `k` is the k
      of their ranking.
    - **Nulls and counts.** Every non-nullable column of the partials, counts, scored queries,
      candidates and pass-2 rows is checked for nulls, and every count for a negative value, in one
      function (`_conform`). A null `is_decoy` had been ranked as a target, and a null family had
      been cast to a garbage key.
    - **Disjointness.** `LADDER_SCORED_QUERY_TABLE` (v2) gives each query's number of scored scans.
      Summed, they must equal the counts' pairs (ranked plus uninformative). So a table that leaves
      a query out, or drops the duplicate row of a query two partitions scored, is refused, and Codex's
      M3 case no longer passes with an empty or deduplicated table. A partial row's query must be
      among the scored queries, which must be of the partials' acquisition.
    - **Limit.** A table whose rows were re-aggregated by summing `n_scans` across partitions is
      indistinguishable from one partition's output, so the check proves accounting, not provenance.
      The driver also checks the scored queries against a bitmap of the plan, as before.
  - C23. **`localize` checks pass 2 against the candidates in every respect** (boundaries F4, science
    F4).
    - One acquisition, the candidates' pass, role `localization` (pass 1's partials are not pass 2's
      statistic), one regime and one decoy set.
    - Where pass 2 holds a candidate's own (scan, target), it must have the candidate's query, E,
      m/z and families. Where it holds the candidate's (scan, query), that row must be the candidate's
      target. A pair held twice is refused.
    - The own-row check is what keeps a candidate from being its own localization competitor: it had
      been one, at margin 0, when its pass-2 row came in another localization family.
    - A NaN candidate m/z and a null pass-2 family are refused, by C11's and C22's checks applied to
      the candidates as well.
  - C24. **Families are checked wherever they are built, and travel as a file** (boundaries F1, F7,
    F8; science F5; execution F2).
    - `compete_ladder(library=, expected=)` forwards both to `check_family_population`, and the record
      names which was checked (`population_checked`). Neither is required: §2's handoff asks for the
      library "where it is at hand", and a hand-built table has none. Without either, families of
      another population still pass on their own stamp; with `library=`, X's families for the targets
      of Y (X without a bridging deletion) are refused.
    - A family table may be a `pyarrow.dataset` of its partitions. It is read once, with §2's
      `_as_table`, before both the population check and the join. It had crashed.
    - `FamilyIndex` holds `is_decoy` too and checks itself in `__post_init__`, so every construction
      goes through C10's checks; `FamilyIndex.of` is one route to it. Ids must be integers: a float
      21.7 had been truncated to 21, and a dictionary-encoded column, as a hive partition is read
      back, is decoded. Pass 2's request arrays must be integer arrays of one length; a short one had
      been broadcast.
    - With a work directory, the index is written beside the sweep (`competition-*/family-index-<digest>.npy`).
      A sweep job then unpickles its path and digest (217 bytes, against 75 KB for an index of 3,000 targets held whole) and loads the file once per
      worker process, checked against the digest. Before, every job pickled 24 bytes per target: 4.6
      MB at 200,000 targets, about 230 MB projected for the human search space. Without a work
      directory the sweep runs in memory and the index is passed as it is.
    - Pass 2's index is narrowed to pass 2's plan.
    - The localizer's request arrays are still pickled per job. They are bounded by the candidates
      (scans × K), not the plan.
  - C25. **Pass, role, acquisition, feature set, versions and keys** (boundaries F3, F9, F10;
    execution F3; the merge neighbour of PR B's M3).
    - Both reducers and `compete_ladder` validate `pass_` and `role` through the scorer's
      `_check_role` (one implementation), and the acquisition through `_check_acquisition`.
      `localization` is reserved for pass 2.
    - Both reducers call `check_feature_set`, as PR B made `LadderScorer` and `LadderIonReducer` do.
    - Keys are canonical. `extra` and the competition record are plain JSON, never `default=str`: a
      numpy pass had made another key for the same rows. `_ladder_run` refuses a non-JSON `extra`.
    - The keys leave out what does not change rows. `max_queries` (a chunk size) is out of both. Pass
      1's record no longer says whether pass 2 runs; the candidates' record does.
    - The competition record names the candidate and leader-ion table versions.
    - The merge and `localize` refuse a table that records another schema version, naming both
      versions. An older table had failed with a `KeyError`.
  - C26. **The leaders' ions stream into their order** (execution F1).
    - They were read whole, concatenated and sorted, so pieces and sorted copy were held at once.
      That was the competition's peak at scale: 2.91 GB at C4, where the merge of PR B's per-row
      regime had grown the table.
    - Now each part (one reduce call's output) is sorted alone and written as an Arrow file in
      batches. The files are merged k-way, holding a batch of each, at most 2^18 rows in all.
    - `Competition.write` writes the merged stream, so writing does not hold the table.
      `Competition.leader_ions` still reads it whole, on each access, for a caller that wants the
      table. `iter_leader_ions()` gives the stream.
    - The per-competition constants (`role`, `mode`, `g_source`, `fold`, `mu_run`, `parameters`,
      `feature_version`) stay on every row: **decided, no schema change.** `LADDER_ION_TABLE` is
      the scorer's per-ion table too, and the fit's input. Its per-row regime (D42) is how a reader
      refuses rows of two regimes after files are concatenated; metadata does not survive a
      concatenation. The execution review measured them at about 0.25 GB of the 3.48M leader-ion rows
      of 2,000 RF30 targets (`parameters` 119 MB, `role` 53, `mode` 50, `g_source` 27). Dictionary
      encoding would save most of that, but it changes the scorer's and the fit's table, so it is
      left to the PI.
  - C27. **`Competition.write` writes a pair** (boundaries F12). Both files are written to temporary
    names before either replaces what is there. Both carry the competition's key, and
    `read_competition(out)` refuses a pair whose keys differ: a failure between the two replacements,
    or files of two competitions side by side.
  - C28. **The run-identity backstop in `_ladder_run` is removed** (execution F4), as PR B removed its
    own. A competition reducer is `zero_fills`: it is reduced for every query, eligible or not. So
    the reducer's guard (`evidence.py`: the sweep read no run for parameters that look runs up)
    refuses before the driver could. The test that stands is the guard's own, for a reducer that
    does not join by run, with eligible targets and with none (a guard test; it passes on 7ab389f).
  - **Tests.** The layout-parity test passed on code with the H1 and L3 defects (execution F5). A
    crowded fixture now joins it: 30 scans where all 120 targets are eligible, with null and shared
    precursor ids and E twins across both kinds of family. It is run precursor-major with two
    workers, and scan-major with one and two workers and spill, and asserts the fan-out (more than 10
    pass-1 parts, several leader-ion parts). The bench records the process tree's peak RSS (summed,
    sampled every 50 ms), the process's own high-water mark, its largest child's, the peak swap, the
    commit, the bundle and its scans (execution F6). `--modes` runs a subset of the modes.
  - **Fails before.** The new and changed tests were overlaid on 7ab389f (`git archive`): of the file's 59 tests,
    18 fail and 41 pass. The 18 are 17 of the 19 new tests and the version assertion of
    `test_partials_and_candidates_carry_pass_and_role` (5 by assertion, 8 by not raising, 4 by a missing
    API: `library=`, a dataset family table, the sweep record, `read_competition`, and 1 by
    `_ION_MERGE_ROWS` not existing). The two new tests that pass there are guards: the reducer's
    run-identity guard (C28) and the crowded layout-parity test. The crowded fixture was also run under
    9bd089e's code, which had the H1 and L3 defects. There precursor-major with two workers gives other
    leader ions than scan-major (L3), so the fixture now tells layouts apart. Its candidates agree in
    all three configurations, so H1 stays covered only by its dedicated test.
  - **Mutations.** 50 mutants of `compete.py` and `scorer.py`, each removing one check or step of
    this round, were run against the compete tests. 47 were killed at first. The three survivors were
    real gaps, now tested, and all three are killed:
    - a candidate whose (scan, query) row in pass 2 names another target, with its own row absent;
    - a leader-ion part that arrives unsorted (each part is sorted before the k-way merge; the sweep's
      parts happened to be sorted);
    - `merge_partials` given pass 2's rows.
    50 of 50 are killed.
- **Measured** (`scripts/bench-ladder-compete.py --synthetic 200 --random 2000 --family-size 4`):
  200 MS2 scans, with every target eligible at every scan, the worst case for the merge;
  precursor-major, one worker.

  | Mode | Wall | Peak RSS | Rows |
  |---|---|---|---|
  | Scoring alone | 7.9 s | 1.11 GB | 364,200 evidence rows |
  | Pass 1 and merge | 7.6 s | 1.11 GB | 56,600 partial rows in 16 parts, 4,000 candidates |
  | Both passes | 11.8 s | 1.14 GB | 14,266 localization rows; 2,495 ion rows, the leaders' alone |

  Not measured: a real run (RF30's scorer bench took 732 s per mode).
- **Measured after the Claude review of PR C** (RF30, `--random 2000 --rt-window 2 --modes compete-localize`,
  precursor-major, one worker; `/var/tmp/bench-ladder/C5` against `C4`). Both passes and the merge took
  545 s, against 503 s. Another job ran beside it for part of the time, so 545 s is an upper bound. The
  process tree peaked at 2.07 GB of resident memory: the driver 2.07 GB, its largest sweep worker
  0.47 GB, no swap. C4 measured 2.91 GB with the same rows: 193,419 candidates and 3,478,828
  leader-ion rows. Writing took 11 s. The leader-ion file is 56.7 MB, against 28.2 MB, because it is
  written a merged piece at a time (smaller row groups compress less).
- **PR C on the merged stack** (2026-12-27; the merges of §2, f2908ca, and of PR B with PR A, §1.3 and
  §1.5, 5b027cf).
  - C29. **Experimental marks reach the competition.** The scorer marks every evidence row and output
    with the paths its plan took (D51, D52) and those its parameters' fit took (D60), and warns of
    the latter; the competition reducers did neither.
    - `LADDER_PARTIAL_TABLE` and `LADDER_CANDIDATE_TABLE` are v5, with `experimental` (a JSON list,
      null for none), as on the evidence rows.
    - Both reducers take `experimental` (the plan's paths, which `compete_ladder` gives from
      `_ladder_setup`), mark their rows as `LadderScorer` does, stamp their outputs' schemas, and warn
      of parameters fitted on labelled rows.
    - A candidate's mark is the competition's: the sorted union (`canonical_experimental`) over every
      partial row merged, and in `localize` over pass 2's rows too. A margin is a difference of two
      scores, so it is as experimental as its competitor, and the best decoy may be any row.
    - The candidates and leader ions carry `EXPERIMENTAL_KEY` through `_ladder_run`'s stamp.
  - PR B's refusals need nothing of competition's own: a production set of another feature set or
    version, or one recording none (D59), is refused when its `LadderContext` is made, before either
    reducer exists; `_check_reducer`'s `check_feature_set` stays as the backstop. Parameter tables
    other than v4 (or v3) are refused where they are read. A test holds the D59 case for
    competition (a guard: it passes on 5b027cf).
  - §2's candidate space leaves the margins as §3.5 defines them. One peptide row per molecule, with
    every route's edges, puts the routes of one molecule in one row where they had been rows of one
    identity family, which were never each other's competitors; deletions that are a target are gone
    through `lost_k`, so they compete as that target. I/L twins and forms differing in a label that
    changes no atom share both family keys (`library.families`), so neither is the other's identity
    or localization competitor, and positional isomers stay localization competitors. Residue-loss
    forms are molecules of their own, with their own families. `test_real_families_compete_and_localize`
    runs on §2's families after the merge unchanged.
  - **Fails before.** Of the seven tests in `test_massspec_search_ladder_compete_merged.py`, six fail
    on 5b027cf: four only on the missing `experimental` column (a missing API), two on behaviour (no
    warning; no refusal). The seventh (D59) is a guard.
- **The Claude review of PR C after the merges** (2026-12-27, at bbfb82f; reports
  `prC2-boundaries.md` and `prC2-science-exec.md`).
  - C30. **Marks through every reader of a competition.**
    - `read_competition` checks each file's schema name and version (candidates and leader ions,
      both v5) and refuses another, or none, with "make the competition again" (boundaries F1: a
      competition written before C29, v4 and without `experimental`, was returned as current).
    - `merge_partials` and `localize` read each input's `EXPERIMENTAL_KEY` before `_conform` rebuilds
      it under the bare schema, join those paths to the rows' marks, and stamp the candidates'
      schema with the union (boundaries F2: a mark held only in metadata was dropped; D51 is how
      `ladder_precursor_scores` reads it). The streamed merge in `compete_ladder` takes the sweep's
      own stamps the same way.
    - A candidate's mark is the union over the partial rows the merge **kept** (`_keep`), not over
      every row a partition scored (boundaries F5, documented, not changed). Within one sweep every
      row carries the sweep's mark (C31), so a dropped row names nothing a kept one does not; only
      partials of several sweeps merged by hand can differ.
    - Tests for the mutants of C29 that survived (science F2, boundaries F4): a competition without
      localization marks its candidates (pass 2's union had hidden an unmarked competitor), the
      reducers' part files carry the fitted paths in both layouts, a marked identity competitor
      outside the top K marks the candidate, and `localize` keeps the candidates' own row marks
      beside an unmarked pass 2.
    - **Fails before:** 8 of the 13 tests in `test_massspec_search_ladder_compete_c30.py` fail on
      bbfb82f; the other five are the mutant tests, each checked to fail with its mutant applied.
  - C31. **A reducer's mark is the sweep's whole plan's, in every layout** (science F1, boundaries F3,
    in PR A's shared helper; see D63). `LadderCompetitor` and `LadderLocalizer` used directly with
    `experimental=None` now mark every row with the sweep's plan's paths under scan-major and
    precursor-major (one unit per cell, 1 and 2 workers), and the merged candidates are identical
    across them. A given `experimental` short of the plan's is refused per batch. In
    `compete_ladder`, pass 2 sweeps the plan narrowed to the candidates' families, whose paths are a
    subset of pass 1's, so the localizer's given (pass 1's) is always taken. With D63, a
    `compete_ladder` that passed None instead of the plan's paths would mark pass 1 alike, so that
    mutant (boundaries M5) no longer changes pass 1's rows. **Fails before:** the direct-reducer test
    fails on 0502231 (rows unmarked under precursor-major).
  - **Science F4 (predates the merge), fixed in C32 below:** a deletion's other placement could become
    its identity competitor. With `APEPTIDEK` and `APEPTIDK` both targets, `APEPTIDK` is also
    `APEPTIDEK` del:E8, so its identity family differed from that of `APPTIDEK` (del:E3), and
    `APPTIDEK`'s same-composition alternative competed for identity rather than localization.
  - C32. **A target that is a deletion of a parent is a localization alternative of that parent's other
    deletions** (science F4; the PI's rule of 2026-12-28, §2 decisions 113–116). It follows from §2,
    merged here (`fc38025`): such a target now carries its deletion route (`PEPTIDE_DELETION_TABLE`
    rows on its peptide), and its family has both explanations, its own and the parent's. It therefore
    shares an identity family with the parent's other deletions of the same residue, under a
    localization family of its own: `APPTIDEK`'s localization margin has `APEPTIDK`, and its identity
    margin does not. **The target's own family:** it is still a target, spelled as one and not
    `is_deletion`. What changes is that its identity margin no longer counts those placements (they are
    its localization alternatives, as for any deletion two parents explain, §2 M1). Competitors of
    another composition are unchanged. Competition reads only the two family ids, so nothing in
    `compete.py` changes and no table or version moves. **Fails before:**
    `tests/test_massspec_search_ladder_compete_routes.py` builds the reviewer's library and reads it
    through `FamilyIndex.of`. Its main test fails on `7685dd9` (APEPTIDK is APPTIDEK's identity
    competitor); its other test, a composition that stays an identity competitor, is a pin.
  - C33. **I and L apart in competition, and decision 113 held alone** (§2 decisions 117–120, merged
    here; the Claude boundaries review of §2, F4). With §2's fix round merged, I/L-twin targets
    (`APEPTIDEK`, `APEPTLDEK`) are two identity families, so each is the other's identity competitor:
    E measures the margin between them, where before they were one family and never competed. A
    deletion that is only a target's I/L twin (`APEPTLDK`, `APEPTLDEK` less E, beside the span
    `APEPTIDK`) is likewise its own family and an identity competitor (decision 114). On human300 under
    reverse-interior, 695 of 9,521 I/L-twin groups now share a family, against 9,510 of 9,510 before,
    and all 695 are two placements of one deletion (§2, "Measured on human300"). Nothing in
    `compete.py` changes, but the family ids it reads do (`family-v3`), and its population
    fingerprint (v5) refuses a family table made before. **The routes test isolates decision 113:**
    C32's fixture held `P2` (`APEPTLDEK`), whose deletion `APEPTLDK` was `APEPTIDK`'s twin under
    I = L, so its main test passed with decision 113 disabled (the boundaries review's probe p09). The
    test now builds `P1` alone for 113, and `P1` + `P2` for 114 and 117. **Fails before:** on
    `d69bcb7` the 114 and I/L-twin tests fail (one family). With decision 113's route rows mutated out
    of `d69bcb7`, the P1-only test fails too. The P1 + P2 copy of the 113 test still passes there (the
    twin's rescue the review found), so it pins the merged code only.
  - C34. **`CHEMISTRY_REVISION` 8** (the merge of Codex's fix rounds of §1.3, PR A and PR B,
    2026-12-28). §1.3 alone went 6 → 7 for its Codex round (decision 122: a labelled residue judged on
    its whole inventory; a compile at a non-positive m/z refused), and this branch had gone 6 → 7 when
    §2's chemistry first met §1.3's. Each 7 covers a change the other does not, so the merged tree is
    8, and plans of either 7 are compiled again. The tests that pinned 6 or 7 exactly now take any
    revision from theirs on.
  - C35. **Competition refuses a stale search space** (PI, 2026-12-28, on the Claude review of §2's
    decisions 117–120, boundaries F6: "require fresh search spaces everywhere, its cleaner"; competition
    is one reader of §2's decision 124, which refuses a stale space everywhere). `compete_ladder`
    refuses (`search_space.StaleSearchSpaceError`, a `ValueError`) a `library=` made by older code (an
    older `SEARCH_SPACE_LAYOUT`, now 4 by decision 123, or an older revision of a mode it was made in),
    and families or targets that record they came from one, before reading the bundle or the
    parameters, by §2's shared checks (`check_search_space_layout`, `check_table_provenance`). So that a
    later process can tell without the space, `peptide_families` and `targets_from_library` record the
    space's provenance (§2, decision 124: its layout, held revisions and modes;
    `search_space.SEARCH_SPACE_PROVENANCE_KEY`, `null` in families of a library that is no search
    space), and `FAMILY_FINGERPRINT_VERSION` is 6, so a family table of version 5, which records none,
    is refused wherever it is checked. Targets that record no space (built by hand, or from no search
    space) are not judged. Tests: `tests/test_massspec_search_ladder_compete_stale.py` (6; 5 fail on
    `f1ea7ed`: four calls went on past the families to the missing parameters, and the warn-pin because
    layout 3 was current there; the warn-pin is a refusal pin since decision 124).
  - C36. **Codex's review of PR C at `d84c3cc`: ten findings, all fixed.**
    - **H1, targets against the library.** With `library=`, each competing target must be one of the
      library's precursors (`_check_library_targets`), matched on `precursor_id`. Its peptide, modified
      sequence, charge, `is_decoy` and (for a decoy) `decoy_set` must equal the library's. Before this,
      a target given another peptide's id was competed in that peptide's family, and a flipped
      `is_decoy` was taken. A subset of the library and the caller's own retention times are allowed.
    - **H2, one context, pass and role.** Every partial row carries a scoring context, a digest in the
      new `context` column. It covers:
      - the context less its regime;
      - the configuration, window, supply, header and tight tolerances and parity grid;
      - the sweep's matching settings (`_sweep_record`, less its stamps and the axis digest);
      - the pass-1 plan's key;
      - the offset applied to the row and where it came from.

      `context` joins `_REGIME_COLUMNS`. So the merge and `localize` refuse a mix: two offsets (Codex's
      probe merged rows at 0 and 9 ppm into a margin neither had), two settings or two plans. The merge
      also takes one `pass` and one `role` (`_check_partials`). The streamed merge (`_merge_result`)
      judges each part before the running keep prunes it; before this, a part of another role ranking
      below K vanished. The acquisition is checked as before. The run's source is not in the context,
      because `batch.scans` is not there for every reducer. `LADDER_PARTIAL_TABLE` and
      `LADDER_CANDIDATE_TABLE` are now **v6**.
    - **H3, pass 2 bound to pass 1.** `compete_ladder` gives both reducers `plan_key`, a digest of pass
      1's `target_id` in query order, which goes into every row's context. Pass 2 of another plan is
      therefore another regime; Codex's probe, which permuted the targets, is refused. `localize` also
      checks that every (query, target) pair the candidates know is pass 2's wherever pass 2 names
      either (`_check_query_targets`). It checks the sufficient statistic (`_check_sufficient`):
      - every candidate's localization family is among its group's two kept families with a best E at
        least its own, or both kept families score as well (a pass 2 that lost a family pass 1 knew is
        refused);
      - where the candidates are a scan's ranks 1 to m with none missing, no pass-2 row that pass 1 did
        not rank scores above the m-th, or scores at all where m is every target the scan counted (an
        unknown competitor at E 13 above a leader at 10 is refused).
    - **H4, the reducer competes one set.** `LadderCompetitor` and `LadderLocalizer` take `decoy_set`
      (default 0, checked by `_check_decoy_set`) and refuse a scored decoy of another set before keeping
      or counting a row. The outcome therefore no longer depends on the partitions. In Codex's probe,
      sets 0, 0 and 1 at k=1 kept set 1's decoy under one unit size and not under another; both now
      refuse. `compete_ladder` passes its own `decoy_set`.
    - **M1, every part's provenance.** `_check_provenance` reads the provenance record of a table, or of
      every file and child of a dataset (`scorer._metadata_of`). It refuses parts of two spaces, or parts
      with and without a record, before the table is read whole; families and targets alike. A family
      dataset of a current and a stale partition passed or failed by file order; now it is refused in
      either order. Tables concatenated in memory keep only their first part's metadata; with `library=`,
      H1 then checks their rows. In Codex's "stale tail" probe the rows are the library's own, so it
      competes as it should.
    - **M2, the index and C10 at every entry.**
      - `FamilyIndex.of` runs the shared stale checks; hand-made tables that record no space still pass.
      - The reducers refuse a scored row whose `is_decoy` is not the index's (`FamilyIndex.decoys`).
      - `merge_partials` and `localize` check C10 over their rows.
      - The test generator `_rows` drew `is_decoy` independently of the family, against C10; it now
        follows the family (a third of the families are decoys, and the draw is kept so the random
        stream is unchanged). `_row`'s default localization family is its identity family's own.
    - **M3, what a scan's partials must hold.** Given the K they were kept at, `_check_counts` requires
      per scan:
      - at least min(K, candidates) rows;
      - a decoy row wherever a decoy was counted;
      - no more target rows than the scan's targets.

      One row of three, merged at k=3 as a scan of three candidates, is refused.
    - **M4, a bounded merge of the leaders' ions.**
      - `_merge_runs` opens at most a fan-in of runs at once. Beyond that it first merges groups into
        intermediate sorted runs, which are removed once merged.
      - The fan-in is `_ION_FAN_IN`, 64, or half the files the process may still open (`RLIMIT_NOFILE`
        less the files open now), at least 2.
      - Batch rows are 2^18 divided by min(parts, fan-in), so a merge holds about 2^18 rows.

      Codex's probe, 65 runs under a limit of 64 open files, now merges.
    - **L1, a decoy's set in its range.** `_decoy_sets` refuses a decoy whose set is negative before −1
      marks the targets. `localize`'s one-set check also counts the sets the candidates record of their
      identity competitors and best decoys.
    - **L2, test strength.**
      - A revision-7 plan with a valid digest is refused, and `CHEMISTRY_REVISION ≥ 8` is asserted. Codex's
        mutation, the revision set back to 7, passed the earlier revision tests and fails this one.
      - The bench's `random_targets` draws each target until its m/z is 5 Th inside the isolation range.
        111 of 120 had been eligible on seed 5's three scans, and 113 of 120 in the crowded fixture; now
        120 of 120 are.
      - The crowded test asserts that every target is eligible at every scan.

    Tests: `tests/test_massspec_search_ladder_compete_codex_c36.py` (19). Updated:
    `test_massspec_search_ladder_compete.py` (version pins v6; `_rows` and `_row` follow C10; the
    crowded eligibility assert).
- **Not done.**
  - Rank-1 agreement with the prototype's `percand` on a real run needs protostar's output; the PI
    runs it.
  - Pass 2 still sweeps whole families at every eligible scan; its reducer then keeps only the
    requested groups. A sweep restricted to a set of scans would cut its reads.

## 4. The Counter's joint MS1+MS2 fit

Planned in a new Counter revision plan, to be written, which supersedes the MS2 parts (CR-D3) of
[`counter-pt-reconciliation.md`](counter-pt-reconciliation.md) (PI, 2026-12-24). Recorded here is what
this plan requires of it, so the two stay consistent.

- **One precursor ion-count trace N(t)**, in ions/s, HyperEMG in RT, explains both levels in one fit.
  There is no MS1-only first pass. For a target-wide trace, CR-B4's charge fraction f_z gives each
  charge its share before that charge's isolation is applied.
- **MS1 term:** the isotope envelope at each MS1 scan, all charges of a target (CR-B4), CR-B1's
  Student-t intensity model, and a per-run m/z offset fitted as a nuisance, as E's is (§3.2), with a
  **latent contamination term** (below).
- **MS2 term.** For precursor charge z in MS2 scan s, with injection time τ_s:
  - fragment j at its isotope i: **N(t_s)·f_z·τ_s·y_j·J_j(i)** ions, with J from §1.3, which already
    carries the transmission;
  - the survivor at isotope k: **N(t_s)·f_z·τ_s·y_surv·p_k·T_k** ions.

  Transmission enters once. The observation masks (zero transmission, truncation, out of range) are
  §1.3's, kept apart; an unobserved channel is masked, never treated as zero.
- **Yields conserve charge** (PI, 2026-12-24). y_j is the expected number of detected fragment-j ions
  per transmitted precursor ion, for one precursor under one fragmentation mode (§1.1), shared by every
  MS2 scan of that precursor in that mode. Charge is the conserved unit:

    Σ_j z_j·y_j + z·y_surv + z·w_lost = z

  so the charge fractions w_j = z_j·y_j / z, w_surv = y_surv and w_lost lie on a simplex. A 2+
  precursor that always gives a detected b⁺ and y⁺ has y_b = y_y = 1 (w = ½ each), which a simplex of
  ion yields could not express. The channels are the chemistry (every modelled fragment, the survivor,
  and the lost remainder); what a scan covers masks observations without redefining the yields.
- **The yields' prior is uniform at each level** (PI, 2026-12-24): w_lost ~ Uniform(0, 1), and the
  observed channels share 1 − w_lost under a uniform Dirichlet. A uniform Dirichlet over d channels
  plus the remainder would give the remainder a Beta(1, d) prior (with d = 10, a 1/1024 chance of
  losing over half the charge), and changing the channel list would change it.
- **Yields are shared and held out** (PI, 2026-12-24). For each (precursor, mode), the yields are
  estimated from every window and acquisition of that precursor and mode, each window held out of its
  own estimate, and enter each window's fit as an informative prior. ProteomeTools' replicate runs make
  this strong: an interferer rarely repeats proportionally across runs. With no other window of that
  precursor and mode, the yields are free under the prior, and §5.2 says so.
- **The MS2 likelihood models amplitude.** Per channel, gamma-Poisson (negative binomial) on ion counts,
  intensities converted through α(z) with the level gain ratio anchored by α(z) being one detector's
  (an Orbitrap MS1 and MS2 share it; stated as an assumption and checked on PROCAL), and a shared
  over-dispersion (protostar's exp03 found MS2 over-dispersed by orders of magnitude). A
  Dirichlet-multinomial conditioned on the observed total would model composition only, and multiplying
  every predicted count by ten would leave it unchanged. Also in the likelihood:
  - censoring below the floor (CR-B2);
  - missing channels, masked;
  - one centroid serving two channels (by point id), modelled as their sum;
  - **background counts** per channel from §1.5's shadow counts and shadow-hit intensities, which come
    from the sweep, so the Counter needs neither E nor `search`.
- **The latent contamination term at MS1** (Codex's proposal, adopted as written):
  - each MS1 isotope observation has a latent contamination indicator, with an asymmetric prior on the
    extra ion count, non-negative under interference; a deficit is noise or censoring and is treated
    separately;
  - an observation is suspicious when it exceeds the clean prediction from the other isotopes, the other
    charges, the neighbouring scans and MS2;
  - the centroid's m/z residual, after the run offset and the scan's space-charge shift supported by
    its other ions, enters with the intensity, each observation counted once; clean precision comes from
    the inferred target count, so a suspect intensity cannot set its own threshold;
  - plausible contamination is down-weighted by its posterior; a centroid outside a calibrated clean
    residual range is masked from the target fit, its value and mask reason kept for audit; a masked
    measurement is unavailable, never zero flux;
  - each window reports contamination probabilities, mask counts and the clean support remaining, and
    "insufficient evidence" when masking leaves too little.
- **What the flux comparison can claim.**
  - **MS2 implies more than MS1 shows** (F08, F09): yields are at most 1 in charge, so the fragment counts
    bound the transmitted flux from below. This is a one-sided, defensible statement.
  - **MS1 shows more than MS2 supports** (interference): only when the yields are constrained
    independently of the window (shared, held out). An interferer that co-elutes proportionally, leaves
    no centroid displacement and matches the isotope and charge pattern is otherwise indistinguishable:
    supply 100 with products 20 and survivor 10 fits yields (0.2, 0.1; 0.7 lost), and supply 200 fits
    (0.1, 0.05; 0.85 lost) with identical MS2 means. Without that constraint the comparison is reported
    as **indeterminate**, with any one-sided bound the data support.
- **What DDA can constrain.** DDA samples a peak's MS2 a few times, pushed to the leading edge by
  dynamic exclusion, so MS2 mostly constrains amplitude and location at those times while MS1 carries
  the shape. In DIA, MS2 carries the shape too.
- **Selection.** E chose the window on strong matched ladders, and calling the second use of those
  counts quantitative does not remove that selection, especially for a single trigger. Held-out shared
  yields keep a window's own counts from setting its yields, and the effect of selection is measured end
  to end (§6.7).
- **Shared analyzer physics** (the prototype's LE-4 evidence, kept here because both models can use
  it): a physical m/z width law σ(x) in the ion count x = I·iit_s/z_frag (a logistic in log10 x between
  a low-x plateau and a high-x floor, plus a high-abundance upturn), and a scan offset shared by all
  ions of a scan, rising with trap load. Fitted on 66 runs, six modes (on MaxQuant-PSM training pairs,
  so to be refit on ladder pairs): plateau 4.8–7.0 ppm, floor 0.22–0.32 ppm, midpoint at log10 x ≈
  3.6–3.7, scan-offset SD τ ≈ 0.26–0.35 ppm, γ ≈ 0.065–0.087 ppm per 10⁵ ions. It changes no
  classification (E\* 2.5 against 2.75; MaxQuant recovery 0.942 against 0.941), so it is for physical
  fidelity and shared parameters, not accuracy. The scan's space-charge shift is what the contamination
  term's m/z residual is measured against. The width law is a Gaussian counterpart of D4c's Student-t
  (σ² = c/N^α_mz): comparable, not the same model. Integrating the scan offset out needs Gauss–Hermite
  quadrature, which goes in `core.stats` (it has none today).
- **Development does not wait for E.** The pools' known peptides, at known retention times, are targets
  to fit against.
- **Prerequisites** among the Counter CRs: A1 (ProForma), A2 (component alignment), A3 (v3 inputs), A6
  (seconds), B1 (Student-t), B2 (the floor), B4 (all charges); the MS1→MS2 term itself is the new
  Counter plan's.
- **Its fits record their convergence** in the `core.stats` fit-trace schema (§3.2): a summary per
  window fit by default, the full trace on request. The acceptance table (§5.2) carries each window's
  `converged` and stop reason, so a window that did not converge is never read as one that found
  nothing.
- **Tests the Counter plan must carry:**
  - absolute counts for two charges, M0 only, M+1 only and partial transmission, at known gains;
  - complementary fragments, mixed product charges and survivors at known gains;
  - with yields fixed, multiplying every count by ten changes the inferred supply or the lack of fit;
  - an F08-like window (strong MS2, negligible MS1), and a co-isolated peak sharing one ion;
  - contamination: excess counts planted in one isotope with positive and negative centroid shifts (the
    target recovered from the rest); a coherent scan-wide space-charge shift; a clean high-count apex;
    a low-count observation with the same raw ppm error; false masking and interval coverage measured;
  - the likelihood profiled on the two supplies above, with one trigger, proportional repeats and
    non-proportional repeats, varying the channel count and the prior, reporting what the prior supplies
    apart from what the observations supply.

**Future work, a plan of its own: a kinetic model of fragmentation.** The PI's direction: fragmentation
is kinetic, not thermodynamic. A rapid pre-equilibrium over where the mobile proton sits (free
energies ΔG, populations normalized by their partition function at the effective temperature) feeds
competing cleavages, each with an Arrhenius rate (activation energy E_a at the effective temperature).
An NN predicts ΔG and E_a for each cleavage; an irreversible reaction network (larger species decompose
into smaller, never the reverse) is solved for the end-point fractions, which become a yield provider.
What that plan must answer, recorded here so the yields above are collected to serve it:
1. **ΔG and E_a enter as a sum.** For a channel i fed by protonation state q, k_obs,i =
   [exp(−ΔG_q/kT)/Z]·A_i·exp(−E_a,i/kT). With ΔG = ΔH − TΔS this is an Eyring form: per channel, the
   data identify about two numbers, ln A_eff = ln A_i + ΔS_q/k and E_eff = ΔH_q + E_a,i. Z is common
   to every channel and cancels from branching ratios; it sets only the total rate, and so precursor
   survival and secondary fragmentation. ΔG and E_a are separable only through sharing (one site
   feeding several cleavages; one residue pair's barrier recurring across peptides), which an NN can
   impose. The decomposition is an assumption of its architecture, tested against a model of effective
   parameters per channel on held-out data.
2. **Absolute energies need a temperature scale.** Only E/kT_eff and A·τ appear (τ the activation
   time), NCE → T_eff is unknown and instrument-specific, and ln A and E trade off over a narrow
   temperature range (the kinetic compensation effect). ProteomeTools' multi-NCE acquisitions give
   breakdown curves; a monotone NCE → T_eff map per instrument and activation type
   (`core.stats.monotone`), and reduced units unless thermometer ions anchor them.
3. **A branching process, not a single-particle chain.** A 2+ precursor cleaves into b⁺ + y⁺ and both
   go on; where the charges go is itself a branching probability from the pre-equilibrium. Expected
   counts follow linear first-order kinetics, dn/dt = M·n, over (span, charge, loss) states, a few
   hundred for a 20-mer. Nothing re-forms, so M is triangular in a size order and the solution is exact
   and cheap. The charge-conserving yields above are its natural targets.
4. **Activation types differ in structure.** Ion-trap CID excites only the precursor's m/z (products
   cool, little secondary fragmentation; a low-mass cutoff), HCD heats everything (consecutive
   fragmentation; an internal-energy distribution broader than thermal, so T_eff is rougher), and ETD
   is not thermal.
5. **Yields, not intensities.** It trains on the Counter's yields, which have detection, transmission
   and AGC separated out, so that it learns chemistry and not the instrument. A yield defined by
   detection does not by itself certify chemistry; the detector response stays a separate term.

## 5. From E to the Counter

### 5.1 Proposals

- **Problem:** E is per scan. Taking the best-E scan's RT went wrong in named ways:
  - **B01 (MPLLTPR):** about 12 triggers across one MS1 peak, all E 10–21; the best fell on the tail
    (2,108 s), the apex near 2,050 s.
  - **B00 (DKNESLTMRLHETLKQCQ):** two separate peaks with triggers of similar E (12.4 against 10.7);
    best-E chose the smaller; the PI and MaxQuant chose the larger.
  - **B06 (ILDFSATPDLPDQVLR):** a same-mass doublet 60 s apart, both on-mass, both E 35–40: a peptide
    can have two real peaks.
- **Change:** `PROPOSAL_TABLE`, one row per (acquisition, window), with a member table of the queries
  (precursors, charges) and scans each window holds.
  - **Passing triggers are clustered first**, by a generic gap merge in `core.signal` (intervals closer
    than a gap join), the same function GE-1's region merge uses. A trigger passes at E ≥ a gate (a
    setting; protostar passes its E\*). The gap is in seconds, a setting.
  - **Failing triggers are attached afterwards** as context, only within a bounded distance (a setting,
    in seconds) of a passing trigger. They never join two clusters: with a 15 s gap, passing triggers at
    0 and 60 s and failing ones every 10 s between are two windows, not one seeded at 30 s, and frequent
    DIA sampling cannot join a whole gradient.
  - A window is a cluster widened by a margin in seconds. **The scans that enter the quantitative fit**
    are every eligible scan inside the widened bounds, passing and failing alike.
  - **Overlapping windows of one target** (after widening) are merged into one fit region before
    fitting, with one seed per cluster, so one peak is never fitted twice and a doublet is fitted as two
    components of one fit.
  - The window id is deterministic: `core.ids.content_id` of the acquisition id, the target's id and the
    first passing trigger's scan. The key is (`acquisition_id`, `window_id`); scan ids repeat across
    acquisitions.
  - Each window carries RT bounds; a seed RT per cluster, the median of passing triggers' RTs (dynamic
    exclusion puts triggers early in a peak, so this is a seed, not an apex); the charges seen; trigger
    counts, total and passing; E max and the E of the best two triggers; header and share summaries;
    the best scan; and `pass`, `role` and decoy identity, carried through the grouping.
  - **Only targets and candidates that may seed** propose: in competition, a candidate whose identity
    margin fails the gate (§3.5) does not.
  - **A known limit:** a weak peak with no passing trigger is never proposed, whatever its MS1. How
    many of the gray-zone cases the PI accepted this loses depends on the gate protostar chooses, and is
    measured (§6.7).
- **Test:** one peak gives one window; two separated peaks give two; the failing-trigger bridge above
  gives two; overlapping widened windows are merged into one fit region; a real doublet gives two seeds
  in one fit; two triggers exactly one gap apart follow the merge's stated boundary rule; a lone passing
  trigger gives a flagged one-trigger window; ids are stable across worker counts and layouts and
  distinct across two acquisitions with repeated scan ids.

### 5.2 The driver and the acceptance table

- **Change:** a driver in `massspec.workflows` that fits each fit region with the Counter's joint model
  (§4), all charges of the target, seeded at the windows' RTs. Seconds throughout: CR-A6 is a
  prerequisite, and the driver converts nothing. It writes a registered, versioned acceptance table,
  one row per (acquisition, window), with child tables for what varies below a window:
  - **per window:** N_total with its interval; the fitted peak (apex, width) and its shape-fit quality
    against the run's calibrated shape prior; isotope coherence; the m/z residual location and spread
    about the run's offset; agreement across charge states; peak height over the local floor (CR-B2; a
    prerequisite, so never missing silently); contamination probabilities, mask counts and remaining
    clean support; the flux comparison as **MS2 > MS1**, **consistent**, **MS1 > MS2** or
    **indeterminate**, with its one-sided bound; whether the yields were shared or free; `converged` and
    the stop reason;
  - **per (window, precursor, mode, channel):** the yields (survivor and lost charge included) with
    their intervals;
  - **per (window, scan, channel):** the fragment-count residuals.

  Every window is reported, failed fits included. Several accepted windows for one target are allowed
  (doublets).
- **Not in this part:** the acceptance thresholds and the secondary list. protostar sets those and
  records them in its decision log; Constellation emits the quantities.
- **The cases it must handle:**
  - **E10 (VHTEEKPCK):** "≥ 3 consecutive scans with M0 and M+1 within ±5 ppm" passed in a dense
    early-gradient noise floor, M0 at +3.3 ppm and no peak. The PI rejected it.
  - **F08, F09:** excellent spectra (spectral angle 0.93 and 0.75 against Prosit) with no coherent MS1
    peak. Both rejected; their fragment counts bound the flux from below at more than MS1 shows.
  - **The gray zone (−3 ≤ E < 3):** of 12 cases the PI accepted one and half-accepted two, the three
    with a real MS1 peak.
- **Test:**
  - synthetic: a planted peak in one of two windows is found and the empty window reports N_total near
    0; a planted doublet reports two peaks; flat noise at the target m/z reports no peak; an MS1
    interferer under a true peak is masked or down-weighted when it is resolvable, and reported
    indeterminate when it is not;
  - grain: two acquisitions with repeated scan ids, two charges, two modes and one failed fit give the
    expected join cardinalities, units and missing diagnostics;
  - real: the fixtures of §6.3.

## 6. Validation and scale

Alongside every part, not after it. Thresholds are tuned on development runs and evaluated on runs
reserved for evaluation, never the same runs.

### 6.1 Parity with the prototype

Three fixtures, supplied by protostar from frozen pilot snapshots (the reviewed ones: `pool_dda_frag_ions.py`
e4f8b40a4146, `pool_dda_frag_score.py` dd47d62130ba, `pool_confident_replicate.py` df39ace54d27, by
SHA-256 prefix):
1. **Extraction:** raw scans with the expected channel and match rows.
2. **Scoring:** frozen ion rows with externally computed E per (query, scan), the per-run offset grids
   (`params.json` holds none), each pair's mode and fold, and the scan windows as the prototype stored
   them.
3. **Fitting:** multi-run training rows with the reference fitted parameters and fold membership.

Each includes a quartile boundary (ion 3 of 12), tied intensities (with the pilot's ranks recorded,
since its argsort does not guarantee stable ties), a zero-hit pair, a mode borrowing parameters and a
missing reference fold.
- E matches the prototype to 1e-6 per (query, scan), computed in the prototype's dtype (float32 rows, a
  float32 offset subtraction). Not on the best scan per peptide × run: the prototype's own rescoring
  agreed on the best scan only 98.85 % of the time, through an unstable sort.
- Parity runs the parity configuration (§3.1, §3.2) and the prototype's eligibility (header-matched
  FTMS scans). Every production change (eligibility, offset, objective, supply covariate, ties) is
  measured as a separate difference and reported, never folded into the parity result.

### 6.2 The offset against PROCAL

- On the 240 step-0 calibration runs, compare E's μ_run (MS2) and the Counter's MS1 offset against the
  PROCAL/standards anchors (about 0.2 ppm per run, protostar `calibrant_experiments.md` §7). The anchor
  peptides' observations are excluded from the offset fits, so the check is independent.
- **Pass:** a tolerance declared on development runs before the evaluation runs are looked at;
  reported with tails, failures and coverage by mode. Cross-fitted μ is reported beside in-sample μ.
- The α(z) level-gain assumption of §4 is checked on the same runs.
- `mz_axis` is not used for Orbitrap data. Its ion-trap use is untested against truth; the fixes the
  protostar report recommends for it are a separate change.

### 6.3 Real-data cases

B00, B01, B06, E10 and F08 as small slices from protostar, under `tests/data/ladder_evidence/`, each
under 400 KB as the existing fixtures are, with a README giving the ProteomeTools PRIDE accession, run
and scans. Each keeps its scans whole, or the frozen whole-scan features (percentiles, shadow counts,
window totals), since a slice of points cannot recompute them. They test §5.1 and §5.2.

### 6.4 E under a large search

Ledger #29's miscalibration (a decoy the best candidate with S ≥ 10 on 2.6 % of spectra) is protostar's
to explain for now, out of scope on the Constellation side. What Constellation owes it is the means: the
decoy population in every table (§2, `decoy_set`), both margins with their competitors and the best
decoy per spectrum (§3.5), so the question can be answered from the outputs.

### 6.5 Scale

Each PR's bench reports time and bytes per run on a real bundle: §1's added sweep cost; §3's fitting
and scoring sweeps; §3.5's CPU-ms per spectrum, merge and second pass, and output bytes against the
prototype's; §4's fit time per window. Budgets are set from the corpus: 4,200 runs under SLURM.

### 6.6 How protostar will test it

Not for Constellation to run, but it shapes what §5 must emit:
- **Labels and nulls:** in-pool peptides present by design, control-pool peptides absent, deletions and
  Met-ox forms the open populations. No target–decoy FDR (decision log D19). Pool membership says a
  peptide is present, not where its peak is.
- **A spectrum-blind graded set.** The gallery grades were made with MS1 visible, so they cannot
  validate acceptance; protostar will grade a fresh set from spectra alone. Such grades assess spectral
  identity; whether MS1 supports the inferred flux is §6.7's to measure.
- **E\* is noisy:** an order statistic of 8–9 control peptides, moving from 3.0 to 3.5 between two
  refits. protostar will estimate it from the tail of the control distribution, or fix it.

### 6.7 End to end, on planted signals

The proposal-to-fit path is run whole on planted signals, nulls and interferers, alongside fits at
windows declared in advance, so that the effect of selecting windows on E can be seen. At fixed
downstream rules, it reports:
- false proposals per target and run, and missed windows;
- localization error of the seed and of the fitted apex;
- interval coverage of N_total and the yields;
- false acceptance conditional on selection.

One-trigger cases and control targets with no eligible scans are in the denominators. Threshold tuning
is kept apart from this evaluation.

---

## Out of scope

- Ion-trap CID (the 0.5 Da regime) and ETD. Orbitrap HCD first; classes and tolerances extend later
  (GE-3).
- Fragment intensity prediction. No predictor enters E.
- Acceptance thresholds, the secondary list, labels and run selection (protostar).
- A smooth transmission filter (§1.2 leaves room for one).
- The kinetic model of fragmentation (§4, future work): its own plan, trained on the Counter's yields.
- Export of E as PSI: when mzIdentML or mzTab export lands, E's rows map onto `PSM_TABLE` with USIs.

## Open questions for the PI

Answered 2026-12-24:
- **The Counter's plan:** a new plan, superseding the MS2 parts of `counter-pt-reconciliation.md` (§4).
- **Margins:** both, identity and localization, over every eligible candidate (§2, §3.5).
- **Downstream:** E is written to `PRECURSOR_SCORE_TABLE` as one engine's score (§3.4); `results` is
  unchanged.
- **Large-search calibration, detectability, and protostar's numbers:** out of scope on the
  Constellation side for now (§3.1, §3.5, §6.4).
- **S/N as an ion count:** no; the Counter keeps its α(z) gain model (§1.4).
- After the second review: charge as the yields' conserved unit; the remainder's prior uniform at each
  level (replacing "uniform over the closed set"); yields shared across windows and acquisitions, held
  out; a gamma-Poisson likelihood with amplitude; Codex's MS1 contamination term; no proposals from
  losing candidates without an identity margin (§4, §3.5, §5.1).

Answered 2026-12-26 (§1.3, the fourth Claude review): a fragment's shadow reach is bounded by its
envelope with the 10⁻⁶ floor, at 2.2–2.9× 1b6a0ed's time for about 30× less peak memory (decisions
26, 31, 47); labelled lighter forms floored by each labelled atom's enrichment, 99 atom % by
default and settable per label (decision 35); every label path experimental, with a warning and a
mark in the outputs, until there is SILAC test data (decision 36).

Still open:
- **Families over indirect links** (§2 decision 14): keep the transitive closure, with a population
  fingerprint (built), or move to explanation-set competition in PR C's second pass? Recommended: keep
  it, and measure multi-explanation families on a real pool first.
- ~~**Deletion decoys' exclusion rule**~~ (§2, after the second review): settled 2026-12-28. Both are
  compared as molecules with I and L apart, a reversed protein's deletions in their own set's namespace;
  on human300 the decoys' routes are the reversed proteins' own less the 8 that are a target's sequence
  (§2 decisions 117 and 119).
- **E's null under density (D39, D45).** The science pre-review of PR A computed the implemented
  per-ion LLR under the model's own generative assumptions (a Poisson null with mean r = κλ points in
  ±W, the real point at π = 0.6 and N(0, 3 ppm), nearest selection, W = 20, f_R = f_N = 1). It found
  three things (probe `nullsim.py` in the review's directory):
  - **The null's expected LLR rises with local occupancy.** It is −0.832 nats per ion at r = 0.05,
    −0.323 at r = 1, −0.020 at r = 2 and **+0.363** at r = 3.74, where h_a = n_a = 20. E_H0[LR] is 1.95
    at r = 3.74, where a proper ratio gives 1. A precursor score is the best E over scans, so null E is
    higher in crowded scans: a bias in ranking, not only in calibration.
  - **The signal side.** When the real point loses selection to a nearer chance point (r = 3.74), the
    implemented LLR at e = 0 is 1.300, against an exact 0.617. Under that hypothesis the expected LLR is
    0.783, against 0.139 exact.
  - **Low exposure.** In sparse scans, D26's ½ prior is conservative for matched ions. At true r = 0.05
    and n_a = 0, a perfect ion loses 2.27 nats, so ions at a scan's range edges (b1 and y1 near its
    lower bound) are penalized and E depends on the acquisition range. At r = 0.3 and n_a of 5 to 20 the
    plug-in is slightly anti-conservative (+0.03 to +0.05 nats).

  The options are a properly normalized nearest-point null, a posterior rather than plug-in chance
  rate, and an explicit low-exposure stratum. Which one, and whether before or after B's held-out
  checks (null and decoy E by occupancy, by range edge), is for the PI. Until then E stays a ranking
  statistic (D39).
- **π as a MAP estimate (F27).** The fit now takes the prototype's hierarchy at every step and ends at its
  fixed point, which maximizes no objective. A prior on (a, β) whose MAP is the shrinkage would make the
  selected model a monotone EM with a stated objective. It would also need hyperpriors in place of k = 100
  and would depart from the prototype's π.
- **σ of chance-dominated bins (F28).** A bin whose weight is mostly chance points ends at the 15 ppm bound,
  and a scorer gives its hits a flattened error density (+0.29 instead of −0.32 at 18 ppm). The options
  are pooling with neighbours, or a prior on σ(I).
- **The fourth Claude review's author decisions (§1.3 decisions 38–40), to confirm:** own positions
  computed at an internal tail (the floor × 10⁻⁶), whatever `Isolation.tail`; the floor on P_F over a
  modelled envelope and on J under the monoisotopic isolation; no per-window cap from the gate's
  transmission (a fragment M0 channel in a window narrower than the envelope over-excludes about 5.4
  positions).
- **A complement's label lighter forms (§1.3, after decision 45):** not modelled; under the
  monoisotopic isolation a b ion opposite a K8 at +1 (J about 2 %) counts as chance. Model it, or
  leave it to the experimental label paths?
- **CLI.** Verbs (fit, score, propose, accept) with each part, or after protostar's SLURM use settles
  them? To be decided later; the library API is the deliverable until then.
- **A deletion that is also a target (§3.10, after C31):** settled by the PI's rule of 2026-12-28
  (record every route; C32): the target and the parent's other placements are localization alternatives.

## Evidence locations

protostar branch `exp/standards-ms1-pilot` (pilot scripts under `pipelines/experiments/pilots/`, not
all committed). Data under ESS `PAS2254/DBW/protostar/data/pilots/`.

| What | Where | Outputs |
|---|---|---|
| Per-ion rows from bundle centroids | `pool_dda_frag_ions.py` | `pool_dda*/frag/` |
| The ladder score s | `pool_dda_features.py` | — |
| The fit (EM) and evaluation | `pool_dda_frag_score.py`, `pool_confident_replicate.py` (`--train ladder`) | `pool_sibs*/replicate_ladder/params.json` |
| Physical width and shared scan offset | `pool_confident_coherence.py` | `pool_sibs/coherence*/` |
| Competition (benchmark) | `pool_global_bench.py` | `global_bench/runs20_{ladder,ox}/` |
| Met-ox forms | `protostar/search_space.py` (`with_met_ox`) | `pool_{dda,sibs}_ox/` |
| Gallery and summaries | `e_gallery.py` | `e_gallery{,_ox}/`; protostar `notebooks/pool_dda_figs/{ladderE,metox}/gallery/` |
| `mz_axis` on Orbitrap | `mzaxis_*.py`; protostar `docs/mz_axis_orbitrap_test.md` | `pilots/mzaxis/` |

protostar's contribution ledger rows #25, #26, #28 and #29 track the same capabilities.

## Where the reviews' items went

**2026-12-22** (earlier numbering): LE-0 → §1.1, §1.4, §1.5. LE-1 → §3.1 (ions), §3.4 (ion rows).
LE-2 → §3.1–3.4, §6.1. LE-3 → §1.2, §3.3. LE-4 → §4 (shared analyzer physics). LE-5 → §2, §3.5, §6.4.
LE-6 → §5.1. LE-7 → §4, §5.2. GE-4 → §1.2. Its Q1 (the production offset) is decided (§3.2, §6.2).

**2026-12-24** (Codex): 1, transmission applied twice → §1.3, §3.3, §4. 2, the closed simplex → §4
(charge conserved). 3, MS1 contamination and identifiability → §4. 4, amplitude in the likelihood →
§4. 5, the `all` rule and the dense view → §1.5, §3.4. 6, the channel preset → §1.2 (envelope),
§3.1 (ladder preset). 7, several isolation gates and brackets → §1.2, §1.5. 8, the offset's objective
→ §3.1, §3.2. 9, top K and margins → §2, §3.5. 10, failing triggers and padding → §5.1. 11, grain and
dependencies → Place in the package, §5, §4 (B2). 12, parity fixtures → §3.1, §3.2, §6.1. 13,
selection and validation → §4, §6.6, §6.7.

## Process for the implementing session

1. Read this file and both reviews; GE-1, GE-3 and GE-8 in `global-extraction.md`; the Counter CRs §4
   names.
2. Read the protostar scripts above; re-derive rather than copy. The reviews list their constants and
   tie rules with line numbers.
3. Before coding a part, record its accepted design and tests here.
4. One PR per subsection, with tests. Do not merge your own PRs; the PI reviews each one.
5. When a part lands, update the root `CLAUDE.md` current-state paragraph and the massspec `search` /
   `sweep` / `counter` rows. The Counter's description there should read "MS1 implemented; the model is
   joint MS1+MS2".
6. Report back with PR links; §6.1's parity results and the measured production differences; §6.2's
   comparison; §6.7's end-to-end results; each bench's numbers; and any place this plan was wrong about
   the code.
