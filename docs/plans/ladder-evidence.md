# Ladder Evidence (E): an MS2 proposal score, and a joint MS1+MS2 Counter that accepts

Status: draft, 2026-12-21. Reviewed adversarially 2026-12-22
([`docs/reviews/ladder-evidence-plan-2026-12-22.md`](../reviews/ladder-evidence-plan-2026-12-22.md)),
then restructured 2026-12-23 after the PI's decisions on the Counter's scope, the mass offset and the
isolation filter. Not yet reviewed by the PI as a build plan. Written against `constellation@a193003`.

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
  0.18 ppm SD across the gradient. So E's EM fits one offset per (run, MS level, analyzer) on the rows it
  already has (§3.2), the Counter does the same at MS1 (§4), and the PROCAL standards are the
  independent check, not a calibration step the pipeline depends on (§6.2). No separate calibration
  pass.
- **Isolation is a swappable transmission filter, a rectangle first** (§1.2). Edge roll-off is
  small on current hardware; the interface lets a smooth filter replace it later.
- **The fragment isotope envelope given what was isolated is computed exactly** (§1.3). It is a short
  convolution of two isotope distributions, not a model to be learned.

## Place in the package

- **Modules.**
  - `massspec.sweep`: the scan description, isolation, point features, and shadow and window
    channels (§1.1, §1.2, §1.4, §1.5).
  - `massspec.peptide`: the conditional fragment envelope (§1.3).
  - `massspec.library.search_space`: deletions (§2).
  - `massspec.search.ladder` (new): the E scorer, its fit and competition (§3). E is a second scorer
    beside `search.score`'s `KlScorer`, built the same way: a sweep reducer, a `score_*` entry point,
    and a `FEATURE_SET`, settings and parameter-table identity stamped under a `core.stages` key.
  - `massspec.counter`: the joint fit (§4), in a revision planned on its own.
  - `core.signal`: a generic gap merge (§5.1), shared with GE-1.
  - `core.stats`: a generic fit-trace schema, the persisted form of `FitResult` (§3.2), for E's fit and
    the Counter's.
  - `massspec.workflows`: the driver from proposals to the Counter (§5.2).
- **Import direction.** `search` may import `sweep`, `library` and `peptide`. `counter` imports nothing
  from `search`. The driver lives in `workflows`, which may import both.
- **Tables** are registered with `core.io.schemas`, each with a `schema_version`: `LADDER_EVIDENCE_TABLE`
  and `LADDER_ION_TABLE` (§3.4), `LADDER_PARAMETER_TABLE` and its fit trace (§3.2), `LADDER_CANDIDATE_TABLE` (§3.5),
  `PROPOSAL_TABLE` (§5.1) and the acceptance table (§5.2). Every row table carries `acquisition_id`,
  `query`, `target_id`, `precursor_id`, `peptide_id`, `modified_sequence` (ProForma),
  `precursor_charge`, `is_decoy`, `decoy_set`, `pass` and `role`, as `CANDIDATE_TABLE` does: decoys are
  a population in this package even where protostar uses no target–decoy FDR. E does not feed
  `results` in this plan; it is written to `PRECURSOR_SCORE_TABLE` as one engine's score (§3.4).
- **Arrow and torch (invariants 3, 4).** No pandas. Fits read rows as a partitioned `pa.dataset` and
  accumulate sufficient statistics batch by batch; runs are never concatenated. Every tie has a stated,
  stable rule (content id, then scan), never an unstable sort.
- **CLI.** The library API is the deliverable until protostar's SLURM use settles the verbs (open, decided later). Each
  PR adds a bench script (`scripts/bench-ladder-<part>.py`, as `bench-scorer-v1.py`) reporting time and
  bytes per run on a real bundle.

### Units

| Quantity | Unit | Note |
|---|---|---|
| Retention time (every table) | s | as the sweep |
| Injection time in the ledger and `SWEEP_SCAN_TABLE` | ms | as recorded |
| Injection time inside E and the Counter | s | converted at one named place |
| g, E's supply covariate | log10(ions-equivalent) | §3.3 |
| Errors, tolerances, offsets | ppm | the unit carried beside each value, per the package rule |
| Counter seeds | s in `PROPOSAL_TABLE` | the driver converts to `rt_prior_ms` / `rt_sigma_ms` until the Counter moves to seconds (CR-A6) |

### Order

```
§1.1 scan description ─┬─► §1.2 isolation ─┬─► §3 E scorer ──────────┐
                       └─► §1.4, §1.5 ─────┤                         ├─► §5 handoff ─► acceptance
§1.3 fragment envelope ────────────────────┴─► §4 Counter (joint) ───┘
§2 candidate space ──────────────────────────► §3.5 competition
§6 validation: alongside every part
```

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
scan-major on disk and precursor-major, and across worker counts.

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

- **Problem:** a query is MS2-eligible only when its M0 m/z is inside the isolation window
  (`sweep/schedule.py`, `isolation_groups`, a `searchsorted` over queries sorted by M0). DDA often
  isolates M+1 or M+2: a 2+ peptide at M0 = 600.30 triggered at M+2 with a 1.3 Th window has the window
  [600.65, 601.95], which holds M+1 and M+2 but not M0. The sweep never looks.

  Among 8,221 in-pool, unmodified, Orbitrap best MaxQuant PSMs, 181 fail the prototype's header rule;
  in 176 of them an isotope of the peptide was inside the window; E < 0 for 36 % of those 181, against
  0.07 % when the header matches. These are most of gallery stratum C.
- **Change:**
  - **A transmission filter** `T(window, m/z) → [0, 1]`, a registered, interchangeable stage named in
    the settings and the stage key (the pattern of `core.signal.peaks`). The first and default is the
    **rectangle**: 1 inside the window's bounds, 0 outside. A smooth-edged filter can be added later
    without changing a caller; fitting an edge width belongs to the Counter (§4), the one model that
    can identify it.
  - **Eligibility:** a query is eligible in a scan when any isotope k with theoretical share p_k ≥ ε
    has T > 0. The isotopes and their shares are the query's own MS1 envelope from the channel
    generator. The gate expands each query into one point per such isotope (about 3–5), sorts them by
    m/z, and runs the same `searchsorted` per window, each query taken once. ε is small (1 %) and fixed:
    it decides cost only, since a low isotope contributes in proportion to its share.
  - **Transmission weights:** per (query, MS2 scan), the vector T_k over the query's isotopes, and the
    **transmitted share** Σ_k p_k·T_k. The vector is kept, not only the sum, because §1.3 needs it.
    Both reach reducers on the batch and the dense view, beside the cells.
  - **Precursor-major** widens each unit's read by the envelope's extent (K·Δ/z) so both layouts give
    the same rows.
  - **The header** is kept as a reported flag (the header precursor within 10 ppm of the query's M0,
    M+1 or M+2 m/z, at an equal or unknown charge), never a gate.
- **Test:**
  - the M+2-triggered example is eligible, with T = (0, 1, 1) and the transmitted share p_1 + p_2;
  - a window holding M0 only gives the share p_0;
  - identical rows across layouts and worker counts;
  - the cost of the gate against today's, on a real run.

### 1.3 The fragment isotope envelope given what was isolated

- **Problem:** when heavier precursor isotopes are transmitted, their extra neutrons end up in either
  the fragment or its complement. A fragment's monoisotopic peak then carries less than the transmitted
  share, and some signal moves to the fragment's M+1. A scalar transmitted share is only the precursor
  half of the bookkeeping. The error grows with peptide mass and is systematic for any model that
  treats fragment counts as products of a known input (§4).
- **Change:** a fragment-abundance mode in the channel generator (`massspec.peptide.channels`).
  Natural isotopes are distributed independently over atoms, so a fragment F and its complement C
  (F + C = the precursor) carry extra neutrons independently, and the precursor's envelope is their
  convolution. Given transmission weights T_k, the expected share of fragment isotope i is

    **share_F(i) = P_F(i) · Σ_k T_k · P_C(k − i)**

  where P_F and P_C are the isotope distributions of the fragment's and the complement's neutral
  compositions (from the labelled peptide's composition, as the fragment ladder already has it).
  - The distributions come from `core.chem.isotopes.isotope_distributions`, batched over many
    compositions at once; top-10 fragments per query is 20 small envelopes.
  - Binned by neutron count; isotopic fine structure (13C against 15N) is ignored, which is exact enough
    at these resolutions. Isotope-labelled modifications enter through composition, as elsewhere.
  - Neutral losses are out of scope, as they are for E.
  - This is the standard result (OpenMS has a conditional fragment isotope function on this principle;
    averagine approximations have been published for when compositions are not known). With
    compositions in hand, no approximation is needed.
- **Consumers:** the Counter's MS2 term (§4) uses all of it. E's port (§3) does not use it, so parity is
  unaffected; whether E's expected supply should later take the fragment's monoisotopic share is
  recorded as a follow-up.
- **Test:**
  - transmitting M0 alone gives every fragment a pure monoisotopic envelope;
  - transmitting the whole envelope gives each fragment its own unconditional envelope;
  - on small compositions, the shares equal a brute-force enumeration of isotopologues;
  - batched results equal one-at-a-time results.

### 1.4 Point features

- **Problem:** the sweep reduces a point to (m/z, intensity). The bundle holds more, and E needs more:
  - the Thermo reader writes `peak_resolution`, `peak_noise` and `peak_baseline` for every centroid
    of an Orbitrap centroid stream (`massspec/schemas.py`, nullable), and the sweep and the
    precursor-major copy drop them;
  - E's f_R / f_N read each matched point's rank within its scan;
  - a model of ion counts wants the intensity in physical terms: per unit of injection time, or over
    the noise band.
- **Change:** a point is (m/z, intensity, features). The kernels still match on m/z alone, as today,
  and carry the features a sweep asks for to its matches and cells by the point's index. A cell with no
  match has null features.
  - **Features are named and registered.** The settings name the features a sweep carries, the stage
    key records them, and a reducer asks for them by name. A feature nobody asks for costs nothing.
    Two kinds:
    - **instrument:** `peak_noise`, `peak_baseline`, `peak_resolution`, read as stored. They are null
      where the reader had none (ion-trap and profile scans, `.dia` imports).
    - **derived, normalized by the scan:** computed per scan as its points are read, never stored:
      - `percentile`: `(rank by intensity + 1) / n_points` over every point in the scan, ascending, ties
        to the lower m/z as the evidence gate's rank (`sweep/evidence.py`);
      - `tic_share`: I / TIC;
      - `intensity_x_iit`: I × injection time (s);
      - `snr`: (I − baseline) / noise, null where noise is.
  - **Whole-scan features need the whole scan.** Every MS2 scan is read whole within its window group,
    in both layouts, so `percentile` is exact at MS2. Precursor-major reads MS1 by m/z range, not by
    scan, so an MS1 `percentile` is either written by the precursor-major build as a column of its copy
    or refused there; E needs it at MS2 only, so the refusal comes first. Features of the point and its
    scan's scalars (`tic_share`, `intensity_x_iit`, `snr`) work at every level and layout.
  - **Precursor-major copies the instrument columns** when the bundle has them (layout version bump),
    and the build reports what they add to its size.
- **Test:**
  - on a synthetic scan with known points, every derived feature is exact, including ties;
  - features are identical across scan-major in memory, on disk and precursor-major, and across worker
    counts;
  - `snr` is null on a bundle without noise; an MS1 `percentile` under precursor-major is refused;
  - a sweep asking for no features gives today's rows and costs today's time.
- **Not the Counter's ion count.** `snr` is a feature for reducers that ask for it. The Counter takes its
  ion counts from its α(z) gain model, which preliminary data support as robust
  ([`counter-real-data-deconstruction.md`](counter-real-data-deconstruction.md), D4), not from S/N
  (PI, 2026-12-24).

### 1.5 Shadow and window channels: matching reduced in the map

Two inputs describe a place on the m/z axis rather than an observed point: how crowded a scan is around
an ion's m/z, and how much MS1 an isolation window let through. Both are matching problems. They use
the sweep's own kernels and rules and are reduced in the map to one number per cell, so they inherit
its guarantees (both kernels, its tolerances, identical rows across layouts and worker counts) without
adding rows. The same holds for the ion's own channel, which keeps every point within tolerance and
leaves the choice to the scorer.

- **The ion's own channel: every point within tolerance.** E's ions are matched with `AllWithin`
  (`sweep/rules.py`) at the sweep tolerance, which must be at least W plus the largest offset. Each
  match carries its point features (§1.4), and the scorer chooses among them:
  - by default, the nearest point after the offset correction;
  - as a setting, measured against the default: the likelihood summed over every point in the window,
    each either the ion or chance, as the mixture already models;
  - for parity, the prototype's rule: nearest on the raw error, ties to the lower m/z.

  On Orbitrap centroids at 20 ppm, two points in one window are rare, so this costs about what
  `Nearest` does.
- **Shadow channels: chance counts** (E's q).
  - An ion channel at m/z m and fragment charge z_f carries 40 shadow channels at m + k·Δ/z_f,
    |k| = 4..23, matched within ±20 ppm. Its chance count h is the number of shadows with at least one
    point: 0–40, the pilot's definition, which E's λ formula assumes. The bench's variant (points within
    ±20 ppm of the ion, capped at 40) is a setting, for parity with bench rows only.
  - Δ = 1.000495 Da, the peptide mass-cluster spacing, a named constant with its source. Shifting by
    whole periods of the lattice samples the same on-lattice density as the ion's own position;
    positions between clusters are mostly empty and would understate it. |k| ≥ 4 skips the ion's own
    isotopes; |k| ≤ 23 keeps the count local.
  - **A new rule**, `AnyWithin`: whether any point is within tolerance. Both kernels implement it and
    are held equal, as for the other rules.
  - **Reduced in the map.** Shadow matches are counted per (query, scan, channel) and discarded; they
    never become cells or match rows. Materialized, they would be ×41 cells, which does not scale to
    competition. Matched and counted, they cost little: point-driven work follows the points and the
    hits, not empty channels. An option keeps them, for diagnostics.
  - **Which channels get shadows** is a setting. Scoring needs matched channels only, since q appears
    only in the matched term of the LLR: the map matches the ion channels first, then the shadows of
    the matched cells. Fitting needs every in-range channel of the queries it is given, matched or not,
    because κ is set so that Σq over the null ions equals their matches.
- **Window channels: the MS1 transmitted by an MS2 window.**
  - One MS1 query per MS2 scan, compiled from the ledger: a single channel at the centre of the scan's
    isolation window, tolerance its half-width in Th, rule `SumWithin`, restricted in RT to the two MS1
    scans that bracket it. With the rectangle filter (§1.2) the sum is exactly the transmitted MS1
    total. A smooth filter would need a weighted-sum rule, added with that filter.
  - **The one engine extension is tolerance per channel.** Tolerance is set per MS level today, and
    windows differ in width (and offset) from scan to scan. The per-channel tolerance carries its unit
    explicitly.
  - **It runs before the search's sweep.** A search reducer works on one batch of queries and cannot
    see another batch's results, so the window queries are a short MS1 sweep of their own (about one
    query per MS2 scan; precursor-major reads each window's MS1 rows as a few row groups). Its result,
    the total at the previous and next bracketing MS1 scan, is joined into the ledger as two columns per
    MS2 scan. It depends on no search query, so it is stage-keyed by the bundle, the filter and the rule,
    and reused across searches.
  - **The co-isolation share** is then the reducer's to compute: the query's own transmitted MS1
    intensity (Σ_k I_k·T_k over its isotope cells at the bracketing MS1 scans, from `Dense.brackets`,
    with MS1 swept along with MS2) over the window total, interpolated in RT to the MS2 scan. It is
    clipped to ≤ 1 and null where there is no MS1.
- **Test:**
  - on a synthetic scan with a known point set, `AllWithin` with the nearest-after-offset choice equals
    `Nearest` when the offset is 0;
  - both chance-count definitions equal a brute-force count, for matched and unmatched cells, and no
    shadow reaches the output unless asked;
  - `AnyWithin` and per-channel tolerances give identical results under both kernels;
  - window totals equal a brute-force sum over the MS1 points;
  - a lone peptide's co-isolation share is 1, and two planted at 70 / 30 give 0.7 / 0.3;
  - identical across layouts and worker counts.
- **Bench:** the time and memory §1.4 and §1.5 add to a sweep, and the window sweep's time, per run.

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
- **What is compared with what** (the rules §3.5's margins use):
  - I and L are one composition, so I/L twins never set each other's margin to zero;
  - Met-ox site isomers and deletion positions of the same residue are positional isomers of one
    composition;
  - candidates from different isotope windows (M0, M+1, M+2, about 1 Da apart) are not one precursor
    mass. "Isobaric" is within the precursor tolerance, in ppm, stated in each output's metadata.
- **Test:** a synthetic FASTA gives the expected deletions, collapses and provenance; a run of one
  residue gives one candidate; a deletion equal to a target is absent; the counts on the prototype's
  pools match protostar's, apart from differences this design makes on purpose, which are listed.

## 3. The E scorer

A port of the prototype, held to it by parity (§6.1), with two departures decided above: the offset is
fitted, not taken from labels, and eligibility is §1.2's.

### 3.1 The model

For ion i of class c, with offset-corrected error e, intensity I and within-scan percentile r (§1.4):
- **present:** matched with probability π_{c,g} = sigmoid(a_c + β_g); error ~ N(μ, σ(I)); percentile
  ~ f_R(r). Otherwise a chance point may sit in the window with probability q.
- **absent:** a chance point with probability q; error uniform on ±W; percentile ~ f_N(r).
- **q = 1 − exp(−κ_c·λ)**, with λ = −ln(1 − (h + 0.5)/41) · W/20 from the ion's chance count h
  (§1.5), and κ_c a per-class factor fitted on null queries, which absorbs fragments shared across
  peptides (y1 of every …K peptide is the same ion).
- **LLR:** matched, log[π·N(e)·f_R(r) + (1−π)·q·U·f_N(r)] − log[q·U·f_N(r)] with U = 1/(2W);
  unmatched, log(1 − π); outside the scan's acquired m/z range, 0 (a missing range counts as inside, as
  in the prototype). **E = Σ LLR / ln 10** over the ladder.
- **Ions:** b/y from `massspec.peptide`, b1 and y1 included, no neutral losses, no precursor ion, at
  fragment charge `min(2, max(1, z − 1))`: `ChannelSettings.for_scoring()`, so a 2+ precursor gets 1+
  fragments only. Every point within the sweep tolerance is matched (`AllWithin`, §1.5), and the
  scorer takes the nearest after the offset correction (parity: nearest on the raw error, ties to the
  lower m/z, as the prototype); the ±W test is applied after the offset. Coincident channels (one
  point within tolerance of two ions) are each counted, as in the prototype, and flagged through
  `Dense`'s overlap groups.
- **Constants:** q clipped to [1e-4, 0.98], π to [1e-3, 0.98]. f_R and f_N are 10-bin percentile
  histograms with a pseudocount of 1e-3 × total. σ(I) is free in 11 bins of log10 I, edges 2.5 to 7.0
  in steps of 0.5.
- **Classes:** terminal basic residue × b/y × fragment charge × precursor charge (1..5+; 6 clipped to
  5) × position = 360. Terminal basic residue: C-terminal K/R, else N-terminal K/R, else neither.
  Position: ion 1, ion 2, then quarters of the length, left-closed, from each ion's own terminus.
- **Known limits, not fixed here:** ions are treated as independent; π is a class average, so
  non-tryptic pools (AspN, HLA) lose ions to it. A detectability model is out of scope for
  Constellation for now; protostar's ledger #26 makes it a condition for promoting E beyond
  proposals.

### 3.2 The fit

Per fragmentation mode (§1.1), cross-fitted across two folds of runs. Folds come from a content hash of
the acquisition (xxh64, the package convention), not from order.

1. **Mixture EM** over matched training ions only, real against chance: start λ = 0.5, μ = 0, σ = 3,
   f_R uniform; σ² clipped to [0.25, 100]; 60 iterations in parity, to convergence in production
   (below).
2. **π by bisection**, matching the posterior real mass over every in-window training channel,
   hierarchically: 24 coarse classes (b/y × fragment charge × position) with β_g; then 120 classes;
   then 360, each shrunk toward its parent with 100 pseudo-channels (`prior_k`).
3. **κ by bisection** on log κ in [−6, 6] (60 steps) over the null ions. The global κ makes Σq equal
   the null matches. A class with ≥ 2,000 null ions gets its own κ_c, making Σq equal its matches + 0.5;
   every other class takes the global κ. f_N comes from the null ions.
4. **Fallbacks:** a mode with < 500 training pairs takes a named reference mode's parameters (DDA/28 in
   the prototype); a mode with < 50,000 null ions borrows κ and f_N.

**The offset μ** is one constant per (run, MS2, analyzer), fitted as a nuisance in the same mixture.
For a run in the scored fold, the mode's parameters come from the other fold, and μ_run alone is
fitted on that run's own matched ions (E-step with the parameters fixed, M-step for μ only), so no
labels and no separate pass are needed. The sweep's raw tolerance must be at least W plus the largest
offset expected (the prototype matched within 30 ppm raw). Fitting a nuisance with one or two degrees
of freedom on thousands of ions moves any one candidate's score by about 1/N; cross-fitting μ is cheap
and is reported as a check (§6.2), not run by default. What must stay out of sample are claims of
accuracy: wrong-call rates are never reported on the pairs that fitted π and κ.

**Training and null sets** are supplied by the caller; the fit does not choose them. protostar uses
in-pool pairs with s ≥ 4 for training and triggers on control-pool peptides (absent by design) as
nulls. A label-free choice (high-s pairs; decoy or off-window triggers) is a setting, so that E is
usable outside ProteomeTools.

**The ladder score s**, which selects training pairs: s = −log10 `binom.sf(n_tight − 1, n_channels,
p0)`, clipped at 1e-300; n_tight counts ions within ±10 ppm raw error; p0 is one rate per run, pooled
over the null set's triggers, falling back to off-target pairs below 1,000 null channels, or a pooled
p0 given by the caller.

**`LADDER_PARAMETER_TABLE`** replaces `params.json`: long-form, one row per (mode, fold, parameter,
index), keyed by mode and fold. Its metadata holds W and every bin edge, the fallback each mode took,
the digests of the training and null sets, the fold rule and the code version. A `core.stages` key is
taken over all of it, and the scorer's outputs name it.

**The fit trace and convergence.** The prototype records nothing about its optimization and runs a
fixed 60 EM iterations with no convergence test, so whether 60 is enough is unknown. Every fit here
writes a trace beside the parameter table, in the generic fit-trace schema of `core.stats` (below),
long-form so that it joins the parameter table on (mode, fold, parameter, index):
- **EM:** one row per iteration and parameter (μ, the mixing weight, σ in 11 bins, f_R in 10 bins:
  about 25 values), and per iteration the observed-data log-likelihood and the largest relative
  change in any parameter.
- **Bisections** (π at each level of the hierarchy; κ global and per class): one row per solve, not
  per step: the final residual (for κ, Σq − target), the steps taken, the final bracket width, and
  whether the solution sits at a bracket end (log κ at ±6). A pinned value looks like a fitted one in
  the parameter table; only the trace tells them apart.
- **μ_run:** per run, the iterations, the final change, the log-likelihood and the value (what §6.2
  compares against PROCAL).

Convergence is a recorded fact:
- **Parity** keeps the prototype's fixed 60 iterations, and the trace reports how much was still
  changing at the 60th.
- **Production** iterates until the log-likelihood's relative change and the largest relative
  parameter change are both below stated tolerances, under an iteration cap. `converged` is recorded
  per (mode, fold) in the parameter table's metadata. A mode that did not converge is warned about by
  default and refused under a strict setting.

**Test:**
- the EM's observed-data log-likelihood never decreases (clipping σ² keeps this true, since the
  likelihood has one maximum in σ², so a decrease is a bug);
- on the parity fixture and a synthetic fit, every bisection ends within tolerance and none is pinned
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
  peptide's own expected supply: log10(transmitted share (§1.2) × co-isolation share (§1.5) × TIC ×
  iit_s), binned the same way.
- The parity port keeps the prototype's g. The production g is a refit with a different feature set,
  recorded in the parameter table; a fit under one g is never applied under the other.
- **Test:** on a synthetic chimeric scan with two planted ladders at shares 0.7 / 0.3, both are scored,
  and the minor ladder's E is within a stated tolerance of the E it gets alone at the same supply, and
  above 0. On real data, the 176 header-off MaxQuant scans are scored and reported back.

### 3.4 Outputs

- **One feature function, two callers.** The scorer reducer computes E where it reads, from the dense
  view, §1.4's point features and §1.5's counts, and writes `LADDER_EVIDENCE_TABLE`, one row per
  (query, MS2 scan): E, s, ion counts (expected, matched, in range), the transmitted and co-isolation
  shares, the header flag, the mode and μ_run. With `per_ion=True` it also writes per-ion LLRs.
- **A precursor score** (PI, 2026-12-24). Each (precursor, acquisition) also gets one row of
  `PRECURSOR_SCORE_TABLE`:
  - `score` is the maximum E over the precursor's scans;
  - `engine` names the ladder scorer and its parameter table's stage key;
  - `qvalue` and `pep` are null, since there is no FDR;
  - `pass`, `role`, `is_decoy` and `decoy_set` are carried from the evidence rows.

  The peptide × run value (charges merged, Met-ox forms apart) is derived from these rows, not stored.
  `results` is unchanged.
- **The ion-row reducer** writes `LADDER_ION_TABLE`, one row per (query, MS2 scan, ion), through the
  same function: raw and corrected error, intensity, percentile, chance count and the scan covariates.
  It is for fitting and diagnostics on training and null sets; nothing at search scale writes ion rows
  by default.
- **Test:** on a synthetic scan with a planted ladder and a known point density, the rows are exact; E
  separates planted ladders from chance; the EM recovers planted μ and σ; the π stage recovers planted
  class rates, including a sparse class shrunk toward its parent.

### 3.5 Competition per spectrum

- **Problem:** targeted scoring asks only "is this peptide's ladder in its own triggers?". Deletions
  and off-pool sequences need every candidate whose isotopes the window transmits (§2), scored on the
  same spectrum and ranked. A deletion's confidence is its margin over the best alternative; the PI
  prefers margins to site-specific priors at this stage.
- **Change:** score with §3.1, keep the top K (default 20) per spectrum with per-ion detail for the
  leaders, ties broken stably by content id, into `LADDER_CANDIDATE_TABLE`. Report each candidate's rank
  and two margins (PI, 2026-12-24), under §2's comparison rules:
  - **identity margin:** over the best candidate of a different composition (I = L) that is isobaric
    within the precursor tolerance;
  - **localization margin:** over the best positional isomer of the same composition.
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
- **Test:** a synthetic run with planted parent, deletion and Met-ox spectra ranks each first with the
  expected identity margins; an I/L pair and two Met-ox isomers get the expected localization margins;
  on one real run, rank-1 calls match the prototype's (protostar supplies `percand`) apart from listed,
  intended differences.

## 4. The Counter's joint MS1+MS2 fit

Planned in a new Counter revision plan, to be written, which supersedes the MS2 parts (CR-D3) of
[`counter-pt-reconciliation.md`](counter-pt-reconciliation.md) (PI, 2026-12-24). Recorded here is what
this plan requires of it, so the two stay consistent.

- **One precursor ion-count trace N(t)**, HyperEMG in RT, explains both levels in one fit. There is no
  MS1-only first pass.
- **MS1 term:** the isotope envelope at each MS1 scan, with CR-B1's Student-t intensity model, all
  charges of a target (CR-B4), and a per-run m/z offset fitted as a nuisance, as E's is (§3.2).
- **MS2 term:** the expected count of fragment j in MS2 scan s is
  N(t_s) (through `Dense.brackets`) × injection time × transmitted weights (§1.2) × the fragment's
  conditional isotope share (§1.3) × **y_j(mode)**, the fragment's yield. The Counter holds no
  fragmentation physics; it takes yields from a provider.
- **The yield y_j(mode)** is the expected fraction of the transmitted precursor that ends up as detected
  fragment j, for one precursor (peptide × charge) under one fragmentation mode (analyzer, activation
  type, energy: §1.1). It is shared by every MS2 scan of that precursor in that mode.
  - **The channels are a closed set:** the modelled fragments, the **surviving precursor** (its
    transmitted isotopes, matched as a channel at MS2), and an unobserved remainder ("other": ions not
    modelled, outside the scan range, or lost). Their yields sum to 1. The survivor is an internal
    anchor: survivor plus products cannot exceed what was transmitted, which bounds the absolute scale
    that CR-D3 notes is otherwise identifiable only as c_j·α_MS2/α_MS1. How tightly it bounds it depends
    on the remainder's prior, which is stated and tested.
  - **The first provider: free yields.** One Dirichlet-distributed vector per (precursor, mode), over
    the closed set, fitted jointly with N(t) and the MS1 term. The prior is uniform over the closed
    set, the remainder included (PI, 2026-12-24).
  - **Yields are an output.** The acceptance table (§5.2) carries each window's fitted yields with their
    intervals. Across a peptide's NCEs and activation types they are the training targets for a kinetic
    model of fragmentation (below), and its provider replaces or sets the prior behind the same
    interface.
- **Over-dispersion is modelled** (a Dirichlet-multinomial or equivalent): protostar's exp03 found MS2
  over-dispersed by orders of magnitude, and without it the MS2 channels would swamp MS1 and give
  falsely confident fits.
- **Co-isolated material** enters as a background term in the fragment likelihood, from §1.5's
  co-isolation share and E's chance term.
- **What DDA can constrain.** DDA samples a peak's MS2 a few times, pushed to the leading edge by
  dynamic exclusion, so MS2 mostly constrains amplitude and location at those times while MS1 carries
  the shape. That still beats two passes: an interferer that inflates MS1 shows up as MS1 flux the
  fragment counts at the triggers do not support, a diagnostic instead of a bias. In DIA, MS2 carries
  the shape too.
- **No circularity with E.** E chose the window by ladder presence, so acceptance does not re-score
  presence. The MS2 term is quantitative: do the fragment counts scale with the transmitted precursor
  flux?
- **Shared analyzer physics** (the prototype's LE-4 evidence, kept here because both models can use
  it): a physical m/z width law σ(x) in the ion count x = I·iit_s/z_frag (a logistic in log10 x between
  a low-x plateau and a high-x floor, plus a high-abundance upturn), and a scan offset shared by all
  ions of a scan, rising with trap load. Fitted on 66 runs, six modes (on MaxQuant-PSM training pairs,
  so to be refit on ladder pairs): plateau 4.8–7.0 ppm, floor 0.22–0.32 ppm, midpoint at log10 x ≈
  3.6–3.7, scan-offset SD τ ≈ 0.26–0.35 ppm, γ ≈ 0.065–0.087 ppm per 10⁵ ions. It changes no
  classification (E\* 2.5 against 2.75; MaxQuant recovery 0.942 against 0.941), so it is for physical
  fidelity and shared parameters, not accuracy. The width law is a Gaussian counterpart of D4c's
  Student-t (σ² = c/N^α_mz): comparable, not the same model. Integrating the scan offset out needs
  Gauss–Hermite quadrature, which goes in `core.stats` (it has none today).
- **Development does not wait for E.** The pools' known peptides, at known retention times, are targets
  to fit against.
- **Prerequisites** among the Counter CRs: A1 (ProForma), A2 (component alignment), A3 (v3 inputs), A6
  (seconds), B1 (Student-t), B4 (all charges); the MS1→MS2 term itself is the new Counter plan's.
- **Its fits record their convergence** in the `core.stats` fit-trace schema (§3.2): a summary per
  window fit by default, the full trace on request. The acceptance table (§5.2) carries each window's
  `converged` and stop reason, so a window that did not converge is never read as one that found
  nothing.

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
   and cheap.
4. **Activation types differ in structure.** Ion-trap CID excites only the precursor's m/z (products
   cool, little secondary fragmentation; a low-mass cutoff), HCD heats everything (consecutive
   fragmentation; an internal-energy distribution broader than thermal, so T_eff is rougher), and ETD
   is not thermal.
5. **Yields, not intensities.** It trains on the Counter's yields, which have detection, transmission
   and AGC separated out, so that it learns chemistry and not the instrument.

## 5. From E to the Counter

### 5.1 Proposals

- **Problem:** E is per scan. Taking the best-E scan's RT went wrong in named ways:
  - **B01 (MPLLTPR):** about 12 triggers across one MS1 peak, all E 10–21; the best fell on the tail
    (2,108 s), the apex near 2,050 s.
  - **B00 (DKNESLTMRLHETLKQCQ):** two separate peaks with triggers of similar E (12.4 against 10.7);
    best-E chose the smaller; the PI and MaxQuant chose the larger.
  - **B06 (ILDFSATPDLPDQVLR):** a same-mass doublet 60 s apart, both on-mass, both E 35–40: a peptide
    can have two real peaks.
- **Change:** `PROPOSAL_TABLE`, one row per (acquisition, target, window).
  - A target's scored triggers are grouped into RT clusters by a generic gap merge in `core.signal`
    (intervals closer than a gap join), the same function GE-1's region merge uses. The gap is in
    seconds, a setting.
  - A window is a cluster with at least one trigger at E ≥ a gate (a setting; protostar passes its
    E\*), widened by a margin in seconds.
  - The window id is deterministic: the target's id and the cluster's first scan, through
    `core.ids.content_id`.
  - Each window carries RT bounds; a seed RT, the median of passing triggers' RTs (dynamic exclusion
    puts triggers early in a peak, so this is a seed, not an apex); the charges seen; trigger counts,
    total and passing; E max and the E of the best two triggers; header and share summaries; the best
    scan.
  - A target can have several windows. Nothing here chooses between them; the Counter does. MS1 peak
    finding stays in the Counter.
- **Test:** one peak gives one window; two separated peaks give two; two triggers exactly one gap apart
  follow the merge's stated boundary rule; a lone passing trigger gives a flagged one-trigger window;
  ids are stable across worker counts and layouts.

### 5.2 The driver and the acceptance table

- **Change:** a driver in `massspec.workflows` that fits each proposal window with the Counter's joint
  model (§4), all charges of the target, seeded at the window's RT (seconds converted at the call), and
  writes a registered, versioned acceptance table, one row per window, with the quantities acceptance
  is judged on:
  - N_total with its interval;
  - the fitted peak (apex, width) and its shape-fit quality against the run's calibrated shape prior;
  - isotope coherence (fitted shares against theory);
  - the m/z residual location and spread about the run's offset;
  - agreement across charge states;
  - peak height over the local floor (CR-B2);
  - **from MS2:** the fragment-count residuals at each trigger, the ratio of MS2-implied to
    MS1-observed precursor flux, and the fitted yields (survivor and remainder included) with their
    intervals.

  Every window is reported. Several accepted windows for one target are allowed (doublets).
- **Not in this part:** the acceptance thresholds and the secondary list. protostar sets those and
  records them in its decision log; Constellation emits the quantities.
- **The cases it must handle:**
  - **E10 (VHTEEKPCK):** "≥ 3 consecutive scans with M0 and M+1 within ±5 ppm" passed in a dense
    early-gradient noise floor, M0 at +3.3 ppm and no peak. The PI rejected it.
  - **F08, F09:** excellent spectra (spectral angle 0.93 and 0.75 against Prosit) with no coherent MS1
    peak. Both rejected; in the joint model their fragment counts imply a flux MS1 does not show.
  - **The gray zone (−3 ≤ E < 3):** of 12 cases the PI accepted one and half-accepted two, the three
    with a real MS1 peak.
- **Test:** synthetic: a planted peak in one of two windows is found and the empty window reports
  N_total near 0; a planted doublet reports two peaks; flat noise at the target m/z reports no peak; an
  MS1 interferer under a true peak is reported as excess MS1 flux, not as the peak. Real: the fixtures
  of §6.3.

## 6. Validation and scale

Alongside every part, not after it.

### 6.1 Parity with the prototype

- The fixture, supplied by protostar: the prototype's `params.json`, one run's ion rows, the per-run
  offset grids, each pair's mode and fold, and the scan windows as the prototype stored them.
  `params.json` holds no offsets, so the fixture must carry them.
- On it, E matches the prototype to 1e-6 per (query, scan), computed in the prototype's dtype (float32
  rows, a float32 offset subtraction). Not on the best scan per peptide × run: the prototype's own
  rescoring agreed on the best scan only 98.85 % of the time, through an unstable sort.
- Parity uses the prototype's offsets and eligibility (header-matched FTMS scans) as settings; the
  difference in E between those and production's (§3.2, §1.2) is measured and reported.

### 6.2 The offset against PROCAL

- On the 240 step-0 calibration runs, compare E's μ_run (MS2) and the Counter's MS1 offset against the
  PROCAL/standards anchors (about 0.2 ppm per run, protostar `calibrant_experiments.md` §7).
- **Pass:** the residual RMS well below σ at the run's typical intensity (a stated number, set when the
  first runs are in). Cross-fitted μ is reported beside in-sample μ.
- `mz_axis` is not used for Orbitrap data. Its ion-trap use is untested against truth; the fixes the
  protostar report recommends for it (folds split by analyzer, a refusal when an FTMS curve's precision
  is coarser than the analyzer's accuracy, a documented SE) are a separate change.

### 6.3 Real-data cases

B00, B01, B06, E10 and F08 as small XIC + MS2 slices from protostar, under
`tests/data/ladder_evidence/`, each under 400 KB as the existing fixtures are, with a README giving the
ProteomeTools PRIDE accession, run and scans. They test §5.1 and §5.2.

### 6.4 E under a large search

Ledger #29's miscalibration (a decoy the best candidate with S ≥ 10 on 2.6 % of spectra) is protostar's
to explain for now, out of scope on the Constellation side. What Constellation owes it is the means: the
decoy population in every table (§2, `decoy_set`) and both margins, so the question can be answered
from the outputs.

### 6.5 Scale

Each PR's bench reports time and bytes per run on a real bundle: §1's added sweep cost; §3's scoring
and fitting cost; §3.5's CPU-ms per spectrum and output bytes against the prototype's; §4's fit time
per window. Budgets are set from the corpus: 4,200 runs under SLURM.

### 6.6 How protostar will test it

Not for Constellation to run, but it shapes what §5 must emit:
- **Labels and nulls:** in-pool peptides present by design, control-pool peptides absent, deletions and
  Met-ox forms the open populations. No target–decoy FDR (decision log D19).
- **A spectrum-blind graded set.** The gallery grades were made with MS1 visible, so they cannot
  validate acceptance; protostar will grade a fresh set from spectra alone.
- **E\* is noisy:** an order statistic of 8–9 control peptides, moving from 3.0 to 3.5 between two
  refits. protostar will estimate it from the tail of the control distribution, or fix it.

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
- **The yields' prior:** uniform over the closed set, the remainder included (§4).
- **The Counter's plan:** a new plan, superseding the MS2 parts of `counter-pt-reconciliation.md` (§4).
- **Margins:** both, identity (I = L) and localization (§3.5).
- **Downstream:** E is written to `PRECURSOR_SCORE_TABLE` as one engine's score (§3.4); `results` is
  unchanged.
- **Large-search calibration, detectability, and protostar's numbers:** out of scope on the
  Constellation side for now (§3.1, §3.5, §6.4).
- **S/N as an ion count:** no; the Counter keeps its α(z) gain model (§1.4).

Still open:
- **CLI.** Verbs (fit, score, propose, accept) with each part, or after protostar's SLURM use settles
  them? To be decided later; the library API is the deliverable until then.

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

## Where the review's items went

The review of 2026-12-22 cites the earlier numbering. LE-0 → §1.1, §1.4, §1.5. LE-1 → §3.1 (ions), §3.4 (ion
rows). LE-2 → §3.1–3.4, §6.1. LE-3 → §1.2, §3.3. LE-4 → §4 (shared analyzer physics). LE-5 → §2, §3.5,
§6.4. LE-6 → §5.1. LE-7 → §4, §5.2. GE-4 → §1.2. Q1 of the review (the production offset) is decided
(§3.2, §6.2).

## Process for the implementing session

1. Read this file and its review; GE-1, GE-3 and GE-8 in `global-extraction.md`; the Counter CRs §4
   names.
2. Read the protostar scripts above; re-derive rather than copy. The review lists their constants and
   tie rules with line numbers.
3. Before coding a part, record its accepted design and tests here.
4. One PR per subsection, with tests. Do not merge your own PRs; the PI reviews each one.
5. When a part lands, update the root `CLAUDE.md` current-state paragraph and the massspec `search` /
   `sweep` / `counter` rows. The Counter's description there should read "MS1 implemented; the model is
   joint MS1+MS2".
6. Report back with PR links; §6.1's parity result and the offset difference; §6.2's comparison; each
   bench's numbers; and any place this plan was wrong about the code.
