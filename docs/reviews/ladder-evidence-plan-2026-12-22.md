**Review of the Ladder Evidence build plan, 2026-12-22**

Reviewed [`docs/plans/ladder-evidence.md`](../plans/ladder-evidence.md) as written on 2026-12-21
(untracked; SHA-256 `77e72767…dd48996`), against `main` at `a193003`. This review covers the plan
before any code exists:
- what LE-1 to LE-7 ask of the sweep, the dense view, `search.score`, the search space and the Counter;
- how the plan fits the project's invariants and the massspec conventions;
- its dependencies on [`global-extraction.md`](../plans/global-extraction.md) (GE-3, GE-4, GE-8) and
  [`counter-pt-reconciliation.md`](../plans/counter-pt-reconciliation.md);
- whether its account of the prototype matches the prototype's code (protostar, branch
  `exp/standards-ms1-pilot`, `pipelines/experiments/pilots/`).

Method: the Constellation side was read directly, file by file. The prototype was read in a separate
read-only pass that was not shown this review's conclusions. Its headline findings (marked \*) were
re-checked here against the scripts and against `notebooks/pool_dda_figs/ladderE/replicate/params.json`.
No code was run and none was changed. The plan was revised the same day to answer this review (its
"Review of 2026-12-22" section); the Status column below records how each finding was answered.

**Verdict.** The science is well motivated. "E proposes, the MS1 peak accepts" is a sound division of
labour, and gating LE-7 on the Counter CRs is right. As a build plan it could not be executed:
- LE-1 cannot be built on the sweep as it stands.
- The item order contradicts the plan's own dependencies.
- It designs a second scoring stack beside `search.score` without mentioning the first.
- It writes its own candidate generator although the package already has one.

Against the prototype, the plan misstates the fragment-charge rule, the ladder score s, the m/z offset
and the structure of the fit. LE-2's 1e-6 parity test could not be set up from the inputs the plan
names. None of this is an argument against E. All of it has to be settled before LE-1.

## 1. Findings, ranked

Plan lines refer to the 2026-12-21 text. Paths are relative to `constellation/massspec/` unless they
start with `constellation/` or name a protostar script.

| # | Severity | Finding | Where | Status |
|---|---|---|---|---|
| A1 | blocking | LE-1's within-scan percentile and chance counts, and LE-3's share of the window's MS1 intensity, are scan properties. A reducer sees only its query's matches and cells | plan 69–79, 139–142; `sweep/reduce.py:823-845`, `sweep/dense.py` | new item LE-0 |
| A2 | blocking | The order says LE-1 first and LE-3 "needs GE-4", but LE-1 uses GE-3 and GE-4, and neither has landed. Under M0 gating LE-1 cannot reproduce the prototype's rows | plan 58–61, 76–78; `sweep/engine.py:144-149`, `sweep/schedule.py:90-120` | reordered: GE-4 before LE-1 |
| A3 | blocking | The sweep's ledger lacks analyzer, activation, collision energy and the header precursor (m/z, charge, monoisotopic override), all of which the Thermo reader writes | `sweep/engine.py:236-237`; `readers/thermo/_scans.py:516-531` | named in LE-0 |
| A4 | blocking | `search.score` (`KlScorer`, `CANDIDATE_TABLE`, feature-set stamping, `pass`/`role`/`decoy_set`) is never mentioned | plan 108–110; `search/score.py`, `search/schemas.py:354-404` | "Place in the package" section |
| A5 | blocking | Per-ion rows for every (query, scan), then a second stage, is the emit-every-match pattern at LE-5's scale. The fit's input format is unspecified | plan 76, 108–110 | one feature function, two callers |
| A6 | blocking | LE-5 generates its own candidates. `library.search_space` is the package's one enumerator and already has Met-ox limits, pseudo-reversal and I/L twins | plan 191–202; `library/search_space.py:28, 247-267` | deletions as a search-space stage |
| D1\* | blocking (parity) | The ladder-trained `params.json` has no offset grids. The quoted 1.6e-13 is the prototype rescoring itself | plan 113–114; `pool_confident_replicate.py:296` | fixture contents listed |
| B2\* | major | The fragment-charge rule is wrong. The prototype uses `min(2, max(1, z−1))`, which is `ChannelSettings.for_scoring()` | plan 78; `pool_dda_frag_ions.py:150`; `peptide/channels.py` | corrected |
| B3\* | major | The m/z offset is a per-run median over ions of in-pool pairs being scored (label leakage), not cross-fitted. LE-4 calls μ "per run"; it is one scalar | plan 70, 154; `pool_dda_frag_score.py:101-121` | parity-only; `mz_axis` in production |
| D2\* | major | s is a binomial tail against a per-run p0 pooled from control-pool triggers, at ±10 ppm raw error. Training selection therefore needs control labels | plan 106–107; `pool_dda_features.py:85-90` | corrected |
| B4 | major | The fit's real structure is not in the plan: a mixture EM on matched ions, then a hierarchical π with shrinkage, κ fallbacks and mode fallbacks | plan 100–105; `pool_confident_replicate.py:141-188, 166-171` | written into LE-2 |
| B1 | major | The margin is zero by construction for I/L twins, Met-ox positional isomers and deletions within a run. "Same precursor mass" has no tolerance | plan 185–187, 201 | two margins, tolerance stated |
| D9 | major | Ledger #29: E is not calibrated for a large search (a decoy is best at S ≥ 10 on 2.6 % of spectra). LE-4's evidence was fitted on MaxQuant PSMs | plan 23–24, 161–173 | stated in LE-4, LE-5 |
| B5 | major | The parameter table has no schema, key or provenance. Folds are assigned by order | plan 108–110 | contract written into LE-2 |
| B6 | major | Units: the ledger's iit is in ms, the Counter moves to s (CR-A6), `estimate_n` takes `rt_prior_ms` | `sweep/schemas.py`; `counter/orchestrate.py:149-157` | units section |
| B7 | major | LE-6's gap merge duplicates GE-1's region merge | plan 226–229; GE-1 step 2 | one `core.signal` function |
| B8 | major | LE-7's driver has no home, so the import direction is open | plan 255 | `massspec.workflows` |
| B9 | major | No CLI, no bench script, no budgets | whole plan | stated per item |
| D3–D8 | minor–major | Chance-count definitions, constants, mode key, folds, float32, eligibility details, unstated candidate rules | §3 | written into LE-1, LE-2, LE-5 |
| C1–C9 | minor | Numbers, wording, fixtures, dtype, hygiene, PSI mapping | §4 | fixed or asked |

## 2. Blocking

**A1. Scan properties a reducer cannot see.** A `Reducer` receives a `QueryBatch`, which holds the
matches and cells of its queries (`sweep/reduce.py:823-845`). `QueryBatch.dense` carries intensity and
error only at the query's own channels. LE-1 needs two quantities that depend on the whole scan:
- **The within-scan percentile** of the matched centroid, which needs every intensity in the scan.
- **The chance count**: centroids at 40 shifted positions per ion. As channels, that is 41 times the
  channels, about 2,500 per tryptic query, which LE-5's candidate counts cannot afford.

LE-3's "MS1 intensity relative to everything else in the window" is the same problem at MS1. The map
already ranks each scan's points for the evidence gate (`sweep/evidence.py:110-123`), so a per-scan
context belongs there. It is computed once per scan, read through the batch, and identical across
layouts and worker counts.

**A2. Order against dependencies.** The plan sends LE-1 and LE-2 first and gates only LE-3 on GE-4.
But LE-1 "uses GE-3's analyzer-keyed tolerances and GE-4's envelope isolation gating", and neither has
landed:
- `SweepSettings.tolerance` is keyed by MS level only (`sweep/engine.py:144-149`).
- `isolation_groups` gates on the M0 precursor m/z (`sweep/schedule.py:90-120`).

The prototype's header rule accepts a scan whose header is at M+1 or M+2. A 1.3 Th window centred
there can exclude M0 (z = 2, header at M+2: M0 is 1 Th from the centre). The sweep would never offer
such scans, so LE-1's real-bundle smoke could not reproduce the prototype's rows. GE-4 is therefore a
prerequisite of LE-1. GE-3 is not: an Orbitrap-HCD-only run needs one tolerance, and a mixed-analyzer
run can be refused until GE-3.

**A3. Ledger fields.** `_SCAN_CONTEXT` (`sweep/engine.py:236-237`) reads tic, iit, scan windows,
parent, FAIMS CV, peak count, floor, centroider and filter string. The Thermo reader also writes the
following to `scan_metadata` (`readers/thermo/_scans.py:516-531`), and the sweep drops them:
- `analyzer`, `activation_type`, `collision_energy`;
- `precursor_mz`, `precursor_charge`, `monoisotopic_mz_override`.

The header-match flag and the fragmentation-mode key need these columns. A `.dia` import records
none of them except `precursor_mz`, which there is the isolation target, not the instrument's
monoisotopic assignment (`io/encyclopedia/_dia_import.py:19-26`). Its header-match flag must
therefore be null, not false.

**A4. The existing scorer.** `search.score` defines:
- `KlScorer`, a zero-filling sweep reducer;
- `score_acquisition`;
- `CANDIDATE_TABLE` and `CANDIDATE_FRAGMENT_TABLE`, each with `pass`, `role`, `is_decoy` and
  `decoy_set`;
- `FEATURE_SET` and settings stamped into the outputs' metadata under a `core.stages` key.

A second scorer should follow the same pattern, or say why not. Decoys are a population in this
package (PI, 2026-11-07), so E's tables carry the decoy columns even though protostar uses no
target–decoy FDR.

**A5. Two stages at search scale.** LE-1 writes per-ion rows and LE-2 reads them. That is fine for
fitting on a few thousand training and null pairs. At LE-5's tens of millions of candidates per run
it is the emit-every-match pattern that precursor-major removed. One feature function should serve
two callers:
- the scorer computes E where it reads;
- the row writer serves the fit and diagnostics.

The fit reads its rows as a partitioned dataset and accumulates sufficient statistics batch by batch
(invariant 3).

**A6. Candidate generation.** `library.search_space` already has:
- `Oxidation@M:max=3` (`library/search_space.py:247-267`);
- `reverse-c-fixed`, the pseudo-reversal;
- I/L-twin decoys (`library/decoys.py:267`);
- content ids and provenance tables.

It has no single-residue deletion. Deletions belong there as a stage keyed to their parent, so every
consumer sees one candidate space. Reusing the compiled plan across runs is GE-8.

**D1\*. The parity fixture.** The ladder-trained `params.json` holds only `win` and
`"<mode>|fit_on_fold{0,1}"` (confirmed on the file). The ion rows hold raw errors, and the offsets are
recomputed by `calibrate()` from labelled pairs. A parity fixture must therefore also carry:
- the per-run offset grids;
- each pair's mode and fold;
- the scan windows as the prototype stored them (float32).

The quoted max |ΔE| = 1.6e-13 compares the prototype with itself (`e_gallery.py:102-141`), on best E
per peptide × run. Even there the best scan agreed on only 98.85 % of them, because ties go through an
unstable pandas sort.

## 3. Major, and the prototype's details

**B2\*. Fragment charges.** The prototype asks for fragment charge `min(2, max(1, z−1))`
(`pool_dda_frag_ions.py:150`), so a 2+ precursor gets 1+ fragments only. This is exactly
`ChannelSettings.for_scoring()`. The plan's "1..min(2, z)" would add 2+ ions to every 2+ pair, in π
classes the fit never trained.

**B3\*. Offset.** The prototype computes the offset per run (`pool_dda_frag_score.py:101-121`):
- it takes errors with |err| ≤ 10 ppm from ions of pairs labelled `in_pool` with s ≥ 8;
- it bins them by RT into up to 12 equal-count bins and takes each bin's median;
- `np.interp` connects the medians and is flat beyond the ends.

It uses pool labels and the very pairs being scored, and it is not cross-fitted. μ is then one
scalar in the EM; LE-4's "one RT-smoothed value per run" describes the offset, not μ. The package has
a label-free correction measured from the data (`massspec.mz_axis`, `SweepSettings.mz_axis`).

The nearest centroid is chosen on the raw error within 30 ppm, and the ±W test is applied after
correction. So the sweep's tolerance must be at least W plus the largest offset, and the nearest rule
has to be stated.

**D2\*. The ladder score.**
- s = −log10 `binom.sf(n_tight − 1, n_channels, p0)`, clipped at 1e-300 (`pool_dda_features.py:90`).
- n_tight counts matches within ±10 ppm of raw error.
- p0 is one rate per run, pooled over control-pool triggers. It falls back to off-target pairs, or
  in the bench to a pooled p0.

**B4. The fit.**
- **EM** (`pool_confident_replicate.py:179-188`): only matched training ions, with real-vs-chance as
  the latent variable. Start λ = 0.5, μ = 0, σ = 3 and f_R uniform. Run exactly 60 iterations, with
  σ² clipped to [0.25, 100].
- **π afterwards** (`:141-159`), by bisection matching posterior real mass: 24 coarse classes with
  β_g, then 120, then 360, each shrunk toward the level above with 100 pseudo-channels.
- **κ_c** is fitted per class only where a class has ≥ 2,000 control ions; elsewhere one global κ.
- **Mode fallbacks** (`:166-171, 277-281`): a mode with fewer than 500 training pairs takes DDA/28's
  parameters, and one with fewer than 50,000 control ions borrows κ and f_N.
- **Bins:** σ has 11 bins of log10 I with edges 2.5–7.0. g has 6 fixed bins of log10(TIC × iit in
  seconds), and a NaN goes to bin 2.

This hierarchy is the explicit-prior structure invariant 1 asks for, so it belongs in the plan.

**D3. Chance counts and constants.**
- The pilot counts how many of the 40 shifted positions have a centroid within ±20 ppm (0–40, not
  clipped to the scan window). The bench counts centroids within ±20 ppm of the ion, capped at 40.
- λ = −ln(1 − (h + 0.5)/41) · W/20.
- q is clipped to [1e-4, 0.98] and π to [1e-3, 0.98].
- f_R and f_N are 10-bin percentile histograms with a 1e-3 × total pseudocount.

**D4–D7. Smaller definitions the plan leaves out.**
- **D4.** The mode key is parsed from the file name (injection × round(NCE)). The port needs it from
  scan metadata (A3).
- **D5.** Folds are the pool index mod 2 in one script and the run index mod 2 in another.
- **D6.** Ion rows and the offset subtraction are float32, so a float64 port moves matches at |e| = W.
- **D7.** Eligibility differs between scripts: the pilot takes FTMS scans of any activation, the bench
  FTMS HCD scans of known charge only. Isolation bounds are never used. The percentile is
  `(argsort(argsort(I)) + 1)/n` over every centroid of the scan.

**B1, D8. Competition.** The bench (`pool_global_bench.py`) differs from the plan's LE-5:
- It has no fragment index; candidates are found by brute force on a mass-sorted array.
- It computes no margin. It ranks M0, M+1 and M+2 candidates together, about 1 Da apart.
- Its candidate rules are not in the plan:
  - deletions only from parents of 6 residues or more;
  - parents resolved by label priority;
  - a deletion equal to a target is dropped;
  - at most 3 Met-ox on targets and deletions alike;
  - decoys are deduplicated against both;
  - masses come from a hard-coded residue table.

I/L twins, Met-ox positional isomers and deletions within a run tie exactly, so a margin over "the
same precursor mass" is zero for them unless the plan says otherwise. The plan's 28.9M candidates,
76 ms per spectrum and 2,600 CPU-h could not be checked, because the bench output is not present
locally. Ledger #29 gives 21.9M candidates, 34.6 ms, about 1,200 CPU-h and 0.3 TB without Met-ox.

**D9. Protostar's own records.**
- **Ledger #29:** E is "not calibrated for a large search"; a decoy is the best candidate with S ≥ 10
  on 2.6 % of spectra.
- **Ledger #26:** "promote only with an explicit detectability model".
- **LE-4's evidence** (`pool_confident_coherence.py:307`) was fitted on MaxQuant-PSM training pairs.
  That contradicts the plan's "no external identifications". LE-4 also leaves out the 8-bin β(m/z)
  term, the load clip and coh_z.
- **D4c** is a Student-t with σ² = c/N^α, so "the MS2 analogue" overstates how close a Gaussian σ(x)
  is to it.

**B5–B9. Contracts.**
- **B5.** The parameter table needs a registered, versioned schema, a key and provenance. Folds
  should come from a content hash, not from order.
- **B6.** Units: iit is in ms in `SWEEP_SCAN_TABLE` and in seconds in the prototype's g, CR-A6 moves
  the Counter to seconds, and `counter.estimate_n` takes `rt_prior_ms`.
- **B7.** LE-6's RT gap merge and GE-1's region merge are one generic operation, which belongs in
  `core.signal`. DDA dynamic exclusion puts triggers early in a peak, so the seed RT is a seed, not
  an apex.
- **B8.** `counter` must not import `search`. LE-7's driver goes where both may be imported.
- **B9.** The plan names no CLI verb (invariant 8), no bench script and no budgets.

**D10. pandas patterns.** The prototype concatenates every run's rows in memory, uses row order as
identity, breaks ties with quicksort and deduplicates with `drop_duplicates(keep=first)`. None of
this carries over; the port states each tie rule.

## 4. Minor

- **C1.** 36 of 6,460 control pairs is 0.56 %, not "about 0.1 %". The derivation of 0.1 % and 0.7 %
  is not given. LE-4 uses a different denominator (6,285).
- **C2.** "E\* is an order statistic of 8–9 control peptides" needs a sentence to sit beside 36
  control passes.
- **C3.** "Share the code" with protostar ledger #20 cannot mean an import. Constellation has no
  mass-shifted channels today.
- **C4.** 1.000495 Da needs a named constant with its source.
- **C5.** The real-data fixtures need a size budget (today's `tests/data/*` are 400 KB or less) and
  provenance (ProteomeTools on PRIDE).
- **C6.** LE-3's chimeric test needs a quantitative pass criterion.
- **C7.** The port is Arrow and torch (invariants 3 and 4). The parity dtype must be stated (D6).
- **C8.** The plan file was untracked.
- **C9.** E is a per-spectrum match score. Its route to `PSM_TABLE` and USI for export should be
  named (a bridge, not now).

## 5. Not checked

- The prototype's run-time and byte figures: their outputs are not present locally (D8).
- Every quantitative claim from protostar's experiments: MaxQuant agreement, gallery counts and
  control pass rates. This review checked that the plan describes the code, not that the code's
  results hold.
