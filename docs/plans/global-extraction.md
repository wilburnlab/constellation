# Global extraction for ProteomeTools N(t): sweep work items

Status: proposed, 2026-11-23. Written from protostar's extraction pilots, for a dedicated Constellation
session. Committed on 2026-11-30, ahead of implementation; the implementing session updates this line
as items land.

**Scope:** `constellation/massspec/sweep/`, `massspec/quant/chromatogram.py`, `massspec/rt/`, and a
new screen reducer, at `constellation@6e47177`. Counter changes are not in scope here. They live in
[`counter-pt-reconciliation.md`](counter-pt-reconciliation.md); **CR-A6** (injection time in seconds)
must land before any Counter fit on this data.

**Why.** protostar re-analyses about 4,200 ProteomeTools runs: synthetic pools of about 1,000 known
peptides, acquired as DDA, 2xIT_2xHCD, 3xHCD and ETD.
- **Search:** global. Every one of 824,863 sequences in every run, z = 1–6, isotopes M−1..M+3, and
  fragments in MS2.
- **Confidence:** in-pool vs off-pool labels, not decoys.
- **Output:** the record a per-peptide, per-injection N(t) fit needs. Window width, point inclusion and
  zero handling are left to the fit, not decided by the extraction.

The design and the pilot measurements are in protostar's
[`docs/extraction_design.md`](https://github.com/wilburnlab/protostar/blob/main/docs/extraction_design.md)
(merging there with the pilot PR). The numbers below come from it.

**What the pilots measured** (Constellation 6e47177; one Orbitrap Fusion Lumos run has about 3,900
MS1 scans of about 1,300 centroids each, at 360–1,300 m/z):
- **Full MS1 screen.** 2.48M (sequence, z) queries × 5 isotope channels give 2.8–5.0 × 10⁹ matches per
  run at 20 ppm.
  - With `QuerySummaryReducer`, precursor-major takes 68–121 s at 16 workers (4 / 8 / 16 workers:
    257 / 143 / 87 s).
  - Scan-major at 30% of the queries takes 690–745 s whatever the worker count, and spills 16.5 GB.
  - A zero-filling reducer is 25–30× dearer than matches only.
- **Compile.** `compile_queries` takes about 60 s for 2.48M targets, the same for every run that shares
  an m/z range.
- **Screen features** (21 DDA runs, true in-pool regions vs off-pool regions, AUC):

  | Feature | AUC |
  |---|---|
  | log Σ I·iit | 0.91 |
  | qualifying scans | 0.90 |
  | \|offset-corrected median ppm\| | 0.88 |
  | KL of renormalised isotope shares | 0.80 |
  | cosine | 0.79 |
  | logistic combination | 0.965 |
  | count-scaled multinomial deviance | 0.35 (**inverted**) |
  | M−1 / max ratio | 0.40 (inverted) |

  Off-pool sequences make 1.3–2.4 candidate regions per query per run.

## Work items

Order: GE-5 and GE-6 are small fixes. GE-3 blocks production MS2. GE-1 and GE-2 are the new reducers.
GE-4, GE-7 and GE-8 are improvements. One PR per item or per pair, each with tests.

### GE-1 · `CandidateScreenReducer`: a global MS1 screen as a matches-only reducer

- **Problem:** nothing reduces a global MS1 sweep to candidates in place. `XIC_TRACE` would be about
  10⁹–10¹⁰ rows per run.
- **Change:** a sweep reducer (`zero_fills = False`; MS1; precursor-major and scan-major alike). For
  each query (a peptidoform at one charge; isotope channels M−1..M+3, rule `nearest`):
  1. **Per-scan features**, for scans with ≥ 2 of M0..M+2 matched, including the most abundant
     isotope:
     - `kl` and `cos` of the observed vs theoretical isotope shares, both renormalised over the
       matched set, with no pseudocount;
     - `m1_ratio` = I(M−1) / max I(M0..M+2);
     - `e_mean` = mean ppm error over the matched isotopes, minus a per-run offset given in the
       settings;
     - `e_spread` = max − min ppm error across those isotopes;
     - `flux` = Σ I·iit, with iit in seconds.
  2. **Qualifying scans:** `kl ≤ kl_max` and |`e_mean`| ≤ `e_max`. Merge them into regions along the
     run's MS1 scan order, allowing up to `gap` non-qualifying scans. Keep regions with ≥ `m_min`
     qualifying scans. Defaults from the pilots: kl_max 0.1, e_max 10 ppm, gap 2, m_min 3.
  3. **Per region:** apex (the maximum of flux·exp(−kl)), rt_left and rt_right, n_qual, Σ flux, median
     and max cos, median kl, max m1_ratio, median e_mean and its MAD, median e_spread, and a combined
     score from a weight vector in the settings (logistic over standardised features; protostar fits
     the weights per injection type). Keep the top `k` (5) per query by score.
  4. **Emission:**
     - Targets carry an optional boolean column (e.g. `emit_all`). Such queries emit every region.
     - Other queries emit only regions with score ≥ `threshold`.
     - A query-hash sentinel fraction (e.g. 1%) is always emitted, as an unbiased null.
- **Output:** a `CANDIDATE_SCREEN` table (versioned schema) with the per-region fields above plus
  target_id, charge and rank.
- **Do not include:** count-scaled goodness-of-fit terms. They rank bright, real signals worst (AUC
  0.35 measured), the over-dispersion failure that nb42b also hit.
- **Tests:**
  - A synthetic bundle with one clean envelope and one interferer gives the expected regions, apex and
    features.
  - Output is identical across layouts and worker counts.
  - `emit_all`, threshold and sentinel behave as specified.

### GE-2 · Tier-2 model-input reducer: the dense record for N(t)

- **Problem:** `extract_xic(rule="nearest", drop_unmatched=False)` gives the record today, but as a
  long `XIC_TRACE`. That is 55–130 KB per (sequence, z) for a whole gradient, and about 1.8 TB for the
  corpus. It also lacks fields the model needs.
- **Change:** a zero-filling reducer over `QueryBatch.dense(level)` / `dense_chunks` that writes, per
  (query, run):
  - **MS1 cells:** intensity, ppm error, matched, acquired (acquired-but-unmatched is a censored zero;
    not acquired is missing). Optionally, the number and intensity of the other points within
    tolerance.
  - **MS1 slots:** scan, rt, iit (and whether it was imputed), TIC, `intensity_floor`, AGC fields.
  - **MS2 slots whose isolation window covers any isotope of the precursor:** analyzer, activation
    type, NCE, iit, isolation bounds, the transmitted share of the theoretical envelope, the fragment
    cells, and `brackets()` to the parent MS1 slots.
  - A compact columnar layout, chosen by the implementer: for example, one row per (query, slot) with
    list columns per channel kind.
- **Tests:**
  - Round-trip on a synthetic bundle.
  - Every acquired MS1 cell in the window is present.
  - Brackets resolve for ≥ 99% of MS2 slots (the pilot measured 99.7–99.99%).
  - Bytes per (query, run) are reported.

### GE-3 · MS2 tolerance per analyzer (blocks production MS2)

- **Problem:**
  - `SweepSettings.tolerances` is keyed by MS level only. ProteomeTools 2xIT_2xHCD runs mix ion-trap
    MS2 (needs about 0.5 Da) with Orbitrap MS2 (needs about 20 ppm) in one run.
  - The scan ledger does not carry the analyzer.
  - The pilot worked around this by sweeping twice and keeping rows by scan analyzer.
- **Change:** carry `analyzer` (and activation type) in the ledger. Allow tolerances keyed by (level,
  analyzer), falling back to the level's.
- **Test:** a mixed-analyzer synthetic run matches ion-trap fragments at 0.5 Da and Orbitrap fragments
  at 20 ppm in one sweep.

### GE-4 · Isolation gating by the whole isotope envelope, with the transmitted share

> **Superseded (2026-12-24)** by [`ladder-evidence.md`](ladder-evidence.md) §1.2: isolation through a
> swappable transmission filter (a rectangle first), eligibility on any isotope above a share ε, and
> the per-isotope transmission weights that §1.3's conditional fragment envelope needs. The text below
> is kept as the original statement of the problem.

- **Problem:** a query is MS2-eligible only when its M0 m/z falls inside the isolation window. DDA often
  isolates M+1 or straddles the envelope.
- **Change:**
  - Make a query eligible when any isotope with theoretical share ≥ ε is inside the window.
  - Record the transmitted share per (query, MS2 scan); GE-2 consumes it.
- **Test:** an M+1-triggered synthetic scan is eligible, with the correct transmitted share.

### GE-5 · Zero rows under rule `all`

- **Problem:** with `rule="all"`, `extract_xic(drop_unmatched=False)` writes only matched rows. On a
  real 3xHCD run that was 75–1,319 of 3,230 MS1 scans per channel, in both layouts, while `nearest`
  writes all 3,230. The fill path in `QueryBatch.cells` appears to need the cell keys in order. Under
  `all`, several points share a cell.
- **Change:** fill unmatched cells under `all` too, or refuse `drop_unmatched=False` with `all` and
  explain why.
- **Test:** under `all` with zero-fill, rows per (query, channel) equal the eligible acquired scans.

### GE-6 · `rt.align` thread count

- **Problem:** with torch's default thread count (one per core), a 40-point `align` takes 66 s on a
  104-core node, against 0.04 s on one thread. The modal refinement adds about 6.5 s per fit. Over
  hundreds of runs both matter.
- **Change:** run the small fits single-threaded (a context manager around the fit), or document it
  prominently. Consider cheaper defaults for the refinement.
- **Test:** a 40-point fit finishes in under 0.5 s whatever `torch.get_num_threads()` returns.

### GE-7 · Global sweeps: scan-major scaling

- **Problem:** scan-major does not get faster with more workers for a global MS1 sweep. At 4, 8 and 16
  workers it took 690–745 s and spilled 16.5 GB. Precursor-major was 9–23× faster.
- **Change:** document that precursor-major is the layout for global screens. Optionally, find the
  serial step in scan-major (the shuffle of matches through disk?).

### GE-8 · Reuse a compiled plan across runs

- **Problem:** about 60 s of each global-screen run is `compile_queries`, identical for runs that share
  channels and m/z range.
- **Change:** a documented way to compile once and sweep many bundles: persist the `QueryPlan`, or make
  it safe to pass one plan to several sweeps, with `acquisition_id` per sweep.

## Links to the Counter change requests

- **CR-A6:** Counter injection time in seconds. GE-1's flux and GE-2's record use seconds.
- **CR-B2:** the floor from `intensity_floor`. GE-2 carries it per slot.
- **CR-B4:** all charges of a target. GE-2 keeps z = 1–6 together per sequence.
- **CR-A3:** Counter on v3 inputs. Counter should read GE-2's record.
- **CR-D3:** the MS1→MS2 conversion. GE-2's brackets, transmitted share and analyzer feed it.

## Out of scope

- Fitting the screen-score weights. protostar fits them from labelled runs and passes them as settings.
- Run selection, labels, RT transfer and SLURM orchestration (protostar).
- Profile-point sweeping.

## Process for the implementing session

1. Read this file, then protostar's `docs/extraction_design.md`.
2. For each work item, record the accepted design and its tests here (or in a sibling plan) before
   coding, as Constellation's plans do.
3. One PR per item or pair, with tests; GE-5 and GE-6 first.
4. Report back with measured numbers, so protostar can update `extraction_design.md` and decision log
   D18/D19: GE-1's rows per run and runtime on a real bundle, and GE-2's bytes per (query, run).
