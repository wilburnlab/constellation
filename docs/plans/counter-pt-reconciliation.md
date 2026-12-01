# Counter ↔ ProteomeTools reconciliation: change requests

Status: proposed, 2026-11-20. Written from the protostar restart review, for a dedicated
Constellation session to implement here. Committed on 2026-11-30, ahead of implementation; the
implementing session updates this line as items land.

**Scope:** `constellation/massspec/counter/` and the parts of `readers` and `cli` it touches, at
`constellation@77f540f`.

**Why:** the Counter port (#69–#86, June 2026) was built against synthetic data and one real-data
smoke. Since then the protostar restart review found:
- correctness bugs;
- one modelling departure the PI has now rejected: Poisson-only intensity;
- several places where the notebook evidence and the port disagree.

Each CR names the protostar decision-log entry it feeds ("D-n", in
[`protostar/docs/counter_model_decisions.md`](https://github.com/wilburnlab/protostar/blob/main/docs/counter_model_decisions.md)).
The dated history across MS_Quant, Cartographer, Constellation and protostar is in
[`protostar/docs/history.md`](https://github.com/wilburnlab/protostar/blob/main/docs/history.md).
"Tests A–E" are protostar's restart experiments: A intensity likelihood (D5), B m/z offset level
(D4b), C space charge (D10), D binary interference state (D9), E MS1→MS2 conversion (D13).

**Evidence locations**
- **archive:** the private `wilburnlab/ms_quant_archive` (commit 30d4fc5), paths under `ProteomeTools/`.
  The reference fit is **nb42b**, on one file, Zolg2017 `01625b_GA1-TUM_first_pool_1_01_01-DDA-1h-R2`
  (60K DDA, 29 PROCAL). Its converged globals are in
  `results/calibration/nb42b/42b_global_params_printed.csv`.
- **The original model code:** `scripts/calibration_model.py`. It imports Cartographer branch
  `feat/chromatogram-logL-scoring`.

**Order and gating**
- Tier A: correctness. Do it first; it is small.
- Tier B: model features with evidence. CR-B1 is the priority.
- Tier C: switches that protostar experiments need. No model decision is baked in.
- Tier D: research. **Do not start**; it is gated on protostar Tests A–D.
- One PR per tier, or per CR where large, each with tests. Before coding a tier, add its design
  notes (accepted CRs, design, tests) to this file or a sibling plan.

---

## Tier A — correctness

### CR-A1 · The Counter CLI must parse ProForma modified sequences
- **Problem:** `cli/counter.py:175,225,290,516` build `Peptidoform(sequence=modseq)`, treating a
  ProForma string as a bare sequence. Any modified target crashes or is mis-massed. MaxQuant and
  ScribeTwo PSMs carry ProForma `modified_sequence`.
- **Change:** parse with `core.sequence.proforma.parse_proforma`, as other massspec code does.
- **Test:** a CLI round-trip with a carbamidomethyl-C and an oxidised-M target. Theoretical m/z must
  match `massspec.peptide.mz.precursor_mz` for the parsed peptidoform.

### CR-A2 · Component co-fit must align members' channels by m/z, not by index
- **Problem:**
  - `counter/candidates.py:217` `_channels_overlap` puts two targets in one component if **any**
    channel of one is within `collide_ppm` of **any** channel of the other.
  - `counter/component.py:56-61` then checks only that members have the same *number* of channels,
    and stacks them by channel index.
  - So when B's M+0 overlaps A's M+1, or a different charge state, B's predicted signal is added to
    the wrong cells.
- **Change:** build the member → reference channel map from the per-channel m/z centres. Score each
  member's channels at their own m/z on the reference grid; channels outside the grid are scored or
  censored, never silently re-indexed. Alternatively, refuse components whose overlaps are not
  index-aligned until this is supported.
- **Test:** a synthetic two-progenitor component where B's M+0 = A's M+1 (and a cross-charge case).
  Recover both N_total within the CI, and attribute the overlap cell to both members.
- **Feeds:** D9(a).

### CR-A3 · Counter end-to-end on bundle-v3 inputs and the current XIC schema
- **Problem:**
  - The Counter froze in June. Bundle v3 (#104), `XIC_TRACE` v3 and the sweep `extract_xic` (#105)
    came later.
  - `counter estimate` loads `--trace` through `load_xic`, but `counter calibrate`
    (`cli/counter.py:503-504`) uses `pq.read_table` on `--trace` and `--scan-metadata`.
  - No test runs the Counter from a v3 bundle.
  - The columns Counter reads (`counter/observe.py:120-133,281-292`) still exist in `XIC_TRACE` v3,
    so this is about the integration path, not a known schema break.
- **Change:** accept a bundle directory, or a sweep `SweepResult` trace, for both commands. Read
  scan metadata through the bundle API. Use one loader for both commands.
- **Test:** an integration test that runs `extract_xic`, `counter calibrate` and `counter estimate`
  on a tiny synthetic v3 bundle built with `tests/_massspec_fixtures.py` (`write_bundle`).

### CR-A4 · `convert_batch` should not report an outdated bundle as "already converted"
- **Problem:** `readers/thermo/_batch.py:63-67` `_already_converted` checks only that
  `manifest.json` exists. A pre-v3 bundle in the output parent is reported as `skipped`, and the
  run's downstream users then raise `OutdatedBundleError`.
- **Change:** check the manifest version with `bundle.read_bundle_manifest` or `_check_current`.
  Treat an outdated bundle as pending, or return `status='error'` with an "outdated, pass force=True"
  detail. Do not report it as skipped.
- **Test:** a v1 or v2 manifest stub in the output parent. Without `force`, the result is not
  `skipped`.
- **Note:** protostar's convert driver works around this itself (protostar #21), so this CR is
  hygiene, not a blocker.

### CR-A5 · Remove or wire dead parameters
- **Problem:**
  - `GlobalCalibration.rho` (`counter/calibration.py:56,100`) is persisted but has no effect.
  - `Progenitor.log_nu_intensity` (`counter/model.py:160`) is searched by DE
    (`counter/orchestrate.py:144`) but has no effect.
  - Dead parameters inflate the DE search and mislead readers of fit tables.
- **Change:**
  - `log_nu_intensity` becomes live under CR-B1.
  - `rho`: remove it, or wire it as the resolution factor ρ_R (see D15). Removing it is preferred
    until a protostar test identifies it.
- **Test:** every parameter in `GlobalCalibration` and `Progenitor` changes the log-probability. A
  parametrised gradient-nonzero test on synthetic data.

### CR-A6 · Injection time in seconds, not milliseconds (blocks CR-B1's real-data acceptance)

*Added 2026-11-21.*

- **Problem:**
  - `counter/iit.py` defines `N = I·τ/α` with τ in **milliseconds** ("ms convention", Thermo-native,
    used as-is), so it treats reported intensity as a rate per millisecond.
  - The intensity-to-ion calibration in the literature, and the reference fit, both use **seconds**:
    - Hsu et al. 2025 (J. Proteome Res. 24(11):5742–5754, doi 10.1021/acs.jproteome.5c00593) model
      `I = α·N/t` in ions/s. Their analysis code computes `IonCount = intensity * (injectionTime / 1000)`.
      It is at `github.com/uw-maccosslab/manuscript-ion-counting`,
      `bin/Ion_Calibration_Table1_FigS3-5.Rmd`.
    - They report Orbitrap α = 9.4–15.4 by instrument (Orbitrap Fusion 15.44), from the shot-noise
      variance of ion ratios. That is the same method as nb22–23 and nb42b.
    - nb42b (`scripts/calibration_model.py`, `iit_s`) fit α(1) ≈ 11.3 and α(2) = 21.5 in seconds.
  - With α near those values, the millisecond convention makes N 1000× too large. The shot-noise
    variance (∝ α·ΣI/τ) becomes 1000× too small, so the intensity likelihood is 1000× overconfident.
    Every censored-cell probability is off by the same factor.
  - The defaults α₀ = 1, α₁ = 15 are seconds-sized, so the current code is internally inconsistent.
- **Change:**
  - Convert τ to seconds where it enters: `accumulated_count`, or at the observation boundary, where
    `observe.py` builds `iit_ms`.
  - Update the dimensional analysis in the `iit.py` docstring ([I] = a.u.·s⁻¹; [α] = a.u.·s·ion⁻¹).
  - Update `simulate.py` (its `iit_ms` parameters) and any fixture that encodes the convention.
  - Raw intensities stay untouched.
- **Test:**
  - Units test: a synthetic scan with `I = α·N/τ_s` recovers N when τ comes from scan metadata in ms.
  - Real-data check, run by protostar as its "intensity-units canary": α(2) fitted on the nb42b file
    is about 21.5 (CR-B1 acceptance 2).
- **Feeds:** D1, D2, D8.

---

## Tier B — model features with evidence

### CR-B1 · Selectable intensity likelihood, defaulting to Student-t with per-progenitor ν_I (priority)
- **Decision:** D5 was **Adopted by the PI on 2026-11-20**. Poisson-only (#72, 753dc88) was
  motivated by a detection-edge bias on synthetic data and was never compared with Student-t on real
  data.
- **Evidence:**
  - nb20 compared Student-t with Gaussian.
  - nb25 found ν highly peptide-specific (archive `results/figures/nb25/fig07_nu_predictors.png`).
  - nb42b: median ν_I 6.4, range 2.3–20.8.
  - protostar stage-30 shard 0: the variance of isotope shares scales with summed intensity at slope
    −0.48, not −1.
  - protostar exp03: MS2 is over-dispersed by orders of magnitude.
- **Current code:**
  - `counter/panel.py` scores intensity as a Poisson PMF on `n = I·τ/α`, plus a Jacobian.
  - `counter/channels.py:51` `intensity_log_prob` (Student-t) is exported and never called.
- **Change:**
  - Add `intensity_likelihood ∈ {"student_t", "poisson", "negbin", "dirichlet_multinomial"}`
    (names are the implementer's call), with **`"student_t"` the default**.
  - Student-t form, as nb42b and `calibration_model.py` define it:
    `I_obs ~ t_{ν_I}(I_pred, √Var)`, with `I_pred = N(t)·f_z·p_k·α(z)` and
    `Var[I_k] = α(z)·ΣI_pred·p_k(1−p_k)/τ`, with τ in seconds (CR-A6).
  - ν_I is per progenitor (`log_nu_intensity`, revived), with sensible bounds.
  - In the additive-progenitor panel, `I_pred` and `ΣI_pred` sum over progenitors per cell.
  - **The censored term must match the chosen likelihood.** For Student-t, use
    `log P(I < floor) = log F_t((floor − I_pred)/√Var; ν_I)` instead of the Poisson void probability
    (see CR-B2 for the floor).
  - The gain-Jacobian bookkeeping (#74) must stay correct for each option.
- **Acceptance:**
  1. **Simulation:** recover ν_I, α and N_total under each likelihood, including with the other
     likelihood misspecified, with CI coverage ≥ 0.9 on synthetic panels.
  2. **Reproduce nb42b** on the reference file (as a **v3 bundle**; protostar's reconversion pilot
     produces it), with the 29 PROCAL targets and Student-t intensity:
     - α(2) within about 15% of 21.5, with τ in seconds (CR-A6 must land first). nb42b's α has
       ρ_R = 0.707 divided out; state the convention used;
     - median ν_I within [5, 8];
     - α_mz within [0.5, 0.7];
     - ν_mz within [6, 10].
     Report any systematic difference and why, for example flux vs counts (D11) or the offset level
     (D4b). Until the v3 bundle exists, complete the simulation acceptance and leave this as a
     documented follow-up. Do not substitute a different file.
  3. **Comparison hook for protostar Test A:** the same fit can be run under each likelihood, giving
     per-point held-out log-likelihoods and PIT values.
- **Feeds:** D5, D8, and Test A.

### CR-B2 · Detection floor from the scan, not 1 ion
- **Problem:**
  - `counter/panel.py:51` sets `_DEFAULT_FLOOR_IONS = 1.0`, one fixed ion count for every scan.
  - The floor is an *intensity*, so its ion equivalent scales with τ.
  - In nb42c the intensity floor was about 2,960 a.u.: the 0.1th percentile of matched MS1
    intensities. At the median τ of 1.4 ms and α(2) = 21.3, that is about 0.2 ions in the seconds
    convention (CR-A6), and several ions at long τ.
  - The "≈200 ions" in earlier notes (nb42c state of play, and this file before 2026-11-21) put τ in
    ms into seconds-convention arithmetic.
  - A floor below one ion suggests that the lowest matched intensities are noise peaks. So the floor
    should come from each scan's own record, not be inferred from percentiles.
- **Change:**
  - Take each scan's floor from `scan_metadata.intensity_floor` (`SCAN_METADATA` v5, #111; the
    lowest stored intensity). Keep it in intensity units, and convert it to ions per channel via α(z)
    and τ in seconds, per scan.
  - Let it be overridden per run.
  - Record the floor in the fit output.
- **Test:** censoring with the scan floor removes the downward bias in N_total on synthetic panels
  with realistic floors. Repeat on PROCAL across files.
- **Feeds:** D8.

### CR-B3 · α(z) fit per file, with a prior
- **Problem:**
  - `GlobalCalibration` defaults to α₀ = 1, α₁ = 15 (α(2) = 31). That is seconds-sized but
    applied with τ in ms (CR-A6), and no evidence supports it in either convention. The evidence, in
    seconds: nb42b α(2) = 21.5; Hsu et al. 2025 Orbitrap α 9.4–15.4 (fragment ions, charge not
    stated).
  - α is fit only with `--gain`, and there is no prior.
  - nb41 found a degenerate large-α mode without a prior. α₀ and α₁ are not separately identified on
    DDA PROCAL (too few z = 1).
- **Change:**
  - Fit α per file by default in `calibrate`.
  - Add an optional prior on α(2), or on α₁, e.g. log-normal centred near the nb42b value (α₁ ≈ 10,
    seconds convention) with a wide scale. Document it as a weak prior, not data.
  - Report α(z) at each charge with intervals.
  - Change the default initialisation to the nb42b values.
- **Test:** on synthetic data, α is recovered with and without the prior. With the prior off, the
  degenerate mode is detected and reported, not silently returned.
- **Feeds:** D1.

### CR-B4 · Fit all observed charge states of a target
- **Problem:** the CLI calibrates on charges 1–4 (`cli/counter.py:510`) but estimates **one charge
  per target** (`cli/counter.py:175,516`, `[z]`). The minor charge states' evidence is dropped.
- **Change:** targets carry a charge set, defaulting to the charges observed in the trace, and
  `Progenitor.for_peptide` is built with all of them. `f_z` is already modelled.
- **Test:** a 2-charge synthetic target gives a narrower N_total CI than the dominant charge alone, at
  the same truth.
- **Feeds:** D14.

---

## Tier C — switches for protostar experiments

### CR-C1 · Selectable m/z offset level
- **Problem:** the record disagrees with itself (D4b).
  - protostar's old guardrail said "per-scan offset across all ions".
  - The notebook code used the per-(peptide, scan, charge) mean over the peptide's own isotopes.
  - Constellation has one `mz_offset_ppm` per file (`counter/calibration.py:54,85`).
- **Change:** `mz_offset ∈ {"file", "scan_external", "peptide_isotope_mean"}`.
  - `scan_external` is estimated per scan from *other* confident ions in that scan, for example the
    calibration targets, leaving the scored peptide out. It is passed in as a per-scan table.
  - `file` stays the default until protostar Test B decides.
- **Test:** on synthetic data with an injected per-scan drift, `scan_external` removes it, and
  `peptide_isotope_mean` also removes an injected envelope-wide interference pull. That shows why it
  is the wrong choice for detecting interference.
- **Feeds:** D4b, D4c, Test B.

### CR-C2 · Scan covariates available to the m/z precision term
- **Problem:** the high-intensity rise in m/z error (archive nb37 `fig4_power_law_comparison.png`,
  `fig5b_power_law_by_kl.png`) may be space charge. The Counter never reads TIC or Thermo's
  compensation fields.
- **Change:**
  - Thread per-scan covariates from `scan_metadata` into the observation: TIC, τ, and
    space-charge / lock-mass compensation where present.
  - Add an optional precision extension, e.g.
    `scale² = c_mz/N^α_mz + c_sc·(TIC·τ)^γ` (form open), **off by default**.
  - The point is to make protostar Test C's model comparison possible, not to choose the form.
- **Test:** on synthetic data, an injected covariate-driven variance is recovered when enabled, and
  the extension has no effect when disabled.
- **Feeds:** D10, Test C.

---

## Tier D — research (do not start; gated on protostar Tests A–D)

- **CR-D1 · Joint uncertainty and coverage.**
  - Today: the CLI uses `inference="map"`, giving Laplace (`cli/counter.py:187`). `discover` and
    `component` report Laplace intervals *conditional* on the other progenitors
    (`counter/discover.py:295`).
  - Wanted: joint intervals (VB on the panel, or a joint Laplace) plus a coverage study, synthetic
    first, then PROCAL replicate injections.
  - Feeds D12.
- **CR-D2 · Per-point binary interference state as a generative mixture.**
  - The interfered component has a positive intensity excess, with a centroid pull coupled to that
    excess. Equivalently, it is the additive model with one unidentified progenitor averaged out.
  - Only after protostar settles D5 and D10.
  - Feeds D9(b).
- **CR-D3 · MS1 → MS2 conversion model.**
  - Use the precursor's N(t), interpolated at each MS2 scan through `QueryBatch.dense` /
    `Dense.brackets`, together with the MS2 scan's τ and isolation transmission.
  - Use an over-dispersed fragment model (Dirichlet-multinomial).
  - Only `c_j·α_MS2/α_MS1` is identifiable unless the gain carries over between levels.
  - Mask the ion-trap low-mass cutoff.
  - Feeds D13.

---

## Out of scope

- **protostar edits of any kind.** protostar owns the experiments (Tests A–E), the decision log and
  the pipelines.
- Changing defaults beyond what each CR says. In particular, the interference framing (D9) stays
  undecided.
- Profile-mode / frequency-grid work (protostar ledger #16, D17), which is deferred.

---

## Process for the implementing session

- **Read first:** this file in full; the protostar decision log and history linked above; this
  repo's `CLAUDE.md` files; `docs/plans/cartographer-counter-port.md` and
  `docs/plans/counter-real-data-deconstruction.md`.
- **Order:** tier by tier, A then B then C. Do not start Tier D.
- **PRs:** one per tier, or per CR if large. Each has tests and passes the full suite and the
  linters. Do not merge your own PRs; the PI reviews each one.
- **The decision log stays in protostar.** When a CR's acceptance result would change a D-entry, put
  the proposed new status and evidence in the PR description for the PI to carry over. Do not edit
  protostar.
- **Evidence:** the MS_Quant archive is private; clone it read-only if needed. Cite evidence by path.
  Do not copy notebook code; re-derive.
- **Optimizer:** `core.optim.DifferentialEvolution`, never scipy's.
- **Framing:** physics-first and generative. Every new parameter must change the likelihood (CR-A5).
- **Report back with:**
  - the PR links;
  - for each CR: done, partial or blocked, and why;
  - the CR-B1 simulation coverage numbers;
  - any place where this spec was wrong about the code.
