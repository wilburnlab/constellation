# Adversarial review of Ladder Evidence, 2026-12-24

**Recommendation — revise before approving the build plan.** The proposal/acceptance split is useful. The current joint model can reject a physically valid spectrum and miss MS1 interference when the contaminant closely tracks the target. Resolve findings 1–4 before treating the Counter outputs as evidence of agreement. Resolve 5–8 before freezing the sweep or training tables. Metadata work can proceed independently.

I reviewed [the plan](../plans/ladder-evidence.md) at Constellation `7e74e7b`, including the changes since the [previous review](ladder-evidence-plan-2026-12-22.md). Line references below are to the plan unless qualified. I checked the local sibling protostar pilots in `pipelines/experiments/pilots/`. The three scripts cited are untracked there, so their SHA-256 prefixes identify the snapshots reviewed. This is a design and source review. I did not reproduce the reported corpus metrics. The numerical examples below are constructed tests.

## Blocking scientific issues

### 1. Transmission is applied twice in the Counter and again in the production supply feature

Lines 184–197, 212–231, 328–331, 489–498, 557–567.

Write S = Σ pₖTₖ and Jᵢ for the right side of §1.3. Summing Jᵢ over fragment isotopes gives S by the plan's own convolution identity. Jᵢ is joint mass per incident precursor. The conditional distribution among transmitted precursors is Jᵢ/S. With M0 alone and p₀ = 0.4, the formula gives (0.4, 0, …). Multiplying by transmitted share again in §4 gives 16 products per 100 incident precursors at unit yield, where the answer is 40. A fitted yield can conceal this until it hits its bound. The whole-envelope test cannot catch this error.

Define N(t) explicitly as a rate in ions/s if multiplying by injection time. For a target-wide rate, include CR-B4's charge fraction f_z before applying the isolation of charge z. Use N(t) f_z τ y_j Jᵢ, or the equivalent conditional form with S applied once. Use pₖTₖ for survivors. Define zero transmission, tail truncation, and out-of-range observation masks separately. Test absolute counts for two charges, M0 only, M+1 only and partial transmission. Check ΣJ = S before masking.

For E, the numerator of co-isolation share is already transmitted MS1, and MS2 TIC measures the acquired scan. At fixed MS2 TIC × time and purity 1, changing S from 1 to 0.1 drops g by a full decade even if incident flux compensated exactly. At measured supply 10⁵·⁵ this crosses several bins. If TIC is intended to estimate post-isolation supply, use purity × TIC × time and test this invariance. If S is an empirical predictor of detectability, fit and evaluate it separately. Define zero and missing inputs. Holding the minor ladder's supply fixed cannot guarantee equal E because the other ladder also changes ranks and shadows. Test g directly and measure score shifts separately.

### 2. The closed simplex excludes valid fragmentation events

Lines 565–583, 633–643, 774. The plan supplies its own counterexample. If 100 doubly charged precursors each produce a detected b⁺ and y⁺, the expected counts are 100 and 100. The proposed simplex requires both yields together to be at most one. Even with no survivor and perfect gain calibration, the model must inflate flux, attribute real products to background, or report a mismatch. Overdispersion cannot repair the expectation.

Choose a conserved unit before choosing the prior. For charge fractions, convert to expected ion counts with the precursor-to-product charge ratio and account for lost charge explicitly. Alternatively put probabilities on events with a product multiplicity matrix. Test complementary fragments, mixed product charges and survivors at known gains. Keep detector response separate if the yields will train a chemistry model. A fraction defined by detection at line 565 cannot by itself certify the claim at line 642.

### 3. Use directional MS1 contamination evidence before interpreting the flux ratio

Lines 558–590, 676–702. **Proposed revision following PI feedback.** Give each MS1 isotope observation a latent contamination indicator in the joint fit. Put an asymmetric prior on the extra ion count, with a nonnegative contribution under interference. A deficit can reflect noise or censoring and needs separate treatment. High observed N is suspicious when it exceeds the clean prediction from the other isotopes, charge states, neighboring scans and MS2 evidence. A strong, coherent peak should remain credible.

Evaluate the centroid residual after the run offset and the space-charge shift supported by other ions in the scan. At high counts a large unexplained residual in either m/z direction is especially informative. Estimate clean precision from the inferred target count so the suspect intensity cannot set its own rejection threshold. Use the intensity and mass residuals together in the likelihood, counting each observation once.

Downweight plausible contamination through its posterior probability. Mask a centroid outside a calibrated clean residual range from the target fit and retain its value and mask reason for audit. Treat the masked measurement as unavailable, never as zero target flux. Report contamination probabilities, mask counts and remaining clean support per window.

**Test for line 702.** Plant excess counts in one isotope with positive and negative centroid shifts. Verify recovery of the target trace from the remaining evidence. Repeat with a coherent scan-wide space-charge shift, a clean high-count apex and a low-count observation with the same raw ppm error. Measure false masking and interval coverage. If masking removes all useful MS1 support, report insufficient evidence.

**Residual identifiability limit.** Suppose the interferer co-elutes proportionally, leaves no resolvable centroid displacement and matches the observed isotope and charge pattern. Even granting a valid simplex and known gains, consider one trigger with transmitted supply 100, observed products 20 and survivor 10. Yields (0.2, 0.1, 0.7 other) fit. An unresolved interferer doubles MS1. Supply 200 and yields (0.1, 0.05, 0.85 other) give identical MS2 means. The survivor scales exactly like the other free channels. This ambiguity persists across triggers for proportional interference. A single trigger cannot even test a change in shape. Inferring the MS2 flux with yields fitted to that same window can make the ratio near one by construction.

A uniform Dirichlet over d observed channels plus other gives other a Beta(1,d) marginal. With d = 10 the prior probability of losing over half is 1/1024. With d = 20 it is about one in a million. Changing the channel list changes the implied flux constraint. Missing scan coverage must mask observations without redefining the chemical yields.

In this indistinguishable case, require an independently constrained yield scale to claim excess MS1 flux. Otherwise report an indeterminate status and any defensible one-sided bound. Specify whether yields are shared across proposal windows, how the level gain ratio is anchored, and how uncertainty enters the ratio. Profile the likelihood on the two examples above with one trigger, proportional repeats and nonproportional repeats. Vary channel count and prior. Separate information supplied by the prior from information supplied by observations.

### 4. The proposed likelihood can discard the very amplitude being tested

Lines 581–593, 686–698. A Dirichlet-multinomial conditioned on the observed fragment total models relative allocation. Multiplying every predicted count by ten leaves normalized probabilities unchanged. The unobserved remainder has no measured count. Using N(t)τS as a known trial total instead needs a generative account of stochastic, gain-converted measurements, including totals exceeding the putative supply. Also, E's q is a probability of any chance match in a tolerance band. It gives no distribution for how many ions that match contributes.

Require a likelihood for the observed total as well as composition, including censoring, missing channels, shared centroids and quantitative background. Specify the provider for background when E is absent (§4 promises independent development and no Counter import of search). With yields fixed independently, hold composition constant and multiply counts by ten. Verify that the inferred supply or lack of fit changes. Include F08-like high MS2 with negligible MS1 and a co-isolated peak at a shared ion. A converged compromise alone does not establish consistency.

## Sweep and scoring contracts

### 5. The proposed reducer raises before scoring its first batch

Lines 285–293, 319–331, 391–395, 502–518. [dense.py](../../constellation/massspec/sweep/dense.py#L275) explicitly rejects the sweep-wide `all` rule. This also prevents the requested MS1 dense view for bracketing. Overlap groups describe overlapping theoretical tolerance intervals, including transitive overlaps, even when distinct centroids were selected. They cannot establish point reuse.

Define a ragged match representation with point IDs and empty eligible cells, an explicit reduction to one selected point per cell, and an MS1 rule independent of MS2. Keep all candidates through offset fitting. At raw errors −1 and +7 ppm, μ = +8 changes the winner. A single persisted nearest row cannot recover it. Specify replay or a second sweep, including how unmatched training rows retain shadow counts. Test this case, two distinct points in overlapping windows, one shared point and both empty, across layouts.

### 6. The stated channel preset drops required ions and isotopes

Lines 184–197, 389–395. [ChannelSettings.for_scoring](../../constellation/massspec/peptide/channels.py#L117) sets a 200 Th floor, ±10 Th precursor exclusion, library top ten and MS1 offsets −1 through +2. The pilot (`pool_dda_frag_ions.py` e4f8b40a4146, lines 60–71, 150) uses the full loss-free b/y ladder up to the charge ceiling. For example, y1 of a K-terminal peptide near 147 Th is lost even in a scan starting at 100 Th. A qualifying M+3-only trigger is invisible with those offsets.

Define a ladder preset and an isolation envelope independent of reported MS1 channels. The line 173 window also contains M+3 near 601.805. Line 197's expected vector only holds for a truncated fixture. Specify how far T extends after eligibility, and distinguish an eligibility cutoff from lost probability. An isotope below 1% can be the only transmitted isotope of an abundant precursor. Dropping that scan changes recall. Test both sides of ε and a heavy peptide with an eligible M+3.

### 7. There are multiple isolation gates and the numerator can refer to different scans

Lines 170–193, 315–340. The map uses [engine.py:552](../../constellation/massspec/sweep/engine.py#L552). The reducer reconstructs eligibility via [reduce.py:401](../../constellation/massspec/sweep/reduce.py#L401) and [schedule.py:254](../../constellation/massspec/sweep/schedule.py#L254). Window counts also use M0 at [reduce.py:444](../../constellation/massspec/sweep/reduce.py#L444). A map-only fix can produce hits with no corresponding eligible slots, or omit an unmatched slot and its negative LLR. Use one definition for scheduling, counts, sizing, map, replay and dense axes. Assert the exact eligible set against brute force, including zero-hit scans and multiple isotopes in one window. Layout equality alone permits all paths to be equally wrong.

[Dense.brackets](../../constellation/massspec/sweep/dense.py#L166) uses the query's MS1 axis. The independent window sweep uses the run's axis. A query RT boundary can remove one flank. Join on actual bracketing scan IDs, specify padding or missingness, and interpolate numerator and denominator before division. At midpoint between 1/1 and 0/99 the result is 0.01, versus 0.5 for interpolated ratios. Check measured points straddling the window edge and report unclipped discrepancies. Clipping can hide an inconsistent denominator.

### 8. Offset fitting lacks a fixed observation model and a reproducible objective

Lines 379–388, 412–431, 451–475. Error is called corrected and also distributed around μ. Parity can have both a supplied offset grid and a residual mode mean. Production needs a single explicit raw-to-residual equation. As μ moves, the nearest match and ±W membership can change. Rebuilding the selected sample changes the objective between iterations. Freezing the raw winner instead changes the proposed scorer. Define the fixed data used for fitting, the selection rule and window normalization, then specify how a run spanning several modes gets one offset.

The pilot (`pool_confident_replicate.py` df39ace54d27, 179–193) updates **360** mixing weights with pseudocounts, uses an unweighted-by-precision mean and smooths f_R. For unequal σ the Gaussian M-step for μ weights responsibilities by 1/σ². With fixed responsibilities of one, errors 0 and 8, widths 1 and 4, the optimum is 8/17 ppm. The pilot update moves to 4 ppm and decreases that fixed-width objective. Variance clipping alone gives no monotonicity guarantee for all updates. The pilot also omits the mixing weights from its returned parameters. The proposed 25-value trace and frozen-parameter run E-step need an explicit decision about those weights.

Keep parity and production objectives separate. Record the objective actually optimized, all state needed for scoring new runs, run IDs and per-run offset provenance. Test weak or empty runs, +8 ppm with narrow peaks, different widths, reselection and duplicated candidates sharing a centroid. Thousands of repeated candidate rows do not imply thousands of independent anchors. Include the offset inputs in score cache identity.

## Competition, handoff and validation

### 9. Top K cannot determine the promised margins

Lines 362–367, 529–547, 738–741. If the top 20 are positional isomers, the identity runner-up may be rank 21 in another reducer partition. Conversely, an isomer can be far below the cutoff. Two candidates can each have no isobaric competitor while explaining the same spectrum through different isotope windows. An absent competitor is not evidence of confident identity.

Define composition, I/L equivalence, positional families, charge and mass comparisons with examples including unrelated sequence permutations. Compute margins over all eligible candidates before truncation, with a global merge or second pass. Retain competitor IDs, scores, missing reasons and best decoy even outside K if needed for calibration. Test the rank-21 case across worker partitions. State whether losing candidates can seed independent proposals. Otherwise indistinguishable alternatives can each reuse the same observations and appear accepted.

### 10. Failed triggers bridge peaks and padded windows can double count them

Lines 649–672, 690–703. With a gap of 15 s, passing triggers at 0 and 60 s and failing triggers every 10 s form one cluster seeded at 30 s. Frequent DIA sampling can join an entire gradient. One HyperEMG then has to explain two peaks. Conversely, padding two separate clusters can give two fits of the same peak.

Cluster passing triggers first or bound the span linked exclusively by failures. Attach contextual scans afterward. Define which scans enter the quantitative fit, including eligible failures. Specify how overlapping fits are reconciled. Test the bridge, overlapping padding, a real doublet, and a weak peak with no passing trigger. The latter cannot reach §5.2 under the stated gate, including some gray-zone cases.

### 11. The output grain and dependencies conflict

Lines 88–94, 111, 606–610, 656–667, 676–688. A two-charge window cannot carry a single truthful precursor ID, query and charge as required of every row. Yields vary by precursor and mode, residuals by scan and channel. The window ID omits acquisition, so the same target and first scan in two runs collide if used alone. The driver converts seconds despite requiring A6, and promises CR-B2's floor without naming B2 as a prerequisite.

Define a composite acquisition/window key and child relations or nested arrays for query membership, yields and residuals. Preserve pass, role and decoy identity through grouping. Require B2 or mark the floor unavailable. Pin the seconds contract at the API boundary. Test two acquisitions with repeated scan IDs, two charges, two modes and one failed fit. Verify join cardinalities, units and missing diagnostics.

### 12. The parity fixture can pass while extraction and fitting are wrong

Lines 253–254, 399–401, 409–422, 709–718. The pilot (`pool_dda_frag_score.py` dd47d62130ba, 61, 88–99) uses default left insertion into quartile edges, giving right-closed bins. Ion 3 of 12 belongs in the first quarter. The plan says left-closed. The ion pilot line 148 uses double NumPy argsort without a stable tie guarantee. Stable lower-m/z ties are a sensible production decision but may change parity. The replicate pilot line 121 splits by pool. Hashing acquisition can separate replicates of the same pool and measures a different generalization task.

Require three independent fixtures. Start with raw scans and expected channel/match rows, then frozen rows and externally computed per-pair E, then multi-run training rows with reference fitted parameters and fold membership. Include quartile boundaries, tied intensities, a zero-hit pair, a mode borrowing parameters and a missing reference fold. The listed fixture lacks explicit expected per-pair scores. Freeze pilot snapshots and distinguish intentional production changes from port errors. Report both pool-held-out and run-held-out results if claiming transfer across pools.

### 13. Selection affects the quantitative fit and the proposed validation cannot isolate it

Lines 591–593, 720–725, 732–757. Selecting a window on unusually strong matched intensities and then using those same counts changes the conditional distribution of residuals, especially for a single trigger. Calling the second use quantitative does not remove selection. Spectrum-only grading can assess spectral identity but cannot decide whether MS1 supports the inferred flux. Known pool membership alone does not locate the correct peak.

Run the full proposal-to-fit path on planted signals, nulls and interferers alongside fits at predeclared windows. Compare false proposals per target/run, missed windows, localization error, interval coverage and false acceptance conditional on selection at fixed downstream rules. Include one-trigger cases and control targets with no eligible scans in denominators. Keep threshold tuning separate from evaluation. Predeclare PROCAL tolerances on development runs, reserve evaluation runs and report tails, failures and coverage by mode. Exclude anchor observations from offset fitting for the independence check. Preserve full scan context or frozen whole-scan features in the small fixtures.

## Suggested decision order

1. Settle the units, conservation law and identifiable outputs with the PI before making yield tables a training contract.
2. Specify the sweep's ragged-to-selected data path and independent eligibility oracle before changing layouts.
3. Freeze the three parity fixtures before porting EM. Separate production model changes in the comparison.
4. Prove global margins, proposal grouping and end-to-end validation on adversarial fixtures before corpus-scale runs.
