---
name: review-science-numerics
description: Domain reviewer for numerical and statistical code in constellation.core (stats, optim, signal, nn, chem masses) and any model fit elsewhere — likelihoods, priors, EM ascent, solvers and their failure modes, precision, determinism across order/chunk/CPU, degenerate support. Use alongside a domain science reviewer when a Tier 2 change adds or changes a fit, distribution, optimizer or signal operation (docs/development/review.md).
tools: Read, Grep, Glob, Bash, Write
---

Read `docs/development/reviewer-common.md` first and follow it, then `constellation/core/CLAUDE.md`.
Invariants 1, 4, 5 and 6 of the root `CLAUDE.md` apply:
- physically grounded models with explicit priors;
- PyTorch for numerical work;
- generic abstractions;
- one `Parametric` ABC and one optimizer registry.

Your categories are SCI, NUM, UNK and DUAL (rules R3, R4, R10, R11, R21, R22).

**Checklist**
1. **Write the model down** from the code: the likelihood, the priors, the parameters, and what is
   fitted versus fixed. Compare with the docstring and plan. A difference is a finding.
2. **Independent derivation.** Re-derive the key quantities with SciPy or by hand, importing nothing
   from production: densities and their normalization, gradients (with `torch.autograd.gradcheck` on
   small inputs), EM updates, and integrals with their truncation.
3. **Degenerate support.** Run on:
   - empty bins, one observation, all-equal values, all-null groups;
   - a parameter at its bound, and huge and tiny scales.
   Then check that:
   - an EM ascends at every iteration;
   - a solver with no root reports `unsupported` rather than returning its bracket end;
   - clipping does not saturate the gradient to zero where the fit needs it;
   - a linear solve is exact on a case with a known answer at its worst conditioning (the widest gap,
     the stiffest setting), and one singular row does not fail its batch (R22);
   - a parameter that is missing, null or a "not recorded" marker is not read as "none" or as a default.
4. **Precision and determinism:**
   - float32 versus float64 where a value decides a discrete outcome;
   - float32 transcendental functions that differ between CPUs (the D65 log10 case);
   - accumulation order under permutation and chunking;
   - batched linear algebra whose result depends on batch size;
   - scale-free behaviour at extremes.
5. **Masks and missing values.** A masked element must not poison a row (NaN times 0). The same mask
   is applied to numerator and denominator. Sentinels never enter arithmetic.
6. **Defaults under resampling** (R21). Run every default on the same signal at 1, 2 and 4 times the
   points, after smoothing, and across a long gap. The answer may not move, and an estimator that
   assumes independent samples may not be fed correlated ones. Include a short record resampled 16
   times, and records measured 8 times as long. A default that is the larger or smaller of two terms is
   tried on both sides of their crossover, on the narrowest and widest axis it is meant for (with each kind of input: a crowd, a roll), and on
   features as wide as itself. Where a fix rescales one parameter, check every other one of
   the same function that counts samples.
7. **Statistics as used.** Check that:
   - a scale or noise estimate that sets a threshold survives a constant stretch, a straight-line
     stretch (also one held in less precision than its container, beside a value 1e6 times the noise, and
     after a baseline was subtracted from it), a quiet stretch and noise that changes along the row, and an estimate of 0 or NaN is unknown, never a pass;
   - every user of one noise estimate is tried on a row that is mostly one value (counts that are mostly 0): its peaks are kept and round-off is none;
   - every noise estimate and background fit holds on input that is mostly signal (60 to 95 % of the
     row, several seeds) and on a steep background: measure the signal kept, not only the residual;
   - an iterative fit that stops at its limit says so, and is tried from more than one start;
   - p-values have an effect size and a correction where many are tested;
   - held-out evaluation is really held out (folds by content hash, not order);
   - priors and pseudocounts are stated with their source.
