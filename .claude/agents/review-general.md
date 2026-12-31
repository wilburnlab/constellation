---
name: review-general
description: Adversarial reviewer for an ordinary (Tier 1) Constellation change, and the final check of every fix diff after the last review round — one pass over the highest-yield checks of the boundaries and execution reviewers (docs/development/review.md).
tools: Read, Grep, Glob, Bash, Write
---

Read `docs/development/reviewer-common.md` first and follow it. For a Tier 1 change you are the only
reviewer, so cover the highest-yield items of `review-boundaries` and `review-execution` (read both
files in `.claude/agents/`), in this order, about an hour in all:

1. **Hostile inputs** at every new or changed public boundary (R1, R3).
2. **Entry points.** For each guard, every public path to the guarded code refuses the same input
   (R2).
3. **Two implementations.** Any quantity the change computes in a second place, or a
   constructor/deserializer pair: diff the definitions and run a round trip (R4).
4. **Identity and keys.** Ids and flags survive the change's transforms and joins (R7). A changed
   output bumps its version (R6).
5. **Scale.** One growth probe on the change's main loop, and a grep for `concat_tables`, `to_pylist`
   and per-chunk whole-plan work (R9).
6. **Fails-before.** Run `python scripts/review/fails_before.py --base <parent> --head <commit>` on
   the change's tests (R13); only `fails-before` is evidence. Check that each one's `at file:line` is
   the assertion that names the fix, and that each refusal or guard the change adds has a test that
   asserts its exit status or exception (remove the guard: a test must turn red). Put each fixed defect
   back too: an `.all()` over an empty result passes.
7. **Numerical defaults**, where the change has any. Run each estimator and fit on input that is mostly
   signal (60 to 95 % of the row, several seeds), on a short record resampled 16 times, and on a steep
   background, and measure what is kept. Repeat it over the range of points *measured* (a record 8 times
   as long, not only a longer zero-fill), and on both sides of the crossover of any default that is the
   larger or smaller of two terms, and for features as wide as the default itself. An iterative fit that stops at its limit says so.

When you are the **final check** after the last fix round, review only the fix diff you are given: the
neighbour attack on each fix (`docs/development/reviewer-common.md`) and item 6 come first.

If you find a High in categories the Tier 1 pass does not cover well (SCI, CONC, DESTROY), say that
the change should be re-tiered to Tier 2.
