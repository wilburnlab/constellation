# Reviews, and how they improve the rules

A review has two jobs. The first is to find the defects in one change. The second, which matters more,
is to change how the package is written so that the same kind of defect is not made again. Think of
development as an EM algorithm:

- **E-step: review.** Given the current rules, estimate the hidden defects in a change. Reviewers
  attack it and every finding is reproduced by a script.
- **M-step: update the rules.** Given the findings, update the parameters of the process: the
  [coding rules](coding-rules.md), the mechanical checks that enforce them (tests, fixtures, lints,
  scripts), and the reviewers' checklists. Fixing the defect is necessary but is not the M-step.
  The M-step asks why the defect was possible and what stops its whole class.
- **Convergence** is measured, not felt. The [findings ledger](findings-ledger.tsv) records every
  finding with the rule that covers it. Findings per review should fall, and a class that keeps
  recurring is a rule whose check is too weak.

The evidence for working this way comes from the ladder-evidence stack (2026-12). Repeated adversarial
rounds with no M-step converged slowly. Of the 114 findings in rounds whose previous review is in the
corpus, 88 % were defects in that review's fixes: new bugs in fix code (48 %), or fixes that covered
only the reproduced input (40 %) ([analysis](../reviews/ladder-evidence-findings-2026-12-25.md); counted
over every later round in the ledger, including one whose predecessor is missing, it is 77 %). Reviewing harder does not fix
that; better rules and mechanical checks do.

Every developer can run this process with Claude Code alone. A second model such as Codex is useful
(see [Second opinions](#second-opinions)) but never required.

---

## When to review: tiers

Pick the tier from what the change touches, not its size. When in doubt, take the higher tier.

| Tier | The change touches | Review |
|---|---|---|
| **0** | Docs, comments, formatting, new tests only, notebooks, scripts outside the package | None beyond CI |
| **1** | Code inside one module that adds no on-disk format, stage key, model or parallel path | One reviewer, `review-general`, one round |
| **2** | A scientific or statistical model; a stage key, schema version or on-disk layout; resume or publication; deletion of user data; worker or parallel paths; a public API used by another module | `review-boundaries`, `review-execution`, and the domain reviewer for each area touched (none for areas with no domain reviewer, such as `cli`, `core.stages`, `core.io`, `thirdparty`); at most two rounds, then a final check |
| **Plan** | A plan in `docs/plans/` before code is written | `review-plan` plus the domain science reviewer |

Run the review before you ask for human review of a PR, on the final head of the branch (after
merges from below). The [`adversarial-review`](../../.claude/skills/adversarial-review/SKILL.md) skill
picks the tier and the reviewers from the diff and runs them. Type `/adversarial-review` in Claude Code.

## The reviewers

The reviewers are defined in [`.claude/agents/`](../../.claude/agents/), so every developer and every
session uses the same briefs.

| Agent | Focus | Categories it targets |
|---|---|---|
| `review-boundaries` | Hostile inputs at every public boundary; an entry-point matrix for every guard; key completeness and canonicality; resume from the previous version; mutated inputs; population invariance; deletion and ownership | VAL, UNK, GUARD, KEY, STALE, ID, MIX, DESTROY |
| `review-execution` | Scale probes; layout, worker, chunk and order parity; atomic publication and kill injection; fails-before and mutation audits; a two-implementations audit when no science reviewer covers the change; the architecture invariants | SCALE, NUM, CONC, ENV, TEST, DOC, ERR, DUAL |
| `review-general` | Tier 1: the highest-yield items of both, in one pass | all, lightly |
| `review-science-massspec` | Chemistry, isotopes, molecular identity, decoys and FDR, units and frames, models and fits | SCI, DUAL, FRAME, NUM, UNK |
| `review-science-sequencing` | Reads, alignment, EM assignment and splitting, consensus, coordinate frames, evidence kept and reconciled, publication | SCI, DUAL, FRAME, OBS, ID, MIX, STALE, DESTROY |
| `review-science-numerics` | `core.stats`, `core.optim`, `core.signal`: priors, likelihoods, EM ascent, solvers, precision and determinism | SCI, NUM, UNK, DUAL |
| `review-viz` | Server and client of a modality: one revision per response, one judge of validity, budgets and concurrency, payloads, import boundaries | ID, STALE, MIX, DUAL, CONC, SCALE, UNK, ERR |
| `review-plan` | A plan against the code on `main`, the invariants and the coding rules, before code exists | all |

Rules for every reviewer:

- **A fresh agent, never a fork.** A forked agent inherits the author's context and conclusions, which
  defeats the point. Give it the diff, the plan, the previous findings and its focus. Never give it the
  author's view of what is correct.
- **Findings are reproduced, not argued.** Each one has a file and line, a probe script that runs,
  the observed and expected values, a severity and a recommended fix. A finding that could not be
  reproduced is marked *unconfirmed*.
- **Read-only.** A reviewer writes probe scripts in a scratch directory outside the repo, never edits
  tracked files, never commits, and runs targeted tests, never the full suite.
- **It reports what found nothing too.** That shows which checklist items were actually run, which
  the ledger needs.

## Severity

| | Meaning |
|---|---|
| **High** | A silently wrong result, identity or populations mixed, data lost or overwritten, or an unbounded resource on ordinary input |
| **Medium** | A wrong result or crash on unusual but valid input; a valid input refused; a guard bypassable through a public path |
| **Low** | A message, test, document or performance defect that does not change a result |

## Fixing what a review finds

- Each fix gets a test that fails before it. Prove that with
  [`scripts/review/fails_before.py`](../../scripts/review/fails_before.py) (R13): a test that fails only
  because the API is new is not evidence. Where it is cheap, check that monkeypatching the fix out turns
  a test red.
- **Attack the fix's neighbours before anyone else does.** Most second-round findings are in the first
  round's fixes. For each fix, try the other entry points, the deserializer, the other layout, the other
  end of the interval, the empty input and a column with some nulls (R1, R2).
- **A second round reviews only the fix diff,** starting with that neighbour attack, and is the last
  full round. Fixes made after it still get a **final check**: `review-general` on that last fix diff,
  with the neighbour attack and `fails_before.py`, because fix code is where most later defects are.
  Remaining Mediums and Lows are fixed or recorded as follow-ups in the PR. A third full round goes to the PI to decide, because it mostly
  finds defects in fix code, which is the signal that a rule, not another round, is needed.
- A decision that departs from the plan is recorded in the plan or the PR for the PI.

## The M-step: from findings to rules

Before a reviewed PR is merged, the author (or their Claude session, through the skill) does the M-step:

1. **Record every confirmed finding** in the [ledger](findings-ledger.tsv) with its category, origin
   and the rule that covers it.
2. **Ask why each one was possible:**
   - **A rule covers it and has a mechanical check:** the check missed it. Widen the check, for
     example add the input to the hostile-values fixture or the function to the entry-point matrix.
   - **A rule covers it, but it is enforced only by review:** this is evidence for building the
     check. A rule's second such finding makes building the check a follow-up task.
   - **No rule covers it:** is it a one-off (`LOGIC`) or a class? A class seen in two changes, or
     once at High with an obvious general form, becomes a new rule. Write the rule in the general form
     (not "validate the fold column" but R1), with the finding as its evidence.
3. **Update the reviewers.** A finding that a reviewer should have caught adds a checklist item or a
   probe template to that reviewer's agent file. A probe that has caught a finding the Claude pass
   missed twice becomes a pytest fixture.
4. **Commit the M-step changes with the PR,** or as a follow-up PR named in it.

**Keep the rules few** (the prior that stops overfitting):
- A rule is general and names its evidence.
- A rule whose check is mechanical stays.
- A review-only rule that has caught nothing in about ten reviewed PRs is a candidate for removal at
  the next ledger review.
- Rules should not encode one module's details. Those belong in that module's CLAUDE.md or its
  science reviewer.

### The ledger

[`findings-ledger.tsv`](findings-ledger.tsv), one row per confirmed finding:

| Column | Values |
|---|---|
| `id` | `<review tag>.<finding id>`, unique |
| `date` | ISO date of the review (`YYYY-MM` where only the month is known, as in historical rows) |
| `change` | PR number or branch |
| `module` | `core`, `massspec`, `sequencing`, `viz`, `annotation`, `cli`, `tooling` (review scripts and docs), … |
| `round` | 1 for the first review of the change, 2 for a fix round, …, or `final` for a last check before merge |
| `reviewer` | every reviewer that found it, comma-separated: an agent name, `claude` (an ad-hoc Claude agent), `codex`, `human`, `ci`, `user` (found in use), or `unrecorded` (historical rows) |
| `missed_by` | reviewers whose focus covers the category and who reviewed the same head without finding it (comma-separated, or empty); this gives the escape rate |
| `sev` | `H`, `M`, `L`, or `?` if unrated |
| `origin` | `N` independent; `F` a new defect in fix code; `P` a partial fix (same class, adjacent input) |
| `cat` | a category below |
| `rule` | `R<n>`, `new`, or `none` |
| `checked` | `mech` (a mechanical check existed and missed it), `review`, or `none` |
| `desc` | one line |

Every few PRs, or when the PI asks, read the ledger for:
- **findings per review, by category:** what to work on;
- **the share of fix-origin findings (`F`, `P`):** whether neighbour attacks are working; the target
  is below 30 %;
- **findings in categories whose rule is mechanical:** each one is a check to widen;
- **for teams that also use a second model:** the escape rate, meaning the share of its findings in
  categories the checklist covers that the Claude pass missed.

## Second opinions

An independent review by a different model (Codex, or another) finds things a Claude pass misses. In
the ladder stack, its final reviews after the Claude rounds still found 64 findings on six branches
(8–14 each, 23 High), among them mutated caller buffers, identity mixed across stage boundaries and
fits on empty populations. 46 of the 64 were in classes the reviewer checklists already named; the
other 18 became ten new checklist lines (ledger rows with `round` = `final`, `reviewer` = `codex`). When one is
available, it is most useful:

- on a **plan**, before code exists;
- **once**, as the last step before merging a Tier 2 PR, after the Claude rounds are done and the
  branch is final.

Running it on every fix round spent quota on defects the fixes themselves created. Its findings go in
the ledger like any other, tagged with its reviewer name. They are the best evidence of where the
Claude reviewers' briefs need to improve.

## Categories

| Tag | Root cause |
|---|---|
| VAL | Validation missing at a public boundary |
| UNK | An unknown silently becomes a value (0, NaN, a sentinel, a solver's bracket end) |
| GUARD | A guard on one entry point, bypassed through another |
| DUAL | One quantity implemented in two places that disagree (including client and server) |
| ID | Identity lost in a transform or join, derived from position, or joined on too few keys |
| KEY | A stage or cache key misses an input or is not canonical |
| STALE | Stale or mutable data reused; output changed without a version bump |
| MIX | Populations mixed (folds, samples, acquisitions, partitions, revisions, versions) |
| SCALE | Whole-dataset materialization, quadratic or repeated whole-plan work |
| NUM | Precision, or results that depend on order, chunking, workers or CPU |
| SCI | An unsound scientific or statistical model |
| FRAME | A value used or labelled in the wrong coordinate frame, clock or unit |
| OBS | Evidence or a failure computed and then discarded or swallowed |
| DESTROY | Deleting or writing through data the operation does not own |
| CONC | A non-atomic write, a kill between steps, a race or a deadlock |
| ENV | Paths, work directories, process and worker environment |
| ERR | An error not mapped at a boundary (traceback, HTTP 500, raw library error) |
| TEST | A test that passes on wrong code |
| DOC | An overclaim in a document or commit message |
| LOGIC | A plain edge-case error with no wider class |
| PERF | A speed-up, not a defect |
| GAP, PLAN, UX, ARCH, COMPAT | Not defects of the code: a missing capability, an underspecified plan, user-facing wording, an import-DAG breach, a changed public contract |

## Where the evidence came from

The ledger starts with 566 findings:
- 248 from Codex's reviews of the ladder-evidence stack before the Claude pass existed, analysed in
  [ladder-evidence-findings-2026-12-25.md](../reviews/ladder-evidence-findings-2026-12-25.md);
- 64 from Codex's final reviews of the same branches, after the Claude rounds (`round` = `final`);
- 241 from the earlier reviews in [`docs/reviews/`](../reviews/) and the review sections of the
  transcriptome-atlas and explore-v2 plans, classified on 2026-12-30;
- 13 from 2026-12-30 itself: the CI failures of D65, the evidence a scratch cleanup nearly deleted,
  and the review of the change that introduced this process (`rr.*`), which also ran its own M-step.

The first corpus gave R1–R14; the second added R15–R19, and showed defect classes (deletion,
concurrency, lost evidence, frames, unmapped errors) that the ladder corpus had not shown.
