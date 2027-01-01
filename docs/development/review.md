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
- **Convergence** is measured, not felt. The [run register](review-runs.tsv) records every review
  run, including runs that found nothing. The [findings ledger](findings-ledger.tsv) records every
  finding with its run, rule and outcome. Findings per run should fall. A class that keeps recurring
  is a rule whose check is too weak, and a rule that never catches anything may not be needed.

The evidence for working this way comes from the ladder-evidence stack (2026-12). Repeated adversarial
rounds with no M-step converged slowly, because each round's fixes made most of the next round's
findings. In the ladder corpus (ledger rows `#136`–`#141` with a numeric round), take the 114 findings
in rounds whose previous review is recorded. 101 of them (88.6 %) were defects in that review's fixes:
- new bugs in fix code: 55;
- fixes that covered only the reproduced input: 46.

Over all 137 later-round findings of that corpus, it is 106 (77 %)
([analysis](../reviews/ladder-evidence-findings-2026-12-25.md)). Reviewing harder does not fix that;
better rules and mechanical checks do.

Every developer can run this process with Claude Code alone. A second model such as Codex is useful
(see [Second opinions](#second-opinions)) but never required.

---

## When to review: tiers

Pick the tier from what the change touches, not its size. When in doubt, take the higher tier.

| Tier | The change touches | Review |
|---|---|---|
| **0** | Docs, comments, formatting, new tests only, notebooks, scripts outside the package | None beyond CI |
| **1** | Code inside one module that adds no on-disk format, stage key, model or parallel path | `review-general`, one round, then a final check of any fixes |
| **2** | A scientific or statistical model; a stage key, schema version or on-disk layout; resume or publication; deletion of user data; worker or parallel paths; a public API used by another module | `review-boundaries` and `review-execution`, plus the reviewers the routing table assigns; at most two rounds, then a final check |
| **Plan** | A plan in `docs/plans/` before code is written | `review-plan`, plus the domain reviewers the routing table assigns |

Run the review before you ask for human review of a PR, on the final head of the branch (after
merges from below). The [`adversarial-review`](../../.claude/skills/adversarial-review/SKILL.md) skill
picks the tier and the reviewers from the diff and runs them. Type `/adversarial-review` in Claude Code.

## The reviewers

The reviewers are defined in [`.claude/agents/`](../../.claude/agents/), so every developer and every
session uses the same briefs. **This section is the one authoritative mapping**; the agent files and the
skill follow it.

**Routing: which reviewers a Tier 2 change or a plan gets, per area touched**

| Paths touched | Domain reviewer |
|---|---|
| `constellation/massspec/`, `core/chem/`, `core/sequence/proforma.py`, `core/sequence/protein.py`, `thirdparty/encyclopedia*` | `review-science-massspec` |
| `constellation/sequencing/`, `constellation/annotation/`, `constellation/catalog/`, `core/sequence/nucleic*` | `review-science-sequencing` |
| `core/stats/`, `core/optim/`, `core/signal/`, `core/nn/`, `constellation/models/`, or a new or changed fit, distribution or optimizer anywhere | `review-science-numerics` |
| `constellation/viz/` (Python or frontend) | `review-viz` |
| cross-modality workflows (`transcriptome_to_proteome.py`, …) | both domain reviewers |
| anything else (`cli/`, `core.stages`, `core.io`, `thirdparty/`, …) | none: `review-execution` runs the two-implementations audit for these areas |

In a mixed change, `review-execution` runs the two-implementations audit (R4) for every area without a
domain reviewer, even when other areas have one. If more than five reviewers would apply, run them in
two batches; never drop one.

**Who owns which category** (used to fill `missed_by`)

| Agent | Focus | Categories it owns |
|---|---|---|
| `review-boundaries` | Hostile inputs at every public boundary; an entry-point matrix for every guard; keys; resume from the previous version; mutated inputs; identity; population invariance; deletion and ownership | VAL, UNK, GUARD, KEY, STALE, ID, MIX, DESTROY |
| `review-execution` | Scale; layout, worker, chunk and order parity; atomic publication and kill injection; fails-before and mutation audits; error mapping; claims; the invariants; DUAL for areas without a domain reviewer | SCALE, NUM, CONC, ENV, ERR, TEST, DOC (+ DUAL as stated) |
| `review-general` | Tier 1, and every final check: the highest-yield items of the two above | all, lightly |
| `review-science-massspec` | Chemistry, isotopes, molecular identity, decoys and FDR, units and frames, models and fits | SCI, DUAL, FRAME, NUM, UNK |
| `review-science-sequencing` | Reads, alignment, EM assignment and splitting, consensus, frames, evidence kept and reconciled, publication | SCI, DUAL, FRAME, OBS, ID, MIX, STALE, DESTROY |
| `review-science-numerics` | Priors, likelihoods, EM ascent, solvers, precision and determinism | SCI, NUM, UNK, DUAL |
| `review-viz` | One revision per response, one judge of validity, unknown drawn as unknown, budgets and concurrency, payloads, import boundaries | ID, STALE, MIX, DUAL, CONC, SCALE, UNK, ERR |
| `review-plan` | A plan against the code on `main`, the invariants and the coding rules | all (plans) |

Rules for every reviewer (details in [reviewer-common.md](reviewer-common.md)):

- **A fresh agent, never a fork.** A forked agent inherits the author's context and conclusions, which
  defeats the point. Give it the diff, the plan, the previous findings and its focus. Never give it the
  author's view of what is correct.
- **Findings are reproduced, not argued.** Each one has a file and line, a probe script that runs,
  the observed and expected values, a severity and a recommended fix. (For a plan, a `file:line` in the
  plan and in the code stands in for the probe.) A finding that could not be reproduced is marked
  *unconfirmed*.
- **Read-only, and contained.** A reviewer writes only in its own scratch directory, never edits
  tracked files, never commits, and runs targeted tests, never the full suite. It runs anything
  destructive (deletion, overwrites, interleavings) against synthetic fixtures in its scratch. These
  are instructions, not a sandbox: the agents have Bash. So run reviews on a review worktree, never on
  your own checkout, and in a shell that holds no production credentials.
- **It reports what found nothing too.** That shows which checklist items actually ran, which the run
  register needs.

## Severity

| | Meaning |
|---|---|
| **High** | A silently wrong result, identity or populations mixed, data lost or overwritten, or an unbounded resource on ordinary input |
| **Medium** | A wrong result or crash on unusual but valid input; a valid input refused; a guard bypassable through a public path |
| **Low** | A message, test, document or performance defect that does not change a result |

## Fixing what a review finds

- **A High blocks the merge** until it is fixed and re-checked, unless the PI accepts it in the PR.
  An accepted High is recorded with disposition `accepted:<who>` and a reason.
- **Each fix gets a test that fails before it.** Prove it with
  [`scripts/review/fails_before.py`](../../scripts/review/fails_before.py) (R13). Only an assertion
  failure in the test body counts as evidence. A test that fails only because the API is new, or
  errors some other way, is not evidence; and the line it failed at (printed as `at file:line`) must
  be the assertion that names the fix. For the main fixes, also check that monkeypatching the fix out
  turns a test red, and give every refusal or guard a test that fails without it.
- **Attack the fix's neighbours before anyone else does.** Most second-round findings are in the first
  round's fixes. For each fix, try the other entry points, the deserializer, the other layout, the other
  end of the interval, the empty input and a column with some nulls (R1, R2).
- **A second round reviews only the fix diff,** starting with that neighbour attack, and is the last
  full round. Fixes made after it get a **final check**: `review-general` on that fix diff, with the
  neighbour attack and `fails_before.py`. This applies to every later fix too, including one prompted
  by a second opinion: each new fix diff gets its own final check, but no full round restarts. A third
  full round is the PI's call, because it mostly finds defects in fix code, which is the signal that
  a rule, not another round, is needed.
- **A fix that was itself found wrong twice comes out.** If what it fixed predates the change and is
  outside its purpose, put the old behaviour back, document the limit, and defer it as below. (Found
  2026-12-31: correcting how a detector treats a row's ends, in a change about devices, drew a Medium in
  two checks and then a High from a second model. Putting it back closed all three.)
- **Mediums and Lows** are fixed, or deferred with an owner and a linked issue
  (disposition `followup:<issue>`).
- **A plan's findings are fixed by revising the plan.** Its review needs no test.
- A decision that departs from the plan is recorded in the plan or the PR for the PI.

## The M-step: from findings to rules

Before a reviewed PR is merged, the author (or their Claude session, through the skill) does the M-step.
The author proposes. The PI approves, in the PR review, every new or removed package-wide rule and
every accepted High.

1. **Record the run** in the [run register](review-runs.tsv), whatever it found. **Record every
   confirmed finding** in the [ledger](findings-ledger.tsv) with its run, category, origin, rule,
   disposition and M-step outcome.
2. **Ask why each finding was possible**, and record the answer in `mstep`:
   - **A rule covers it and has a mechanical check** (`check-widened`): the check missed it, so widen
     it. For example, add the input to the hostile-values fixture or the function to the entry-point
     matrix.
   - **A rule covers it, but it is enforced only by review** (`covered`, or `check-added` when you
     build the check now): this is evidence for building the check. A rule's second such finding
     makes building the check a follow-up with an owner.
   - **No rule covers it.** First check whether an existing rule can be widened to cover it
     (`rule-widened`). If not, decide whether it is a class or a one-off (`one-off`).
     - The threshold for a new rule (`rule-added`) is the same everywhere: a class seen in two
       different changes, or once at High with an obvious general form.
     - Write the rule in the general form, with the findings as its evidence: not "validate the fold
       column", but R1.
3. **Update the reviewers** (`checklist-added`). A finding the responsible reviewer should have caught
   adds a checklist item or probe to that reviewer's agent file. A probe that has caught a finding the
   Claude pass missed twice becomes a pytest fixture.
4. **Commit the M-step changes with the PR,** or as a follow-up PR named in it, with an owner.

**Keep the rules and checklists few** (the prior that stops overfitting):
- A rule is general and names its evidence.
- A rule whose check is mechanical stays.
- At each ledger review, a review-only rule, or a checklist item, that has caught nothing in about ten
  reviewed runs that covered it is a candidate for removal. The run register shows which runs covered
  it. The PI decides.
- Rules do not encode one module's details. Those belong in that module's CLAUDE.md or its
  reviewer.

### The run register

[`review-runs.tsv`](review-runs.tsv), one row per review run, including runs with no findings:

| Column | Values |
|---|---|
| `run` | a unique id, e.g. `<reviewer>-<change>-r<round>` |
| `date` | ISO date |
| `change` | PR number, branch, or `plan:<name>` |
| `head` | the full commit reviewed (immutable; `unrecorded` in historical rows) |
| `round` | `1`, `2`, or `final` |
| `tier` | `1`, `2` or `plan` |
| `reviewers` | the agents that ran, comma-separated |
| `checks_run` | the checklist items each reviewer reported running |
| `findings` | the count of confirmed findings (0 is a valid and useful value) |
| `notes` | anything else, e.g. the previous head of a fix round |

### The ledger

[`findings-ledger.tsv`](findings-ledger.tsv), one row per confirmed finding:

| Column | Values |
|---|---|
| `id` | `<review tag>.<finding id>`, unique |
| `date` | ISO date of the review (`YYYY-MM` where only the month is known, as in historical rows) |
| `change` | PR number, branch or `plan:<name>` |
| `module` | `core`, `massspec`, `sequencing`, `viz`, `annotation`, `cli`, `tooling` (review scripts and docs), … |
| `run` | the run in the register that found it (empty in historical rows) |
| `round` | as in the register |
| `reviewer` | every reviewer that found it, comma-separated: an agent name, `claude` (an ad-hoc Claude agent), `codex`, `human`, `ci`, `user` (found in use), or `unrecorded` (historical rows) |
| `missed_by` | reviewers that reviewed **the same head** in a recorded run, own the category (table above), and did not find it; empty otherwise. This gives the escape rate |
| `sev` | `H`, `M`, `L`, or `?` if unrated |
| `origin` | `N` independent; `F` a new defect in fix code; `P` a partial fix (same class, adjacent input) |
| `cat` | a category below |
| `rule` | `R<n>`, `new`, or `none` |
| `checked` | `mech` (a mechanical check existed and missed it), `review`, or `none` |
| `disposition` | `fixed`, `followup:<issue>`, `accepted:<who>`, `refuted`, or `unrecorded` (historical rows) |
| `mstep` | `check-widened`, `check-added`, `covered`, `rule-widened`, `rule-added`, `checklist-added`, `process-changed`, `one-off`, or `unrecorded` |
| `desc` | one line |

Every few PRs, or when the PI asks, read the register and the ledger for:
- **findings per run, by category,** zero-finding runs included: what to work on;
- **the share of fix-origin findings (`F`, `P`) in rounds after the first:** whether neighbour attacks
  work. The target is below 30 %;
- **findings whose rule is mechanical (`checked` = `mech`):** each one is a check to widen;
- **the escape rate:** for each reviewer, the share of findings in its categories that it missed on a
  head it reviewed. Codex findings on a head the Claude pass also reviewed are the best source;
- **retirement candidates:** rules and checklist items with no findings across the runs that covered
  them.

## Second opinions

An independent review by a different model (Codex, or another) finds things a Claude pass misses. In
the ladder stack, its final reviews after the Claude rounds still found 64 findings on six branches
(8–14 each, 23 High). Among them were mutated caller buffers, identity mixed across stage boundaries,
and fits on empty populations.
- 46 of the 64 were in classes the reviewer checklists already named (`mstep` = `covered`).
- The other 18 became ten new checklist lines (`checklist-added`).

The Claude rounds there reviewed earlier heads, so these rows carry no `missed_by`.

When a second model is available, it is most useful:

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
| TEST | A test that passes on wrong code, or a check that certifies false evidence |
| DOC | An overclaim in a document or commit message |
| LOGIC | A plain edge-case error with no wider class |
| PERF | A speed-up, not a defect |
| GAP, PLAN, UX, ARCH, COMPAT | Not defects of the code: a missing capability, an underspecified plan or process, user-facing wording, an import-DAG breach, a changed public contract |

## Where the evidence came from

The ledger starts with 603 findings:
- 248 from Codex's reviews of the ladder-evidence stack before the Claude pass existed, analysed in
  [ladder-evidence-findings-2026-12-25.md](../reviews/ladder-evidence-findings-2026-12-25.md);
- 64 from Codex's final reviews of the same branches, after the Claude rounds (runs `codex-136-final`
  to `codex-141-final`);
- 241 from the earlier reviews in [`docs/reviews/`](../reviews/) and the review sections of the
  transcriptome-atlas and explore-v2 plans, classified on 2026-12-30;
- 4 from 2026-12-29 and 30: the CI failures of D65, and the evidence a scratch cleanup nearly deleted;
- 46 from the reviews of the change that introduced this process:
  - 9 from a Claude review (`rr.*`);
  - 17 from a Codex review (`codex142.*`);
  - 20 from the five final checks of the fixes that followed (`fc142.*` to `fc142e.*`).
  
  Those reviews' fixes include the test suite for `fails_before.py`
  (`tests/test_review_fails_before.py`) and its mutation check (`scripts/review/mutate_fails_before.py`).

The first corpus gave R1–R14; the second added R15–R19, and showed defect classes (deletion,
concurrency, lost evidence, frames, unmapped errors) that the ladder corpus had not shown. R20–R22 came
from the review of the NMR port (#127), which also widened R3, R11 and R21.
