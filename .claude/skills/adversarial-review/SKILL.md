---
name: adversarial-review
description: Run Constellation's adversarial review of a change or plan, then the M-step that turns its findings into better rules (docs/development/review.md). Picks the tier and the reviewer agents from the diff, runs them as fresh parallel agents on a worktree of the committed head, verifies and triages their findings, and records them in the findings ledger with rule updates. Use before asking for human review of a PR, for a fix round, or for a plan. Arguments (optional, any order) - a base ref (default the merge base with origin/main), "tier=0|1|2", "plan=docs/plans/<file>.md", "round=2" with "previous=<report path>", "mstep" to run only the M-step on findings already fixed.
---

# Adversarial review

The process, tiers, reviewers, severity, fix rules and the M-step are defined in
`docs/development/review.md`, and the rules in `docs/development/coding-rules.md`. Read both before
you start. This skill is the procedure.

## 1. Fix the target

- The change is `BASE..HEAD`, where `HEAD` is a **committed** head. Reviewers never see uncommitted
  work; commit first, or say what is left out.
- `BASE` is the argument, or `git merge-base HEAD origin/main`.
- For a plan, the target is the plan file at `HEAD`, plus the code on `origin/main` it builds on.
- Run `git diff --stat BASE..HEAD` and list the modules touched.

## 2. Choose the tier and the reviewers

Take the tier from the argument, or from what the diff touches (review.md, "When to review: tiers").
When in doubt, take the higher one. Tell the user the tier and why, in one line, and proceed.

- **Tier 0:** stop here. Say why no review is needed.
- **Tier 1:** `review-general`.
- **Tier 2:** `review-boundaries`, `review-execution`, and one science or domain reviewer per area
  touched:

  | Paths touched | Reviewer |
  |---|---|
  | `constellation/massspec/`, `core/chem/`, `core/sequence/proforma.py`, `core/sequence/protein.py`, `thirdparty/encyclopedia*`, `data/unimod.json`-style chemistry data | `review-science-massspec` |
  | `constellation/sequencing/`, `constellation/annotation/`, `constellation/catalog/`, `core/sequence/nucleic*` | `review-science-sequencing` |
  | `core/stats/`, `core/optim/`, `core/signal/`, `core/nn/`, `constellation/models/`, or any new fit, distribution or optimizer | `review-science-numerics` |
  | `constellation/viz/` (Python or frontend) | `review-viz` |
  | `transcriptome_to_proteome.py` and other cross-modality workflows | both domain reviewers |

  | anything else (`cli/`, `core.stages`, `core.io`, `thirdparty/`, …) | none: `review-execution` then does the two-implementations audit |

  At most five reviewers. If more would apply, merge the smallest areas into `review-general`'s focus
  and say so.
- **Plan:** `review-plan` plus the domain reviewer(s) by the same table.

## 3. Prepare

- Make one scratch directory per review outside the repo, on disk, not tmpfs:
  `${TMPDIR:-/var/tmp}/review-<branch, with / as ->-<date>/`. Inside it, make a worktree of the head with
  `git worktree add --detach <scratch>/wt HEAD`, and a subdirectory per reviewer.
- Collect, as file paths, what the reviewers get:
  - the base and head commits;
  - the plan (`docs/plans/...`) if the change has one;
  - in a fix round, the previous round's verified findings and the fix diff `PREV_HEAD..HEAD`.

## 4. Run the reviewers

Launch them **in parallel, in one message**, with the Agent tool. Set `subagent_type` to the reviewer
name. **Never use `fork`**: a fork inherits your context and conclusions, which defeats the review.
Each prompt holds facts only:

```
Review this Constellation change. Your focus and checklist are in your agent definition; read
docs/development/reviewer-common.md first.
Worktree: <scratch>/wt   (PYTHONPATH=<scratch>/wt)
Change: <BASE>..<HEAD>   (git -C <scratch>/wt diff <BASE>..<HEAD>)
Plan: <path or "none">
Round: <1 | 2>. Previous findings: <path or "none">. Fix diff: <PREV_HEAD>..<HEAD or "n/a">
Scratch: <scratch>/<reviewer name>   (write probes and report.md here)
```

Do **not** add your opinion of the change, what you think is correct, or what you already checked.
While they run, do not start the same checks yourself.

## 5. Verify and triage

When the reports arrive:

1. **Re-run each finding's probe** from its report. If it does not reproduce, mark it *refuted*,
   unless the probe needs an environment you lack; then mark it *unconfirmed* and say why.
2. **Deduplicate** across reviewers. Keep the strongest reproduction, and record every reviewer that
   found it.
3. **Check severity** against review.md. Do not lower a severity without a reason you can state.
4. Show the user a table, most severe first: id, severity, category, rule, one line, file:line and the
   reviewer. Give the counts per severity, and every finding a reviewer proposed as a new rule.

Then fix, following review.md ("Fixing what a review finds"):
- each fix gets a test that fails before it, proven with `scripts/review/fails_before.py`;
- attack each fix's neighbours before the next round.

A Tier 2 change gets **one** fix round (round 2), which reviews only the fix diff, with the same
reviewers. Fixes made after it get a **final check**: `review-general` on that last fix diff (round
`final` in the ledger). Further full rounds are the PI's call.

## 6. The M-step (do not skip)

Before the PR is merged:

1. **Ledger.** Append every verified finding to `docs/development/findings-ledger.tsv`, using the
   columns in review.md ("The ledger"). Put every reviewer that found it in `reviewer`. In `missed_by`,
   put the reviewers of the same head whose focus covers its category but who did not find it. Fill
   `checked` honestly: `mech` only if a mechanical check existed for that rule and missed the
   finding.
2. **Rules.** For each finding, decide which case in review.md ("The M-step") it is:
   - a mechanical check to widen;
   - a review-only rule that now has the evidence for a check;
   - a new rule;
   - a one-off.
   Make the change: widen the fixture or lint, add the rule in its general form with its evidence, or
   write a follow-up task naming the check to build. Keep rules general and few.
3. **Reviewers.** If a finding was missed by the reviewer whose focus covers it, or was found only by a
   second model or a human, add the probe or checklist item to that reviewer's agent file in
   `.claude/agents/`.
4. **Report** it in the PR body under a "Review" heading:
   - the tier, the reviewers and the rounds;
   - findings by severity and category;
   - which were fixed, and which are recorded as follow-ups;
   - the M-step changes, as files and rules touched.

With the `mstep` argument, do only this step, on the findings of the last review.

## 7. Second opinion (optional)

If the developer has a second model available (for example `codex exec`), offer it for a plan, or once
as the last step before merging a Tier 2 PR (review.md, "Second opinions"). Never use it in a fix
round. Its findings go through steps 5 and 6 like any other, tagged with its name.

## 8. Clean up

Remove the review worktree with `git worktree remove --force <scratch>/wt`. Never run
`git worktree prune`: it can drop other people's worktrees. Keep `<scratch>` until the PR is merged,
because the ledger and PR cite its reports. Then delete it, or archive the reports the docs cite.
Evidence a committed doc cites must not live only in scratch.
