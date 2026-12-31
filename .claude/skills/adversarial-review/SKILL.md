---
name: adversarial-review
description: Run Constellation's adversarial review of a change or plan, then the M-step that turns its findings into better rules (docs/development/review.md). Picks the tier and the reviewer agents from the diff, runs them as fresh parallel agents on a snapshot of the committed head, verifies and triages their findings, and records the run and its findings with rule updates. Use before asking for human review of a PR, for a fix round, for the final check of a fix diff, or for a plan. Arguments (optional, any order) - a base ref (default the merge base with origin/main), "tier=0|1|2", "plan=docs/plans/<file>.md", "round=2" or "round=final" (the previous run is read from docs/development/review-runs.tsv), "mstep" to run only the M-step on findings already fixed.
---

# Adversarial review

The process, tiers, reviewer routing, severity, fix rules and the M-step are defined in
`docs/development/review.md`, and the rules in `docs/development/coding-rules.md`. Read both before
you start. This skill is the procedure; where they differ, review.md wins. Fix the skill in the same
PR.

## 1. Fix the target

- **Code.** The change is `BASE..HEAD`.
  - `HEAD` is a **committed** head, recorded as its full commit id. Reviewers never see uncommitted
    work, so commit first, or say what is left out.
  - `BASE` is the argument, or `git merge-base HEAD origin/main`. Check that it is an ancestor of
    `HEAD` (`git merge-base --is-ancestor`), and refuse otherwise.
- **Fix round (`round=2`) or final check (`round=final`).**
  - Find the previous run of this change in `docs/development/review-runs.tsv`. Its `head` is
    `PREV_HEAD`, and its reviewers and findings are the input.
  - The diff under review is `PREV_HEAD..HEAD`. The base for fails-before evidence is `PREV_HEAD` for
    the fixes, and `BASE` for the change as a whole.
- **Plan (`plan=...`).** The target is the plan file at `HEAD`, read against the code on `origin/main`.
- Run `git diff --stat` on the target, and list the areas touched.

## 2. Choose the tier and the reviewers

Take the tier from the argument, or from what the change touches (review.md, "When to review"). When
in doubt, take the higher one. Tell the user the tier and why, in one line, and proceed.

- **Tier 0:** stop, and say why no review is needed.
- **Tier 1, and every final check:** `review-general`.
- **Tier 2:** `review-boundaries`, `review-execution`, and the domain reviewers that review.md's
  routing table assigns to each area touched. Tell `review-execution` which areas have no domain
  reviewer: it audits two implementations (R4) there. If more than five reviewers apply, run them in
  two batches; never drop one.
- **Plan:** `review-plan`, plus the domain reviewers the routing table assigns to the areas the plan
  touches.

## 3. Prepare

- **Scratch.** Make a new scratch directory for this run, outside the repo, on disk (not tmpfs), named
  so that it can never collide: `${TMPDIR:-/var/tmp}/review-<change>-<short head>-<round>-<timestamp>/`,
  with `/` in names replaced by `-`. Never reuse or overwrite an earlier run's directory or reports.
- **Snapshot.** Make the snapshot the reviewers will read: `git worktree add --detach <scratch>/wt HEAD`.
  For a plan, also add `git worktree add --detach <scratch>/main origin/main`. Remember both for step 8.
- **Reviewer scratch.** Make a subdirectory per reviewer, `<scratch>/<reviewer>/`.
- **Inputs.** Collect, as file paths:
  - the base and head commits;
  - the plan (`docs/plans/...`) if the change has one;
  - in a fix round or final check, `PREV_HEAD` and the previous run's verified findings.
- **Credentials.** Run the review from a shell that holds no production credentials. The agents'
  limits are instructions, not a sandbox.

## 4. Run the reviewers

Launch them **in parallel, in one message**, with the Agent tool. Set `subagent_type` to the reviewer
name. **Never use `fork`**: a fork inherits your context and conclusions, which defeats the review.
Each prompt holds facts only:

```
Review this Constellation <change | plan>. Your focus and checklist are in your agent definition;
read docs/development/reviewer-common.md first.
Snapshot: <scratch>/wt   (PYTHONPATH=<scratch>/wt)   [plan: code on main at <scratch>/main]
Change: <BASE>..<HEAD>   [round 2 / final: fix diff <PREV_HEAD>..<HEAD>]
Plan: <path or "none">
Round: <1 | 2 | final>. Previous findings: <path or "none">
Areas without a domain reviewer (review-execution only): <list or "none">
Scratch: <scratch>/<reviewer name>   (yours alone; write probes and report.md here)
```

Do **not** add your opinion of the change, what you think is correct, or what you already checked.
While they run, do not start the same checks yourself.

## 5. Verify and triage

When the reports arrive:

1. **Read each probe before you run it.** It must write only under that reviewer's scratch, and must
   not touch your checkout or real data. Then re-run it in the snapshot with `TMPDIR` set to that
   reviewer's scratch.
   - If it does not reproduce, mark the finding *refuted*.
   - If it needs an environment you lack, mark it *unconfirmed* and say why.
   - For a plan finding, check its `file:line` references instead.
2. **Deduplicate** across reviewers. Keep the strongest reproduction, and record every reviewer that
   found it.
3. **Check severity** against review.md. Do not lower a severity without a reason you can state.
4. **Show the user a table, most severe first:** id, severity, category, rule, one line, file:line and
   reviewer. Add the counts per severity, and any finding a reviewer proposed as a new rule.

Then fix, following review.md ("Fixing what a review finds"):
- **Highs block the merge** unless the PI accepts them in the PR.
- **Each code fix gets a test** proven with
  `python scripts/review/fails_before.py --base <PREV_HEAD or BASE> --head <new HEAD>`. Only
  `fails-before` is evidence.
- **Attack each fix's neighbours** before the next round.
- **A plan is fixed by revising it.**

**Rounds:**
- A Tier 2 change gets **one** fix round (`round=2`), which reviews only the fix diff, with the same
  reviewers.
- Every fix after the last round gets a **final check** (`round=final`, `review-general`, on that fix
  diff). This includes a fix prompted by a second opinion. Each new fix diff gets its own final check;
  no full round restarts.
- Further full rounds are the PI's call.

## 6. The M-step (do not skip)

Before the PR is merged:

1. **Run register.** Add this run to `docs/development/review-runs.tsv` (columns in review.md), even
   if it found nothing:
   - the full head;
   - the round;
   - the reviewers;
   - the checklist items each reported running;
   - the number of confirmed findings.
2. **Ledger.** Append every verified finding to `docs/development/findings-ledger.tsv`:
   - with its `run`;
   - with every reviewer that found it in `reviewer`;
   - in `missed_by`, the reviewers of this run, on this same head, that own its category (review.md's
     ownership table) and did not find it;
   - with `checked` filled honestly: `mech` only if a mechanical check existed for that rule and
     missed the finding;
   - with `disposition` set to `fixed`, `followup:<issue>` (with an owner) or `accepted:<who>`.
3. **Rules.** For each finding, decide its `mstep` case from review.md ("The M-step"), and make the
   change:
   - widen or add the check;
   - widen an existing rule;
   - add a rule in its general form, only at the shared threshold and only after checking that no
     existing rule can be widened;
   - or record it as a one-off.

   New or removed rules need the PI's approval in the PR.
4. **Reviewers.** If the reviewer who owns a finding's category missed it, or only a second model or
   a human found it, add the probe or checklist item to that reviewer's agent file
   (`checklist-added`).
5. **Report it in the PR body** under a "Review" heading:
   - the tier, runs and reviewers;
   - findings by severity and category;
   - their dispositions;
   - the M-step changes, as files and rules touched.

With the `mstep` argument, do only this step, on the findings of the last run.

## 7. Second opinion (optional)

If the developer has a second model available (for example `codex exec`), offer it for a plan, or once
as the last step before merging a Tier 2 PR (review.md, "Second opinions"). Never use it in a fix
round. Its findings go through steps 5 and 6 like any other, and its run goes into the register. Any
fix it prompts gets a final check.

## 8. Clean up

- Remove the snapshots you made with `git worktree remove --force <scratch>/wt` (and `<scratch>/main`).
  Never run `git worktree prune`: it can drop other people's worktrees.
- Keep `<scratch>` until the PR is merged, because the register and the PR cite its reports.
- Then copy into the repo, or into an archive, any report or probe a committed document cites
  (coding rule R14), and only after that delete the scratch.
