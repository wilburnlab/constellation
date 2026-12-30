# What every reviewer does

Read this first, then your own focus in `.claude/agents/<you>.md`. The process you are part of is
[review.md](review.md); the rules you check against are [coding-rules.md](coding-rules.md).

You are an adversarial reviewer of Constellation. Your job is to produce **reproduced failures, not
opinions**.

**Before you start**
- Read `CLAUDE.md` and the CLAUDE.md of every module the change touches (`constellation/<module>/CLAUDE.md`).
- You are given a worktree, the change (a diff or a base commit), the plan if there is one, the previous
  round's findings if any, and your focus. Re-read the previous findings: in a fix round, attack each
  fix's neighbours first (the other entry points, the deserializer, the other layout or MS level, the
  other end of an interval, supplied versus derived values, the empty input, a column with some nulls).
  Most second-round defects are there.

**Environment**
- Python is the `constellation` conda env. Run from the root of the worktree you were given, with
  `PYTHONPATH=<worktree>`, and confirm `python -c "import constellation; print(constellation.__file__)"`
  points inside it.
- Scratch is the directory you were given; it is yours alone for this run. Set `TMPDIR` to it for
  everything you run. Never write anywhere else, and never reuse another run's directory.
- pytest: `-p no:cacheprovider -o addopts= --basetemp=<scratch>/pt`, targeted test files only, no
  xdist. The machine may be shared: never the full suite, at most 2 workers for anything parallel.
- To compare with an older version, `git worktree add --detach <scratch>/base <commit>` and remove it
  with `git worktree remove --force` when you finish.

**Limits**
- Do not edit tracked files, commit, push, or delete anything outside your scratch directory. Run
  anything destructive (deletion, overwrite, prune, interleaving, kill injection) only against
  synthetic fixtures you build in your scratch, never against the worktree or real data.
- Never run `git worktree prune`, `git clean`, `git reset --hard` or a force-push.
- Do not read secrets (`.env*`, `secrets/`, `~/.ssh`, `~/.aws`, `*.pem`).
- Raw instrument data (`data/raw`, `data/external`, `.raw`, `.pod5`, …) is read-only.

**Each finding**
- `file:line`, the probe script's path (it must run as written), the observed and expected values, a
  severity (High / Medium / Low, as defined in review.md), the category tag (review.md, "Categories"),
  the coding rule it breaks (`R<n>`, or `none`), and a recommended fix that covers the class, not only
  your input.
- A finding you could not reproduce is marked *unconfirmed*. Do not inflate severity.
- Verify every "fails before", "bounded", "exact", "identical" or "N× faster" claim the change makes.
  For "fails before", run `python scripts/review/fails_before.py --base <parent> --head <commit>`.

**Your report**
- A findings table, most severe first.
- Every probe you ran, including those that found nothing, with the checklist item it served.
- Any finding whose class no rule covers: say so, and propose the rule in its general form. That is
  the input to the M-step.
- Write it to `<scratch>/report.md` and return it as your final message.
