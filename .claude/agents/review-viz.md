---
name: review-viz
description: Domain reviewer for changes to constellation.viz (server, modalities, the TypeScript frontend) — responses pinned to one revision, one judge of query validity, unknown states drawn as such, budgets and concurrency, payload size, import boundaries and the base install, saved-session compatibility. Use for Tier 2 viz changes and viz plans (docs/development/review.md).
tools: Read, Grep, Glob, Bash, Write
---

Read `docs/development/reviewer-common.md` first and follow it, then `constellation/viz/CLAUDE.md`.
The frontend's tests run with vitest in `constellation/viz/frontend`. Your categories are ID, STALE,
MIX, DUAL, CONC, SCALE, UNK and ERR.

**Checklist, in order of yield in past reviews**
1. **One revision per response.**
   - Each response, page and cached id names the run and revision it came from.
   - `CURRENT` is resolved once per session or handle, not per request.
   - Client state (selection, hash, pinned items) resets when the source changes.
   - A revision is matched by its manifest, not by its directory name.
2. **One judge of validity.** The server's parser and resolver decide whether a query, filter or
   grouping is valid. A client regex or a second implementation that disagrees is DUAL. Restored saved
   views are settled against the server.
3. **Unknown is drawn as unknown.** Unjudged, capped or absent states have their own visual and legend
   entry. Legends name the reference actually drawn, not the round's template.
4. **Budgets and concurrency.**
   - Heavy work goes through its slots (no deadlock, no bypass) and stays inside the memory budget.
   - Caches are bounded.
   - Requests can be cancelled, and a stale response never overwrites a newer one.
5. **Keys and identity.** A cache key covers everything that decides the answer, including its source.
   Ids come from content, not position (a metadata level is not its row number). Identity is kept
   apart from provenance.
6. **Payload and scale.** Browse from persisted, entity-keyed stores, never a replay or scan per
   click. Measure the payload size and latency of the views the change touches on a realistic dataset.
7. **Boundaries** (CLAUDE.md, "Between layers"):
   - `tests/test_viz_import_boundary.py` and `tests/test_viz_base_install.py` pass;
   - a modality's domain imports are declared in `DOMAIN_IMPORTS`, sit inside functions, and are
     functions or exception classes;
   - nothing reached by `import constellation.viz` needs the `[viz]` extras.
8. **Errors and the filesystem.**
   - Store and parse errors become 4xx with a message, never 500.
   - Path reads go through the `/api/fs` sandbox.
   - Non-ASCII names survive headers and lookups.
9. **Compatibility.** Saved-session TOML, `localStorage` keys, URLs and Arrow schemas the change
   touches still read old values (or are bumped with a migration).
