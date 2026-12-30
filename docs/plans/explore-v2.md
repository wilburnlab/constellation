# PR4: Explore v2

**Status:** detailed plan, revision 2 (2026-12-14), for the PI's approval. On `feat/explore-v2` from `main` at `696c014` (PR3a merged as #126). Revision 1 (2026-12-13) was reviewed by Codex the same day; its seven P1, twelve P2 and six P3 findings are answered here (§12), its code-level claims checked first. PR4 of [transcriptome-atlas.md](transcriptome-atlas.md) §9, which keeps the summary, the decisions and the status. It depends on PR2 (merged). Its genome-frame pages depend on PR3b, which has not started, so they are left out (§2). P0 is a decision gate (§7). Questions for the PI are in §11. The implementation's review (Codex, 2026-12-17) and its fixes are in §13, its re-review in §14.

**What it adds:**
- sample metadata: a typed table in the atlas's sample bundle (D8);
- one immutable query model (§3.3) behind Explore's cluster list, its pages, its selections and its saved views;
- the list as a table of any column the atlas holds: the index, every published feature, per-sample quantities and groupings. It has a column picker, a server-side filter in a small state-aware grammar with a written truth table, and sort by several keys;
- colour, label and group by a column;
- groupings on request: components of chosen layers, with written scope semantics, computed by the server and never written;
- selection snapshots, and one browser state owner whose changes the `TypedBus` announces;
- saved views: durable query state kept apart from presentation, published atomically;
- constellation pages on a de novo frame: a group's clusters drawn as differences against one of them by `engine/matrix`, with a wire that reconstructs each member exactly.

**What it does not hold:**
- pages in genome coordinates (after PR3b);
- the star field (PR6);
- history and Inspect's population views (PR5);
- any statistical test between conditions (§3.2).

## 1. What the code and this machine hold (2026-12-13, `main` at `696c014`)

Surveyed in the code and on the real atlas before revision 1; the facts Codex's review relied on were checked again for revision 2.

### The browser today (PR1 P9 and PR1.1)

- **The cluster list** (`viz/modalities/transcriptome/endpoints.py`, `GET …/runs/{key}/clusters`) takes:
  - `q`;
  - one `sort` from nine fixed index columns, with `descending`;
  - `min_reads`;
  - `offset` and `limit` (≤ 5,000);
  - `revision`.

  It returns a fixed projection of 23 index columns as Arrow, with `X-Total-Rows`. A sort permutation is cached per (revision, sort, direction), and only without `q`. There is no general filter, no column choice and no second sort key.
- **Nothing in viz reads the feature table or a layer.** `read_features`, `read_feature_descriptors`, `read_layer` and `read_layer_descriptors` exist in `sequencing/transcriptome/annotate/export.py` but are not in the modality's `DOMAIN_IMPORTS`.
- **The client.** `NodePicker.ts` is a plain `<table>` of five columns, paged by a "More" button, not virtualized. Its sort is a `<select>` with a fixed direction per key.
  - There is no table widget in the generic layers.
  - Mass spec's identifications drawer sorts and filters on the client and is private to its modality.
  - The browser keeps no `localStorage` and has no save control.
  - `engine/bus.ts`'s `TypedBus` is used only by the genome browser.
- **Saved sessions** (`viz/sessions/cache.py`, schema 2) are one TOML file per slug, with no per-modality block.
  - The save endpoint forwards a fixed set of fields, and GET returns a fixed set.
  - The layout PATCH rewrites the session.
  - Sources are normalized to `path`, `kind` and `label` on write and on read. **So a transcriptome source's `demux_dir` is dropped**, although `session_from_saved` reads it. This is a defect, fixed in P0.
- **Sample names.** A session's `--demux-dir` overrides the sample names an atlas gives (`session.py`), even when the atlas has its own.
- **`engine/matrix`** is a row × column alignment matrix with no domain knowledge:
  - spans, sparse departures, insertions and a reference allele per column;
  - a level-of-detail table;
  - canvas and SVG sinks.

  It stores each insertion's length but draws only a mark at the column boundary.

### Identity and optional parts of an atlas

- **Cluster ids are positions.** The finalization numbers clusters with `np.arange` (`em/outputs.py`), so a re-finalized run may give an existing id to another cluster. The atlas tells finalizations apart (`atlas.identity.run_generation`), and each cluster carries `consensus_digest`.
- **The `samples` stage** is keyed by every file of the bundle it copies (`em/atlas.py::samples_inputs`). A rebuild copies the demultiplexing's `samples/` when it finds it, and carries `CURRENT`'s otherwise.
- **`fasta/` is optional** (`transcriptome atlas --no-fasta`), and so are the annotation stage, the layers and the samples. `tables/` and `support/` are always there.

### The data (em_261116, revision `20261213T041850Z-d92d43ea`)

- **`tables/index.parquet`:** 1,672,894 clusters × 33 columns. There is no gene or name column; those are features.
- **`annotation/features.parquet`:** 1,672,894 rows × 100 columns, 44.9 MB on disk. It holds 12 feature sets, each with `__state` and `__reason`, and 75 value columns.
  - Descriptors give `dtype`, `kind`, `description`, `source`, `licence`, `reducer` and, on four columns, `levels`.
  - There is no `units` field, and the state and reason columns have no descriptor.
  - A hit may have a null value where its summary declares `nullable_when_hit` (a COG letter, say).
  - In scope (≥ 2 reads) are 282,535 rows.
- **Layers:**

  | Layer | Edges | Note |
  |---|---|---|
  | `contained` | 4,803,286 | directed |
  | `equivalent` | 895,413 | |
  | `shared_reads` | 648,063 | |
  | `protein_homology` | 443,083 | |
  | `same_gene` | 210,325 | stars on each gene's deepest cluster (19,766 genes) |
  | `same_protein` | 86,980 | stars on each protein's deepest cluster |

- **Samples:** 12 (`KI_*`, `KO_*`, `WT_*`), with `description` null in all; the genotype is only a prefix of the name. No `--sample-metadata` exists anywhere.
- **Per-sample counts:** `tables/feature_quant.parquet`.
  - It is long and sparse: 2,633,420 rows, one per cluster and sample with a count ≥ 1, and none for a count of 0.
  - Unassigned reads are counted under `sample_id -1`.
  - `count` and `tpm` are filled; `cpm` is null.
  - It is not sorted by cluster.
- **Consensus sequences:** `tables/sequences.parquet`, and `fasta/cluster.fa.gz` with `.fai` / `.gzi` (records named `cluster_<id>`).

### Measured (this 12-core workstation, ext4, warm page cache, one process)

| Operation | Cost |
|---|---|
| index into memory | 1.2 s, process at 1.3 GB |
| the population digest of §3.1 (`cluster_id`, `consensus_digest`, `n_reads` of every cluster) | 214 ms |
| whole feature table into memory, plain | 0.9 s, 1,366 MB (825 MB of it in 43 string columns) |
| the same string columns dictionary-encoded | 301 MB; largest dictionary 28,883 values |
| a three-term filter over every cluster (plain columns) | 32 ms → 1,678 rows |
| sort of every cluster by a plain string / float column | 58 / 96 ms |
| sort by a dictionary-encoded string through a rank key (dictionary ranked, indices mapped, then the table sort) | 186 ms |
| substring on a plain / dictionary-encoded label (matched in the dictionary, then `is_in` on indices) | 17 / 14 ms |
| connected components of `same_gene` + `protein_homology` + `same_protein` | 0.34 s; 14,484 groups of ≥ 2, largest 81,819 |
| components of `equivalent` / `shared_reads` / `contained` | 0.33 / 0.26 / 1.66 s; largest 705 / 33,664 / 245,678 |
| gene groups (`same_gene`, in scope) | 16,146 with ≥ 2 clusters: median 7, 99th percentile 92, largest 1,098 (`Gm26917`) |
| a gene's members aligned to its deepest cluster (`realign.align_finalist`, as `atlas_evidence.col_map` uses it) | 0.39–0.67 ms a pair; 1,086 of `Gm26917`'s 1,097 placed |
| a gene's consensus sequences, through the FASTA index (pysam) / from `sequences.parquet` by `isin` | 145 clusters: 0.10 / 3.8 s; 1,098: 1.1 / 3.4–6.7 s |

**PyArrow 22 (the env's) on dictionary-encoded strings.** Equality, `is_in` and a single-array sort work. `match_substring` and `starts_with` have no kernel. A multi-column table sort raises `ArrowTypeError`. This is why §3.4 evaluates strings at the dictionary level and sorts through rank keys, and why P0 tests that path end to end.

These are single operations. A whole request path is measured in P0 (§7) and in P9 against the budgets of §8.

## 2. Scope against the program

- **PR3b's genome frame.** Genome-frame pages and the link from a cluster to its locus need PR3b's consensus → genome alignment. They are planned with PR3b, or as a PR4.1 after it. Nothing here waits on PR3b: a de novo page needs no genome. The query model keeps a frame kind (§3.7) so that a genome frame is a second kind, not a rewrite.
- **Groupings.**
  - Here a grouping is computed by the viz server for a view and never written.
  - A grouping kept as a `grouping-<name>` stage of a revision is made by a CLI verb, and stays with PR3b.
  - The catalogue offers a published grouping's columns like any other, under its own namespace (§3.3).
- **The viz server never writes an atlas** (the program's convention). Sample metadata enters through CLI verbs; saved views go to the saved-session cache.
- **PR6** (the star field) reuses the query model, the grammar, the selections and the state owner.

## 3. Contracts

### 3.1 Identities: revision, population, selection

Codex's P1-1: a cluster id names a cluster only within one population.

- **The population digest** of a revision is xxh3-128 over every cluster in index order: its `cluster_id` (8 bytes, little-endian), its `consensus_digest` (16 bytes) and its `n_reads` (8 bytes), then the count.
  - It is computed once per atlas handle (214 ms on em_261116) and reported in the run info.
  - Two revisions with the same population digest have the same clusters under the same ids. An annotation-only revision keeps it; a revision of a re-finalized run that changed any cluster does not.
  - `n_reads` is in it so that one consensus with another membership is another cluster for counts.
- **Every id-bearing thing carries the population digest it was made under:** selections, an open cluster, a page's frame and members, a grouping's representatives, and pins.
- **Restoring an id-bearing thing:**

  | Situation | Restore behaviour |
  |---|---|
  | its revision is available | restored exactly, on that revision |
  | another revision with the same population digest | ids kept; the view says which feature stages differ (by stage key) |
  | a different population, or the population cannot be checked | ids are not used. The view opens with the thing listed as *unreconciled*, its ids and provenance kept, and an explicit action to reconcile it by consensus digest (§3.6) |

- **Every request names its revision and population.** A request whose population does not match the revision's is a 409, not a silent reinterpretation. A request that names no revision is answered on `CURRENT`, and the response says which revision and population answered it.

### 3.2 The sample bundle and sample metadata (D8)

Codex's P1-4: one authoritative bundle per revision.

- **The bundle.** An atlas revision's `samples` stage holds:
  - `SAMPLE_TABLE` and `SAMPLE_ACQUISITION_EDGE` as copied from the demultiplexing;
  - `SAMPLE_METADATA_TABLE` when metadata was given (`sample_id` plus typed columns);
  - `metadata.json`: the metadata's source (the TSV's path and SHA-256), the table's schema version, and the column types.

  The stage key covers every file of the resulting bundle (`samples_inputs`, as now), so the same TSV over a different sample mapping gives a different key.
- **The TSV:**
  - its first column is `sample_name`, the key users write (names are unique in `Samples`);
  - it has one row per sample, and every sample must be present;
  - column types are declared in the header as `name:type`, with `string`, `int`, `float`, `bool` and `category`; an undeclared column is `string`, never guessed from its values;
  - empty cells are null;
  - a value that does not parse as its type is an error naming the row and column.
- **Refused before anything is written:**
  - a name not in `Samples`, or a sample missing from the TSV;
  - a duplicate name;
  - a reserved column (`sample_id`, `sample_name`);
  - a column name outside `[A-Za-z_][A-Za-z0-9_]{0,63}`;
  - more than 64 columns.
- **Where metadata enters:**
  - `transcriptome demultiplex --sample-metadata TSV` writes it into the demux's `samples/` bundle;
  - `transcriptome atlas --sample-metadata TSV` publishes a new revision whose `samples` stage is the base bundle plus the metadata. Every other stage is carried.
- **Preservation on a rebuild.** A rebuild given no `--sample-metadata` keeps `CURRENT`'s metadata when the base bundle it found has the same `SAMPLE_TABLE` and edges as the one that metadata was attached to. The base bundle's own digest is recorded in `metadata.json` to make that check. If the base changed, the rebuild stops and names the change; it does not drop the metadata or attach it to other samples. `--sample-metadata TSV` replaces the metadata, and `--no-sample-metadata` removes it. A demux bundle that already carries metadata is used as it is, and a TSV given to the atlas replaces it.
- **Reading.**
  - `atlas_samples(atlas) -> dict[int, str]` is unchanged (Codex's P2-4).
  - `atlas_sample_bundle(atlas)` is new and returns the three tables and the record, or None.
- **In the browser,** an atlas-backed session takes its samples from the pinned revision's bundle. A `--demux-dir` given beside an atlas is used only to fill names the atlas lacks. Where its names disagree with the atlas's for the same ids, the session warns and uses the atlas's.

### 3.3 The query model

Codex's §4.1 and P1-3. One immutable specification, defined before any parser, behind the list, the groups, the pages, the selections and the saved views.

```
ExploreQuery
  atlas:        the atlas directory's identity (its path's stable id, as handles key it now)
  revision:     revision name
  population:   digest (§3.1)
  columns:      [column id]
  filter:       canonical AST (§3.4), or none
  sort:         [(column id, ascending|descending)] ≤ 3
  groupings:    {name: GroupingDef} referenced by any column, filter or sort (§3.5)
  selections:   {name: SelectionRef(digest, population, count)} referenced by the filter (§3.6)
  group_by:     column id, or none (§3.3.4)
  window:       offset, limit
  semantics:    integer version of the truth table and column-id rules
```

- **Resolution.** The server resolves a query into a plan before any work. The plan has:
  - the physical columns, including the hidden state and reason columns that feature-value predicates need;
  - the quantity inputs;
  - each grouping's inputs;
  - the selections;
  - the evaluation order.

  An unknown column, a grouping that names a grouping, a selection of another population, or a type error is refused with its position before anything is computed.
- **Identity.** A query's identity is the digest of its canonical form, after every reference has been replaced by what it resolves to:
  - revision and population;
  - the canonical AST;
  - the ordered sort keys;
  - each referenced selection's membership digest;
  - each referenced grouping's definition digest;
  - the definitions of referenced quantity columns;
  - the semantics version.

  Caches of permutations, groupings and pages are keyed by it, or by the part of it each depends on. So redefining a grouping changes every query that uses it, though its name and the filter text are unchanged.
- **No dependency cycles by construction.** A grouping's scope may name selections and stored columns, never a grouping. A selection is a snapshot (§3.6) and names nothing.

#### 3.3.1 The column catalogue

`GET …/runs/{key}/columns?revision=` returns, for every column a query may name:

| Field | Meaning |
|---|---|
| `id` | a stable machine identity (see below) |
| `label` | for display |
| `role` | `index`, `feature_value`, `feature_state`, `feature_reason`, `quantity` or `grouping` |
| `owner` | `index`, a stage name, `quant` or `query` (a grouping of this query) |
| `provenance` | the feature descriptor's `source`, kept as it is |
| `licence` | |
| `dtype`, `kind`, `levels` | |
| `units` | only where a machine-readable unit is declared; none is today, so null. Never parsed from a description |
| `feature_set`, `state_column` | for the three feature roles |
| `filterable`, `sortable` | binary columns are filterable by equality only, and not sortable |

- Index columns get descriptors written beside `ATLAS_INDEX_TABLE`. State and reason columns get synthesized ones (role, levels: C7's states, nullability).
- **Column ids** are built from structured parts, never from user text:
  - `index.<name>` and `feature.<stage>.<column>`;
  - `quant.sample.<sample_id>.<measure>` for a sample;
  - `quant.level.<metadata column>.<level>.<measure>` for a level of a metadata column, the level written from its typed value (`true` / `false`; `v-<value>` for text of letters, digits, `_` and `-`, at most 48; `h-<BLAKE2b-64 of its UTF-8>` otherwise), never from its place among the levels (§14);
  - `query.grouping.<name>.<field>` for a grouping of this query;
  - `stage.grouping-<name>.<column>` for a published grouping.

  Sample names appear only in labels, and a level only as its token, so punctuation in either never reaches an id or the grammar. Grouping names follow `[A-Za-z_][A-Za-z0-9_]{0,31}`.
- **Exact values on the wire.** int64 columns are sent as Arrow int64 (the client reads them as BigInt) and written in JSON as strings, as the modality does now for ids ≥ 2^53. Binary digests are lowercase hex in JSON and in filter literals (`x"…"`).

#### 3.3.2 Columns, memory and representation

- **Columns on demand.** A feature column is loaded the first time a query's plan needs it. Concurrent requests for one cold column share the load (single flight).
- **Representation** (decided by P0's experiment, §7). String columns are dictionary-encoded and evaluated at the dictionary level:
  - equality and `in` on indices;
  - substring and prefix matched in the dictionary, then `is_in` on indices;
  - sort through a rank key (the dictionary ranked, the indices mapped to ranks).

  A column whose dictionary exceeds a quarter of its length is kept plain. Measured: 825 → 301 MB, a substring in 14 ms, a rank-key sort in 186 ms. Whether this holds under concurrent queries, temporaries included, is P0's gate.
- **One process-wide memory budget.**
  - `viz transcriptome --memory-budget`, default 4 GB on this workstation.
  - Every derived object is registered with its size in one byte-bounded LRU: loaded columns, the quantity matrix, permutations, groupings, page alignments, uploaded selections and neighbourhoods.
  - The atlas index of an open handle is pinned and counted.
  - An object in use by a running request is referenced by it, so eviction never removes it from under the request.
  - A request needing more than the budget is refused with what it would need.
  - At most two heavy computations (grouping, page, cold column, the quantity matrix) run at once; others wait. A slot belongs to a thread; a thread waiting on a computation another is making gives its slot back while it waits (§14). A request whose client has gone is cancelled at its next stage boundary.
  - Only an open handle's index is pinned. Everything derived, the quantity matrix included, is admitted within the budget or refused beforehand by its estimate (§14).

#### 3.3.3 The list

- **Sort** by up to three keys, each with a direction, nulls last whatever the direction, `cluster_id` ascending last. A state column sorts in C7's order (`hit`, `no_hit`, `refused`, `failed`, `not_in_scope`).
- **Transport.** `POST …/runs/{key}/query` with the `ExploreQuery` as JSON. It returns Arrow whose schema metadata carries:
  - `constellation.query`: the canonical query, its identity, the normalized filter text, and the revision and population that answered;
  - the total row count.

  Headers carry only bounded ASCII: `X-Total-Rows`, `X-Atlas-Revision` and `X-Query-Id`. Unicode never goes in a header (Codex's P2-6). The existing GET list stays for the run path and for compatibility.
- **Paging** reads a slice of the cached permutation for the query's identity.

#### 3.3.4 Grouped display

Codex's P2-8. Grouped display is two levels of lists, not header rows inside one.

- A query with `group_by` returns one row per group: its key, its size, the sum of its reads, its deepest cluster and the aggregates its columns declare (`reducer`), in an order of its own (sorted by any group-level column). It is paged like the list.
- A group's members are the query restricted to that key, a list of their own, opened when the group is expanded.

No offsets are shared between levels, and a group spanning pages needs nothing from its neighbours.

### 3.4 The filter grammar and its truth table

#### Lexical rules

- Identifiers are column ids (§3.3.1) or backtick-quoted; a backtick inside one is doubled (` `` `).
- Strings are double-quoted, with `\"`, `\\`, `\n`, `\t` and `\uXXXX` escapes, and are UTF-8.
- Numbers are JSON numbers, exponents included. Booleans are `true` and `false`. Binary literals are `x"<hex>"`.
- Keywords are reserved, case-insensitive, and cannot be bare identifiers: `and`, `or`, `not`, `in`, `is`, `null`, `set`, `contains`, `startswith`, `true`, `false`, and the five states.

#### Grammar

```
expr     := or
or       := and ("or" and)*
and      := not ("and" not)*
not      := "not" not | atom
atom     := "(" expr ")" | compare | listin | text | stateis | present | member
compare  := column op literal
op       := "=" | "!=" | "<" | "<=" | ">" | ">="
listin   := column "in" "[" literal ("," literal)* "]"
text     := column ("contains" | "startswith") string
stateis  := set "is" state
present  := column "is" ["not"] "null"
member   := "in" "set" name
```

- **Canonical serialization.** Fully parenthesized, keywords in lower case, column ids unquoted where they need no quoting, strings escaped minimally, numbers as JSON writes them. The canonical text is what is saved, echoed and hashed.
- **Bounds:**
  - at most 2,000 characters, 256 AST nodes, nesting depth 16, and 1,000 literals in one `in [...]`;
  - `not not` chains count toward depth.

  A set (§3.6) is the way to filter by more ids.

#### Semantics: two-valued, with the hit gate only on feature values

Every atom evaluates to true or false for every row, never null. Atoms are combined with ordinary `and`, `or` and `not`.

| Role of the column | Atom on a row |
|---|---|
| `feature_value`, set not `hit` | every atom is false, `is null` and `is not null` included (the value does not exist) |
| `feature_value`, set `hit`, value null (`nullable_when_hit`) | `is null` true; every other atom false |
| `feature_value`, set `hit`, value present | evaluated as written |
| `feature_state` (never null) | evaluated as written; `<set> is <state>` is shorthand for `<state column> = "<state>"` |
| `feature_reason` (null unless `refused`, `failed` or `not_in_scope`) | evaluated as written; on a null reason, `is null` is true and every other atom false. Not gated by the state |
| `index`, `quantity`, `grouping` | evaluated as written; a null value makes every atom but `is null` false |

**Consequences, which the help states:**
- `x != "a"` and `not (x = "a")` differ on a row where `x` is null or its set is not `hit`. The first is false there; the second is true.
- "A hit at 0.5 or more" is `homology.swissprot__identity >= 0.5`, because the gate already requires the hit.
- "Everything but the hits below 0.5" is `not (homology.swissprot__identity < 0.5)`.
- `disorder.summary__reason contains "length"` finds refused rows, because reasons are not gated.

**Types.** These are a 422 naming the position in the text:
- a string column compared with a number;
- `contains` on a number;
- a level not among a category's `levels`;
- an order comparison on a binary column;
- an unknown column, set or state.

**The oracle.** P3's independent evaluator implements this table row by row in plain Python. The property tests compare it with the Arrow evaluator on random tables (every role, every state, nullable hits, dictionary and plain columns) and random expressions.

### 3.5 Groupings on request

Codex's P1-6 and P3-3.

- **A definition** (`GroupingDef`) has:
  - the layers it uses, each with an optional edge filter over the layer's own attribute columns, in the grammar of §3.4 (an edge filter is a filter over edge rows);
  - a scope: a filter over clusters that may name selections, never a grouping;
  - a scope mode, below.

  Its digest is that of its canonical form.
- **Layer families.** Each layer's descriptor gains a `family`:
  - `relation`: edges as stored. These are `equivalent`, `contained`, `shared_reads` and `protein_homology`;
  - `equivalence`: stored as stars, but meaning a class keyed by an attribute. These are `same_gene` (by `gene_id`) and `same_protein` (by `protein_content_id`). For a star layer the class of a cluster is its representative's id.
- **Connectivity.** Components are weakly connected: direction is ignored. A directed layer (`contained`) contributes its edges undirected, and the definition's report says so. The oracle is `core.graph.Network.connected_components` over the same undirected edge list.
- **Scope modes** are distinct operations:

  | Mode | Meaning |
  |---|---|
  | `restrict` (default) | components of the whole graph, then restricted to the scope for display: a cluster outside the scope still connects those inside it |
  | `induced` | components of the subgraph on the scope's clusters only. An `equivalence` layer contributes, among in-scope clusters, an edge between every two members of one class (as a star on the class's deepest in-scope member). Excluding a representative never splits its class |

  Edge filters on an `equivalence` layer filter its class membership rows (one per member).
- **Columns:**
  - `query.grouping.<name>.id`: the component's deepest cluster in scope, ties to the lower id;
  - `.size` and `.reads`: in scope.

  A cluster in no edge is its own group of one.
- **Cost and limits.** Computed by the server (`scipy.sparse.csgraph`; 0.3–1.7 s on em_261116) and cached by definition digest under the memory budget, never written. The report gives the largest components. Groups can be hairballs (`contained`: 245,678 clusters in one); a page opens a bounded subset of them (§3.7).
- **Neighbourhood.** One cluster's edges in every layer, for the detail panel, are read by filtering each layer on that cluster's id. They are cached per layer as a CSR built once (`equivalence` layers by class).

### 3.6 Selections

Codex's P1-2 and P2-7. Every selection is a snapshot.

- **A selection** is a set of cluster ids under one population, with:
  - a membership digest (xxh3-128 of the sorted ids and the population digest);
  - a count;
  - a provenance: the canonical query that made it (filter, grouping, page, hand, or an operation on other selections, named by their digests).

  It is never re-evaluated by itself. A named empty selection is valid.
- **Refresh** is an explicit action. It re-runs the provenance query on the current revision, shows additions and removals (by id, and by consensus digest when the population differs), and replaces the snapshot only when the user accepts. A digest comparison catches a change of membership with the same count.
- **Operations** (union, intersection, difference) make a new snapshot whose provenance names its operands' digests.
- **Transport.**
  - `POST …/runs/{key}/selections` uploads ids as Arrow (one int64 column; the schema metadata gives the population). It returns the membership digest, which is the handle.
  - Queries name selections by handle, so a large selection is uploaded once and reused across windows and queries.
  - The server keeps uploads in the byte-bounded cache. A query naming a handle the server no longer holds gets 409 `selection_unknown` with the handle, and the client, which keeps every selection's ids, uploads it again.
  - An all-cluster selection of em_261116 is 13.4 MB of ids, uploaded once.
- **Reconciling across populations** (§3.1): a selection of another population can be mapped by `consensus_digest`. A cluster whose consensus is in both is kept, and the rest are listed. The result is a new snapshot whose provenance records the mapping.

### 3.7 Constellation pages on a de novo frame

Codex's P2-9, P2-10, P2-11 and P3-4.

- **A page instance** is fixed when it is opened:
  - a frame kind (`de_novo`; `genome` comes with PR3b);
  - a frame cluster;
  - a member list;
  - the population.

  It is a query object with its own identity, never re-chosen by scrolling.
- **The source** is a group: a selection, a grouping's component, or a gene's clusters through `same_gene`. The frame is chosen from the whole source: its deepest cluster by default (ties to the lower id), or any member on request.
- **Limits:**

  | Limit | Value | Meaning |
  |---|---|---|
  | members of an instance | ≤ 1,000 | a larger source opens its 1,000 deepest, or the members in a chosen selection, and says how many it left out |
  | alignment workload | ≤ 1,000 pairs | every member of the instance is aligned when the instance opens: about 0.7 s of alignment and up to about 1 s of FASTA at the measured costs |
  | rows drawn | the viewport's | virtualized; any number of the instance's members |

  The frame belongs to the instance and is drawn on every window. Coverage and the similarity order describe the instance, and their labels say so.
- **The domain function.** `atlas.read.align_group(atlas, frame, members) -> GroupTables` is declared in the modality's `DOMAIN_IMPORTS`.
  - Sequences come through the FASTA index, or from `sequences.parquet` when the revision has no `fasta/`. That fallback is slower, so the server warns (P8 measured 27–55 s for a thousand scattered clusters on em_261116, which touch almost every row group; the 3–7 s first written here was not of scattered ids).
  - Each member is aligned to the frame with `realign.align_finalist` the way `col_map` does: the shorter infix into the longer, anchor-trimmed, ends re-extended.
- **The event wire.** It is lossless. A decoder given only the frame's sequence and the tables rebuilds each member's consensus exactly. Coordinates are 0-based half-open on the frame, and members are in their own (sense) orientation. Per member:
  - **`span_lo`, `span_hi`:** the frame columns the alignment covers.
  - **Departures:** substitutions inside the span, and deletions (allele `gap`) for frame columns inside the span that the member lacks. A frame column outside the span is not a deletion: it is uncovered.
  - **Insertions:** at `before_col` in `(span_lo, span_hi)` (strictly inside), with length and bases.
  - **5′ / 3′ unaligned sequence**, with length and bases, classified by where the span lies:
    - `overhang`, when the span reaches that end of the frame (`span_lo == 0` for 5′, `span_hi == len(frame)` for 3′), since that sequence lies beyond the frame;
    - `clip`, otherwise (sequence the aligner left unplaced beside an internal span).

    Bases at a span boundary are therefore never an insertion.
  - **An unaligned member** is listed with its reason and its whole sequence, and is not drawn.

  The tables follow the support wire's shapes (`DEPARTURES_SCHEMA`, `INSERTIONS_SCHEMA`) where they apply. The rows table is `cluster_id, span_lo, span_hi, end5_kind, end5_bases, end3_kind, end3_bases, n_substitutions, n_deleted, n_inserted, aligned, reason`.
- **Similarity order.** Members are ordered by identity to the frame over the span, `n_match / (n_match + n_substitutions + n_deleted + n_inserted)`, with members covering less than half the frame after those covering more, and unaligned members last. Ordering by any catalogue column is also offered.
- **`engine/matrix`** gains insertion lengths drawn at the letters level and end marks for overhangs and clips. These are generic changes, tested with no transcriptome input.
- **Tracks:** the frame's ORF (the index's `orf_start`, `orf_end`), the instance's coverage, and the members' catalogue columns, coloured and labelled as the list is.
- **Not here:** a multiple alignment of the members against each other. Each row is its own pairwise alignment to the frame, so two members' insertions at one column are not aligned to each other; the page says so.

### 3.8 Quantities

Codex's P2-3. Descriptive values only. They are defined on a worked fixture (P2) whose expected values, nulls included, are the contract.

- **Inputs:**
  - `feature_quant` (counts per cluster and sample, sparse);
  - the sample bundle;
  - the run's assigned reads per sample (the sum of `feature_quant.count` per sample).
- **Missing data:**

  | Case | Value |
  |---|---|
  | a cluster with no row for a sample | count 0 (the table lists every count ≥ 1, and an absent row is a measured zero) |
  | a sample with no assigned reads in the run | count 0, CPM null (no denominator) |
  | unassigned reads (`sample_id -1`) | not a sample; counted in `quant.unassigned.count` per cluster |
  | a sample with null metadata in a column | not in any level of that column; counted in that column's `missing` measure |
  | no `feature_quant` in the revision | no quantity columns (§3.9) |
  | an atlas from pooled outputs (one sample) | one sample's columns; level columns need metadata |

- **Measures:**
  - per sample: `count` (int64, exact), and `cpm` = count × 10⁶ / the sample's assigned reads (float64);
  - per level of a metadata column:
    - `count` (int64);
    - `mean_cpm`: the mean of `cpm` over the level's samples with a denominator, zeros included;
    - `fraction`: the level's reads / the cluster's reads in samples with a non-null value for that column;
    - beside the levels, `missing_fraction`: reads in samples with a null value / all the cluster's assigned reads.
- **The quantity matrix** is built once per handle under the memory budget: counts as int64, CPM as float64 when asked. Twelve samples need 160 MB for both; a run of 100 samples builds only the columns a query names.
- No ratio, fold change or test (§11 question 4).

### 3.9 Capabilities

Codex's P2-11. What Explore offers follows what the revision holds; the run info says which, and the same rules govern restoring a saved view.

| The revision holds | Explore |
|---|---|
| `tables/` only | the list, index columns, filter and sort on them, groupings of `equivalent` / `contained` (from `tables/cluster_edges.parquet`), pages through `sequences.parquet` |
| no annotation stage | no feature columns; feature controls hidden, with the reason |
| no layers | groupings only of the edges `tables/` holds |
| no sample bundle | sample ids instead of names; no metadata or level columns |
| no metadata in the bundle | per-sample columns; no level columns |
| no `feature_quant` | no quantity columns |
| no `fasta/` | pages through `sequences.parquet`, with the warning of §3.7 |
| a layer a saved view needs is gone | the grouping is unavailable and the view says so; its other parts restore |
| an atlas without its run | everything above; Inspect is refused, as now |

### 3.10 The browser's state and the bus

Codex's P3-5.

- **One state owner per browser** (`ExploreState`). It holds the current revision and population, the query, the selections, the encodings, the open cluster or page, and the pins, as immutable snapshots with a version number.
- Views read the state and ask it for changes. They never change each other.
- **The bus announces changes:** `state:changed` (with the changed parts), `selection:changed`, `focus:cluster` and `revision:changed`. A pinned view ignores focus and selection changes.
- **Stale responses.** Every response carries the query identity it answers. A view drops a response whose identity is not its current one, and aborts superseded fetches, as `NodePicker` does now.
- On start the owner builds its first state from the URL or the saved view (§3.11), then from defaults, before any view fetches.

### 3.11 Saved views

Codex's P1-7, P2-12 and §4.2.

- **Two parts, serialized separately:**
  - *Durable query state* (versioned, testable on its own): the atlas, revision and population; the query (§3.3) with the semantics version; the grouping definitions; the selections; and the page instance (frame, members, population).
  - *Presentation state*: column order and widths, colours and palettes, the workspace, pins and expanded panels.

  A restored view reports which durable inputs changed (revision, population, feature stage keys, an unavailable layer), whatever happens to its presentation.
- **Format.** The saved session gains `[view]`, holding `version` (an integer of its own) and `durable` and `presentation` (each one JSON string). The whole file becomes schema 3.
  - The cache's TOML writer gains nothing beyond writing three scalar keys.
  - A reader meeting a `[view]` of a version it does not know opens the sources and refuses the view, saying why. It never drops the view.
  - **Upgrade guard:** from this PR on, the cache refuses to rewrite a session of a newer schema than it knows. That protects later schemas; an installation from before this PR could still rewrite a schema-3 file and drop `[view]`, and the notes say so.
- **The lifecycle, through the real endpoints:**

  | Operation | What happens |
  |---|---|
  | save | `TranscriptomeSaveRequest` gains `view`; the save endpoint forwards it; GET returns it |
  | layout PATCH | rewrites the layout and keeps `[view]` as it was |
  | reopen | the sources, then the view restored by §3.1's rules |
  | overwrite | needs the generation the client opened (compare-and-swap; a mismatch is a 409 naming the newer save) |
  | delete | removes the TOML, then its sidecars |

  Every step is tested over HTTP.
- **Large selections in sidecars.** A selection of more than 5,000 ids is written to an immutable sidecar `<slug>.<generation>.<digest16>.sel.parquet`, named by the server. The TOML's `[view]` records each sidecar's file name, generation, SHA-256, schema and count.
- **Publication order, under a lock on the slug:**
  1. Write and fsync each new sidecar under a temporary name, then rename it into place.
  2. Write the new TOML to a temporary file, fsync it, and rename it over the old: this is the commit.
  3. Remove the sidecars of the previous generation.

  A kill before step 2 leaves the previous view complete, with orphan sidecars. A kill after it leaves the new view complete, with old sidecars to remove.
- **Recovery and cleanup.** On load, a sidecar whose SHA-256 or count does not match is an error naming it, and the view opens without that selection, listed as damaged.
  - A save sweeps only that slug's sidecars that its TOML does not name.
  - A file is never removed unless its name is the server's own pattern for that slug.
  - A selection that shrinks to 5,000 ids or fewer moves back into the TOML, and its sidecar goes with the previous generation.
- **The P0 defect:** a transcriptome source's `demux_dir` survives a save and a load.

## 4. The frontend

- **A generic table widget** in `widgets/table/`, with the smallest interface a second, unrelated source could implement (Codex's §4.3):
  - `RowSource { total(): number; fetch(offset, limit, signal): Promise<Arrow.Table> }`, columns as `ColumnSpec { id, label, width, align, render? }`, a sort-keys callback, and an optional `groupSource` for the two-level grouping of §3.3.4.
  - Rows are virtualized, fetching the window in view plus a margin and aborting superseded fetches. Columns resize and reorder; a header click sorts, and shift-click adds a key. It has keyboard navigation.
  - Cell renderers are injected by the consumer. The widget knows no states, licences or biology; the transcriptome modality supplies the renderers for those (states as a coloured chip with the reason in its tooltip, flags as glyphs, numbers in their units).
  - It is tested on a synthetic source and on mass spec's identifications as a second consumer (adapted in the test, not in the drawer), and held by the boundary test.
- **The column picker** shows the catalogue grouped by owner and feature set, searchable, with each column's description, provenance and licence.
- **The filter bar** takes the grammar's text, with the server's error position underlined, and has a builder that writes canonical text.
- **Colour, label and group** use a palette per kind (categorical for category and label, sequential for numbers, a fixed state palette), applied to the list and to a page.
- **The selections panel:** each snapshot's count, provenance and population, operations, refresh with its additions and removals, "show only", and "open as page".
- **The page view** (`modalities/transcriptome/`) draws the matrix of §3.7 with its tracks.
- `NodePicker` is replaced by the table; Inspect keeps its template form.

## 5. Phases

| Phase | What |
|---|---|
| P0 | **Decision gate** (§7). Fixtures: a fixture atlas with an annotation stage, layers, a sample bundle with metadata, and a re-finalized twin whose ids name other clusters. The `demux_dir` defect, with a test that fails on `main`. The representation experiment and the combined-request benchmark |
| P1 | The sample bundle and metadata (§3.2): `SAMPLE_METADATA_TABLE`, the TSV reader with declared types, `demultiplex --sample-metadata`, `atlas --sample-metadata / --no-sample-metadata`, the preservation rule, `atlas_sample_bundle` |
| P2 | Identities and the catalogue (§3.1, §3.3.1): the population digest, column ids and roles, index and synthesized descriptors; the quantity definitions on their worked fixture (§3.8) |
| P3 | The grammar (§3.4): lexer, parser, canonical serialization, type checks against the catalogue, the evaluator at the dictionary level, the oracle and the fuzzer |
| P4 | The query model and endpoint (§3.3): resolution, identity, `POST …/query`, sort, paging, grouped display, the memory budget and its cache, single flight, cancellation |
| P5 | Selections and groupings (§3.5, §3.6): uploads and handles, snapshots, refresh, reconciliation by consensus digest; grouping definitions, layer families, both scope modes, neighbourhoods |
| P6 | The frontend (§4): table widget, picker, filter bar, encodings, selections panel, the state owner and the bus (§3.10); `NodePicker` retired |
| P7 | Saved views (§3.11): `[view]`, sidecars, publication order, compare-and-swap, the lifecycle over HTTP, restoration by §3.1 |
| P8 | Constellation pages (§3.7): `align_group` and its lossless wire, instances, the endpoint, `engine/matrix`'s insertion lengths and end marks, the page view |
| P9 | em_261116 and docs: the budgets of §8 measured, the report of §9, the module CLAUDE.md files, the atlas plan's status |

One commit per phase, one PR, as the program's conventions say.

## 6. Tests

Beyond each phase's unit tests, and every endpoint over HTTP on the fixture atlas with every refusal (as `test_viz_transcriptome.py` does). The checklist adopts the review's §5 in full.

**Revision and persistence**
- An annotation-only revision keeps the population, and a selection restores exactly.
- The re-finalized twin reuses ids for other clusters (different consensus): ids are not used, the selection is listed unreconciled, and reconciliation by consensus digest maps what it can.
- `CURRENT` changes between catalogue, list, detail and page requests: each response names its revision, and a pinned query keeps its own.
- The saved revision is pruned while a view is open.
- Two selections have equal counts and different members.
- A save killed before, between and after each publication step leaves a complete view, the previous or the new.
- A view survives a layout PATCH and an unrelated session update.
- A schema-2 session still opens. A schema-3 view of an unknown version is refused, never dropped.

**Metadata and quantities**
- The same TSV over two different sample mappings gives two stage keys.
- Metadata survives an ordinary rebuild, and a rebuild with a changed base stops.
- A `--demux-dir` disagreeing with the atlas warns, and the atlas's names win.
- The worked fixture: a sample with no assigned reads, unassigned reads, a cluster with reads in samples of missing metadata, punctuation in sample names and levels, counts above 2^24.

**Query evaluation**
- Reason filters find refused and failed rows.
- Nullable hits under every comparison, `is null` and negation, by the truth table.
- Dictionary and plain columns give identical results.
- Multi-key sorts with nulls, duplicates and both directions.
- Binary digests and int64 ids round-trip exactly.
- Unicode filter text survives the whole HTTP round trip (schema metadata, not headers).
- Empty and overlapping selections are distinct.
- Redefining a grouping changes a dependent query's identity and its rows.

**Groupings and pages**
- A representative outside the scope with several members inside: `restrict` and `induced` give their stated results.
- `contained` processed as weakly connected, matching the oracle.
- A scope naming a selection; a scope naming a grouping refused.
- A grouping redefined while a page request is in flight: the page answers for the definition it was asked with.
- A group spanning several windows of its member list.
- A frame outside the window drawn.
- A revision without `fasta/`.
- Terminal insertions, clips and overhangs told apart, and every member rebuilt from the frame and the wire alone.
- Eviction during a request leaves it correct.

**Resources**
- Concurrent requests for one cold column load it once.
- A run of distinct groupings stays within the budget.
- An aborted request frees its slot at the next stage.
- Several atlas handles stay within the process budget.

**Frontend**
- The table widget on a synthetic source and on mass spec's identifications.
- The grammar's error display.
- Selections and their operations and refresh.
- The state owner: stale responses dropped, pins.
- A saved view round trip.
- The page's matrix through both sinks.
- The boundary test extended to `widgets/table/`.

## 7. P0: the decision gate

P0 ends with a short report in this plan. The dependent phases start only if:

1. **Representation.** The dictionary-level evaluator and rank-key sorts give identical rows to the plain path on the fixture and on em_261116 (all 43 string columns, every operator). Four concurrent warm queries over encoded columns stay within the memory budget, temporaries included (measured as peak RSS). If not, string columns stay plain, loaded on demand, and the budget is revised before P2.
2. **The combined request.** A scripted workload (`scripts/bench-explore.py`: 20 representative queries mixing feature filters, sorts, a grouping, a selection and a page) runs through the real HTTP path. Each is measured in five states: cold process; warm process with cold columns; warm columns, uncached query; cached permutation; and four concurrent clients. Results are given as p50 and p95. Budgets (§8) are confirmed or revised here, never later in silence.
3. **Grouped display.** The two-level design (§3.3.4) is prototyped in the table widget against a fake source of 100,000 groups. If it cannot be made to scroll and expand cleanly, grouped display moves out of PR4.

### P0's report (2026-12-14)

The PI approved the plan with §11's proposals, questions 7 and 8 included, on 2026-12-14.

**1. Representation: passed.** `scripts/bench-explore-representation.py` on em_261116:
- **Identity.** All 43 string columns of the feature table, held plain and as `viz.explore.columns.encode` holds them, give identical rows on 2,108 checks. The checks cover equality, `!=`, the four orders, `in`, substring and prefix on the most and least common values, three random values and an absent one, null tests, and sorts both ways through the rank key with `cluster_id` last.
- **Size.** The string columns take 825 MB plain and 301 MB held.
- **Memory.** In a fresh process, the index is pinned and every feature column is loaded one at a time, as the query model will load them. That holds 2,016 MB resident. Four concurrent warm queries (a three-term filter and a three-key sort over every cluster, three times each) peak at 2,105 MB, within the 4 GB budget. Each query takes 0.18–0.30 s.
- **The load path matters.** Reading the whole feature table plain and then encoding it left 2.9 GB resident, because the allocator keeps what the plain table held. So columns are loaded one at a time (§3.3.2), and the pool's unused memory is released after each.

So string columns are dictionary-encoded, and the budget stands.

**2 and 3 run where their pieces exist.** The combined request needs the query endpoint, and grouped display needs the table widget. So:
- the workload of item 2 runs at the end of P4, before P5 starts;
- the prototype of item 3 is the first step of P6.

Each records its result here and confirms or revises §8 before the work that depends on it.

**Also in P0:**
- the `demux_dir` defect is fixed: a saved session keeps each source's scalar fields beyond path, kind and label (`viz/sessions/cache.py::_normalize_source`), with a test that fails on `main`;
- the synthetic atlas is in place (`tests/_explore_fixtures.py`). It holds every C7 state and reason, nullable hits, a sample with no reads, counts above 2^24, unassigned reads, punctuation and a non-ASCII letter in sample names, six layers, optional FASTA, and a re-finalized twin.

### P3's report (2026-12-14)

The grammar is `viz.explore.grammar` (lexer, parser, bounds, canonical form) and `viz.explore.filter` (names resolved against the catalogue, types checked, the Arrow evaluator). The oracle in `tests/test_viz_explore_filter.py` agrees with the evaluator on 3,600 random expressions over random tables and 1,500 over the synthetic atlas's own columns. It found two places where Arrow's answer was not the truth table's, both fixed:
- `is_in` hashes `-0.0` apart from `0.0`, though `=` holds them equal. A float `in [...]` now carries both zeros.
- An integer literal that no float holds (past 2^53) was rounded before it met a float column, so `f = 9007199254740993` matched 2^53. Comparisons are now exact both ways: an integer column against a float literal, and a float column against any integer. A float32 column is compared in float64, so a literal is never narrowed into it.

Two rules the plan did not state, now in the code and the help:
- A float NaN is a value and compares as IEEE does (`!=` true, every other comparison false), not as a null.
- The canonical text names ids and is fully parenthesized, so it can be longer than what was written. It is bounded at 8,000 characters (`MAX_CANONICAL`), and a saved view's text is parsed back against that bound, not against the 2,000 for what is typed. The 1,000-literal bound on `in [...]` is reachable only in a canonical text.

`<set> is <state>` takes a set's name or its state column, and canonicalizes to the state column's id.

### P4's report and gate 2 (2026-12-14)

The query model is `viz.explore.query` (parsing, resolution, identities), `viz.explore.engine` (permutations, windows, group tables, generic over a source), `viz.explore.budget` (the memory budget) and `POST …/runs/{key}/query`. A plain-Python reference agrees with the engine on sort, paging, groups, reducers and members over random tables.

**Rules this phase set:**
- A sort key is a value with a flag that outranks it, so nulls (and no hit) come last and NaN after every number, whatever the direction. Rows sharing a flag fall through to the next key. A column with levels sorts in their order.
- `max` and `min` skip NaN, and a group of NaN only is NaN. Arrow alone gives `-inf`. `sum` and `mean` propagate NaN.
- `-0.0` and `0.0` are one group key and one value, although Arrow's hashing keeps them apart.
- A heavy computation that needs another heavy one (a grouping loading a cold column) keeps its single slot. Otherwise two cold groupings would each wait for the other's slot. (Since §14, a thread waiting on another's computation gives its slot back while it waits.)
- A query's cold columns are read eight at a time, and the allocator's unused memory is released after each read. Reading them one by one costs about 4× as much (13 columns: 0.54 s singly, 0.14 s together). Reading all of them in one batch held 5.8 GB resident.
- The hit mask of each state column is made once and kept in the budget. Before that, a 200-row window spent 135 ms of its 170 recomputing it.

**Gate 2.** `scripts/bench-explore.py` sends 20 queries through a real `viz transcriptome` server on em_261116 (1,672,894 clusters): filters on every role, sorts of up to three keys, three group tables and a group's members, each with the 20 columns of a list. Groupings on request, selections and pages do not exist until P5 and P8; the workload gains them then, and P9 measures them. The third run, on the final code (ms):

| State | p50 | p95 | Budget (§8) |
|---|---|---|---|
| cold process | 2,926 | 3,133 | none |
| warm process, cold columns | 2,224 | 2,439 | ≤ 2,000 at 5 cold feature columns |
| warm columns, uncached query | 45 | 235 | ≤ 400 |
| cached permutation | 5 | 8 | ≤ 60 |
| four concurrent clients | 94 | 555 | ≤ 2× the single client's p95 (470) |

What the gate says about §8:
- **Uncached and cached lists: met** with margin.
- **Cold columns: met at the budget's definition, missed by this workload.** The workload's list queries load about 15 cold feature columns each, not 5, and take 2.1–2.5 s. Group tables, which read only their key and aggregates, take 1.2–1.4 s. The budget stands, at 5 cold feature columns.
- **Four concurrent clients: missed by 18 %** (555 against 470). The tail is group tables queueing for the two heavy slots, by design, and numpy work sharing the GIL. P9 measures it again with the full workload. Until then the budget stays as written, and the miss is recorded here.
- **Memory: revised.** With every feature column loaded (157 columns) beside the workload's cached queries, the server held 4.8 GB resident (5.1 GB peak). The budget bounds what Explore holds: columns, hit masks, permutations, groups, the pinned index and the quantity matrix. Measured in a process holding every column, that is 1.98 GB of 2.75 GB resident. The rest is the process itself, about 0.75 GB before any column loads. So `--memory-budget` is what Explore may hold, not the process's size. §8's line now reads "Explore's held objects within the budget; the process about 0.8 GB more".

Earlier runs, before the fixes above: warm uncached p50 / p95 237 / 505 ms and cached 176 / 188 ms (the hit masks), then 46 / 225 and 5 / 8 ms (sort keys and group tables). One run in between was slower throughout on unchanged paths, so the machine was busier; it is not used.

### P5's report (2026-12-14)

Groupings are `viz.explore.grouping` (definitions, layer families, components) and selections `viz.explore.selections` (snapshots, digests, operations, mapping by key). The engine computes both under the memory budget, and the transcriptome modality serves them. `tests/test_viz_explore_grouping.py` compares every grouping with `core.graph.Network.connected_components` over the same undirected edges, in both modes, on random graphs and scopes. `tests/test_viz_explore_selections.py` drives the routes over HTTP on the synthetic atlas and its re-finalized twin.

**What the plan left open, as built:**
- **Families.** `LayerDescriptor` gains `family` (`relation` or `equivalence`). `same_gene` and `same_protein` declare `equivalence`. A descriptor written before families existed is read by its name.
- **Equivalence stars.** As the layers store them, a star's edge runs from member (src) to representative (dst).
  - Each class is one virtual node joined to its members, so excluding the representative never splits its class. This is the plan's star on the deepest in-scope member, done without choosing one.
  - The representative's own membership row carries its class's attributes and a null weight. An edge filter therefore treats it like any other member.
  - A layer that is not a star is refused by name.
  - Class membership does not depend on the scope, so an `equivalence` layer alone gives the same groups in both modes.
- **Edge filters** name `weight` and the layer's own attribute columns, in §3.4's grammar.
- **A scope marks; it does not filter.** A cluster outside the scope keeps its row in the list, with null grouping columns. A list is restricted with `query.grouping.<name>.id is not null`. The query's filter may name a grouping's columns; a scope may not.
- **Identity.** A query's identity carries the digests of the groupings and selections it uses, part by part (`rows_id`, `groups_id`, `id`). A grouping's digest includes the digests of the selections in its scope. A definition the query never uses changes nothing. A query takes at most 8 groupings.
- **Caching.** Five things are held in the budget, each evictable:
  - a layer's table;
  - its rows, resolved once per layer (the first profile spent 0.68 s of a grouping finding them);
  - its adjacency, for neighbourhoods;
  - a grouping, by digest;
  - a set's members.
- **Older atlases.** A revision without the annotation stage gets `contained` and `equivalent` from `tables/cluster_edges.parquet`, through `relation_layers`.
- **Neighbourhoods.** `GET …/runs/{key}/clusters/{cid}/neighbours?limit=` returns, for every layer, the cluster's edges, heaviest first.
  - A relation layer gives each edge's direction (out, in, or both).
  - An equivalence layer gives the cluster's class and its members; the class total includes the representative.
  - The cap is `limit` (1–5,000).
- **Selections over HTTP**, under `…/runs/{key}/selections`:
  - `POST` with Arrow ids uploads one, and `GET /{digest}` returns its ids.
  - `POST /query` takes a snapshot of a query, recording its canonical form and `rows_id`.
  - `POST /combine` takes `{op, operands}`.
  - `POST /refresh` returns additions and removals, by id, or by consensus digest when the populations differ. It does not replace the selection.
  - `POST /reconcile` maps a selection from another revision by consensus digest. It reports the clusters kept, the unmatched and the ambiguous, and records the mapping in the provenance.
  - Lists in a response are capped at 5,000; their counts are not.
- **Refusals.**
  - 409 `selection_unknown` (with the handle) and 409 for a foreign population.
  - 422 for a count that does not match, an id that is not a cluster, and a scope that names a grouping (at that name's position).
  - 507 when the budget cannot hold a grouping.

**On em_261116** (1,672,894 clusters, in process; ms):

| Grouping | Cold process (layers read) | Layers warm, new definition | Groups | Largest |
|---|---|---|---|---|
| `contained` | 2,661 | 1,304 | 1,024,544 | 245,678 |
| `equivalent` | 997 | 1,603 | 1,445,725 | 705 |
| `same_gene` | 728 | 1,372 | 1,462,569 | 1,098 |
| `same_protein` | 867 | 967 | 1,585,914 | 199 |
| `protein_homology` | 933 | 847 | 1,598,356 | 1,314 |
| `shared_reads` | 897 | 800 | 1,357,553 | 33,664 |
| `equivalent` + `contained` | 1,237 | 1,284 | 1,006,082 | 248,875 |
| `same_gene` + `protein_homology` | 1,648 | 706–916 | 1,448,341 | 73,219 |

The "layers warm" timings ran after every other grouping in this process, with the budget at 1.9–2.6 GB, so they are not faster than the cold column for every layer.

A scope of `n_reads >= 2` (282,535 clusters) takes 0.2–0.35 s, except `contained` under `restrict` at 2.3 s. The two modes differ where they should:

| Layer and scope | `restrict` | `induced` |
|---|---|---|
| `contained`, `n_reads >= 2` | 111,056 groups, largest 62,187 | 134,603 groups, largest 24,467 |
| `protein_homology`, `n_reads >= 5` | 98,952 groups, largest 560 | 100,874 groups, largest 407 |

Other measurements:
- A cached grouping's table takes 0.02 ms.
- One cluster's neighbourhood across all six layers takes 857 ms the first time (each layer's adjacency is built) and 7 ms after.
- An all-cluster selection is 13.4 MB and takes 0.9 s to make. A query filtering by `in` it takes 107 ms.
- With all of the above held, the budget was at 2.6 GB of 4 and the process at 3.5 GB resident.

Against §8, `same_gene` + `protein_homology` is within 1.5 s once its layers are read (0.71–0.92 s), and 1.65 s in a process that must first read both. The time goes to scipy's `connected_components` (about 1.6 s on 5.7M random edges alone) and to reading the layers. Each grouping's own arithmetic, done with `bincount` and `ufunc.at`, is about 10 ms per pass. P9 measures this budget through the server, with the full workload.

### P6's report (2026-12-15)

**Gate item 3, grouped display: passed.** The widget (`widgets/table/`) was built first and its two levels tested against a fake source of 100,000 groups (`grouped.test.ts`, jsdom, on this workstation under other jobs' load):
- A jump anywhere draws in 5.2 ms on average (11.8 ms p95), with at most 33 rows in the DOM.
- 200 jumps fetched 649 group blocks. A jump fetches at most four: a view across two blocks, plus the margin.
- A group opens as a list of its own on its own offsets; scrolled away and back, it keeps its members and its scroll position.
- With 500 groups open, a jump draws in 14.6 ms p95 with 47 rows in the DOM.

So grouped display stays in PR4. A real browser checks only what jsdom cannot (below).

**The table widget** has the interface of §4:
- `RowSource` and `ColumnSpec` (`types.ts`), with a `GroupSource` for two levels.
- Rows are fetched in blocks: those in view plus a margin. Superseded fetches are aborted, and the least recently used blocks are evicted past a limit. Scrolling is compressed past 8,000,000 px.
- Columns resize and reorder; a header click sorts, and a shift-click adds a key. It has keyboard navigation, with →/← opening and closing a group.
- It knows no biology. The boundary test now also holds it to importing only itself and `engine/`. Its tests run on a synthetic source and on mass spec's identifications, adapted in the test.

**The list** (`modalities/transcriptome/explore/`):
- `ExploreState` holds the revision, population, query, selections, encodings and the open cluster as versioned, frozen snapshots and announces what changed (§3.10). A pinned view hears no focus or selection change.
- Query sources pin the revision of their first page and refuse a page of another list (`StaleList`); the list is then read again, three times in a row at most.
- A query naming a handle the server has forgotten uploads the selection's ids again and asks once more.
- The filter bar shows the server's refusal and marks its position. Its builder writes one clause at a time in canonical text, quoting identifiers and literals as the grammar needs.
- The column picker groups the catalogue by owner and feature set.
- Rows are grouped by a column, or by the components of chosen layers with edge filters, a scope and its mode. The status gives the grouping's report.
- Rows are coloured (categorical, or sequential over the list's range from two one-row queries) and labelled by a column. Where the atlas has them, the read-vote gene and eggNOG name are shown by default.
- The selections panel offers snapshots of the list or of the open cluster, union, intersection and difference, and "show only". Refresh shows what was added and removed and replaces nothing until accepted. A selection of another population is reconciled, uploaded on its own revision first when the server no longer holds it.
- A cluster's detail lists its neighbours in every layer.

Inspect keeps its own list (`RunList.ts`, the run's cluster index, one sort key), on the same widget, so `NodePicker` is retired.

**Defects found on the way, each fixed with a test that fails before:**
- A snapshot made under a grouping could not be refreshed. Its recorded query carried the grouping's digest, which the request model refuses (`endpoints.py::refresh_selection`).
- Reconciling a selection the server had forgotten retried with the old handle instead of the one the upload returned.
- A grouping's refusal was overwritten in the status by the table's own message.

**In a real browser** (headless Chrome against `viz transcriptome` on em_261116), the first run read the whole list: 1,373 window queries in 30 s of virtual time, offset 0 to 274,600. The list's host had no style, so the scroller grew to its content and every row was "in view". jsdom gives no layout, so it could not see this. Two fixes:
- the host is a bounded flex column (`tx.css`);
- the widget never treats more than the window's height as in view, whatever its host does (with a test).

The same run then made two queries. The list shows 282,535 clusters, with the gene and name labels, and the first cluster opens with its detail and its support from the store.

**Tests:**
- Frontend: 468 in 35 files, plus typecheck. New: `widgets/table/{DataTable,grouped}.test.ts`, `explore/explore.test.ts` over a fake server (`__fixtures__/explore_server.ts`), and the browser's host test rewritten for the new lists.
- Python: the Explore, transcriptome-viz and boundary tests (222) pass, and ruff is clean.

### P7's report (2026-12-15)

**The server** (`viz/sessions/views.py`, `viz/sessions/cache.py`, `server/endpoints/saved_sessions.py`):
- A saved session is schema 3. It has a top-level `generation` (1 when made, one more on every rewrite) and, when it keeps one, a `[view]` of three scalars: `version`, and `durable` and `presentation` as JSON strings. Schemas 1 and 2 still open and are rewritten as 3 on their next write.
- A selection of more than 5,000 ids goes to a sidecar `<slug>.<generation>.<digest16>.sel.parquet`. Its record (file, generation, SHA-256, schema, count) sits in the selection's entry. A sidecar of the previous generation with the same digest is reused, not written again.
- Publication is §3.11's order, under a lock on the slug (`core.locks`): sidecars written to temporary names, fsynced and renamed; the TOML written to a temporary file, fsynced and renamed over the old one (the commit); then a sweep. The sweep removes the slug's temporary TOMLs, and the sidecars the new TOML does not name, matching only the server's own pattern for that slug. A view of an unknown version keeps every sidecar.
- An overwrite names the generation it read; a mismatch is a 409 `generation` that names the newer save and its time. The layout PATCH keeps the view and its sidecars as they are. A file of a newer schema is never rewritten (409 `newer_schema`).
- A view of an unknown version is refused on GET (`view: null`, `view_problem` says why) and kept verbatim on every rewrite. A sidecar whose SHA-256, count or schema is wrong, or which is missing, leaves its selection out and is listed in `damaged`.
- A modality keeps views through two hooks on its descriptor:
  - `prepare_view` checks a view on save. The transcriptome's takes a selection's ids inline (checked against its digest) or from the server's held handle; an unknown handle is a 409 `selection_unknown` naming it.
  - `present_view` holds each selection again under its handle when a view is read, and sends ids inline up to 5,000.
  A modality without hooks refuses a view (400) rather than dropping it in validation.
- The catalogue now gives each stage's key (`stages`), so a restored view can say which differ.

**The client** (`explore/view.ts`, `TranscriptomeBrowser.ts`):
- *Save view* (Explore only) saves the durable state: run, revision, population, stage keys, query, selections by handle, and the open cluster with its population. It also saves the presentation: workspace, encodings, column widths and order, the left pane's width, and whether the selections panel is open.
- The same name saves over the same view, by generation. A new name saves a new view. After a generation conflict nothing is overwritten, and the next Save makes a new view. A selection the server let go is uploaded again and the save retried once.
- `#view=SLUG` (or the session's `--saved-session`) restores by §3.1's rules:
  - **Exactly**, on the saved revision, when it is available.
  - **On another revision of the same population**, the ids are kept and the stages whose keys differ are named.
  - **On another population**, no id is used: selections are listed unreconciled (the panel offers Reconcile), the open cluster is not opened, and a filter naming such a selection is cleared.
  Columns, groupings, sort keys and a group-by this atlas cannot answer are left out. Every loss is said in a report box above the list, which can be dismissed. A restored view keeps its columns as saved: the list no longer adds its default feature columns to them.
- Pins and the page instance of §3.11 arrive with P8.

**In a real browser** (headless Chrome against `viz transcriptome` on em_261116, saved sessions in a scratch directory): a view saved through the endpoints reopened with its filter, sort, colour, selection (462 clusters, held by handle), open cluster with its detail and support, pane width and open panel. There was no report, since the revision matched. It took one catalogue read and four queries.

**Defects caught by P7's own tests before commit:**
- A temporary TOML left by a kill before the commit was never removed. The sweep now removes the slug's own.
- A genome save carrying a view had the view silently dropped by request validation; it is now refused.

**Tests:**
- Python: `test_viz_explore_views.py` (12) covers the lifecycle over HTTP:
  - round trip; a forgotten handle; sidecars written, reused and dropped;
  - compare-and-swap; a layout PATCH; a change to the live session;
  - an unknown version; a newer schema; damaged and missing sidecars;
  - kills before the commit and before the sweep; delete; genome unchanged.
  The viz suite (345) passes, and ruff is clean.
- Frontend: 484 in 36 files, plus typecheck. New: `explore/view.test.ts` (9: what is saved; exact, same-population and other-population restores; kept older revisions; left-out columns and groupings; damaged and forgotten selections) and seven browser tests (save, overwrite by generation and its conflict, re-upload, restore from the URL, the report, an unreadable view, Explore only).
- Under other jobs' load, gate 3's timing ceiling (p95 < 60 ms per jump in jsdom) failed once in a full run and passed alone (11.8 ms p95). It is a ceiling, not the measurement, and is left as it is.

### P8's report (2026-12-15)

**The domain** (`sequencing/transcriptome/atlas/group.py`, `atlas.read.align_group`, `core/io/faidx.py`):
- `align_group(atlas, frame, members, *, check)` aligns each member to the frame on its own, as §3.7 says, and returns `GroupTables`: the frame's sequence, the rows (in similarity order), departures, insertions, where the sequences came from, and warnings. `rebuild_member` rebuilds a member's consensus from them, and the tests rebuild every aligned member exactly.
- **A placement guard.** An alignment must place at least half the shorter sequence (the E-step's `MIN_PLACED_FRACTION`). Otherwise the member is unaligned, with the reason "placed on less than half the shorter sequence". Without the guard, an unrelated member came back aligned over a few bases.
- **`realign` moved** from `cluster/denovo/em/realign.py` to `cluster/denovo/realign.py`. The atlas may import nothing of the EM (the atlas review's S6 test), and the page needs `align_finalist`. `em/realign.py` re-exports the same names. No code changed, and the EM's tests pass.
- **Sequences through `core.io.faidx`.** `FastaIndex` is a new reader of a plain or BGZF FASTA by its `.fai` and `.gzi`: the names in Arrow, the offsets in numpy, a sorted lookup made on first use, and only the blocks a fetch spans decompressed. Each call opens its own file, so one index serves every thread.
  - pysam's `FastaFile`, used first, opened em_261116's FASTA in 12.5 s and 525 MB, on every request.
  - The new index opens in 1.0 s and builds its lookup in 1.2 s on first use. After that, 1,000 scattered records take 0.3 s, equal to htslib's on every record.
  - Two revisions' indexes are kept (`group.FASTA_CACHE_SIZE`).
  - Each consensus is checked against the index's digest; one that differs is left out and named.

**The server** (`viz/modalities/transcriptome/pages.py`, routes in `endpoints.py`):
- `POST …/runs/{key}/pages` takes `{selection, frame?, revision?}`; `GET …/pages/{page}/{rows|departures|insertions}` serves the tables as Arrow, with `X-Atlas-Revision`, `X-Page` and `X-Total-Rows`.
- **The instance.**
  - Its source is a held selection of the revision's population (409 otherwise). Its frame is the deepest member (ties to the lower id), or the one asked for (422 when it is not in the source).
  - It holds at most 1,000 members, the deepest, the frame always among them. The rest are counted in `left_out`.
  - Its id is a BLAKE2b of the revision, population, frame and members. Its tables are an entry of the budget (a heavy computation, single flight, counted by size), and which pages were opened is kept in an LRU of 16; a page let go by either is a 404 `page_unknown`, and the client opens it again. What a page says of its source (its size, how many were left out) is the request's, never the instance's (§14).
  - Alignment runs on the explore executor, under the request's cancellation (499, nothing cached).
- **The members are held as a selection** (provenance `page`, with the page and frame) and returned as `members`. So the page's labels and colours come from one query naming that selection: a filter listing 1,000 ids would pass the grammar's 2,000-character limit.
- **No id check.** A population digest covers the whole index, so a selection of this population names only this revision's clusters. The id check (5.3 s on em_261116) is not run.
- **Saved views keep the page** (§3.11). `durable.page` holds the members (at most 1,000, kept in the JSON, never a sidecar), the frame, the population and a label.
  - On save the members are checked and held as a view's selections are. A frame not among them is a 422.
  - Members whose ids no longer give their handle drop the page, which is listed in `damaged`.
  - On restore, a page of the same population is opened again by its members and frame, which gives the same instance. A page of other clusters is not opened, and the report says so.
  - Pinned views are kept in the presentation and pinned again on restore. No control pins a view yet.

**The client** (`engine/matrix`, `page_data.ts`, `PageView.ts`, `TranscriptomeBrowser.ts`, `explore/`):
- **`engine/matrix` gains end marks** for each row: an overhang (amber) or a clip (grey, half height), as a stub outside the span. At the letters level it shows their lengths, and the length of each insertion. A row whose span is out of view still marks its end at the edge. These are generic, tested with no transcriptome input, and counted in the export's glyph cost.
- **The page view replaces the support view** in the right pane until it is closed:
  - a toolbar: what the page is, its order (identity to the frame, start, or the list's colour column), Save SVG and Close;
  - a sentence saying each row is its own pairwise alignment to the frame;
  - tracks: the ruler, the frame's ORF and the page's coverage;
  - labels coloured and labelled as the list is (a click opens that cluster);
  - the matrix, with 2-D pan and zoom;
  - a legend, and the members not aligned, with their reasons and lengths.
  It opens the page again when the server let it go, and uploads a selection the server forgot.
- **Two ways in.**
  - *Page* on a selection in the Selections panel.
  - *Page of its gene* in a cluster's detail, when the atlas has `same_gene`. It snapshots the cluster's `same_gene` component and opens a page of it framed on that cluster.

**On em_261116** (`viz transcriptome` over HTTP, warm OS cache, one process):

| Request | Time |
|---|---|
| a snapshot of `n_reads >= 2` (282,535 clusters) | 0.76 s |
| a page of its 1,000 deepest: the process's first page (2.4 s of it is the FASTA index's first use) | 5.4 s |
| the same page again (cached instance) | 0.21 s |
| its tables (rows, 1.66 MB) | 0.02 s |
| a new 1,000-member instance, the FASTA open (five frames) | 0.93–1.36 s |
| the gene page of cluster 1172 (Prm2): 480 clusters, 473 aligned | 0.88 s |

- The 1,000 deepest clusters are unrelated, so 999 are unaligned, as they should be.
- One new instance took 7.5 s, the first request after an idle spell. It did not happen again. P9 measures the p95.
- `align_group` alone takes 1.2–1.3 s for 1,000 members, most of it the pairwise aligner.
- A headless Chrome screenshot of the Prm2 page showed the frame, ORF, coverage, labels, rows, legend and the seven members not aligned.

**Defects caught by P8's own tests and probes before commit:**
- An unrelated member was reported as aligned (now the placement guard).
- `group.py` imported the EM (now the `realign` move).
- *Page of its gene* wrote `==`, which the grammar refuses: its equality is `=`. The test server had accepted it.
- An index that runs into the next record's header could pass the length check. `FastaIndex` refuses a fetched sequence containing `>`.
- Two costs on real data: pysam's FASTA open, and the id check.

**Tests:**
- Python:
  - `test_atlas_group.py` (8): every member rebuilt from the wire, ends and events told apart (an unrelated member unaligned), the order, random round trips, FASTA and parquet alike, a consensus not the index's, an unknown id, the check that stops the work;
  - `test_core_io_faidx.py` (7): plain and CRLF files, missing names, indexes that disagree with their file, gzip that is not BGZF, BGZF against htslib across blocks, a missing `.gzi`, threads;
  - `test_viz_explore_pages.py` (9): the instance, its id, a chosen frame, refusals, a large source, eviction, revisions, another population, the parquet warning, cancellation;
  - one test in `test_viz_explore_views.py`: the page in a saved view, its refusals and damaged members.
- Frontend: 505 tests in 37 files, plus typecheck.
  - `engine/matrix` (5 new): end marks and insertion lengths;
  - `page.test.ts` (10): decoding, orders, coverage, the view;
  - `view.test.ts` (3 new): the page and pins saved, reopened, not opened on other clusters;
  - the browser (3 new): the gene page opens and closes, no gene page without the layer, and a view keeps its page.

### P9's report (2026-12-15)

Everything below is on em_261116 (revision `20261213T041850Z-d92d43ea`, 1,672,894 clusters, 282,535 of at least two reads), on this workstation. The scripts are `scripts/bench-explore.py` (the P0 workload, now with groupings, selections and pages), `scripts/bench-explore-representation.py`, `scripts/survey-explore-groupings.py` and `scripts/survey-explore-pages.py`.

**The budgets of §8** (`bench-explore.py --repeats 5 --genes 4`, a real `viz transcriptome` server over HTTP; ms, p95 unless stated):

| What | Budget | Run 1 | Run 2 | |
|---|---|---|---|---|
| a list window, warm columns, uncached | ≤ 400 | 220 | 233 | met (the p95 over every uncached query, groupings included, is 400 and 418) |
| the same, cached permutation | ≤ 60 | 6 | 8 | met |
| warm process, cold columns | ≤ 2,000 at 5 cold feature columns | 1,868 | 2,324 | met at the budget's definition; the workload's queries load about 15, as at gate 2 (2,439) |
| a grouping of `same_gene` + `protein_homology`, uncached | ≤ 1,500 | 400 | 418 | met (`same_protein` induced: 479 and 559) |
| a page of 100–300 members | ≤ 1,000 at 200 | 318 | 213 | met |
| a new 1,000-member instance | ≤ 2,500 | 1,486 | 1,647 | met |
| four concurrent clients, warm, uncached | ≤ 2× one client's p95 | 765 (≤ 799) | 1,045 (≤ 837) | met once, missed once by 25 % |
| Explore's held objects, every column and the workload's cached queries | ≤ 4 GB | | | met: 4,087 MB of 4,096 (below) |
| the process beyond them | about 0.8 GB | | | 0.96 GB after the fix below (1.76 GB before) |
| client-visible latency, a list window | ≤ 600 | | | met: 66–134 ms warm (below) |

The two runs are of the final code, the second after the memory fix, on an idle machine. A run between them, on a busy one (its cold-process p95 7.3 s against 2.5 and 3.1 s), is not used. Other figures of the runs:
- a cold process: p95 2.5 and 3.1 s (no budget);
- a snapshot of `n_reads >= 2` (282,535 clusters): p95 122 and 173 ms;
- pages of 300–1,000 members: p95 900 and 607 ms.

**The concurrent miss.** Four clients' median is 80–99 ms; the tail is the heavy computations (groupings and group tables) queueing for the two heavy slots, and numpy sharing the GIL, as at gate 2 (P4). One run met the budget and one did not, so it sits at its edge. Nothing was changed for it: more heavy slots would trade the tail for memory, the budget's purpose. The budget stands, and the miss is recorded here.

**Memory, and what was done about it.** The budget counts what Explore holds; the process is that plus what it is made of. Measured in-process through the app (the bench's queries, each in 16 variants, a snapshot, a page, then every column):

| Stage | Explore holds | Resident |
|---|---|---|
| the session open, nothing read | 0 | 650 MB |
| the index pinned | 394 MB | 1,192 MB |
| the 22 queries, then 16 variants of each | 3,354 MB | 4,743 MB |
| a snapshot and a 1,000-member page | 3,356 MB | 4,953 MB |
| every column (157) | 4,087 MB (the budget is 4,096) | 5,051 MB |

- **Before the fix the last line was 5,843 MB**, 1.76 GB over what Explore held. Evicted entries had been freed, but glibc kept their pages: numpy's arrays come from its heap, not Arrow's pool, so releasing the pool after a column read (P4) did not cover them. `malloc_trim` gave back 690 MB.
- **The fix.** The budget gives memory back (`budget.give_back`: Arrow's pool, then glibc's `malloc_trim` where the C library is glibc) when a request ends, once evictions have let go of `TRIM_AFTER` (256 MiB) since the last time. It ran twice in the workload above, 23 ms and 2 ms.
- **Now the process is 0.96 GB over Explore's objects**, against §8's "about 0.8 GB". 0.65 GB of it is the process before any data is read (the interpreter, PyTorch, Arrow, the server), and about 0.2 GB is the revision's FASTA index, which pages keep outside the budget (`atlas.group`, two revisions). The budget line is met for Explore's objects; the process line is missed by about 0.15 GB, and the FASTA index is why. Counting the index in the budget would need the sequencing module to report to the viz layer, so it is left as it is, and said here.

**The feature table** (`bench-explore-representation.py`):
- Its 43 string columns take 825 MB plain and 301 MB as held. Held and plain give identical rows on 2,108 checks.
- Every feature column loaded into a fresh process: 803 MB of features and 356 MB of index, 2,000 MB resident (2,156 MB peak). Four concurrent queries over every cluster take 0.14–0.20 s.
- So P0's figures stand.

**Groupings** (`survey-explore-groupings.py`, scope `n_reads >= 2`; sizes of the groups of two or more):

| Grouping | Mode | Groups | Of ≥ 2 | Median | p90 | p99 | Largest (its deepest) | ms |
|---|---|---|---|---|---|---|---|---|
| `contained` | restrict | 111,056 | 21,615 | 3 | 13 | 44 | 62,187 (1172) | 2,479 |
| `contained` | induced | 134,603 | 23,884 | 3 | 13 | 46 | 24,467 (1172) | 292 |
| `equivalent` | restrict | 226,162 | 20,217 | 2 | 6 | 22 | 275 (141411) | 559 |
| `equivalent` | induced | 228,323 | 20,021 | 2 | 6 | 21 | 275 (141411) | 226 |
| `same_gene` | either | 72,210 | 16,146 | 7 | 32 | 93 | 1,098 (1857) | 200–262 |
| `shared_reads` | restrict | 83,249 | 28,564 | 3 | 16 | 58 | 26,631 (1172) | 417 |
| `shared_reads` | induced | 87,010 | 28,300 | 3 | 15 | 58 | 25,752 (1172) | 309 |
| `same_protein` | either | 195,555 | 28,318 | 3 | 7 | 24 | 199 (11510) | 225–254 |
| `protein_homology` | either | 207,997 | 18,882 | 2 | 8 | 36 | 1,314 (1430) | 245–363 |
| the protein family (`same_gene` + `protein_homology` + `same_protein`) | either | 47,734 | 14,484 | 5 | 27 | 99 | 81,819 (1172) | 217–225 |

- **The modes differ only where a layer reaches below the scope.** `same_gene`, `same_protein` and `protein_homology` were built on clusters of at least two reads, so restricting and inducing give the same groups. `contained`, `equivalent` and `shared_reads` have edges through clusters of one read, which `restrict` follows and `induced` does not: `contained`'s largest group is 62,187 clusters restricted and 24,467 induced.
- **Three groupings are hairballs** around cluster 1172 (Prm2, 50,149 reads): `contained` (24,467–62,187), `shared_reads` (25,752–26,631) and the protein family (81,819). The family's largest is made by `same_gene`: on their own, the protein layers' largest is 2,124 (PR3a's report). §10 named this risk. A group list shows such a group as one row, and a page of it holds its 1,000 deepest, so nothing breaks; but the grouping says little there. Edge filters or `mergeable` only are the user's tools.
- Every grouping takes under 0.6 s, except `contained` restricted (2.5 s, 4.8M edges).

**Pages of every gene** (`survey-explore-pages.py`: the 16,146 genes of `same_gene` with at least two clusters in scope, each snapshotted and paged on its deepest cluster):

| Clusters in the gene | Genes | Members | Aligned | p50 / p95 ms |
|---|---|---|---|---|
| 2–4 | 5,233 | 14,691 | 84.6 % | 24 / 29 |
| 5–19 | 7,694 | 76,475 | 79.8 % | 27 / 39 |
| 20–99 | 3,083 | 113,654 | 83.6 % | 42 / 85 |
| 100–299 | 130 | 18,237 | 91.4 % | 113 / 234 |
| 300–1,098 | 6 | 3,316 | 93.5 % | 294 / 1,138 |
| all | 16,146 | 226,373 | 83.2 % | 26 / 57 |

- 6,884 genes have every member aligned. One gene (1857, *Gm26917*, 1,098 clusters) is past the cap: its page holds 1,000.
- The members not aligned are 30,054 placed on less than half the shorter sequence and 8,050 with no alignment to the frame. None failed to be read.

**The genes with the most unaligned members, looked at by hand.** Of the 25, each was a gene whose deepest cluster is a short part of a long transcript: *Lpin1*'s frame is 971 nt among members up to 5.4 kb, *Sycp2*'s 1,003 nt, *Nipbl*'s 2.1 kb. Its members from elsewhere in the gene do not overlap it, and the placement guard refuses them, as it should: a pairwise row cannot show where two sequences that do not overlap sit on the gene. Framing the same members another way, by `align_group`:

Across all 16,146 genes (each framed three ways on the same members, at most 1,000):

| Frame | Members aligned | Genes with every member aligned |
|---|---|---|
| the deepest (the default) | 188,269 of 226,373 (83.2 %) | 6,884 |
| the longest | 174,534 (77.1 %) | 6,986 |
| the longest of at least 10 reads | 188,624 (83.3 %) | 6,964 |
| the best of the three, gene by gene | 198,965 (87.9 %) | |

So no other default is better. The longest is better in 2,818 genes and worse in 3,183: a long cluster of few reads is often a read-through or a chimera (*Gm26917*'s longest is 14,962 nt, of 3 reads). For a few genes:

| Gene | Members | On its deepest | On its longest | The unaligned, framed on their own deepest |
|---|---|---|---|---|
| *Lpin1* | 69 | 6 | 67 | 53 of 63 |
| *Eif4e* | 184 | 96 | 160 | 77 of 88 |
| *Sycp2* | 77 | 19 | 62 | 25 of 58 |
| *Nipbl* | 133 | 63 | 53 | 17 of 70 |
| *Setx* | 84 | 25 | 38 | 21 of 59 |
| *Gm26917* | 1,098 | 856 of 1,000 | 755 (a 14,962 nt cluster of 3 reads) | 100 of 159 |

- Where the longest member spans the gene (*Lpin1*, *Eif4e*, *Sycp2*), it frames most of the gene. Where the fragments tile a gene longer than any member (*Nipbl*, *Setx*), no one frame holds them; that is what a genome frame (PR3b) is for.
- *Eif4e*'s unaligned members fall in two length classes (about 670 and 1,665 nt) that align to each other: another 3′ end, read as another region.
- The deepest stays the default. The frame is the user's to change: *Page of its gene* frames on the cluster it is opened from, so a page of a long gene is opened from its long member. A control to reframe an open page is a small later step, if wanted.

**The saved view's lifecycle** (on copies of the atlas under a work directory, the original only read; a sessions home of its own):
1. **Saved:** a filter naming a selection (`index.n_reads >= 5 and in set deep`), the grouping `fam` (`same_gene` + `protein_homology`) with its size as a column, two selections (*tubs*, 2,219 ids in the TOML; *deep*, 282,535 in a sidecar), the open cluster 1172, and the page of its gene (480 members, 473 aligned), with the colour and label encodings.
2. **Reopened after a server restart:** nothing damaged, both selections held again (the sidecar's 282,535 ids), the query giving its 126,131 rows, the same page instance.
3. **An annotation-only revision published since** (`derive_atlas` over the copy; the eggNOG sets and the `protein_homology` layer dropped). On the same atlas the view's revision is still there, so it reopens exactly on it, as §3.1 says, with nothing to report.
4. **On a copy that holds only the new revision**, the restored view in headless Chrome reported: `revision 20261213 is not available: opened on 20261216`, `stage annotation differs (85bed403 → 3a53d2c5)`, `left out: grouping fam (no layer protein_homology here)`, `left out: column feature.annotation.eggnog.name__preferred_name`, `left out: column query.grouping.fam.size`, `left out: the label by feature.annotation.eggnog.name__preferred_name`. The list showed its 126,131 clusters, the selections and the open cluster were kept, and the page opened again on its members.

**Client-visible latency** (headless Chrome over the DevTools protocol, request to first paint of the list's rows): ten filters typed one after the other on a warm server. The first took 888 ms (its columns cold); the next nine 66–134 ms, against the budget of 600. The first list after the page loads, in a cold process, took 3.1 s.

**Defects found by P9 and fixed:**
- **Memory not given back** after evictions (above).
- **A restored view kept an encoding by a column the revision lacks.** The page then offered to order by it. Now it is left out and said, with a test.
- **The page's note said "480 clusters aligned … 7 not aligned"** for 473 of 480. It now reads "480 clusters on cluster 1172's frame: 473 aligned, 7 not".
- **A stale bundle.** `viz/static/` is built, not tracked, and the bundle there predated P8, so a restored view did not reopen its page until it was rebuilt. Nothing in the code was wrong; the bundle is now rebuilt.

**Tests:** two in `test_viz_explore_budget.py` (memory given back once enough is evicted, and not before; `give_back` runs here), one in `view.test.ts` (an encoding left out), and `page.test.ts`'s wording. Frontend: 506 tests in 37 files.

## 8. Budgets (em_261116, this workstation; p95 unless stated)

| What | Budget |
|---|---|
| a list window (200 rows, 20 columns), warm columns, uncached query | ≤ 400 ms |
| the same, cached permutation | ≤ 60 ms |
| the same, warm process, cold columns (first use of 5 feature columns) | ≤ 2 s |
| a grouping of `same_gene` + `protein_homology`, uncached | ≤ 1.5 s |
| opening a 200-member page instance (FASTA present) | ≤ 1 s |
| opening a 1,000-member page instance | ≤ 2.5 s |
| four concurrent clients, warm, uncached | p95 ≤ 2× the single-client figure |
| the server's memory with every feature column loaded and 16 cached queries | Explore's held objects within the default budget (4 GB); the process about 0.8 GB more (revised at gate 2, §7) |
| client-visible latency (request to first paint), list window | ≤ 600 ms |

A budget missed is reported in P9 with what was done about it. Measured: P9's report (§7).

## 9. P9: what is reported on em_261116

- The budgets of §8, measured by the P0 workload.
- The feature table's memory, plain and encoded.
- Groupings: for each layer and the protein-family union, in both scope modes on one representative scope, the number of groups, the size distribution and the largest.
- Pages: for the 16,146 genes with ≥ 2 clusters, how many members align to their deepest cluster, the time per instance, and the genes with the most unaligned members, looked at by hand.
- A saved view of a filter, a grouping, two selections (one in a sidecar) and an open page, reopened after a server restart; then reopened on an annotation-only revision published since.

All reported in P9's report (§7).

## 10. Risks

- **Strings dominate memory.** If P0's gate fails, plain columns on demand and a larger budget are the fallback, decided before P2.
- **Pairwise rows are not a multiple alignment.** If that misleads in practice, a progressive alignment on the frame is a later step.
- **Hairball components.** `contained` makes groups no page can draw. The instance cap and the report are the answer here; a better grouping (edge filters, `mergeable` only) is the user's to choose.
- **The truth table surprises.** `x != v` against `not (x = v)` is the classic trap. The help, the echoed canonical filter, and the builder (which writes state terms explicitly) are the defences.
- **Installations before PR4** can rewrite a schema-3 session and drop its view. This is noted. The guard added here protects later schemas.
- **The table widget is a component of its own.** Its interface is kept minimal, and grouped display is gated in P0.

## 11. For the PI

Codex agreed with revision 1's proposal on each of the first six questions. Revision 2 keeps them, and adds two that its answers raised.

1. **Sample metadata types.** Declared in the header (`age:int`), or inferred? *Proposed and seconded: declared.*
2. **The filter grammar.** Text plus a builder that writes it, or a builder only? *Proposed and seconded: both, one canonical text.*
3. **Large selections in saved views.** Sidecars, or a cap? *Proposed and seconded: sidecars, published as in §3.11.*
4. **Condition summaries.** Descriptive only, or also a log2 ratio of mean CPM labelled untested? *Proposed and seconded: descriptive only in PR4.*
5. **The page's frame.** The deepest cluster, the longest, or one with a complete ORF? *Proposed and seconded: the deepest, any member on request.*
6. **Order.** PR4 before PR3b, with genome-frame pages after PR3b? *Proposed and seconded: yes.*
7. **Metadata on a rebuild** (§3.2). Should a rebuild with a changed sample base stop (proposed), or rebuild without the metadata and warn?
8. **Default scope mode** (§3.5). `restrict` (whole-graph components, shown within the scope; proposed), or `induced`?

## 12. Revision 1's review (Codex, 2026-12-14)

Each finding was checked before it was answered. The code facts are in §1:
- cluster ids are positional;
- the samples stage is keyed by its bundle's files, and a rebuild re-finds the demux bundle;
- `--demux-dir` overrides an atlas's names;
- PyArrow 22 lacks substring and prefix kernels for dictionaries, and its multi-key table sort fails on them;
- the save endpoints forward fixed fields;
- `nullable_when_hit` exists;
- `fasta/` is optional.

| Finding | Answer |
|---|---|
| P1-1. Cluster ids are not identity across revisions | The population digest (§3.1); everything id-bearing carries it; three restore cases; reconciliation by consensus digest; a re-finalized fixture twin |
| P1-2. Filter sets had undefined dependency and snapshot semantics | Every selection is a snapshot with its provenance query; refresh shows additions and removals; no live selections, so no cycles (§3.6) |
| P1-3. Cache keys omitted dynamic inputs | One query model whose identity covers each reference resolved: selection membership digests, grouping definition digests, quantity definitions, the semantics version (§3.3) |
| P1-4. Sample metadata could be lost or misattached | One bundle per revision, keyed by its files; the base bundle's digest recorded; preservation on rebuild, stopping when the base changed; the atlas authoritative over `--demux-dir` (§3.2) |
| P1-5. The hit gate broke state and reason filters; nulls were undefined | Column roles; a two-valued truth table with the gate only on feature values; nullable hits defined; the oracle implements the table (§3.4) |
| P1-6. Restricting star layers changed their meaning | Layer families (`relation`, `equivalence` by class key); two scope modes, `restrict` and `induced`, with equivalence classes rebuilt over in-scope members (§3.5) |
| P1-7. The sidecar had no consistency or ownership contract | Immutable generation-named sidecars, the TOML published last, a lock and compare-and-swap, recovery and cleanup rules, kill tests at each step (§3.11) |
| P2-1. Dictionary encoding against PyArrow's kernels | Reproduced. Dictionary-level evaluation and rank-key sorts, measured (14 ms substring, 186 ms sort). P0's gate checks identity of results and concurrent memory |
| P2-2. Caches unbounded | One process-wide byte-bounded LRU over every derived object, with requests holding references, single flight, two heavy computations at once and cancellation (§3.3.2) |
| P2-3. Quantities lacked missing-data and denominator rules | A missing-data table, exact int64 counts, defined denominators and a worked fixture as the contract (§3.8) |
| P2-4. `atlas_samples` changed its contract | Unchanged; `atlas_sample_bundle` added |
| P2-5. The catalogue conflated meanings; ids from user text; int64 and binary | `id`, `label`, `role`, `owner` and `provenance` separated; ids from structured parts; exact int64 and hex binary on the wire; no units parsed from text (§3.3.1) |
| P2-6. Unicode in a header | Reproduced in principle (Starlette encodes headers as Latin-1). The normalized query travels in Arrow schema metadata, and headers are bounded ASCII |
| P2-7. Set transport underspecified | Selections uploaded once as handles (membership digests), 409 and re-upload after eviction, empty selections valid (§3.6) |
| P2-8. Group-by against paging | Two-level lists: groups paged, members a list per group (§3.3.4), prototyped in P0 |
| P2-9. Page caps and paging contradicted each other | Page instances fixed at open; separate limits for members, workload and rows; the frame chosen from the whole source and drawn on every window; coverage labelled as the instance's (§3.7) |
| P2-10. The event wire was not lossless | Half-open coordinates, orientation, insertions strictly inside the span, overhang against clip by position, bases carried; the decoder test uses only the frame and the wire |
| P2-11. Optional atlas parts assumed present | The capability table (§3.9); pages fall back to `sequences.parquet` without `fasta/` |
| P2-12. Saved views needed more than the cache | The full lifecycle through the endpoints, `[view]` with its own version, schema 3, the newer-schema guard (§3.11) |
| P3-1. Lexical rules | Specified, with canonical serialization (§3.4) |
| P3-2. Bounds on nesting | Depth 16 and 256 nodes, separately from length |
| P3-3. Directed layers | Weak connectivity, with an oracle on the same undirected edges |
| P3-4. Similarity order | Identity to the frame over the span, partial and unaligned members placed after (§3.7) |
| P3-5. The bus as linking alone | One state owner with versioned snapshots; the bus announces; stale responses dropped by query identity (§3.10) |
| P3-6. The atlas plan's ordering statements | Reconciled there: PR3a ran before PR3b, PR4 goes before PR3b, and genome-frame pages wait for PR3b; the 2026-12-11 order is marked as superseded where it stands |
| §4.4. Request-path performance | P0's combined workload in five states, p50 and p95, with the budgets of §8 confirmed there |

## 13. The implementation's review (Codex, 2026-12-17)

A review of the whole branch against `main` (`9656a8b`) found nine defects: five it had found once before and four new. Each was reproduced first. Each is fixed with a test that fails on `9656a8b` and passes on the fix; the failures were run on `9656a8b`'s own modules.

| Finding | Fix | Test |
|---|---|---|
| P1. Two heavy computations holding both slots waited on a computation a third request had claimed before it waited for a slot: a deadlock. It extends to light computations that need heavy ones (an adjacency needing its layer) | A request takes its slot before it claims a computation. A thread already making something never waits for a slot, since others may be waiting on what it makes (`budget.py`, §3.3.2) | `test_viz_explore_budget.py`: both orders, under barriers with a deadline; the waiting request claims nothing |
| P1. A snapshot whose ids equal a held selection's took that selection's provenance, so it would refresh another query | The held entry is the membership, with no provenance. Each operation's answer carries its own (`selections.hold`) | `test_viz_explore_selections.py`: equal ids by `< 5` and `<= 4` in both orders, a hand selection, an operation and refreshes |
| P2. A snapshot ordered by an aggregate could not be refreshed (422) | A snapshot records only what decides its rows: filter, groupings, selections, and the grouping by with a group's key (`query.membership`). Refresh reads a provenance through the same function, so ones recorded before refresh too | `test_viz_explore_selections.py`: an aggregate-ordered snapshot, and its provenance in the old form |
| P2. A restored grouping kept a scope naming a selection not restored | Restoration settles its query with the server: a new route, `POST …/query/check`, resolves a query and computes nothing. Whatever part it refuses is left out by the field it names, with what depends on it, and said (`view.settleQuery`) | `view.test.ts`: a damaged selection and one of other clusters |
| P2. A restored filter could name a grouping or a column the revision lacks | The same settling | `view.test.ts`: a filter on a grouping left out and on a missing feature column. Every restored query is sent to the check route |
| P2. Taking a column off a grouped list kept a group order by it (422) | The state keeps a group order to the group fields and the columns it aggregates, as the server resolves it (`state.fitGroupSort`), on every change | `explore.test.ts`: the column taken off, the request accepted by the check route |
| P2. A saved-view read could load the sidecars of a generation an overwrite had just swept | A read holds the slug's lock shared over the TOML and its sidecars (`cache.reading`). The layout PATCH rewrites only the generation it read (409 otherwise) | `test_viz_explore_views.py`: a read paused between the TOML and its sidecars while an overwrite waits; a PATCH racing an overwrite |
| P2. The neighbours renderer read the route's list of layers as an object by name | One wire: a list of layer records. The client's type and renderer follow it, and the test reads the route's own answer (`__fixtures__/data/neighbours.json`, built through the route and held by the drift test) | `explore.test.ts` on the fixture |
| P3. One non-ASCII FASTA name made every lookup fail | Names are compared as UTF-8 bytes on both sides (`core.io.faidx`) | `test_core_io_faidx.py`: mixed names, single and batch, missing |

Behind three of them is one pattern: each path that changed a query had its own idea of a valid query. There are now two judges, and nothing else decides:
- the server's resolver decides what a query may hold (directly, or through `/query/check`);
- `query.membership` decides what a snapshot records.

## 14. The re-review (Codex, 2026-12-17)

Codex reviewed the branch again at `9aaf4e9`, the §13 fixes included. It confirmed all nine as fixed, and found ten defects: three P1 and seven P2. Four of them it had posted on the PR against `579b635`. Each is fixed with a test that fails on `9aaf4e9` and passes on the fix; the failures were run on `9aaf4e9`'s own modules.

| Finding | Fix | Test |
|---|---|---|
| P1. A metadata level's column id was its place in the TSV's first-appearance order, so `…genotype.0.fraction` was WT's fraction in one file and KO's in the same assignments reordered: a saved filter, sort or snapshot kept its id and changed its meaning | A level's id part is its typed value (`quant.level_token`: `true`/`false`, `v-<value>`, or `h-<BLAKE2b-64>`), its place only the catalogue's display order. A positional id of before names no column and is refused, so a restored view leaves it out and says so; none was ever published | `test_viz_explore.py`: the same assignments with the TSV's rows reversed give identical ids and values; a level added and one removed leave the others' ids; a positional id is a 422; the tokens |
| P1. The quantity matrix was pinned, which admits past the budget: one quantity column left no room for any other query until the source closed | The matrix is an entry like any derived object: made under the request's lease (single flight, a heavy slot), refused beforehand by its estimate (the matrix and the table read to build it), evicted when nothing holds it. CPM is computed for the columns asked, not as a copy of the matrix | `test_viz_explore.py`: a matrix past the budget is refused and an unrelated cold column then loads; a matrix that fits is let go when unheld and made again |
| P1. The deadlock fix let any thread making something run heavy work without a slot, so three light adjacencies loaded three cold layers at once with two slots | Only a thread holding a slot runs heavy work without waiting for one. A thread that waits on another's computation gives its slot back meanwhile and takes one again after, which keeps both the ceiling and the absence of deadlock (§3.3.2) | `test_viz_explore_budget.py`: three light computations each needing a heavy one, directly and through `Run.adjacency`, finish with at most two inside at once; the earlier deadlock tests assert the ceiling too; a heavy computation waiting on a light one that needs the only slot |
| P2. A snapshot whose canonical filter passed 2,000 characters (ids for aliases, every parenthesis) could not be refreshed | A filter is parsed up to the canonical bound (8,000) and accepted past 2,000 only when it is its own canonical form; the same for a grouping's scope and edge filters (`filter.compile_filter`) | `test_viz_explore_selections.py`: a 100-predicate filter, a long scope and edge filter, each recorded past 2,000 and refreshed; a written filter past 2,000 still refused |
| P2. "No groups" or a column after a layer grouping dropped the grouping a filter used, and the next query was refused | What the list is grouped by is apart from the definitions the query holds: one the filter, a column or the sort uses is kept, a new one never takes the name of one in use, one used by nothing is dropped (`state.applyGrouping`) | `explore.test.ts`: no groups, another definition, a column and back, each sent and accepted by the check route |
| P2. A page opened from a selection named no revision, so it opened the latest | The selection's page carries the list's revision, as the gene's page and a restored one do | `TranscriptomeBrowser.test.ts`: the page request names the list's revision |
| P2. A cached page answered with the first source's size and omissions: its id does not record its source | The tables are shared by the instance; its description is made for each request from that request's instance (`pages.page_meta`) | `test_viz_explore_pages.py`: 40 clusters then the 10 kept, then the 40 again |
| P2. A stale save after a delete made the view again, and a slug saved again reused the deleted file's generations | An overwrite naming a generation of a file not there is a 409; a delete records the slug's generation (`.generations/<slug>`) and a slug saved again goes on from it. The layout PATCH is covered by the same check | `test_viz_explore_views.py`: a stale save after a delete, generations across a delete and a recreate, a PATCH racing a delete |
| P2. Restoration cleared a filter whose string literal read like a selection (`contains "in set s1"`) | The regular-expression scan is gone: the server's check, which parses, is the only judge; selections of other clusters are not sent, so a filter on one is refused and cleared, and said | `view.test.ts`: such a filter restored intact; a filter on a selection of other clusters cleared by the check |
| P2. A page's alignment ran outside the budget: every cold request aligned at once, the same page as often as asked, in a cache bounded by count | The alignment is a heavy budget computation keyed by the page (single flight, the slots, cancellation, counted by size); the table route reads it under a lease, a page the budget let go a 404 `page_unknown` | `test_viz_explore_pages.py`: four requests for two pages with one slot align twice, one at a time; a page the budget let go opens again |

One pattern runs through several of them, as Codex put it: computational identity mixed with what a request means. The fixes keep them apart, as §13 did for selections:
- a page's tables are its instance's, and what it says of its source is the request's;
- a level is its value, not its place;
- a grouping's definition is not what the list is grouped by.
