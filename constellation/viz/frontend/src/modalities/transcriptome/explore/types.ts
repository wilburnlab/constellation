// Wire shapes of Explore's routes (docs/plans/explore-v2.md §3.3, §3.5,
// §3.6): the column catalogue, the query and its answer's metadata,
// selections and neighbourhoods.

export type Role = 'index' | 'feature_value' | 'feature_state' | 'feature_reason' | 'quantity' | 'grouping';

/** One column a query may name (§3.3.1). */
export interface CatalogueColumn {
  id: string;
  label: string;
  role: Role;
  owner: string;
  provenance: string | null;
  licence: string | null;
  /** int, float, string, bool, binary */
  type: string;
  /** id, count, length, category, label, flag, fraction, digest, … */
  kind: string;
  levels: string[] | null;
  units: string | null;
  description: string | null;
  feature_set: string | null;
  state_column: string | null;
  reducer: string | null;
  aliases?: string[];
  filterable: boolean;
  sortable: boolean;
}

export interface Capabilities {
  features: boolean;
  layers: string[];
  relations: boolean;
  samples: boolean;
  metadata: boolean;
  quantities: boolean;
  fasta: boolean;
  grouping_layers: string[];
}

export interface Catalogue {
  revision: string;
  population: string;
  semantics: number;
  n_rows: number;
  capabilities: Capabilities;
  columns: CatalogueColumn[];
  /** Each stage of the revision and its key (a restored view names those
   *  that differ). */
  stages?: Record<string, string>;
}

export type Direction = 'ascending' | 'descending';
export type SortSpec = Array<[string, Direction]>;

export interface LayerUse {
  name: string;
  filter?: string;
}

/** A grouping on request (§3.5). */
export interface GroupingDef {
  layers: Array<string | LayerUse>;
  scope?: string;
  mode?: 'restrict' | 'induced';
}

export interface SelectionRef {
  digest: string;
  population: string;
  count: number;
}

/** An Explore query as sent (§3.3). */
export interface QueryBody {
  revision?: string | null;
  population?: string | null;
  columns: string[];
  filter: string;
  sort: SortSpec;
  groupings?: Record<string, GroupingDef>;
  selections?: Record<string, SelectionRef>;
  group_by?: string | null;
  group_sort?: SortSpec;
  /** A group's key: the query restricted to that group's members. */
  group_key?: unknown;
  window: { offset: number; limit: number };
  semantics?: number;
}

export interface GroupingReport {
  digest: string;
  mode: string;
  groups: number;
  in_scope: number;
  largest: Array<{ id: number | string; size: number; reads: number }>;
  layers: Record<string, unknown>;
  notes: string[];
}

/** ``constellation.query`` of an answer's schema. */
export interface QueryMeta {
  query: Record<string, unknown>;
  id: string;
  rows_id: string;
  groups_id: string;
  filter: string;
  revision: string;
  population: string;
  total: number;
  kind: 'rows' | 'groups' | 'members';
  groupings: Record<string, GroupingReport>;
}

/** A refusal's body (``detail`` of a 4xx). */
export interface Refusal {
  error: string;
  field?: string;
  position?: number;
  length?: number;
  handle?: string;
  detail?: string;
}

/** A selection as the server describes it (``constellation.selection``). */
export interface SelectionInfo {
  selection: string;
  population: string;
  count: number;
  provenance: Record<string, unknown>;
  revision?: string;
}

/** What a refresh found, beside the snapshot it would replace. */
export interface RefreshDiff {
  by: 'id' | 'consensus_digest' | null;
  unavailable?: string;
  added?: number[];
  removed?: number[];
  n_added?: number;
  n_removed?: number;
  truncated?: boolean;
}

export interface NeighbourEdge {
  cluster_id: number | string;
  direction?: 'out' | 'in' | 'both' | 'member';
  weight?: number | null;
  attrs?: Record<string, unknown>;
}

export interface NeighbourLayer {
  /** The layer's name. */
  layer: string;
  family: 'relation' | 'equivalence';
  directed: boolean;
  total: number;
  edges?: NeighbourEdge[];
  truncated?: boolean;
  /** An equivalence layer: the class (its representative) and its members. */
  class?: number | string | null;
  members?: NeighbourEdge[];
}

/** `GET …/clusters/{id}/neighbours`: one record per layer, by name (the
 * server's `Run.neighbours`; `__fixtures__/data/neighbours.json` is the
 * route's own answer, held by a drift test). */
export interface Neighbours {
  cluster_id: number | string;
  revision: string;
  population?: string;
  layers: NeighbourLayer[];
}

/** An opened constellation page (docs/plans/explore-v2.md §3.7). */
export interface PageMeta {
  page: string;
  frame_kind: 'de_novo';
  revision: string;
  population: string;
  /** Ids above 2^53 come as strings. */
  frame: number | string;
  frame_sequence: string;
  frame_length: number;
  orf_start: number | null;
  orf_end: number | null;
  n_source: number;
  n_members: number;
  left_out: number;
  n_aligned: number;
  n_unaligned: number;
  sequence_source: 'fasta' | 'parquet';
  warnings: string[];
  /** The instance's members, held as a selection a query can name. */
  members: SelectionInfo;
}

export type PageTableName = 'rows' | 'departures' | 'insertions';
