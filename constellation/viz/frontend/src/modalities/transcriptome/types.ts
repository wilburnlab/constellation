// Wire shapes of the transcriptome modality's routes
// (viz/modalities/transcriptome/endpoints.py). Ids above 2^53 (content ids)
// arrive as strings in JSON; template ids, (round << 40) | row, stay below.

/** Explore reads an atlas's store (every member aligned afresh to its
 *  cluster's consensus); Inspect replays the run's M-step. */
export type Workspace = 'explore' | 'inspect';

/** What a run can serve: from its atlas's store, by replay of its rounds. */
export interface Capabilities {
  store: boolean;
  replay: boolean;
}

/** Where a cluster's M-step evidence came from (C6): it describes the parent
 *  template's sample in its last round, siblings included. */
export interface EvidenceProvenance {
  source_round: number;
  source_template_id: number | string;
  haplotype_id: number;
  n_assigned: number;
  n_members_used: number;
  subsample_fraction: number;
  replay_verified: boolean;
  /** `replay` exact; `replay+aligned` through an alignment (a rebuilt
   *  survivor); `aligned` the template's sequence aligned (fallback). */
  mapping: 'replay' | 'replay+aligned' | 'aligned';
  detail: string | null;
}

export interface RunInfo {
  key: string;
  label: string;
  /** The run directory; null for an atlas opened without its run. */
  path: string | null;
  /** Absent from a server before the atlas: replay only. */
  capabilities?: Capabilities;
  atlas?: { revision: string; path: string; round: number; contents: string[] } | null;
  atlas_dir?: string | null;
  finished: boolean;
  rounds: number[];
  n_clusters: number;
  n_reads: number;
  has_cluster_nodes: boolean;
  has_mstep_record: boolean;
  has_compact_evidence: boolean;
  has_round_params: boolean;
  /** Sample id → name; empty when the demultiplexing output was not found. */
  samples: Record<string, string>;
  demux_dir: string | null;
}

export interface SampleCount {
  sample_id: number | null;
  sample: string | null;
  count: number;
  tpm: number | null;
}

export interface ClusterDetail {
  cluster_id: number;
  n_reads: number;
  n_unique_sequences: number | null;
  orf_start: number | null;
  orf_end: number | null;
  length: number;
  protein_length: number;
  round: number | null;
  parent_template_id: number | null;
  haplotype_id: number | null;
  node_template_id: number | null;
  rebuilt: boolean | null;
  n_absorbed: number | null;
  consensus_content_id: string | number | null;
  protein_content_id: string | number | null;
  protein: string | null;
  samples: SampleCount[];
  /** From an atlas: the store's account of the cluster's members. */
  source?: 'store';
  revision?: string;
  n_placed?: number;
  n_admitted?: number;
  n_below_floor?: number;
  n_under_placed?: number;
  n_extent_refused?: number;
  n_unplaced?: number;
  median_aln_identity?: number | null;
  evidence_status?: string | null;
  evidence?: EvidenceProvenance | null;
}

export interface NodeCount {
  haplotype_id: number;
  n_reads: number;
}

/** What the support view is of. */
export type SupportTarget =
  | { kind: 'cluster'; clusterId: number }
  | { kind: 'template'; round: number; templateId: number };

/** `cluster` (a cluster's own node), `pooled`, or a haplotype id. */
export type NodeChoice = 'cluster' | 'pooled' | number;
export type Space = 'consensus' | 'frame';

/** What checked a support view's tables (wire v2). */
export interface Verification {
  /** `replay`: the M-step re-run and checked against the round;
   *  `content_id`: the stored consensus's content id checked at build. */
  kind: 'replay' | 'content_id';
  passed: boolean;
  detail: string[];
}

export interface SupportMeta {
  kind: 'node' | 'merged' | 'rebuilt' | 'template' | 'store';
  /** The wire's version (2 since the atlas). */
  wire?: number;
  /** Who made the tables: the EM's replay, or the atlas's stored fresh
   *  alignments. */
  source?: 'replay' | 'store';
  verification?: Verification;
  round: number;
  verified: boolean;
  mismatch: string[];
  warnings: string[];
  cluster_id?: number;
  haplotype_id?: number;
  template_id: number | null;
  params_source?: string;
  status?: string | null;
  n_reads: number;
  n_sampled: number;
  nodes: NodeCount[];
  n_absorbed_reads: number;
  reference: string;
  space: Space;
  consensus: string;
  n_columns: number;
  rows: Record<string, number>;
  /** From the store: the revision, and where the arcs came from. */
  revision?: string;
  n_folded_reads?: number;
  evidence?: EvidenceProvenance | null;
}

export const SUPPORT_TABLES = ['reads', 'departures', 'insertions', 'columns', 'arcs', 'differences'] as const;
export type SupportTableName = (typeof SUPPORT_TABLES)[number];

/** Candidate-column route, a mask (em/columns.py: ROUTE_ALLELIC = 1,
 *  ROUTE_COVERAGE = 2). */
export function routeName(route: number): string {
  if (route === 3) return 'allelic + coverage';
  if (route === 2) return 'coverage';
  if (route === 1) return 'allelic';
  return '—';
}

/** A template id is `(round << 40) | row`: the round whose E-step aligned
 *  reads to it, and its row among that round's templates. */
export const TEMPLATE_ROUND_UNIT = 2 ** 40;

export function templateRound(id: number): number {
  return Math.floor(id / TEMPLATE_ROUND_UNIT);
}

export function templateRow(id: number): number {
  return id % TEMPLATE_ROUND_UNIT;
}

export function templateIdOf(round: number, row: number): number {
  return round * TEMPLATE_ROUND_UNIT + row;
}

/** "round 12 · template #1234" — what a person can read of an id. */
export function templateLabel(id: number): string {
  return `round ${templateRound(id)} · template #${templateRow(id)}`;
}
