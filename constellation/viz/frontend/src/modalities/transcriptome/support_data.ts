// The support view's tables as arrays the drawing reads, and the row
// orders it shows them in. Pure: built from Arrow tables, tested apart from
// any DOM.
//
// Rows are reads, grouped by node, and within a node ordered by their
// *pattern* — their alleles at the template's candidate columns — then by
// where they start and how well they matched. Ordering by pattern is what
// makes covariance visible once rows are aggregated: reads that depart
// together sit together, so a split is a block.

import type { Table } from 'apache-arrow';
import { ALLELE_N, MatrixData, MatrixIndex, alleleAt, indexMatrix } from '../../engine/matrix/model';
import { type SupportMeta, templateLabel, templateRound } from './types';

/** `reads.placement` bits (atlas/wire.py): how a read sits on the
 *  consensus shown. */
export const PLACED = 1;
export const BELOW_FLOOR = 2;
export const UNDER_PLACED = 4;
export const EXTENT_REFUSED = 8;
export const EXTENT_UNJUDGED = 16;

/** `reads.role`: how a read came to be a member of the cluster. */
export const ROLE_OWN = 0;
export const ROLE_ABSORBED = 1;
export const ROLE_FOLDED = 2;

/** A departure allele that is none of ACGT-N (an IUPAC code, lower case):
 *  drawn as an N, its byte kept in `depBase`. */
export const ALLELE_OTHER = 6;

export interface ReadInfo {
  n: number;
  readRow: Int32Array;
  readId: (string | null)[];
  /** With the read id, the transcript window; null for an old corpus. */
  windowStart: (number | null)[];
  sampleId: (number | null)[];
  node: Int32Array;
  /** ROLE_OWN / ROLE_ABSORBED / ROLE_FOLDED. */
  role: Int8Array;
  /** The round node the read sat in, as a string (an int64 id), or null. */
  sourceNode: (string | null)[];
  /** PLACED and the failure bits, against the consensus shown. */
  placement: Uint8Array;
  floor: Float64Array;
  /** Identity to the consensus shown (matches over aligned length). */
  alnIdentity: Float64Array;
  /** The E-step's identity, to the round's template. */
  estepIdentity: Float64Array;
  quality: Float64Array;
  loglDelta: Float64Array;
  runnerUp: (string | null)[];
  runnerUpIdentity: Float64Array;
  runnerUpGap: Float64Array;
  /** The M-step's record (historical): voted in its PWM, folded, margin. */
  mstepSampled: (boolean | null)[];
  mstepFolded: (boolean | null)[];
  mstepMargin: Float64Array;
  clip5: Float64Array;
  clip3: Float64Array;
}

/** Why a listed read has no alignment to the consensus shown. */
export function notPlacedNote(reads: ReadInfo, r: number, source?: string): string {
  // The store aligns every member, own or joined: only the aligner can fail.
  if (source === 'store') return 'no alignment to this consensus: the read is kept whole';
  if (reads.role[r] === ROLE_ABSORBED) return 'merged in by the final merge: not aligned to this frame';
  if (reads.role[r] === ROLE_FOLDED) return 'folded in after the final rebuild: not aligned to this frame';
  return reads.mstepSampled[r] === false
    ? 'not in the PWM sample (beyond the member cap)'
    : 'not aligned to this frame';
}

/** `a` and `b` at the fewest decimals, from 4 to 7 (float32's), that
 *  tell them apart. */
export function apart(a: number, b: number): [string, string] {
  for (let d = 4; d < 7; d += 1) {
    const x = a.toFixed(d);
    const y = b.toFixed(d);
    if (x !== y) return [x, y];
  }
  return [a.toFixed(7), b.toFixed(7)];
}

/** The rules of the final stage a read failed, as a phrase, or null when it
 *  passed them all (or was never judged: replay judges nothing per read). */
export function flagNote(reads: ReadInfo, r: number): string | null {
  const p = reads.placement[r];
  if (!(p & PLACED)) return null;
  const why: string[] = [];
  if (p & BELOW_FLOOR) {
    const f = reads.floor[r];
    const id = reads.alnIdentity[r];
    // At least four places, and as many more as tell the two apart: they
    // are float32, and a read refused at 0.96996 read "0.970 < 0.970".
    const [a, b] = Number.isFinite(f) && Number.isFinite(id) ? apart(id, f) : ['', ''];
    why.push(a ? `below its identity floor (${a} < ${b})` : 'below its identity floor');
  }
  if (p & UNDER_PLACED) why.push('placed over less than half of the shorter of read and consensus');
  if (p & EXTENT_REFUSED) why.push('an end beyond the end tolerance');
  return why.length ? `refused by the final stage: ${why.join('; ')}` : null;
}

/** A read the final stage would not admit, or one with no alignment. */
export function isFlagged(reads: ReadInfo, r: number): boolean {
  const p = reads.placement[r];
  return !(p & PLACED) || (p & (BELOW_FLOOR | UNDER_PLACED | EXTENT_REFUSED)) !== 0;
}

/** A placed read whose extent nobody judged: the run had no end tolerance
 *  (one from before the extent rule), so "admitted" says nothing of its
 *  ends. */
export function extentUnjudged(reads: ReadInfo, r: number): boolean {
  const p = reads.placement[r];
  return (p & PLACED) !== 0 && (p & EXTENT_UNJUDGED) !== 0;
}

export const EXTENT_UNJUDGED_NOTE = 'extent not judged: the run had no end tolerance';

/** How many reads each flag marks: refused by a rule, not aligned at all,
 *  and placed with an extent nobody judged (of `placed` placed reads). */
export function countFlags(reads: ReadInfo): { refused: number; unplaced: number; unjudged: number; placed: number } {
  const out = { refused: 0, unplaced: 0, unjudged: 0, placed: 0 };
  for (let r = 0; r < reads.n; r += 1) {
    const p = reads.placement[r];
    if (!(p & PLACED)) {
      out.unplaced += 1;
      continue;
    }
    out.placed += 1;
    if (p & (BELOW_FLOOR | UNDER_PLACED | EXTENT_REFUSED)) out.refused += 1;
    if (p & EXTENT_UNJUDGED) out.unjudged += 1;
  }
  return out;
}

/** What the arcs and candidate columns are, when they came from the M-step
 *  (C6): the parent template's sample in its round, not these reads. */
export function evidenceLabel(meta: SupportMeta): string | null {
  const e = meta.evidence;
  if (!e) return null;
  // A template id names its own round (round 1's seeds are numbered by row).
  const id = Number(e.source_template_id);
  const tmpl = templateRound(id) === e.source_round ? templateLabel(id) : `round ${e.source_round}, template ${id}`;
  const sample =
    e.n_members_used < e.n_assigned
      ? `${e.n_members_used.toLocaleString('en-US')} of its ${e.n_assigned.toLocaleString('en-US')} reads`
      : `${e.n_assigned.toLocaleString('en-US')} reads`;
  const how = e.mapping === 'replay' ? '' : e.mapping === 'replay+aligned' ? ', mapped through an alignment' : ', mapped by aligning the template (its replay did not verify)';
  return `M-step evidence (${tmpl}, ${sample}${how})`;
}

/** What made a view's tables, for its export and legend (C6): the atlas's
 *  store (Explore, one revision) or a replay of the M-step (Inspect), and
 *  where the arcs and candidate columns came from. */
export function provenanceLabel(meta: SupportMeta): string {
  const made =
    meta.source === 'store'
      ? `Explore: the atlas${meta.revision ? ` (revision ${meta.revision})` : ''}, every member aligned afresh`
      : `Inspect: the M-step replayed${meta.verified === false ? ' (not verified)' : ''}`;
  const evidence = evidenceLabel(meta);
  return evidence ? `${made} · arcs and candidate columns: ${evidence}, not these reads` : made;
}

/** What the per-read identity is of, for the legend: the same column means
 *  the fresh alignment from the store and the departures in the frame shown
 *  under replay. */
export function identityNote(meta: SupportMeta): string {
  return meta.source === 'store'
    ? "identity to the cluster's consensus (its fresh alignment)"
    : 'identity to the consensus shown (its departures in this frame)';
}

/** The node a read was merged or folded in from, or null for its own. */
export function joinedFrom(reads: ReadInfo, r: number): string | null {
  return reads.role[r] === ROLE_OWN ? null : reads.sourceNode[r];
}

export interface ColumnInfo {
  n: number;
  col: Int32Array;
  frameCol: Int32Array;
  templateCol: Int32Array;
  refBase: Int8Array;
  depth: Float64Array;
  baseCov: Float64Array;
  major: Int8Array;
  minorFrac: Float64Array;
  eps: Float64Array;
  hpRun: Float64Array;
  candidate: Uint8Array;
  route: Int8Array;
  signature: Int32Array;
}

export interface ArcInfo {
  n: number;
  u: Int32Array;
  v: Int32Array;
  selfEdge: Uint8Array;
  n11: Float64Array;
  total: Float64Array;
  phi: Float64Array;
  logOdds: Float64Array;
  pValue: Float64Array;
}

export interface DifferenceInfo {
  n: number;
  frameCol: Int32Array;
  haplotypeId: Int32Array;
  allele: Int8Array;
}

export interface SupportData {
  meta: SupportMeta;
  reads: ReadInfo;
  columns: ColumnInfo;
  arcs: ArcInfo;
  differences: DifferenceInfo;
  matrix: MatrixData;
  index: MatrixIndex;
  /** Column (this space) of each frame column, -1 where it has none. */
  colOfFrame: Int32Array;
  /** Row of `columns` describing each column (this space), -1 for none. */
  columnRow: Int32Array;
  /** Departures that are none of ACGT-N: (row, col) key → the read's byte. */
  otherBytes: Map<number, number>;
}

// ── decoding ──────────────────────────────────────────────────────────

function nums(t: Table, name: string, fill = NaN): Float64Array {
  const v = t.getChild(name);
  const out = new Float64Array(t.numRows).fill(fill);
  if (!v) return out;
  for (let i = 0; i < t.numRows; i += 1) {
    const x = v.get(i);
    if (x !== null && x !== undefined) out[i] = Number(x);
  }
  return out;
}

function ints(t: Table, name: string, fill = -1): Int32Array {
  return Int32Array.from(nums(t, name, fill));
}

function int8s(t: Table, name: string, fill = -1): Int8Array {
  return Int8Array.from(nums(t, name, fill));
}

function bools(t: Table, name: string): Uint8Array {
  const v = t.getChild(name);
  const out = new Uint8Array(t.numRows);
  if (!v) return out;
  for (let i = 0; i < t.numRows; i += 1) out[i] = v.get(i) ? 1 : 0;
  return out;
}

function nullableBools(t: Table, name: string): (boolean | null)[] {
  const v = t.getChild(name);
  return Array.from({ length: t.numRows }, (_, i) => {
    const x = v?.get(i);
    return x === null || x === undefined ? null : Boolean(x);
  });
}

function strings(t: Table, name: string): (string | null)[] {
  const v = t.getChild(name);
  return Array.from({ length: t.numRows }, (_, i) => {
    const x = v?.get(i);
    return x === null || x === undefined ? null : String(x);
  });
}

function maybeNumbers(t: Table, name: string): (number | null)[] {
  const v = t.getChild(name);
  return Array.from({ length: t.numRows }, (_, i) => {
    const x = v?.get(i);
    return x === null || x === undefined ? null : Number(x);
  });
}

export function supportFromTables(meta: SupportMeta, tables: Record<string, Table>): SupportData {
  const r = tables.reads;
  const reads: ReadInfo = {
    n: r.numRows,
    readRow: ints(r, 'read_row'),
    readId: strings(r, 'read_id'),
    windowStart: maybeNumbers(r, 'window_start'),
    sampleId: maybeNumbers(r, 'sample_id'),
    node: ints(r, 'node', 0),
    role: int8s(r, 'role', ROLE_OWN),
    sourceNode: strings(r, 'source_node'),
    placement: Uint8Array.from(nums(r, 'placement', 0)),
    floor: nums(r, 'floor'),
    alnIdentity: nums(r, 'aln_identity'),
    estepIdentity: nums(r, 'estep_identity'),
    quality: nums(r, 'dorado_quality'),
    loglDelta: nums(r, 'logl_delta'),
    runnerUp: strings(r, 'runner_up_template_id'),
    runnerUpIdentity: nums(r, 'runner_up_identity'),
    runnerUpGap: nums(r, 'runner_up_logl_gap'),
    mstepSampled: nullableBools(r, 'mstep_sampled'),
    mstepFolded: nullableBools(r, 'mstep_folded'),
    mstepMargin: nums(r, 'mstep_margin'),
    clip5: nums(r, 'clip_5p'),
    clip3: nums(r, 'clip_3p'),
  };
  const c = tables.columns;
  const columns: ColumnInfo = {
    n: c.numRows,
    col: ints(c, 'col'),
    frameCol: ints(c, 'frame_col'),
    templateCol: ints(c, 'template_col'),
    refBase: int8s(c, 'ref_base'),
    depth: nums(c, 'depth', 0),
    baseCov: nums(c, 'base_cov', 0),
    major: int8s(c, 'major'),
    minorFrac: nums(c, 'minor_frac', 0),
    eps: nums(c, 'eps'),
    hpRun: nums(c, 'hp_run'),
    candidate: bools(c, 'candidate'),
    route: int8s(c, 'route'),
    signature: ints(c, 'signature'),
  };
  const a = tables.arcs;
  const arcs: ArcInfo = {
    n: a.numRows,
    u: ints(a, 'u_col'),
    v: ints(a, 'v_col'),
    selfEdge: bools(a, 'self_edge'),
    n11: nums(a, 'n11'),
    total: nums(a, 'n'),
    phi: nums(a, 'phi'),
    logOdds: nums(a, 'log_odds'),
    pValue: nums(a, 'p_value', 1),
  };
  const d = tables.differences;
  const differences: DifferenceInfo = {
    n: d.numRows,
    frameCol: ints(d, 'frame_col'),
    haplotypeId: ints(d, 'haplotype_id'),
    allele: int8s(d, 'allele'),
  };
  const nCols = meta.n_columns;
  const refAllele = new Int8Array(nCols).fill(-1);
  for (let i = 0; i < columns.n; i += 1) {
    const col = columns.col[i];
    if (col >= 0 && col < nCols) refAllele[col] = columns.refBase[i];
  }
  const columnRow = new Int32Array(nCols).fill(-1);
  for (let i = 0; i < columns.n; i += 1) {
    const col = columns.col[i];
    if (col >= 0 && col < nCols) columnRow[col] = i;
  }
  // A loop, not `Math.max(...cols)`: a spread passes every column as an
  // argument, and a long alignment exceeds the engine's argument limit.
  let maxFrame = 0;
  for (let i = 0; i < columns.n; i += 1) maxFrame = Math.max(maxFrame, columns.frameCol[i] + 1);
  const colOfFrame = new Int32Array(Math.max(maxFrame, 0)).fill(-1);
  for (let i = 0; i < columns.n; i += 1) colOfFrame[columns.frameCol[i]] = columns.col[i];

  const dep = tables.departures;
  const ins = tables.insertions;
  const depRow = ints(dep, 'read_idx');
  const depCol = ints(dep, 'col');
  const rawAllele = int8s(dep, 'allele');
  const depBases = nums(dep, 'base', 0);
  // Another byte (IUPAC, lower case) is drawn as an N; its byte is kept.
  const otherBytes = new Map<number, number>();
  for (let i = 0; i < dep.numRows; i += 1) {
    if (rawAllele[i] === ALLELE_OTHER) otherBytes.set(depRow[i] * (nCols + 1) + depCol[i], depBases[i]);
  }
  const depAllele = rawAllele.map((a) => (a === ALLELE_OTHER ? ALLELE_N : a));
  // The matrix draws interior insertions; clips and an unplaced read's
  // bases are the read's, not insertions into the consensus.
  const insKind = int8s(ins, 'kind', 0);
  const allInsRow = ints(ins, 'read_idx');
  const allInsBefore = ints(ins, 'before_col');
  const allInsLength = ints(ins, 'length', 0);
  const interior: number[] = [];
  for (let i = 0; i < ins.numRows; i += 1) if (insKind[i] === 0) interior.push(i);
  const pick = (a: Int32Array) => Int32Array.from(interior, (i) => a[i]);
  const matrix: MatrixData = {
    nRows: reads.n,
    nCols,
    spanLo: ints(r, 'span_lo'),
    spanHi: ints(r, 'span_hi'),
    depRow,
    depCol,
    depAllele,
    insRow: pick(allInsRow),
    insBefore: pick(allInsBefore),
    insLength: pick(allInsLength),
    refAllele,
  };
  return {
    meta,
    reads,
    columns,
    arcs,
    differences,
    matrix,
    index: indexMatrix(matrix),
    colOfFrame,
    columnRow,
    otherBytes,
  };
}

/** The read's own byte at a departure drawn as N for being none of ACGT-N
 *  (an IUPAC code, lower case), or null. */
export function otherByte(data: SupportData, row: number, col: number): string | null {
  const b = data.otherBytes.get(row * (data.matrix.nCols + 1) + col);
  return b === undefined ? null : String.fromCharCode(b);
}

// ── row order ─────────────────────────────────────────────────────────

/** A row's allele at a column for sorting: its allele, with uncovered
 *  (and unsampled) sorting after every allele. */
function sortAllele(index: MatrixIndex, row: number, col: number): number {
  const a = alleleAt(index, row, col);
  return a < 0 ? 99 : a;
}

function compareDefault(data: SupportData, pattern: number[][], a: number, b: number): number {
  const { reads, matrix } = data;
  if (reads.node[a] !== reads.node[b]) return reads.node[a] - reads.node[b];
  const sa = matrix.spanLo[a] < 0;
  const sb = matrix.spanLo[b] < 0;
  if (sa !== sb) return sa ? 1 : -1; // unsampled after sampled
  const pa = pattern[a];
  const pb = pattern[b];
  for (let k = 0; k < pa.length; k += 1) if (pa[k] !== pb[k]) return pa[k] - pb[k];
  if (matrix.spanLo[a] !== matrix.spanLo[b]) return matrix.spanLo[a] - matrix.spanLo[b];
  const ia = Number.isFinite(reads.alnIdentity[a]) ? reads.alnIdentity[a] : -1;
  const ib = Number.isFinite(reads.alnIdentity[b]) ? reads.alnIdentity[b] : -1;
  if (ia !== ib) return ib - ia;
  return a - b;
}

/** The candidate columns that carry a signature (else every candidate),
 *  in this space — what a row's pattern is read at. */
export function patternColumns(data: SupportData): number[] {
  const { columns } = data;
  const signed: number[] = [];
  const all: number[] = [];
  for (let i = 0; i < columns.n; i += 1) {
    if (!columns.candidate[i]) continue;
    all.push(columns.col[i]);
    if (columns.signature[i] >= 0) signed.push(columns.col[i]);
  }
  return signed.length ? signed : all;
}

/** Rows grouped by node, then by pattern, then start, then identity. */
export function defaultOrder(data: SupportData): Int32Array {
  const cols = patternColumns(data);
  const pattern = Array.from({ length: data.reads.n }, (_, r) =>
    cols.map((c) => sortAllele(data.index, r, c)),
  );
  const order = Array.from({ length: data.reads.n }, (_, i) => i);
  order.sort((a, b) => compareDefault(data, pattern, a, b));
  return Int32Array.from(order);
}

/** Rows sorted by their joint state at two columns (an arc's ends), then
 *  as {@link defaultOrder} — so the 2 x 2 an arc stands for is four blocks. */
export function orderByPair(data: SupportData, u: number, v: number): Int32Array {
  const cols = patternColumns(data);
  const pattern = Array.from({ length: data.reads.n }, (_, r) =>
    cols.map((c) => sortAllele(data.index, r, c)),
  );
  const joint = Array.from({ length: data.reads.n }, (_, r) => [
    sortAllele(data.index, r, u),
    sortAllele(data.index, r, v),
  ]);
  const order = Array.from({ length: data.reads.n }, (_, i) => i);
  order.sort((a, b) => {
    for (let k = 0; k < 2; k += 1) if (joint[a][k] !== joint[b][k]) return joint[a][k] - joint[b][k];
    return compareDefault(data, pattern, a, b);
  });
  return Int32Array.from(order);
}

/** The rows of one node, in `order`'s order. */
export function rowsOfNode(data: SupportData, order: Int32Array, node: number | null): Int32Array {
  if (node === null) return order;
  return order.filter((r) => data.reads.node[r] === node);
}

// ── comparison: only the columns where nodes differ ───────────────────

/** The columns (this space) where the template's nodes' consensus differ. */
export function differingColumns(data: SupportData): Int32Array {
  const out = new Set<number>();
  for (let i = 0; i < data.differences.n; i += 1) {
    const f = data.differences.frameCol[i];
    const c = f < data.colOfFrame.length ? data.colOfFrame[f] : -1;
    if (c >= 0) out.add(c);
  }
  return Int32Array.from([...out].sort((a, b) => a - b));
}

/** The matrix restricted to `cols` (ascending), renumbered 0..cols.length:
 *  a row's span is the selected columns inside it, its departures and the
 *  reference those at them. Insertions are dropped (no column between two
 *  selected ones is shown). */
export function restrictColumns(m: MatrixData, cols: Int32Array): MatrixData {
  const pos = new Map<number, number>();
  cols.forEach((c, i) => pos.set(c, i));
  const below = (v: number): number => {
    // number of selected columns < v
    let lo = 0;
    let hi = cols.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (cols[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const spanLo = new Int32Array(m.nRows);
  const spanHi = new Int32Array(m.nRows);
  for (let r = 0; r < m.nRows; r += 1) {
    if (m.spanLo[r] < 0) {
      spanLo[r] = -1;
      spanHi[r] = -1;
      continue;
    }
    const a = below(m.spanLo[r]);
    const b = below(m.spanHi[r]);
    spanLo[r] = a < b ? a : -1;
    spanHi[r] = a < b ? b : -1;
  }
  const depRow: number[] = [];
  const depCol: number[] = [];
  const depAllele: number[] = [];
  for (let i = 0; i < m.depRow.length; i += 1) {
    const p = pos.get(m.depCol[i]);
    if (p === undefined) continue;
    depRow.push(m.depRow[i]);
    depCol.push(p);
    depAllele.push(m.depAllele[i]);
  }
  return {
    nRows: m.nRows,
    nCols: cols.length,
    spanLo,
    spanHi,
    depRow: Int32Array.from(depRow),
    depCol: Int32Array.from(depCol),
    depAllele: Int8Array.from(depAllele),
    insRow: new Int32Array(0),
    insBefore: new Int32Array(0),
    insLength: new Int32Array(0),
    refAllele: m.refAllele ? Int8Array.from(cols, (c) => m.refAllele![c]) : undefined,
  };
}

/** Each read's departure count against the expected for its length at a
 *  per-base error rate — the noise-conformity check a node of one
 *  transcript should pass: reads hotter than thermal are candidate
 *  mis-assignments or unresolved variants.
 *
 *  An ambiguous base (allele 5, N) is no evidence either way: it is not
 *  counted as a departure, and its column leaves the span the expectation
 *  is taken over. A read with no comparable column is NaN (no indicator). */
export function departureExcess(data: SupportData, errorRate = 0.012): Float64Array {
  const { matrix, index } = data;
  const out = new Float64Array(matrix.nRows).fill(NaN);
  for (let r = 0; r < matrix.nRows; r += 1) {
    if (matrix.spanLo[r] < 0) continue;
    let ambiguous = 0;
    for (let i = index.depStart[r]; i < index.depStart[r + 1]; i += 1) {
      if (index.depAllele[i] === ALLELE_N) ambiguous += 1;
    }
    const comparable = matrix.spanHi[r] - matrix.spanLo[r] - ambiguous;
    if (comparable <= 0) continue;
    const observed = index.depStart[r + 1] - index.depStart[r] - ambiguous;
    out[r] = observed / Math.max(1e-9, comparable * errorRate);
  }
  return out;
}
