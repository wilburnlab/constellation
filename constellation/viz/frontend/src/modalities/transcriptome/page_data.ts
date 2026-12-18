// A constellation page's tables decoded (docs/plans/explore-v2.md §3.7):
// the frame's sequence and, per member, its span on the frame, its
// departures, its insertions and what lies beyond each end — every aligned
// member a row of an engine/matrix over the frame's columns. Pure, so the
// decoding and the orders are tested without a browser.

import type { Table } from 'apache-arrow';
import { END_CLIP, END_NONE, END_OVERHANG, type MatrixData } from '../../engine/matrix/model';
import type { PageMeta } from './explore/types';

export interface PageRow {
  /** Ids as strings: content ids pass 2^53. */
  clusterId: string;
  spanLo: number;
  spanHi: number;
  end5Kind: number;
  end5Length: number;
  end3Kind: number;
  end3Length: number;
  nSubstitutions: number;
  nDeleted: number;
  nInserted: number;
  identity: number | null;
  aligned: boolean;
  reason: string | null;
  /** The whole sequence of a member that did not align. */
  sequence: string | null;
}

export interface PageData {
  meta: PageMeta;
  /** In the server's (similarity) order; row `i` is matrix row `i`. */
  rows: PageRow[];
  matrix: MatrixData;
}

const END_KIND: Record<string, number> = { none: END_NONE, overhang: END_OVERHANG, clip: END_CLIP };
const ALLELE_OF: Record<string, number> = { A: 0, C: 1, G: 2, T: 3, N: 5 };

function col<T>(t: Table, name: string): (i: number) => T {
  const c = t.getChild(name);
  if (!c) throw new Error(`a page's table has no column ${name}`);
  return (i) => c.get(i) as T;
}

function num(v: unknown): number {
  return typeof v === 'bigint' ? Number(v) : Number(v);
}

export function decodePage(meta: PageMeta, rows: Table, departures: Table, insertions: Table): PageData {
  const n = rows.numRows;
  const id = col<bigint | number>(rows, 'cluster_id');
  const lo = col<number>(rows, 'span_lo');
  const hi = col<number>(rows, 'span_hi');
  const k5 = col<string>(rows, 'end5_kind');
  const b5 = col<string | null>(rows, 'end5_bases');
  const k3 = col<string>(rows, 'end3_kind');
  const b3 = col<string | null>(rows, 'end3_bases');
  const sub = col<number>(rows, 'n_substitutions');
  const del = col<number>(rows, 'n_deleted');
  const ins = col<number>(rows, 'n_inserted');
  const ident = col<number | null>(rows, 'identity');
  const aligned = col<boolean>(rows, 'aligned');
  const reason = col<string | null>(rows, 'reason');
  const seq = col<string | null>(rows, 'sequence');
  const out: PageRow[] = [];
  const m: MatrixData = {
    nRows: n,
    nCols: meta.frame_length,
    spanLo: new Int32Array(n),
    spanHi: new Int32Array(n),
    depRow: new Int32Array(departures.numRows),
    depCol: new Int32Array(departures.numRows),
    depAllele: new Int8Array(departures.numRows),
    insRow: new Int32Array(insertions.numRows),
    insBefore: new Int32Array(insertions.numRows),
    insLength: new Int32Array(insertions.numRows),
    refAllele: Int8Array.from(meta.frame_sequence, (c) => ALLELE_OF[c.toUpperCase()] ?? 5),
    end5Kind: new Int8Array(n),
    end5Length: new Int32Array(n),
    end3Kind: new Int8Array(n),
    end3Length: new Int32Array(n),
  };
  for (let i = 0; i < n; i += 1) {
    const isAligned = Boolean(aligned(i));
    const row: PageRow = {
      clusterId: String(id(i)),
      spanLo: isAligned ? num(lo(i)) : -1,
      spanHi: isAligned ? num(hi(i)) : -1,
      end5Kind: isAligned ? (END_KIND[k5(i)] ?? END_NONE) : END_NONE,
      end5Length: (b5(i) ?? '').length,
      end3Kind: isAligned ? (END_KIND[k3(i)] ?? END_NONE) : END_NONE,
      end3Length: (b3(i) ?? '').length,
      nSubstitutions: num(sub(i)),
      nDeleted: num(del(i)),
      nInserted: num(ins(i)),
      identity: ident(i) === null ? null : num(ident(i)),
      aligned: isAligned,
      reason: reason(i),
      sequence: seq(i),
    };
    out.push(row);
    m.spanLo[i] = row.spanLo;
    m.spanHi[i] = row.spanHi;
    m.end5Kind![i] = row.end5Kind;
    m.end5Length![i] = row.end5Length;
    m.end3Kind![i] = row.end3Kind;
    m.end3Length![i] = row.end3Length;
  }
  const dr = col<number>(departures, 'read_idx');
  const dc = col<number>(departures, 'col');
  const da = col<number>(departures, 'allele');
  for (let k = 0; k < departures.numRows; k += 1) {
    m.depRow[k] = num(dr(k));
    m.depCol[k] = num(dc(k));
    m.depAllele[k] = num(da(k));
  }
  const ir = col<number>(insertions, 'read_idx');
  const ib = col<number>(insertions, 'before_col');
  const il = col<number>(insertions, 'length');
  for (let k = 0; k < insertions.numRows; k += 1) {
    m.insRow[k] = num(ir(k));
    m.insBefore[k] = num(ib(k));
    m.insLength[k] = num(il(k));
  }
  return { meta, rows: out, matrix: m };
}

export type PageOrder = 'similarity' | 'start' | 'value';

/** The aligned rows in display order: the server's similarity order; by
 *  where each starts on the frame (then its end); or by a value per
 *  cluster (a catalogue column, nulls last, ties in similarity order). An
 *  unaligned member is not drawn. */
export function pageOrder(
  data: PageData,
  by: PageOrder,
  values?: Map<string, number | null>,
  descending = true,
): Int32Array {
  const shown: number[] = [];
  data.rows.forEach((r, i) => {
    if (r.aligned) shown.push(i);
  });
  if (by === 'start') {
    shown.sort((a, b) => data.rows[a].spanLo - data.rows[b].spanLo || data.rows[a].spanHi - data.rows[b].spanHi || a - b);
  } else if (by === 'value' && values) {
    const v = (i: number) => values.get(data.rows[i].clusterId) ?? null;
    shown.sort((a, b) => {
      const x = v(a);
      const y = v(b);
      if (x === null || y === null) return x === null ? (y === null ? a - b : 1) : -1;
      return (descending ? y - x : x - y) || a - b;
    });
  }
  return Int32Array.from(shown);
}

/** How many of the page's aligned members cover each frame column. */
export function pageCoverage(data: PageData): Int32Array {
  const n = data.matrix.nCols;
  const diff = new Int32Array(n + 1);
  for (const r of data.rows) {
    if (!r.aligned) continue;
    diff[Math.max(0, r.spanLo)] += 1;
    diff[Math.min(n, r.spanHi)] -= 1;
  }
  const out = new Int32Array(n);
  let run = 0;
  for (let j = 0; j < n; j += 1) {
    run += diff[j];
    out[j] = run;
  }
  return out;
}

/** The page's frame and source, in words. */
export function describePage(meta: PageMeta): string {
  const n = meta.n_members;
  const aligned = n - meta.n_unaligned;
  const parts = [
    `${n.toLocaleString('en-US')} cluster${n === 1 ? '' : 's'} on cluster ${meta.frame}'s frame: ` +
      (meta.n_unaligned > 0
        ? `${aligned.toLocaleString('en-US')} aligned, ${meta.n_unaligned.toLocaleString('en-US')} not (listed below)`
        : 'all aligned'),
  ];
  if (meta.left_out > 0) {
    parts.push(
      `the ${n.toLocaleString('en-US')} deepest of ${meta.n_source.toLocaleString('en-US')} (${meta.left_out.toLocaleString('en-US')} left out)`,
    );
  }
  return parts.join(' · ');
}
