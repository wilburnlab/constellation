// What a column means, drawn (docs/plans/explore-v2.md §4): states as a
// coloured chip with the reason in its tooltip, flags as glyphs, numbers in
// their units, ids exactly; and the palettes of colour by a column (a
// categorical one for categories and labels, a sequential one for numbers,
// a fixed one for states).

import type { ColumnSpec, RowView } from '../../../widgets/table/types';
import { plainValue } from '../../../widgets/table/DataTable';
import type { Catalogue, CatalogueColumn } from './types';

/** The browser's sample colours, extended (categories, labels). */
export const CATEGORICAL = [
  '#a277ff', '#61ffca', '#ffca85', '#f694ff', '#82e2ff', '#ff6767', '#c3e88d', '#f7c67f',
  '#7aa2f7', '#e0af68',
];
export const OTHER = '#6d6a7d';
/** C7's states, in their order. */
export const STATE_COLOURS: Record<string, string> = {
  hit: '#61ffca',
  no_hit: '#6d6a7d',
  refused: '#ffb86c',
  failed: '#ff6767',
  not_in_scope: '#3b334b',
};
const SEQ_LO = '#3b334b';
const SEQ_HI = '#61ffca';

function hexRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function mix(a: string, b: string, t: number): string {
  const x = hexRgb(a);
  const y = hexRgb(b);
  const u = Math.max(0, Math.min(1, t));
  const c = x.map((v, k) => Math.round(v + (y[k] - v) * u));
  return `#${c.map((v) => v.toString(16).padStart(2, '0')).join('')}`;
}

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export type Encoder = (v: unknown) => string | null;

/** A colour for each value of ``col``: a state's own, a level's place in
 *  its levels, a label's hash, or a number's place between ``lo`` and ``hi``
 *  (logarithmic for counts). Null for a null. */
export function encoderFor(col: CatalogueColumn, lo?: number, hi?: number): Encoder {
  if (col.role === 'feature_state') return (v) => (v === null || v === undefined ? null : (STATE_COLOURS[String(v)] ?? OTHER));
  if (col.type === 'bool') return (v) => (v === null || v === undefined ? null : v ? CATEGORICAL[1] : OTHER);
  if (col.type === 'int' || col.type === 'float') {
    if (col.kind === 'id') return (v) => (v === null || v === undefined ? null : CATEGORICAL[hash(String(v)) % CATEGORICAL.length]);
    const log = col.kind === 'count' || col.kind === 'cpm';
    const f = (x: number) => (log ? Math.log10(1 + Math.max(0, x)) : x);
    const a = f(lo ?? 0);
    const b = f(hi ?? 1);
    return (v) => {
      if (v === null || v === undefined) return null;
      const x = f(Number(v));
      return Number.isFinite(x) ? mix(SEQ_LO, SEQ_HI, b > a ? (x - a) / (b - a) : 1) : null;
    };
  }
  const levels = col.levels ?? [];
  return (v) => {
    if (v === null || v === undefined) return null;
    const s = String(v);
    const k = levels.indexOf(s);
    if (k >= 0) return k < CATEGORICAL.length ? CATEGORICAL[k] : OTHER;
    return CATEGORICAL[hash(s) % CATEGORICAL.length];
  };
}

/** Whether colour by ``col`` reads as a sequence (it needs a range). */
export function isSequential(col: CatalogueColumn): boolean {
  return (col.type === 'int' || col.type === 'float') && col.kind !== 'id' && col.role !== 'feature_state';
}

/** The reason column beside a state column. */
export function reasonColumn(cat: Catalogue, state: CatalogueColumn): CatalogueColumn | undefined {
  return cat.columns.find(
    (c) => c.role === 'feature_reason' && c.feature_set === state.feature_set && c.owner === state.owner,
  );
}

function exactId(v: unknown): string {
  if (v === null || v === undefined) return '';
  return typeof v === 'bigint' ? v.toString() : String(v);
}

function number(col: CatalogueColumn, v: unknown): string {
  if (v === null || v === undefined) return '';
  const x = typeof v === 'bigint' ? Number(v) : Number(v);
  if (col.kind === 'fraction') return x.toFixed(4);
  if (col.kind === 'cpm' || col.type === 'float') return Number.isFinite(x) ? String(Number(x.toPrecision(4))) : String(x);
  return typeof v === 'bigint' ? v.toLocaleString('en-US') : x.toLocaleString('en-US');
}

/** The header label: the column's label, and its units where declared. */
export function headerLabel(col: CatalogueColumn): string {
  return col.units ? `${col.label} (${col.units})` : col.label;
}

function tooltip(col: CatalogueColumn): string {
  const lines = [col.id];
  if (col.description) lines.push(col.description);
  if (col.provenance) lines.push(`from: ${col.provenance}`);
  if (col.licence) lines.push(`licence: ${col.licence}`);
  return lines.join('\n');
}

/** The table's column for a catalogue column. */
export function columnSpec(col: CatalogueColumn, cat: Catalogue, width?: number): ColumnSpec {
  const numeric = col.type === 'int' || col.type === 'float';
  const spec: ColumnSpec = {
    id: col.id,
    label: headerLabel(col),
    title: tooltip(col),
    width: width ?? (numeric ? 80 : col.kind === 'label' ? 160 : 110),
    align: numeric && col.kind !== 'id' ? 'right' : 'left',
    sortable: col.sortable,
    firstDirection: numeric && col.kind !== 'id' ? 'descending' : 'ascending',
  };
  if (col.role === 'feature_state') {
    const reason = reasonColumn(cat, col);
    spec.render = (v: unknown, row: RowView) => {
      if (v === null || v === undefined) return '';
      const chip = document.createElement('span');
      chip.className = `xp-state xp-state-${String(v)}`;
      chip.style.setProperty('--chip', STATE_COLOURS[String(v)] ?? OTHER);
      chip.textContent = String(v).replace(/_/g, ' ');
      const why = reason ? row.get(reason.id) : null;
      chip.title = why ? `${v}: ${why}` : String(v);
      return chip;
    };
  } else if (col.type === 'bool') {
    spec.align = 'center';
    spec.width = width ?? 60;
    spec.render = (v: unknown) => (v === null || v === undefined ? '' : v ? '●' : '○');
  } else if (col.type === 'binary') {
    spec.render = (v: unknown) => {
      const hex = plainValue(v);
      const s = document.createElement('span');
      s.className = 'xp-digest';
      s.textContent = hex.length > 12 ? `${hex.slice(0, 12)}…` : hex;
      s.title = hex;
      return s;
    };
  } else if (numeric && col.kind === 'id') {
    spec.render = (v: unknown) => exactId(v);
  } else if (numeric) {
    spec.render = (v: unknown) => number(col, v);
  }
  return spec;
}
