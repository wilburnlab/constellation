// Writing filter text (docs/plans/explore-v2.md §3.4) from a builder:
// identifiers, literals and one clause at a time. The server parses,
// checks and normalizes it; nothing here evaluates.

import type { CatalogueColumn } from './types';

const BARE = /^[A-Za-z_][A-Za-z0-9_.-]*$/;
export const KEYWORDS = new Set([
  'and', 'or', 'not', 'in', 'is', 'null', 'set', 'contains', 'startswith', 'true', 'false',
  'hit', 'no_hit', 'refused', 'failed', 'not_in_scope',
]);
export const STATES = ['hit', 'no_hit', 'refused', 'failed', 'not_in_scope'] as const;
export const NAME = /^[A-Za-z_][A-Za-z0-9_]{0,31}$/;

/** An identifier, bare where the grammar allows, else backtick-quoted. */
export function ident(name: string): string {
  if (BARE.test(name) && !KEYWORDS.has(name.toLowerCase())) return name;
  return `\`${name.replace(/`/g, '``')}\``;
}

/** A string literal in the grammar's escapes. */
export function str(s: string): string {
  let out = '"';
  for (const ch of s) {
    const c = ch.codePointAt(0)!;
    if (ch === '"') out += '\\"';
    else if (ch === '\\') out += '\\\\';
    else if (ch === '\n') out += '\\n';
    else if (ch === '\t') out += '\\t';
    else if (c < 0x20) out += `\\u${c.toString(16).padStart(4, '0')}`;
    else out += ch;
  }
  return `${out}"`;
}

export type Op = '=' | '!=' | '<' | '<=' | '>' | '>=' | 'contains' | 'startswith' | 'is' | 'is null' | 'is not null' | 'in';

/** The operators the builder offers for a column. */
export function opsFor(col: CatalogueColumn): Op[] {
  if (col.role === 'feature_state') return ['is'];
  if (col.type === 'bool') return ['=', 'is null', 'is not null'];
  if (col.type === 'binary') return ['=', '!=', 'is null', 'is not null'];
  if (col.type === 'string') {
    return col.levels?.length
      ? ['=', '!=', 'in', 'is null', 'is not null']
      : ['=', '!=', 'contains', 'startswith', 'in', 'is null', 'is not null'];
  }
  return ['>=', '>', '<=', '<', '=', '!=', 'in', 'is null', 'is not null'];
}

/** A literal of the column's type from what was typed; null if it is not one. */
export function literal(col: CatalogueColumn, text: string): string | null {
  const t = text.trim();
  if (col.type === 'int') return /^-?\d+$/.test(t) ? t : null;
  if (col.type === 'float') {
    if (!/^-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(t)) return null;
    return t;
  }
  if (col.type === 'bool') return t === 'true' || t === 'false' ? t : null;
  if (col.type === 'binary') return /^[0-9a-fA-F]*$/.test(t) && t.length % 2 === 0 ? `x"${t.toLowerCase()}"` : null;
  return str(text);
}

/** One clause, or a reason it cannot be written. */
export function clause(col: CatalogueColumn, op: Op, value: string): { text: string } | { error: string } {
  const name = ident(col.id);
  if (op === 'is null' || op === 'is not null') return { text: `${name} ${op}` };
  if (op === 'is') {
    if (!(STATES as readonly string[]).includes(value)) return { error: `a state is one of ${STATES.join(', ')}` };
    return { text: `${name} is ${value}` };
  }
  if (op === 'in') {
    const parts = value.split(',').map((v) => v.trim()).filter((v) => v.length);
    if (!parts.length) return { error: 'give values separated by commas' };
    const lits = parts.map((p) => literal(col, p));
    const bad = parts.find((_, k) => lits[k] === null);
    if (bad !== undefined) return { error: `${JSON.stringify(bad)} is not a ${col.type}` };
    return { text: `${name} in [${lits.join(', ')}]` };
  }
  if (op === 'contains' || op === 'startswith') return { text: `${name} ${op} ${str(value)}` };
  const lit = literal(col, value);
  if (lit === null) return { error: `${JSON.stringify(value)} is not a ${col.type}` };
  return { text: `${name} ${op} ${lit}` };
}

/** ``filter and (clause)``, or the clause alone. */
export function conjoin(filter: string, text: string): string {
  const f = filter.trim();
  return f ? `(${f}) and (${text})` : text;
}

/** The membership clause for a selection. */
export function inSet(name: string): string {
  return `in set ${ident(name)}`;
}
