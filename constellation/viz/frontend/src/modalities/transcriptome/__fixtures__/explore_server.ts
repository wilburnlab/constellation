// Test-only: Explore's routes over six clusters, in memory.
//
// It answers what the client sends the way the server does (the query's
// columns as Arrow with `constellation.query` metadata and X-Total-Rows;
// groups and a group's members; selections as handles it can forget;
// refusals as `detail` bodies), and evaluates only the little of the filter
// grammar the tests write: `index.n_reads >= N` and `in set NAME`.

import { Int32, Int64, Schema, Table, tableFromIPC, tableToIPC, Utf8, vectorFromArray } from 'apache-arrow';
import type { CatalogueColumn } from '../explore/types';

import { pageMeta, pageTableBytes } from './page';

export const POP = 'pop1';
export const REV = 'rev1';

const col = (id: string, type: string, kind: string, extra: Partial<CatalogueColumn> = {}): CatalogueColumn => ({
  id,
  label: id.split('.').pop()!,
  role: 'index',
  owner: 'index',
  provenance: null,
  licence: null,
  type,
  kind,
  levels: null,
  units: null,
  description: `the ${id}`,
  feature_set: null,
  state_column: null,
  reducer: null,
  filterable: true,
  sortable: true,
  ...extra,
});

export const GENE = 'feature.annotation.read_vote__leading_gene';

export const COLUMNS: CatalogueColumn[] = [
  col('index.cluster_id', 'int', 'id'),
  col('index.n_reads', 'int', 'count', { units: 'reads', reducer: 'sum' }),
  col('index.length', 'int', 'length', { units: 'nt', reducer: 'max' }),
  col('index.protein_length', 'int', 'length', { units: 'aa' }),
  col(GENE, 'string', 'label', { role: 'feature_value', owner: 'annotation', feature_set: 'read_vote', provenance: 'read_vote 1' }),
];

const DATA = {
  'index.cluster_id': [11, 12, 13, 14, 15, 16],
  'index.n_reads': [9, 7, 5, 3, 2, 1],
  'index.length': [900, 800, 700, 600, 500, 400],
  'index.protein_length': [250, 200, 150, 0, 90, 30],
  [GENE]: ['A', 'A', 'B', 'B', 'C', null],
} as Record<string, Array<number | string | null>>;

/** Components of the `family` layer, by cluster. */
const FAMILY: Record<number, number> = { 11: 11, 12: 11, 13: 11, 14: 14, 15: 14, 16: 16 };

type Body = Record<string, any>;

export interface Recorded {
  path: string;
  method: string;
  body: Body | null;
}

function refusal(status: number, detail: Record<string, unknown>): Response {
  return new Response(JSON.stringify({ detail }), { status, headers: { 'Content-Type': 'application/json' } });
}

function arrow(cols: Record<string, Array<unknown>>, metaKey: string, meta: unknown, headers: Record<string, string> = {}): Response {
  const vectors: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(cols)) {
    if (k === 'key' && v.some((x) => typeof x === 'string')) vectors[k] = vectorFromArray(v as string[], new Utf8());
    else if (k === GENE) vectors[k] = vectorFromArray(v as string[], new Utf8());
    else if (k === 'index.cluster_id' || k === 'cluster_id' || k === 'index.n_reads' || k === 'size' || k === 'reads' || k === 'deepest' || k === 'key')
      vectors[k] = vectorFromArray(v.map((x) => (x === null ? null : BigInt(x as number))), new Int64());
    else vectors[k] = vectorFromArray(v as number[], new Int32());
  }
  const t = new Table(vectors as never);
  const withMeta = new Table(new Schema(t.schema.fields, new Map([[metaKey, JSON.stringify(meta)]])), t.batches);
  return new Response(tableToIPC(withMeta, 'stream') as Uint8Array<ArrayBuffer>, { status: 200, headers });
}

export class ExploreServer {
  readonly calls: Recorded[] = [];
  /** Handles the server holds: digest → ids. */
  readonly held = new Map<string, number[]>();
  /** The next query answers for this revision (a revision moving under it). */
  revision = REV;
  /** Layers a grouping may name. */
  layers = ['family'];
  /** Change the list's identity on its next page (a stale list). */
  bumpList = 0;
  /** The atlas's population and stage keys (a saved view compares them). */
  population = POP;
  stages: Record<string, string> = { annotation: 'k-ann-1', support: 'k-sup-1' };
  /** Revisions a catalogue may be asked of besides the current one (any
   *  other is refused, as a superseded revision no longer kept is). */
  kept = new Set<string>();

  /** The next page table asked for answers 404 ``page_unknown`` (let go). */
  pageForgotten = false;
  /** Every page opened: the body sent. */
  readonly pagesOpened: Body[] = [];

  constructor(readonly base: string) {}

  /** Forget every handle (as an eviction would). */
  forget(): void {
    this.held.clear();
  }

  queries(): Body[] {
    return this.calls.filter((c) => c.path === '/query').map((c) => c.body!);
  }

  private keep(ids: number[]): string {
    const digest = `sel-${ids.join('-') || 'empty'}`;
    this.held.set(digest, ids);
    return digest;
  }

  catalogue(): Record<string, unknown> {
    return {
      revision: this.revision,
      population: this.population,
      stages: { ...this.stages },
      semantics: 1,
      n_rows: 6,
      capabilities: { features: true, layers: this.layers, relations: true, samples: true, metadata: false, quantities: false, fasta: true, grouping_layers: this.layers },
      columns: COLUMNS,
    };
  }

  /** Row indices the body's filter keeps, in its sort, or a refusal. */
  private rows(body: Body): number[] | Response {
    for (const [name, ref] of Object.entries((body.selections ?? {}) as Record<string, { digest: string }>)) {
      if (!this.held.has(ref.digest)) return refusal(409, { error: 'selection_unknown', handle: ref.digest, field: `selections.${name}` });
    }
    const filter = String(body.filter ?? '');
    const bad = filter.indexOf('!!');
    if (bad >= 0) return refusal(422, { error: 'unexpected "!!"', position: bad, length: 2, field: 'filter' });
    for (const def of Object.values((body.groupings ?? {}) as Record<string, { layers: Array<string | { name: string }> }>)) {
      for (const l of def.layers) {
        const name = typeof l === 'string' ? l : l.name;
        if (!this.layers.includes(name)) return refusal(422, { error: `no layer ${name}`, field: 'groupings.g.layers' });
      }
    }
    let idx = DATA['index.cluster_id'].map((_, i) => i);
    for (const m of filter.matchAll(/index\.n_reads >= (\d+)/g)) idx = idx.filter((i) => (DATA['index.n_reads'][i] as number) >= Number(m[1]));
    for (const m of filter.matchAll(/in set (\w+)/g)) {
      const ids = this.held.get(body.selections[m[1]].digest)!;
      idx = idx.filter((i) => ids.includes(DATA['index.cluster_id'][i] as number));
    }
    for (const m of filter.matchAll(/(\S+) is not null/g)) idx = idx.filter((i) => DATA[m[1]]?.[i] !== null);
    for (const m of filter.matchAll(/index\.cluster_id = (\d+)/g)) idx = idx.filter((i) => DATA['index.cluster_id'][i] === Number(m[1]));
    const [sortCol, dir] = ((body.sort ?? [])[0] ?? ['index.n_reads', 'descending']) as [string, string];
    const v = DATA[sortCol];
    if (v) idx.sort((a, b) => ((v[a] as number) - (v[b] as number)) * (dir === 'descending' ? -1 : 1));
    return idx;
  }

  private groupKey(body: Body, i: number): number | string | null {
    if (/^query\.grouping\.\w+\.id$/.test(String(body.group_by))) return FAMILY[DATA['index.cluster_id'][i] as number];
    return DATA[body.group_by]?.[i] as number | string | null;
  }

  private listId(body: Body, kind: string): string {
    const { window: _w, revision: _r, ...rest } = body;
    return `${kind}:${JSON.stringify(rest)}:${this.bumpList}`;
  }

  private query(body: Body): Response {
    const got = this.rows(body);
    if (got instanceof Response) return got;
    let idx = got;
    const w = body.window ?? { offset: 0, limit: 200 };
    const groupings: Record<string, unknown> = {};
    if (body.groupings?.g) {
      groupings.g = { digest: 'g1', mode: body.groupings.g.mode ?? 'restrict', groups: 3, in_scope: idx.length, largest: [{ id: 11, size: 3, reads: 21 }], layers: {}, notes: [] };
    }
    const metaOf = (kind: string, total: number) => ({
      query: { ...body, revision: this.revision },
      id: 'q',
      rows_id: this.listId(body, 'rows'),
      groups_id: this.listId(body, 'groups'),
      filter: String(body.filter ?? ''),
      revision: this.revision,
      population: this.population,
      total,
      kind,
      groupings,
    });
    const headers = (n: number) => ({ 'X-Total-Rows': String(n), 'X-Atlas-Revision': this.revision, 'X-Query-Id': 'q' });
    if (body.group_by && body.group_key === undefined) {
      const order: Array<number | string | null> = [];
      const by = new Map<number | string | null, number[]>();
      for (const i of idx) {
        const k = this.groupKey(body, i);
        if (!by.has(k)) {
          by.set(k, []);
          order.push(k);
        }
        by.get(k)!.push(i);
      }
      const page = order.slice(w.offset, w.offset + w.limit);
      const cols: Record<string, unknown[]> = {
        key: page,
        size: page.map((k) => by.get(k)!.length),
        reads: page.map((k) => by.get(k)!.reduce((s, i) => s + (DATA['index.n_reads'][i] as number), 0)),
        deepest: page.map((k) => DATA['index.cluster_id'][by.get(k)![0]]),
      };
      return arrow(cols, 'constellation.query', metaOf('groups', order.length), headers(order.length));
    }
    if (body.group_by) idx = idx.filter((i) => this.groupKey(body, i) === body.group_key);
    const page = idx.slice(w.offset, w.offset + w.limit);
    const cols: Record<string, unknown[]> = {};
    for (const id of ['index.cluster_id', ...(body.columns ?? [])]) {
      if (DATA[id]) cols[id] = page.map((i) => DATA[id][i]);
      else if (/^query\.grouping\.\w+\.id$/.test(id)) cols[id] = page.map((i) => FAMILY[DATA['index.cluster_id'][i] as number]);
    }
    return arrow(cols, 'constellation.query', metaOf(body.group_by ? 'members' : 'rows', idx.length), headers(idx.length));
  }

  /** `/query/check`: the resolver's refusals the tests need, each naming
   *  its field as the server does (a name this revision has not, in the
   *  columns, sorts, grouping by, group order, filter or a grouping). */
  private check(body: Body): Response {
    const no = (field: string, error: string) => refusal(422, { error, field });
    const cols = new Map(COLUMNS.map((c) => [c.id, c]));
    const known = new Set(cols.keys());
    const sels = new Set(Object.keys(body.selections ?? {}));
    // what a filter names, outside its string literals (as the grammar reads it)
    const code = (text: string) => text.replace(/"(?:[^"\\]|\\.)*"/g, '""');
    const setsIn = (text: string) => [...code(text).matchAll(/in set (\w+)/g)].map((m) => m[1]);
    const namesIn = (text: string) => [...code(text).matchAll(/\b(?:index|feature|query)\.[\w.]+/g)].map((m) => m[0]);
    for (const [name, def] of Object.entries((body.groupings ?? {}) as Record<string, { layers: Array<string | { name: string }>; scope?: string }>)) {
      for (const l of def.layers) {
        const layer = typeof l === 'string' ? l : l.name;
        if (!this.layers.includes(layer)) return no(`groupings.${name}.layers`, `this revision has no layer '${layer}'`);
      }
      for (const s of setsIn(def.scope ?? '')) if (!sels.has(s)) return no(`groupings.${name}.scope`, `no selection ${s}`);
      for (const n of namesIn(def.scope ?? '')) if (!known.has(n)) return no(`groupings.${name}.scope`, `no column ${n}`);
      for (const p of ['id', 'size', 'reads']) known.add(`query.grouping.${name}.${p}`);
    }
    const columns = (body.columns ?? []) as string[];
    for (const [i, c] of columns.entries()) if (!known.has(c)) return no(`columns[${i}]`, `no column ${c}`);
    const filter = String(body.filter ?? '');
    for (const s of setsIn(filter)) if (!sels.has(s)) return no('filter', `no selection ${s}`);
    for (const n of namesIn(filter)) if (!known.has(n)) return no('filter', `no column ${n}`);
    for (const [i, [c]] of ((body.sort ?? []) as string[][]).entries()) if (!known.has(c)) return no(`sort[${i}]`, `no column ${c}`);
    if (body.group_by && !known.has(body.group_by)) return no('group_by', `no column ${body.group_by}`);
    for (const [i, [c]] of ((body.group_sort ?? []) as string[][]).entries()) {
      if (['key', 'size', 'reads'].includes(c)) continue;
      if (!columns.includes(c) || c === body.group_by || !cols.get(c)?.reducer) {
        return no(`group_sort[${i}]`, `${c} is no aggregate of this query's groups`);
      }
    }
    return new Response(JSON.stringify({ query: body, revision: this.revision, population: this.population }), { status: 200 });
  }

  private selection(ids: number[], provenance: unknown, extra: Record<string, unknown> = {}): Response {
    const digest = this.keep(ids);
    const meta = { selection: digest, population: this.population, count: ids.length, provenance, revision: this.revision, ...extra };
    return arrow({ cluster_id: ids }, 'constellation.selection', meta);
  }

  private idsOf(body: Body): number[] | Response {
    const { window: _w, ...rest } = body;
    const got = this.rows({ ...rest, group_key: undefined, group_by: undefined });
    if (got instanceof Response) return got;
    let idx = got;
    if (body.group_by && body.group_key !== undefined) idx = idx.filter((i) => this.groupKey(body, i) === body.group_key);
    return idx.map((i) => DATA['index.cluster_id'][i] as number);
  }

  /** A fetch for the client: `fetch(url, init)`. */
  readonly fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = new URL(String(input), 'http://x');
    const path = url.pathname.startsWith(this.base) ? url.pathname.slice(this.base.length) : url.pathname;
    const method = init?.method ?? 'GET';
    let body: Body | null = null;
    if (typeof init?.body === 'string') body = JSON.parse(init.body);
    this.calls.push({ path, method, body });
    if (path === '/columns') {
      const asked = url.searchParams.get('revision');
      if (asked && asked !== this.revision && !this.kept.has(asked)) return refusal(404, { error: `no revision ${asked}` });
      return new Response(JSON.stringify({ ...this.catalogue(), revision: asked ?? this.revision }), { status: 200 });
    }
    const held = path.match(/^\/selections\/(sel-[\w-]+)$/);
    if (held && method === 'GET') {
      const ids = this.held.get(decodeURIComponent(held[1]));
      if (!ids) return refusal(409, { error: 'selection_unknown', handle: held[1] });
      return this.selection(ids, { kind: 'held' });
    }
    if (path === '/query') return this.query(body!);
    if (path === '/query/check') return this.check(body!);
    if (path === '/selections' && method === 'POST') {
      const t = tableFromIPC(init!.body as Uint8Array);
      const ids = Array.from({ length: t.numRows }, (_, i) => Number(t.getChild('cluster_id')!.get(i)));
      const meta = JSON.parse(t.schema.metadata.get('constellation.selection') ?? '{}');
      const digest = this.keep(ids);
      this.calls[this.calls.length - 1].body = { ids, ...meta };
      return new Response(
        JSON.stringify({ selection: digest, population: meta.population, count: ids.length, provenance: meta.provenance ?? {}, revision: this.revision }),
        { status: 200 },
      );
    }
    if (path === '/selections/query') {
      const ids = this.idsOf(body!);
      if (ids instanceof Response) return ids;
      return this.selection(ids, { kind: 'query', query: { ...body, revision: this.revision } });
    }
    if (path === '/selections/combine') {
      const sets: number[][] = [];
      for (const d of body!.operands as string[]) {
        if (!this.held.has(d)) return refusal(409, { error: 'selection_unknown', handle: d });
        sets.push(this.held.get(d)!);
      }
      let out = sets[0];
      for (const s of sets.slice(1)) {
        if (body!.op === 'union') out = [...new Set([...out, ...s])].sort((a, b) => a - b);
        else if (body!.op === 'intersection') out = out.filter((x) => s.includes(x));
        else out = out.filter((x) => !s.includes(x));
      }
      return this.selection(out, { kind: body!.op, operands: body!.operands });
    }
    if (path === '/selections/refresh') {
      const old = this.held.get(body!.selection);
      if (!old) return refusal(409, { error: 'selection_unknown', handle: body!.selection });
      const ids = this.idsOf(body!.query);
      if (ids instanceof Response) return ids;
      const added = ids.filter((x) => !old.includes(x));
      const removed = old.filter((x) => !ids.includes(x));
      return this.selection(ids, { kind: 'query', query: body!.query }, {
        diff: { by: 'id', added, removed, n_added: added.length, n_removed: removed.length },
      });
    }
    if (path === '/selections/reconcile') {
      const old = this.held.get(body!.selection);
      if (!old) return refusal(409, { error: 'selection_unknown', handle: body!.selection });
      const here = old.filter((x) => x in FAMILY);
      return this.selection(here, { kind: 'reconcile', from_revision: body!.from_revision }, { n_unmatched: old.length - here.length });
    }
    if (path === '/pages' && method === 'POST') {
      if (!this.held.has(body!.selection)) return refusal(409, { error: 'selection_unknown', handle: body!.selection, field: 'selection' });
      this.pagesOpened.push(body!);
      const meta = pageMeta();
      // the page's members are held, as the server holds them
      this.held.set(meta.members.selection, Array.from({ length: meta.n_members }, (_, i) => i));
      return new Response(JSON.stringify(meta), { status: 200 });
    }
    const pageTable = path.match(/^\/pages\/(\w+)\/(rows|departures|insertions)$/);
    if (pageTable) {
      if (this.pageForgotten) {
        this.pageForgotten = false;
        return refusal(404, { error: 'page_unknown', page: pageTable[1] });
      }
      return new Response(pageTableBytes(pageTable[2] as 'rows') as Uint8Array<ArrayBuffer>, { status: 200 });
    }
    return new Response('not found', { status: 404 });
  };
}
