// The browser's one state owner (docs/plans/explore-v2.md §3.10).
//
// It holds the revision and population, the query, the selections, the
// encodings and the open cluster as immutable snapshots with a version
// number. Views read it and ask it for changes; they never change each
// other. Its bus announces what changed: `state:changed` (with the parts),
// `selection:changed`, `focus:cluster` and `revision:changed`. A pinned
// view ignores focus and selection changes (subscribe through `on`).

import { TypedBus } from '../../../engine/bus';
import type { GroupingDef, QueryBody, SelectionRef, SortSpec } from './types';

export interface LocalSelection {
  name: string;
  digest: string;
  population: string;
  /** The revision it was made on. */
  revision: string | null;
  count: number;
  /** Its ids, kept so the server can be given them again. */
  ids: BigInt64Array;
  provenance: Record<string, unknown>;
}

export interface Encodings {
  colour: string | null;
  label: string | null;
}

export interface QueryState {
  columns: string[];
  filter: string;
  sort: SortSpec;
  groupings: Record<string, GroupingDef>;
  group_by: string | null;
  group_sort: SortSpec;
}

export interface ExploreSnapshot {
  readonly version: number;
  readonly revision: string | null;
  readonly population: string | null;
  readonly query: Readonly<QueryState>;
  readonly selections: ReadonlyMap<string, LocalSelection>;
  readonly encodings: Readonly<Encodings>;
  readonly focus: number | null;
}

export type Part = 'revision' | 'query' | 'selections' | 'encodings' | 'focus';

export interface ExploreEvents {
  'state:changed': { version: number; parts: Part[] };
  'selection:changed': { name: string; selection: LocalSelection | null };
  'focus:cluster': { clusterId: number | null };
  'revision:changed': { revision: string | null; population: string | null };
}

/** Events a pinned view does not hear. */
const PINNABLE = new Set<keyof ExploreEvents>(['focus:cluster', 'selection:changed']);

export const DEFAULT_QUERY: QueryState = {
  columns: ['index.cluster_id', 'index.n_reads', 'index.length', 'index.protein_length'],
  filter: 'index.n_reads >= 2',
  sort: [['index.n_reads', 'descending']],
  groupings: {},
  group_by: null,
  group_sort: [],
};

/** Group-level fields a group order may name, beside aggregated columns. */
export const GROUP_FIELDS = ['key', 'size', 'reads'];

/** A grouped query's group order kept to what its groups have: the group
 *  fields and the columns it aggregates (shown, with a reducer, not the
 *  grouping by), as the server resolves it. A column taken off the list
 *  takes its order with it (Codex, 2026-12-17: the request kept the order
 *  and was refused). No grouping, no group order. */
export function fitGroupSort(q: QueryState, aggregatable: (id: string) => boolean = () => true): SortSpec {
  if (!q.group_by) return [];
  const shown = new Set(q.columns);
  return (q.group_sort ?? []).filter(
    ([c]) => GROUP_FIELDS.includes(c) || (shown.has(c) && c !== q.group_by && aggregatable(c)),
  );
}

const GROUPING_REF = /^query\.grouping\.([A-Za-z_][A-Za-z0-9_]*)\./;

/** The grouping whose components ``groupBy`` groups by
 *  (``query.grouping.<name>.id``), if it does. */
export function displayGrouping(groupBy: string | null | undefined): string | null {
  const m = groupBy ? /^query\.grouping\.([A-Za-z_][A-Za-z0-9_]*)\.id$/.exec(groupBy) : null;
  return m ? m[1] : null;
}

/** The groupings ``q`` uses other than to group by: those its filter, its
 *  columns, its sort or its group order name. A name in the filter's text
 *  is counted wherever it stands (a string literal included): keeping a
 *  definition nothing uses costs nothing, dropping one a filter uses made
 *  the query fail. */
export function groupingsUsed(q: QueryState): Set<string> {
  const out = new Set<string>();
  const take = (id: string) => {
    const m = GROUPING_REF.exec(id);
    if (m) out.add(m[1]);
  };
  for (const c of q.columns) take(c);
  for (const [c] of q.sort) take(c);
  for (const [c] of q.group_sort) take(c);
  for (const m of q.filter.matchAll(/query\.grouping\.([A-Za-z_][A-Za-z0-9_]*)\./g)) out.add(m[1]);
  return out;
}

/** What the group picker chose: group by nothing, by a column, or by the
 *  components of a grouping it ``define``s. */
export interface GroupChoice {
  group_by: string | null;
  define: GroupingDef | null;
}

/** ``q``'s grouping fields after ``choice``. Which grouping the list is
 *  grouped by is apart from the definitions the query holds: a definition
 *  the filter, a column or the sort uses is kept whatever the list is
 *  grouped by, and a new definition never replaces one in use, whose
 *  meaning the expressions on it would silently take (it gets a name of
 *  its own). A definition used by nothing is dropped. (Codex, 2026-12-17:
 *  "no groups" dropped a grouping the filter used, and the next query was
 *  refused.) The group order goes with any change of grouping. */
export function applyGrouping(q: QueryState, choice: GroupChoice, base = 'g'): Pick<QueryState, 'group_by' | 'groupings' | 'group_sort'> {
  const used = groupingsUsed({ ...q, group_sort: [] });
  const groupings: Record<string, GroupingDef> = {};
  for (const n of used) if (q.groupings[n]) groupings[n] = q.groupings[n];
  let groupBy = choice.group_by;
  if (choice.define) {
    const want = JSON.stringify(choice.define);
    let name = Object.keys(q.groupings).find((n) => JSON.stringify(q.groupings[n]) === want);
    if (!name) {
      name = base;
      for (let i = 2; groupings[name]; i += 1) name = `${base}${i}`;
    }
    groupings[name] = choice.define;
    groupBy = `query.grouping.${name}.id`;
  }
  return { group_by: groupBy, groupings, group_sort: [] };
}

function freeze<T extends object>(o: T): T {
  return Object.freeze(o);
}

export class ExploreState {
  readonly bus = new TypedBus<ExploreEvents>();
  private snap: ExploreSnapshot;
  private readonly pins = new Set<string>();
  /** Whether a column aggregates over a group (has a reducer); the list
   *  says, once it has its catalogue. */
  private aggregatable: (id: string) => boolean = () => true;

  constructor(initial: Partial<Omit<ExploreSnapshot, 'version'>> = {}) {
    this.snap = freeze({
      version: 0,
      revision: initial.revision ?? null,
      population: initial.population ?? null,
      query: freeze({ ...DEFAULT_QUERY, ...(initial.query ?? {}) }),
      selections: new Map(initial.selections ?? []),
      encodings: freeze({ colour: null, label: null, ...(initial.encodings ?? {}) }),
      focus: initial.focus ?? null,
    });
  }

  get(): ExploreSnapshot {
    return this.snap;
  }

  get version(): number {
    return this.snap.version;
  }

  private commit(next: Partial<ExploreSnapshot>, parts: Part[]): void {
    this.snap = freeze({ ...this.snap, ...next, version: this.snap.version + 1 });
    this.bus.emit('state:changed', { version: this.snap.version, parts });
  }

  /** A new revision (and its population). A population change keeps the
   *  selections, which the views then offer to reconcile. */
  setRevision(revision: string | null, population: string | null): void {
    if (revision === this.snap.revision && population === this.snap.population) return;
    this.commit({ revision, population }, ['revision']);
    this.bus.emit('revision:changed', { revision, population });
  }

  /** What aggregates over a group (``reducer`` of the catalogue): the
   *  group order is kept to it from now on. */
  setAggregatable(aggregatable: (id: string) => boolean): void {
    this.aggregatable = aggregatable;
    const q = this.snap.query;
    const groupSort = fitGroupSort(q, aggregatable);
    if (groupSort.length !== q.group_sort.length) this.setQuery({});
  }

  setQuery(patch: Partial<QueryState>): void {
    const merged = { ...this.snap.query, ...patch };
    const query = freeze({ ...merged, group_sort: fitGroupSort(merged, this.aggregatable) });
    if (JSON.stringify(query) === JSON.stringify(this.snap.query)) return;
    this.commit({ query }, ['query']);
  }

  setEncodings(patch: Partial<Encodings>): void {
    const encodings = freeze({ ...this.snap.encodings, ...patch });
    if (encodings.colour === this.snap.encodings.colour && encodings.label === this.snap.encodings.label) return;
    this.commit({ encodings }, ['encodings']);
  }

  putSelection(sel: LocalSelection): void {
    const selections = new Map(this.snap.selections);
    selections.set(sel.name, freeze({ ...sel }));
    this.commit({ selections }, ['selections']);
    this.bus.emit('selection:changed', { name: sel.name, selection: selections.get(sel.name)! });
  }

  removeSelection(name: string): void {
    if (!this.snap.selections.has(name)) return;
    const selections = new Map(this.snap.selections);
    selections.delete(name);
    this.commit({ selections }, ['selections']);
    this.bus.emit('selection:changed', { name, selection: null });
  }

  /** A selection by its handle. */
  selectionByDigest(digest: string): LocalSelection | undefined {
    for (const s of this.snap.selections.values()) if (s.digest === digest) return s;
    return undefined;
  }

  focus(clusterId: number | null): void {
    if (clusterId === this.snap.focus) return;
    this.commit({ focus: clusterId }, ['focus']);
    this.bus.emit('focus:cluster', { clusterId });
  }

  pin(view: string, on = true): void {
    if (on) this.pins.add(view);
    else this.pins.delete(view);
  }

  pinned(view: string): boolean {
    return this.pins.has(view);
  }

  /** The views pinned, sorted (a saved view keeps them). */
  pinnedViews(): string[] {
    return [...this.pins].sort();
  }

  /** Subscribe ``view`` to an event; a pinned view does not hear focus or
   *  selection changes. */
  on<K extends keyof ExploreEvents>(view: string, event: K, handler: (p: ExploreEvents[K]) => void): () => void {
    return this.bus.on(event, (p) => {
      if (PINNABLE.has(event) && this.pins.has(view)) return;
      handler(p);
    });
  }

  /** The selections a query may name: those of the current population. */
  selectionRefs(): Record<string, SelectionRef> {
    const out: Record<string, SelectionRef> = {};
    for (const s of this.snap.selections.values()) {
      if (this.snap.population && s.population !== this.snap.population) continue;
      out[s.name] = { digest: s.digest, population: s.population, count: s.count };
    }
    return out;
  }

  /** The query of the current state, as sent. */
  body(window: { offset: number; limit: number }, extra: Partial<QueryBody> = {}): QueryBody {
    const q = this.snap.query;
    const body: QueryBody = {
      revision: this.snap.revision,
      population: this.snap.population,
      columns: [...q.columns],
      filter: q.filter,
      sort: q.sort.map(([c, d]) => [c, d]),
      window,
      ...extra,
    };
    if (Object.keys(q.groupings).length) body.groupings = q.groupings;
    const refs = this.selectionRefs();
    if (Object.keys(refs).length) body.selections = refs;
    if (q.group_by && extra.group_by === undefined) {
      body.group_by = q.group_by;
      if (q.group_sort.length) body.group_sort = q.group_sort.map(([c, d]) => [c, d]);
    }
    return body;
  }

  dispose(): void {
    this.bus.dispose();
    this.pins.clear();
  }
}
