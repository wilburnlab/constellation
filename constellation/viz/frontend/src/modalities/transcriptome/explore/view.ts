// A saved view (docs/plans/explore-v2.md §3.11): the durable query state
// (run, revision, population, stage keys, query, selections, open cluster,
// open page) and the presentation (workspace, encodings, column widths,
// panel, pins), and
// their restoration by §3.1's rules:
//
//   its revision is available       restored exactly, on that revision
//   another revision, same population   ids kept; the stages that differ named
//   another population              ids not used: selections listed
//                                   unreconciled, the open cluster and
//                                   page not opened
//
// Whatever happens to the presentation, the report says which durable
// inputs changed.

import { ExploreError, type ExploreClient } from './client';
import { DEFAULT_QUERY, ExploreState, type Encodings, type LocalSelection, type QueryState } from './state';
import type { Catalogue, GroupingDef, SelectionInfo, SortSpec } from './types';

export const VIEW_VERSION = 1;

export interface SavedSelection {
  name: string;
  digest: string;
  population: string;
  revision: string | null;
  count: number;
  provenance: Record<string, unknown>;
  /** Sent back with a small selection; null for one read by its handle. */
  ids?: Array<number | string> | null;
}

export interface Durable {
  semantics: number;
  run: { key: string; label?: string };
  revision: string | null;
  population: string | null;
  stages: Record<string, string>;
  query: QueryState;
  selections: SavedSelection[];
  focus: { cluster_id: number; population: string | null } | null;
  /** The open page instance (§3.7): its members (at most 1,000, so always
   *  with their ids when read back), its frame among them. */
  page?: SavedPage | null;
}

export interface SavedPage {
  members: SavedSelection;
  frame: number | string;
  population: string;
  /** What the page was opened on, in words. */
  label?: string;
}

/** A page to save: what the server answered when it opened. */
export interface OpenPage {
  members: SelectionInfo;
  frame: number | string;
  label?: string;
}

export interface Presentation {
  workspace: 'explore' | 'inspect';
  encodings: Encodings;
  widths?: Record<string, number>;
  /** The columns' order as dragged. */
  order?: string[];
  leftWidth?: number;
  selectionsOpen?: boolean;
  /** Views pinned (§3.10): they hear no focus or selection change. */
  pins?: string[];
}

export interface SavedView {
  version: number;
  durable: Durable;
  presentation: Presentation;
}

/** The view of the browser's state as it is saved (selections by handle). */
export function viewOf(
  state: ExploreState,
  run: { key: string; label?: string },
  catalogue: Catalogue | null,
  presentation: Omit<Presentation, 'encodings'>,
  page: OpenPage | null = null,
): SavedView {
  const s = state.get();
  return {
    version: VIEW_VERSION,
    durable: {
      semantics: catalogue?.semantics ?? 1,
      run: { key: run.key, label: run.label },
      revision: s.revision,
      population: s.population,
      stages: { ...(catalogue?.stages ?? {}) },
      query: JSON.parse(JSON.stringify(s.query)) as QueryState,
      selections: [...s.selections.values()].map((x) => ({
        name: x.name,
        digest: x.digest,
        population: x.population,
        revision: x.revision,
        count: x.count,
        provenance: x.provenance,
      })),
      focus: s.focus === null ? null : { cluster_id: s.focus, population: s.population },
      page:
        page === null
          ? null
          : {
              members: {
                name: 'page',
                digest: page.members.selection,
                population: page.members.population,
                revision: page.members.revision ?? s.revision,
                count: page.members.count,
                provenance: page.members.provenance,
              },
              frame: page.frame,
              population: page.members.population,
              label: page.label,
            },
    },
    presentation: { ...presentation, encodings: { ...s.encodings }, pins: state.pinnedViews() },
  };
}

export interface Restored {
  state: ExploreState;
  /** What changed of the durable inputs, in a sentence each. */
  report: string[];
  presentation: Partial<Presentation>;
  /** Restored on the revision it was saved on. */
  exact: boolean;
  /** The page to open again: on the clusters it was saved on only. */
  page: { selection: string; frame: number | string; revision: string | null; label?: string } | null;
}

const short = (s: string | null | undefined) => (s ? s.slice(0, 8) : '—');

/** The columns, sort and groupings of ``q`` that ``cat`` can answer, and
 *  what had to go. */
export function fitQuery(q: QueryState, cat: Catalogue): { query: QueryState; dropped: string[] } {
  const dropped: string[] = [];
  const layers = new Set(cat.capabilities.grouping_layers ?? []);
  const groupings: Record<string, GroupingDef> = {};
  for (const [name, def] of Object.entries(q.groupings ?? {})) {
    const missing = def.layers.map((l) => (typeof l === 'string' ? l : l.name)).filter((l) => !layers.has(l));
    if (missing.length) dropped.push(`grouping ${name} (no layer ${missing.join(', ')} here)`);
    else groupings[name] = def;
  }
  const known = new Set(cat.columns.map((c) => c.id));
  for (const name of Object.keys(groupings)) for (const p of ['id', 'size', 'reads']) known.add(`query.grouping.${name}.${p}`);
  const columns = q.columns.filter((c) => {
    if (known.has(c)) return true;
    dropped.push(`column ${c}`);
    return false;
  });
  const keep = (s: SortSpec) => s.filter(([c]) => known.has(c) || ['key', 'size', 'reads'].includes(c));
  const sort = (q.sort ?? []).filter(([c]) => known.has(c));
  if (sort.length !== (q.sort ?? []).length) dropped.push('a sort key of a column not here');
  let groupBy = q.group_by;
  if (groupBy && !known.has(groupBy)) {
    dropped.push(`grouping by ${groupBy}`);
    groupBy = null;
  }
  return {
    query: {
      ...DEFAULT_QUERY,
      ...q,
      columns: columns.length ? columns : [...DEFAULT_QUERY.columns],
      sort: sort.length ? sort : [...DEFAULT_QUERY.sort],
      groupings,
      group_by: groupBy,
      group_sort: groupBy ? keep(q.group_sort ?? []) : [],
    },
    dropped,
  };
}

/** Rebuild the browser's state from a saved view (the server holds its
 *  selections again when it sends it). ``damaged``: selections whose
 *  sidecars failed their checks, as the server listed them. */
export async function restoreView(
  client: ExploreClient,
  view: SavedView,
  damaged: Array<{ name: string; error: string }> = [],
): Promise<Restored> {
  const d = view.durable;
  const report: string[] = [];
  let cat: Catalogue;
  let exact = false;
  try {
    cat = await client.catalogue(d.revision);
    exact = !!d.revision && cat.revision === d.revision;
  } catch (err) {
    if (!(err instanceof ExploreError)) throw err;
    cat = await client.catalogue(null);
    report.push(`revision ${short(d.revision)} is not available: opened on ${short(cat.revision)}`);
  }
  const samePopulation = d.population !== null && cat.population === d.population;
  if (!exact && samePopulation) {
    const names = [...new Set([...Object.keys(d.stages ?? {}), ...Object.keys(cat.stages ?? {})])].sort();
    for (const n of names) {
      const a = d.stages?.[n];
      const b = cat.stages?.[n];
      if (a !== b) report.push(`stage ${n} differs (${a ? short(a) : 'absent'} → ${b ? short(b) : 'absent'})`);
    }
  }
  if (!samePopulation) {
    report.push(
      `the clusters differ (population ${short(d.population)} → ${short(cat.population)}): ids are not used; ` +
        'its selections are unreconciled (reconcile them under Selections)' +
        (d.focus ? ', and its open cluster is not opened' : '') +
        (d.page ? ', and its page is not opened' : ''),
    );
  }
  const fitted = fitQuery(d.query ?? DEFAULT_QUERY, cat);
  for (const x of fitted.dropped) report.push(`left out: ${x}`);

  const selections = new Map<string, LocalSelection>();
  for (const x of damaged) report.push(`selection ${x.name} was not restored: ${x.error}`);
  for (const s of d.selections ?? []) {
    let ids: BigInt64Array;
    try {
      if (s.ids) ids = BigInt64Array.from(s.ids.map((v) => BigInt(v)));
      else ids = (await client.selection(s.digest)).ids;
    } catch (err) {
      report.push(`selection ${s.name} was not restored: ${(err as Error).message}`);
      continue;
    }
    selections.set(s.name, {
      name: s.name,
      digest: s.digest,
      population: s.population,
      revision: s.revision,
      count: s.count,
      ids,
      provenance: s.provenance ?? {},
    });
  }
  // A filter naming a selection of other clusters cannot run here.
  for (const m of fitted.query.filter.matchAll(/\bin\s+set\s+`?([A-Za-z_][A-Za-z0-9_]*)`?/g)) {
    const sel = selections.get(m[1]);
    if (!sel || sel.population !== cat.population) {
      report.push(`the filter names selection ${m[1]}, which is not of these clusters: it was cleared`);
      fitted.query.filter = '';
      break;
    }
  }
  const presentation = view.presentation ?? {};
  // An encoding by a column this revision does not have is left out too.
  const here = new Set(cat.columns.map((c) => c.id));
  for (const name of Object.keys(fitted.query.groupings ?? {})) {
    for (const p of ['id', 'size', 'reads']) here.add(`query.grouping.${name}.${p}`);
  }
  const encodings: Encodings = {
    colour: presentation.encodings?.colour ?? null,
    label: presentation.encodings?.label ?? null,
  };
  for (const k of ['colour', 'label'] as const) {
    const c = encodings[k];
    if (c && !here.has(c)) {
      report.push(`left out: the ${k} by ${c}`);
      encodings[k] = null;
    }
  }
  const state = new ExploreState({
    revision: cat.revision,
    population: cat.population,
    query: fitted.query,
    selections,
    encodings,
    focus: samePopulation && d.focus ? d.focus.cluster_id : null,
  });
  for (const v of presentation.pins ?? []) if (typeof v === 'string') state.pin(v);
  const page =
    samePopulation && d.page && d.page.population === cat.population
      ? { selection: d.page.members.digest, frame: d.page.frame, revision: cat.revision, label: d.page.label }
      : null;
  return { state, report, presentation, exact, page };
}

