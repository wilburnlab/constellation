// Explore's client (docs/plans/explore-v2.md §4): the state owner, the
// filter text, the list over a fake server (filter bar, columns, groups by
// a column and by layers, colour), the selections (snapshot, combine,
// refresh, reconcile, a handle the server forgot), stale lists, and the
// neighbourhood.

import { tableFromArrays } from 'apache-arrow';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ExploreServer, GENE, POP, REV } from '../__fixtures__/explore_server';
import { neighboursOf } from '../__fixtures__/neighbours';
import { ExploreClient, type QueryAnswer } from './client';
import { ExploreList } from './ExploreList';
import { clause, conjoin, ident, inSet, literal, opsFor, str } from './filter_text';
import { GROUPING_ID } from './GroupPicker';
import { renderNeighbours } from './neighbours';
import { describeProvenance } from './SelectionsPanel';
import { QueryRowSource, StaleList } from './sources';
import { DEFAULT_QUERY, ExploreState, type LocalSelection } from './state';
import type { CatalogueColumn, QueryBody, QueryMeta } from './types';

const BASE = '/api/transcriptome/sessions/s/runs/r';

async function settle(rounds = 25): Promise<void> {
  for (let i = 0; i < rounds; i += 1) await new Promise((r) => setTimeout(r, 0));
}

const sel = (name: string, extra: Partial<LocalSelection> = {}): LocalSelection => ({
  name,
  digest: `d-${name}`,
  population: POP,
  revision: REV,
  count: 2,
  ids: BigInt64Array.from([1n, 2n]),
  provenance: { kind: 'hand' },
  ...extra,
});

describe('ExploreState', () => {
  it('commits snapshots with a version and says which parts changed', () => {
    const s = new ExploreState();
    const parts: string[][] = [];
    s.bus.on('state:changed', (e) => parts.push(e.parts));
    const first = s.get();
    s.setQuery({ filter: 'index.n_reads >= 5' });
    s.setQuery({ filter: 'index.n_reads >= 5' }); // no change, no commit
    s.setEncodings({ colour: 'index.length' });
    s.focus(7);
    s.setRevision('r2', 'p2');
    expect(parts).toEqual([['query'], ['encodings'], ['focus'], ['revision']]);
    expect(s.version).toBe(4);
    expect(first.query.filter).toBe(DEFAULT_QUERY.filter);
    expect(Object.isFrozen(s.get())).toBe(true);
    expect(() => {
      (s.get().query as { filter: string }).filter = 'x';
    }).toThrow();
  });

  it('keeps a pinned view deaf to focus and selections, not to the query', () => {
    const s = new ExploreState();
    const heard: string[] = [];
    s.on('detail', 'focus:cluster', () => heard.push('focus'));
    s.on('detail', 'selection:changed', () => heard.push('selection'));
    s.on('detail', 'state:changed', () => heard.push('state'));
    s.pin('detail');
    s.focus(3);
    s.putSelection(sel('a'));
    s.setQuery({ filter: '' });
    s.pin('detail', false);
    s.focus(4);
    expect(heard).toEqual(['state', 'state', 'state', 'state', 'focus']);
  });

  it('sends its query with the current population’s selections only', () => {
    const s = new ExploreState({ revision: REV, population: POP });
    s.putSelection(sel('mine'));
    s.putSelection(sel('theirs', { population: 'other' }));
    s.setQuery({ groupings: { g: { layers: ['family'] } }, group_by: GROUPING_ID, group_sort: [['size', 'descending']] });
    const body = s.body({ offset: 0, limit: 10 });
    expect(body.revision).toBe(REV);
    expect(body.population).toBe(POP);
    expect(Object.keys(body.selections!)).toEqual(['mine']);
    expect(body.selections!.mine).toEqual({ digest: 'd-mine', population: POP, count: 2 });
    expect(body.groupings).toEqual({ g: { layers: ['family'] } });
    expect(body.group_by).toBe(GROUPING_ID);
    expect(body.group_sort).toEqual([['size', 'descending']]);
    // A caller that asks for rows (a colour range) turns grouping off.
    const rows = s.body({ offset: 0, limit: 1 }, { group_by: null });
    expect(rows.group_by).toBeNull();
    expect(rows.group_sort).toBeUndefined();
    expect(s.selectionByDigest('d-theirs')?.name).toBe('theirs');
    s.removeSelection('mine');
    expect(s.body({ offset: 0, limit: 1 }).selections).toBeUndefined();
  });
});

describe('filter text', () => {
  const c = (type: string, extra: Partial<CatalogueColumn> = {}) => ({ id: 'index.n_reads', type, role: 'index', levels: null, ...extra }) as CatalogueColumn;

  it('quotes what the grammar cannot read bare', () => {
    expect(ident('index.n_reads')).toBe('index.n_reads');
    expect(ident('feature.grouping-family.size')).toBe('feature.grouping-family.size');
    expect(ident('set')).toBe('`set`');
    expect(ident('has space')).toBe('`has space`');
    expect(ident('tick`s')).toBe('`tick``s`');
    expect(str('say "hi"\\\n\t\u0001')).toBe('"say \\"hi\\"\\\\\\n\\t\\u0001"');
    expect(inSet('s1')).toBe('in set s1');
    expect(inSet('null')).toBe('in set `null`');
  });

  it('writes one clause of the column’s type, or says why not', () => {
    expect(clause(c('int'), '>=', '5')).toEqual({ text: 'index.n_reads >= 5' });
    expect(clause(c('int'), '>=', '5.5')).toEqual({ error: '"5.5" is not a int' });
    expect(clause(c('float'), '<', '1e-3')).toEqual({ text: 'index.n_reads < 1e-3' });
    expect(clause(c('int'), 'in', '1, 2,3')).toEqual({ text: 'index.n_reads in [1, 2, 3]' });
    expect(clause(c('int'), 'in', ' , ')).toEqual({ error: 'give values separated by commas' });
    expect(clause(c('string'), 'contains', 'ab"c')).toEqual({ text: 'index.n_reads contains "ab\\"c"' });
    expect(clause(c('int'), 'is null', '')).toEqual({ text: 'index.n_reads is null' });
    expect(clause(c('string', { role: 'feature_state' }), 'is', 'hit')).toEqual({ text: 'index.n_reads is hit' });
    expect('error' in clause(c('string', { role: 'feature_state' }), 'is', 'maybe')).toBe(true);
    expect(literal(c('binary'), 'AB01')).toBe('x"ab01"');
    expect(literal(c('binary'), 'abc')).toBeNull();
    expect(literal(c('bool'), 'yes')).toBeNull();
    expect(opsFor(c('string', { role: 'feature_state' }))).toEqual(['is']);
    expect(opsFor(c('string', { levels: ['a'] }))).not.toContain('contains');
    expect(conjoin('', 'a')).toBe('a');
    expect(conjoin(' x or y ', 'a')).toBe('(x or y) and (a)');
  });
});

describe('row sources', () => {
  const meta = (rows_id: string, revision = REV): QueryMeta =>
    ({ query: {}, id: 'q', rows_id, groups_id: 'g', filter: '', revision, population: POP, total: 400, kind: 'rows', groupings: {} }) as QueryMeta;
  const answer = (rows_id: string, revision?: string): QueryAnswer => ({ table: tableFromArrays({ x: [1] }), meta: meta(rows_id, revision), total: 400 });

  it('asks its later pages for the revision of its first', async () => {
    const sent: Array<string | null | undefined> = [];
    const replies = [answer('L', 'rev-a'), answer('L', 'rev-a')];
    const client = { query: async (b: { revision?: string | null }) => (sent.push(b.revision), replies.shift()!) } as unknown as ExploreClient;
    const src = new QueryRowSource({ client, body: (w) => ({ columns: [], filter: '', sort: [], window: w, revision: null }) });
    const signal = new AbortController().signal;
    await src.fetch(0, 200, signal);
    await src.fetch(200, 200, signal);
    expect(sent).toEqual([null, 'rev-a']);
    expect(src.total()).toBe(400);
  });

  it('refuses a page of another list and says so', async () => {
    const replies = [answer('L1'), answer('L2')];
    const client = { query: async () => replies.shift()! } as unknown as ExploreClient;
    const onStale = vi.fn();
    const src = new QueryRowSource({ client, onStale, body: (w) => ({ columns: [], filter: '', sort: [], window: w }) });
    const signal = new AbortController().signal;
    await src.fetch(0, 200, signal);
    await expect(src.fetch(200, 200, signal)).rejects.toBeInstanceOf(StaleList);
    expect(onStale).toHaveBeenCalledTimes(1);
  });
});

describe('ExploreList', () => {
  let host: HTMLElement;
  let server: ExploreServer;
  let state: ExploreState;
  let list: ExploreList;

  beforeEach(() => {
    host = document.createElement('div');
    document.body.appendChild(host);
    server = new ExploreServer(BASE);
    state = new ExploreState();
  });

  afterEach(() => {
    list?.dispose();
    state.dispose();
    host.remove();
    for (const p of document.querySelectorAll('.xp-popover')) p.remove();
  });

  async function mount(opts: { autoFocus?: boolean } = {}): Promise<void> {
    list = new ExploreList({
      host,
      client: new ExploreClient(BASE, server.fetch as typeof fetch),
      state,
      schedule: (fn) => queueMicrotask(fn),
      viewportHeight: () => 400,
      ...opts,
    });
    await list.mount();
    await settle();
  }

  const rows = () => Array.from(host.querySelectorAll('.xp-table .ct-spacer > .ct-row')) as HTMLElement[];
  const status = () => host.querySelector('.xp-status')!.textContent;
  const lastQuery = () => server.queries().at(-1)!;
  const button = (root: ParentNode, text: string) =>
    Array.from(root.querySelectorAll('button')).find((b) => b.textContent === text) as HTMLButtonElement;
  const filterInput = () => host.querySelector('.xp-filter-input') as HTMLInputElement;
  const applyFilter = async (text: string) => {
    filterInput().value = text;
    button(host.querySelector('.xp-filter')!, 'Apply').click();
    await settle();
  };

  it('reads the catalogue, pins its revision and lists with the label feature added', async () => {
    await mount({ autoFocus: true });
    expect(server.calls[0].path).toBe('/columns');
    expect(state.get().revision).toBe(REV);
    expect(state.get().population).toBe(POP);
    const q = server.queries();
    expect(q).toHaveLength(1);
    expect(q[0].columns).toEqual(['index.cluster_id', 'index.n_reads', 'index.length', 'index.protein_length', GENE]);
    expect(q[0].filter).toBe('index.n_reads >= 2');
    expect(q[0].sort).toEqual([['index.n_reads', 'descending']]);
    expect(q[0].revision).toBe(REV);
    expect(rows()).toHaveLength(5);
    expect(status()).toBe('5 clusters');
    // Explore opens the first listed cluster by itself.
    expect(state.get().focus).toBe(11);
    expect(rows()[0].classList.contains('xp-focus')).toBe(true);
    rows()[2].querySelector('.ct-cell')!.dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(state.get().focus).toBe(13);
  });

  it('marks where the server refused the filter', async () => {
    await mount();
    await applyFilter('index.n_reads >= 2 !! x');
    const err = host.querySelector('.xp-filter-error') as HTMLElement;
    expect(err.hidden).toBe(false);
    expect(err.textContent).toBe('unexpected "!!"');
    expect(filterInput().classList.contains('xp-invalid')).toBe(true);
    const mirror = host.querySelector('.xp-filter-mirror') as HTMLElement;
    expect(mirror.hidden).toBe(false);
    expect(mirror.querySelector('mark')!.textContent).toBe('!!');
    expect(mirror.textContent).toBe('index.n_reads >= 2 !! x');
    // A good filter clears it.
    await applyFilter('index.n_reads >= 5');
    expect(err.hidden).toBe(true);
    expect(rows()).toHaveLength(3);
  });

  it('builds a condition onto the filter, refusing a value of the wrong type', async () => {
    await mount();
    const builder = host.querySelector('.xp-builder') as HTMLElement;
    button(host.querySelector('.xp-filter-line')!, '+').click();
    expect(builder.hidden).toBe(false);
    const colSel = builder.querySelector('.xp-builder-col') as HTMLSelectElement;
    expect(colSel.value).toBe('index.n_reads');
    const opSel = builder.querySelector('.xp-builder-op') as HTMLSelectElement;
    opSel.value = '>=';
    opSel.dispatchEvent(new Event('change'));
    const value = builder.querySelector('input.xp-builder-value') as HTMLInputElement;
    value.value = 'five';
    const before = server.queries().length;
    button(builder, 'Add').click();
    await settle();
    expect(builder.querySelector('.xp-builder-msg')!.textContent).toBe('"five" is not a int');
    expect(server.queries()).toHaveLength(before);
    value.value = '7';
    button(builder, 'Add').click();
    await settle();
    expect(lastQuery().filter).toBe('(index.n_reads >= 2) and (index.n_reads >= 7)');
    expect(rows()).toHaveLength(2);
  });

  it('changes the query’s columns from the picker', async () => {
    await mount();
    (host.querySelector('.xp-controls button') as HTMLButtonElement).click(); // Columns
    const picker = document.querySelector('.xp-columns') as HTMLElement;
    expect(picker.hidden).toBe(false);
    expect(Array.from(picker.querySelectorAll('.xp-columns-section')).map((e) => e.textContent)).toEqual(['Index', 'annotation · read_vote']);
    const box = picker.querySelector('input[data-column="index.length"]') as HTMLInputElement;
    expect(box.checked).toBe(true);
    box.checked = false;
    box.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();
    expect(state.get().query.columns).not.toContain('index.length');
    expect(lastQuery().columns).not.toContain('index.length');
    const heads = Array.from(host.querySelectorAll('.xp-table .ct-hcell')).map((h) => (h as HTMLElement).dataset.column);
    expect(heads).toEqual(['index.cluster_id', 'index.n_reads', 'index.protein_length', GENE]);
  });

  it('groups by a column, and opens a group as a list of its members', async () => {
    await mount();
    button(host, 'Group').click();
    const pop = document.querySelector('.xp-group') as HTMLElement;
    const column = pop.querySelector('.xp-group-column') as HTMLSelectElement;
    expect(Array.from(column.options).map((o) => o.value)).toContain(GENE);
    column.value = GENE;
    column.dispatchEvent(new Event('change'));
    button(pop, 'Apply').click();
    await settle();
    const q = lastQuery();
    expect(q.group_by).toBe(GENE);
    // A group list fetches only the columns that aggregate.
    expect(q.columns).toEqual(['index.n_reads', 'index.length']);
    expect(status()).toBe('3 groups');
    expect(rows()).toHaveLength(3);
    list.list!.toggle(0);
    await settle();
    const members = lastQuery();
    expect(members.group_key).toBe('A');
    expect(members.group_by).toBe(GENE);
    expect(members.columns).toContain('index.cluster_id');
    const inner = list.list!.membersOf(0)!;
    expect(inner.row(0).get('index.cluster_id')).toBe(11n);
    expect(inner.row(1).get('index.cluster_id')).toBe(12n);
  });

  it('takes a group order by a column off with the column (Codex, 2026-12-17)', async () => {
    await mount();
    state.setQuery({ group_by: GENE, group_sort: [['index.length', 'descending'], ['size', 'descending']] });
    await settle();
    expect(lastQuery().group_sort).toEqual([['index.length', 'descending'], ['size', 'descending']]);
    (host.querySelector('.xp-controls button') as HTMLButtonElement).click(); // Columns
    const picker = document.querySelector('.xp-columns') as HTMLElement;
    const box = picker.querySelector('input[data-column="index.length"]') as HTMLInputElement;
    box.checked = false;
    box.dispatchEvent(new Event('change', { bubbles: true }));
    await settle();
    expect(state.get().query.group_sort).toEqual([['size', 'descending']]);
    const q = lastQuery();
    expect(q.group_sort).toEqual([['size', 'descending']]);
    // what is sent resolves: the server's own check refuses nothing
    await expect(new ExploreClient(BASE, server.fetch).check(q as unknown as QueryBody)).resolves.toBeTruthy();
    // a column that does not aggregate never orders the groups
    state.setQuery({ group_sort: [['index.protein_length', 'ascending']] });
    expect(state.get().query.group_sort).toEqual([]);
    // no grouping, no group order
    state.setQuery({ group_by: GENE, group_sort: [['size', 'ascending']] });
    state.setQuery({ group_by: null });
    expect(state.get().query.group_sort).toEqual([]);
  });

  it('groups by the components of layers, with a scope, and reports them', async () => {
    await mount();
    button(host, 'Group').click();
    const pop = document.querySelector('.xp-group') as HTMLElement;
    const box = pop.querySelector('input[data-layer="family"]') as HTMLInputElement;
    box.checked = true;
    box.dispatchEvent(new Event('change', { bubbles: true }));
    (pop.querySelector('input.xp-group-edge[data-layer="family"]') as HTMLInputElement).value = 'identity >= 0.9';
    (pop.querySelector('.xp-group-scope') as HTMLInputElement).value = 'index.n_reads >= 2';
    button(pop, 'Apply').click();
    await settle();
    const q = lastQuery();
    expect(q.group_by).toBe(GROUPING_ID);
    expect(q.groupings).toEqual({ g: { layers: [{ name: 'family', filter: 'identity >= 0.9' }], mode: 'restrict', scope: 'index.n_reads >= 2' } });
    expect(status()).toBe('2 groups · 5 clusters in scope · largest 3');
    expect(rows()[0].textContent).toContain('11');
    // A layer the revision does not hold: the picker and the status say so.
    server.layers = [];
    state.setQuery({ groupings: { g: { layers: ['nope'] } } });
    await settle();
    expect(status()).toBe('the grouping was refused: no layer nope');
    expect(pop.querySelector('.xp-group-msg')!.textContent).toBe('groupings.g.layers: no layer nope');
  });

  it('keeps a grouping the query uses when the list is grouped otherwise (Codex, 2026-12-17)', async () => {
    await mount();
    const check = (q: unknown) => new ExploreClient(BASE, server.fetch).check(q as QueryBody);
    const pick = (mode: string, setup?: (pop: HTMLElement) => void) => {
      button(host, 'Group').click();
      const pop = document.querySelector('.xp-group') as HTMLElement;
      setup?.(pop);
      const radio = pop.querySelector(`input[type=radio][value="${mode}"]`) as HTMLInputElement;
      radio.checked = true;
      button(pop, 'Apply').click();
    };
    const layer = (pop: HTMLElement, scope: string) => {
      (pop.querySelector('input[data-layer="family"]') as HTMLInputElement).checked = true;
      (pop.querySelector('.xp-group-scope') as HTMLInputElement).value = scope;
    };
    const family = { layers: ['family'], mode: 'restrict' };
    pick('layers', (pop) => layer(pop, ''));
    await settle();
    state.setQuery({ filter: 'query.grouping.g.size >= 2' });
    await settle();
    // no groups: g stays, since the filter is on it
    pick('none');
    await settle();
    let q = lastQuery();
    expect(q.group_by).toBeUndefined();
    expect(q.groupings).toEqual({ g: family });
    await expect(check(q)).resolves.toBeTruthy();
    // another definition does not take g's name, whose filter means g as it was
    pick('layers', (pop) => layer(pop, 'index.n_reads >= 3'));
    await settle();
    q = lastQuery();
    expect(q.group_by).toBe('query.grouping.g2.id');
    expect(q.groupings).toEqual({ g: family, g2: { ...family, scope: 'index.n_reads >= 3' } });
    expect(q.filter).toBe('query.grouping.g.size >= 2');
    await expect(check(q)).resolves.toBeTruthy();
    // by a column: g2 used by nothing now goes, g stays
    pick('column', (pop) => ((pop.querySelector('select') as HTMLSelectElement).value = GENE));
    await settle();
    q = lastQuery();
    expect(q.group_by).toBe(GENE);
    expect(q.groupings).toEqual({ g: family });
    await expect(check(q)).resolves.toBeTruthy();
    // the filter cleared: nothing uses g, and no groups drops it
    state.setQuery({ filter: '' });
    pick('none');
    await settle();
    expect(lastQuery().groupings).toBeUndefined();
    // the same definition as one held is that one, not a copy
    state.setQuery({ filter: 'query.grouping.g.size >= 1', groupings: { g: family } as never });
    await settle();
    pick('layers', (pop) => layer(pop, ''));
    await settle();
    expect(lastQuery().group_by).toBe('query.grouping.g.id');
    expect(lastQuery().groupings).toEqual({ g: family });
  });

  it('colours rows by a count over the range of the list', async () => {
    await mount();
    const colour = host.querySelector('.xp-colour') as HTMLSelectElement;
    colour.value = 'index.n_reads';
    colour.dispatchEvent(new Event('change'));
    await settle();
    const ends = server.queries().filter((b) => b.window.limit === 1);
    expect(ends.map((b) => b.sort)).toEqual([[['index.n_reads', 'ascending']], [['index.n_reads', 'descending']]]);
    for (const b of ends) expect(b.filter).toBe('(index.n_reads >= 2) and (index.n_reads is not null)');
    const colours = rows().map((r) => r.dataset.colour);
    expect(colours.every(Boolean)).toBe(true);
    expect(new Set(colours).size).toBe(5);
  });

  it('snapshots the list, shows only it, and gives the server its ids again when it forgot them', async () => {
    await mount();
    button(host, 'Selections').click();
    await applyFilter('index.n_reads >= 5');
    button(host.querySelector('.xp-selections')!, 'Snapshot list').click();
    await settle();
    const s1 = state.get().selections.get('s1')!;
    expect(s1.count).toBe(3);
    expect(Array.from(s1.ids)).toEqual([11n, 12n, 13n]);
    expect(s1.provenance.kind).toBe('query');
    expect(host.querySelector('.xp-sel-prov')!.textContent).toBe('filter index.n_reads >= 5');
    await applyFilter('');
    expect(rows()).toHaveLength(6);
    server.forget();
    button(host.querySelector('.xp-sel-row')!, 'Show only').click();
    await settle();
    expect(state.get().query.filter).toBe('in set s1');
    // The query named a handle the server no longer held: the ids went up
    // again and the page was asked again.
    const upload = server.calls.find((c) => c.path === '/selections' && c.method === 'POST')!;
    expect(upload.body!.ids).toEqual([11, 12, 13]);
    expect(upload.body!.population).toBe(POP);
    expect(lastQuery().selections.s1.digest).toBe(s1.digest);
    expect(rows()).toHaveLength(3);
    expect(status()).toBe('3 clusters');
  });

  it('combines checked selections, refreshes one for review and accepts it', async () => {
    await mount();
    button(host, 'Selections').click();
    const panel = host.querySelector('.xp-selections') as HTMLElement;
    await applyFilter('index.n_reads >= 5');
    button(panel, 'Snapshot list').click();
    await settle();
    state.focus(16);
    button(panel, 'Open cluster').click();
    await settle();
    expect(state.get().selections.get('s2')!.count).toBe(1);
    for (const box of panel.querySelectorAll('.xp-sel-row input[type=checkbox]')) {
      (box as HTMLInputElement).checked = true;
      box.dispatchEvent(new Event('change'));
    }
    (panel.querySelector('button[data-op="union"]') as HTMLButtonElement).click();
    await settle();
    const s3 = state.get().selections.get('s3')!;
    expect(Array.from(s3.ids)).toEqual([11n, 12n, 13n, 16n]);
    expect(describeProvenance(s3.provenance)).toMatch(/^union of /);
    // s1's query now finds more: the review says what changed, Accept keeps it.
    const s1 = state.get().selections.get('s1')!;
    state.putSelection({ ...s1, provenance: { kind: 'query', query: { ...(s1.provenance.query as object), filter: 'index.n_reads >= 3' } } });
    await settle();
    button(panel.querySelector('.xp-sel-row')!, 'Refresh').click();
    await settle();
    const review = panel.querySelector('.xp-sel-review') as HTMLElement;
    expect(review.hidden).toBe(false);
    expect(review.textContent).toContain('s1: +1 −0 (by id)');
    expect(review.textContent).toContain('added: 14');
    expect(state.get().selections.get('s1')!.count).toBe(3); // nothing replaced yet
    button(review, 'Accept').click();
    expect(state.get().selections.get('s1')!.count).toBe(4);
    expect(review.hidden).toBe(true);
  });

  it('reconciles a selection of another population, uploading it when needed', async () => {
    await mount();
    button(host, 'Selections').click();
    const panel = host.querySelector('.xp-selections') as HTMLElement;
    state.putSelection(sel('old', { population: 'pop0', revision: 'rev0', digest: 'd-old', ids: BigInt64Array.from([11n, 99n]), count: 2 }));
    await settle();
    const row = panel.querySelector('.xp-sel-row') as HTMLElement;
    expect(row.classList.contains('xp-sel-foreign')).toBe(true);
    expect(button(row, 'Show only')).toBeUndefined();
    button(row, 'Reconcile').click();
    await settle();
    const calls = server.calls.map((c) => c.path).filter((p) => p.startsWith('/selections'));
    expect(calls).toEqual(['/selections/reconcile', '/selections', '/selections/reconcile']);
    const got = state.get().selections.get('old')!;
    expect(got.population).toBe(POP);
    expect(Array.from(got.ids)).toEqual([11n]);
    expect(status()).toBe('old: 1 clusters by consensus; 1 not in this revision');
  });

  it('reads a list again from its first page when a page answers another list', async () => {
    await mount();
    expect(server.queries()).toHaveLength(1);
    server.bumpList = 1;
    list.list!.scrollToIndex(5);
    // Only six rows: force a second page by asking the source directly.
    const src = (list.list as unknown as { source: QueryRowSource }).source;
    await expect(src.fetch(200, 200, new AbortController().signal)).rejects.toBeInstanceOf(StaleList);
    await settle();
    // The list was built again and read from offset 0.
    expect(lastQuery().window.offset).toBe(0);
    expect(rows()).toHaveLength(5);
  });
});

describe('neighbours', () => {
  it('names each layer of the route’s own answer (a list of layer records)', () => {
    // Codex, 2026-12-17: the renderer read the list as an object by name
    // and showed 0, 1, … for the layers.
    const opened: number[] = [];
    const box = renderNeighbours(neighboursOf(21), (id) => opened.push(id), 3);
    const layers = Array.from(box.querySelectorAll('.xp-nb-layer')) as HTMLElement[];
    expect(layers.map((l) => l.dataset.layer)).toEqual([
      'contained', 'equivalent', 'protein_homology', 'same_gene', 'same_protein', 'shared_reads',
    ]);
    expect(layers[0].textContent).toBe('contained (2):←20→22');
    expect(layers[1].textContent).toBe('equivalent (0):—');
    expect(layers[3].textContent).toBe('same_gene (6 in its class, by 20):181921… 3 more');
    const link = layers[0].querySelector('.xp-nb-link') as HTMLElement;
    expect(link.title.split('\n')).toContain('truncation 5p');
    link.click();
    expect(opened).toEqual([20]);
    // an attribute past 2^53 stays exact
    const big = renderNeighbours(neighboursOf(19), () => {});
    const gene = big.querySelector('[data-layer="same_gene"] .xp-nb-link') as HTMLElement;
    expect(gene.title).toContain('gene_id 9007199254740999');
  });

  it('lists a relation’s edges heaviest first, as links, and says how many more', () => {
    const opened: number[] = [];
    const box = renderNeighbours(
      {
        cluster_id: 11,
        revision: REV,
        layers: [
          {
            layer: 'sequence',
            family: 'relation',
            directed: true,
            total: 3,
            edges: [
              { cluster_id: 12, direction: 'out', weight: 0.9, attrs: { relation: 'contained' } },
              { cluster_id: 13, direction: 'in', weight: 0.5 },
              { cluster_id: '9007199254740993', direction: 'both', weight: 0.1 },
            ],
          },
          {
            layer: 'same_protein', family: 'equivalence', directed: false, total: 2, class: 11,
            members: [{ cluster_id: 11, direction: 'member' }, { cluster_id: 14, direction: 'member' }],
          },
          { layer: 'empty', family: 'relation', directed: false, total: 0, edges: [] },
        ],
      },
      (id) => opened.push(id),
      2,
    );
    const layers = Array.from(box.querySelectorAll('.xp-nb-layer')) as HTMLElement[];
    expect(layers.map((l) => l.dataset.layer)).toEqual(['empty', 'same_protein', 'sequence']);
    expect(layers[0].textContent).toBe('empty (0):—');
    expect(layers[1].textContent).toBe('same_protein (2 in its class, by 11):1114');
    expect(layers[2].textContent).toBe('sequence (3):→12←13… 1 more');
    const link = layers[2].querySelector('.xp-nb-link') as HTMLElement;
    expect(link.title).toBe('weight 0.9\nrelation contained');
    link.click();
    expect(opened).toEqual([12]);
    expect(renderNeighbours({ cluster_id: 1, revision: REV, layers: [] }, () => {}).textContent).toBe('this revision holds no layers');
  });
});
