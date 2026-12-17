// Saved views (docs/plans/explore-v2.md §3.11): what is saved of the state,
// and its restoration by §3.1's rules — exactly on its revision; on another
// of the same clusters with the stages that differ named; on other clusters
// with ids not used — with whatever cannot be restored left out and said.

import { describe, expect, it } from 'vitest';
import { ExploreServer, GENE, POP, REV } from '../__fixtures__/explore_server';
import { ExploreClient } from './client';
import { DEFAULT_QUERY, ExploreState, type LocalSelection } from './state';
import type { Catalogue } from './types';
import { type SavedView, VIEW_VERSION, fitQuery, restoreView, viewOf } from './view';

const BASE = '/api/transcriptome/sessions/s/runs/r';

function setup(): { server: ExploreServer; client: ExploreClient } {
  const server = new ExploreServer(BASE);
  return { server, client: new ExploreClient(BASE, server.fetch) };
}

const local = (name: string, ids: number[], extra: Partial<LocalSelection> = {}): LocalSelection => ({
  name,
  digest: `sel-${ids.join('-')}`,
  population: POP,
  revision: REV,
  count: ids.length,
  ids: BigInt64Array.from(ids.map(BigInt)),
  provenance: { kind: 'hand' },
  ...extra,
});

/** A view as the server presents it: a selection's ids inline, or not. */
function saved(over: Partial<SavedView['durable']> = {}, inline = true): SavedView {
  return {
    version: VIEW_VERSION,
    durable: {
      semantics: 1,
      run: { key: 'r', label: 'run' },
      revision: REV,
      population: POP,
      stages: { annotation: 'k-ann-1', support: 'k-sup-1' },
      query: { ...DEFAULT_QUERY, columns: ['index.cluster_id', 'index.n_reads', GENE], filter: 'index.n_reads >= 2 and index.cluster_id in set mine' },
      selections: [
        {
          name: 'mine',
          digest: 'sel-11-13',
          population: POP,
          revision: REV,
          count: 2,
          provenance: { kind: 'hand' },
          ids: inline ? [11, 13] : null,
        },
      ],
      focus: { cluster_id: 13, population: POP },
      ...over,
    },
    presentation: { workspace: 'explore', encodings: { colour: 'index.length', label: GENE }, widths: { 'index.n_reads': 120 }, leftWidth: 640 },
  };
}

describe('viewOf', () => {
  it('saves the durable state with selections by handle, and the presentation apart', async () => {
    const { client } = setup();
    const cat = await client.catalogue();
    const state = new ExploreState({ revision: REV, population: POP, focus: 12 });
    state.setQuery({ filter: 'index.n_reads >= 5', sort: [['index.length', 'ascending']] });
    state.putSelection(local('mine', [11, 13]));
    state.setEncodings({ colour: 'index.length' });
    const view = viewOf(state, { key: 'r', label: 'run' }, cat, { workspace: 'explore', widths: { 'index.length': 90 }, leftWidth: 600 });
    expect(view.version).toBe(VIEW_VERSION);
    expect(view.durable).toMatchObject({
      run: { key: 'r', label: 'run' },
      revision: REV,
      population: POP,
      stages: { annotation: 'k-ann-1', support: 'k-sup-1' },
      focus: { cluster_id: 12, population: POP },
    });
    expect(view.durable.query.filter).toBe('index.n_reads >= 5');
    expect(view.durable.query.sort).toEqual([['index.length', 'ascending']]);
    expect(view.durable.selections).toEqual([
      { name: 'mine', digest: 'sel-11-13', population: POP, revision: REV, count: 2, provenance: { kind: 'hand' } },
    ]);
    // ids never go in the view: the server reads them by handle
    expect(JSON.stringify(view)).not.toContain('"ids"');
    expect(view.presentation).toEqual({
      workspace: 'explore',
      widths: { 'index.length': 90 },
      leftWidth: 600,
      encodings: { colour: 'index.length', label: null },
      pins: [],
    });
    expect(view.durable.page).toBeNull();
    // a copy: the state moving on does not change what was saved
    state.setQuery({ filter: '' });
    expect(view.durable.query.filter).toBe('index.n_reads >= 5');
  });
});

describe('the open page and pins', () => {
  const members = { selection: 'sel-11-12-13', population: POP, count: 3, provenance: { kind: 'page', page: 'p1', frame: 12 }, revision: REV };

  it('saves the open page by its members and frame, and the pinned views', async () => {
    const { client } = setup();
    const cat = await client.catalogue();
    const state = new ExploreState({ revision: REV, population: POP });
    state.pin('detail');
    const view = viewOf(state, { key: 'r' }, cat, { workspace: 'explore' }, { members, frame: 12, label: 'gene Prm2' });
    expect(view.durable.page).toEqual({
      members: { name: 'page', digest: 'sel-11-12-13', population: POP, revision: REV, count: 3, provenance: members.provenance },
      frame: 12,
      population: POP,
      label: 'gene Prm2',
    });
    expect(view.presentation.pins).toEqual(['detail']);
  });

  const withPage = (population = POP): SavedView => {
    const v = saved();
    v.durable.page = {
      members: { name: 'page', digest: 'sel-11-12-13', population, revision: REV, count: 3, provenance: {}, ids: [11, 12, 13] },
      frame: 12,
      population,
      label: 'gene Prm2',
    };
    v.presentation.pins = ['detail'];
    return v;
  };

  it('reopens the page on the clusters it was saved on, and pins again', async () => {
    const { client } = setup();
    const r = await restoreView(client, withPage());
    expect(r.page).toEqual({ selection: 'sel-11-12-13', frame: 12, revision: REV, label: 'gene Prm2' });
    expect(r.state.pinned('detail')).toBe(true);
    expect(r.report).toEqual([]);
  });

  it('does not open a page of other clusters, and says so', async () => {
    const { server, client } = setup();
    server.population = 'pop-other';
    const r = await restoreView(client, withPage());
    expect(r.page).toBeNull();
    expect(r.report.join(' ')).toContain('its page is not opened');
  });
});

describe('restoreView', () => {
  it('restores exactly on the revision it was saved on', async () => {
    const { client } = setup();
    const r = await restoreView(client, saved());
    expect(r.exact).toBe(true);
    expect(r.report).toEqual([]);
    const s = r.state.get();
    expect(s.revision).toBe(REV);
    expect(s.population).toBe(POP);
    expect(s.query.filter).toBe('index.n_reads >= 2 and index.cluster_id in set mine');
    expect(s.query.columns).toEqual(['index.cluster_id', 'index.n_reads', GENE]);
    expect(s.focus).toBe(13);
    expect(s.encodings).toEqual({ colour: 'index.length', label: GENE });
    expect([...s.selections.get('mine')!.ids]).toEqual([11n, 13n]);
    expect(r.presentation.leftWidth).toBe(640);
  });

  it('reads a large selection by its handle (the server sent no ids)', async () => {
    const { server, client } = setup();
    server.held.set('sel-11-13', [11, 13]);
    const r = await restoreView(client, saved({}, false));
    expect([...r.state.get().selections.get('mine')!.ids]).toEqual([11n, 13n]);
    expect(server.calls.some((c) => c.path === '/selections/sel-11-13' && c.method === 'GET')).toBe(true);
  });

  it('on another revision of the same clusters keeps the ids and names the stages that differ', async () => {
    const { server, client } = setup();
    server.revision = 'rev2';
    server.stages = { annotation: 'k-ann-2', support: 'k-sup-1', grouping: 'k-g' };
    const r = await restoreView(client, saved());
    expect(r.exact).toBe(false);
    expect(r.report).toEqual([
      'revision rev1 is not available: opened on rev2',
      'stage annotation differs (k-ann-1 → k-ann-2)',
      'stage grouping differs (absent → k-g)',
    ]);
    const s = r.state.get();
    expect(s.revision).toBe('rev2');
    expect(s.focus).toBe(13);
    expect(s.query.filter).toContain('in set mine');
    expect(s.selections.get('mine')!.population).toBe(POP);
  });

  it('on a kept older revision opens that revision exactly', async () => {
    const { server, client } = setup();
    server.revision = 'rev2';
    server.kept.add(REV);
    const r = await restoreView(client, saved());
    expect(r.exact).toBe(true);
    expect(r.state.get().revision).toBe(REV);
    expect(r.report).toEqual([]);
  });

  it('on other clusters uses no id: selections unreconciled, the open cluster dropped, a filter on them cleared', async () => {
    const { server, client } = setup();
    server.revision = 'rev9';
    server.population = 'pop9';
    const r = await restoreView(client, saved());
    const s = r.state.get();
    expect(s.population).toBe('pop9');
    expect(s.focus).toBeNull();
    // kept, of their own population, for the panel to offer Reconcile
    expect(s.selections.get('mine')!.population).toBe(POP);
    expect(s.query.filter).toBe('');
    expect(r.report).toContain(
      'the clusters differ (population pop1 → pop9): ids are not used; its selections are unreconciled (reconcile them under Selections), and its open cluster is not opened',
    );
    expect(r.report).toContain('left out: the filter “index.n_reads >= 2 and index.cluster_id in set mine” (no selection mine): it was cleared');
    // stages are not compared across populations: everything differs
    expect(r.report.some((l) => l.startsWith('stage '))).toBe(false);
  });

  it('leaves out columns, groupings and sort keys this atlas cannot answer, and says so', async () => {
    const { server, client } = setup();
    server.layers = [];
    const view = saved({
      query: {
        columns: ['index.cluster_id', 'feature.gone.score', 'query.grouping.fam.size'],
        filter: '',
        sort: [['feature.gone.score', 'descending']],
        groupings: { fam: { layers: ['family'], mode: 'restrict' } as never },
        group_by: 'query.grouping.fam.id',
        group_sort: [['size', 'descending']],
      },
    });
    const r = await restoreView(client, view);
    const q = r.state.get().query;
    expect(q.columns).toEqual(['index.cluster_id']);
    expect(q.groupings).toEqual({});
    expect(q.group_by).toBeNull();
    expect(q.group_sort).toEqual([]);
    expect(q.sort).toEqual(DEFAULT_QUERY.sort);
    expect(r.report).toEqual([
      'left out: grouping fam (no layer family here)',
      'left out: column feature.gone.score',
      'left out: column query.grouping.fam.size',
      'left out: a sort key of a column not here',
      'left out: grouping by query.grouping.fam.id',
    ]);
  });

  it('leaves out an encoding by a column this atlas does not have, and says so', async () => {
    const { client } = setup();
    const view = saved();
    view.presentation = { ...view.presentation, encodings: { colour: 'feature.gone.score', label: GENE } };
    const r = await restoreView(client, view);
    expect(r.state.get().encodings).toEqual({ colour: null, label: GENE });
    expect(r.report).toEqual(['left out: the colour by feature.gone.score']);
  });

  it('names the selections it could not restore: a damaged sidecar, a handle the server let go', async () => {
    const { client } = setup();
    const view = saved({ query: { ...DEFAULT_QUERY } }, false);
    const r = await restoreView(client, view, [{ name: 'lost', error: 'its sidecar fails its SHA-256' }]);
    expect(r.state.get().selections.size).toBe(0);
    expect(r.report[0]).toBe('selection lost was not restored: its sidecar fails its SHA-256');
    expect(r.report[1]).toMatch(/^selection mine was not restored: /);
  });
});

describe('restoreView: what is restored runs (Codex, 2026-12-17)', () => {
  /** The restored state's query, as the list would send it, resolves. */
  async function runs(client: ExploreClient, state: ExploreState): Promise<void> {
    await expect(client.check(state.body({ offset: 0, limit: 10 }))).resolves.toBeTruthy();
  }

  const withQuery = (query: Partial<SavedView['durable']['query']>, selections?: SavedView['durable']['selections']) =>
    saved({ query: { ...DEFAULT_QUERY, ...query }, ...(selections ? { selections } : {}) });

  it('leaves out a grouping whose scope names a selection not restored, with what depends on it', async () => {
    const { client } = setup();
    const view = withQuery({
      columns: ['index.cluster_id', 'query.grouping.g.size'],
      filter: 'query.grouping.g.size >= 2',
      groupings: { g: { layers: ['family'], scope: 'in set lost', mode: 'restrict' } as never },
      group_by: 'query.grouping.g.id',
      group_sort: [['size', 'descending']],
    }, []);
    const r = await restoreView(client, view, [{ name: 'lost', error: 'its sidecar fails its SHA-256' }]);
    const q = r.state.get().query;
    expect(q.groupings).toEqual({});
    expect(q.group_by).toBeNull();
    expect(q.columns).toEqual(['index.cluster_id']);
    expect(q.filter).toBe('');
    expect(r.report).toEqual([
      'selection lost was not restored: its sidecar fails its SHA-256',
      'left out: grouping g (no selection lost)',
      'left out: column query.grouping.g.size (its grouping g was left out)',
      'left out: grouping by query.grouping.g.id (its grouping g was left out)',
      'left out: the filter “query.grouping.g.size >= 2” (no column query.grouping.g.size): it was cleared',
    ]);
    await runs(client, r.state);
  });

  it('leaves out a grouping whose scope names a selection of other clusters', async () => {
    const { client } = setup();
    const view = withQuery({
      filter: '',
      groupings: { g: { layers: ['family'], scope: 'in set mine', mode: 'restrict' } as never },
      group_by: 'query.grouping.g.id',
    }, [{ name: 'mine', digest: 'sel-11-13', population: 'other', revision: 'old', count: 2, provenance: { kind: 'hand' }, ids: [11, 13] }]);
    const r = await restoreView(client, view);
    expect(r.state.get().query.groupings).toEqual({});
    expect(r.report).toContain('left out: grouping g (no selection mine)');
    await runs(client, r.state);
  });

  it('clears a filter on a grouping the revision cannot make', async () => {
    const { server, client } = setup();
    server.layers = [];
    const view = withQuery({
      filter: 'query.grouping.fam.size >= 2',
      groupings: { fam: { layers: ['family'], mode: 'restrict' } as never },
    });
    const r = await restoreView(client, view);
    expect(r.state.get().query.filter).toBe('');
    expect(r.report).toEqual([
      'left out: grouping fam (no layer family here)',
      'left out: the filter “query.grouping.fam.size >= 2” (no column query.grouping.fam.size): it was cleared',
    ]);
    await runs(client, r.state);
  });

  it('clears a filter on a feature column the revision does not have', async () => {
    const { client } = setup();
    const r = await restoreView(client, withQuery({ filter: 'feature.gone.score > 1' }));
    expect(r.state.get().query.filter).toBe('');
    expect(r.report).toEqual(['left out: the filter “feature.gone.score > 1” (no column feature.gone.score): it was cleared']);
    await runs(client, r.state);
  });

  it('keeps a group order only by what the groups aggregate', async () => {
    const { client } = setup();
    const r = await restoreView(client, withQuery({
      columns: ['index.cluster_id', 'index.n_reads'],
      filter: '',
      group_by: GENE,
      group_sort: [['index.length', 'descending'], ['index.n_reads', 'ascending'], ['size', 'descending']],
    }));
    expect(r.state.get().query.group_sort).toEqual([['index.n_reads', 'ascending'], ['size', 'descending']]);
    await runs(client, r.state);
  });

  it('keeps a filter whose string merely reads like a selection (Codex, 2026-12-17)', async () => {
    const { client } = setup();
    const filter = `${GENE} contains "in set lost"`;
    const r = await restoreView(client, withQuery({ filter }));
    expect(r.state.get().query.filter).toBe(filter);
    expect(r.report).toEqual([]);
    await runs(client, r.state);
  });

  it('restores everything when everything resolves, with nothing said', async () => {
    const { client } = setup();
    const r = await restoreView(client, saved());
    expect(r.report).toEqual([]);
    await runs(client, r.state);
  });
});

describe('fitQuery', () => {
  it('keeps everything a catalogue can answer, groupings and their columns included', async () => {
    const { client } = setup();
    const cat: Catalogue = await client.catalogue();
    const q = {
      ...DEFAULT_QUERY,
      columns: ['index.cluster_id', 'query.grouping.g.size'],
      groupings: { g: { layers: ['family'], mode: 'restrict' } as never },
      group_by: 'query.grouping.g.id',
      group_sort: [['reads', 'descending']] as Array<[string, 'ascending' | 'descending']>,
    };
    const fitted = fitQuery(q, cat);
    expect(fitted.dropped).toEqual([]);
    expect(fitted.query).toEqual(q);
  });
});
