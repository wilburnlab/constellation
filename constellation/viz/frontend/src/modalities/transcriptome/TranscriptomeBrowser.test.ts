import { Bool, Int32, Int64, Schema, Table, Uint8, tableToIPC, vectorFromArray } from 'apache-arrow';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { pageMeta, pageTableBytes } from './__fixtures__/page';
import { STORE_REVISION, storeMeta, storeTables } from './__fixtures__/store';
import { supportMeta, supportTables } from './__fixtures__/support';
import { RunList } from './RunList';
import { TranscriptomeBrowser, parseInitial, parseTemplate } from './TranscriptomeBrowser';
import { FLAG_COLOURS, type SupportView } from './SupportView';
import type { ExploreState } from './explore/state';
import type { SavedView } from './explore/view';
import type { RunInfo, SupportMeta } from './types';

const SID = 's1';
const KEY = 'src-run';
const BASE = `/api/transcriptome/sessions/${SID}/runs/${KEY}`;

const RUN: RunInfo = {
  key: KEY,
  label: 'em_run',
  path: '/data/em_run',
  finished: true,
  rounds: [1],
  n_clusters: 3,
  n_reads: 110,
  has_cluster_nodes: true,
  has_mstep_record: true,
  has_compact_evidence: true,
  has_round_params: true,
  samples: { '0': 'testis_a', '1': 'testis_b', '2': 'testis_c' },
  demux_dir: '/data/demux',
};

function clusterPage(): Table {
  return new Table({
    cluster_id: vectorFromArray([42n, 7n, 3n], new Int64()),
    n_reads: vectorFromArray([6n, 4n, 2n], new Int64()),
    length: vectorFromArray([12, 900, 400], new Int32()),
    protein_length: vectorFromArray([0, 250, 80], new Int32()),
    rebuilt: vectorFromArray([false, true, false], new Bool()),
    n_absorbed: vectorFromArray([0n, 2n, 0n], new Int64()),
  });
}

const DETAIL = {
  cluster_id: 42,
  n_reads: 6,
  n_unique_sequences: 6,
  orf_start: 0,
  orf_end: 0,
  length: 12,
  protein_length: 0,
  round: 1,
  parent_template_id: 7,
  haplotype_id: 0,
  node_template_id: 1099511627776,
  rebuilt: false,
  n_absorbed: 0,
  consensus_content_id: '9007199254740993',
  protein_content_id: null,
  protein: null,
  samples: [
    { sample_id: 0, sample: 'testis_a', count: 2, tpm: 10 },
    { sample_id: 1, sample: 'testis_b', count: 3, tpm: 15 },
  ],
};

// ── Explore's routes (docs/plans/explore-v2.md), as a fake server answers them

const POPULATION = 'e5426c7e9e9338a929b6ccac62c309a0';
const index = (id: string, label: string, kind: string, units: string | null = null) => ({
  id, label, role: 'index', owner: 'index', provenance: 'the index', licence: 'constellation', type: 'int', kind,
  levels: null, units, description: label, feature_set: null, state_column: null,
  reducer: kind === 'count' ? 'sum' : null, filterable: true, sortable: true,
});
const CATALOGUE_COLUMNS = [
  index('index.cluster_id', 'cluster_id', 'id'),
  index('index.n_reads', 'n_reads', 'count', 'reads'),
  index('index.length', 'length', 'length', 'nt'),
  index('index.protein_length', 'protein_length', 'length', 'aa'),
];

/** The layers the catalogue offers (a test of the gene's page sets it). */
let catalogueLayers: string[] = [];

function catalogue(revision: string) {
  return {
    revision, population: POPULATION, semantics: 1, n_rows: 3,
    capabilities: { features: false, layers: catalogueLayers, relations: false, samples: true, metadata: false, quantities: false, fasta: true, grouping_layers: catalogueLayers },
    columns: CATALOGUE_COLUMNS,
  };
}

const ROWS: Record<string, bigint[] | number[]> = {
  'index.cluster_id': [42n, 7n, 3n],
  'index.n_reads': [6n, 4n, 2n],
  'index.length': [12, 900, 400],
  'index.protein_length': [0, 250, 80],
  // the same_gene grouping's components (a page of a cluster's gene)
  'query.grouping.gene.id': [100n, 100n, 200n],
};

/** A query's answer: the asked columns of the three clusters, its window. */
function queryAnswer(body: Record<string, unknown>, revision: string): Response {
  const w = (body.window ?? { offset: 0, limit: 200 }) as { offset: number; limit: number };
  const cols: Record<string, unknown> = {};
  for (const id of ['index.cluster_id', ...((body.columns as string[]) ?? [])]) {
    const v = ROWS[id];
    if (!v || id in cols) continue;
    const slice = v.slice(w.offset, w.offset + w.limit);
    cols[id] = typeof slice[0] === 'bigint' || id === 'index.cluster_id' ? vectorFromArray(slice as bigint[], new Int64()) : vectorFromArray(slice as number[], new Int32());
  }
  const meta = {
    query: { ...body, revision }, id: 'q1', rows_id: 'rows1', groups_id: 'groups1', filter: String(body.filter ?? ''),
    revision, population: POPULATION, total: 3, kind: 'rows', groupings: {},
  };
  const t = new Table(cols as never);
  const withMeta = new Table(new Schema(t.schema.fields, new Map([['constellation.query', JSON.stringify(meta)]])), t.batches);
  return new Response(tableToIPC(withMeta, 'stream') as Uint8Array<ArrayBuffer>, {
    status: 200,
    headers: { 'X-Total-Rows': '3', 'X-Atlas-Revision': revision, 'X-Query-Id': 'q1' },
  });
}

/** Explore's routes of the run at ``base``, or null. */
function exploreRoute(path: string, base: string, init: RequestInit | undefined, revision: string, bodies?: unknown[]): Response | null {
  if (path === `${base}/columns`) return new Response(JSON.stringify(catalogue(revision)), { status: 200 });
  if (path === `${base}/query` && init?.method === 'POST') {
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    bodies?.push(body);
    return queryAnswer(body, (body.revision as string) ?? revision);
  }
  if (path === `${base}/query/check` && init?.method === 'POST') {
    // every query here resolves (the checks themselves: explore/view.test.ts)
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    return new Response(JSON.stringify({ query: body, revision, population: POPULATION }), { status: 200 });
  }
  if (path === `${base}/selections/query` && init?.method === 'POST') {
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;
    bodies?.push({ snapshot: body });
    const ids = vectorFromArray([42n, 7n], new Int64());
    const t = new Table({ cluster_id: ids });
    const meta = { selection: 'sel-gene', population: POPULATION, count: 2, provenance: { kind: 'query' }, revision };
    const withMeta = new Table(new Schema(t.schema.fields, new Map([['constellation.selection', JSON.stringify(meta)]])), t.batches);
    return new Response(tableToIPC(withMeta, 'stream') as Uint8Array<ArrayBuffer>, { status: 200 });
  }
  if (path === `${base}/pages` && init?.method === 'POST') {
    bodies?.push({ page: JSON.parse(String(init.body)) });
    return new Response(JSON.stringify(pageMeta()), { status: 200 });
  }
  const pageTable = path.match(/\/pages\/\w+\/(rows|departures|insertions)$/);
  if (pageTable && path.startsWith(base)) {
    return new Response(pageTableBytes(pageTable[1] as 'rows') as Uint8Array<ArrayBuffer>, { status: 200 });
  }
  return null;
}

/** The browser as the tests make it: lists drawn on microtasks. */
const TEST_OPTS = { schedule: (fn: () => void) => queueMicrotask(fn) };

interface Server {
  urls: string[];
  meta: (url: URL) => SupportMeta;
  bodies?: unknown[];
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (input: string, init?: RequestInit) => {
    server.urls.push(input);
    const url = new URL(input, 'http://x');
    const path = url.pathname;
    const explore = exploreRoute(path, BASE, init, 'rev-current', server.bodies);
    if (explore) return explore;
    const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });
    const arrow = (t: Table, headers: Record<string, string> = {}) =>
      new Response(tableToIPC(t, 'stream') as Uint8Array<ArrayBuffer>, { status: 200, headers });
    if (path === `/api/transcriptome/sessions/${SID}/runs`) return json([RUN]);
    if (path === `${BASE}/clusters`) return arrow(clusterPage(), { 'X-Total-Rows': '3' });
    const table = path.match(/\/support\/(\w+)$/);
    if (table) return arrow(supportTables()[table[1]]);
    if (path.endsWith('/support')) return json(server.meta(url));
    if (path === `${BASE}/clusters/42`) return json(DETAIL);
    return new Response('not found', { status: 404 });
  });
}

async function flush(): Promise<void> {
  for (let i = 0; i < 20; i += 1) await new Promise((r) => setTimeout(r, 0));
}

let host: HTMLElement;
let browser: TranscriptomeBrowser | null = null;
let server: Server;

beforeEach(() => {
  // jsdom has no canvas; say so quietly (the matrix is drawn on export).
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
  host = document.createElement('div');
  document.body.appendChild(host);
  server = {
    urls: [],
    meta: (url) =>
      url.pathname.includes('/templates/')
        ? supportMeta({ space: (url.searchParams.get('space') as 'frame') ?? 'consensus' })
        : supportMeta({
            kind: 'node',
            cluster_id: 42,
            haplotype_id: 0,
            reference: url.searchParams.get('node') === 'pooled' ? 'pooled' : '0',
            space: (url.searchParams.get('space') as 'frame') ?? 'consensus',
          }),
  };
  install(server);
});

afterEach(() => {
  catalogueLayers = [];
  browser?.dispose();
  browser = null;
  host.remove();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** Mount, and pick the first cluster. */
async function open(): Promise<SupportView> {
  browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
  await browser.mount();
  await flush();
  (host.querySelector('.tx-runlist .ct-row[data-index="0"] .ct-cell') as HTMLElement).click();
  await flush();
  return (browser as unknown as { support: SupportView }).support;
}

describe('TranscriptomeBrowser', () => {
  it('opens nothing until a cluster is picked (the largest can take a minute)', async () => {
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(server.urls.some((u) => u.includes('/support'))).toBe(false);
    expect(host.querySelector('.tx-loading')!.textContent).toContain('Pick a cluster');
  });

  it('opens what its URL names', async () => {
    expect(parseInitial('#cluster=42')).toEqual({ cluster: 42 });
    expect(parseInitial('#template=12:13194139969773')).toEqual({ template: { round: 12, templateId: 13194139969773 } });
    expect(parseInitial('#template=12:#1234')).toEqual({ template: { round: 12, templateId: 12 * 2 ** 40 + 1234 } });
    expect(parseInitial('#nothing')).toBeUndefined();
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { template: { round: 1, templateId: 7 } } });
    await browser.mount();
    await flush();
    expect(server.urls.filter((u) => u.includes('/rounds/1/templates/7/support'))).toHaveLength(7);
  });

  it('lists the run’s clusters and opens the first, its detail and its support', async () => {
    await open();
    const page = server.urls.find((u) => u.startsWith(`${BASE}/clusters?`))!;
    const q = new URL(page, 'http://x').searchParams;
    expect(Object.fromEntries(q)).toEqual({
      sort: 'n_reads',
      descending: 'true',
      min_reads: '2',
      offset: '0',
      limit: '200',
    });
    expect(host.querySelectorAll('.tx-runlist .ct-spacer > .ct-row')).toHaveLength(3);
    expect(host.querySelector('.tx-picker-status')!.textContent).toBe('3 clusters');
    const selected = host.querySelector('.tx-runlist .ct-row.selected') as HTMLElement;
    expect(selected.dataset.index).toBe('0');
    expect(selected.children[0].textContent).toBe('42');
    // One summary and the six tables, all for this cluster's own node.
    const support = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(support).toHaveLength(7);
    for (const u of support) expect(u).toContain('node=cluster&space=consensus');
    expect(host.querySelector('.tx-detail-title')!.textContent).toBe('cluster 42');
    expect(host.querySelector('.tx-detail')!.textContent).toContain('9007199254740993');
    expect(host.querySelectorAll('.tx-sample')).toHaveLength(2);
  });

  it('draws the tracks, the arcs and a verified status', async () => {
    await open();
    const foot = host.querySelector('.tx-foot')!.textContent!;
    expect(foot).toContain('✓ verified against the run');
    expect(foot).toContain('6 reads (5 voted in the PWM)');
    expect(host.querySelectorAll('.tx-tracks path.tx-arc')).toHaveLength(1);
    const options = Array.from(host.querySelectorAll('.tx-support select')[0].querySelectorAll('option')).map(
      (o) => (o as HTMLOptionElement).value,
    );
    expect(options).toEqual(['cluster', 'pooled', '0', '1']);
    // Node boundaries over the matrix.
    expect(host.querySelector('.canvas-layer-overlay')!.textContent).toContain('node 1');
  });

  it('clicking an arc sorts the reads by their state at its columns', async () => {
    await open();
    (host.querySelector('.tx-tracks path.tx-arc') as SVGPathElement).dispatchEvent(
      new MouseEvent('click', { bubbles: true }),
    );
    expect(host.querySelector('.tx-foot')!.textContent).toContain('rows by their state at columns 4 and 9');
    (Array.from(host.querySelectorAll('.tx-support .tx-btn')).find((b) => b.textContent === 'Default order') as HTMLButtonElement).click();
    expect(host.querySelector('.tx-foot')!.textContent).not.toContain('rows by their state');
  });

  it('compare re-reads the pooled template in frame space and keeps the differing columns', async () => {
    await open();
    const before = server.urls.length;
    (Array.from(host.querySelectorAll('.tx-support .tx-btn')).find((b) => b.textContent === 'Compare nodes') as HTMLButtonElement).click();
    await flush();
    const again = server.urls.slice(before);
    expect(again).toHaveLength(7);
    for (const u of again) expect(u).toContain('node=pooled&space=frame');
    const foot = host.querySelector('.tx-foot')!.textContent!;
    expect(foot).toContain('2 columns where the nodes differ');
    expect(foot).toContain('reference pooled consensus');
  });

  it('a replay that is not the run says so', async () => {
    const meta = server.meta;
    server.meta = (url) => ({ ...meta(url), verified: false, mismatch: ['columns: minor_frac differs'] });
    await open();
    expect(host.querySelector('.tx-foot')!.textContent).toContain('✗ not the run: columns: minor_frac differs');
  });

  it('opens a template by its number within a round the run finished', async () => {
    await open();
    const rounds = Array.from(host.querySelectorAll('.tx-round option')).map((o) => (o as HTMLOptionElement).value);
    expect(rounds).toEqual(['1']); // only the rounds the run has
    (host.querySelector('.tx-tid') as HTMLInputElement).value = '#7';
    (Array.from(host.querySelectorAll('.tx-top .tx-btn')).find((b) => b.textContent === 'Open') as HTMLButtonElement).click();
    await flush();
    const id = 2 ** 40 + 7;
    expect(server.urls.some((u) => u.includes(`/rounds/1/templates/${id}/support?node=pooled&space=consensus`))).toBe(true);
    expect(host.querySelector('.tx-title')!.textContent).toBe('round 1 · template #7');
    expect(parseTemplate(12, '13194139969773')).toBe(13194139969773);
    expect(parseTemplate(12, '1234')).toBe(12 * 2 ** 40 + 1234);
    expect(parseTemplate(12, 'x')).toBeNull();
    // Only ids a JavaScript number holds exactly.
    expect(parseTemplate(12, '9'.repeat(400))).toBeNull();
    expect(parseTemplate(12, String(2 ** 53))).toBeNull();
    expect(parseInitial('#template=12:' + '9'.repeat(30))).toBeUndefined();
  });

  it('says what is shown, how to move, and what the colours mean', async () => {
    await open();
    const summary = host.querySelector('.tx-summary')!.textContent!;
    expect(summary).toContain('Cluster 42 is node 0 of round 0 · template #7');
    expect(summary).toContain('split into 2 nodes (4 · 2 reads)');
    expect(summary).toContain('2 candidate columns');
    expect(host.querySelector('.tx-hint')!.textContent).toContain('shift + wheel: zoom reads');
    expect(host.querySelector('.tx-legend')!.textContent).toContain('arc: differ together');
    expect(host.querySelector('.tx-legend')!.textContent).toContain('testis_b');
  });

  it('zooms the reads from its buttons', async () => {
    const support = await open();
    const view = () => (support as unknown as { view: { y: [number, number] } }).view.y;
    expect(view()).toEqual([0, 6]);
    const btn = (label: string, n = 0) =>
      Array.from(host.querySelectorAll('.tx-viewbar .tx-btn')).filter((b) => b.textContent === label)[n] as HTMLButtonElement;
    btn('+').click();
    expect(view()[1] - view()[0]).toBeCloseTo(4);
    btn('All').click();
    expect(view()).toEqual([0, 6]);
  });

  it('exports the view as one SVG, the small matrix as vectors', async () => {
    const support = await open();
    const svg = support.exportSvg()!;
    expect(svg).toContain('<svg');
    expect(svg).toContain('tx-arc');
    expect(svg).not.toContain('Raster:');
    // The matrix cell holds rects (spans and ticks), not an image.
    expect((svg.match(/<rect/g) ?? []).length).toBeGreaterThan(10);
  });

  it('exports only the view asked for, under its own name', async () => {
    const support = await open();
    const ok = support.exportSvg()!;
    expect(ok).toContain('Support of cluster 42 (consensus coordinates)');
    const save = host.querySelector('.tx-btn[title^="vector"]') as HTMLButtonElement;
    expect(save.disabled).toBe(false);

    // A new selection whose replay is still running: nothing to export,
    // since the data on hand is cluster 42's.
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const real = globalThis.fetch;
    vi.stubGlobal('fetch', async (input: string) => {
      if (input.includes('/clusters/7/')) await gate;
      return real(input);
    });
    const pending = support.show({ kind: 'cluster', clusterId: 7 });
    await flush();
    expect(support.exportSvg()).toBeNull();
    expect(save.disabled).toBe(true);
    release();
    await pending;

    // A selection that fails: still nothing, not cluster 42 under 3's name.
    vi.stubGlobal('fetch', async () => new Response(JSON.stringify({ detail: 'no such cluster' }), { status: 404 }));
    await support.show({ kind: 'cluster', clusterId: 3 });
    expect(support.exportSvg()).toBeNull();
    expect(save.disabled).toBe(true);
  });

  it('a sibling node is described as itself, not as the cluster', async () => {
    server.meta = (url) =>
      supportMeta({
        kind: 'node',
        cluster_id: 42,
        haplotype_id: 0,
        reference: url.searchParams.get('node') === 'cluster' ? '0' : String(url.searchParams.get('node')),
      });
    const support = await open();
    expect(support.describeView()).toContain('Cluster 42 is node 0');
    const nodeSel = host.querySelector('.tx-support select') as HTMLSelectElement;
    nodeSel.value = '1';
    nodeSel.dispatchEvent(new Event('change'));
    await flush();
    const text = support.describeView();
    expect(text).toContain('Node 1 of');
    expect(text).toContain('beside cluster 42 (node 0)');
    expect(text).not.toContain('Cluster 42 is node');
    expect(support.exportSvg()).toContain('cluster 42, node 1 of its template (consensus coordinates)');
  });

  it('a cluster detail still on its way is dropped when the run changes', async () => {
    const other = { ...RUN, key: 'src-other', label: 'other_run' };
    let answer!: (r: Response) => void;
    const late = new Promise<Response>((r) => (answer = r));
    const real = globalThis.fetch;
    vi.stubGlobal('fetch', async (input: string) => {
      const path = new URL(input, 'http://x').pathname;
      if (path === `/api/transcriptome/sessions/${SID}/runs`)
        return new Response(JSON.stringify([RUN, other]), { status: 200 });
      if (path === `${BASE}/clusters/42`) return late;
      return real(input.replace('src-other', KEY));
    });
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    (host.querySelector('.tx-runlist .ct-row[data-index="0"] .ct-cell') as HTMLElement).click();
    await flush();
    const runSel = host.querySelector('.tx-top select') as HTMLSelectElement;
    runSel.value = 'src-other';
    runSel.dispatchEvent(new Event('change'));
    await flush();
    answer(new Response(JSON.stringify(DETAIL), { status: 200 }));
    await flush();
    expect(host.querySelector('.tx-detail')?.textContent ?? '').not.toContain('cluster 42');
  });

  it('dispose removes the widget and drops late replies', async () => {
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    const mounting = browser.mount();
    browser.dispose();
    await mounting;
    await flush();
    expect(host.querySelector('.tx-browser')).toBeNull();
    browser = null;
  });
});

// ── Explore and Inspect (docs/plans/transcriptome-atlas.md, PR1) ─────

const EVIDENCE = {
  source_round: 1,
  source_template_id: 7,
  haplotype_id: 0,
  n_assigned: 36,
  n_members_used: 12,
  subsample_fraction: 1 / 3,
  replay_verified: true,
  mapping: 'replay' as const,
  detail: null,
};

/** The session's one run is `run`; a store request is answered as the
 *  atlas's (kind `store`, with its evidence's provenance). */
function serve(run: RunInfo): void {
  const inner = globalThis.fetch;
  const replayMeta = server.meta;
  server.meta = (url) =>
    url.searchParams.get('source') === 'store'
      ? supportMeta({
          kind: 'store',
          source: 'store',
          cluster_id: 42,
          haplotype_id: 0,
          reference: 'cluster',
          verification: { kind: 'content_id', passed: true, detail: [] },
          nodes: [{ haplotype_id: 0, n_reads: 6 }],
          revision: '20261203T000000Z-abcdef12',
          evidence: EVIDENCE,
        })
      : replayMeta(url);
  vi.stubGlobal('fetch', async (input: string, init?: RequestInit) => {
    if (new URL(input, 'http://x').pathname === `/api/transcriptome/sessions/${SID}/runs`) {
      server.urls.push(input);
      return new Response(JSON.stringify([run]), { status: 200 });
    }
    return inner(input, init);
  });
}

const BOTH: RunInfo = { ...RUN, capabilities: { store: true, replay: true } };

function wsButton(name: 'Explore' | 'Inspect'): HTMLButtonElement {
  return Array.from(host.querySelectorAll('.tx-workspace .tx-btn')).find((b) => b.textContent === name) as HTMLButtonElement;
}

describe('Explore and Inspect', () => {
  it('a run with an atlas opens in Explore, its first cluster read from the store', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(browser.currentWorkspace).toBe('explore');
    expect(wsButton('Explore').classList.contains('active')).toBe(true);
    const support = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(support).toHaveLength(7);
    for (const u of support) expect(u).toContain('source=store');
    // The six tables are of the revision the summary named.
    const tables = support.filter((u) => /\/support\/\w+\?/.test(u));
    expect(tables).toHaveLength(6);
    for (const u of tables) expect(u).toContain('revision=20261203T000000Z-abcdef12');
    // The summary is of the revision the list is of (its catalogue's).
    expect(support.filter((u) => !/\/support\/\w+\?/.test(u))[0]).toContain('revision=rev-current');
    // One node, one space, nothing to compare; no template to open here.
    const selects = host.querySelectorAll('.tx-support select');
    expect((selects[0] as HTMLSelectElement).hidden).toBe(true);
    expect((selects[1] as HTMLSelectElement).hidden).toBe(true);
    expect((host.querySelector('.tx-top .tx-field:not(.tx-workspace)') as HTMLElement).hidden).toBe(true);
    // The arcs are said to be the M-step's, of its template's sample.
    const summary = host.querySelector('.tx-summary')!.textContent!;
    expect(summary).toContain('M-step evidence (round 1, template 7, ');
    expect(summary).toContain('12 of its 36 reads');
    expect(summary).toContain('not these reads');
    expect(host.querySelector('.tx-foot')!.textContent).toContain('the consensus checked against its digest');
    expect(location.hash).toBe('#run=src-run&cluster=42&ws=explore');
  });

  it('opens a page of a cluster’s gene over the support view, and closes it', async () => {
    catalogueLayers = ['same_gene'];
    server.bodies = [];
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    const gene = host.querySelector('.tx-gene-page') as HTMLButtonElement;
    expect(gene).not.toBeNull();
    gene.click();
    await flush();
    const bodies = server.bodies as Array<Record<string, any>>;
    // the cluster's component of same_gene, snapshotted, then the page on it
    const snap = bodies.find((b) => b.snapshot)!.snapshot;
    expect(snap.groupings).toEqual({ gene: { layers: ['same_gene'] } });
    expect(snap.group_by).toBe('query.grouping.gene.id');
    expect(snap.group_key).toBe(100);
    expect(bodies.find((b) => b.page)!.page).toEqual({ selection: 'sel-gene', frame: 42, revision: 'rev-current' });
    const page = browser.pageView!;
    expect(page.loaded!.rows).toHaveLength(9);
    expect(host.querySelector('.tx-page')).not.toBeNull();
    expect((host.querySelector('.tx-support') as HTMLElement).hidden).toBe(true);
    expect(host.querySelector('.tx-page .tx-title')!.textContent).toContain('the gene of cluster 42');
    (host.querySelector('.tx-page-close') as HTMLButtonElement).click();
    expect(browser.pageView).toBeNull();
    expect(host.querySelector('.tx-page')).toBeNull();
    expect((host.querySelector('.tx-support') as HTMLElement).hidden).toBe(false);
  });

  it('offers no gene page without the same_gene layer', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(host.querySelector('.tx-gene-page')).toBeNull();
  });

  it('Inspect re-reads the cluster by replay, and back', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    server.urls.length = 0;
    wsButton('Inspect').click();
    await flush();
    const replayed = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(replayed).toHaveLength(7);
    for (const u of replayed) expect(u).toContain('source=replay');
    expect((host.querySelectorAll('.tx-support select')[0] as HTMLSelectElement).hidden).toBe(false);
    expect(location.hash).toBe('#run=src-run&cluster=42&ws=inspect');
    server.urls.length = 0;
    wsButton('Explore').click();
    await flush();
    expect(server.urls.filter((u) => u.includes('source=store'))).toHaveLength(7);
  });

  it('opening a template from Explore replays the template, not the cluster first', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    server.urls.length = 0;
    (Array.from(host.querySelectorAll('.tx-detail .tx-btn')).find((b) => b.textContent?.startsWith('Open its template')) as HTMLButtonElement).click();
    await flush();
    expect(browser.currentWorkspace).toBe('inspect');
    expect(server.urls.filter((u) => u.includes('/clusters/42/support'))).toHaveLength(0);
    expect(server.urls.filter((u) => u.includes('/rounds/1/templates/7/support'))).toHaveLength(7);
  });

  it('a workspace the run cannot serve is offered disabled, with why', async () => {
    serve({ ...RUN, capabilities: { store: true, replay: false } });
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(wsButton('Inspect').disabled).toBe(true);
    expect(wsButton('Inspect').title).toContain('needs the run');
    expect(Array.from(host.querySelectorAll('.tx-detail .tx-btn')).some((b) => b.textContent?.startsWith('Open its template'))).toBe(false);
    browser.dispose();
    browser = null;
    host.innerHTML = '';
    serve(RUN); // a server from before the atlas: replay only
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(browser.currentWorkspace).toBe('inspect');
    expect(wsButton('Explore').disabled).toBe(true);
    expect(wsButton('Explore').title).toContain('transcriptome atlas');
  });

  it('the URL names the workspace, and is followed where the run serves it', async () => {
    expect(parseInitial('#cluster=42&ws=explore')).toEqual({ cluster: 42, workspace: 'explore' });
    expect(parseInitial('#ws=inspect')).toEqual({ workspace: 'inspect' });
    expect(parseInitial('#cluster=42&ws=other')).toEqual({ cluster: 42 });
    serve(BOTH);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { cluster: 42, workspace: 'inspect' } });
    await browser.mount();
    await flush();
    expect(browser.currentWorkspace).toBe('inspect');
    const support = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(support.length).toBeGreaterThan(0);
    for (const u of support) expect(u).toContain('source=replay');
  });
});

// ── review of the atlas (2026-12-07, V2 and V4-V6) ────────────────────

const RUN_A: RunInfo = { ...RUN, key: 'run-a', label: 'A', capabilities: { store: true, replay: true } };
const RUN_B: RunInfo = { ...RUN, key: 'run-b', label: 'B', capabilities: { store: false, replay: true } };

interface Runs {
  urls: string[];
  bodies: unknown[];
  /** A response to use instead, by URL substring. */
  fail: Record<string, { status: number; detail: string }>;
}

/** The session's runs; a store request is answered with the store-shaped
 *  fixture (the reader's own output), a replay with the template's; a list
 *  of a run with an atlas says its revision. */
function serveRuns(runs: RunInfo[], opts: { revision?: string; total?: number } = {}): Runs {
  const state: Runs = { urls: [], bodies: [], fail: {} };
  vi.stubGlobal('fetch', async (input: string, init?: RequestInit) => {
    state.urls.push(input);
    for (const [part, f] of Object.entries(state.fail)) {
      if (input.includes(part)) return new Response(JSON.stringify({ detail: f.detail }), { status: f.status });
    }
    const url = new URL(input, 'http://x');
    const path = url.pathname;
    const json = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });
    const arrow = (t: Table, headers: Record<string, string> = {}) =>
      new Response(tableToIPC(t, 'stream') as Uint8Array<ArrayBuffer>, { status: 200, headers });
    if (path === `/api/transcriptome/sessions/${SID}/runs`) return json(runs);
    const m = path.match(/\/runs\/([^/]+)\/(.*)$/);
    if (!m) return new Response('not found', { status: 404 });
    const run = runs.find((r) => r.key === m[1])!;
    const rest = m[2];
    const explore = exploreRoute(path, `/api/transcriptome/sessions/${SID}/runs/${run.key}`, init, opts.revision ?? 'rev-current', state.bodies);
    if (explore) return explore;
    const store = url.searchParams.get('source') === 'store';
    if (rest === 'clusters') {
      const headers: Record<string, string> = { 'X-Total-Rows': String(opts.total ?? 3) };
      if (run.capabilities?.store && opts.revision) headers['X-Atlas-Revision'] = opts.revision;
      return arrow(clusterPage(), headers);
    }
    const table = rest.match(/\/support\/(\w+)$/);
    if (table) return arrow((store ? storeTables() : supportTables())[table[1]]);
    const cid = Number(rest.match(/^clusters\/(\d+)/)?.[1]);
    if (rest.endsWith('/support')) {
      return json(
        store
          ? { ...storeMeta(), cluster_id: cid }
          : supportMeta({ kind: 'node', cluster_id: cid, haplotype_id: 0, reference: '0' }),
      );
    }
    if (/^clusters\/\d+$/.test(rest)) return json({ ...DETAIL, cluster_id: cid });
    return new Response('not found', { status: 404 });
  });
  return state;
}

function chooseRun(key: string): void {
  const sel = host.querySelector('.tx-top select.tx-select') as HTMLSelectElement;
  sel.value = key;
  sel.dispatchEvent(new Event('change'));
}

describe('review of the atlas: the browser', () => {
  it('a run switch starts clean, and the URL names the run (V2)', async () => {
    const runs = serveRuns([RUN_B, RUN_A]);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { cluster: 42, workspace: 'inspect' } });
    await browser.mount();
    await flush();
    expect(location.hash).toBe('#run=run-b&cluster=42&ws=inspect');
    runs.urls.length = 0;
    chooseRun('run-a');
    await flush();
    // Run A's cluster 42 is another transcript: nothing of it is opened, and
    // the URL no longer names a cluster.
    expect(location.hash).toBe('#run=run-a&ws=inspect');
    expect(runs.urls.some((u) => u.includes('/runs/run-a/clusters/42'))).toBe(false);
    expect(host.querySelector('.tx-detail')!.textContent).toBe('');
    runs.urls.length = 0;
    chooseRun('run-b');
    await flush();
    // The URL's cluster was for the first run shown, once.
    expect(runs.urls.some((u) => u.includes('/clusters/42'))).toBe(false);
    expect(location.hash).toBe('#run=run-b&ws=inspect');
  });

  it('opens the run the URL names first (V2)', async () => {
    expect(parseInitial('#run=run-a&cluster=42&ws=explore')).toEqual({ run: 'run-a', cluster: 42, workspace: 'explore' });
    expect(parseInitial('#run=run-a')).toEqual({ run: 'run-a' });
    expect(parseInitial('#run=run-a&template=1:7')).toEqual({ run: 'run-a', template: { round: 1, templateId: 2 ** 40 + 7 } });
    const runs = serveRuns([RUN_B, RUN_A]);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { run: 'run-a', cluster: 42 } });
    await browser.mount();
    await flush();
    expect((host.querySelector('.tx-top select.tx-select') as HTMLSelectElement).value).toBe('run-a');
    expect(runs.urls.some((u) => u.includes('/runs/run-a/clusters/42/support?') && u.includes('source=store'))).toBe(true);
    browser.dispose();
    host.innerHTML = '';
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { run: 'gone', cluster: 42 } });
    await browser.mount();
    await flush();
    expect((host.querySelector('.tx-top select.tx-select') as HTMLSelectElement).value).toBe('run-b');
  });

  it('the list, the detail and Explore\'s support are of the catalogue\'s revision (V5)', async () => {
    const runs = serveRuns([RUN_A], { revision: 'rev1', total: 10 });
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    // The catalogue is read for the revision published; every query names it.
    expect(runs.urls.find((u) => u.includes('/columns'))).not.toContain('revision=');
    expect(runs.bodies.length).toBeGreaterThan(0);
    for (const b of runs.bodies) expect((b as { revision: string }).revision).toBe('rev1');
    expect(runs.urls).toContain(`/api/transcriptome/sessions/${SID}/runs/run-a/clusters/42?revision=rev1`);
    const summary = runs.urls.find((u) => /\/clusters\/42\/support\?/.test(u))!;
    expect(summary).toContain('source=store');
    expect(summary).toContain('revision=rev1');
    // A replay is of the run: Inspect sends no revision, and lists the run's
    // own index.
    runs.urls.length = 0;
    wsButton('Inspect').click();
    await flush();
    for (const u of runs.urls.filter((x) => x.includes('/support'))) {
      expect(u).toContain('source=replay');
      expect(u).not.toContain('revision=');
    }
    expect(runs.urls.some((u) => u.includes('/run-a/clusters?'))).toBe(true);
    expect(host.querySelector('.tx-runlist')).not.toBeNull();
    expect(host.querySelector('.xp-list')).toBeNull();
  });

  it('draws, counts and legends the store\'s flags; the identity names its source (V4)', async () => {
    serveRuns([RUN_A]);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    const summary = host.querySelector('.tx-summary')!.textContent!;
    expect(summary).toContain('4 flagged');
    expect(summary).toContain('3 with an extent not judged');
    const fills = new Set(Array.from(host.querySelectorAll('.tx-side rect[x="4"]')).map((r) => r.getAttribute('fill')));
    expect(fills).toEqual(new Set([FLAG_COLOURS.refused, FLAG_COLOURS.unplaced, FLAG_COLOURS.unjudged]));
    const legend = host.querySelector('.tx-legend')!.textContent!;
    expect(legend).toContain('extent not judged');
    expect(legend).toContain("identity to the cluster's consensus");
    expect(legend).not.toContain('identity to the template');
    wsButton('Inspect').click();
    await flush();
    expect(host.querySelector('.tx-legend')!.textContent).toContain('identity to the consensus shown');
  });

  it('says so when no read\'s extent was judged (a run from before the rule)', async () => {
    serveRuns([RUN_A]);
    const real = globalThis.fetch;
    vi.stubGlobal('fetch', async (input: string, init?: RequestInit) => {
      const response = await real(input, init);
      if (!/\/support\/reads\?/.test(input) || !input.includes('source=store')) return response;
      // Every placed read unjudged, nothing refused: em_261116's case.
      const t = storeTables().reads;
      const placement = Array.from({ length: t.numRows }, (_, i) => (Number(t.getChild('placement')!.get(i)) & 1 ? 17 : 0));
      const cols: Record<string, unknown> = {};
      for (const f of t.schema.fields) cols[f.name] = f.name === 'placement' ? vectorFromArray(placement, new Uint8()) : t.getChild(f.name)!;
      return new Response(tableToIPC(new Table(cols as never), 'stream') as Uint8Array<ArrayBuffer>, { status: 200 });
    });
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    const summary = host.querySelector('.tx-summary')!.textContent!;
    expect(summary).toContain('the run had no end tolerance, so no read’s extent was judged');
    expect(summary).toContain('1 flagged');
  });

  it('an export says what made it and whose the arcs are (C6)', async () => {
    serveRuns([RUN_A]);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    const support = (browser as unknown as { support: SupportView }).support;
    const explore = support.exportSvg()!;
    expect(explore).toContain(`Explore: the atlas (revision ${STORE_REVISION}), every member aligned afresh`);
    wsButton('Inspect').click();
    await flush();
    const inspect = support.exportSvg()!;
    expect(inspect).toContain('Inspect: the M-step replayed');
    const title = (svg: string) => svg.match(/<title>([^<]*)<\/title>/)![1];
    expect(title(explore)).not.toBe(title(inspect));
  });

  it('a failed request shows what the server said (V6)', async () => {
    const runs = serveRuns([RUN_A]);
    runs.fail['/clusters/42/support?'] = {
      status: 409,
      detail: 'the run was finalized again after atlas revision r1 was made from it',
    };
    runs.fail['/clusters/42?'] = { status: 404, detail: 'atlas r1: no cluster 42' };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(host.querySelector('.tx-loading')!.textContent).toContain('the run was finalized again');
    delete runs.fail['/clusters/42/support?'];
    runs.fail['/support/arcs?'] = { status: 409, detail: 'not the store its stamp describes' };
    wsButton('Inspect').click();
    await flush();
    expect(host.querySelector('.tx-loading')!.textContent).toContain('arcs: 409 not the store its stamp describes');
  });
});

describe('RunList', () => {
  const q: Array<() => void> = [];
  const schedule = (fn: () => void) => queueMicrotask(fn);

  it('aborts the page it superseded, and a disposed list stops its fetch (V6)', async () => {
    const signals: AbortSignal[] = [];
    vi.stubGlobal('fetch', (_input: string, init?: RequestInit) => {
      signals.push(init!.signal!);
      return new Promise<Response>((_resolve, reject) => {
        init!.signal!.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')));
      });
    });
    const list = new RunList({ host, base: BASE, onSelect: () => {}, schedule });
    list.load();
    await flush();
    list.load();
    await flush();
    expect(signals).toHaveLength(2);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);
    list.dispose();
    expect(signals[1].aborted).toBe(true);
    expect(q).toHaveLength(0);
  });

  it('offers the atlas\'s sorts only from an atlas, worst first (V6)', async () => {
    const urls: string[] = [];
    vi.stubGlobal('fetch', async (input: string) => {
      urls.push(input);
      return new Response(tableToIPC(clusterPage(), 'stream') as Uint8Array<ArrayBuffer>, { status: 200, headers: { 'X-Total-Rows': '3' } });
    });
    const header = (l: RunList, id: string) => l.root.querySelector(`.ct-hcell[data-column="${id}"]`) as HTMLElement | null;
    const plain = new RunList({ host, base: BASE, onSelect: () => {}, schedule });
    expect(header(plain, 'median_aln_identity')).toBeNull();
    plain.dispose();
    const atlas = new RunList({ host, base: BASE, onSelect: () => {}, atlas: true, schedule });
    atlas.load();
    await flush();
    urls.length = 0;
    header(atlas, 'median_aln_identity')!.click();
    await flush();
    expect(urls.at(-1)).toContain('sort=median_aln_identity');
    expect(urls.at(-1)).toContain('descending=false');
    header(atlas, 'n_unplaced')!.click();
    await flush();
    expect(urls.at(-1)).toContain('sort=n_unplaced');
    expect(urls.at(-1)).toContain('descending=true');
    atlas.dispose();
  });

  it('later pages ask for the revision of the first; a new listing does not (V5)', async () => {
    const urls: string[] = [];
    vi.stubGlobal('fetch', async (input: string) => {
      urls.push(input);
      return new Response(tableToIPC(clusterPage(), 'stream') as Uint8Array<ArrayBuffer>, {
        status: 200,
        headers: { 'X-Total-Rows': '1000', 'X-Atlas-Revision': 'rev1' },
      });
    });
    const list = new RunList({ host, base: BASE, onSelect: () => {}, atlas: true, schedule, viewportHeight: () => 220 });
    list.load();
    await flush();
    expect(urls[0]).not.toContain('revision=');
    expect(list.listRevision).toBe('rev1');
    list.list.scrollTop = 500 * 22;
    await flush();
    const later = urls.filter((u) => /offset=[1-9]/.test(u));
    expect(later.length).toBeGreaterThan(0);
    for (const u of later) expect(u).toContain('revision=rev1');
    urls.length = 0;
    (list.root.querySelector('.ct-hcell[data-column="length"]') as HTMLElement).click();
    await flush();
    expect(urls[0]).toContain('sort=length');
    expect(urls[0]).not.toContain('revision=');
    list.dispose();
  });
});

// ---------------------------------------------------------------------------
// Saved views (docs/plans/explore-v2.md §3.11): Save view, and a view
// restored from the URL with what changed said.

interface SavedRoutes {
  posts: Array<Record<string, unknown>>;
  order: string[];
  /** Answers to the next POSTs to /api/saved-sessions, in turn. */
  answers: Array<{ status: number; body: unknown }>;
  /** What GET /api/saved-sessions/{slug} answers. */
  payload: Record<string, unknown> | null;
}

function serveViews(run: RunInfo): SavedRoutes & Runs {
  const runs = serveRuns([run], { revision: 'rev-current' });
  const inner = globalThis.fetch;
  const routes: SavedRoutes & Runs = Object.assign(runs, { posts: [], order: [], answers: [], payload: null } as SavedRoutes);
  vi.stubGlobal('fetch', async (input: string, init?: RequestInit) => {
    const path = new URL(input, 'http://x').pathname;
    const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
    if (path === `/api/sessions/${SID}/manifest`) {
      return json({ sources: [{ source_id: run.key, path: '/data/em_run', kind: 'em_run', label: 'em_run', demux_dir: null }] });
    }
    if (path === '/api/saved-sessions' && init?.method === 'POST') {
      routes.order.push('save');
      routes.posts.push(JSON.parse(String(init.body)));
      const a = routes.answers.shift() ?? { status: 201, body: { slug: 'my-view', generation: 1, label: 'my view' } };
      return json(a.body, a.status);
    }
    if (path.startsWith('/api/saved-sessions/')) {
      return routes.payload ? json(routes.payload) : json({ detail: 'no such saved session' }, 404);
    }
    if (path === `/api/transcriptome/sessions/${SID}/runs/${run.key}/selections` && init?.method === 'POST') {
      routes.order.push('upload');
      return json({ selection: 'd-mine', population: POPULATION, count: 2, provenance: {}, revision: 'rev-current' });
    }
    return inner(input, init);
  });
  return routes;
}

const STORED: RunInfo = { ...RUN, capabilities: { store: true, replay: true } };

function savedView(over: Partial<SavedView['durable']> = {}, presentation: Partial<SavedView['presentation']> = {}): SavedView {
  return {
    version: 1,
    durable: {
      semantics: 1,
      run: { key: KEY, label: 'em_run' },
      revision: 'rev-current',
      population: POPULATION,
      stages: {},
      query: {
        columns: ['index.cluster_id', 'index.n_reads'],
        filter: 'index.n_reads >= 3',
        sort: [['index.n_reads', 'descending']],
        groupings: {},
        group_by: null,
        group_sort: [],
      },
      selections: [
        { name: 'mine', digest: 'd-mine', population: POPULATION, revision: 'rev-current', count: 2, provenance: {}, ids: [42, 43] },
      ],
      focus: { cluster_id: 42, population: POPULATION },
      ...over,
    },
    presentation: {
      workspace: 'explore',
      encodings: { colour: null, label: null },
      widths: { 'index.n_reads': 150 },
      leftWidth: 700,
      selectionsOpen: true,
      ...presentation,
    },
  };
}

function exploreStateOf(b: TranscriptomeBrowser): ExploreState {
  return (b as unknown as { exploreState: ExploreState }).exploreState;
}

async function save(name?: string): Promise<void> {
  const input = host.querySelector('.tx-view-name') as HTMLInputElement;
  if (name !== undefined) input.value = name;
  (host.querySelector('.tx-save .tx-btn') as HTMLButtonElement).click();
  await flush();
}

describe('saved views', () => {
  beforeEach(() => history.replaceState(null, '', '/'));

  it('saves the Explore view by handle, then over itself by generation, and never over a newer save', async () => {
    const routes = serveViews(STORED);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    expect((host.querySelector('.tx-save') as HTMLElement).hidden).toBe(false);
    const state = exploreStateOf(browser);
    state.setQuery({ filter: 'index.n_reads >= 3' });
    state.putSelection({
      name: 'mine', digest: 'd-mine', population: POPULATION, revision: 'rev-current', count: 2,
      ids: BigInt64Array.from([42n, 43n]), provenance: { kind: 'hand' },
    });
    await flush();
    await save('my view');
    const first = routes.posts[0] as { view: SavedView } & Record<string, unknown>;
    expect(first).toMatchObject({
      modality: 'transcriptome',
      label: 'my view',
      sources: [{ path: '/data/em_run', kind: 'em_run', label: 'em_run', demux_dir: null }],
    });
    expect('slug' in first).toBe(false);
    expect('generation' in first).toBe(false);
    expect(first.view.durable).toMatchObject({ revision: 'rev-current', population: POPULATION, run: { key: KEY } });
    expect(first.view.durable.query.filter).toBe('index.n_reads >= 3');
    expect(first.view.durable.selections).toEqual([
      { name: 'mine', digest: 'd-mine', population: POPULATION, revision: 'rev-current', count: 2, provenance: { kind: 'hand' } },
    ]);
    expect(first.view.presentation.workspace).toBe('explore');
    expect(browser.savedView).toEqual({ slug: 'my-view', generation: 1 });
    expect(location.hash).toContain('view=my-view');

    // the same name: over itself, naming the generation it wrote
    routes.answers.push({ status: 409, body: { detail: { error: 'generation', generation: 3, saved_at: '2026-12-15T00:00:00Z' } } });
    await save();
    expect(routes.posts[1]).toMatchObject({ slug: 'my-view', generation: 1 });
    expect(host.querySelector('.tx-message')!.textContent).toContain('was saved again elsewhere (at 2026-12-15T00:00:00Z)');
    expect(browser.savedView).toEqual({ slug: null, generation: null });
    expect(location.hash).not.toContain('view=');

    // after the conflict a Save makes a new view of this one
    routes.answers.push({ status: 201, body: { slug: 'my-view-2', generation: 1, label: 'my view' } });
    await save();
    expect('slug' in routes.posts[2]).toBe(false);
    expect(browser.savedView.slug).toBe('my-view-2');
  });

  it('keeps the open page in the view and opens it again on restore (§3.11)', async () => {
    const routes = serveViews(STORED);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    await browser.openPage({ selection: 'sel-gene', frame: 0, label: 'gene Prm2' });
    await flush();
    const meta = browser.pageView!.loaded!.meta;
    await save('with a page');
    const view = (routes.posts[0] as { view: SavedView }).view;
    expect(view.durable.page).toEqual({
      members: {
        name: 'page',
        digest: meta.members.selection,
        population: meta.members.population,
        revision: 'rev-current',
        count: 9,
        provenance: meta.members.provenance,
      },
      frame: 0,
      population: meta.members.population,
      label: 'gene Prm2',
    });
    browser.dispose();

    // restored: the page posted again on its members and frame
    host.replaceChildren();
    const back = savedView(
      {
        focus: null,
        page: { ...view.durable.page!, population: POPULATION, members: { ...view.durable.page!.members, population: POPULATION, ids: [0, 1, 2] } },
      },
      { pins: ['detail'] },
    );
    const again = serveViews(STORED);
    again.payload = { slug: 'with-a-page', label: 'with a page', modality: 'transcriptome', generation: 1, view: back, view_problem: null, damaged: [] };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: parseInitial('#view=with-a-page') });
    await browser.mount();
    await flush();
    const posted = (again.bodies as Array<Record<string, any>>).filter((b) => b.page).map((b) => b.page);
    expect(posted).toEqual([{ selection: meta.members.selection, frame: 0, revision: 'rev-current' }]);
    expect(browser.pageView?.loaded?.rows).toHaveLength(9);
    expect(browser.pageView?.opened?.label).toBe('gene Prm2');
    expect(exploreStateOf(browser).pinned('detail')).toBe(true);
    expect(browser.viewReport).toEqual([]);
  });

  it('opens the page of a selection on the revision the list shows (Codex, 2026-12-17)', async () => {
    const routes = serveViews(STORED);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    const state = exploreStateOf(browser);
    expect(state.get().revision).toBe('rev-current');
    state.putSelection({
      name: 'mine', digest: 'd-mine', population: POPULATION, revision: 'rev-current', count: 2,
      ids: BigInt64Array.from([0n, 1n]), provenance: { kind: 'hand' },
    });
    await flush();
    (host.querySelector('.xp-sel-page') as HTMLButtonElement).click();
    await flush();
    const posted = (routes.bodies as Array<Record<string, any>>).filter((b) => b.page).map((b) => b.page);
    expect(posted).toEqual([{ selection: 'd-mine', revision: 'rev-current' }]);
  });

  it('gives the server a selection it let go, then saves again', async () => {
    const routes = serveViews(STORED);
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID });
    await browser.mount();
    await flush();
    exploreStateOf(browser).putSelection({
      name: 'mine', digest: 'd-mine', population: POPULATION, revision: 'rev-current', count: 2,
      ids: BigInt64Array.from([42n, 43n]), provenance: {},
    });
    routes.answers.push({ status: 409, body: { detail: { error: 'selection_unknown', handle: 'd-mine', field: 'view' } } });
    await save('my view');
    expect(routes.order).toEqual(['save', 'upload', 'save']);
    expect(browser.savedView.slug).toBe('my-view');
  });

  it('restores a view from the URL: its query, presentation and open cluster, nothing to report when exact', async () => {
    const routes = serveViews(STORED);
    routes.payload = { slug: 'my-view', label: 'my view', modality: 'transcriptome', generation: 4, view: savedView(), view_problem: null, damaged: [] };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: parseInitial('#view=my-view') });
    await browser.mount();
    await flush();
    const body = routes.bodies[0] as Record<string, unknown>;
    expect(body.filter).toBe('index.n_reads >= 3');
    expect(body.revision).toBe('rev-current');
    expect(browser.viewReport).toEqual([]);
    expect((host.querySelector('.tx-left') as HTMLElement).style.width).toBe('700px');
    expect((host.querySelector('.xp-selhost') as HTMLElement).hidden).toBe(false);
    const head = host.querySelector('[data-column="index.n_reads"]') as HTMLElement;
    expect(head.style.width).toBe('150px');
    expect(routes.urls.some((u) => /\/clusters\/42(\?|$)/.test(u))).toBe(true);
    expect([...exploreStateOf(browser).get().selections.get('mine')!.ids]).toEqual([42n, 43n]);
    expect((host.querySelector('.tx-view-name') as HTMLInputElement).value).toBe('my view');
    expect(browser.savedView).toEqual({ slug: 'my-view', generation: 4 });
    expect(location.hash).toContain('view=my-view');
    expect(location.hash).toContain('cluster=42');
  });

  it('says what changed when a view opens on another revision, and the report can be dismissed', async () => {
    const routes = serveViews(STORED);
    routes.payload = {
      slug: 'my-view', label: 'my view', modality: 'transcriptome', generation: 1,
      view: savedView({ revision: 'rev-old', stages: { annotation: 'k-ann-1' } }),
      view_problem: null,
      damaged: [{ name: 'big', file: 'x.sel.parquet', error: 'its sidecar is missing' }],
    };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { view: 'my-view' } });
    await browser.mount();
    await flush();
    expect(browser.viewReport).toEqual([
      'stage annotation differs (k-ann-1 → absent)',
      'selection big was not restored: its sidecar is missing',
    ]);
    expect(host.querySelector('.tx-view-report b')!.textContent).toBe('my view: what changed');
    (host.querySelector('.tx-view-report-close') as HTMLButtonElement).click();
    expect(browser.viewReport).toEqual([]);
  });

  it('opens the run as itself when the view cannot be read, and says why', async () => {
    const routes = serveViews(STORED);
    routes.payload = {
      slug: 'old', label: 'old', modality: 'transcriptome', generation: 2, view: null,
      view_problem: 'a view of version 9: this browser reads version 1', damaged: [],
    };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { view: 'old' } });
    await browser.mount();
    await flush();
    expect(browser.viewReport).toEqual(['old: a view of version 9: this browser reads version 1']);
    expect((routes.bodies[0] as Record<string, unknown>).filter).toBe('index.n_reads >= 2');
  });

  it('keeps Save view to Explore: Inspect hides it and the URL drops the view', async () => {
    const routes = serveViews(STORED);
    routes.payload = { slug: 'my-view', label: 'my view', modality: 'transcriptome', generation: 1, view: savedView(), view_problem: null, damaged: [] };
    browser = new TranscriptomeBrowser({ ...TEST_OPTS, host, sessionId: SID, initial: { view: 'my-view' } });
    await browser.mount();
    await flush();
    await browser.setWorkspace('inspect');
    await flush();
    expect((host.querySelector('.tx-save') as HTMLElement).hidden).toBe(true);
    expect(location.hash).not.toContain('view=');
    await browser.setWorkspace('explore');
    await flush();
    expect(location.hash).toContain('view=my-view');
  });

  it('reads view= from the URL ahead of anything else', () => {
    expect(parseInitial('#view=abc&run=x&cluster=3')).toEqual({ view: 'abc' });
  });
});
