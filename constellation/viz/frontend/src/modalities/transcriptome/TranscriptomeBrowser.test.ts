import { Bool, Int32, Int64, Table, tableToIPC, vectorFromArray } from 'apache-arrow';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { supportMeta, supportTables } from './__fixtures__/support';
import { TranscriptomeBrowser, parseInitial, parseTemplate } from './TranscriptomeBrowser';
import type { SupportView } from './SupportView';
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

interface Server {
  urls: string[];
  meta: (url: URL) => SupportMeta;
}

function install(server: Server): void {
  vi.stubGlobal('fetch', async (input: string) => {
    server.urls.push(input);
    const url = new URL(input, 'http://x');
    const path = url.pathname;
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
  browser?.dispose();
  browser = null;
  host.remove();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** Mount, and pick the first cluster. */
async function open(): Promise<SupportView> {
  browser = new TranscriptomeBrowser({ host, sessionId: SID });
  await browser.mount();
  await flush();
  (host.querySelector('.tx-picker-table tbody tr') as HTMLTableRowElement).click();
  await flush();
  return (browser as unknown as { support: SupportView }).support;
}

describe('TranscriptomeBrowser', () => {
  it('opens nothing until a cluster is picked (the largest can take a minute)', async () => {
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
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
    browser = new TranscriptomeBrowser({ host, sessionId: SID, initial: { template: { round: 1, templateId: 7 } } });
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
    expect(host.querySelectorAll('.tx-picker-table tbody tr')).toHaveLength(3);
    expect(host.querySelector('.tx-picker-status')!.textContent).toBe('3 clusters');
    expect(host.querySelector('tr.selected')!.getAttribute('data-cluster')).toBe('42');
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
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
    await browser.mount();
    await flush();
    (host.querySelector('.tx-picker-table tbody tr') as HTMLTableRowElement).click();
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
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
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
  vi.stubGlobal('fetch', async (input: string) => {
    if (new URL(input, 'http://x').pathname === `/api/transcriptome/sessions/${SID}/runs`) {
      server.urls.push(input);
      return new Response(JSON.stringify([run]), { status: 200 });
    }
    return inner(input);
  });
}

const BOTH: RunInfo = { ...RUN, capabilities: { store: true, replay: true } };

function wsButton(name: 'Explore' | 'Inspect'): HTMLButtonElement {
  return Array.from(host.querySelectorAll('.tx-workspace .tx-btn')).find((b) => b.textContent === name) as HTMLButtonElement;
}

describe('Explore and Inspect', () => {
  it('a run with an atlas opens in Explore, its first cluster read from the store', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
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
    expect(support.filter((u) => !/\/support\/\w+\?/.test(u))[0]).not.toContain('revision=');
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
    expect(location.hash).toBe('#cluster=42&ws=explore');
  });

  it('Inspect re-reads the cluster by replay, and back', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
    await browser.mount();
    await flush();
    server.urls.length = 0;
    wsButton('Inspect').click();
    await flush();
    const replayed = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(replayed).toHaveLength(7);
    for (const u of replayed) expect(u).toContain('source=replay');
    expect((host.querySelectorAll('.tx-support select')[0] as HTMLSelectElement).hidden).toBe(false);
    expect(location.hash).toBe('#cluster=42&ws=inspect');
    server.urls.length = 0;
    wsButton('Explore').click();
    await flush();
    expect(server.urls.filter((u) => u.includes('source=store'))).toHaveLength(7);
  });

  it('opening a template from Explore replays the template, not the cluster first', async () => {
    serve(BOTH);
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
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
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
    await browser.mount();
    await flush();
    expect(wsButton('Inspect').disabled).toBe(true);
    expect(wsButton('Inspect').title).toContain('needs the run');
    expect(Array.from(host.querySelectorAll('.tx-detail .tx-btn')).some((b) => b.textContent?.startsWith('Open its template'))).toBe(false);
    browser.dispose();
    browser = null;
    host.innerHTML = '';
    serve(RUN); // a server from before the atlas: replay only
    browser = new TranscriptomeBrowser({ host, sessionId: SID });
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
    browser = new TranscriptomeBrowser({ host, sessionId: SID, initial: { cluster: 42, workspace: 'inspect' } });
    await browser.mount();
    await flush();
    expect(browser.currentWorkspace).toBe('inspect');
    const support = server.urls.filter((u) => u.includes('/clusters/42/support'));
    expect(support.length).toBeGreaterThan(0);
    for (const u of support) expect(u).toContain('source=replay');
  });
});
