// The transcriptome browser (PR2 of docs/plans/transcriptome-browser.md):
// pick a cluster of an EM run on the left, see the reads behind it on the
// right. A template of any round can be opened by id, which is how a split
// is looked at (its pooled reads, against its pooled consensus).
//
// Two workspaces (docs/plans/transcriptome-atlas.md, PR1): Explore reads a
// run's atlas — every member of a cluster aligned afresh to its consensus,
// from a store, in a moment — and Inspect replays the run's M-step (a
// template, another node, the frame, a comparison of nodes). Which a run
// offers follows what it can serve; the choice is kept in the URL
// (`#run=KEY&cluster=ID&ws=explore`).
//
// Explore's list is a table of any column the atlas holds, filtered,
// sorted, grouped and coloured on the server (docs/plans/explore-v2.md),
// with one state owner per run; Inspect's is the run's own cluster list.

import { fetchJson } from '../../engine/arrow_client';
import { ExploreClient } from './explore/client';
import { ExploreList } from './explore/ExploreList';
import { renderNeighbours } from './explore/neighbours';
import { ExploreState } from './explore/state';
import { RunList } from './RunList';
import { SupportView } from './SupportView';
import {
  type ClusterDetail,
  type RunInfo,
  TEMPLATE_ROUND_UNIT,
  type Workspace,
  templateIdOf,
  templateLabel,
  templateRound,
} from './types';
import './tx.css';

export interface TranscriptomeBrowserOptions {
  host: HTMLElement;
  sessionId: string;
  /** What to open first (the standalone page reads it from its URL:
   *  `#run=KEY&cluster=ID` or `#template=ROUND:ID`), once: a run chosen
   *  later opens as itself. Nothing opens on its own in Inspect: the run's
   *  largest cluster can take a minute to replay. */
  initial?: {
    /** The run's key (its source id); the session's first run when absent
     *  or not in the session. */
    run?: string;
    cluster?: number;
    template?: { round: number; templateId: number };
    workspace?: Workspace;
  };
  /** Tests: the lists' frame scheduler and viewport height. */
  schedule?(fn: () => void): void;
  viewportHeight?(): number;
}

/** The left pane's width per workspace (Explore's table wants room). */
const LEFT_WIDTH: Record<Workspace, number> = { explore: 560, inspect: 300 };
const LEFT_KEY = 'constellation.transcriptome.left.v1';

/** `run=KEY`, `#cluster=ID` / `#template=ROUND:ID`, and
 *  `ws=explore|inspect` → what to open first, in which run and workspace. */
export function parseInitial(hash: string): TranscriptomeBrowserOptions['initial'] {
  const params = new URLSearchParams(hash.replace(/^#/, ''));
  const ws = params.get('ws');
  const workspace: Workspace | undefined = ws === 'explore' || ws === 'inspect' ? ws : undefined;
  const run = params.get('run') || undefined;
  const cluster = params.get('cluster');
  if (cluster !== null && /^\d+$/.test(cluster)) return { run, cluster: Number(cluster), workspace };
  const template = params.get('template')?.match(/^(\d+):#?(\d+)$/);
  if (template) {
    const round = Number(template[1]);
    const templateId = Number.isSafeInteger(round) ? parseTemplate(round, template[2]) : null;
    if (templateId !== null) return { run, template: { round, templateId }, workspace };
  }
  return workspace || run ? { run, workspace } : undefined;
}

/** What a run can serve (a server from before the atlas: replay only). */
export function capabilitiesOf(run: RunInfo): { store: boolean; replay: boolean } {
  return run.capabilities ?? { store: false, replay: true };
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** A template typed by a person: its number within the round (`1234`,
 *  `#1234`) or its full id, `(round << 40) | number`. Null if neither, or
 *  if the id is not an integer a JavaScript number holds exactly. */
export function parseTemplate(round: number, text: string): number | null {
  const m = text.trim().match(/^#?(\d+)$/);
  if (!m) return null;
  const v = Number(m[1]);
  if (!Number.isSafeInteger(v)) return null;
  const id = v >= TEMPLATE_ROUND_UNIT ? v : templateIdOf(round, v);
  return Number.isSafeInteger(id) ? id : null;
}

const TEMPLATE_HELP =
  'A template is the sequence a round aligned reads to: in round 1 a seed read, ' +
  'later the consensus of a node of the round before. Its M-step builds one or more ' +
  'nodes from the reads aligned to it (several when it splits), and the last round’s ' +
  'nodes, after the final merge, are the clusters. Give its number within the round ' +
  '(as shown with a cluster: “round 12 · template #1234”) or its full id.';

export class TranscriptomeBrowser {
  readonly root: HTMLDivElement;
  private readonly opts: TranscriptomeBrowserOptions;
  private readonly runSel: HTMLSelectElement;
  private readonly roundSel: HTMLSelectElement;
  private readonly templateInput: HTMLInputElement;
  private readonly openTemplate: HTMLButtonElement;
  private readonly templateField: HTMLSpanElement;
  private readonly wsExplore: HTMLButtonElement;
  private readonly wsInspect: HTMLButtonElement;
  private workspace: Workspace = 'inspect';
  private readonly left: HTMLDivElement;
  private readonly listHost: HTMLDivElement;
  private readonly detail: HTMLDivElement;
  private readonly right: HTMLDivElement;
  private readonly message: HTMLDivElement;
  private runs: RunInfo[] = [];
  private run: RunInfo | null = null;
  private picker: RunList | null = null;
  private explore: ExploreList | null = null;
  private exploreState: ExploreState | null = null;
  private exploreClient: ExploreClient | null = null;
  private stateUnsub: (() => void) | null = null;
  private support: SupportView | null = null;
  private detailGen = 0;
  /** `opts.initial` until the first run is shown: it is of that run only. */
  private pending: TranscriptomeBrowserOptions['initial'];

  constructor(opts: TranscriptomeBrowserOptions) {
    this.opts = opts;
    this.pending = opts.initial;
    this.root = el('div', 'tx-browser');
    const bar = el('div', 'tx-toolbar tx-top');
    bar.appendChild(el('span', 'tx-brand', 'Transcriptome'));
    this.runSel = el('select', 'tx-select');
    this.runSel.title = 'EM run';
    this.roundSel = el('select', 'tx-select tx-round');
    this.roundSel.title = 'a round the run finished';
    this.templateInput = el('input', 'tx-input tx-tid');
    this.templateInput.placeholder = 'template #';
    this.templateInput.title = TEMPLATE_HELP;
    this.openTemplate = el('button', 'tx-btn', 'Open');
    this.openTemplate.title = TEMPLATE_HELP;
    const tpl = el('span', 'tx-field');
    tpl.title = TEMPLATE_HELP;
    tpl.append('Template of', this.roundSel, this.templateInput, this.openTemplate);
    this.templateField = tpl;
    const ws = el('span', 'tx-field tx-workspace');
    this.wsExplore = el('button', 'tx-btn', 'Explore');
    this.wsExplore.title = 'the atlas: every member of a cluster aligned afresh to its consensus, read from a store';
    this.wsInspect = el('button', 'tx-btn', 'Inspect');
    this.wsInspect.title = 'replay: the M-step behind a cluster or any template of any round, its nodes and its frame';
    ws.append(this.wsExplore, this.wsInspect);
    this.wsExplore.addEventListener('click', () => void this.setWorkspace('explore'));
    this.wsInspect.addEventListener('click', () => void this.setWorkspace('inspect'));
    this.message = el('div', 'tx-message');
    bar.append(this.runSel, ws, tpl, this.message);
    const main = el('div', 'tx-main');
    this.left = el('div', 'tx-left');
    this.listHost = el('div', 'tx-list');
    this.detail = el('div', 'tx-detail');
    this.left.append(this.listHost, this.detail);
    this.right = el('div', 'tx-right');
    const splitter = el('div', 'tx-splitter');
    splitter.title = 'drag to widen the list';
    main.append(this.left, splitter, this.right);
    splitter.addEventListener('pointerdown', (e) => this.dragSplitter(e as PointerEvent));
    this.root.append(bar, main);
    opts.host.appendChild(this.root);

    this.runSel.addEventListener('change', () => {
      const run = this.runs.find((r) => r.key === this.runSel.value);
      if (run) this.selectRun(run);
    });
    const open = () => {
      let round = Number(this.roundSel.value);
      const id = parseTemplate(round, this.templateInput.value);
      if (!this.support || id === null) {
        this.message.textContent = 'a template is its number within the round (e.g. 1234) or its full id';
        return;
      }
      if (id >= TEMPLATE_ROUND_UNIT && templateRound(id) !== round) {
        // A full id names its own round.
        round = templateRound(id);
        if (this.run?.rounds.includes(round)) this.roundSel.value = String(round);
      }
      void this.support.show({ kind: 'template', round, templateId: id }, 'pooled');
    };
    this.openTemplate.addEventListener('click', open);
    this.templateInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') open();
    });
  }

  private get base(): string {
    return `/api/transcriptome/sessions/${this.opts.sessionId}/runs/${this.run!.key}`;
  }

  async mount(): Promise<void> {
    try {
      this.runs = await fetchJson<RunInfo[]>(`/api/transcriptome/sessions/${this.opts.sessionId}/runs`);
    } catch (err) {
      this.message.textContent = `Could not list the session's runs: ${(err as Error).message}`;
      return;
    }
    this.runSel.innerHTML = '';
    for (const r of this.runs) {
      const o = el('option', undefined, `${r.label} · ${r.n_clusters.toLocaleString('en-US')} clusters`);
      o.value = r.key;
      this.runSel.appendChild(o);
    }
    this.runSel.hidden = this.runs.length < 2;
    const named = this.runs.find((r) => r.key === this.pending?.run);
    if (this.runs.length) await this.selectRun(named ?? this.runs[0]);
    else this.message.textContent = 'This session has no EM run.';
  }

  /** The workspace a run opens in: the one asked for where the run serves
   *  it, else Explore where it has an atlas, else Inspect. */
  private workspaceFor(run: RunInfo, asked?: Workspace): Workspace {
    const caps = capabilitiesOf(run);
    if (asked === 'explore' && caps.store) return 'explore';
    if (asked === 'inspect' && caps.replay) return 'inspect';
    return caps.store ? 'explore' : 'inspect';
  }

  get currentWorkspace(): Workspace {
    return this.workspace;
  }

  private showWorkspace(): void {
    const caps = this.run ? capabilitiesOf(this.run) : { store: false, replay: true };
    this.wsExplore.disabled = !caps.store;
    this.wsInspect.disabled = !caps.replay;
    this.wsExplore.classList.toggle('active', this.workspace === 'explore');
    this.wsInspect.classList.toggle('active', this.workspace === 'inspect');
    if (!caps.store) this.wsExplore.title = 'this run has no atlas: make one with `constellation transcriptome atlas --run <run>`';
    if (!caps.replay) this.wsInspect.title = 'this atlas was opened without its run directory: a replay needs the run';
    // A template is a replay: Inspect's.
    this.templateField.hidden = this.workspace === 'explore';
  }

  /** Switch workspace; ``reload`` false when the caller shows something
   *  else next (opening a template must not replay the cluster first). */
  async setWorkspace(ws: Workspace, reload = true): Promise<void> {
    if (!this.run || ws === this.workspace) return;
    const caps = capabilitiesOf(this.run);
    if ((ws === 'explore' && !caps.store) || (ws === 'inspect' && !caps.replay)) return;
    this.workspace = ws;
    this.showWorkspace();
    this.writeHash();
    this.showList(false);
    await this.support?.setWorkspace(ws, reload);
    // Explore shows clusters: back from a template to the one selected.
    if (reload && ws === 'explore' && this.support?.targetKind === 'template' && this.shownCluster !== null) {
      await this.support.show({ kind: 'cluster', clusterId: this.shownCluster }, undefined, undefined, this.listRevision);
    }
  }

  /** `#run=KEY&cluster=ID&ws=…` for what is shown (a template is not kept). */
  private shownCluster: number | null = null;

  private writeHash(): void {
    if (typeof history === 'undefined' || typeof location === 'undefined') return;
    const params = new URLSearchParams();
    // The run: a cluster id is one run's (a reload must not open it in another).
    if (this.run) params.set('run', this.run.key);
    if (this.shownCluster !== null) params.set('cluster', String(this.shownCluster));
    params.set('ws', this.workspace);
    history.replaceState(null, '', `${location.pathname}${location.search}#${params.toString()}`);
  }

  private async selectRun(run: RunInfo): Promise<void> {
    // A cluster detail still on its way is of the run being left.
    this.detailGen += 1;
    // What the URL asked for is of the first run shown, and of no other: a
    // cluster id names another transcript in another run.
    const initial = this.pending;
    this.pending = undefined;
    const left = this.run;
    this.run = run;
    this.shownCluster = null;
    // The workspace asked for; on a switch, the one being left where the new
    // run serves it.
    this.workspace = this.workspaceFor(run, initial?.workspace ?? (left ? this.workspace : undefined));
    this.showWorkspace();
    this.writeHash();
    this.runSel.value = run.key;
    this.disposeLists();
    this.stateUnsub?.();
    this.stateUnsub = null;
    this.exploreState?.dispose();
    this.exploreState = null;
    this.exploreClient = null;
    this.support?.dispose();
    this.detail.innerHTML = '';
    this.roundSel.innerHTML = '';
    for (const r of [...run.rounds].reverse()) {
      const o = el('option', undefined, `round ${r}`);
      o.value = String(r);
      this.roundSel.appendChild(o);
    }
    this.support = new SupportView({
      host: this.right,
      base: this.base,
      samples: run.samples,
      workspace: this.workspace,
    });
    this.message.textContent = `${run.n_reads.toLocaleString('en-US')} reads · rounds ${run.rounds.join(', ') || '—'}`;
    if (!run.finished) {
      this.message.textContent += ' · no final clusters: open a template by round and id';
      this.picker = null;
      if (initial?.template) {
        void this.support.show({ kind: 'template', ...initial.template }, 'pooled');
      }
      return;
    }
    let opened = false;
    if (initial?.template && capabilitiesOf(run).replay) {
      this.workspace = 'inspect';
      this.showWorkspace();
      await this.support.setWorkspace('inspect', false);
      void this.support.show({ kind: 'template', ...initial.template }, 'pooled');
      opened = true;
    } else if (initial?.cluster !== undefined) {
      void this.selectCluster(initial.cluster);
      opened = true;
    }
    // Explore opens the first cluster listed by itself: from the store it
    // takes a moment (Inspect waits to be asked: a replay can take a minute).
    this.showList(!opened);
  }

  /** The atlas revision the list is of (null: the run's own index). */
  private get listRevision(): string | null {
    if (this.workspace === 'explore' && this.exploreState) return this.exploreState.get().revision;
    return this.picker?.listRevision ?? null;
  }

  private disposeLists(): void {
    this.picker?.dispose();
    this.picker = null;
    this.explore?.dispose();
    this.explore = null;
  }

  /** The workspace's list: Explore's table over the atlas, or the run's own
   *  cluster list. Explore's state is kept per run across switches. */
  private showList(autoOpen: boolean): void {
    this.disposeLists();
    const run = this.run;
    if (!run || !run.finished) return;
    const caps = capabilitiesOf(run);
    this.applyWidth();
    if (this.workspace === 'explore' && caps.store) {
      if (!this.exploreState) {
        this.exploreState = new ExploreState();
        this.exploreClient = new ExploreClient(this.base);
        const state = this.exploreState;
        this.stateUnsub = state.on('browser', 'focus:cluster', ({ clusterId }) => {
          if (clusterId !== null && clusterId !== this.shownCluster && this.run === run) {
            void this.selectCluster(clusterId, state.get().revision);
          }
        });
        if (this.shownCluster !== null) state.focus(this.shownCluster);
      }
      this.explore = new ExploreList({
        host: this.listHost,
        client: this.exploreClient!,
        state: this.exploreState,
        autoFocus: autoOpen,
        schedule: this.opts.schedule,
        viewportHeight: this.opts.viewportHeight,
      });
      void this.explore.mount();
    } else {
      this.picker = new RunList({
        host: this.listHost,
        base: this.base,
        onSelect: (id, revision) => void this.selectCluster(id, revision),
        atlas: caps.store,
        schedule: this.opts.schedule,
        viewportHeight: this.opts.viewportHeight,
      });
      this.picker.load();
    }
  }

  private applyWidth(): void {
    let stored: Partial<Record<Workspace, number>> = {};
    try {
      stored = JSON.parse(localStorage.getItem(LEFT_KEY) ?? '{}') as Partial<Record<Workspace, number>>;
    } catch {
      stored = {};
    }
    this.left.style.width = `${stored[this.workspace] ?? LEFT_WIDTH[this.workspace]}px`;
  }

  private dragSplitter(e: PointerEvent): void {
    e.preventDefault();
    const x0 = e.clientX;
    const w0 = this.left.getBoundingClientRect().width || LEFT_WIDTH[this.workspace];
    const ws = this.workspace;
    const move = (ev: Event) => {
      const w = Math.max(220, Math.min(1400, Math.round(w0 + (ev as PointerEvent).clientX - x0)));
      this.left.style.width = `${w}px`;
    };
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      try {
        const stored = JSON.parse(localStorage.getItem(LEFT_KEY) ?? '{}') as Record<string, number>;
        stored[ws] = parseInt(this.left.style.width, 10);
        localStorage.setItem(LEFT_KEY, JSON.stringify(stored));
      } catch {
        // storage unavailable: the width lasts the session
      }
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  }

  /** ``revision``: the atlas revision of the list the row was picked from;
   *  the detail and Explore's support are read from it too. */
  private async selectCluster(clusterId: number, revision: string | null = null): Promise<void> {
    const gen = ++this.detailGen;
    const run = this.run;
    const current = () => gen === this.detailGen && run === this.run;
    this.shownCluster = clusterId;
    this.exploreState?.focus(clusterId);
    this.writeHash();
    void this.support?.show({ kind: 'cluster', clusterId }, undefined, undefined, revision);
    this.detail.textContent = 'loading…';
    const pin = revision ? `?revision=${encodeURIComponent(revision)}` : '';
    try {
      const d = await fetchJson<ClusterDetail>(`${this.base}/clusters/${clusterId}${pin}`);
      if (!current()) return;
      this.renderDetail(d, revision);
    } catch (err) {
      if (current()) this.detail.textContent = `detail failed: ${(err as Error).message}`;
    }
  }

  private renderDetail(d: ClusterDetail, revision: string | null = null): void {
    const box = this.detail;
    box.innerHTML = '';
    box.appendChild(el('div', 'tx-detail-title', `cluster ${d.cluster_id}`));
    const facts: Array<[string, string]> = [
      ['reads', d.n_reads.toLocaleString('en-US')],
      ['length', `${d.length.toLocaleString('en-US')} nt`],
      ['protein', d.protein_length ? `${d.protein_length} aa` : '—'],
      [
        'made by',
        d.parent_template_id !== null ? `node ${d.haplotype_id} of ${templateLabel(d.parent_template_id)}` : '—',
      ],
      [
        'final merge',
        d.n_absorbed ? `absorbed ${d.n_absorbed}${d.rebuilt ? ', rebuilt' : ', rebuild failed'}` : '—',
      ],
      ['content id', d.consensus_content_id !== null ? String(d.consensus_content_id) : '—'],
    ];
    if (d.source === 'store' && d.n_placed !== undefined) {
      // What the fresh alignment of every member found (the atlas).
      const flagged = (d.n_below_floor ?? 0) + (d.n_under_placed ?? 0) + (d.n_extent_refused ?? 0);
      facts.push([
        'aligned afresh',
        `${(d.n_admitted ?? 0).toLocaleString('en-US')} admitted` +
          (flagged ? ` · ${flagged.toLocaleString('en-US')} refused by a rule` : '') +
          (d.n_unplaced ? ` · ${d.n_unplaced.toLocaleString('en-US')} unplaced` : ''),
      ]);
      if (d.median_aln_identity !== null && d.median_aln_identity !== undefined) {
        facts.push(['median identity', d.median_aln_identity.toFixed(4)]);
      }
      facts.push([
        'M-step evidence',
        d.evidence
          ? `round ${d.evidence.source_round}, ${d.evidence.n_members_used.toLocaleString('en-US')} of ` +
            `${d.evidence.n_assigned.toLocaleString('en-US')} reads (${d.evidence.mapping})`
          : d.evidence_status === 'none'
            ? 'none (its template split on nothing)'
            : '—',
      ]);
    }
    const dl = el('dl', 'tx-facts');
    for (const [k, v] of facts) dl.append(el('dt', undefined, k), el('dd', undefined, v));
    box.appendChild(dl);
    if (d.parent_template_id !== null && d.round !== null && this.run && capabilitiesOf(this.run).replay) {
      const b = el('button', 'tx-btn', 'Open its template (pooled)');
      b.title = 'every read of the template this cluster’s node came from, against its pooled consensus (a replay: Inspect)';
      b.addEventListener('click', () => {
        void (async () => {
          await this.setWorkspace('inspect', false);
          void this.support?.show({ kind: 'template', round: d.round!, templateId: d.parent_template_id! }, 'pooled');
        })();
      });
      box.appendChild(b);
    }
    if (d.samples.length) {
      const max = Math.max(...d.samples.map((s) => s.count), 1);
      const list = el('div', 'tx-samples');
      for (const s of d.samples) {
        const rowEl = el('div', 'tx-sample');
        const name = el('span', 'tx-sample-name', s.sample ?? `sample ${s.sample_id}`);
        const bar = el('span', 'tx-sample-bar');
        bar.style.width = `${(100 * s.count) / max}%`;
        const n = el('span', 'tx-sample-n', s.count.toLocaleString('en-US'));
        rowEl.append(name, bar, n);
        list.appendChild(rowEl);
      }
      box.appendChild(list);
    }
    if (d.protein) box.appendChild(el('div', 'tx-protein', d.protein));
    if (this.exploreClient && this.run && capabilitiesOf(this.run).store) {
      // Its edges in every layer (§3.5), read when asked.
      const client = this.exploreClient;
      const b = el('button', 'tx-btn', 'Neighbours');
      b.title = 'its edges in every layer of the atlas; a neighbour opens it';
      const gen = this.detailGen;
      b.addEventListener('click', () => {
        b.disabled = true;
        b.textContent = 'reading neighbours…';
        client.neighbours(d.cluster_id, revision).then(
          (n) => {
            if (gen !== this.detailGen) return;
            b.replaceWith(renderNeighbours(n, (id) => this.exploreState?.focus(id) ?? void this.selectCluster(id, revision)));
          },
          (err: unknown) => {
            if (gen !== this.detailGen) return;
            b.disabled = false;
            b.textContent = `Neighbours (failed: ${(err as Error).message})`;
          },
        );
      });
      box.appendChild(b);
    }
  }

  /** Explore's state owner of the run shown (tests). */
  get state(): ExploreState | null {
    return this.exploreState;
  }

  dispose(): void {
    this.detailGen += 1;
    this.disposeLists();
    this.stateUnsub?.();
    this.exploreState?.dispose();
    this.support?.dispose();
    this.root.remove();
  }
}
