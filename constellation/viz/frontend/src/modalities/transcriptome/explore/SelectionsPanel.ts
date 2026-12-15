// The selections panel (docs/plans/explore-v2.md §3.6, §4): each snapshot's
// count, provenance and population; union, intersection and difference;
// refresh, which shows its additions and removals and replaces the snapshot
// only when accepted; "show only"; and, for a snapshot of another
// population, reconciliation by consensus digest.
//
// Every snapshot's ids stay here, so a handle the server has evicted is
// uploaded again when needed.

import { ExploreError, type ExploreClient, type HeldSelection } from './client';
import { inSet, NAME } from './filter_text';
import type { ExploreState, LocalSelection } from './state';
import type { RefreshDiff } from './types';

export interface SelectionsPanelOptions {
  host: HTMLElement;
  state: ExploreState;
  client: ExploreClient;
  /** Say something in the list's status line. */
  say(text: string): void;
  /** Open a constellation page on a selection (§3.7); no Page button
   *  without it. */
  onPage?(sel: { digest: string; name: string; count: number }): void;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** What made a snapshot, in a few words. */
export function describeProvenance(p: Record<string, unknown>): string {
  switch (p.kind) {
    case 'query': {
      const q = (p.query ?? {}) as Record<string, unknown>;
      const parts = [q.filter ? `filter ${q.filter}` : 'every cluster'];
      if (q.group_by) parts.push(`group ${String((q as { group_key?: unknown }).group_key ?? '')} of ${q.group_by}`);
      return parts.join(', ');
    }
    case 'hand':
      return 'chosen by hand';
    case 'union':
    case 'intersection':
    case 'difference': {
      const ops = (p.operands as string[] | undefined) ?? [];
      return `${p.kind} of ${ops.map((d) => d.slice(0, 8)).join(', ')}`;
    }
    case 'reconcile':
      return `reconciled from ${String(p.from_revision ?? '')} by consensus`;
    default:
      return String(p.kind ?? 'unknown');
  }
}

export class SelectionsPanel {
  readonly root: HTMLDivElement;
  private readonly list: HTMLDivElement;
  private readonly name: HTMLInputElement;
  private readonly review: HTMLDivElement;
  private readonly checked = new Set<string>();
  private readonly unsub: Array<() => void> = [];

  constructor(private readonly opts: SelectionsPanelOptions) {
    this.root = el('div', 'xp-selections');
    const head = el('div', 'xp-sel-head');
    head.append(el('span', 'xp-sel-title', 'Selections'));
    this.name = el('input', 'tx-input xp-sel-name');
    this.name.placeholder = 'name';
    this.name.title = 'a letter or _, then letters, digits or _ (at most 32)';
    const snap = el('button', 'tx-btn', 'Snapshot list');
    snap.title = 'the clusters the list holds now, kept as they are (refresh re-runs the query on request)';
    const focused = el('button', 'tx-btn', 'Open cluster');
    focused.title = 'a selection of the cluster that is open';
    head.append(this.name, snap, focused);
    const ops = el('div', 'xp-sel-ops');
    for (const [op, label, title] of [
      ['union', '∪', 'every cluster in any checked selection'],
      ['intersection', '∩', 'the clusters in every checked selection'],
      ['difference', '−', 'the first checked, less the others'],
    ] as const) {
      const b = el('button', 'tx-btn', label);
      b.title = title;
      b.dataset.op = op;
      b.addEventListener('click', () => void this.combine(op));
      ops.appendChild(b);
    }
    this.list = el('div', 'xp-sel-list');
    this.review = el('div', 'xp-sel-review');
    this.review.hidden = true;
    this.root.append(head, ops, this.list, this.review);
    opts.host.appendChild(this.root);

    snap.addEventListener('click', () => void this.snapshot());
    focused.addEventListener('click', () => void this.fromFocus());
    this.unsub.push(opts.state.on('selections-panel', 'state:changed', (e) => {
      if (e.parts.includes('selections') || e.parts.includes('revision')) this.draw();
    }));
    this.draw();
  }

  /** A name not yet used, from the box or ``s1``, ``s2``, … */
  private nextName(): string | null {
    const typed = this.name.value.trim();
    const have = this.opts.state.get().selections;
    if (typed) {
      if (!NAME.test(typed)) {
        this.opts.say(`“${typed}” is not a name: a letter or _, then letters, digits or _`);
        return null;
      }
      return typed;
    }
    for (let k = 1; ; k += 1) if (!have.has(`s${k}`)) return `s${k}`;
  }

  private keep(name: string, got: HeldSelection, revision: string | null): void {
    this.opts.state.putSelection({
      name,
      digest: got.info.selection,
      population: got.info.population,
      revision: got.info.revision ?? revision,
      count: got.info.count,
      ids: got.ids,
      provenance: got.info.provenance,
    });
    this.name.value = '';
  }

  /** The current list, kept. */
  async snapshot(): Promise<void> {
    const name = this.nextName();
    if (!name) return;
    const body = this.opts.state.body({ offset: 0, limit: 0 });
    try {
      const got = await this.withReupload(() => this.opts.client.fromQuery(body));
      this.keep(name, got, this.opts.state.get().revision);
      this.opts.say(`${name}: ${got.info.count.toLocaleString('en-US')} clusters`);
    } catch (err) {
      this.opts.say(`snapshot failed: ${(err as Error).message}`);
    }
  }

  async fromFocus(): Promise<void> {
    const s = this.opts.state.get();
    if (s.focus === null || !s.population) {
      this.opts.say('open a cluster first');
      return;
    }
    const name = this.nextName();
    if (!name) return;
    const ids = BigInt64Array.from([BigInt(s.focus)]);
    try {
      const info = await this.opts.client.upload(ids, s.population, { kind: 'hand' }, s.revision);
      this.keep(name, { info, ids }, s.revision);
    } catch (err) {
      this.opts.say(`failed: ${(err as Error).message}`);
    }
  }

  /** Give the server a snapshot's ids again (it evicted them). */
  async reupload(digest: string): Promise<boolean> {
    const sel = this.opts.state.selectionByDigest(digest);
    if (!sel) return false;
    const info = await this.opts.client.upload(sel.ids, sel.population, sel.provenance, sel.revision);
    return info.selection === digest;
  }

  private async withReupload<T>(f: () => Promise<T>): Promise<T> {
    try {
      return await f();
    } catch (err) {
      const handle = err instanceof ExploreError ? err.refusal.handle : undefined;
      if (err instanceof ExploreError && err.refusal.error === 'selection_unknown' && handle && (await this.reupload(handle))) {
        return f();
      }
      throw err;
    }
  }

  private async combine(op: 'union' | 'intersection' | 'difference'): Promise<void> {
    const sels = [...this.checked].map((n) => this.opts.state.get().selections.get(n)).filter(Boolean) as LocalSelection[];
    if (sels.length < 2) {
      this.opts.say('check two selections or more');
      return;
    }
    const name = this.nextName();
    if (!name) return;
    try {
      const got = await this.withReupload(() => this.opts.client.combine(op, sels.map((s) => s.digest)));
      this.keep(name, got, sels[0].revision);
    } catch (err) {
      this.opts.say(`${op} failed: ${(err as Error).message}`);
    }
  }

  private showOnly(sel: LocalSelection): void {
    this.opts.state.setQuery({ filter: inSet(sel.name) });
  }

  private async refresh(sel: LocalSelection): Promise<void> {
    const query = (sel.provenance.query ?? null) as Record<string, unknown> | null;
    if (sel.provenance.kind !== 'query' || !query) {
      this.opts.say(`${sel.name} was not made by a query: nothing to refresh`);
      return;
    }
    const s = this.opts.state.get();
    try {
      const got = await this.withReupload(() =>
        this.opts.client.refresh(query, sel.digest, s.revision, sel.revision !== s.revision ? sel.revision : null),
      );
      this.showReview(sel, got, got.diff);
    } catch (err) {
      this.opts.say(`refresh failed: ${(err as Error).message}`);
    }
  }

  private async reconcile(sel: LocalSelection): Promise<void> {
    const s = this.opts.state.get();
    if (!sel.revision) {
      this.opts.say(`${sel.name} does not record the revision it was made on`);
      return;
    }
    try {
      const run = (digest: string) => this.opts.client.reconcile(digest, sel.revision!, s.revision);
      let got;
      try {
        got = await run(sel.digest);
      } catch (err) {
        // The server no longer holds it: give it the ids, on their own
        // revision, and reconcile the handle it gives back.
        if (!(err instanceof ExploreError && err.refusal.error === 'selection_unknown')) throw err;
        const info = await this.opts.client.upload(sel.ids, sel.population, sel.provenance, sel.revision);
        got = await run(info.selection);
      }
      const unmatched = Number(got.extra.n_unmatched ?? 0);
      this.keep(sel.name, got, s.revision);
      this.opts.say(
        `${sel.name}: ${got.info.count.toLocaleString('en-US')} clusters by consensus` +
          (unmatched ? `; ${unmatched.toLocaleString('en-US')} not in this revision` : ''),
      );
    } catch (err) {
      this.opts.say(`reconcile failed: ${(err as Error).message}`);
    }
  }

  private showReview(sel: LocalSelection, got: HeldSelection, diff: RefreshDiff): void {
    this.review.hidden = false;
    this.review.innerHTML = '';
    if (diff.by === null) {
      this.review.append(el('div', undefined, `${sel.name}: ${diff.unavailable ?? 'no comparison'}`));
    } else {
      const same = !diff.n_added && !diff.n_removed;
      this.review.append(
        el(
          'div',
          undefined,
          same
            ? `${sel.name} is unchanged (${got.info.count.toLocaleString('en-US')} clusters)`
            : `${sel.name}: +${(diff.n_added ?? 0).toLocaleString('en-US')} −${(diff.n_removed ?? 0).toLocaleString('en-US')}` +
                ` (by ${diff.by === 'id' ? 'id' : 'consensus digest'})`,
        ),
      );
      const show = (label: string, ids: number[] | undefined) => {
        if (!ids?.length) return;
        const d = el('div', 'xp-sel-ids', `${label}: ${ids.slice(0, 20).join(', ')}${ids.length > 20 ? ' …' : ''}`);
        this.review.appendChild(d);
      };
      show('added', diff.added);
      show('removed', diff.removed);
    }
    const accept = el('button', 'tx-btn', 'Accept');
    const dismiss = el('button', 'tx-btn', 'Dismiss');
    accept.addEventListener('click', () => {
      this.keep(sel.name, got, this.opts.state.get().revision);
      this.review.hidden = true;
    });
    dismiss.addEventListener('click', () => {
      this.review.hidden = true;
    });
    this.review.append(accept, dismiss);
  }

  draw(): void {
    const s = this.opts.state.get();
    this.list.innerHTML = '';
    if (!s.selections.size) {
      this.list.appendChild(el('div', 'xp-sel-empty', 'none yet: snapshot the list, or the open cluster'));
      return;
    }
    for (const sel of s.selections.values()) {
      const row = el('div', 'xp-sel-row');
      const box = el('input');
      box.type = 'checkbox';
      box.checked = this.checked.has(sel.name);
      box.addEventListener('change', () => {
        if (box.checked) this.checked.add(sel.name);
        else this.checked.delete(sel.name);
      });
      const name = el('span', 'xp-sel-rowname', sel.name);
      const count = el('span', 'xp-sel-count', sel.count.toLocaleString('en-US'));
      const other = s.population !== null && sel.population !== s.population;
      const prov = el('span', 'xp-sel-prov', describeProvenance(sel.provenance));
      row.title =
        `handle ${sel.digest}\npopulation ${sel.population}` +
        (sel.revision ? `\nmade on ${sel.revision}` : '') +
        (other ? '\nof another population: its ids may name other clusters here' : '');
      row.append(box, name, count, prov);
      if (other) {
        row.classList.add('xp-sel-foreign');
        const rec = el('button', 'tx-btn', 'Reconcile');
        rec.title = 'map it onto this revision by consensus digest';
        rec.addEventListener('click', () => void this.reconcile(sel));
        row.appendChild(rec);
      } else {
        const only = el('button', 'tx-btn', 'Show only');
        only.addEventListener('click', () => this.showOnly(sel));
        const ref = el('button', 'tx-btn', 'Refresh');
        ref.title = 'run its query again and show what changed';
        ref.disabled = sel.provenance.kind !== 'query';
        ref.addEventListener('click', () => void this.refresh(sel));
        row.append(only, ref);
        if (this.opts.onPage) {
          const page = el('button', 'tx-btn xp-sel-page', 'Page');
          page.title = 'align its clusters to its deepest one (at most 1,000)';
          page.addEventListener('click', () => this.opts.onPage?.({ digest: sel.digest, name: sel.name, count: sel.count }));
          row.appendChild(page);
        }
      }
      const rm = el('button', 'tx-btn', '×');
      rm.title = 'forget it';
      rm.addEventListener('click', () => {
        this.checked.delete(sel.name);
        this.opts.state.removeSelection(sel.name);
      });
      row.appendChild(rm);
      this.list.appendChild(row);
    }
  }

  dispose(): void {
    for (const u of this.unsub) u();
    this.root.remove();
  }
}
