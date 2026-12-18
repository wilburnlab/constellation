// The filter bar (docs/plans/explore-v2.md §4): the grammar's text, applied
// on Enter, with the server's refusal shown under it and the place it
// points at underlined; and a builder that writes a clause in canonical
// text and adds it to the filter.

import type { CatalogueColumn } from './types';
import { clause, conjoin, inSet, opsFor, STATES, type Op } from './filter_text';
import { headerLabel } from './cells';

export interface FilterBarOptions {
  host: HTMLElement;
  text: string;
  onApply(text: string): void;
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export class FilterBar {
  readonly root: HTMLDivElement;
  private readonly input: HTMLInputElement;
  private readonly error: HTMLDivElement;
  private readonly mirror: HTMLDivElement;
  private readonly builder: HTMLDivElement;
  private readonly colSel: HTMLSelectElement;
  private readonly opSel: HTMLSelectElement;
  private readonly valueIn: HTMLInputElement;
  private readonly valueSel: HTMLSelectElement;
  private readonly builderMsg: HTMLSpanElement;
  private columns: CatalogueColumn[] = [];
  private applied: string;

  constructor(private readonly opts: FilterBarOptions) {
    this.applied = opts.text;
    this.root = el('div', 'xp-filter');
    const line = el('div', 'xp-filter-line');
    this.input = el('input', 'tx-input xp-filter-input');
    this.input.type = 'text';
    this.input.spellcheck = false;
    this.input.placeholder = 'filter, e.g. n_reads >= 5 and orf__state is hit';
    this.input.value = opts.text;
    const apply = el('button', 'tx-btn', 'Apply');
    const add = el('button', 'tx-btn', '+');
    add.title = 'build a condition';
    const clear = el('button', 'tx-btn', '×');
    clear.title = 'no filter';
    line.append(this.input, apply, add, clear);
    this.mirror = el('div', 'xp-filter-mirror');
    this.mirror.hidden = true;
    this.error = el('div', 'xp-filter-error');
    this.error.hidden = true;

    this.builder = el('div', 'xp-builder');
    this.builder.hidden = true;
    this.colSel = el('select', 'tx-select xp-builder-col');
    this.opSel = el('select', 'tx-select xp-builder-op');
    this.valueIn = el('input', 'tx-input xp-builder-value');
    this.valueIn.placeholder = 'value';
    this.valueSel = el('select', 'tx-select xp-builder-value');
    this.valueSel.hidden = true;
    const addClause = el('button', 'tx-btn', 'Add');
    this.builderMsg = el('span', 'xp-builder-msg');
    this.builder.append(this.colSel, this.opSel, this.valueIn, this.valueSel, addClause, this.builderMsg);
    this.root.append(line, this.mirror, this.error, this.builder);
    opts.host.appendChild(this.root);

    const go = () => this.opts.onApply(this.input.value.trim());
    apply.addEventListener('click', go);
    this.input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') go();
      if (e.key === 'Escape') {
        this.input.value = this.applied;
        this.showError(null);
      }
    });
    clear.addEventListener('click', () => {
      this.input.value = '';
      go();
    });
    add.addEventListener('click', () => {
      this.builder.hidden = !this.builder.hidden;
    });
    this.colSel.addEventListener('change', () => this.fillOps());
    this.opSel.addEventListener('change', () => this.fillValue());
    addClause.addEventListener('click', () => this.addClause());
  }

  /** The text the server answered with (normalized), as applied. */
  setText(text: string): void {
    this.applied = text;
    this.input.value = text;
    this.showError(null);
  }

  get text(): string {
    return this.input.value;
  }

  /** The columns a condition may name, and the selections it may use. */
  setColumns(columns: CatalogueColumn[], selections: string[]): void {
    this.columns = columns.filter((c) => c.filterable);
    const keep = this.colSel.value;
    this.colSel.innerHTML = '';
    for (const s of selections) {
      const o = el('option', undefined, `in selection ${s}`);
      o.value = `set:${s}`;
      this.colSel.appendChild(o);
    }
    for (const c of this.columns) {
      const o = el('option', undefined, headerLabel(c));
      o.value = c.id;
      this.colSel.appendChild(o);
    }
    if (keep && Array.from(this.colSel.options).some((o) => o.value === keep)) this.colSel.value = keep;
    else {
      const reads = this.columns.find((c) => c.id === 'index.n_reads');
      if (reads) this.colSel.value = reads.id;
    }
    this.fillOps();
  }

  /** Show the server's refusal: its message, and where in the text. */
  showError(refusal: { error: string; position?: number; length?: number; field?: string } | null): void {
    if (!refusal) {
      this.error.hidden = true;
      this.mirror.hidden = true;
      this.input.classList.remove('xp-invalid');
      return;
    }
    this.error.hidden = false;
    this.error.textContent = refusal.error;
    this.input.classList.add('xp-invalid');
    const text = this.input.value;
    if (refusal.position === undefined || (refusal.field && refusal.field !== 'filter')) {
      this.mirror.hidden = true;
      return;
    }
    const at = Math.max(0, Math.min(text.length, refusal.position));
    const len = Math.max(1, refusal.length ?? 1);
    this.mirror.hidden = false;
    this.mirror.innerHTML = '';
    const mark = el('mark', 'xp-filter-mark', text.slice(at, at + len) || ' ');
    this.mirror.append(text.slice(0, at), mark, text.slice(at + len));
  }

  private current(): CatalogueColumn | null {
    return this.columns.find((c) => c.id === this.colSel.value) ?? null;
  }

  private fillOps(): void {
    this.opSel.innerHTML = '';
    const set = this.colSel.value.startsWith('set:');
    const ops: string[] = set ? ['in'] : opsFor(this.current() ?? ({ type: 'int' } as CatalogueColumn));
    for (const op of ops) {
      const o = el('option', undefined, op);
      o.value = op;
      this.opSel.appendChild(o);
    }
    this.opSel.disabled = set;
    this.fillValue();
  }

  private fillValue(): void {
    const col = this.current();
    const op = this.opSel.value as Op;
    const set = this.colSel.value.startsWith('set:');
    const none = set || op === 'is null' || op === 'is not null';
    const levels = col?.role === 'feature_state' ? [...STATES] : col?.type === 'bool' ? ['true', 'false'] : col?.levels;
    const choose = !none && !!levels?.length && op !== 'in';
    this.valueSel.hidden = !choose;
    this.valueIn.hidden = none || choose;
    if (choose) {
      this.valueSel.innerHTML = '';
      for (const v of levels!) {
        const o = el('option', undefined, v);
        o.value = v;
        this.valueSel.appendChild(o);
      }
    }
    this.valueIn.placeholder = op === 'in' ? 'values, separated by commas' : 'value';
  }

  private addClause(): void {
    let text: string;
    if (this.colSel.value.startsWith('set:')) text = inSet(this.colSel.value.slice(4));
    else {
      const col = this.current();
      if (!col) return;
      const value = this.valueSel.hidden ? this.valueIn.value : this.valueSel.value;
      const got = clause(col, this.opSel.value as Op, value);
      if ('error' in got) {
        this.builderMsg.textContent = got.error;
        return;
      }
      text = got.text;
    }
    this.builderMsg.textContent = '';
    this.input.value = conjoin(this.input.value, text);
    this.opts.onApply(this.input.value.trim());
  }

  dispose(): void {
    this.root.remove();
  }
}
