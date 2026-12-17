// Group by (docs/plans/explore-v2.md §3.3.4, §3.5): nothing, a column, or
// the components of chosen layers (a grouping on request, computed by the
// server), each layer with an optional edge filter, a scope and a mode.

import { Anchored } from './popover';
import { headerLabel } from './cells';
import { displayGrouping, type GroupChoice } from './state';
import type { CatalogueColumn, GroupingDef } from './types';

/** The name the picker gives a grouping it defines, unless one in use has
 *  it (``state.applyGrouping``). */
export const GROUPING = 'g';
export const GROUPING_ID = `query.grouping.${GROUPING}.id`;

export type { GroupChoice };

/** What the list groups by now, and the definitions its query holds. */
export interface GroupCurrent {
  group_by: string | null;
  groupings: Record<string, GroupingDef>;
}

export interface GroupPickerOptions {
  anchor: HTMLElement;
  onApply(choice: GroupChoice): void;
}

/** Columns a group key can be: not floats, not bytes. */
export function groupable(c: CatalogueColumn): boolean {
  return c.filterable && c.type !== 'float' && c.type !== 'binary' && c.role !== 'grouping';
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export class GroupPicker {
  private readonly pop: Anchored;
  private readonly modeNone: HTMLInputElement;
  private readonly modeColumn: HTMLInputElement;
  private readonly modeLayers: HTMLInputElement;
  private readonly column: HTMLSelectElement;
  private readonly layers: HTMLDivElement;
  private readonly scope: HTMLInputElement;
  private readonly scopeMode: HTMLSelectElement;
  private readonly message: HTMLDivElement;

  constructor(private readonly opts: GroupPickerOptions) {
    this.pop = new Anchored(opts.anchor, 'xp-group');
    const radio = (label: string, value: string) => {
      const r = el('input');
      r.type = 'radio';
      r.name = `xp-group-${Math.random().toString(36).slice(2)}`;
      r.value = value;
      const l = el('label', 'xp-group-mode');
      l.append(r, label);
      return { r, l };
    };
    const none = radio('no groups', 'none');
    const col = radio('by a column', 'column');
    const lay = radio('components of layers', 'layers');
    for (const x of [col, lay]) x.r.name = none.r.name;
    this.modeNone = none.r;
    this.modeColumn = col.r;
    this.modeLayers = lay.r;
    this.column = el('select', 'tx-select xp-group-column');
    this.layers = el('div', 'xp-group-layers');
    this.scope = el('input', 'tx-input xp-group-scope');
    this.scope.placeholder = 'scope (a filter; empty: every cluster)';
    this.scopeMode = el('select', 'tx-select');
    for (const [v, t] of [
      ['restrict', 'restrict: components of the whole graph, shown in scope'],
      ['induced', 'induced: components among the clusters in scope'],
    ]) {
      const o = el('option', undefined, t);
      o.value = v;
      this.scopeMode.appendChild(o);
    }
    const apply = el('button', 'tx-btn', 'Apply');
    this.message = el('div', 'xp-group-msg');
    const layerBox = el('div', 'xp-group-layerbox');
    layerBox.append(this.layers, this.scope, this.scopeMode);
    this.pop.root.append(none.l, col.l, this.column, lay.l, layerBox, apply, this.message);
    this.modeNone.checked = true;
    apply.addEventListener('click', () => this.apply());
    this.column.addEventListener('change', () => (this.modeColumn.checked = true));
    this.layers.addEventListener('change', () => (this.modeLayers.checked = true));
  }

  get root(): HTMLDivElement {
    return this.pop.root;
  }

  /** The columns and layers on offer, and what is chosen now. */
  set(columns: CatalogueColumn[], layers: string[], current: GroupCurrent): void {
    this.column.innerHTML = '';
    for (const c of columns.filter(groupable)) {
      const o = el('option', undefined, headerLabel(c));
      o.value = c.id;
      this.column.appendChild(o);
    }
    const shown = displayGrouping(current.group_by);
    const def = shown ? current.groupings[shown] : undefined;
    const used = new Map<string, string>();
    for (const l of def?.layers ?? []) {
      if (typeof l === 'string') used.set(l, '');
      else used.set(l.name, l.filter ?? '');
    }
    this.layers.innerHTML = '';
    if (!layers.length) this.layers.textContent = 'this revision holds no layers';
    for (const name of layers) {
      const row = el('div', 'xp-group-layer');
      const box = el('input');
      box.type = 'checkbox';
      box.dataset.layer = name;
      box.checked = used.has(name);
      const label = el('label', undefined, name);
      label.prepend(box);
      const filter = el('input', 'tx-input xp-group-edge');
      filter.placeholder = 'edge filter (optional)';
      filter.dataset.layer = name;
      filter.value = used.get(name) ?? '';
      row.append(label, filter);
      this.layers.appendChild(row);
    }
    this.modeLayers.disabled = !layers.length;
    this.scope.value = def?.scope ?? '';
    this.scopeMode.value = def?.mode ?? 'restrict';
    if (shown && def) this.modeLayers.checked = true;
    else if (current.group_by) {
      this.modeColumn.checked = true;
      this.column.value = current.group_by;
    } else this.modeNone.checked = true;
  }

  showMessage(text: string): void {
    this.message.textContent = text;
  }

  private apply(): void {
    if (this.modeNone.checked) {
      this.opts.onApply({ group_by: null, define: null });
      this.pop.close();
      return;
    }
    if (this.modeColumn.checked) {
      this.opts.onApply({ group_by: this.column.value || null, define: null });
      this.pop.close();
      return;
    }
    const layers = Array.from(this.layers.querySelectorAll('input[type=checkbox]'))
      .filter((b) => (b as HTMLInputElement).checked)
      .map((b) => {
        const name = (b as HTMLInputElement).dataset.layer!;
        const f = (this.layers.querySelector(`input.xp-group-edge[data-layer="${name}"]`) as HTMLInputElement).value.trim();
        return f ? { name, filter: f } : name;
      });
    if (!layers.length) {
      this.showMessage('choose at least one layer');
      return;
    }
    const def: GroupingDef = { layers, mode: this.scopeMode.value as 'restrict' | 'induced' };
    if (this.scope.value.trim()) def.scope = this.scope.value.trim();
    this.showMessage('');
    this.opts.onApply({ group_by: null, define: def });
    this.pop.close();
  }

  open(): void {
    this.pop.open();
  }

  dispose(): void {
    this.pop.dispose();
  }
}
