// The column picker (docs/plans/explore-v2.md §4): every column of the
// catalogue, grouped by owner and feature set, searchable, each with its
// description, provenance and licence.

import { Anchored } from './popover';
import { headerLabel } from './cells';
import type { Catalogue, CatalogueColumn } from './types';

const OWNER_LABEL: Record<string, string> = {
  index: 'Index',
  quant: 'Quantities',
  query: 'This query’s groupings',
};

/** Sections in display order: index, each stage by feature set, the
 *  quantities, the query's groupings. */
export function sections(columns: CatalogueColumn[]): Array<{ title: string; columns: CatalogueColumn[] }> {
  const order: string[] = [];
  const by = new Map<string, CatalogueColumn[]>();
  for (const c of columns) {
    const title =
      c.owner === 'index' || c.owner === 'quant' || c.owner === 'query'
        ? OWNER_LABEL[c.owner]
        : `${c.owner}${c.feature_set ? ` · ${c.feature_set}` : ''}`;
    if (!by.has(title)) {
      by.set(title, []);
      order.push(title);
    }
    by.get(title)!.push(c);
  }
  const rank = (t: string) => (t === OWNER_LABEL.index ? 0 : t === OWNER_LABEL.quant ? 2 : t === OWNER_LABEL.query ? 3 : 1);
  return order.sort((a, b) => rank(a) - rank(b)).map((title) => ({ title, columns: by.get(title)! }));
}

export interface ColumnPickerOptions {
  anchor: HTMLElement;
  onChange(ids: string[]): void;
}

export class ColumnPicker {
  private readonly pop: Anchored;
  private readonly search: HTMLInputElement;
  private readonly list: HTMLDivElement;
  private catalogue: Catalogue | null = null;
  private chosen: string[] = [];

  constructor(private readonly opts: ColumnPickerOptions) {
    this.pop = new Anchored(opts.anchor, 'xp-columns', () => {
      this.draw();
      this.search.focus();
    });
    this.search = document.createElement('input');
    this.search.type = 'search';
    this.search.className = 'tx-input xp-columns-search';
    this.search.placeholder = 'find a column';
    this.list = document.createElement('div');
    this.list.className = 'xp-columns-list';
    this.pop.root.append(this.search, this.list);
    this.search.addEventListener('input', () => this.draw());
    this.list.addEventListener('change', (e) => {
      const box = e.target as HTMLInputElement;
      const id = box.dataset.column;
      if (!id) return;
      this.chosen = box.checked ? [...this.chosen.filter((c) => c !== id), id] : this.chosen.filter((c) => c !== id);
      this.opts.onChange([...this.chosen]);
    });
  }

  get root(): HTMLDivElement {
    return this.pop.root;
  }

  set(catalogue: Catalogue, chosen: string[]): void {
    this.catalogue = catalogue;
    this.chosen = [...chosen];
    if (this.pop.isOpen) this.draw();
  }

  open(): void {
    this.pop.open();
  }

  private draw(): void {
    this.list.innerHTML = '';
    if (!this.catalogue) return;
    const q = this.search.value.trim().toLowerCase();
    const match = (c: CatalogueColumn) =>
      !q ||
      c.id.toLowerCase().includes(q) ||
      c.label.toLowerCase().includes(q) ||
      (c.description ?? '').toLowerCase().includes(q);
    for (const s of sections(this.catalogue.columns)) {
      const shown = s.columns.filter(match);
      if (!shown.length) continue;
      const head = document.createElement('div');
      head.className = 'xp-columns-section';
      head.textContent = s.title;
      const first = shown[0];
      if (first.provenance || first.licence) {
        head.title = [first.provenance && `from: ${first.provenance}`, first.licence && `licence: ${first.licence}`]
          .filter(Boolean)
          .join('\n');
      }
      this.list.appendChild(head);
      for (const c of shown) {
        const row = document.createElement('label');
        row.className = 'xp-columns-row';
        row.title = [c.id, c.description, c.provenance && `from: ${c.provenance}`, c.licence && `licence: ${c.licence}`]
          .filter(Boolean)
          .join('\n');
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.dataset.column = c.id;
        box.checked = this.chosen.includes(c.id);
        const name = document.createElement('span');
        name.className = 'xp-columns-name';
        name.textContent = headerLabel(c);
        const desc = document.createElement('span');
        desc.className = 'xp-columns-desc';
        desc.textContent = c.description ?? '';
        row.append(box, name, desc);
        this.list.appendChild(row);
      }
    }
  }

  dispose(): void {
    this.pop.dispose();
  }
}
