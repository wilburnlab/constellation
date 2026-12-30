// Test-only: a constellation page as the server sends it (`align_group`
// and `pages.page_meta` on tests/_viz_tx_store_fixture.py's page family;
// regenerate with scripts/build-viz-frontend-fixtures.py, which a drift
// test holds).
//
// Frame cluster 0 (240 nt) and its members: 1 two substitutions (columns
// 60 and 150) · 2 four frame columns deleted · 3 seven bases inserted · 4 a
// 12-nt 5' overhang · 5 a 25-nt 3' clip · 6 starts at column 40 · 7
// unrelated, not aligned · 8 an N at column 80.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Table, tableFromIPC } from 'apache-arrow';
import type { PageMeta, PageTableName } from '../explore/types';

const DATA_DIR = join(dirname(fileURLToPath(import.meta.url)), 'data');

export function pageTableBytes(name: PageTableName): Uint8Array {
  return new Uint8Array(readFileSync(join(DATA_DIR, `page_${name}.arrow`)));
}

export function pageTables(): Record<PageTableName, Table> {
  return {
    rows: tableFromIPC(pageTableBytes('rows')),
    departures: tableFromIPC(pageTableBytes('departures')),
    insertions: tableFromIPC(pageTableBytes('insertions')),
  };
}

export function pageMeta(): PageMeta {
  return JSON.parse(readFileSync(join(DATA_DIR, 'page_meta.json'), 'utf-8')) as PageMeta;
}
