// The table widget's contract (docs/plans/explore-v2.md §4): the smallest
// interface a second, unrelated source could implement. The widget knows no
// states, licences or biology; a consumer gives it rows, columns and the
// renderers that know what a value means.

import type { Table as ArrowTable } from 'apache-arrow';

/** Rows, a window at a time. ``total`` is what the source last said it holds
 *  (-1 before its first fetch has answered): the widget asks for the first
 *  window, then reads it. */
export interface RowSource {
  total(): number;
  fetch(offset: number, limit: number, signal: AbortSignal): Promise<ArrowTable>;
}

export type Align = 'left' | 'right' | 'center';
export type Direction = 'ascending' | 'descending';

export interface SortKey {
  column: string;
  direction: Direction;
}

/** One row as the widget hands it to a consumer: its position in the source
 *  and its values by column id (null where the row is not loaded yet). */
export interface RowView {
  readonly index: number;
  readonly loaded: boolean;
  get(id: string): unknown;
}

export interface ColumnSpec {
  /** The id the source's tables name the column by. */
  id: string;
  label: string;
  /** Pixels (default 90). */
  width?: number;
  align?: Align;
  /** The header's tooltip. */
  title?: string;
  /** Header clicks sort by it (default true). */
  sortable?: boolean;
  /** The direction a first click asks for (default ascending). */
  firstDirection?: Direction;
  /** The cell's content; the default writes the value plainly. */
  render?(value: unknown, row: RowView): string | Node;
}

/** Grouped display (§3.3.4): two levels of lists, not header rows inside one.
 *  ``groups`` is one row per group, paged like any list; a group's members
 *  are a list of their own, opened when the group is expanded. No offsets
 *  are shared between the levels. */
export interface GroupSource {
  groups: RowSource;
  /** The group list's columns. */
  columns: ColumnSpec[];
  /** A group's identity (expansion follows it while the source stands). */
  keyOf(row: RowView): string;
  /** How many members the group has (its panel's height follows it). */
  sizeOf(row: RowView): number;
  /** The members' list, and its columns (the widget's own by default). */
  members(row: RowView): { source: RowSource; columns?: ColumnSpec[] };
}

/** What the widget is doing, for a status line. */
export interface TableStatus {
  total: number;
  loading: boolean;
  error: string | null;
}
