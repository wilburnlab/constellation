// Test helpers for the table widget: synthetic sources whose fetches can be
// held, released and counted, and a frame queue run by hand.

import { tableFromArrays, type Table } from 'apache-arrow';
import type { RowSource } from '../types';

export interface FetchCall {
  offset: number;
  limit: number;
  signal: AbortSignal;
}

/** A source of ``n`` rows made by ``make(offset, limit)``; ``hold`` keeps
 *  each fetch pending until ``release`` (in any order). */
export class FakeSource implements RowSource {
  readonly calls: FetchCall[] = [];
  private known = -1;
  private pending: Array<{ call: FetchCall; resolve: () => void }> = [];
  hold = false;
  fail: string | null = null;

  constructor(
    public n: number,
    private readonly make: (offset: number, limit: number) => Table,
  ) {}

  total(): number {
    return this.known;
  }

  fetch(offset: number, limit: number, signal: AbortSignal): Promise<Table> {
    const call = { offset, limit, signal };
    this.calls.push(call);
    return new Promise<Table>((resolve, reject) => {
      const answer = () => {
        if (signal.aborted) {
          reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
          return;
        }
        if (this.fail) {
          reject(new Error(this.fail));
          return;
        }
        this.known = this.n;
        const end = Math.min(this.n, offset + limit);
        resolve(this.make(offset, Math.max(0, end - offset)));
      };
      signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
      if (this.hold) this.pending.push({ call, resolve: answer });
      else queueMicrotask(answer);
    });
  }

  /** Answer the held fetches (those matching ``which``, else all). */
  release(which?: (c: FetchCall) => boolean): void {
    const go = this.pending.filter((p) => !which || which(p.call));
    this.pending = this.pending.filter((p) => !go.includes(p));
    for (const p of go) p.resolve();
  }

  get held(): FetchCall[] {
    return this.pending.map((p) => p.call);
  }
}

/** Rows ``{id, name}``: id = position, name = ``row <id>``. */
export function numbered(n: number): FakeSource {
  return new FakeSource(n, (offset, len) =>
    tableFromArrays({
      id: Int32Array.from({ length: len }, (_, k) => offset + k),
      name: Array.from({ length: len }, (_, k) => `row ${offset + k}`),
    }),
  );
}

/** A frame queue: the widget's ``schedule``, run by ``flush``. */
export class Frames {
  private q: Array<() => void> = [];
  schedule = (fn: () => void): void => {
    this.q.push(fn);
  };
  flush(): void {
    for (let k = 0; k < 50 && this.q.length; k += 1) {
      const run = this.q;
      this.q = [];
      for (const f of run) f();
    }
  }
  /** Let fetches answer and frames run until nothing is left. */
  async settle(rounds = 6): Promise<void> {
    // The fake sources answer in microtasks, so no timer is needed.
    for (let k = 0; k < rounds; k += 1) {
      for (let j = 0; j < 6; j += 1) await Promise.resolve();
      this.flush();
    }
  }
}
