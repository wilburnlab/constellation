import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildTrackDataUrl, failureDetail, fetchArrow, fetchJson } from './arrow_client';

const ORIGIN = 'http://127.0.0.1:8765';
const BASE = {
  session: 'run-1a2b3c4d',
  binding: 'read_pileup-0',
  contig: 'chr1',
  start: 100,
  end: 2000,
};

describe('buildTrackDataUrl', () => {
  it('emits the required parameters in a fixed order', () => {
    expect(buildTrackDataUrl('read_pileup', BASE, ORIGIN)).toBe(
      `${ORIGIN}/api/tracks/read_pileup/data` +
        '?session=run-1a2b3c4d&binding=read_pileup-0&contig=chr1&start=100&end=2000',
    );
  });

  it('appends optional parameters after the required ones', () => {
    const url = buildTrackDataUrl(
      'cluster_pileup',
      {
        ...BASE,
        viewport_px: 1180,
        max_glyphs: 5000,
        min_mapq: 20,
        cluster_view: 'members',
        force: 'hybrid',
        samples: ['a', 'b'],
      },
      ORIGIN,
    );
    expect(url).toBe(
      `${ORIGIN}/api/tracks/cluster_pileup/data` +
        '?session=run-1a2b3c4d&binding=read_pileup-0&contig=chr1&start=100&end=2000' +
        '&viewport_px=1180&max_glyphs=5000&min_mapq=20&cluster_view=members' +
        '&force=hybrid&samples=a&samples=b',
    );
  });

  it('leaves out undefined parameters and keeps falsy ones', () => {
    const url = buildTrackDataUrl(
      'read_pileup',
      { ...BASE, viewport_px: 900, min_mapq: undefined, depth: 0, tag: '' },
      ORIGIN,
    );
    expect(url).not.toContain('min_mapq');
    expect(url.endsWith('&viewport_px=900&depth=0&tag=')).toBe(true);
  });

  it('emits parameters in the order given and repeats a list', () => {
    const url = buildTrackDataUrl(
      'toy_trace',
      { session: 's', binding: 'b', x1: 2.5, x0: 0.5, tags: ['a', 'b'], empty: [] },
      ORIGIN,
    );
    expect(url).toBe(
      `${ORIGIN}/api/tracks/toy_trace/data?session=s&binding=b&x1=2.5&x0=0.5&tags=a&tags=b`,
    );
  });

  it('percent-encodes the kind and parameter values', () => {
    const url = buildTrackDataUrl(
      'odd kind',
      { ...BASE, contig: 'chr 1/alt', session: 'a&b' },
      ORIGIN,
    );
    expect(url).toContain('/api/tracks/odd%20kind/data?');
    expect(url).toContain('session=a%26b');
    expect(url).toContain('contig=chr+1%2Falt');
  });
});

describe('a failed request says what the server said', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('takes FastAPI\'s detail, else the body, else the status text', async () => {
    const json = (body: unknown) => new Response(JSON.stringify(body), { status: 409 });
    expect(await failureDetail(json({ detail: 'the run was finalized again' }))).toBe('the run was finalized again');
    expect(await failureDetail(json({ detail: [{ loc: ['q'], msg: 'bad' }] }))).toBe('[{"loc":["q"],"msg":"bad"}]');
    expect(await failureDetail(new Response('plain words', { status: 500 }))).toBe('plain words');
    expect(await failureDetail(new Response('', { status: 503, statusText: 'Service Unavailable' }))).toBe('Service Unavailable');
  });

  it('fetchJson and fetchArrow carry it in their errors', async () => {
    vi.stubGlobal('fetch', async () =>
      new Response(JSON.stringify({ detail: 'not the store its stamp describes' }), { status: 409 }),
    );
    await expect(fetchJson('/a')).rejects.toThrow('fetch /a failed: 409 — not the store its stamp describes');
    await expect(fetchArrow('/b')).rejects.toThrow('fetch /b failed (409): not the store its stamp describes');
  });
});
