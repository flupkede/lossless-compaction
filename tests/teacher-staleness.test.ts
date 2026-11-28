import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';

const noulOf = (await import('../scripts/teacher-staleness.js')).noulOf;
const recordKey = (await import('../scripts/teacher-staleness.js')).recordKey;

const record = {
  schema: 2,
  ts: '2026-11-28T12:00:00.000Z',
  source: 'live',
  state: { context: 'c', goal: 'g', history: [] },
  stateTokens: 10,
  stateStage: 'full',
  questions: {
    call_t1: { type: 'noul', instructions: '... kept by an earlier compaction one pass ago ...' },
    result_t1: { type: 'noul', instructions: '... kept by an earlier compaction one pass ago ...' },
  },
  answers: { t1: { keepCall: 0.9, keepResult: 0.8 } },
  decisions: [],
  keepThreshold: 0.5,
} as const;

describe('teacher-staleness helpers', () => {
  it('noulOf reads the noul probability and rejects anything else', () => {
    expect(noulOf({ q: { noul: 0.4 } } as never, 'q')).toBe(0.4);
    expect(noulOf({ q: { type: 'choice', choice: 'a' } } as never, 'q')).toBeUndefined();
    expect(noulOf({}, 'q')).toBeUndefined();
  });

  it('recordKey is stable across key order and reruns', () => {
    expect(recordKey(record)).toBe(recordKey({ ...record, answers: { t1: { keepResult: 0.8, keepCall: 0.9 } } }));
    expect(recordKey(record)).not.toBe(recordKey({ ...record, state: { context: 'other', goal: 'g', history: [] } }));
  });
});

describe('teacher-staleness labeling', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('labels repeat-pass records with the teacher answers and resumes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'fc-teacher-'));
    const inPath = join(dir, 'opencode-records.jsonl');
    const outPath = join(dir, 'compactions-opencode-staleness.jsonl');
    writeFileSync(
      inPath,
      [
        JSON.stringify({ session: 's1', pass: 0, previouslyKept: 0, record }),
        JSON.stringify({ session: 's1', pass: 1, previouslyKept: 3, record }),
        '{"session": "s1", "pass": 2, "prev', // torn append line: tolerated
        JSON.stringify({
          session: 's1',
          pass: 2,
          previouslyKept: 0,
          record: { ...record, questions: { call_t9: { type: 'noul', instructions: 'x' } }, answers: {} },
        }),
      ].join('\n') + '\n',
    );
    let calls = 0;
    const bodies: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        calls += 1;
        bodies.push(String(init?.body));
        return new Response(
          JSON.stringify({
            answers: {
              call_t1: { type: 'noul', noul: 0.2 },
              result_t1: { type: 'noul', noul: 0.1 },
            },
          }),
          { status: 200 },
        );
      }),
    );
    const main = (await import('../scripts/teacher-staleness.js')).main as unknown as (
      argv: string[],
    ) => Promise<void>;
    await main(['--in', inPath, '--out', outPath, '--url', 'http://teacher/v1/systemone', '--model', 'clef-mix']);
    const lines = readFileSync(outPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    expect(lines).toHaveLength(1); // pass 0 skipped, pass 1 labeled
    expect(lines[0]).toMatchObject({ source: 'replay', answers: { t1: { keepCall: 0.2, keepResult: 0.1 } } });
    expect(lines[0].questions).toEqual(record.questions); // marked format preserved
    expect(JSON.parse(bodies[0]!)).toMatchObject({ keep_alive: '2h' }); // model stays resident
    expect(calls).toBe(2); // label + final unload request
    expect(JSON.parse(bodies[1]!)).toMatchObject({ keep_alive: '0' }); // teacher unloaded after the run

    await main(['--in', inPath, '--out', outPath, '--url', 'http://teacher/v1/systemone', '--model', 'clef-mix']);
    expect(readFileSync(outPath, 'utf8').trim().split('\n')).toHaveLength(1); // resume skips
    expect(calls).toBe(2); // nothing relabeled, nothing reloaded
    rmSync(dir, { recursive: true, force: true });
  });

  it('batches oversized question sets and skips states over the route cap', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'fc-teacher-'));
    const inPath = join(dir, 'opencode-records.jsonl');
    const outPath = join(dir, 'compactions-opencode-staleness.jsonl');
    const manyQuestions: Record<string, { type: 'noul'; instructions: string }> = {};
    const manyAnswers: Record<string, { keepCall: number; keepResult: number }> = {};
    for (let i = 1; i <= 30; i++) {
      manyQuestions[`call_t${i}`] = { type: 'noul', instructions: `q${i}` };
      manyQuestions[`result_t${i}`] = { type: 'noul', instructions: `r${i}` };
      manyAnswers[`t${i}`] = { keepCall: 0.9, keepResult: 0.8 };
    }
    const batched = { ...record, questions: manyQuestions, answers: manyAnswers };
    const hugeState = { ...record, state: { context: 'x'.repeat(61_000), goal: '', history: [] } };
    writeFileSync(
      inPath,
      [
        JSON.stringify({ session: 's2', pass: 1, previouslyKept: 2, record: batched }),
        JSON.stringify({ session: 's2', pass: 2, previouslyKept: 2, record: hugeState }),
      ].join('\n') + '\n',
    );
    let calls = 0;
    const bodies: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
        calls += 1;
        bodies.push(String(init?.body));
        const asked = Object.keys(JSON.parse(String(init?.body)).questions);
        return new Response(
          JSON.stringify({
            answers: Object.fromEntries(asked.map((key) => [key, { type: 'noul', noul: 0.5 }])),
          }),
          { status: 200 },
        );
      }),
    );
    const main = (await import('../scripts/teacher-staleness.js')).main as unknown as (
      argv: string[],
    ) => Promise<void>;
    await main(['--in', inPath, '--out', outPath, '--url', 'http://teacher/v1/systemone', '--model', 'clef-mix']);
    const lines = readFileSync(outPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    expect(lines).toHaveLength(1); // batched labeled, huge state skipped
    expect(Object.keys(lines[0].answers)).toHaveLength(30); // all batches merged
    expect(calls).toBeGreaterThanOrEqual(6); // 60 questions -> >= 5 batches (max 12 each) + unload
    for (const body of bodies.slice(0, -1)) {
      expect(body.length).toBeLessThan(60_000); // every request under the route cap
    }
    rmSync(dir, { recursive: true, force: true });
  });
});
