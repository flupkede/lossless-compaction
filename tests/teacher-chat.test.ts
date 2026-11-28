import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { extractJson, recordKey } from '../scripts/teacher-chat.js';

const record = {
  schema: 2,
  ts: '2026-11-28T12:00:00.000Z',
  source: 'live',
  state: { context: 'c', goal: 'g', history: [] },
  stateTokens: 10,
  stateStage: 'full',
  questions: {
    call_t1: { type: 'noul', instructions: 'call t1 matters' },
    result_t1: { type: 'noul', instructions: 'result t1 matters' },
  },
  answers: { t1: { keepCall: 0.9, keepResult: 0.2 } },
  decisions: [],
  keepThreshold: 0.5,
  messageQuestions: { msg_3: { type: 'noul', instructions: 'msg 3 matters' } },
  messageAnswers: { msg_3: 0.8 },
} as const;

describe('teacher-chat helpers', () => {
  it('extractJson reads a fenced or bare JSON object', () => {
    expect(extractJson('{"a":1}')).toEqual({ a: 1 });
    expect(extractJson('```json\n{"a":{"noul":0.4}}\n```')).toEqual({ a: { noul: 0.4 } });
    expect(() => extractJson('no json here')).toThrow(/no JSON object/);
  });

  it('recordKey matches the teacher-staleness key format', () => {
    expect(recordKey(record)).toBe(recordKey({ ...record }));
    expect(recordKey(record)).not.toBe(recordKey({ ...record, state: { context: 'x', goal: 'g', history: [] } }));
  });
});

describe('teacher-chat labeling', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('relabels call and message answers from the chat teacher and resumes', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'fc-chat-'));
    const inPath = join(dir, 'records.jsonl');
    const outPath = join(dir, 'compactions-glm.jsonl');
    writeFileSync(inPath, `${JSON.stringify(record)}\n`);
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content:
                    'Here is my judgement:\n```json\n{"call_t1":{"type":"noul","noul":0.3},' +
                    '"result_t1":{"type":"noul","noul":0.95},"msg_3":{"type":"noul","noul":0.15}}\n```',
                },
              },
            ],
          }),
          { status: 200 },
        );
      }),
    );
    const main = (await import('../scripts/teacher-chat.js')).main as unknown as (
      argv: string[],
    ) => Promise<void>;
    await main(['--in', inPath, '--out', outPath, '--api-key', 'test-key']);
    const lines = readFileSync(outPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    expect(lines).toHaveLength(1);
    expect(lines[0]).toMatchObject({
      source: 'replay',
      answers: { t1: { keepCall: 0.3, keepResult: 0.95 } },
      messageAnswers: { msg_3: 0.15 },
    });
    expect(lines[0].questions).toEqual(record.questions); // questions untouched
    expect(calls).toBe(1);

    await main(['--in', inPath, '--out', outPath, '--api-key', 'test-key']);
    expect(readFileSync(outPath, 'utf8').trim().split('\n')).toHaveLength(1); // resume skips
    expect(calls).toBe(1);
    rmSync(dir, { recursive: true, force: true });
  });

  it('retries once when the first reply misses a question, then hard-fails', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'fc-chat-'));
    const inPath = join(dir, 'records.jsonl');
    const outPath = join(dir, 'compactions-glm.jsonl');
    writeFileSync(inPath, `${JSON.stringify(record)}\n`);
    let calls = 0;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        calls += 1;
        // always miss result_t1: forces the retry then the hard error
        return new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    call_t1: { type: 'noul', noul: 0.3 },
                    msg_3: { type: 'noul', noul: 0.15 },
                  }),
                },
              },
            ],
          }),
          { status: 200 },
        );
      }),
    );
    const main = (await import('../scripts/teacher-chat.js')).main as unknown as (
      argv: string[],
    ) => Promise<void>;
    await expect(
      main(['--in', inPath, '--out', outPath, '--api-key', 'test-key']),
    ).rejects.toThrow(/unanswered/);
    expect(calls).toBe(2); // one retry
    rmSync(dir, { recursive: true, force: true });
  });
});
