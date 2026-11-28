import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { appendTrainingRecord } from './training.js';
import type { TrainingRecord } from 'fast-compaction';

const record = {
  schema: 2,
  ts: '2026-11-28T12:00:00.000Z',
  source: 'live',
  state: { instructions: 'x', history: [] },
  stateTokens: 10,
  stateStage: 'full',
  questions: {},
  answers: {},
  decisions: [],
  keepThreshold: 0.5,
} as unknown as TrainingRecord;

describe('appendTrainingRecord', () => {
  it('appends one wrapped JSONL line and creates the parent directory', () => {
    const dir = mkdtempSync(join(tmpdir(), 'fc-training-'));
    const path = join(dir, 'nested', 'records.jsonl');
    try {
      appendTrainingRecord(path, { session: 's1', pass: 1, previouslyKept: 7 }, record);
      appendTrainingRecord(path, { session: 's1', pass: 2, previouslyKept: 5 }, record);
      const lines = readFileSync(path, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
      expect(lines).toHaveLength(2);
      expect(lines[0]).toMatchObject({ session: 's1', pass: 1, previouslyKept: 7 });
      expect(lines[1]).toMatchObject({ pass: 2 });
      expect(lines[0].record).toMatchObject({ source: 'live', schema: 2 });
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
