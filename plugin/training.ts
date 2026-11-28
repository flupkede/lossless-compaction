import { appendFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import type { TrainingRecord } from 'fast-compaction';

/** Context the opencode hook adds around each record so repeat passes
 * (the staleness situations) are recognizable without the transcript:
 * `pass` counts compactions of this session (0 = first), `previouslyKept`
 * is how many stored messages the judge re-saw. */
export interface RecordMeta {
  session: string;
  pass: number;
  previouslyKept: number;
}

/** Appends one wrapped training record. compact() ignores a trainingLog that
 * throws, so an unwritable path never breaks compaction. */
export function appendTrainingRecord(path: string, meta: RecordMeta, record: TrainingRecord): void {
  mkdirSync(dirname(path), { recursive: true });
  appendFileSync(path, `${JSON.stringify({ ...meta, record })}\n`);
}
