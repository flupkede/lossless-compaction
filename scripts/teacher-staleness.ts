/**
 * Teacher-labels the captured staleness records: re-asks the teacher (game pc,
 * clef-mix) on every repeat-pass record from the opencode plugin's capture
 * file, keeping the marked questions byte-identical, and writes schema-2
 * records with the teacher's answers into the training dir where
 * prepare-training picks them up.
 *
 *   npm run teacher-staleness -- [--in <records.jsonl>] [--out <file>]
 *                                [--url http://ollama.lan:11434/v1/systemone]
 *                                [--model clef-mix] [--min-pass 1] [--limit n]
 *
 * Appends one JSONL line per labeled record and skips records already present
 * in the output (keyed by a state+questions hash), so an interrupted run
 * resumes instead of re-asking.
 */
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { homedir } from 'node:os';
import { buildJevRequest, parseJevResponse } from '../src/index.js';
import { fnv1a } from './prepare-training.js';
import type { JevAnswer, JevQuestions, TrainingRecord } from '../src/index.js';

const DEFAULTS = {
  in: join(homedir(), '.fast-compaction', 'training', 'opencode-records.jsonl'),
  out: join(homedir(), '.fast-compaction', 'training', 'compactions-opencode-staleness.jsonl'),
  url: 'http://ollama.lan:11434/v1/systemone',
  model: 'clef-mix',
  minPass: 1,
  apiKey: 'ollama',
  timeoutMs: 600_000,
  // a cold clef-mix load off a slow disk can exceed ollama's internal 5-minute
  // runner-start window; once loaded, keep it resident for the whole run
  keepAlive: '2h',
} as const;

interface WrappedRecord {
  session?: string;
  pass?: number;
  previouslyKept?: number;
  record: TrainingRecord;
}

export function recordKey(record: TrainingRecord): string {
  return `${fnv1a(JSON.stringify(record.state))}-${fnv1a(JSON.stringify(record.questions))}`;
}

/** Ollama's /v1/systemone refuses text+schema above 64 KiB; the judge itself
 * asks in batches of <= 12, so the teacher does too. */
export const MAX_REQUEST_CHARS = 60_000;
export const MAX_QUESTIONS_PER_REQUEST = 12;

async function ask(
  url: string,
  model: string,
  state: TrainingRecord['state'],
  questions: TrainingRecord['questions'],
  keepAlive?: string,
): Promise<Record<string, JevAnswer>> {
  const request = buildJevRequest(
    { apiKey: DEFAULTS.apiKey, model, baseUrl: url, ...(keepAlive ? { extraBody: { keep_alive: keepAlive } } : {}) },
    state,
    questions,
  );
  const response = await fetch(request.url, {
    method: request.method,
    headers: request.headers,
    body: request.body,
    signal: AbortSignal.timeout(DEFAULTS.timeoutMs),
  });
  return (await parseJevResponse(response.status, response.ok, await response.text())).answers;
}

/** Asks every question in batches that fit the route's request cap; the
 * state is sent whole with each batch, exactly like the judge does. */
export async function askBatched(
  url: string,
  model: string,
  state: TrainingRecord['state'],
  questions: TrainingRecord['questions'],
  keepAlive?: string,
): Promise<Record<string, JevAnswer>> {
  const stateChars = JSON.stringify(state).length;
  if (stateChars + 500 > MAX_REQUEST_CHARS) {
    throw new Error(`state alone is ${stateChars} chars, over the ${MAX_REQUEST_CHARS} route cap`);
  }
  const merged: Record<string, JevAnswer> = {};
  const keys = Object.keys(questions);
  let batch: string[] = [];
  let batchChars = 0;
  const flush = async (): Promise<void> => {
    if (batch.length === 0) return;
    const batchQuestions: JevQuestions = Object.fromEntries(
      batch.map((key) => [key, questions[key]!]),
    );
    const answers = await ask(url, model, state, batchQuestions, keepAlive);
    for (const key of batch) {
      const answer = answers[key];
      if (answer === undefined) throw new Error(`teacher left ${key} unanswered`);
      merged[key] = answer;
    }
    batch = [];
    batchChars = 0;
  };
  for (const key of keys) {
    const questionChars = key.length + JSON.stringify(questions[key]).length + 4;
    if (batch.length > 0 && (batch.length >= MAX_QUESTIONS_PER_REQUEST || batchChars + questionChars > MAX_REQUEST_CHARS - stateChars)) {
      await flush();
    }
    batch.push(key);
    batchChars += questionChars;
  }
  await flush();
  return merged;
}

export function noulOf(answers: Record<string, JevAnswer>, key: string): number | undefined {
  const answer = answers[key];
  return answer && 'noul' in answer && typeof answer.noul === 'number' ? answer.noul : undefined;
}

export async function main(argv: string[]): Promise<void> {
  const stringFlag = (name: string): string | undefined => {
    const index = argv.indexOf(`--${name}`);
    return index === -1 || argv[index + 1] === undefined ? undefined : argv[index + 1];
  };
  const numberFlag = (name: string): number | undefined => {
    const value = stringFlag(name);
    return value === undefined ? undefined : Number(value);
  };
  const inPath = stringFlag('in') ?? DEFAULTS.in;
  const outPath = stringFlag('out') ?? DEFAULTS.out;
  const url = stringFlag('url') ?? DEFAULTS.url;
  const model = stringFlag('model') ?? DEFAULTS.model;
  const minPass = numberFlag('min-pass') ?? DEFAULTS.minPass;
  const keepAlive = stringFlag('keep-alive') ?? DEFAULTS.keepAlive;
  const limit = numberFlag('limit');

  let wrapped: WrappedRecord[] = [];
  let tornInput = 0;
  try {
    const raw = await readFile(inPath, 'utf8');
    for (const line of raw.split(/\r?\n/)) {
      if (line.trim().length === 0) continue;
      try {
        wrapped.push(JSON.parse(line) as WrappedRecord);
      } catch {
        // a torn append line from an interrupted plugin run: skip, not data loss
        tornInput += 1;
      }
    }
  } catch {
    console.error(`teacher-staleness: no capture file at ${inPath} — let the plugin collect first`);
    process.exitCode = 1;
    return;
  }
  const candidates = wrapped.filter((row) => (row.pass ?? 0) >= minPass);
  console.log(
    `teacher-staleness: ${wrapped.length} captured record(s), ${candidates.length} at pass >= ${minPass}` +
      (tornInput > 0 ? `, ${tornInput} torn line(s) skipped` : ''),
  );

  // resume: skip records already labeled in the output
  const done = new Set<string>();
  try {
    const existing = await readFile(outPath, 'utf8');
    for (const line of existing.split(/\r?\n/)) {
      if (line.trim().length === 0) continue;
      try {
        done.add(recordKey((JSON.parse(line) as TrainingRecord)));
      } catch {
        // a torn append line: ignore
      }
    }
  } catch {
    // no output yet
  }

  await mkdir(dirname(outPath), { recursive: true });
  let labeled = 0;
  let skipped = 0;
  let skippedEmpty = 0;
  let skippedTooBig = 0;
  for (const row of candidates) {
    if (limit !== undefined && labeled >= limit) break;
    const record = row.record;
    if (done.has(recordKey(record))) {
      skipped += 1;
      continue;
    }
    // nothing to relabel: asking the teacher would bill the run without
    // producing an example, and every rerun would re-ask the same record
    const hasCalls =
      Object.keys(record.questions ?? {}).length > 0 && Object.keys(record.answers ?? {}).length > 0;
    const hasMessages =
      record.messageQuestions !== undefined &&
      Object.keys(record.messageQuestions).length > 0 &&
      Object.keys(record.messageAnswers ?? {}).length > 0;
    if (!hasCalls && !hasMessages) {
      skippedEmpty += 1;
      continue;
    }
    const labeledRecord: TrainingRecord = {
      ...record,
      source: 'replay',
      answers: {},
    };
    // a state over the route cap can never be asked faithfully on the game pc
    // (the live judge's shim has no such cap) — skip it measurably
    if (JSON.stringify(record.state).length + 500 > MAX_REQUEST_CHARS) {
      skippedTooBig += 1;
      continue;
    }
    const callIds = Object.keys(record.answers ?? {});
    if (Object.keys(record.questions ?? {}).length > 0) {
      const answers = await askBatched(url, model, record.state, record.questions, keepAlive);
      for (const id of callIds) {
        const keepCall = noulOf(answers, `call_${id}`);
        const keepResult = noulOf(answers, `result_${id}`);
        if (keepCall === undefined || keepResult === undefined) {
          throw new Error(`teacher left call_${id}/result_${id} unanswered`);
        }
        labeledRecord.answers[id] = { keepCall, keepResult };
      }
    }
    if (record.messageQuestions && Object.keys(record.messageQuestions).length > 0) {
      const answers = await askBatched(url, model, record.state, record.messageQuestions, keepAlive);
      labeledRecord.messageAnswers = {};
      for (const [id, noul] of Object.entries(record.messageAnswers ?? {})) {
        const relabeled = noulOf(answers, id);
        if (relabeled === undefined) {
          throw new Error(`teacher left ${id} unanswered (was ${noul})`);
        }
        labeledRecord.messageAnswers[id] = relabeled;
      }
    }
    if (Object.keys(labeledRecord.answers).length === 0 && !labeledRecord.messageAnswers) continue;
    await appendFile(outPath, `${JSON.stringify(labeledRecord)}\n`, 'utf8');
    labeled += 1;
    if (labeled % 10 === 0) console.log(`teacher-staleness: labeled ${labeled}`);
  }
  console.log(
    `teacher-staleness: ${labeled} labeled, ${skipped} already done` +
      (skippedEmpty > 0 ? `, ${skippedEmpty} empty (not relabeled)` : '') +
      (skippedTooBig > 0 ? `, ${skippedTooBig} over the ${MAX_REQUEST_CHARS}-char route cap (skipped)` : '') +
      ` -> ${outPath}`,
  );
  if (labeled > 0) {
    // unload the teacher so the machine (a shared game pc) gets its RAM back;
    // keep_alive 0 answers this one request and releases the model
    try {
      await ask(
        url,
        model,
        { context: 'unload', goal: '', history: [] },
        { warm: { type: 'noul', instructions: 'unload' } },
        '0',
      );
      console.log('teacher-staleness: teacher unloaded');
    } catch {
      console.log('teacher-staleness: could not unload the teacher (run: ollama stop ' + model + ')');
    }
  }
  await writeFile(
    join(dirname(outPath), 'staleness-manifest.json'),
    `${JSON.stringify({ generated: new Date().toISOString(), in: inPath, out: outPath, model, minPass, labeled, skipped, skippedEmpty, skippedTooBig }, null, 2)}\n`,
    'utf8',
  );
}

if (process.argv[1] && process.argv[1].endsWith('teacher-staleness.ts')) {
  await main(process.argv.slice(2));
}
