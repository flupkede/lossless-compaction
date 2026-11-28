/**
 * Relabels training records with a strong chat model (GLM-flash via the
 * zai coding-plan gateway) instead of the local decision-model teacher: the
 * chat teacher sees the same {state, questions} the student trains on, but
 * answers from a 200k-context model, so real-session replays get better
 * labels than the 1.7B judge or the game-pc teacher can produce.
 *
 *   npm run teacher-chat -- --in <records.jsonl> [--out <file>]
 *                           [--url <baseURL>] [--model glm-5.3-flash]
 *                           [--api-key <key>] [--limit n]
 *
 * Appends one JSONL line per relabeled record; resume-safe (state+questions
 * hash skip). Output belongs in the training dir root so prepare-training's
 * glob picks it up; keep the input OUTSIDE that root (staging dir) or the
 * pre-relabel records would be globbed too.
 */
import { appendFile, mkdir, readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fnv1a, JUDGE_SYSTEM_PROMPT } from './prepare-training.js';
import type { JevAnswer, JevQuestions, TrainingRecord } from '../src/index.js';

const DEFAULTS = {
  url: 'https://gateway.ai.cloudflare.com/v1/48bdfd81d6cc06dde98a4f061c661f43/zai/custom-zai/api/coding/paas/v4/chat/completions',
  model: 'glm-5.3-flash',
  authPath: join(homedir(), '.local', 'share', 'opencode', 'auth.json'),
  authProvider: 'zai-coding-plan',
  timeoutMs: 600_000,
  // the chat endpoint has no 64 KiB route cap, but a whole record (state +
  // questions) can still be huge; skip what will not fit a sane request
  maxRequestChars: 400_000,
} as const;

export function recordKey(record: TrainingRecord): string {
  return `${fnv1a(JSON.stringify(record.state))}-${fnv1a(JSON.stringify(record.questions))}`;
}

/** Extracts the first JSON object from a chat reply that may carry prose
 * or markdown fences around it. */
export function extractJson(text: string): Record<string, unknown> {
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start === -1 || end <= start) throw new Error('reply holds no JSON object');
  return JSON.parse(text.slice(start, end + 1)) as Record<string, unknown>;
}

async function apiKey(explicit: string | undefined): Promise<string> {
  if (explicit) return explicit;
  const auth = JSON.parse(await readFile(DEFAULTS.authPath, 'utf8')) as Record<
    string,
    { key?: string }
  >;
  const key = auth[DEFAULTS.authProvider]?.key;
  if (!key) throw new Error(`no key for ${DEFAULTS.authProvider} in ${DEFAULTS.authPath} — pass --api-key`);
  return key;
}

/** One chat round-trip: the student's judge prompt, the record as the user
 * message, noul probabilities expected back. */
async function askChat(
  url: string,
  model: string,
  key: string,
  state: TrainingRecord['state'],
  questions: JevQuestions,
  keepThreshold: number,
): Promise<Record<string, JevAnswer>> {
  const body = JSON.stringify({
    model,
    temperature: 0,
    max_tokens: 4096,
    messages: [
      { role: 'system', content: JUDGE_SYSTEM_PROMPT },
      {
        role: 'user',
        content: JSON.stringify({ state, questions, keepThreshold }),
      },
    ],
  });
  const response = await fetch(url, {
    method: 'POST',
    headers: { authorization: `Bearer ${key}`, 'content-type': 'application/json' },
    body,
    signal: AbortSignal.timeout(DEFAULTS.timeoutMs),
  });
  if (!response.ok) {
    throw new Error(`chat teacher HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`);
  }
  const payload = extractJson(
    (((JSON.parse(await response.text()) as { choices?: { message?: { content?: string } }[] })
      .choices?.[0]?.message?.content) ?? ''),
  );
  const answers: Record<string, JevAnswer> = {};
  for (const [id, answer] of Object.entries(payload)) {
    if (
      answer &&
      typeof answer === 'object' &&
      'noul' in answer &&
      typeof (answer as { noul?: unknown }).noul === 'number'
    ) {
      answers[id] = { type: 'noul', noul: (answer as { noul: number }).noul };
    }
  }
  return answers;
}

/** Asks every question of one record; retries once so a single missed id in
 * a long reply does not sink the record. */
async function askRecord(
  url: string,
  model: string,
  key: string,
  record: TrainingRecord,
): Promise<Record<string, JevAnswer>> {
  const merged: Record<string, JevAnswer> = {};
  const wanted = { ...record.questions, ...record.messageQuestions } as JevQuestions;
  for (let attempt = 1; attempt <= 2; attempt++) {
    const missing = Object.keys(wanted).filter((id) => merged[id] === undefined);
    if (missing.length === 0) return merged;
    const batchQuestions: JevQuestions = Object.fromEntries(
      missing.map((id) => [id, wanted[id]!]),
    );
    const answers = await askChat(url, model, key, record.state, batchQuestions, record.keepThreshold);
    Object.assign(merged, answers);
  }
  const missing = Object.keys(wanted).filter((id) => merged[id] === undefined);
  throw new Error(`chat teacher left ${missing.length} question(s) unanswered: ${missing[0]} …`);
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
  const inPath = stringFlag('in');
  const outPath = stringFlag('out');
  const url = stringFlag('url') ?? DEFAULTS.url;
  const model = stringFlag('model') ?? DEFAULTS.model;
  const limit = numberFlag('limit');
  const key = await apiKey(stringFlag('api-key'));
  if (!inPath || !outPath) {
    console.error('teacher-chat: --in <records.jsonl> and --out <file> are required');
    process.exitCode = 1;
    return;
  }

  const records: TrainingRecord[] = [];
  let torn = 0;
  for (const line of (await readFile(inPath, 'utf8')).split(/\r?\n/)) {
    if (line.trim().length === 0) continue;
    try {
      records.push(JSON.parse(line) as TrainingRecord);
    } catch {
      torn += 1;
    }
  }

  const done = new Set<string>();
  try {
    for (const line of (await readFile(outPath, 'utf8')).split(/\r?\n/)) {
      if (line.trim().length === 0) continue;
      try {
        done.add(recordKey(JSON.parse(line) as TrainingRecord));
      } catch {
        // torn output line: ignore
      }
    }
  } catch {
    // no output yet
  }

  await mkdir(dirname(outPath), { recursive: true });
  let labeled = 0;
  let skipped = 0;
  let skippedTooBig = 0;
  for (const record of records) {
    if (limit !== undefined && labeled >= limit) break;
    if (done.has(recordKey(record))) {
      skipped += 1;
      continue;
    }
    const chars =
      JSON.stringify(record.state).length + JSON.stringify({ ...record.questions, ...record.messageQuestions }).length;
    if (chars > DEFAULTS.maxRequestChars) {
      skippedTooBig += 1;
      continue;
    }
    const answers = await askRecord(url, model, key, record);
    const labeledRecord: TrainingRecord = { ...record, source: 'replay', answers: {} };
    for (const id of Object.keys(record.answers ?? {})) {
      const keepCall = answers[`call_${id}`]?.type === 'noul' ? (answers[`call_${id}`] as { noul: number }).noul : undefined;
      const keepResult = answers[`result_${id}`]?.type === 'noul' ? (answers[`result_${id}`] as { noul: number }).noul : undefined;
      if (keepCall === undefined || keepResult === undefined) {
        throw new Error(`chat teacher left call_${id}/result_${id} unanswered`);
      }
      labeledRecord.answers[id] = { keepCall, keepResult };
    }
    if (record.messageQuestions) {
      labeledRecord.messageAnswers = {};
      for (const [id] of Object.entries(record.messageAnswers ?? {})) {
        const noul = answers[id]?.type === 'noul' ? (answers[id] as { noul: number }).noul : undefined;
        if (noul === undefined) throw new Error(`chat teacher left ${id} unanswered`);
        labeledRecord.messageAnswers[id] = noul;
      }
    }
    await appendFile(outPath, `${JSON.stringify(labeledRecord)}\n`, 'utf8');
    labeled += 1;
    if (labeled % 10 === 0) console.log(`teacher-chat: labeled ${labeled}`);
  }
  console.log(
    `teacher-chat: ${labeled} labeled, ${skipped} already done` +
      (skippedTooBig > 0 ? `, ${skippedTooBig} over ${DEFAULTS.maxRequestChars} chars (skipped)` : '') +
      (torn > 0 ? `, ${torn} torn input line(s) skipped` : '') +
      ` -> ${outPath}`,
  );
}

if (process.argv[1] && process.argv[1].endsWith('teacher-chat.ts')) {
  await main(process.argv.slice(2));
}
