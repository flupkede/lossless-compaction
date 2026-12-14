/**
 * System One-compatible shim for a chat-trained student judge.
 *
 * Ollama's /v1/systemone route only serves decision-capable (clef-arch)
 * models; a fine-tuned chat student needs this translation layer:
 * POST {state, questions} -> JUDGE_SYSTEM_PROMPT + payload -> ollama
 * /api/chat -> noul JSON -> {answers}. Run it next to any ollama:
 *
 *   npx tsx scripts/systemone-shim.ts --ollama http://ollama.example:11434
 *   npm run agreement -- --base-url http://localhost:11435/v1/systemone --model student
 */
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { JUDGE_SYSTEM_PROMPT } from './prepare-training.js';
import type { JevQuestions, JevResponse, JevState } from '../src/index.js';

export interface ShimOptions {
  port: number;
  ollamaUrl: string;
  model: string;
  numCtx: number;
  /** ollama keep_alive for the judge model (e.g. '30m', '1h'); unset = server default (5m). */
  keepAlive?: string;
  /** Idle gap after which the sticky num_ctx bucket falls back to per-request sizing. */
  stickyResetMs: number;
}

const DEFAULTS: ShimOptions = {
  port: 11435,
  ollamaUrl: 'http://127.0.0.1:11434',
  model: 'fast-compaction',
  numCtx: 32768,
  stickyResetMs: 30 * 60_000,
};

/** KV-cache bucket for a judge request: prompt chars/3 + a generation estimate that scales with the question count
 * (measured ~33 tokens per answer on the val set) + margin, rounded UP
 * to the next bucket so consecutive requests reuse the loaded runner.
 * VRAM scales with the bucket: 8K ctx ≈ 1.7 GB resident vs 3.2 GB at 32K
 * (Dec 1: the fixed 32K cost DWM its headroom next to whisper). Capped at
 * max — requests beyond it 400 as before. Reply and prompt both scale
 * with the question count, so the bucket always outruns the real reply. */
export function numCtxFor(promptChars: number, questionCount: number, max: number): number {
  const buckets = [8192, 16384, 24576, 32768].filter((bucket) => bucket <= max);
  const pool = buckets.length > 0 ? buckets : [max];
  // live states tokenize at <=3.3 chars/token (Dec 7: 17.3k-token prompts
  // 400'd in the 16K bucket at /3.8)
  const promptTokens = Math.ceil(promptChars / 3);
  const genTokens = Math.max(512, questionCount * 48 + 256);
  const need = promptTokens + genTokens + 512;
  return pool.find((bucket) => bucket >= need) ?? max;
}

/** Strips Qwen3 reasoning blocks; parses the first *balanced* JSON object,
 * ignoring whatever the model appended after it (observed live: an echoed
 * second object made first-brace-to-last-brace span both and fail). */
export function extractJson(text: string): unknown {
  const clean = text.replace(/<think>[\s\S]*?<\/think>/g, '');
  const start = clean.indexOf('{');
  if (start === -1) throw new Error('student reply has no JSON object');
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < clean.length; i += 1) {
    const ch = clean[i]!;
    if (escaped) {
      escaped = false;
      continue;
    }
    if (inString && ch === '\\') {
      escaped = true;
      continue;
    }
    if (ch === '"') {
      inString = !inString;
      continue;
    }
    if (inString) continue;
    if (ch === '{') depth += 1;
    else if (ch === '}' && (depth -= 1) === 0) {
      return JSON.parse(clean.slice(start, i + 1));
    }
  }
  throw new Error('student reply has no balanced JSON object');
}

/** Maps the student's reply onto every question id; missing/unparseable -> 0.5. */
export function toAnswers(questions: JevQuestions, reply: unknown): JevResponse {
  const parsed = typeof reply === 'object' && reply !== null ? (reply as Record<string, unknown>) : {};
  const answers: JevResponse['answers'] = {};
  for (const id of Object.keys(questions)) {
    const value = (parsed as Record<string, { noul?: unknown }>)[id]?.noul;
    const noul = typeof value === 'number' && Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0.5;
    answers[id] = { type: 'noul', noul };
  }
  return { answers };
}

/** Judge timing from an ollama chat response; undefined when it reports none. */
export function judgeMetrics(data: Record<string, unknown>): JevResponse['judge'] {
  const ms = (value: unknown): number | undefined =>
    typeof value === 'number' && Number.isFinite(value) ? Math.round(value / 1e6) : undefined;
  const count = (value: unknown): number | undefined =>
    typeof value === 'number' && Number.isFinite(value) ? value : undefined;
  const timing: NonNullable<JevResponse['judge']> = {};
  const loadMs = ms(data.load_duration);
  if (loadMs !== undefined) timing.loadMs = loadMs;
  const promptMs = ms(data.prompt_eval_duration);
  if (promptMs !== undefined) timing.promptMs = promptMs;
  const promptTokens = count(data.prompt_eval_count);
  if (promptTokens !== undefined) timing.promptTokens = promptTokens;
  const genMs = ms(data.eval_duration);
  if (genMs !== undefined) timing.genMs = genMs;
  const genTokens = count(data.eval_count);
  if (genTokens !== undefined) timing.genTokens = genTokens;
  return Object.keys(timing).length > 0 ? timing : undefined;
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let data = '';
    req.on('data', (chunk) => (data += chunk));
    req.on('end', () => resolve(data));
    req.on('error', reject);
  });
}

/** One response exit: ignores double writes when a client vanished mid-request. */
function respond(res: ServerResponse, status: number, body: string): void {
  if (res.headersSent || res.destroyed) return;
  res.writeHead(status, { 'content-type': 'application/json' });
  res.end(body);
}

export function createShimServer(options: Partial<ShimOptions>, fetcher: typeof fetch = fetch): Server {
  const config = { ...DEFAULTS, ...options };
  // The bucket only grows while the judge stays loaded: every bucket change
  // reloads the runner, and concurrent sessions flipping between buckets
  // stalled requests for minutes (Dec 7). An idle gap resets it.
  let stickyCtx = 0;
  let lastRequestAt = 0;
  return createServer(async (req: IncomingMessage, res: ServerResponse) => {
    res.on('error', () => undefined);
    if (req.method !== 'POST') {
      respond(res, 200, 'systemone-shim: POST {state, questions} here\n');
      return;
    }
    try {
      const body = JSON.parse(await readBody(req)) as {
        model?: string;
        state: JevState;
        questions: JevQuestions;
        keepThreshold?: number;
      };
      const model = body.model || config.model;
      const questionCount = Object.keys(body.questions).length;
      const messages = [
        { role: 'system', content: JUDGE_SYSTEM_PROMPT },
        {
          role: 'user',
          content: JSON.stringify({
            state: body.state,
            questions: body.questions,
            keepThreshold: body.keepThreshold ?? 0.5,
          }),
        },
      ];
      const t0 = Date.now();
      const promptChars = JSON.stringify(messages).length;
      if (t0 - lastRequestAt > config.stickyResetMs) stickyCtx = 0;
      lastRequestAt = t0;
      const numCtx = Math.max(stickyCtx, numCtxFor(promptChars, questionCount, config.numCtx));
      stickyCtx = numCtx;
      const upstream = await fetcher(`${config.ollamaUrl}/api/chat`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          model,
          messages,
          stream: false,
          // large question sets truncate at the model's 4096 default: the answer
          // JSON alone is ~4.8k tokens for 146 questions (Nov 29: 25/320 val
          // examples died as unparseable JSON; request options override the
          // model). A live batch is ≤12 questions ≈ 400 reply tokens, so the
          // cap scales with the question count: a runaway reply now burns
          // ~17 s instead of the ~110 s a flat 8192 cap cost (Dec 14: two
          // runaways of 117 s/186 s, both still unparseable).
          ...(config.keepAlive ? { keep_alive: config.keepAlive } : {}),
          options: {
            temperature: 0,
            num_ctx: numCtx,
            num_predict: Math.min(8192, 512 + 64 * questionCount),
          },
        }),
      });
      if (!upstream.ok) {
        const detail = `ollama ${upstream.status}: ${(await upstream.text()).slice(0, 160)}`;
        console.log(`${new Date().toISOString()} ${model} ERROR ${detail}`);
        respond(res, 502, JSON.stringify({ error: detail }));
        return;
      }
      const data = (await upstream.json()) as { message?: { content?: string } } & Record<string, unknown>;
      const reply = data.message?.content ?? '';
      const judge = judgeMetrics(data);
      const payload: Record<string, unknown> = { ...toAnswers(body.questions, extractJson(reply)) };
      if (judge) payload.judge = judge;
      respond(res, 200, JSON.stringify(payload));
      console.log(
        `${new Date().toISOString()} ${model} questions=${Object.keys(body.questions).length} ctx=${numCtx} ${Date.now() - t0}ms` +
          (judge
            ? ` load=${judge.loadMs ?? 0} prefill=${judge.promptMs ?? 0}(${judge.promptTokens ?? 0}) gen=${judge.genMs ?? 0}(${judge.genTokens ?? 0})`
            : ''),
      );
    } catch (error) {
      console.log(`${new Date().toISOString()} ERROR ${String(error).slice(0, 160)}`);
      respond(res, 502, JSON.stringify({ error: String(error) }));
    }
  });
}

function stringFlag(name: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  return index === -1 ? undefined : process.argv[index + 1];
}

if (process.argv[1] && process.argv[1].endsWith('systemone-shim.ts')) {
  const port = Number(stringFlag('port') ?? DEFAULTS.port);
  const ollamaUrl = stringFlag('ollama') ?? DEFAULTS.ollamaUrl;
  const model = stringFlag('model') ?? process.env.OLLAMA_MODEL ?? DEFAULTS.model;
  const numCtx = Number(stringFlag('num-ctx') ?? DEFAULTS.numCtx);
  const keepAlive = stringFlag('keep-alive');
  createShimServer({ port, ollamaUrl, model, numCtx, keepAlive }).listen(port, () => {
    console.log(`systemone-shim: listening on :${port}, ollama ${ollamaUrl}, model ${model}, num_ctx <=${numCtx} (bucketed, sticky), keep_alive ${keepAlive ?? 'server default'}`);
  });
}
