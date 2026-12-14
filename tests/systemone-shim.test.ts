import { describe, expect, it } from 'vitest';
import { createShimServer, extractJson, judgeMetrics, numCtxFor, toAnswers } from '../scripts/systemone-shim.js';
import type { AddressInfo } from 'node:net';

describe('judgeMetrics', () => {
  it('maps ollama eval metrics onto ms/token fields', () => {
    expect(judgeMetrics({
      load_duration: 7_360_000_000,
      prompt_eval_duration: 930_123_456,
      prompt_eval_count: 3102,
      eval_duration: 3_310_000_000,
      eval_count: 266,
    })).toEqual({ loadMs: 7360, promptMs: 930, promptTokens: 3102, genMs: 3310, genTokens: 266 });
  });
  it('keeps partial metrics and omits missing ones', () => {
    expect(judgeMetrics({ eval_duration: 800_000_000 })).toEqual({ genMs: 800 });
  });
  it('returns undefined when nothing is reported', () => {
    expect(judgeMetrics({})).toBeUndefined();
    expect(judgeMetrics({ total_duration: 'nonsense' })).toBeUndefined();
  });
});

describe('numCtxFor', () => {
  it('small prompts land in the 8K bucket', () => {
    expect(numCtxFor(2_000, 1, 32_768)).toBe(8192);
  });
  it('rounds up to the next bucket so the loaded runner is reused', () => {
    expect(numCtxFor(30_000, 30, 32_768)).toBe(16_384); // ~10k prompt + ~1.7k gen
    expect(numCtxFor(55_000, 100, 32_768)).toBe(24_576); // ~18.3k prompt + ~5k gen
    expect(numCtxFor(90_000, 200, 32_768)).toBe(32_768); // ~30k prompt + ~9.8k gen
  });
  it('sizes a dense 17.3k-token live prompt above the 16K bucket', () => {
    expect(numCtxFor(57_000, 12, 32_768)).toBe(24_576);
  });
  it('caps at max, keeping the old over-limit 400 behavior', () => {
    expect(numCtxFor(200_000, 500, 32_768)).toBe(32_768);
  });
  it('falls back to max when max sits below the smallest bucket', () => {
    expect(numCtxFor(2_000, 1, 4_096)).toBe(4_096);
  });
});

describe('extractJson', () => {
  it('parses plain JSON', () => {
    expect(extractJson('{"a":1}')).toEqual({ a: 1 });
  });
  it('strips a reasoning block and prose', () => {
    expect(extractJson('<think>\nabc</think>\nSure! {"a":{"noul":0.9}} done')).toEqual({ a: { noul: 0.9 } });
  });
  it('throws without braces', () => {
    expect(() => extractJson('no json here')).toThrow();
  });
  it('takes the first balanced object when the model echoes a second one', () => {
    // observed live: first-brace-to-last-brace spanned both objects and failed
    expect(extractJson('{"call_1":{"noul":0.8}}{"call_1":{"noul":0.8}}')).toEqual({
      call_1: { noul: 0.8 },
    });
  });
  it('ignores trailing prose containing braces', () => {
    expect(extractJson('{"a":{"noul":0.3}} note: keep } nearby')).toEqual({ a: { noul: 0.3 } });
  });
  it('handles braces and escapes inside string values', () => {
    expect(extractJson('{"a":"with \\" quote and } brace","b":{"noul":1}} tail }')).toEqual({
      a: 'with " quote and } brace',
      b: { noul: 1 },
    });
  });
  it('throws only when no complete object exists', () => {
    expect(extractJson('{"a":{"noul":0.3}} unclosed {"x":1')).toEqual({ a: { noul: 0.3 } });
    expect(() => extractJson('{"x":1')).toThrow(/balanced/);
  });
});

describe('toAnswers', () => {
  const questions = {
    call_1: { type: 'noul', instructions: 'i' },
    msg_2: { type: 'noul', instructions: 'j' },
  } as const;
  it('maps reply values and clamps to [0,1]', () => {
    const got = toAnswers(questions, { call_1: { noul: 1.7 }, msg_2: { noul: 0.2 } });
    expect(got.answers.call_1).toEqual({ type: 'noul', noul: 1 });
    expect(got.answers.msg_2).toEqual({ type: 'noul', noul: 0.2 });
  });
  it('falls back to 0.5 for missing or invalid ids', () => {
    const got = toAnswers(questions, { call_1: { noul: 'high' } });
    expect(got.answers.call_1).toEqual({ type: 'noul', noul: 0.5 });
    expect(got.answers.msg_2).toEqual({ type: 'noul', noul: 0.5 });
  });
});

describe('createShimServer', () => {
  it('translates a systemone request into an ollama chat call', async () => {
    let captured: { url: string; body: string } | undefined;
    const fetcher = (async (url: unknown, init?: { body?: string }) => {
      captured = { url: String(url), body: init?.body ?? '' };
      return {
        ok: true,
        json: async () => ({ message: { content: '{"call_1":{"noul":0.9}}' } }),
      } as Response;
    }) as typeof fetch;
    const server = createShimServer({ port: 0 }, fetcher);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;
    try {
      const response = await fetch(`http://127.0.0.1:${port}/v1/systemone`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ state: 's', questions: { call_1: { type: 'noul', instructions: 'i' } } }),
      });
      expect(response.status).toBe(200);
      expect(await response.json()).toEqual({ answers: { call_1: { type: 'noul', noul: 0.9 } } });
      expect(captured?.url).toBe('http://127.0.0.1:11434/api/chat');
      const sent = JSON.parse(captured!.body);
      expect(sent.model).toBe('fast-compaction');
      expect(sent.stream).toBe(false);
      // large question sets need > the model's 4096 default: 146 questions
      // alone produce ~4.8k tokens of answer JSON (Nov 29: 25/320 truncated).
      // num_predict scales with the question count (512 + 64/question, capped
      // at 8192) so a runaway reply is bounded; this 1-question fixture gets 576.
      // num_ctx is bucketed to the request size: this tiny fixture lands in
      // the 8K bucket, so the KV cache (and VRAM) scales with the request.
      expect(sent.options).toEqual({ temperature: 0, num_ctx: 8192, num_predict: 576 });
      expect(sent.messages[0].role).toBe('system');
      expect(JSON.parse(sent.messages[1].content)).toEqual({
        state: 's',
        questions: { call_1: { type: 'noul', instructions: 'i' } },
        keepThreshold: 0.5,
      });
    } finally {
      server.close();
    }
  });

  it('forwards judge timing when the upstream reports it', async () => {
    const fetcher = (async () => ({
      ok: true,
      json: async () => ({
        message: { content: '{"call_1":{"noul":0.9}}' },
        load_duration: 7_360_000_000,
        prompt_eval_duration: 900_000_000,
        prompt_eval_count: 3000,
        eval_duration: 3_000_000_000,
        eval_count: 250,
      }),
    })) as unknown as typeof fetch;
    const server = createShimServer({ port: 0 }, fetcher);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;
    try {
      const response = await fetch(`http://127.0.0.1:${port}/v1/systemone`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ state: 's', questions: { call_1: { type: 'noul', instructions: 'i' } } }),
      });
      expect(await response.json()).toEqual({
        answers: { call_1: { type: 'noul', noul: 0.9 } },
        judge: { loadMs: 7360, promptMs: 900, promptTokens: 3000, genMs: 3000, genTokens: 250 },
      });
    } finally {
      server.close();
    }
  });

  it('omits the judge field when the upstream reports no timing', async () => {
    const fetcher = (async () => ({
      ok: true,
      json: async () => ({ message: { content: '{"call_1":{"noul":0.9}}' } }),
    })) as unknown as typeof fetch;
    const server = createShimServer({ port: 0 }, fetcher);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as AddressInfo).port;
    try {
      const response = await fetch(`http://127.0.0.1:${port}/v1/systemone`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ state: 's', questions: { call_1: { type: 'noul', instructions: 'i' } } }),
      });
      expect(await response.json()).toEqual({ answers: { call_1: { type: 'noul', noul: 0.9 } } });
    } finally {
      server.close();
    }
  });

  it('sends keep_alive only when configured', async () => {
    const bodies: string[] = [];
    const fetcher = (async (url: unknown, init?: { body?: string }) => {
      bodies.push(init?.body ?? '');
      return {
        ok: true,
        json: async () => ({ message: { content: '{"call_1":{"noul":0.9}}' } }),
      } as Response;
    }) as unknown as typeof fetch;
    for (const options of [{ port: 0 }, { port: 0, keepAlive: '1h' }]) {
      const server = createShimServer(options, fetcher);
      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      const port = (server.address() as AddressInfo).port;
      try {
        await fetch(`http://127.0.0.1:${port}/v1/systemone`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ state: 's', questions: { call_1: { type: 'noul', instructions: 'i' } } }),
        });
      } finally {
        server.close();
      }
    }
    expect(JSON.parse(bodies[0]!).keep_alive).toBeUndefined();
    expect(JSON.parse(bodies[1]!).keep_alive).toBe('1h');
  });

  it('keeps the largest bucket until an idle gap resets it', async () => {
    const ctxs: number[] = [];
    const fetcher = (async (url: unknown, init?: { body?: string }) => {
      ctxs.push(JSON.parse(init?.body ?? '{}').options.num_ctx);
      return {
        ok: true,
        json: async () => ({ message: { content: '{"call_1":{"noul":0.9}}' } }),
      } as Response;
    }) as unknown as typeof fetch;
    const send = async (port: number, state: string) =>
      fetch(`http://127.0.0.1:${port}/v1/systemone`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ state, questions: { call_1: { type: 'noul', instructions: 'i' } } }),
      });
    for (const stickyResetMs of [60_000, 0]) {
      const server = createShimServer({ port: 0, stickyResetMs }, fetcher);
      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      const port = (server.address() as AddressInfo).port;
      try {
        await send(port, 'x'.repeat(30_000));
        await new Promise((resolve) => setTimeout(resolve, 5));
        await send(port, 's');
      } finally {
        server.close();
      }
    }
    expect(ctxs).toEqual([16_384, 16_384, 16_384, 8192]);
  });
});
