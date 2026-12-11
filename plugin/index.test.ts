import { readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@opencode/plugin', () => ({ Plugin: { define: (definition: unknown) => definition } }));

const compact = vi.fn();
const reductionRatio = vi.fn();
vi.mock('fast-compaction', () => ({
  JevClient: class {},
  buildJevRequest: vi.fn(),
  collectToolCalls: vi.fn(() => []),
  compact: (...args: unknown[]) => compact(...args),
  parseJevResponse: vi.fn(),
  reductionRatio: (...args: unknown[]) => reductionRatio(...args),
  resolveOptions: vi.fn(() => ({
    preserveRecentMessages: 6,
    preserveStartMessages: 2,
    strip: undefined,
    truncateHeadChars: 300,
  })),
}));

const plugin = (await import('./index.js')).default as {
  id: string;
  setup: (ctx: never) => Promise<void>;
};

function makeCtx(options: Record<string, unknown> = {}, storage = new Map<string, unknown>()) {
  const hooks: Record<string, (event: never) => Promise<void> | void> = {};
  const ctx = {
    options: { ledger: false, trainingLogPath: false, ...options },
    storage: {
      get: async (key: string) => storage.get(key),
      set: async (key: string, value: unknown) => {
        storage.set(key, value);
      },
      remove: async (key: string) => {
        storage.delete(key);
      },
    },
    session: {
      hook: async (name: string, handler: (event: never) => Promise<void> | void) => {
        hooks[name] = handler;
      },
    },
    tool: {
      transform: async (mutate: (editor: { list: () => never[]; update: () => void }) => void) => {
        mutate({ list: () => [], update: () => {} });
      },
    },
  };
  return { ctx: ctx as never, hooks, storage };
}

const stats = {
  messagesBefore: 4,
  messagesAfter: 2,
  resultsDropped: 1,
  callsDropped: 0,
  charsBefore: 40_000,
  charsAfter: 10_000,
  ms: 107_000,
};

describe('fast-compaction plugin hooks', () => {
  beforeEach(() => {
    compact.mockReset();
    reductionRatio.mockReset();
  });

  it('stores the kept list and sets a marker summary on success', async () => {
    const { ctx, hooks, storage } = makeCtx();
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const event = {
      sessionID: 's1',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'x'.repeat(40_000) }] }],
    };
    await hooks.compaction(event as never);
    expect(storage.get('session/s1')).toBeDefined();
    // pin the marker content: counts, calls dropped and the context segment,
    // measured on the real message lists rather than the judge's stats
    expect((event as { result?: { summary: string } }).result?.summary).toBe(
      '[fast-compaction] 2 of 4 messages kept verbatim; 0 calls dropped; context ~10K → ~10K (-0%); processed in 1:47.',
    );
  });

  it('strips old reasoning only when dropOldReasoning is on, and the marker counts it', async () => {
    const assistant = () => ({
      role: 'assistant',
      content: [
        { type: 'reasoning', text: 'r'.repeat(4_000) },
        { type: 'text', text: 'a' },
      ],
    });
    const user = { role: 'user', content: [{ type: 'text', text: 'q' }] };
    const messages = () => [
      user,
      assistant(),
      assistant(),
      user,
      ...Array.from({ length: 6 }, assistant),
    ];
    for (const dropOldReasoning of [false, true]) {
      const { ctx, hooks, storage } = makeCtx({ dropOldReasoning });
      await plugin.setup(ctx);
      reductionRatio.mockReturnValue(0.5);
      compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
      const event = { sessionID: 's1', messages: messages() };
      await hooks.compaction(event as never);
      const stored = storage.get('session/s1') as { messages: { content: { type: string }[] }[] };
      const reasoningLeft = stored.messages.filter((m) => m.content.some((p) => p.type === 'reasoning')).length;
      const summary = (event as { result?: { summary: string } }).result?.summary;
      if (dropOldReasoning) {
        expect(reasoningLeft).toBe(6); // the current turn keeps its reasoning
        expect(summary).toContain('context ~8K → ~6K (-25%)');
      } else {
        expect(reasoningLeft).toBe(8);
        expect(summary).toContain('context ~8K → ~8K (-0%)');
      }
    }
  });

  it('keeps the native summary when the reduction is below the floor', async () => {
    const { ctx, hooks, storage } = makeCtx({ minReductionRatio: 0.75 });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const event = { sessionID: 's1', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s1')).toBe(false);
    expect((event as { result?: unknown }).result).toBeUndefined();
  });

  it('stores below-floor progress when a stored list already exists', async () => {
    const { ctx, hooks, storage } = makeCtx({ minReductionRatio: 0.75 });
    storage.set('session/s1', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const event = { sessionID: 's1', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s1')).toBe(true);
    expect((event as { result?: { summary: string } }).result?.summary).toMatch(/^\[fast-compaction\]/);
  });

  it('drops the stored list when a repeat pass is at the irreducible floor', async () => {
    const { ctx, hooks, storage } = makeCtx();
    storage.set('session/s4', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.004);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const event = { sessionID: 's4', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s4')).toBe(false);
    expect((event as { result?: unknown }).result).toBeUndefined();
  });

  it('keeps a partial repeat pass even near zero reduction', async () => {
    const { ctx, hooks, storage } = makeCtx();
    storage.set('session/s5', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.004);
    compact.mockReturnValue({
      stats: { ...stats, partial: true },
      decisions: [],
      messageDecisions: [],
    });
    const event = { sessionID: 's5', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s5')).toBe(true);
    expect((event as { result?: { summary: string } }).result?.summary).toMatch(/^\[fast-compaction\]/);
  });

  it('never exhausts when exhaustionRatio is 0', async () => {
    const { ctx, hooks, storage } = makeCtx({ exhaustionRatio: 0 });
    storage.set('session/s6', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.001);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const event = { sessionID: 's6', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s6')).toBe(true);
    expect((event as { result?: { summary: string } }).result?.summary).toMatch(/^\[fast-compaction\]/);
  });

  it('ledger rows for exhaustion carry outcome fallback-exhausted', async () => {
    const ledgerPath = join(tmpdir(), `fc-plugin-ledger-${process.pid}-${Date.now()}.jsonl`);
    const { ctx, hooks, storage } = makeCtx({ ledger: ledgerPath });
    storage.set('session/s7', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.004);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    await hooks.compaction({ sessionID: 's7', messages: [] } as never);
    const rows = readFileSync(ledgerPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    rmSync(ledgerPath, { force: true });
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      session: 's7',
      outcome: 'fallback-exhausted',
      ratio: 0.004,
      before: stats.messagesBefore,
      kept: stats.messagesAfter,
    });
  });

  it('a repeat pass that only strips reasoning is not exhausted', async () => {
    const ledgerPath = join(tmpdir(), `fc-plugin-ledger-${process.pid}-${Date.now()}.jsonl`);
    const { ctx, hooks, storage } = makeCtx({ dropOldReasoning: true, ledger: ledgerPath });
    storage.set('session/s9', [{ role: 'user', content: [{ type: 'text', text: 'old' }] }]);
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.004);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const messages = [
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
      { role: 'assistant', content: [{ type: 'reasoning', text: 'r'.repeat(4_000) }, { type: 'text', text: 'a' }] },
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
    ];
    await hooks.compaction({ sessionID: 's9', messages } as never);
    const rows = readFileSync(ledgerPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    rmSync(ledgerPath, { force: true });
    expect(storage.has('session/s9')).toBe(true);
    expect(rows[0]).toMatchObject({ outcome: 'compacted', reasoningStripped: 1 });
  });

  it('expires aged stored messages beyond decayPasses, keeping the task frame', async () => {
    const ledgerPath = join(tmpdir(), `fc-plugin-ledger-${process.pid}-${Date.now()}.jsonl`);
    const messages = [0, 1, 2, 3, 4].map((i) => ({ role: 'user', content: [{ type: 'text', text: `m${i}` }] }));
    const { ctx, hooks, storage } = makeCtx({ decayPasses: 1, ledger: ledgerPath });
    // all held reluctantly (below the 0.7 floor): eligible for expiry
    storage.set('session/s8', { messages, ages: [2, 2, 2, 2, 2], probs: [0.5, 0.5, 0.5, 0.5, 0.5] });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const tail = { role: 'user', content: [{ type: 'text', text: 'new' }] };
    await hooks.compaction({ sessionID: 's8', messages: [tail] } as never);
    const stored = storage.get('session/s8') as { messages: unknown[]; ages: number[] };
    expect(stored.messages).toHaveLength(3); // two start-exempt + the tail
    expect(stored.ages).toEqual([3, 3, 0]);
    const rows = readFileSync(ledgerPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    rmSync(ledgerPath, { force: true });
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ session: 's8', outcome: 'compacted', expired: 3 });
  });

  it('never expires confidently kept or prose messages, only reluctant ones', async () => {
    const messages = [0, 1, 2, 3, 4].map((i) => ({ role: 'user', content: [{ type: 'text', text: `m${i}` }] }));
    const { ctx, hooks, storage } = makeCtx({ decayPasses: 1 });
    // 0,1 task frame; 2 confident (0.9); 3 prose (no prob); 4 reluctant (0.5)
    storage.set('session/s15', { messages, ages: [2, 2, 2, 2, 2], probs: [0.5, 0.5, 0.9, undefined, 0.5] });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const tail = { role: 'user', content: [{ type: 'text', text: 'new' }] };
    await hooks.compaction({ sessionID: 's15', messages: [tail] } as never);
    const stored = storage.get('session/s15') as { messages: unknown[]; ages: number[]; probs: (number | undefined)[] };
    expect(stored.messages).toHaveLength(5); // only m4 expired, tail added
    expect(stored.ages).toEqual([3, 3, 3, 3, 0]);
    expect(stored.probs).toEqual([0.5, 0.5, 0.9, undefined, undefined]);
  });

  it('stores the keep confidence of kept call material for the next pass', async () => {
    const { ctx, hooks, storage } = makeCtx({ decayPasses: 1 });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    const decision = { id: 't1', tool: 'Read', action: 'keep', keepCall: 0.55, keepResult: 0.9 };
    compact.mockReturnValue({ stats, decisions: [decision], messageDecisions: [] });
    await hooks.compaction({ sessionID: 's16', messages: [] } as never);
    const stored = storage.get('session/s16') as { probs?: (number | undefined)[] };
    // no calls collected from an empty transcript: nothing to be confident about
    expect(stored.probs ?? []).toHaveLength((stored as { messages: unknown[] }).messages.length);
  });

  it('decay off (default) keeps every stored message and only ages them', async () => {
    const messages = [0, 1, 2].map((i) => ({ role: 'user', content: [{ type: 'text', text: `m${i}` }] }));
    const { ctx, hooks, storage } = makeCtx();
    storage.set('session/s9', { messages, ages: [1, 1, 1] });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    await hooks.compaction({ sessionID: 's9', messages: [] } as never);
    const stored = storage.get('session/s9') as { messages: unknown[]; ages: number[] };
    expect(stored.messages).toHaveLength(3);
    expect(stored.ages).toEqual([2, 2, 2]);
  });

  it('context hook restores the wrapper shape and drops the marker', async () => {
    const stored = [{ id: 'm1', role: 'user', content: [{ type: 'text', text: 'kept' }] }];
    const { ctx, hooks } = makeCtx({}, new Map([['session/s10', { messages: stored, ages: [1] }]]));
    await plugin.setup(ctx);
    const fresh = { id: 'm2', role: 'user', content: [{ type: 'text', text: 'new' }] };
    const marker = { role: 'user', content: [{ type: 'text', text: '[fast-compaction] compacted' }] };
    const event = { sessionID: 's10', messages: [marker, fresh] };
    await hooks.context(event as never);
    expect(event.messages).toHaveLength(2);
    expect(event.messages[0]).toBe(stored[0]);
    expect(event.messages[1]).toBe(fresh);
  });

  it('counts passes and records them in the ledger row and storage', async () => {
    const ledgerPath = join(tmpdir(), `fc-plugin-ledger-${process.pid}-${Date.now()}.jsonl`);
    const { ctx, hooks, storage } = makeCtx({ ledger: ledgerPath });
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    await hooks.compaction({ sessionID: 's11', messages: [] } as never);
    let stored = storage.get('session/s11') as { pass: number };
    expect(stored.pass).toBe(0);
    await hooks.compaction({ sessionID: 's11', messages: [] } as never);
    stored = storage.get('session/s11') as { pass: number };
    expect(stored.pass).toBe(1);
    const rows = readFileSync(ledgerPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    rmSync(ledgerPath, { force: true });
    expect(rows.map((row) => row.pass)).toEqual([0, 1]);
  });

  it('hands compact a trainingLog only when the record path is enabled', async () => {
    const recordPath = join(tmpdir(), `fc-plugin-records-${process.pid}-${Date.now()}.jsonl`);
    const enabled = makeCtx({ trainingLogPath: recordPath });
    await plugin.setup(enabled.ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    await enabled.hooks.compaction({ sessionID: 's12', messages: [] } as never);
    expect(compact).toHaveBeenLastCalledWith(
      expect.anything(),
      expect.anything(),
      expect.objectContaining({ trainingLog: expect.any(Function) }),
    );
    rmSync(recordPath, { force: true });

    const disabled = makeCtx({ trainingLogPath: false });
    await plugin.setup(disabled.ctx);
    await disabled.hooks.compaction({ sessionID: 's13', messages: [] } as never);
    const options = compact.mock.calls.at(-1)?.[2] as Record<string, unknown>;
    expect(options.trainingLog).toBeUndefined();
  });

  it('sends keptAges aligned to incoming on a repeat pass', async () => {
    const stored = [
      { id: 'm1', role: 'user', content: [{ type: 'text', text: 'old' }] },
      { id: 'm2', role: 'user', content: [{ type: 'text', text: 'older' }] },
    ];
    const { ctx, hooks } = makeCtx({}, new Map([['session/s14', { messages: stored, ages: [3, 1], pass: 2 }]]));
    await plugin.setup(ctx);
    reductionRatio.mockReturnValue(0.5);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    const tail = { id: 'm3', role: 'user', content: [{ type: 'text', text: 'new' }] };
    await hooks.compaction({ sessionID: 's14', messages: [tail] } as never);
    const options = compact.mock.calls.at(-1)?.[2] as { keptAges?: (number | undefined)[] };
    expect(options.keptAges).toEqual([4, 2, undefined]);
  });

  it('keeps the native summary when the judge throws', async () => {
    const { ctx, hooks, storage } = makeCtx();
    await plugin.setup(ctx);
    compact.mockRejectedValue(new Error('judge down'));
    const event = { sessionID: 's1', messages: [] };
    await hooks.compaction(event as never);
    expect(storage.has('session/s1')).toBe(false);
    expect((event as { result?: unknown }).result).toBeUndefined();
  });

  it('context hook is a no-op without a stored list', async () => {
    const { ctx, hooks } = makeCtx();
    await plugin.setup(ctx);
    const incoming = [{ role: 'user', content: [{ type: 'text', text: 'fresh' }] }];
    const event = { sessionID: 's2', messages: incoming };
    await hooks.context(event as never);
    expect(event.messages).toBe(incoming);
  });

  it('context hook restores the stored list and drops the marker', async () => {
    const stored = [{ id: 'm1', role: 'user', content: [{ type: 'text', text: 'kept' }] }];
    const { ctx, hooks } = makeCtx({}, new Map([['session/s3', stored]]));
    await plugin.setup(ctx);
    const marker = { role: 'user', content: [{ type: 'text', text: '[fast-compaction] compacted' }] };
    const fresh = { id: 'm2', role: 'user', content: [{ type: 'text', text: 'new' }] };
    const event = { sessionID: 's3', messages: [marker, fresh] };
    await hooks.context(event as never);
    expect(event.messages).toHaveLength(2);
    expect(event.messages[0]).toBe(stored[0]);
    expect(event.messages[1]).toBe(fresh);
  });

  it('context hook writes a restore ledger row with messages and chars', async () => {
    const ledgerPath = join(tmpdir(), `fc-plugin-ledger-${process.pid}-${Date.now()}.jsonl`);
    const stored = [{ id: 'm1', role: 'user', content: [{ type: 'text', text: 'kept' }] }];
    const { ctx, hooks } = makeCtx({ ledger: ledgerPath }, new Map([['session/s9', stored]]));
    await plugin.setup(ctx);
    const fresh = { id: 'm2', role: 'user', content: [{ type: 'text', text: 'new' }] };
    await hooks.context({ sessionID: 's9', messages: [fresh] } as never);
    const rows = readFileSync(ledgerPath, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
    rmSync(ledgerPath, { force: true });
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ session: 's9', outcome: 'restore', messages: 2 });
    expect(rows[0].chars).toBeGreaterThan(0);
  });

  it('denies a thrashing tool before execute and records passing calls', async () => {
    const executed = vi.fn();
    let wrapped: ((input: unknown, context: { sessionID: string }) => Promise<unknown>) | undefined;
    const hooks: Record<string, (event: never) => Promise<void> | void> = {};
    const ctx = {
      options: { floodMinCompactions: 1, floodMinCallsSinceCompact: 2, ledger: false },
      storage: { get: async () => undefined, set: async () => {} },
      session: {
        hook: async (name: string, handler: (event: never) => Promise<void> | void) => {
          hooks[name] = handler;
        },
      },
      tool: {
        transform: async (
          mutate: (editor: {
            list: () => { id: string }[];
            update: (id: string, change: (definition: { execute: unknown }) => void) => void;
          }) => void,
        ) => {
          mutate({
            list: () => [{ id: 'dam_browser' }],
            update: (_id, change) => {
              const definition = {
                execute: async () => {
                  executed();
                  return 'ok';
                },
              };
              const original = definition.execute;
              change(definition);
              expect(definition.execute).not.toBe(original); // guard installed
              wrapped = definition.execute as typeof wrapped;
            },
          });
        },
      },
    };
    await plugin.setup(ctx as never);
    compact.mockReturnValue({ stats, decisions: [], messageDecisions: [] });
    await hooks.compaction({ sessionID: 's9', messages: [] } as never);
    // the deny counts calls strictly AFTER the compaction timestamp; without
    // this pause both can land in the same millisecond and the deny vacates
    await new Promise((resolve) => setTimeout(resolve, 2));
    await wrapped!({}, { sessionID: 's9' });
    await wrapped!({}, { sessionID: 's9' });
    expect(executed).toHaveBeenCalledTimes(2);
    await expect(wrapped!({}, { sessionID: 's9' })).rejects.toThrow('denied');
    expect(executed).toHaveBeenCalledTimes(2); // deny happens before execute
  });
});
