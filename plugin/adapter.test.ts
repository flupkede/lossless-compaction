import { describe, expect, it } from 'vitest';

import {
  applyOcDecisions,
  contextChars,
  isMarkerSummary,
  restoreMessages,
  stripOldReasoning,
  toFcMessages,
  truncatedResultText,
  type OcMessage,
} from './adapter.js';
import type { CallDecision, MessageDecision, ToolCall } from '../src/types.js';

// Shapes captured live from an OpenCode 2.2.5 compaction hook (spike).
const userMsg: OcMessage = {
  id: 'msg_u1',
  role: 'user',
  content: [{ type: 'text', text: 'read the config' }],
};
// The canonical stored form of a pasted image (Asset.toJSON shape).
const mediaPart = {
  type: 'media',
  media: { source: { type: 'base64', data: 'iVBORw0KGgoAAAANS', mediaType: 'image/png' } },
  filename: 'pasted-image',
};
const assistantCall: OcMessage = {
  id: 'msg_a1',
  role: 'assistant',
  content: [
    { type: 'reasoning', text: 'call read' },
    { type: 'tool-call', id: 'call_1', name: 'read', input: { path: 'x.json' } },
  ],
};
const toolResult: OcMessage = {
  role: 'tool',
  content: [
    { type: 'tool-result', id: 'call_1', name: 'read', result: { type: 'text', value: 'file contents' } },
  ],
};
const assistantText: OcMessage = {
  id: 'msg_a2',
  role: 'assistant',
  content: [{ type: 'text', text: 'done' }],
};
const oc = [userMsg, assistantCall, toolResult, assistantText];
const calls: ToolCall[] = [
  { id: 't1', tool_use_id: 'call_1', tool: 'read', input: {}, callIndex: 1, resultIndex: 2, resultChars: 13, isError: false, pinned: false },
];

describe('contextChars', () => {
  it('counts text, reasoning, tool inputs and results', () => {
    const messages: OcMessage[] = [
      { role: 'user', content: [{ type: 'text', text: 'abcd' }] },
      {
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'x'.repeat(10) },
          { type: 'tool-call', id: 'c1', name: 'read', input: { a: 1 } },
        ],
      },
      { role: 'tool', content: [{ type: 'tool-result', id: 'c1', result: { type: 'text', value: 'ok' } }] },
    ];
    expect(contextChars(messages)).toBe(4 + 10 + '{"a":1}'.length + 2);
  });
});

describe('stripOldReasoning', () => {
  const assistant = (text: string): OcMessage => ({
    role: 'assistant',
    content: [
      { type: 'reasoning', text: 'think' },
      { type: 'text', text },
    ],
  });
  const user: OcMessage = { role: 'user', content: [{ type: 'text', text: 'q' }] };
  it('strips reasoning before the last user message only', () => {
    const messages = [user, assistant('a'), assistant('b'), user, assistant('c'), assistant('d')];
    const { messages: out, stripped } = stripOldReasoning(messages);
    expect(stripped).toBe(2);
    expect(out.map((m) => m.content?.map((p) => p.type))).toEqual([
      ['text'],
      ['text'],
      ['text'],
      ['text'],
      ['reasoning', 'text'],
      ['reasoning', 'text'],
    ]);
    expect(out[4]).toBe(messages[4]);
  });
  it('strips nothing without a user message', () => {
    expect(stripOldReasoning([assistant('a'), assistant('b')]).stripped).toBe(0);
  });
  it('keeps a reasoning-only message whole so positions never shift', () => {
    const only: OcMessage = { role: 'assistant', content: [{ type: 'reasoning', text: 'think' }] };
    const { messages: out, stripped } = stripOldReasoning([only, assistant('b'), user]);
    expect(out[0]).toBe(only);
    expect(out).toHaveLength(3);
    expect(stripped).toBe(1);
  });
});

describe('toFcMessages', () => {
  it('maps tool results from the tool-role message and calls from parts', () => {
    const fc = toFcMessages(oc);
    expect(fc).toHaveLength(4);
    expect(fc[0]).toMatchObject({ role: 'user', text: 'read the config', toolUses: [] });
    expect(fc[1].role).toBe('assistant');
    expect(fc[1].toolUses).toEqual([{ tool_use_id: 'call_1', tool: 'read', input: { path: 'x.json' } }]);
    expect(fc[2].toolResults).toEqual([{ tool_use_id: 'call_1', text: 'file contents' }]);
    expect(fc[3].text).toBe('done');
  });
});

describe('applyOcDecisions', () => {
  const decision = (action: CallDecision['action']): CallDecision[] => [
    { id: 't1', tool: 'read', keepCall: 1, keepResult: 1, action, reason: 'kept' },
  ];

  it('returns untouched messages as the same objects', () => {
    const kept = applyOcDecisions(oc, [decision('keep')[0]], calls, 300);
    expect(kept).toEqual(oc);
    expect(kept[0]).toBe(oc[0]);
    expect(kept[3]).toBe(oc[3]);
  });

  it('drop_call removes the call and its whole result message', () => {
    const kept = applyOcDecisions(oc, decision('drop_call'), calls, 300);
    expect(kept).toHaveLength(2);
    expect(kept[0]).toBe(oc[0]);
    expect(kept[1]).toBe(oc[3]);
  });

  it('drop_result keeps the call and truncates the result value', () => {
    const long: OcMessage = {
      role: 'tool',
      content: [{ ...toolResult.content![0], result: { type: 'text', value: 'x'.repeat(1000) } }],
    };
    const kept = applyOcDecisions([assistantCall, long], decision('drop_result'), calls, 100);
    const part = kept[1].content?.[0];
    expect(part?.type).toBe('tool-result');
    expect(String((part?.result as { value: string }).value)).toContain('fast-compaction truncated');
    expect(kept[0]).toBe(assistantCall);
  });

  it('auto-truncates a kept above-cap result inside a touched message (sibling drop_result)', () => {
    const two: OcMessage = {
      role: 'tool',
      content: [
        { type: 'tool-result', id: 'call_1', name: 'read', result: { type: 'text', value: 'y'.repeat(400) } },
        { type: 'tool-result', id: 'call_2', name: 'grep', result: { type: 'text', value: 'x'.repeat(1000) } },
      ],
    };
    const calls2: ToolCall[] = [
      ...calls,
      { id: 't2', tool_use_id: 'call_2', tool: 'grep', input: {}, callIndex: 1, resultIndex: 2, resultChars: 1000, isError: false, pinned: false },
    ];
    const decisions: CallDecision[] = [
      { id: 't1', tool: 'read', keepCall: 1, keepResult: 1, action: 'drop_result', reason: 'result_dropped' },
      { id: 't2', tool: 'grep', keepCall: 1, keepResult: 1, action: 'keep', reason: 'kept' },
    ];
    const counters = { autoTruncated: 0 };
    const kept = applyOcDecisions([assistantCall, two], decisions, calls2, 100, [], undefined, 500, counters);
    // part 1 is truncated by the drop_result decision (not counted); part 2 is
    // kept by the judge but above the cap — only the cap path counts it
    expect(String((kept[1].content?.[0].result as { value: string }).value)).toContain('fast-compaction truncated');
    expect(String((kept[1].content?.[1].result as { value: string }).value)).toContain('fast-compaction truncated');
    expect(counters.autoTruncated).toBe(1);
  });

  it('messageDecisions drop only the targeted assistant prose message', () => {
    const drops: MessageDecision[] = [{ i: 3, role: 'assistant', chars: 4, keep: false, reason: 'dropped' }];
    const kept = applyOcDecisions(oc, [], calls, 300, drops);
    expect(kept.map((m) => m.id ?? m.role)).toEqual(['msg_u1', 'msg_a1', 'tool']);
  });

  it('auto-truncates kept results above the cap regardless of the decision', () => {
    const long: OcMessage = {
      role: 'tool',
      content: [{ ...toolResult.content![0], result: { type: 'text', value: 'x'.repeat(1000) } }],
    };
    const counters = { autoTruncated: 0 };
    const kept = applyOcDecisions([assistantCall, long], decision('keep'), calls, 100, [], undefined, 500, counters);
    const value = String((kept[1].content?.[0].result as { value: string }).value);
    expect(value).toContain('fast-compaction truncated');
    expect(value.length).toBeLessThan(300);
    expect(counters.autoTruncated).toBe(1);
  });

  it('auto-truncates untouched messages too and leaves small results verbatim', () => {
    const counters = { autoTruncated: 0 };
    const kept = applyOcDecisions(oc, [], calls, 100, [], undefined, 500, counters);
    expect(kept[2]).toBe(oc[2]);
    expect(counters.autoTruncated).toBe(0);
    const long: OcMessage = {
      role: 'tool',
      content: [{ ...toolResult.content![0], result: { type: 'text', value: 'x'.repeat(1000) } }],
    };
    const keptLong = applyOcDecisions([long], [], calls, 100, [], undefined, 500, counters);
    expect(String((keptLong[0].content?.[0].result as { value: string }).value)).toContain(
      'fast-compaction truncated',
    );
    expect(counters.autoTruncated).toBe(1);
  });

  it('a prose-dropped assistant keeps its kept calls but loses text', () => {
    const drops: MessageDecision[] = [{ i: 1, role: 'assistant', chars: 0, keep: false, reason: 'dropped' }];
    const kept = applyOcDecisions(oc, [decision('keep')[0]], calls, 300, drops);
    expect(kept[1].content?.map((part) => part.type)).toEqual(['tool-call']);
  });
});

describe('restoreMessages', () => {
  it('prepends stored, drops marker summaries and id duplicates', () => {
    const marker: OcMessage = { role: 'user', content: [{ type: 'text', text: '[fast-compaction] compacted' }] };
    const incoming = [marker, userMsg, { ...assistantText }];
    const restored = restoreMessages([toolResult], incoming);
    expect(restored).toHaveLength(3);
    expect(restored[0]).toBe(toolResult);
    expect(restored).not.toContain(marker);
  });

  it('flags marker summaries', () => {
    expect(isMarkerSummary({ role: 'user', content: [{ type: 'text', text: '[fast-compaction] x' }] })).toBe(true);
    expect(isMarkerSummary(userMsg)).toBe(false);
  });

  it('revives stored media parts from the matching live message', () => {
    const liveMediaPart = { type: 'media', media: { asset: true }, filename: 'pasted-image' };
    const stored: OcMessage[] = [
      { id: 'msg_img', role: 'user', content: [{ type: 'text', text: 'look' }, { ...mediaPart }] },
    ];
    const live: OcMessage = { id: 'msg_img', role: 'user', content: [{ type: 'text', text: 'look' }, liveMediaPart] };
    const restored = restoreMessages(stored, [live, userMsg]);
    const part = (restored[0]!.content as Array<{ type: string }>)[1]!;
    expect(part).toBe(liveMediaPart);
  });

  it('degrades stored media without a live counterpart to a text note', () => {
    const stored: OcMessage[] = [{ id: 'msg_img2', role: 'user', content: [{ ...mediaPart }] }];
    const restored = restoreMessages(stored, []);
    const part = (restored[0]!.content as Array<{ type: string; text?: string }>)[0]!;
    expect(part.type).toBe('text');
    expect(part.text).toBe('[attachment omitted: pasted-image]');
  });

  it('passes tail messages through by reference untouched', () => {
    const restored = restoreMessages([], [userMsg]);
    expect(restored).toHaveLength(1);
    expect(restored[0]).toBe(userMsg);
  });

  it('falls back to the text note when live has fewer media parts', () => {
    const liveMediaPart = { type: 'media', media: { asset: true }, filename: 'a.png' };
    const stored: OcMessage[] = [
      { id: 'msg_img3', role: 'user', content: [{ ...mediaPart }, { ...mediaPart, filename: 'b.png' }] },
    ];
    const live: OcMessage = { id: 'msg_img3', role: 'user', content: [liveMediaPart] };
    const restored = restoreMessages(stored, [live]);
    const parts = restored[0]!.content as Array<{ type: string; text?: string }>;
    expect(parts[0]).toBe(liveMediaPart);
    expect(parts[1]!.type).toBe('text');
    expect(parts[1]!.text).toBe('[attachment omitted: b.png]');
  });

  it('converges: text notes survive a second restore unchanged', () => {
    const stored: OcMessage[] = [
      { id: 'msg_img2', role: 'user', content: [{ type: 'text', text: '[attachment omitted: pasted-image]' }] },
    ];
    const once = restoreMessages(stored, []);
    expect(restoreMessages(once, [])).toEqual(once);
  });
});

describe('truncatedResultText', () => {
  it('short results pass through unchanged', () => {
    expect(truncatedResultText('short', false, 100)).toBe('short');
  });
  it('long results get head plus note', () => {
    const out = truncatedResultText('y'.repeat(500), false, 100);
    expect(out.startsWith('y'.repeat(100))).toBe(true);
    expect(out).toContain('400 chars');
  });
});
