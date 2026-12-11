import { truncatedResultText } from '../src/compact.js';
import type { CallDecision, Message, MessageDecision, ToolCall } from '../src/types.js';

/**
 * OpenCode model-request shapes (verified against a live v2.2.5 session):
 * assistant `{type:'tool-call', id, name, input}`, results in a following
 * `{role:'tool'}` message as `{type:'tool-result', id, name, result:{type:'text', value}}`.
 */
export interface OcPart {
  type: string;
  id?: string;
  name?: string;
  text?: string;
  input?: unknown;
  result?: { type?: string; value?: unknown } & Record<string, unknown>;
  [key: string]: unknown;
}

export interface OcMessage {
  id?: string;
  role: string;
  content?: OcPart[];
  [key: string]: unknown;
}

export const SUMMARY_PREFIX = '[fast-compaction]';

function partsOf(message: OcMessage): OcPart[] {
  return Array.isArray(message.content) ? message.content : [];
}

function textOf(parts: readonly OcPart[]): string {
  return parts
    .filter((part) => part.type === 'text')
    .map((part) => part.text ?? '')
    .join('\n\n');
}

function resultValue(part: OcPart): string {
  const value = part.result?.value;
  if (typeof value === 'string') return value;
  return value === undefined ? '' : JSON.stringify(value);
}

/** Media parts in the hook's incoming messages are real core Asset instances,
 * and core's request pipeline reads part.media.mediaType and part.media.source
 * on the RAW hook output (unsupportedParts/boundImages) before Message.make
 * rebuilds media — so only those instances survive it. The plugin cannot
 * construct Assets (@opencode/ai is host-provided to plugins only as effect and
 * @opencode/plugin), so stored media is revived from the matching live message
 * when one exists, and degrades to a text note otherwise. That note is the same
 * media fate a native compaction checkpoint gives: none (text only). */
function reviveMedia(message: OcMessage, live?: OcMessage): OcMessage {
  const parts = partsOf(message);
  if (!parts.some((part) => part.type === 'media')) return message;
  const liveMedia = live ? partsOf(live).filter((part) => part.type === 'media') : [];
  let next = 0;
  const content = parts.map((part) => {
    if (part.type !== 'media') return part;
    const replacement = liveMedia[next++];
    if (replacement) return replacement;
    const name = typeof part.filename === 'string' ? part.filename : 'image';
    return { type: 'text', text: `[attachment omitted: ${name}]` };
  });
  return { ...message, content };
}

/** Index-aligned: oc[i] is judged as fc[i]; `role:'tool'` maps to a user result holder. */
export function toFcMessages(messages: readonly OcMessage[]): Message[] {
  return messages.map((message) => {
    const parts = partsOf(message);
    const fc: Message = {
      role: message.role === 'assistant' ? 'assistant' : 'user',
      text: textOf(parts),
      toolUses: parts
        .filter((part) => part.type === 'tool-call')
        .map((part) => ({
          tool_use_id: part.id ?? '',
          tool: part.name ?? '',
          input: (part.input ?? {}) as Record<string, unknown>,
        })),
    };
    const results = parts.filter((part) => part.type === 'tool-result');
    if (results.length > 0) {
      fc.toolResults = results.map((part) => ({ tool_use_id: part.id ?? '', text: resultValue(part) }));
    }
    return fc;
  });
}

export { truncatedResultText };

/** Chars the model receives from a message list, reasoning included — the
 * judge's view (toFcMessages) omits reasoning, which is often most of a
 * reasoning model's transcript. */
export function contextChars(messages: readonly OcMessage[]): number {
  let total = 0;
  for (const message of messages) {
    for (const part of partsOf(message)) {
      if (part.type === 'text' || part.type === 'reasoning') total += (part.text ?? '').length;
      else if (part.type === 'tool-call') total += JSON.stringify(part.input ?? {}).length;
      else if (part.type === 'tool-result') total += resultValue(part).length;
    }
  }
  return total;
}

/** Removes reasoning parts before the current turn (the last user message):
 * providers may require the in-flight tool loop's reasoning, older turns are
 * spent. A message that would end up empty stays whole so positions (ages,
 * probs) never shift. */
export function stripOldReasoning(messages: readonly OcMessage[]): { messages: OcMessage[]; stripped: number } {
  let stripped = 0;
  let cutoff = messages.length - 1;
  while (cutoff > 0 && messages[cutoff]!.role !== 'user') cutoff -= 1;
  const out = messages.map((message, index) => {
    if (index >= cutoff) return message;
    const parts = partsOf(message);
    const rest = parts.filter((part) => part.type !== 'reasoning');
    if (rest.length === parts.length || rest.length === 0) return message;
    stripped += parts.length - rest.length;
    return { ...message, content: rest };
  });
  return { messages: out, stripped };
}

/**
 * Rebuilds the OpenCode message list from judge decisions. Untouched messages
 * come back as the same objects; a dropped call takes its result with it; a
 * dropped result keeps a bounded head and note; a prose-dropped assistant
 * keeps its kept calls and loses text and reasoning.
 */
export function applyOcDecisions(
  messages: readonly OcMessage[],
  decisions: readonly CallDecision[],
  calls: readonly ToolCall[],
  headChars: number,
  messageDecisions: readonly MessageDecision[] = [],
  /** When given, receives the source index in `messages` for every kept
   * message, in kept order — exact positional mapping for callers that track
   * per-message state (ages); cloning inside this function breaks identity. */
  keptSourceIndices?: number[],
  /** Kept tool results above this many chars are truncated to the drop_result
   * head+note shape regardless of the judge's decision: the judge never issues
   * drop_result (0 of ~4.7k live decisions), so a kept log-dump stays verbatim
   * forever and the transcript inflates faster than any cut. 0 disables. */
  autoTruncateChars = 0,
  /** When given, receives the number of results auto-truncated by the cap. */
  counters?: { autoTruncated: number },
): OcMessage[] {
  const byId = new Map(calls.map((call) => [call.id, call]));
  const actions = new Map<string, CallDecision['action']>();
  for (const decision of decisions) {
    const call = byId.get(decision.id);
    if (call && decision.action !== 'keep') actions.set(call.tool_use_id, decision.action);
  }
  const proseDropped = new Set(messageDecisions.filter((decision) => !decision.keep).map((decision) => decision.i));
  const truncate = (part: OcPart): OcPart | undefined => {
    if (autoTruncateChars <= 0 || part.type !== 'tool-result') return undefined;
    const value = part.result?.value;
    if (typeof value !== 'string' || value.length <= autoTruncateChars) return undefined;
    counters && (counters.autoTruncated += 1);
    return {
      ...part,
      result: { ...part.result, type: 'text', value: truncatedResultText(value, false, headChars) },
    };
  };
  const kept: OcMessage[] = [];
  for (const [index, message] of messages.entries()) {
    const parts = partsOf(message);
    const proseDroppedHere = proseDropped.has(index);
    const touched =
      proseDroppedHere ||
      parts.some(
        (part) => (part.type === 'tool-call' || part.type === 'tool-result') && part.id && actions.has(part.id),
      );
    if (!touched) {
      if (autoTruncateChars > 0 && parts.some((part) => part.type === 'tool-result')) {
        let changed = false;
        const capped = parts.map((part) => {
          const truncated = truncate(part);
          if (!truncated) return part;
          changed = true;
          return truncated;
        });
        if (changed) {
          kept.push({ ...message, content: capped });
          keptSourceIndices?.push(index);
          continue;
        }
      }
      kept.push(message);
      keptSourceIndices?.push(index);
      continue;
    }
    if (proseDroppedHere) {
      const callsLeft = parts.filter(
        (part) => part.type === 'tool-call' && (!part.id || actions.get(part.id) !== 'drop_call'),
      );
      if (callsLeft.length === 0) continue;
      kept.push({ ...message, content: callsLeft });
      keptSourceIndices?.push(index);
      continue;
    }
    let changed = false;
    const content: OcPart[] = [];
    for (const part of parts) {
      const action = part.id ? actions.get(part.id) : undefined;
      if ((part.type === 'tool-call' || part.type === 'tool-result') && action === 'drop_call') {
        changed = true;
        continue;
      }
      if (part.type === 'tool-result' && action === 'drop_result') {
        changed = true;
        const value = resultValue(part);
        content.push({
          ...part,
          result: { ...part.result, type: 'text', value: truncatedResultText(value, false, headChars) },
        });
        continue;
      }
      const capped = truncate(part);
      if (capped) {
        changed = true;
        content.push(capped);
        continue;
      }
      content.push(part);
    }
    // fc semantics: a message whose text and calls are gone is gone; a
    // reasoning-only remainder belongs to the dropped call, not the transcript
    const meaningful = content.some((part) => part.type === 'text' || part.type === 'tool-call');
    if (message.role === 'assistant' && !meaningful) continue;
    if (content.length === 0) continue;
    kept.push(changed ? { ...message, content } : message);
    keptSourceIndices?.push(index);
  }
  return kept;
}

export function markerSummary(stats: {
  messagesBefore: number;
  messagesAfter: number;
  callsDropped: number;
  charsBefore: number;
  charsAfter: number;
  ms: number;
}): string {
  // ~4 chars/token: an estimate, but the only size unit the plugin has
  const k = (chars: number) => `${Math.round(chars / 4 / 1000)}K`;
  const context =
    stats.charsBefore > 0
      ? `; context ~${k(stats.charsBefore)} → ~${k(stats.charsAfter)}` +
        ` (-${Math.round((1 - stats.charsAfter / stats.charsBefore) * 100)}%)`
      : '';
  const totalSecs = Math.round(stats.ms / 1000);
  const processed = `${Math.floor(totalSecs / 60)}:${String(totalSecs % 60).padStart(2, '0')}`;
  return (
    `${SUMMARY_PREFIX} ${stats.messagesAfter} of ${stats.messagesBefore} messages kept verbatim` +
    `; ${stats.callsDropped} calls dropped${context}; processed in ${processed}.`
  );
}

export function isMarkerSummary(message: OcMessage): boolean {
  return message.role === 'user' && textOf(partsOf(message)).startsWith(SUMMARY_PREFIX);
}

/** Stored compaction state: the kept verbatim list plus, per message, how many
 * compaction passes it has survived (structural decay bookkeeping), how many
 * compactions produced this list (`pass`; 0 = first), and per message the
 * judge's keep confidence for its kept call material (undefined for prose —
 * prose has no probability and is never structurally expired). Legacy entries
 * are bare message arrays and load with age 0, pass 0, no probs. */
export interface StoredList {
  messages: OcMessage[];
  ages: number[];
  pass: number;
  probs?: (number | undefined)[];
}

export function loadStoredList(raw: unknown): StoredList | undefined {
  if (Array.isArray(raw)) return { messages: raw, ages: raw.map(() => 0), pass: 0 };
  if (raw && typeof raw === 'object' && Array.isArray((raw as StoredList).messages)) {
    const list = raw as StoredList;
    const ages = Array.isArray(list.ages) ? list.ages : [];
    const probs = Array.isArray(list.probs) ? list.probs : [];
    return {
      messages: list.messages,
      ages: list.messages.map((_, i) => (typeof ages[i] === 'number' ? ages[i] : 0)),
      pass: typeof list.pass === 'number' ? list.pass : 0,
      probs: list.messages.map((_, i) =>
        typeof probs[i] === 'number' ? (probs[i] as number) : undefined,
      ),
    };
  }
  return undefined;
}

/** Stored verbatim list + everything new; markers and id duplicates dropped;
 * stored media parts revived from the matching live message (real Asset
 * instances — see reviveMedia); tail messages pass through by reference. */
export function restoreMessages(
  stored: readonly OcMessage[],
  incoming: readonly OcMessage[],
): OcMessage[] {
  const ids = new Set(stored.map((message) => message.id).filter(Boolean) as string[]);
  const liveById = new Map(
    incoming.filter((message) => typeof message.id === 'string').map((message) => [message.id as string, message]),
  );
  const tail = incoming.filter(
    (message) => !isMarkerSummary(message) && !(message.id && ids.has(message.id)),
  );
  const body = stored.map((message) =>
    reviveMedia(message, typeof message.id === 'string' ? liveById.get(message.id) : undefined),
  );
  return [...body, ...tail];
}
