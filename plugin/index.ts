import { appendFileSync, mkdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { Plugin } from '@opencode/plugin';
import {
  JevClient,
  buildJevRequest,
  collectToolCalls,
  compact,
  parseJevResponse,
  reductionRatio,
  resolveOptions,
} from 'fast-compaction';
import type { CompactOptions, JevAsker, JevQuestions, JevResponse, JevState } from 'fast-compaction';
import {
  applyOcDecisions,
  contextChars,
  loadStoredList,
  markerSummary,
  restoreMessages,
  stripOldReasoning,
  toFcMessages,
  type OcMessage,
} from './adapter.js';
import { appendTrainingRecord } from './training.js';
import {
  FLOOD_DEFAULTS,
  freshLoop,
  recordCall,
  recordCompaction,
  shouldDeny,
  type FloodOptions,
  type LoopState,
} from './guards.js';

const DEFAULTS = {
  ollamaModel: 'clef-flash',
  ollamaTimeoutMs: 600_000,
  ollamaUrl: 'http://localhost:11434/v1/systemone',
  minReductionRatio: 0.25,
  exhaustionRatio: 0.02,
} as const;

interface PluginOptions extends CompactOptions {
  asker?: 'cloud' | 'ollama';
  apiKey?: string;
  model?: string;
  ollamaModel?: string;
  ollamaTimeoutMs?: number;
  ollamaUrl?: string;
  minReductionRatio?: number;
  /** Repeat-pass reduction under this ratio means the transcript is at its
   * irreducible floor; the stored list is dropped and the native summary
   * stands, so the context hook stops re-inflating the context above the
   * host's compaction trigger. 0 disables. */
  exhaustionRatio?: number;
  /** Structural decay: a stored message that has survived more than this many
   * repeat passes is dropped from the stored list before judging, so old
   * sections fall away even though the judge re-keeps what it kept. Expiry
   * only reaches messages whose kept call material the judge held with a
   * probability below `decayKeepProbFloor` — confidently kept calls and
   * prose (no probability) never expire structurally. The first
   * `preserveStartMessages` stored messages (the task frame) are exempt. 0
   * disables; ships off until a live e2e proves it harmless. */
  decayPasses?: number;
  /** Keep-confidence floor for structural decay: a stored message can only
   * expire past `decayPasses` when the judge kept its call material with a
   * probability below this. Default 0.7. */
  decayKeepProbFloor?: number;
  /** Strip reasoning parts from kept messages before the current turn; the
   * judge never sees reasoning, so it otherwise survives every pass. */
  dropOldReasoning?: boolean;
  floodWindowMs?: number;
  floodMinCompactions?: number;
  floodMinCallsSinceCompact?: number;
  toolCallLimit?: number;
  toolCallWindowMs?: number;
  /** JSONL compaction ledger; default ~/.fast-compaction/opencode-ledger.jsonl, false disables. */
  ledger?: string | false;
  /** Wrapped TrainingRecord output for the teacher round; default
   * ~/.fast-compaction/training/opencode-records.jsonl, false disables.
   * Repeat passes (pass >= 1) are the staleness examples: the judge re-keeps
   * what it kept, so these records carry the situations it must learn to drop. */
  trainingLogPath?: string | false;
}

function makeAsker(options: PluginOptions): JevAsker {
  if (options.asker === 'cloud') {
    // JevClient reads TYPESAFE_API_KEY itself; an explicit apiKey wins.
    return new JevClient({ apiKey: options.apiKey, model: options.model });
  }
  const apiKey = options.apiKey ?? 'ollama';
  const model = options.ollamaModel ?? DEFAULTS.ollamaModel;
  const baseUrl = options.ollamaUrl ?? DEFAULTS.ollamaUrl;
  const timeoutMs = options.ollamaTimeoutMs ?? DEFAULTS.ollamaTimeoutMs;
  return {
    async ask(state: JevState, questions: JevQuestions): Promise<JevResponse> {
      const built = buildJevRequest({ apiKey, model, baseUrl }, state, questions);
      const response = await fetch(built.url, {
        method: built.method,
        headers: built.headers,
        body: built.body,
        signal: AbortSignal.timeout(timeoutMs),
      });
      return parseJevResponse(response.status, response.ok, await response.text());
    },
  };
}

export default Plugin.define({
  id: 'fast-compaction',
  async setup(ctx) {
    const {
      asker,
      model,
      ollamaModel,
      ollamaTimeoutMs,
      ollamaUrl,
      minReductionRatio,
      exhaustionRatio,
      decayPasses,
      decayKeepProbFloor,
      dropOldReasoning,
      apiKey,
      floodWindowMs,
      floodMinCompactions,
      floodMinCallsSinceCompact,
      toolCallLimit,
      toolCallWindowMs,
      ledger,
      trainingLogPath,
      ...rest
    } = (ctx.options ?? {}) as PluginOptions;
    const ledgerPath =
      ledger === false
        ? undefined
        : typeof ledger === 'string' && ledger
          ? ledger
          : join(homedir(), '.fast-compaction', 'opencode-ledger.jsonl');
    const trainingPath =
      trainingLogPath === false
        ? undefined
        : typeof trainingLogPath === 'string' && trainingLogPath
          ? trainingLogPath
          : join(homedir(), '.fast-compaction', 'training', 'opencode-records.jsonl');
    // logging must never break compaction
    const ledger_ = (entry: Record<string, unknown>) => {
      if (!ledgerPath) return;
      try {
        mkdirSync(dirname(ledgerPath), { recursive: true });
        appendFileSync(ledgerPath, `${JSON.stringify(entry)}\n`);
      } catch {}
    };
    const judge = makeAsker({ ...rest, asker, model, ollamaModel, ollamaTimeoutMs, ollamaUrl, apiKey });
    // bounded judge time per compaction: an unbounded first pass of a huge
    // transcript pinned the GPU for many minutes; unanswered candidates stay
    // (conservative) and the next compaction judges the remainder
    const compactOptions: CompactOptions = {
      ...rest,
      timeBudgetMs: rest.timeBudgetMs ?? 45_000,
      tolerateRequestFailures: rest.tolerateRequestFailures ?? true,
    };
    const floor = minReductionRatio ?? DEFAULTS.minReductionRatio;
    const exhaustion = exhaustionRatio ?? DEFAULTS.exhaustionRatio;
    const decay = decayPasses ?? 0;
    const probFloor =
      typeof decayKeepProbFloor === 'number' && decayKeepProbFloor > 0 ? decayKeepProbFloor : 0.7;
    const storeKey = (sessionID: string) => `session/${sessionID}`;
    const num = (value: unknown, fallback: number) =>
      typeof value === 'number' && Number.isFinite(value) ? value : fallback;
    const flood: FloodOptions = {
      floodWindowMs: num(floodWindowMs, FLOOD_DEFAULTS.floodWindowMs),
      // clamped to >=1 like the hook: 0 would make the thrash condition
      // vacuously true and degrade the guard to a raw call limiter
      floodMinCompactions: Math.max(1, num(floodMinCompactions, FLOOD_DEFAULTS.floodMinCompactions)),
      floodMinCallsSinceCompact: Math.max(
        1,
        num(floodMinCallsSinceCompact, FLOOD_DEFAULTS.floodMinCallsSinceCompact),
      ),
      toolCallLimit: num(toolCallLimit, FLOOD_DEFAULTS.toolCallLimit),
      toolCallWindowMs: num(toolCallWindowMs, FLOOD_DEFAULTS.toolCallWindowMs),
    };
    const loops = new Map<string, LoopState>();
    const loopOf = (sessionID: string) => {
      const loop = loops.get(sessionID) ?? freshLoop();
      loops.set(sessionID, loop);
      return loop;
    };

    // Effect-based flood guard: deny a tool only when its loop is thrashing.
    await ctx.tool.transform((editor) => {
      for (const tool of editor.list()) {
        editor.update(tool.id, (definition) => {
          const execute = definition.execute;
          if (!execute) return;
          definition.execute = async (input, context) => {
            const loop = loopOf(context.sessionID);
            const deny = shouldDeny(loop, tool.id, flood);
            if (deny) throw new Error(deny);
            recordCall(loop, tool.id);
            return execute(input, context);
          };
        });
      }
    });

    await ctx.session.hook('compaction', async (event) => {
      const loop = loopOf(event.sessionID);
      recordCompaction(loop);
      try {
        const storedList = loadStoredList(await ctx.storage.get(storeKey(event.sessionID)));
        const hadStored = storedList !== undefined;
        const resolved = resolveOptions(compactOptions);
        // Structural decay: age every stored message by one pass, then drop the
        // ones older than decayPasses — but only those the judge held
        // reluctantly (kept call probability below the floor). Confidently
        // kept calls and prose (no probability) never expire structurally:
        // if the message is needed for the context, it stays. The task frame
        // (first preserveStartMessages stored messages) is exempt regardless.
        const ages = (storedList?.ages ?? []).map((age) => age + 1);
        const probs = storedList?.probs ?? [];
        let expired = 0;
        const keptWithAge = storedList
          ? storedList.messages
              .map((message, i) => ({ message, age: ages[i], prob: probs[i] }))
              .filter(
                (_, i) =>
                  decay <= 0 ||
                  i < resolved.preserveStartMessages ||
                  ages[i] <= decay ||
                  (probs[i] ?? 1) >= probFloor,
              )
          : undefined;
        const stored = keptWithAge?.map((entry) => entry.message);
        const storedAges = keptWithAge?.map((entry) => entry.age) ?? [];
        const storedProbs = keptWithAge?.map((entry) => entry.prob);
        if (storedList) expired = storedList.messages.length - (stored?.length ?? 0);
        const pass = (storedList?.pass ?? -1) + 1;
        const previouslyKept = stored?.length ?? 0;
        const incoming = (
          stored ? restoreMessages(stored, event.messages as OcMessage[]) : event.messages
        ) as OcMessage[];
        const fc = toFcMessages(incoming);
        const result = await compact(fc, judge, {
          ...compactOptions,
          // staleness signal aligned to `incoming`: stored messages carry their
          // pass age, tail messages are fresh; first passes send nothing so
          // their questions stay byte-identical to the trained format
          ...(stored
            ? {
                keptAges: [
                  ...storedAges,
                  ...new Array<undefined>(incoming.length - (stored?.length ?? 0)),
                ],
              }
            : {}),
          ...(trainingPath
            ? {
                // repeat passes (pass >= 1) are the staleness examples: wrapped
                // with pass/previouslyKept so the teacher round can target them
                trainingLog: (record) =>
                  appendTrainingRecord(trainingPath, { session: event.sessionID, pass, previouslyKept }, record),
              }
            : {}),
        });
        const calls = collectToolCalls(
          fc,
          resolved.preserveRecentMessages,
          resolved.strip,
          resolved.preserveStartMessages,
        );
        const keptSource: number[] = [];
        const counters = { autoTruncated: 0 };
        const decided = applyOcDecisions(
          incoming,
          result.decisions,
          calls,
          resolved.truncateHeadChars,
          result.messageDecisions,
          keptSource,
          resolved.autoTruncateResultChars,
          counters,
        );
        const { messages: kept, stripped: reasoningStripped } = dropOldReasoning
          ? stripOldReasoning(decided)
          : { messages: decided, stripped: 0 };
        const charsBefore = contextChars(incoming);
        const charsAfter = contextChars(kept);
        // the judge's stats are reasoning-blind: a pass that mostly strips
        // reasoning must not read as exhausted or below the floor
        const ratio = Math.max(reductionRatio(result), charsBefore > 0 ? 1 - charsAfter / charsBefore : 0);
        // The floor guards only the first pass: with no stored list the native
        // summary is real and may beat a near-nothing reduction. Once storage
        // exists the summary is overridden by the context hook's restore, so
        // rejecting progress would pin the context at the old size forever.
        if (!hadStored && ratio < floor) {
          // tolerateRequestFailures turns a dead judge into ratio 0 here: log
          // the stats so requests:0 (judge down) is separable from few candidates
          ledger_({
            ts: new Date().toISOString(),
            session: event.sessionID,
            outcome: 'fallback-low',
            ratio,
            ms: result.stats.ms,
            requests: result.stats.requests,
            kept: result.stats.messagesAfter,
            before: result.stats.messagesBefore,
            partial: result.stats.partial ?? false,
          });
          return; // below the floor: keep the native summary
        }
        // Treadmill escape: a repeat pass this far under the floor removed the
        // little the judge will ever remove, but the context hook keeps
        // re-inflating the context above the host's trigger, so the host
        // re-fires every turn. Surrender the verbatim strategy for the
        // session: drop the stored list (the restore stops, the context
        // genuinely shrinks) and let the native summary stand. Partial passes
        // still owe candidates to the next pass and never count as exhausted.
        if (hadStored && exhaustion > 0 && ratio < exhaustion && !(result.stats.partial ?? false)) {
          ledger_({
            ts: new Date().toISOString(),
            session: event.sessionID,
            outcome: 'fallback-exhausted',
            ratio,
            ms: result.stats.ms,
            requests: result.stats.requests,
            kept: result.stats.messagesAfter,
            before: result.stats.messagesBefore,
            partial: result.stats.partial ?? false,
          });
          await ctx.storage.remove(storeKey(event.sessionID));
          return;
        }
        // exact positional age carry-over: keptSource holds each kept
        // message's index in `incoming`, and the stored body occupies the
        // first stored.length positions — cloning inside applyOcDecisions
        // (touched or media-bearing messages) cannot silently reset an age
        const keptAges = keptSource.map((index) =>
          index < storedAges.length ? storedAges[index] : 0,
        );
        // per-message keep confidence for the next pass's decay decision:
        // the highest probability among the call material this message kept
        // this pass; pinned/prose messages carry their previous confidence
        const probByMessage = new Map<number, number>();
        const callById = new Map(calls.map((call) => [call.id, call]));
        for (const decision of result.decisions) {
          if (decision.action === 'drop_call') continue;
          const call = callById.get(decision.id);
          if (!call) continue;
          const prob = Math.max(
            decision.keepCall,
            decision.action === 'keep' ? decision.keepResult : 0,
          );
          for (const index of [call.callIndex, call.resultIndex]) {
            probByMessage.set(index, Math.max(probByMessage.get(index) ?? 0, prob));
          }
        }
        const keptProbs = keptSource.map(
          (index) =>
            probByMessage.get(index) ??
            (index < (storedProbs?.length ?? 0) ? storedProbs?.[index] : undefined),
        );
        await ctx.storage.set(storeKey(event.sessionID), {
          messages: kept,
          ages: keptAges,
          probs: keptProbs,
          pass,
        } as unknown as Parameters<typeof ctx.storage.set>[1]);
        event.result = {
          summary: markerSummary({
            ...result.stats,
            charsBefore,
            charsAfter,
          }),
        };
        ledger_({
          ts: new Date().toISOString(),
          session: event.sessionID,
          outcome: 'compacted',
          ratio,
          ms: result.stats.ms,
          requests: result.stats.requests,
          kept: result.stats.messagesAfter,
          before: result.stats.messagesBefore,
          partial: result.stats.partial ?? false,
          pass,
          // drop_result is real (head/tail fragment) but observed 0 in ~4.7k
          // decisions; surface it only when a judge ever actually issues it
          ...(result.stats.resultsDropped ? { resultsDropped: result.stats.resultsDropped } : {}),
          ...(counters.autoTruncated ? { autoTruncated: counters.autoTruncated } : {}),
          ...(expired > 0 ? { expired } : {}),
          ...(reasoningStripped > 0 ? { reasoningStripped } : {}),
        });
      } catch (error) {
        ledger_({
          ts: new Date().toISOString(),
          session: event.sessionID,
          outcome: 'fallback-error',
          error: String(error).slice(0, 200),
        });
        // judge failure or malformed answers: fall back to the native summary
      }
    });

    await ctx.session.hook('context', async (event) => {
      try {
        const list = loadStoredList(await ctx.storage.get(storeKey(event.sessionID)));
        if (!list) return;
        event.messages = restoreMessages(list.messages, event.messages as OcMessage[]) as typeof event.messages;
        // the host's token counter is invisible to us (opencode persists
        // nothing per call); this row is the only window on what the model
        // actually receives after the restore. chars is contextChars — the
        // same metric as the compaction row's charsBefore/charsAfter (the
        // former JSON.stringify proxy allocated the whole transcript on
        // every context event and was not comparable to those)
        ledger_({
          ts: new Date().toISOString(),
          session: event.sessionID,
          outcome: 'restore',
          messages: event.messages.length,
          chars: contextChars(event.messages as OcMessage[]),
        });
      } catch {
        // storage failure must never break the model call
      }
    });
  },
});
