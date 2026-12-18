// Agents for the experiments that call real models: each agent is the system's StemAgent behind its own gateway on a
// local port, with a provider-neutral LLM client. Every model call is logged with the pipeline phase it belongs to
// (recognised from the fixed system prompts in the source), its tokens, latency and list cost.
import fs from "node:fs";
import path from "node:path";
import { buildAgent, startGateway, appendJsonl } from "./lib.mjs";

export const VENDORS = {
  claude: { perception: "global.anthropic.claude-haiku-5-5", main: "global.anthropic.claude-sonnet-5-5", label: "Claude (Haiku 5.5 / Sonnet 5.5)" },
  gpt: { perception: "global.openai.gpt-6.1-terra", main: "global.openai.gpt-6.1-sol", label: "GPT-6.1 (Terra / Sol)" },
  kimi: { perception: "moonshotai.kimi-k2.5", main: "moonshotai.kimi-k2.5", label: "Kimi K2.5" },
  haiku: { perception: "global.anthropic.claude-haiku-5-5", main: "global.anthropic.claude-haiku-5-5", label: "Claude Haiku 5.5 (all phases)" },
};

// The system prompt of the call that produces the reply text (packages/agent-core/src/execution/execution-engine.ts).
export const ANSWER_SYSTEM = "You are a helpful assistant. Provide a clear, accurate, and well-structured answer to the user's question.";

export function loadPrices(file) {
  const raw = JSON.parse(fs.readFileSync(file, "utf8"));
  const table = {};
  for (const [k, v] of Object.entries(raw)) if (!k.startsWith("_")) table[k] = { input: v.input, output: v.output };
  return table;
}

/** Which pipeline phase issued a call, judged by its system prompt. */
export function phaseOf(messages) {
  const sys = messages.filter((m) => m.role === "system").map((m) => m.content).join("\n");
  if (sys.includes("You are a perception engine")) return "perception";
  if (sys.includes("Generate an execution plan")) return "planning";
  if (sys.includes(ANSWER_SYSTEM)) return "answer";
  return "reasoning";
}

export function makeClient(stem, { vendor, prices, region = "us-east-1", maxTokens = 4096, onRecord }) {
  const v = VENDORS[vendor];
  const inner = new stem.core.BedrockConverseLLMClient({ defaultModel: v.main, region, maxTokens, pricing: prices });
  return {
    inner,
    async chat(messages, opts) {
      const phase = phaseOf(messages);
      const t0 = Date.now();
      try {
        const res = await inner.chat(messages, opts);
        onRecord?.({ phase, model: res.model, inputTokens: res.inputTokens, outputTokens: res.outputTokens, costUsd: res.costUsd, latencyMs: Date.now() - t0 });
        return res;
      } catch (err) {
        onRecord?.({ phase, model: opts?.model ?? v.main, inputTokens: 0, outputTokens: 0, costUsd: 0, latencyMs: Date.now() - t0, error: String(err?.message ?? err).slice(0, 300) });
        throw err;
      }
    },
  };
}

// Limits of the cost guardrail are raised so that it never changes an answer during a measurement
// (its default daily limit of 10 USD is counted per agent, not per caller).
export const NO_LIMITS = { maxLlmCallsPerInteraction: 1_000_000, maxCostPerInteractionUsd: 1e6, maxCostPerUserDailyUsd: 1e6, monthlyBudgetUsd: 1e6 };

export async function makeAgent(stem, { id, vendor, persona, port, prices, callLog, cost = NO_LIMITS, maxTokens = 4096, region = "us-east-1", registerSkills = true, role, proxyTimeoutMs }) {
  const v = VENDORS[vendor];
  const stats = { calls: 0, errors: 0, inputTokens: 0, outputTokens: 0, costUsd: 0, llmMs: 0 };
  const llmClient = makeClient(stem, {
    vendor, prices, region, maxTokens,
    onRecord: (rec) => {
      stats.calls += 1; stats.inputTokens += rec.inputTokens; stats.outputTokens += rec.outputTokens;
      stats.costUsd += rec.costUsd; stats.llmMs += rec.latencyMs; if (rec.error) stats.errors += 1;
      if (callLog) appendJsonl(callLog, { ts: Date.now(), agent: id, role: role ?? id, vendor, ...rec });
    },
  });
  const personaPath = persona ? path.join(stem.root, "domains", persona, "persona.json") : undefined;
  const built = await buildAgent(stem, {
    personaPath, llmClient, registerSkills,
    configOverrides: { agent: { llm: { models: { perception: v.perception }, default: v.main, maxTokens }, cost } },
  });
  const gateway = await startGateway(stem, built, port, { logLevel: "silent" });
  // proxyTimeoutMs only has an effect in the repaired copy, where the time limit of the proxy (30 s by default) is enforced
  const proxy = new stem.caller.AgentProxy({ endpoint: `http://127.0.0.1:${port}`, maxRetries: 0, ...(proxyTimeoutMs ? { timeoutMs: proxyTimeoutMs } : {}) });
  const card = await proxy.discover();
  return { id, role: role ?? id, vendor, persona: persona ?? null, port, built, gateway, proxy, card, stats, registeredSkills: built.registeredSkills,
    stop: async () => { await gateway.stop(); await built.agent.shutdown(); } };
}

export function extractAnswer(content) {
  const text = typeof content === "string" ? content : JSON.stringify(content);
  const all = [...text.matchAll(/ANSWER:\s*\**\(?([A-J])\)?\b/gi)];
  return all.length ? all[all.length - 1][1].toUpperCase() : null;
}

export const replyText = (res) => (res ? (typeof res.content === "string" ? res.content : JSON.stringify(res.content)) : "");
