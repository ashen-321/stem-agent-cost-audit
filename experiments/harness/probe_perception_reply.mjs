// Can the perception phase use what its model returns? The phase sends a fixed system prompt and the user's text to
// the perception model and parses the output with JSON.parse; if that fails, or a field is missing, it falls back to
// keyword rules (packages/agent-core/src/perception/perception-engine.ts, llmPerceive). This probe sends the same
// two messages for every question of the task set to the perception model of each configuration through the raw
// Converse interface and applies the same test to the output.
//
// The phase asks for temperature 0.1. The provider-neutral client drops the setting for a model that rejects it, and
// the probe does the same.
//
// usage: node probe_perception_reply.mjs <clone> <questions.jsonl> <out.jsonl> [--vendors claude,gpt,kimi] [--conc 6] [--limit N]
import path from "node:path";
import { createRequire } from "node:module";
import { appendJsonl, readJsonl } from "./lib.mjs";
import { VENDORS } from "./agents.mjs";

const args = process.argv.slice(2);
const [clone, qFile, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const VEND = opt("vendors", "claude,gpt,kimi").split(","), CONC = Number(opt("conc", 6)), LIMIT = Number(opt("limit", 1e9));
const require = createRequire(path.join(path.resolve(clone), "packages", "agent-core", "package.json"));
const { BedrockRuntimeClient, ConverseCommand } = require("@aws-sdk/client-bedrock-runtime");
const client = new BedrockRuntimeClient({ region: "us-east-1" });

// the system prompt of llmPerceive, copied from the source
const SYSTEM = [
  "You are a perception engine. Analyze the user message and return ONLY valid JSON with these fields:",
  '- "intent": string (one of: question, command, analysis_request, creative_request, debugging, conversation, feedback, clarification)',
  '- "complexity": "simple" | "medium" | "complex"',
  '- "urgency": "low" | "medium" | "high"',
  '- "callerStyleSignals": object with numeric values 0-1 for keys: formality, verbosity, technicalDepth',
  "Return ONLY the JSON object, no markdown fences or extra text.",
].join("\n");

const qs = readJsonl(qFile).slice(0, LIMIT);
const done = new Set(readJsonl(outFile).filter((r) => !r.error).map((r) => `${r.vendor}|${r.qid}`));
const noTemperature = new Set();

async function one(vendor, q) {
  const modelId = VENDORS[vendor].perception;
  let rec;
  for (let attempt = 0; attempt < 5; attempt++) {
    const withT = !noTemperature.has(modelId);
    const input = { modelId, system: [{ text: SYSTEM }], messages: [{ role: "user", content: [{ text: q.prompt }] }],
      inferenceConfig: { maxTokens: 4096, ...(withT ? { temperature: 0.1 } : {}) } };
    try {
      const out = await client.send(new ConverseCommand(input));
      const text = (out.output?.message?.content ?? []).map((b) => b.text ?? "").join("");
      let usable = false, intent = null, complexity = null;
      try { const p = JSON.parse(text); usable = Boolean(p.intent && p.complexity && p.urgency); intent = p.intent ?? null; complexity = p.complexity ?? null; } catch { usable = false; }
      rec = { stopReason: out.stopReason, usage: out.usage, temperature_sent: withT, usable_by_engine: usable, fenced: text.trimStart().startsWith("```"),
        intent, complexity, text_chars: text.length, text_head: text.slice(0, 160) };
      break;
    } catch (e) {
      const msg = `${e?.name}: ${String(e?.message ?? e)}`;
      if (withT && /temperature/i.test(msg)) { noTemperature.add(modelId); continue; }
      if (/Throttling|TooManyRequests|ServiceUnavailable|ModelTimeout|ECONNRESET|ETIMEDOUT/i.test(msg) && attempt < 4) { await new Promise((r) => setTimeout(r, 1000 * 2 ** attempt)); continue; }
      rec = { error: msg.slice(0, 200) };
      break;
    }
  }
  appendJsonl(outFile, { ts: Date.now(), vendor, model: modelId, qid: q.qid, domain: q.domain, ...rec });
}

for (const vendor of VEND) {
  const todo = qs.filter((q) => !done.has(`${vendor}|${q.qid}`));
  let next = 0;
  await Promise.all(Array.from({ length: CONC }, async () => { while (next < todo.length) await one(vendor, todo[next++]); }));
  const rows = readJsonl(outFile).filter((r) => r.vendor === vendor && !r.error);
  console.log(`${vendor} (${VENDORS[vendor].perception}): ${rows.length} outputs, usable by the phase ${rows.filter((r) => r.usable_by_engine).length}, in a code fence ${rows.filter((r) => r.fenced).length}`);
}
