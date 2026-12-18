// Pilot with real model calls: a few questions through one agent per vendor and two persona agents, to see what a
// request costs (calls, tokens, latency), what the reply looks like, and what the cost guardrail does when it trips.
// usage: node pilot_llm.mjs <patched-clone> <questions.jsonl> <n> <out-dir>
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, readJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, extractAnswer } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const [clone, qFile, nArg, outDir] = process.argv.slice(2);
const questions = readJsonl(qFile).slice(0, Number(nArg));
const prices = loadPrices(path.join(here, "prices.json"));
fs.mkdirSync(outDir, { recursive: true });
const callLog = path.join(outDir, `pilot_calls_${Date.now()}.jsonl`);   // a new file per run; nothing is overwritten
const stem = await loadStem(clone);

const specs = [
  { id: "claude-generalist", vendor: "claude" }, { id: "gpt-generalist", vendor: "gpt" }, { id: "kimi-generalist", vendor: "kimi" },
  { id: "claude-legal", vendor: "claude", persona: "legal" }, { id: "claude-healthcare", vendor: "claude", persona: "healthcare" },
];
const only = process.argv[6] ? process.argv[6].split(",") : null;
let port = 18200;
for (const spec of specs) {
  if (only && !only.includes(spec.id)) continue;
  const a = await makeAgent(stem, { ...spec, port: port++, prices, callLog });
  console.log(`\n=== ${a.id}  card name: ${a.card.name}  card skills: ${JSON.stringify(a.card.skills.map((s) => s.name))}`);
  for (const q of questions) {
    const before = { ...a.stats };
    const t0 = performance.now();
    let res, err;
    try { res = await a.proxy.sendTask(q.prompt); } catch (e) { err = String(e.message ?? e); }
    const ms = performance.now() - t0;
    const content = res ? (typeof res.content === "string" ? res.content : JSON.stringify(res.content)) : "";
    console.log(`q${q.qid} [${q.domain}] gold ${q.answer} -> ${extractAnswer(content)}  status ${res?.status ?? err}  ${(ms / 1000).toFixed(1)} s  ` +
      `calls ${a.stats.calls - before.calls}  in ${a.stats.inputTokens - before.inputTokens}  out ${a.stats.outputTokens - before.outputTokens}  ` +
      `$${(a.stats.costUsd - before.costUsd).toFixed(4)}  strategy ${res?.metadata?.strategy}  chars ${content.length}`);
    if (q === questions[0]) console.log("   reply tail:", JSON.stringify(content.slice(-260)));
  }
  console.log(`   totals: ${JSON.stringify(a.stats)}`);
  await a.stop();
}

// What happens when the cost guardrail trips: a daily limit far below the cost of one request.
const tight = await makeAgent(stem, { id: "claude-tight-budget", vendor: "claude", port: port++, prices, callLog,
  cost: { maxLlmCallsPerInteraction: 20, maxCostPerInteractionUsd: 0.5, maxCostPerUserDailyUsd: 0.0005, monthlyBudgetUsd: 2000 } });
for (const q of questions.slice(0, 2)) {
  const before = tight.stats.calls;
  const res = await tight.proxy.sendTask(q.prompt);
  const content = typeof res.content === "string" ? res.content : JSON.stringify(res.content);
  console.log(`\n[tight budget] q${q.qid}: status ${res.status}, answer ${extractAnswer(content)}, calls ${tight.stats.calls - before}, reply: ${JSON.stringify(content.slice(0, 200))}`);
}
await tight.stop();
process.exit(0);
