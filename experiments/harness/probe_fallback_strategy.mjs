// Which reasoning strategy does the agent choose for each question when the perception phase has no usable model
// output? Without a model client the perception phase classifies a message by keyword and length rules, and the
// strategy rules work on that result. This probe runs the released agent without a model on every question and
// records the strategy of the reply. Comparing it with the strategies of the paid runs shows for which configuration
// the perception output was used.
//
// usage: node probe_fallback_strategy.mjs <clone> <questions.jsonl> <out.jsonl>
import { randomUUID } from "node:crypto";
import { loadStem, buildAgent, readJsonl, appendJsonl } from "./lib.mjs";

// No model is called here: the released orchestrator builds a model client when one of these variables is set.
for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];

const [clone, qFile, outFile] = process.argv.slice(2);
const stem = await loadStem(clone);
const qs = readJsonl(qFile);
// a fresh agent for every question, so that a stored procedure or a skill of an earlier question cannot interfere
for (const q of qs) {
  const { agent } = await buildAgent(stem);
  const res = await agent.process(randomUUID(), { id: randomUUID(), role: "user", content: q.prompt, timestamp: Date.now() });
  appendJsonl(outFile, { ts: Date.now(), qid: q.qid, domain: q.domain, words: q.prompt.split(/\s+/).filter(Boolean).length, strategy: res.metadata?.strategy ?? null, status: res.status });
  await agent.shutdown();
}
const rows = readJsonl(outFile);
const counts = {};
for (const r of rows) counts[r.strategy] = (counts[r.strategy] ?? 0) + 1;
console.log(`${rows.length} questions; strategies without a model: ${JSON.stringify(counts)}`);
process.exit(0);
