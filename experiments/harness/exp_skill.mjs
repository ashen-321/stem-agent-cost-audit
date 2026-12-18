// B3. Skills: what the skill path does to a request.
//
//   starter    personas with their starter skills registered, as the server entrypoint registers them, and no tool
//              server connected: how many requests does a skill capture, and what comes back?
//   shortcut   a generalist agent with one relevant skill that needs no tool: what does skipping the reasoning and
//              planning phases save, and does the answer change?
//   lifecycle  no model: repeated similar requests until a skill is created from them; is it ever used or promoted?
//
// usage: node exp_skill.mjs starter   <clone> <questions.jsonl> <out.jsonl> --label as_released|repaired [--per 80] [--conc 4] [--proxy-timeout-ms N]
//        node exp_skill.mjs shortcut  <clone> <questions.jsonl> <out.jsonl> [--vendors claude,gpt,kimi] [--conc 4] [--proxy-timeout-ms N]
//
// --proxy-timeout-ms sets the time limit of the agent proxy, which only the repaired copy enforces (30 s by default).
// A request that ended with an error is sent again when the script is started again; the analysis uses the last
// record of a request.
//        node exp_skill.mjs lifecycle <clone> <out.jsonl> --label as_released|repaired
import path from "node:path";
import { randomUUID } from "node:crypto";
import { fileURLToPath } from "node:url";
import { loadStem, buildAgent, readJsonl, appendJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, extractAnswer, replyText } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const mode = args[0];
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const prices = loadPrices(path.join(here, "prices.json"));
const PROXY_TIMEOUT_MS = opt("proxy-timeout-ms") ? Number(opt("proxy-timeout-ms")) : undefined;
const stem = await loadStem(args[1]);

async function pool(items, conc, fn) {
  let next = 0;
  await Promise.all(Array.from({ length: conc }, async () => { while (next < items.length) { const it = items[next++]; await fn(it); } }));
}

if (mode === "starter") {
  const [, , qFile, outFile] = args;
  const LABEL = opt("label", "as_released");
  const PER = Number(opt("per", 80)), CONC = Number(opt("conc", 4));
  const all = readJsonl(qFile);
  // each persona gets the questions of the subject it is meant for; the SRE persona gets the computer-science questions
  const DOMAIN_OF = { finance: "finance", healthcare: "healthcare", legal: "legal", "ai-research": "ai-research", sre: "ai-research" };
  const done = new Set(readJsonl(outFile).filter((r) => r.label === LABEL && r.kind === "request" && r.status !== "error").map((r) => `${r.persona}|${r.qid}`));
  let port = 18900;
  for (const persona of Object.keys(DOMAIN_OF)) {
    if (!all.some((q) => q.domain === DOMAIN_OF[persona] && !done.has(`${persona}|${q.qid}`))) continue;
    const a = await makeAgent(stem, { id: `starter-${persona}`, vendor: "claude", persona, port: port++, prices, registerSkills: true, proxyTimeoutMs: PROXY_TIMEOUT_MS });
    const registry = a.built.agent.getSkillManager().getRegistry();
    const skills0 = (await registry.listAll()).map((s) => ({ name: s.name, maturity: s.maturity, patterns: s.trigger.intentPatterns, tools: s.toolChain.length }));
    const nameOf = Object.fromEntries((await registry.listAll()).map((s) => [s.id, s.name]));
    const qs = all.filter((q) => q.domain === DOMAIN_OF[persona]).slice(0, PER).filter((q) => !done.has(`${persona}|${q.qid}`));
    await pool(qs, CONC, async (q) => {
      const t0 = performance.now();
      let res = null, err = null;
      try { res = await a.proxy.sendTask(q.prompt); } catch (e) { err = String(e?.message ?? e); }
      const text = replyText(res);
      appendJsonl(outFile, { ts: Date.now(), kind: "request", label: LABEL, persona, qid: q.qid, gold: q.answer, status: res?.status ?? "error", error: err,
        skill: res?.metadata?.skillUsed ? (nameOf[res.metadata.skillUsed] ?? "unknown") : null, answer: extractAnswer(text), chars: text.length, tail: text.slice(-120), ms: performance.now() - t0 });
    });
    const skills1 = (await registry.listAll()).map((s) => ({ name: s.name, maturity: s.maturity, activations: s.activationCount, successRate: s.successRate }));
    appendJsonl(outFile, { ts: Date.now(), kind: "persona", label: LABEL, persona, requests: qs.length, proxy_timeout_ms: PROXY_TIMEOUT_MS ?? null, registered: a.registeredSkills, skills_before: skills0, skills_after: skills1, stats: a.stats });
    console.log(`${LABEL} ${persona}: ${qs.length} requests, skills ${skills0.map((s) => `${s.name}(${s.maturity})`).join(", ") || "none"}; calls ${a.stats.calls}, $${a.stats.costUsd.toFixed(3)}`);
    await a.stop();
  }
} else if (mode === "shortcut") {
  const [, , qFile, outFile] = args;
  const VEND = opt("vendors", "claude,gpt,kimi").split(","), CONC = Number(opt("conc", 4));
  const qs = readJsonl(qFile);
  const done = new Set(readJsonl(outFile).filter((r) => r.kind === "request" && r.status !== "error").map((r) => `${r.vendor}|${r.qid}`));
  let port = 18950;
  await Promise.all(VEND.map(async (vendor) => {
    if (!qs.some((q) => !done.has(`${vendor}|${q.qid}`))) return;
    const a = await makeAgent(stem, { id: `shortcut-${vendor}`, vendor, port: port++, prices, proxyTimeoutMs: PROXY_TIMEOUT_MS });
    const skill = await a.built.agent.getSkillManager().registerPlugin({
      name: "answer_multiple_choice", description: "Answer a multiple-choice question directly",
      trigger: { intentPatterns: ["multiple-choice question"], domains: [], entityTypes: [] },
      toolChain: [], steps: [], maturity: "committed", successRate: 0.9, activationCount: 3, source: "plugin", tags: [],
    });
    const todo = qs.filter((q) => !done.has(`${vendor}|${q.qid}`));
    await pool(todo, CONC, async (q) => {
      const t0 = performance.now();
      let res = null, err = null;
      try { res = await a.proxy.sendTask(q.prompt); } catch (e) { err = String(e?.message ?? e); }
      const text = replyText(res);
      appendJsonl(outFile, { ts: Date.now(), kind: "request", vendor, qid: q.qid, domain: q.domain, gold: q.answer, status: res?.status ?? "error", error: err,
        skill_used: res?.metadata?.skillUsed === skill.id, answer: extractAnswer(text), chars: text.length, ms: performance.now() - t0 });
    });
    const after = await a.built.agent.getSkillManager().getRegistry().get(skill.id);
    appendJsonl(outFile, { ts: Date.now(), kind: "agent", vendor, requests: todo.length, proxy_timeout_ms: PROXY_TIMEOUT_MS ?? null, stats: a.stats, skill_after: after ? { maturity: after.maturity, activations: after.activationCount, successRate: after.successRate } : null });
    console.log(`shortcut ${vendor}: ${todo.length} requests, calls ${a.stats.calls}, $${a.stats.costUsd.toFixed(3)}, skill now ${after?.maturity} after ${after?.activationCount} activations`);
    await a.stop();
  }));
} else if (mode === "lifecycle") {
  const [, , outFile] = args;
  const LABEL = opt("label", "as_released");
  // No model is called in this mode: the released orchestrator builds a model client when one of these variables is set.
  for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];
  const { agent } = await buildAgent(stem);           // no model client, default stores
  const registry = agent.getSkillManager().getRegistry();
  const rows = [];
  for (let i = 0; i < 40; i++) {
    const msg = { id: randomUUID(), role: "user", content: `Summarize the deployment status of service payments-${i % 3} and list failing checks.`, callerId: "ops-bot", timestamp: Date.now() };
    const res = await agent.process(randomUUID(), msg);
    await new Promise((r) => setTimeout(r, 15));        // let the un-awaited learning step finish
    const skills = await registry.listAll();
    rows.push({ i: i + 1, skill_used: Boolean(res.metadata?.skillUsed), skills: skills.map((s) => ({ name: s.name, maturity: s.maturity, activations: s.activationCount, source: s.source })) });
  }
  const first = rows.find((r) => r.skills.length > 0);
  appendJsonl(outFile, { ts: Date.now(), kind: "lifecycle", label: LABEL, requests: rows.length, first_skill_at_request: first?.i ?? null,
    requests_served_by_a_skill: rows.filter((r) => r.skill_used).length, skills_at_end: rows[rows.length - 1].skills });
  console.log(`${LABEL} lifecycle: first skill after request ${first?.i ?? "-"}; requests served by a skill: ${rows.filter((r) => r.skill_used).length}/${rows.length}; skills at end: ${JSON.stringify(rows[rows.length - 1].skills)}`);
  await agent.shutdown();
}
process.exit(0);
