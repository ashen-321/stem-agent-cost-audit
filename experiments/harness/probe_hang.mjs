// Diagnostic probe for requests that do not return. In the starter-skill run of the released code, three of 80
// requests to the healthcare persona ended with a transport error after about 1,250 s. This probe repeats that run
// (same persona, same questions, same order and concurrency) and records what the agent is doing while a request is
// pending: the start and end of every model call, the lag of the event loop, and the state of every request that has
// been pending for more than two minutes. It stops by itself once a request has been pending for --give-up-s seconds.
//
// usage: node probe_hang.mjs <clone> <questions.jsonl> <out.jsonl> [--persona healthcare] [--domain healthcare]
//                            [--per 80] [--conc 4] [--give-up-s 420]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, buildAgent, startGateway, readJsonl, appendJsonl } from "./lib.mjs";
import { makeClient, loadPrices, extractAnswer, replyText, NO_LIMITS, VENDORS } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, qFile, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const PERSONA = opt("persona", "healthcare"), DOMAIN = opt("domain", "healthcare");
const PER = Number(opt("per", 80)), CONC = Number(opt("conc", 4)), GIVE_UP_S = Number(opt("give-up-s", 420));
const prices = loadPrices(path.join(here, "prices.json"));
const stem = await loadStem(clone);
const v = VENDORS.claude;

// ---- the agent, built as harness/agents.mjs builds it, with a model client that also reports the start of a call
const openCalls = new Map();
let callSeq = 0;
const base = makeClient(stem, { vendor: "claude", prices, onRecord: (rec) => appendJsonl(outFile.replace(/\.jsonl$/, "_calls.jsonl"), { ts: Date.now(), ...rec }) });
const llmClient = {
  inner: base.inner,
  async chat(messages, opts) {
    const id = ++callSeq;
    const sys = messages.filter((m) => m.role === "system").map((m) => m.content).join(" ").slice(0, 60);
    openCalls.set(id, { id, t0: Date.now(), sys });
    try { return await base.chat(messages, opts); } finally {
      const c = openCalls.get(id);
      openCalls.delete(id);
      if (Date.now() - c.t0 > 60_000) appendJsonl(outFile, { ts: Date.now(), kind: "slow_call", seconds: (Date.now() - c.t0) / 1000, sys });
    }
  },
};
const built = await buildAgent(stem, {
  personaPath: path.join(stem.root, "domains", PERSONA, "persona.json"), llmClient, registerSkills: true,
  configOverrides: { agent: { llm: { models: { perception: v.perception }, default: v.main, maxTokens: 4096 }, cost: NO_LIMITS } },
});
const port = 18990;
const gateway = await startGateway(stem, built, port, { logLevel: "silent" });
const proxy = new stem.caller.AgentProxy({ endpoint: `http://127.0.0.1:${port}`, maxRetries: 0 });
await proxy.discover();

// ---- monitors
const pending = new Map();
let lastTick = Date.now(), worstLag = 0;
const lagTimer = setInterval(() => {
  const lag = Date.now() - lastTick - 500;
  lastTick = Date.now();
  if (lag > worstLag) worstLag = lag;
  if (lag > 250) appendJsonl(outFile, { ts: Date.now(), kind: "event_loop_lag", ms: lag });
}, 500);
const reported = new Set();
const watchdog = setInterval(() => {
  for (const [qid, t0] of pending) {
    const s = (Date.now() - t0) / 1000;
    if (s > 120 && !reported.has(qid)) {
      reported.add(qid);
      appendJsonl(outFile, { ts: Date.now(), kind: "pending", qid, seconds: s, open_model_calls: [...openCalls.values()].map((c) => ({ seconds: (Date.now() - c.t0) / 1000, sys: c.sys })),
        other_pending: [...pending.keys()].filter((q) => q !== qid) });
      console.log(`request ${qid} pending for ${s.toFixed(0)} s; open model calls: ${openCalls.size}`);
    }
    if (s > GIVE_UP_S) {
      appendJsonl(outFile, { ts: Date.now(), kind: "gave_up", qid, seconds: s, open_model_calls: [...openCalls.values()].map((c) => ({ seconds: (Date.now() - c.t0) / 1000, sys: c.sys })),
        pending: [...pending.keys()], worst_event_loop_lag_ms: worstLag });
      console.log(`gave up: request ${qid} pending for ${s.toFixed(0)} s, open model calls ${openCalls.size}, worst event-loop lag ${worstLag} ms`);
      process.exit(0);
    }
  }
}, 5000);

// ---- the run
const qs = readJsonl(qFile).filter((q) => q.domain === DOMAIN).slice(0, PER);
let next = 0;
await Promise.all(Array.from({ length: CONC }, async () => {
  while (next < qs.length) {
    const q = qs[next++];
    const t0 = Date.now();
    pending.set(q.qid, t0);
    let res = null, err = null;
    try { res = await proxy.sendTask(q.prompt); } catch (e) { err = `${e?.message ?? e}${e?.cause ? ` (cause: ${e.cause?.code ?? e.cause?.message ?? e.cause})` : ""}`; }
    pending.delete(q.qid);
    const text = replyText(res);
    appendJsonl(outFile, { ts: Date.now(), kind: "request", persona: PERSONA, qid: q.qid, status: res?.status ?? "error", error: err, skill: Boolean(res?.metadata?.skillUsed),
      answered: extractAnswer(text) !== null, tail: text.slice(-70), seconds: (Date.now() - t0) / 1000 });
  }
}));
clearInterval(lagTimer);
clearInterval(watchdog);
const rows = readJsonl(outFile).filter((r) => r.kind === "request");
appendJsonl(outFile, { ts: Date.now(), kind: "summary", requests: qs.length, errors: rows.filter((r) => r.status === "error").length, longest_s: Math.max(...rows.map((r) => r.seconds)), worst_event_loop_lag_ms: worstLag });
console.log(`done: ${qs.length} requests, longest ${Math.max(...rows.map((r) => r.seconds)).toFixed(1)} s, worst event-loop lag ${worstLag} ms`);
await gateway.stop();
await built.agent.shutdown();
process.exit(0);
