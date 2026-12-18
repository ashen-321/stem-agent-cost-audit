// B2. What collaboration costs and gains. Every run goes through the system's own collaboration patterns
// (ConsensusPattern, PipelinePattern) and its A2A client; each member is a StemAgent behind its own gateway.
//
//   R1   consensus of three generalist agents on models from three vendors (Claude, GPT, Kimi)
//   R2   consensus of three generalist agents on the same vendor's models (Claude)
//   R3   pipeline of two generalist agents on the same vendor's models: one answers, one reviews (Claude, Claude)
//   R3x  pipeline across vendors: a Kimi agent answers, a Claude agent reviews
//   R4   one agent with the persona that matches the question's subject (Claude), built without starter skills
//
// An agent serves one request at a time here: the execution engine keeps the current request in an instance field,
// so concurrent requests to one agent might in principle receive each other's replies. exp_race.mjs looked for this and
// found no case in 480 requests; the separate agents per worker are a precaution.
// Parallelism therefore comes from replicas: every worker of every run type has its own set of agents.
//
// usage: node exp_collab.mjs <patched-clone> <questions.jsonl> <out-dir> [--conc 6] [--runs R1,R2,R3,R3x,R4] [--limit N]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, readJsonl, appendJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, extractAnswer, replyText } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, qFile, outDir] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const CONC = Number(opt("conc", 6));
const RUNS = opt("runs", "R1,R2,R3,R3x,R4").split(",");
const LIMIT = Number(opt("limit", 1e9));
const PERSONAS = ["legal", "healthcare", "finance", "ai-research"];

const ROLES = {
  R1: [["claude", "claude"], ["gpt", "gpt"], ["kimi", "kimi"]],
  R2: [["claude-a", "claude"], ["claude-b", "claude"], ["claude-c", "claude"]],
  R3: [["solver", "claude"], ["reviewer", "claude"]],
  R3x: [["solver", "kimi"], ["reviewer", "claude"]],
  R4: PERSONAS.map((p) => [`persona-${p}`, "claude", p]),
};

const questions = readJsonl(qFile).slice(0, LIMIT);
const prices = loadPrices(path.join(here, "prices.json"));
const outFile = path.join(outDir, "collab_runs.jsonl");
const callLog = path.join(outDir, "collab_calls.jsonl");
const done = new Set(readJsonl(outFile).filter((r) => !r.error).map((r) => `${r.run}|${r.qid}`));
const stem = await loadStem(clone);
const { ConsensusPattern, PipelinePattern } = stem.caller;

// agents[run][worker][role]
let port = 18300;
const agents = {};
const all = [];
for (const run of RUNS) {
  agents[run] = [];
  for (let w = 0; w < CONC; w++) {
    const set = {};
    for (const [role, vendor, persona] of ROLES[run]) {
      const a = await makeAgent(stem, { id: `${run}-${role}-w${w}`, role: `${run}:${role}`, vendor, persona, port: port++, prices, callLog, registerSkills: false });
      // time every task that the pattern sends to this member
      const send = a.proxy.sendTask.bind(a.proxy);
      a.lastMs = null;
      a.proxy.sendTask = async (...x) => { const t0 = performance.now(); try { return await send(...x); } finally { a.lastMs = performance.now() - t0; } };
      set[role] = a;
      all.push(a);
    }
    agents[run].push(set);
  }
}
console.log(`${all.length} agents on ports 18300-${port - 1}`);

const vote = (res) => extractAnswer(replyText(res)) ?? "none";
const snapshot = (a) => ({ ...a.stats });
function member(a, r, before) {
  const text = replyText(r.response);
  return {
    role: a.role, vendor: a.vendor, status: r.response?.status ?? "error", answer: r.response ? extractAnswer(text) : null,
    strategy: r.response?.metadata?.strategy ?? null, chars: text.length, tail: text.slice(-160), error: r.error ?? null,
    ms: a.lastMs, calls: a.stats.calls - before.calls, in: a.stats.inputTokens - before.inputTokens,
    out: a.stats.outputTokens - before.outputTokens, usd: a.stats.costUsd - before.costUsd, llm_errors: a.stats.errors - before.errors,
  };
}

function reviewPrompt(q, previous) {
  return [
    "A colleague answered the multiple-choice question below. Check the answer independently and give the final answer.",
    "", q.prompt, "", "Colleague's answer:", previous.slice(0, 6000), "",
    "If the colleague is right, confirm the answer; if not, correct it. Finish with one last line in exactly this form: ANSWER: <letter>",
  ].join("\n");
}

async function consensus(run, q, set) {
  const members = ROLES[run].map(([role]) => set[role]);
  const before = members.map(snapshot);
  const pattern = new ConsensusPattern(vote, { threshold: 0.5 });
  const t0 = performance.now();
  const out = await pattern.execute(q.prompt, members.map((a) => a.proxy));
  const wall = performance.now() - t0;
  const ms = out.results.map((r, i) => member(members[i], r, before[i]));
  return { members: ms, reached: out.success, consensus: out.metadata?.consensusValue ?? null, votes: out.metadata?.votes ?? null, wall_ms: wall };
}

async function pipeline(run, q, set) {
  const solver = set.solver, reviewer = set.reviewer;
  const before = [snapshot(solver), snapshot(reviewer)];
  const pattern = new PipelinePattern([
    { agentProxy: solver.proxy },
    { agentProxy: reviewer.proxy, transform: (prev) => reviewPrompt(q, prev) },
  ]);
  const t0 = performance.now();
  const out = await pattern.execute(q.prompt, []);
  const wall = performance.now() - t0;
  const ms = out.results.map((r, i) => member([solver, reviewer][i], r, before[i]));
  return { members: ms, completed: out.success, first: ms[0]?.answer ?? null, final: ms[1]?.answer ?? null, wall_ms: wall };
}

async function single(run, q, set) {
  const a = set[`persona-${q.domain}`];
  const before = snapshot(a);
  const t0 = performance.now();
  let r;
  try { r = { response: await a.proxy.sendTask(q.prompt) }; } catch (err) { r = { response: null, error: String(err?.message ?? err) }; }
  return { members: [member(a, r, before)], wall_ms: performance.now() - t0 };
}

const RUNNERS = { R1: consensus, R2: consensus, R3: pipeline, R3x: pipeline, R4: single };

async function runType(run) {
  const todo = questions.filter((q) => !done.has(`${run}|${q.qid}`));
  let next = 0, finished = 0;
  const worker = async (w) => {
    while (next < todo.length) {
      const q = todo[next++];
      let rec;
      try { rec = await RUNNERS[run](run, q, agents[run][w]); } catch (err) { rec = { error: String(err?.message ?? err) }; }
      appendJsonl(outFile, { ts: Date.now(), run, qid: q.qid, domain: q.domain, category: q.category, gold: q.answer, n_options: q.n_options, ...rec });
      finished += 1;
      if (finished % 20 === 0 || finished === todo.length) console.log(`[${run}] ${finished}/${todo.length}  ${((Date.now() - t0) / 60000).toFixed(1)} min`);
    }
  };
  await Promise.all(Array.from({ length: CONC }, (_, w) => worker(w)));
}

const t0 = Date.now();
await Promise.all(RUNS.map(runType));
const byRole = {};
for (const a of all) {
  const s = (byRole[a.role] ??= { calls: 0, errors: 0, inputTokens: 0, outputTokens: 0, costUsd: 0, llmMs: 0 });
  for (const k of Object.keys(s)) s[k] += a.stats[k];
}
appendJsonl(path.join(outDir, "collab_agent_totals.jsonl"), { ts: Date.now(), wall_s: (Date.now() - t0) / 1000, questions: questions.length, runs: RUNS, conc: CONC, byRole });
let cost = 0;
for (const [role, s] of Object.entries(byRole)) { cost += s.costUsd; console.log(`${role.padEnd(22)} calls ${String(s.calls).padStart(6)}  errors ${s.errors}  $${s.costUsd.toFixed(3)}`); }
console.log(`list cost of this invocation: $${cost.toFixed(2)}; wall ${((Date.now() - t0) / 60000).toFixed(1)} min`);
for (const a of all) await a.stop();
process.exit(0);
