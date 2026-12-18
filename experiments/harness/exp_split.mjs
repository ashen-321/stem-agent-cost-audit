// A task in which the members of a group hold different information. The two-statement questions of MMLU-Pro
// (prepare_statements.py) are divided between two members: the first receives the first statement, the second receives
// the second statement, the answer options and the reply of the first. Neither can answer alone.
//
//   W   one generalist Claude agent receives the whole question (the prompt of the other experiments)
//   S   pipeline pattern with split information: a Claude agent judges the first statement; a second Claude agent
//       receives the second statement, the options and the first agent's reply, and gives the answer
//
// The delegation pattern is not used: it gives every part to the first member unless an agent card lists the required
// capability, which the cards of agents without tools do not (see exp_fault.mjs), and it does not call the function
// that is meant to combine the results. The direct call with the whole question is made with exp_direct.mjs.
//
// Agents are built as in exp_collab.mjs (no persona, no starter skills, own instances for every worker of every run).
//
// usage: node exp_split.mjs <patched-clone> <statements.jsonl> <out-dir> [--conc 3] [--runs W,S] [--limit N] [--port 19400]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, readJsonl, appendJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, extractAnswer, replyText } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, qFile, outDir] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const CONC = Number(opt("conc", 3));
const RUNS = opt("runs", "W,S").split(",");
const LIMIT = Number(opt("limit", 1e9));
const LETTERS = "ABCDEFGHIJ";

const ROLES = { W: [["whole", "claude"]], S: [["first", "claude"], ["second", "claude"]] };

const questions = readJsonl(qFile).slice(0, LIMIT);
const prices = loadPrices(path.join(here, "prices.json"));
const outFile = path.join(outDir, "split_runs.jsonl");
const callLog = path.join(outDir, "split_calls.jsonl");
const done = new Set(readJsonl(outFile).filter((r) => !r.error).map((r) => `${r.run}|${r.qid}`));
const stem = await loadStem(clone);
const { PipelinePattern } = stem.caller;

let port = Number(opt("port", 19400));
const first = port;
const agents = {};
const all = [];
for (const run of RUNS) {
  agents[run] = [];
  for (let w = 0; w < CONC; w++) {
    const set = {};
    for (const [role, vendor] of ROLES[run]) {
      const a = await makeAgent(stem, { id: `${run}-${role}-w${w}`, role: `${run}:${role}`, vendor, port: port++, prices, callLog, registerSkills: false });
      const send = a.proxy.sendTask.bind(a.proxy);
      a.lastMs = null;
      a.proxy.sendTask = async (...x) => { const t0 = performance.now(); try { return await send(...x); } finally { a.lastMs = performance.now() - t0; } };
      set[role] = a;
      all.push(a);
    }
    agents[run].push(set);
  }
}
console.log(`${all.length} agents on ports ${first}-${port - 1}`);

export function extractVerdict(content) {
  const text = typeof content === "string" ? content : JSON.stringify(content);
  const hits = [...text.matchAll(/VERDICT:\s*\**\s*(True|False)\b/gi)];
  return hits.length ? hits[hits.length - 1][1][0].toUpperCase() + hits[hits.length - 1][1].slice(1).toLowerCase() : null;
}

function secondPrompt(q, previous) {
  return [
    "You and a colleague share a question that consists of two statements. The colleague holds the first statement and has judged it; you hold the second statement and the answer options. Each option gives the truth of Statement 1 and of Statement 2, in this order.",
    "", `Statement 2: ${q.s2}`, "Options:", ...q.options.map((o, i) => `${LETTERS[i]}. ${o}`), "",
    "Colleague's reply on Statement 1:", previous.slice(0, 6000), "",
    `Decide whether Statement 2 is true or false, combine your verdict with the colleague's verdict on Statement 1, and finish with one last line in exactly this form: ANSWER: <letter from A to ${LETTERS[q.options.length - 1]}>`,
  ].join("\n");
}

const snapshot = (a) => ({ ...a.stats });
function member(a, r, before) {
  const text = replyText(r.response);
  return {
    role: a.role, vendor: a.vendor, status: r.response?.status ?? "error", answer: r.response ? extractAnswer(text) : null, verdict: r.response ? extractVerdict(text) : null,
    strategy: r.response?.metadata?.strategy ?? null, chars: text.length, tail: text.slice(-160), error: r.error ?? null,
    ms: a.lastMs, calls: a.stats.calls - before.calls, in: a.stats.inputTokens - before.inputTokens,
    out: a.stats.outputTokens - before.outputTokens, usd: a.stats.costUsd - before.costUsd, llm_errors: a.stats.errors - before.errors,
  };
}

async function whole(q, set) {
  const a = set.whole;
  const before = snapshot(a);
  const t0 = performance.now();
  let r;
  try { r = { response: await a.proxy.sendTask(q.prompt) }; } catch (err) { r = { response: null, error: String(err?.message ?? err) }; }
  const m = member(a, r, before);
  return { members: [m], final: m.answer, wall_ms: performance.now() - t0 };
}

async function split(q, set) {
  const one = set.first, two = set.second;
  const before = [snapshot(one), snapshot(two)];
  const pattern = new PipelinePattern([
    { agentProxy: one.proxy },
    { agentProxy: two.proxy, transform: (prev) => secondPrompt(q, prev) },
  ]);
  const t0 = performance.now();
  const out = await pattern.execute(q.prompt_first, []);
  const wall = performance.now() - t0;
  const ms = out.results.map((r, i) => member([one, two][i], r, before[i]));
  return { members: ms, completed: out.success, first_verdict: ms[0]?.verdict ?? null, final: ms[1]?.answer ?? null, wall_ms: wall };
}

const RUNNERS = { W: whole, S: split };
const t0 = Date.now();
async function runType(run) {
  const todo = questions.filter((q) => !done.has(`${run}|${q.qid}`));
  let next = 0, finished = 0;
  const worker = async (w) => {
    while (next < todo.length) {
      const q = todo[next++];
      let rec;
      try { rec = await RUNNERS[run](q, agents[run][w]); } catch (err) { rec = { error: String(err?.message ?? err) }; }
      appendJsonl(outFile, { ts: Date.now(), run, qid: q.qid, category: q.category, gold: q.answer, gold_first: q.gold_first, gold_second: q.gold_second, n_options: q.n_options, ...rec });
      finished += 1;
      if (finished % 10 === 0 || finished === todo.length) console.log(`[${run}] ${finished}/${todo.length}  ${((Date.now() - t0) / 60000).toFixed(1)} min`);
    }
  };
  await Promise.all(Array.from({ length: CONC }, (_, w) => worker(w)));
}

await Promise.all(RUNS.map(runType));
const byRole = {};
for (const a of all) {
  const s = (byRole[a.role] ??= { calls: 0, errors: 0, inputTokens: 0, outputTokens: 0, costUsd: 0, llmMs: 0 });
  for (const k of Object.keys(s)) s[k] += a.stats[k];
}
appendJsonl(path.join(outDir, "split_agent_totals.jsonl"), { ts: Date.now(), wall_s: (Date.now() - t0) / 1000, questions: questions.length, runs: RUNS, conc: CONC, byRole });
let cost = 0;
for (const [role, s] of Object.entries(byRole)) { cost += s.costUsd; console.log(`${role.padEnd(12)} calls ${String(s.calls).padStart(5)}  errors ${s.errors}  $${s.costUsd.toFixed(3)}`); }
console.log(`list cost of this invocation: $${cost.toFixed(2)}; wall ${((Date.now() - t0) / 60000).toFixed(1)} min`);
for (const a of all) await a.stop();
process.exit(0);
