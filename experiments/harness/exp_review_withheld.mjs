// Ablation of the review: the same Claude reviewer as in the runs R3 and R3x
// of exp_collab.mjs receives the same instruction and the same question, but the first agent's reply is withheld.
// Comparing its answers with the reviews that did see a reply shows what reading the reply changes.
//
// The reviewer is built exactly like the reviewers of exp_collab.mjs (Claude configuration, no persona, no starter
// skills, one instance per worker) and receives its task through the same agent proxy.
//
// usage: node exp_review_withheld.mjs <patched-clone> <questions.jsonl> <out-dir> [--conc 6] [--limit N] [--port 19300]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, readJsonl, appendJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, extractAnswer, replyText } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, qFile, outDir] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const CONC = Number(opt("conc", 6));
const LIMIT = Number(opt("limit", 1e9));
const PORT = Number(opt("port", 19300));
const RUN = "R5";

const questions = readJsonl(qFile).slice(0, LIMIT);
const prices = loadPrices(path.join(here, "prices.json"));
const outFile = path.join(outDir, "withheld_runs.jsonl");
const callLog = path.join(outDir, "withheld_calls.jsonl");
const done = new Set(readJsonl(outFile).filter((r) => !r.error).map((r) => r.qid));
const stem = await loadStem(clone);

// The instruction of reviewPrompt() in exp_collab.mjs, word for word; only the reply of the colleague is replaced.
export function reviewPromptWithheld(q) {
  return [
    "A colleague answered the multiple-choice question below. Check the answer independently and give the final answer.",
    "", q.prompt, "", "Colleague's answer:", "(The colleague's answer is not available.)", "",
    "If the colleague is right, confirm the answer; if not, correct it. Finish with one last line in exactly this form: ANSWER: <letter>",
  ].join("\n");
}

const agents = [];
for (let w = 0; w < CONC; w++) {
  const a = await makeAgent(stem, { id: `${RUN}-reviewer-w${w}`, role: `${RUN}:reviewer`, vendor: "claude", port: PORT + w, prices, callLog, registerSkills: false });
  agents.push(a);
}
console.log(`${agents.length} reviewer agents on ports ${PORT}-${PORT + CONC - 1}; ${questions.length - done.size} questions to do`);

const todo = questions.filter((q) => !done.has(q.qid));
let next = 0, finished = 0;
const t0 = Date.now();
const worker = async (w) => {
  const a = agents[w];
  while (next < todo.length) {
    const q = todo[next++];
    const before = { ...a.stats };
    const s0 = performance.now();
    let rec;
    try {
      const res = await a.proxy.sendTask(reviewPromptWithheld(q));
      const text = replyText(res);
      rec = { members: [{ role: a.role, vendor: a.vendor, status: res?.status ?? "error", answer: extractAnswer(text), strategy: res?.metadata?.strategy ?? null, chars: text.length, tail: text.slice(-160),
                          error: null, ms: performance.now() - s0, calls: a.stats.calls - before.calls, in: a.stats.inputTokens - before.inputTokens, out: a.stats.outputTokens - before.outputTokens,
                          usd: a.stats.costUsd - before.costUsd, llm_errors: a.stats.errors - before.errors }] };
      rec.final = rec.members[0].answer;
    } catch (err) { rec = { error: String(err?.message ?? err) }; }
    appendJsonl(outFile, { ts: Date.now(), run: RUN, qid: q.qid, domain: q.domain, category: q.category, gold: q.answer, n_options: q.n_options, ...rec, wall_ms: performance.now() - s0 });
    finished += 1;
    if (finished % 40 === 0 || finished === todo.length) console.log(`[${RUN}] ${finished}/${todo.length}  ${((Date.now() - t0) / 60000).toFixed(1)} min`);
  }
};
await Promise.all(Array.from({ length: CONC }, (_, w) => worker(w)));
const tot = { calls: 0, errors: 0, inputTokens: 0, outputTokens: 0, costUsd: 0, llmMs: 0 };
for (const a of agents) for (const k of Object.keys(tot)) tot[k] += a.stats[k];
appendJsonl(path.join(outDir, "withheld_totals.jsonl"), { ts: Date.now(), wall_s: (Date.now() - t0) / 1000, questions: questions.length, conc: CONC, stats: tot });
console.log(`calls ${tot.calls}  errors ${tot.errors}  list cost of this invocation: $${tot.costUsd.toFixed(2)}; wall ${((Date.now() - t0) / 60000).toFixed(1)} min`);
for (const a of agents) await a.stop();
process.exit(0);
