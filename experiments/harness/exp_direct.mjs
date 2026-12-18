// Direct baseline for B2: the same question sent in one call to the same main model, with the system prompt that the
// pipeline's answer call uses and no temperature setting (as in that call), but without the agent around it.
// Comparing it with the single-agent results shows what the pipeline around the answer call costs and changes.
//
// usage: node exp_direct.mjs <patched-clone> <questions.jsonl> <out.jsonl> [--vendors claude,gpt,kimi] [--conc 3]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, readJsonl, appendJsonl } from "./lib.mjs";
import { makeClient, loadPrices, extractAnswer, ANSWER_SYSTEM, VENDORS } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, qFile, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const VEND = opt("vendors", "claude,gpt,kimi").split(",");
const CONC = Number(opt("conc", 3));
const questions = readJsonl(qFile);
const prices = loadPrices(path.join(here, "prices.json"));
const done = new Set(readJsonl(outFile).filter((r) => !r.error).map((r) => `${r.vendor}|${r.qid}`));
const stem = await loadStem(clone);

async function runVendor(vendor) {
  let last = null;
  const client = makeClient(stem, { vendor, prices, onRecord: (rec) => { last = rec; } });
  const todo = questions.filter((q) => !done.has(`${vendor}|${q.qid}`));
  let next = 0, finished = 0;
  const worker = async () => {
    // one client per worker would be needed to pair records with calls under concurrency; the result carries what we need
    while (next < todo.length) {
      const q = todo[next++];
      const t0 = performance.now();
      let rec;
      try {
        const res = await client.inner.chat([{ role: "system", content: ANSWER_SYSTEM }, { role: "user", content: q.prompt }]);
        rec = { answer: extractAnswer(res.content), chars: res.content.length, tail: res.content.slice(-160), in: res.inputTokens, out: res.outputTokens, usd: res.costUsd, model: res.model };
      } catch (err) { rec = { error: String(err?.message ?? err).slice(0, 300) }; }
      appendJsonl(outFile, { ts: Date.now(), vendor, model: VENDORS[vendor].main, qid: q.qid, domain: q.domain, gold: q.answer, ms: performance.now() - t0, ...rec });
      finished += 1;
      if (finished % 40 === 0 || finished === todo.length) console.log(`[direct ${vendor}] ${finished}/${todo.length}`);
    }
  };
  await Promise.all(Array.from({ length: CONC }, worker));
  void last;
}

await Promise.all(VEND.map(runVendor));
console.log("done");
process.exit(0);
