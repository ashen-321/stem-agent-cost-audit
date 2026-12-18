// Cross-talk probe: does an agent that receives several requests at the same time answer each one with its own
// content? Every task asks for a different code word; a reply that carries another task's code word answered the
// wrong request. One agent, real model calls (a small model for every phase, to keep the probe cheap).
//
// usage: node exp_race.mjs <clone-with-llm-client> <out.jsonl> [--n 120] [--conc 1,2,4,8] [--label as_released]
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadStem, appendJsonl } from "./lib.mjs";
import { makeAgent, loadPrices, replyText } from "./agents.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const N = Number(opt("n", 120));
const CONCS = opt("conc", "1,2,4,8").split(",").map(Number);
const LABEL = opt("label", "as_released");
const prices = loadPrices(path.join(here, "prices.json"));
const stem = await loadStem(clone);

let port = 18700;
for (const conc of CONCS) {
  const a = await makeAgent(stem, { id: `race-c${conc}`, vendor: "haiku", port: port++, prices });
  const codes = Array.from({ length: N }, (_, i) => `ZEBRA-${conc}-${String(i).padStart(4, "0")}`);
  const outcome = { own: 0, other: 0, none: 0, failed: 0 };
  let next = 0;
  const worker = async () => {
    while (next < N) {
      const i = next++;
      let text = "";
      try { text = replyText(await a.proxy.sendTask(`What is the code word in this message? The code word is ${codes[i]}. Reply with the code word only.`)); }
      catch { outcome.failed += 1; continue; }
      const found = text.match(/ZEBRA-\d+-\d{4}/g) ?? [];
      if (found.includes(codes[i])) outcome.own += 1;
      else if (found.length > 0) outcome.other += 1;
      else outcome.none += 1;
    }
  };
  const t0 = performance.now();
  await Promise.all(Array.from({ length: conc }, worker));
  const rec = { ts: Date.now(), label: LABEL, conc, n: N, ...outcome, wall_s: (performance.now() - t0) / 1000, calls: a.stats.calls, usd: a.stats.costUsd };
  appendJsonl(outFile, rec);
  console.log(JSON.stringify(rec));
  await a.stop();
}
process.exit(0);
