// B1b. Does the cost of a request grow with the number of requests an agent has served?
// One agent as the default entrypoint builds it (in-memory stores, no-op LLM client, no HTTP), driven in-process.
// The time spent inside the memory manager and inside skill crystallization is accumulated separately, to show where
// the growth comes from.
//
// usage: node probe_drift.mjs <clone> <out.jsonl> [--requests 4000] [--window 250] [--reps 3] [--label as_released]
import { randomUUID } from "node:crypto";
import { loadStem, buildAgent, appendJsonl } from "./lib.mjs";

const args = process.argv.slice(2);
const [clone, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const N = Number(opt("requests", 4000)), W = Number(opt("window", 250)), REPS = Number(opt("reps", 3));
const LABEL = opt("label", "as_released");
// No model is called here: the released orchestrator builds a model client when one of these variables is set.
for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];
const stem = await loadStem(clone);

function instrument(obj, acc, key) {
  let proto = obj;
  const seen = new Set();
  while (proto && proto !== Object.prototype) {
    for (const name of Object.getOwnPropertyNames(proto)) {
      if (name === "constructor" || seen.has(name) || typeof obj[name] !== "function") continue;
      seen.add(name);
      const fn = obj[name].bind(obj);
      obj[name] = (...a) => {
        const t0 = process.hrtime.bigint();
        const done = () => { acc[key] = (acc[key] ?? 0) + Number(process.hrtime.bigint() - t0) / 1e6; acc[`${key}.${name}`] = (acc[`${key}.${name}`] ?? 0) + Number(process.hrtime.bigint() - t0) / 1e6; };
        let out;
        try { out = fn(...a); } catch (e) { done(); throw e; }
        if (out && typeof out.then === "function") return out.then((v) => { done(); return v; }, (e) => { done(); throw e; });
        done();
        return out;
      };
    }
    proto = Object.getPrototypeOf(proto);
  }
}

for (const path of ["process", "stream"]) {
  for (let rep = 0; rep < REPS; rep++) {
    const built = await buildAgent(stem);
    const acc = {};
    instrument(built.memoryManager, acc, "memory");
    const sm = built.agent.getSkillManager();
    const crystallize = sm.tryCrystallize.bind(sm);
    sm.tryCrystallize = async (...a) => { const t0 = process.hrtime.bigint(); try { return await crystallize(...a); } finally { acc.crystallize = (acc.crystallize ?? 0) + Number(process.hrtime.bigint() - t0) / 1e6; } };
    let total = 0;
    for (let i = 0; i < N; i++) {
      const msg = { id: randomUUID(), role: "user", content: `Summarize the status of build ${i % 7} and list failing jobs.`, callerId: "probe", timestamp: Date.now() };
      const t0 = process.hrtime.bigint();
      if (path === "process") await built.agent.process(randomUUID(), msg);
      else for await (const _ of built.agent.stream(randomUUID(), msg)) { /* drain */ }
      total += Number(process.hrtime.bigint() - t0) / 1e6;
      if ((i + 1) % W === 0) {
        await new Promise((r) => setTimeout(r, 5));     // let un-awaited learning work finish inside its window
        const top = Object.entries(acc).filter(([k]) => k.includes(".")).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => [k, v / W]);
        appendJsonl(outFile, { ts: Date.now(), label: LABEL, path, rep, served: i + 1, window: W, ms_per_request: total / W,
          memory_ms: (acc.memory ?? 0) / W, crystallize_ms: (acc.crystallize ?? 0) / W, top_memory_methods: top });
        total = 0;
        for (const k of Object.keys(acc)) delete acc[k];
      }
    }
    await built.agent.shutdown();
    console.log(`${LABEL} ${path} rep ${rep} done`);
  }
}
process.exit(0);
