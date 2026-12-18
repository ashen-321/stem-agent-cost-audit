// What does a model return for the prompt of the reasoning phase? In the main run, most reasoning calls of the
// Claude configuration reported zero output tokens. This probe sends the chain-of-thought prompt of the reasoning
// engine (packages/agent-core/src/reasoning/reasoning-engine.ts, llmChainOfThought) to the main model of each
// configuration through the raw Converse interface and records the stop reason, the usage, the text, and whether the
// engine could use the reply (it parses the text as JSON and requires a list of steps and a conclusion).
//
// usage: node probe_reasoning_reply.mjs <clone> <out.jsonl> [--n 5] [--models id1,id2]
//   --models replaces the main models of the three configurations by the given model identifiers, for example the
//   identifiers that the configuration of the system names by default.
import path from "node:path";
import { createRequire } from "node:module";
import { appendJsonl } from "./lib.mjs";
import { VENDORS } from "./agents.mjs";

const args = process.argv.slice(2);
const [clone, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const N = Number(opt("n", 5));
const require = createRequire(path.join(path.resolve(clone), "packages", "agent-core", "package.json"));
const { BedrockRuntimeClient, ConverseCommand } = require("@aws-sdk/client-bedrock-runtime");
const client = new BedrockRuntimeClient({ region: "us-east-1" });

const SYSTEM = "Think step by step about the user's request. Return JSON: {\"steps\": [{\"stepId\": number, \"thought\": string, \"confidence\": number}], \"conclusion\": string}";
const USERS = ["Intent: question. Complexity: medium. Entities: ", "Intent: question. Complexity: complex. Entities: MMLU(benchmark), option A(choice)"];

const TARGETS = opt("models", null) ? opt("models", "").split(",").map((id) => ["given", id]) : ["claude", "gpt", "kimi"].map((v) => [v, VENDORS[v].main]);
for (const [vendor, modelId] of TARGETS) {
  for (const user of USERS) {
    for (let i = 0; i < N; i++) {
      for (const withTemperature of [true, false]) {
        const input = { modelId, system: [{ text: SYSTEM }], messages: [{ role: "user", content: [{ text: user }] }],
          inferenceConfig: { maxTokens: 4096, ...(withTemperature ? { temperature: 0.3 } : {}) } };
        let rec;
        try {
          const out = await client.send(new ConverseCommand(input));
          const blocks = out.output?.message?.content ?? [];
          const text = blocks.map((b) => b.text ?? "").join("");
          // the test that the reasoning engine applies to the reply before it uses it (llmChainOfThought)
          let usable = false;
          try { const parsed = JSON.parse(text); usable = Array.isArray(parsed.steps) && Boolean(parsed.conclusion); } catch { usable = false; }
          rec = { stopReason: out.stopReason, usage: out.usage, block_types: blocks.map((b) => Object.keys(b)[0]), text_chars: text.length,
            usable_by_engine: usable, fenced: text.trimStart().startsWith("```"), text };
        } catch (e) {
          rec = { error: `${e?.name}: ${String(e?.message ?? e).slice(0, 200)}` };
        }
        appendJsonl(outFile, { ts: Date.now(), vendor, model: modelId, user, with_temperature: withTemperature, ...rec });
        console.log(vendor, withTemperature ? "temp" : "no-temp", JSON.stringify(rec).slice(0, 260));
      }
    }
  }
}
