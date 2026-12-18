// B1. Communication cost: what the gateway adds to a request when no model is called.
// A closed-loop load generator drives one server process per cell (mode, protocol, concurrency, run), so that
// in-memory state never carries over between cells. Latency is measured at the client, per request.
//
// usage: node exp_overhead.mjs <clone> <out.jsonl> [--requests 3000] [--warmup 300] [--runs 5]
//                              [--modes base,stem,stem_silent,stem_hardened] [--conc 1,8,32,128]
//                              [--protocols rest,a2a,agui,a2ui]
import http from "node:http";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { appendJsonl, readJsonl, summarize, sleep } from "./lib.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const [clone, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const REQUESTS = Number(opt("requests", 3000));
const WARMUP = Number(opt("warmup", 300));
// No model is called here: the released orchestrator builds a model client when one of these variables is set.
for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];
const RUNS = Number(opt("runs", 5));
const MODES = opt("modes", "base,stem,stem_silent,stem_hardened").split(",");
const CONC = opt("conc", "1,8,32,128").split(",").map(Number);
const PROTOCOLS = opt("protocols", "rest,a2a,agui,a2ui").split(",");
const MESSAGE = "Summarize the status of the nightly build and list any failing jobs.";

const REQUEST = {
  rest: () => ({ path: "/api/v1/chat", body: { message: MESSAGE, callerId: "load-test" } }),
  a2a: () => ({ path: "/a2a", body: { jsonrpc: "2.0", id: randomUUID(), method: "tasks/send", params: { message: { content: MESSAGE } } } }),
  agui: () => ({ path: "/ag-ui", body: { message: MESSAGE } }),
  a2ui: () => ({ path: "/a2ui/render", body: { message: MESSAGE } }),
};

function startServer(mode, port) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [path.join(here, "server_under_test.mjs"), clone, mode, String(port)], {
      stdio: ["ignore", "pipe", "ignore"], env: { ...process.env, NODE_ENV: "production" },
    });
    let buf = "";
    const timer = setTimeout(() => { child.kill("SIGKILL"); reject(new Error(`server ${mode} did not start`)); }, 30000);
    child.stdout.on("data", (d) => {
      buf += d.toString();
      if (buf.includes("READY")) { clearTimeout(timer); child.stdout.removeAllListeners("data"); child.stdout.resume(); resolve(child); }
    });
    child.on("exit", (code) => { if (!buf.includes("READY")) { clearTimeout(timer); reject(new Error(`server exited ${code}`)); } });
  });
}

function oneRequest(agent, port, protocol, hardened) {
  const { path: p, body } = REQUEST[protocol]();
  const payload = JSON.stringify(body);
  const headers = { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) };
  if (hardened) headers["X-API-Key"] = "load-test-key";
  return new Promise((resolve) => {
    const t0 = process.hrtime.bigint();
    const req = http.request({ host: "127.0.0.1", port, path: p, method: "POST", headers, agent }, (res) => {
      let bytes = 0;
      res.on("data", (c) => { bytes += c.length; });
      res.on("end", () => resolve({ ms: Number(process.hrtime.bigint() - t0) / 1e6, status: res.statusCode, bytes }));
    });
    req.on("error", (err) => resolve({ ms: Number(process.hrtime.bigint() - t0) / 1e6, status: 0, bytes: 0, error: String(err.message) }));
    req.end(payload);
  });
}

async function drive(port, protocol, conc, total, hardened) {
  const agent = new http.Agent({ keepAlive: true, maxSockets: conc });
  const out = [];
  let sent = 0;
  const worker = async () => {
    while (sent < total) { sent += 1; out.push(await oneRequest(agent, port, protocol, hardened)); }
  };
  const t0 = performance.now();
  await Promise.all(Array.from({ length: conc }, worker));
  const wall = performance.now() - t0;
  agent.destroy();
  return { out, wall };
}

const done = new Set(readJsonl(outFile).map((r) => `${r.mode}|${r.protocol}|${r.conc}|${r.run}`));
let port = 19000;
for (let run = 0; run < RUNS; run++) {
  for (const mode of MODES) {
    for (const protocol of PROTOCOLS) {
      for (const conc of CONC) {
        const key = `${mode}|${protocol}|${conc}|${run}`;
        if (done.has(key)) continue;
        port += 1;
        const child = await startServer(mode, port);
        const hardened = mode === "stem_hardened";
        await drive(port, protocol, Math.min(conc, 8), WARMUP, hardened);
        const { out, wall } = await drive(port, protocol, conc, REQUESTS, hardened);
        child.kill("SIGTERM");
        await sleep(150);
        const ok = out.filter((r) => r.status === 200);
        const rec = {
          mode, protocol, conc, run, warmup: WARMUP, requests: out.length, ok: ok.length, wall_ms: wall, rps: (1000 * out.length) / wall,
          bytes_mean: ok.reduce((a, r) => a + r.bytes, 0) / Math.max(ok.length, 1), ...summarize(ok.map((r) => r.ms)),
        };
        appendJsonl(outFile, rec);
        console.log(`${key.padEnd(34)} ok ${ok.length}/${out.length}  p50 ${rec.p50.toFixed(2)}  p95 ${rec.p95.toFixed(2)}  p99 ${rec.p99.toFixed(2)} ms  ${rec.rps.toFixed(0)} rps`);
      }
    }
  }
}
console.log("done");
