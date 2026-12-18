// B4. What one failing member does to a group. The collaboration patterns and the A2A client are the system's own,
// with their default settings (three retries, 500 ms initial backoff, no option set by the harness). Healthy members
// are real agents behind real gateways (no-op LLM client, so no model is called); the faulty member is a small HTTP
// server that serves a valid agent card and then misbehaves on POST /a2a in one of five ways.
//
// usage: node exp_fault.mjs <clone> <out.jsonl> [--label as_released] [--reps 3] [--stall-ms 6000] [--proxy-timeout-ms N]
//                           [--faults ok,down,http500,rpc_error,slow,stall]
//   --proxy-timeout-ms is passed to AgentProxy only if given (the repaired copy accepts it; the released code ignores it).
import http from "node:http";
import { loadStem, buildAgent, startGateway, appendJsonl } from "./lib.mjs";

const args = process.argv.slice(2);
const [clone, outFile] = args;
const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : dflt; };
const LABEL = opt("label", "as_released");
const REPS = Number(opt("reps", 3));
const STALL_MS = Number(opt("stall-ms", 6000));
const PROXY_TIMEOUT = opt("proxy-timeout-ms", null);
// No model is called here. The released orchestrator builds a model client when one of these variables is set, so
// they are cleared before an agent is built.
for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];
const stem = await loadStem(clone);
const { AgentProxy, ConsensusPattern, PipelinePattern, DelegationPattern } = stem.caller;

const OK_RESULT = (id) => ({ jsonrpc: "2.0", id, result: { taskId: "t", status: "completed", content: "ANSWER: A", artifacts: [], metadata: {} } });

/** A member that serves an agent card and handles POST /a2a according to `mode`. Counts the task requests it receives. */
function startStub(port, name, skills, mode) {
  const state = { mode, seen: 0, sockets: new Set() };
  const server = http.createServer((req, res) => {
    if (req.method === "GET" && req.url === "/.well-known/agent.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ name, description: "stub member", version: "0.0.1", skills: skills.map((s) => ({ id: s, name: s, description: s })) }));
      return;
    }
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      state.seen += 1;
      let id = null;
      try { id = JSON.parse(body).id; } catch { /* ignore */ }
      const send = (code, payload) => { res.writeHead(code, { "Content-Type": "application/json" }); res.end(JSON.stringify(payload)); };
      if (state.mode === "ok") send(200, OK_RESULT(id));
      else if (state.mode === "http500") send(500, { error: "internal" });
      else if (state.mode === "rpc_error") send(200, { jsonrpc: "2.0", id, error: { code: -32000, message: "task rejected" } });
      else if (state.mode === "slow") setTimeout(() => send(200, OK_RESULT(id)), 3000);
      else if (state.mode === "stall") setTimeout(() => req.socket.destroy(), STALL_MS);   // never answers; the connection drops after STALL_MS
    });
  });
  server.on("connection", (s) => { state.sockets.add(s); s.on("close", () => state.sockets.delete(s)); });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve({
    state, port,
    stop: () => new Promise((r) => { for (const s of state.sockets) s.destroy(); server.close(() => r()); }),
  })));
}

const proxyOpts = (port) => (PROXY_TIMEOUT ? { endpoint: `http://127.0.0.1:${port}`, timeoutMs: Number(PROXY_TIMEOUT) } : { endpoint: `http://127.0.0.1:${port}` });
async function proxyFor(port) { const p = new AgentProxy(proxyOpts(port)); await p.discover(); return p; }

// two healthy real agents
let port = 18800;
const healthy = [];
for (let i = 0; i < 2; i++) {
  const built = await buildAgent(stem);
  const gateway = await startGateway(stem, built, port, { logLevel: "silent" });
  healthy.push({ built, gateway, port, proxy: await proxyFor(port) });
  port += 1;
}

const vote = (res) => (typeof res?.content === "string" ? res.content : "none");
const FAULTS = opt("faults", "ok,down,http500,rpc_error,slow,stall").split(",");

for (const fault of FAULTS) {
  for (let rep = 0; rep < (fault === "stall" ? Math.min(REPS, 2) : REPS); rep++) {
    // the faulty member: its card is fetched while it is up; "down" then closes it
    const stub = await startStub(port, "faulty-member", ["gamma"], fault === "down" ? "ok" : fault);
    const faulty = await proxyFor(port);
    if (fault === "down") await stub.stop();
    const base = { ts: Date.now(), label: LABEL, fault, rep, proxy_timeout_ms: PROXY_TIMEOUT ? Number(PROXY_TIMEOUT) : null, stall_ms: fault === "stall" ? STALL_MS : null };

    // consensus of three: two healthy members and the faulty one
    let t0 = performance.now();
    let out = await new ConsensusPattern(vote, { threshold: 0.5 }).execute("Reply with ANSWER: A", [healthy[0].proxy, healthy[1].proxy, faulty]);
    appendJsonl(outFile, { ...base, pattern: "consensus_3", success: out.success, responders: out.results.filter((r) => r.response).length,
      wall_ms: performance.now() - t0, faulty_requests: stub.state.seen });

    // pipeline of two with the faulty member second, then first
    for (const [name, stages] of [["pipeline_faulty_last", [healthy[0].proxy, faulty]], ["pipeline_faulty_first", [faulty, healthy[0].proxy]]]) {
      const before = stub.state.seen;
      t0 = performance.now();
      out = await new PipelinePattern(stages.map((p) => ({ agentProxy: p }))).execute("Reply with ANSWER: A", []);
      appendJsonl(outFile, { ...base, pattern: name, success: out.success, stages_completed: out.metadata?.stagesCompleted ?? null,
        responders: out.results.filter((r) => r.response).length, wall_ms: performance.now() - t0, faulty_requests: stub.state.seen - before });
    }

    // delegation of three subtasks by capability: two healthy stub members that advertise skills, and the faulty one
    const a = await startStub(port + 1, "member-alpha", ["alpha"], "ok");
    const b = await startStub(port + 2, "member-beta", ["beta"], "ok");
    const pa = await proxyFor(port + 1), pb = await proxyFor(port + 2);
    const before = stub.state.seen;
    t0 = performance.now();
    out = await new DelegationPattern(
      () => ["alpha", "beta", "gamma"].map((c) => ({ id: c, content: `subtask ${c}`, requiredCapability: c })),
      (results) => results.map((r) => r.agentId).join(","),
    ).execute("three subtasks", [pa, pb, faulty]);
    appendJsonl(outFile, { ...base, pattern: "delegation_3", success: out.success, responders: out.results.filter((r) => r.response).length,
      wall_ms: performance.now() - t0, faulty_requests: stub.state.seen - before, alpha_requests: a.state.seen, beta_requests: b.state.seen });
    await a.stop(); await b.stop();
    if (fault !== "down") await stub.stop();
    port += 3;
    console.log(`${LABEL} ${fault} rep ${rep} done`);
  }
}

// Routing by capability with real agents: their cards list no skills, so every subtask goes to the first agent.
{
  const counts = [0, 0];
  const proxies = healthy.map((h, i) => {
    const send = h.proxy.sendTask.bind(h.proxy);
    h.proxy.sendTask = async (...x) => { counts[i] += 1; return send(...x); };
    return h.proxy;
  });
  const out = await new DelegationPattern(
    () => ["legal", "finance", "healthcare"].map((c) => ({ id: c, content: `question about ${c}`, requiredCapability: c })),
    () => "",
  ).execute("three subtasks", proxies);
  appendJsonl(outFile, { ts: Date.now(), label: LABEL, pattern: "delegation_real_agents", fault: "none", success: out.success,
    card_skills: healthy.map((h) => h.proxy.getCapabilities().length), tasks_per_agent: counts });
  console.log(`${LABEL} delegation with real agents: card skills ${healthy.map((h) => h.proxy.getCapabilities().length)}, tasks per agent ${counts}`);
}

for (const h of healthy) { await h.gateway.stop(); await h.built.agent.shutdown(); }
process.exit(0);
