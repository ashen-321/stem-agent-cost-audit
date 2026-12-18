// What does the consensus pattern report when the members that answer do not agree? The pattern counts the votes of the
// members that respond and reports success if the largest share is at least the threshold (one half by default).
// Members here are small HTTP servers that serve an agent card and answer a task with a fixed letter; a member that
// is "down" is stopped after its card was fetched. No model is called. The pattern and the proxy are the system's own.
//
// usage: node probe_consensus_split.mjs <clone> <out.jsonl> [--label as_released]
import http from "node:http";
import { loadStem, appendJsonl } from "./lib.mjs";

for (const k of ["AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "ANTHROPIC_API_KEY"]) delete process.env[k];
const args = process.argv.slice(2);
const [clone, outFile] = args;
const LABEL = args.includes("--label") ? args[args.indexOf("--label") + 1] : "as_released";
const stem = await loadStem(clone);
const { AgentProxy, ConsensusPattern } = stem.caller;

function startMember(port, name, letter) {
  const sockets = new Set();
  const server = http.createServer((req, res) => {
    if (req.method === "GET" && req.url === "/.well-known/agent.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ name, description: "member", version: "0.0.1", skills: [] }));
      return;
    }
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      let id = null;
      try { id = JSON.parse(body).id; } catch { /* ignore */ }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id, result: { taskId: "t", status: "completed", content: `ANSWER: ${letter}`, artifacts: [], metadata: {} } }));
    });
  });
  server.on("connection", (s) => { sockets.add(s); s.on("close", () => sockets.delete(s)); });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () => resolve({
    stop: () => new Promise((r) => { for (const s of sockets) s.destroy(); server.close(() => r()); }),
  })));
}

// members of each case: a letter is the answer of a member that responds, "-" is a member that is down
const CASES = [["A", "A", "A"], ["A", "A", "B"], ["A", "B", "C"], ["A", "B", "-"], ["B", "A", "-"], ["A", "-", "-"], ["A", "B"], ["-", "-", "-"]];
const vote = (res) => (typeof res?.content === "string" ? res.content.replace("ANSWER: ", "") : "none");
let port = 19100;
for (const members of CASES) {
  const servers = [], proxies = [];
  for (const [i, m] of members.entries()) {
    const srv = await startMember(port, `member-${i + 1}`, m === "-" ? "X" : m);
    const proxy = new AgentProxy({ endpoint: `http://127.0.0.1:${port}` });
    await proxy.discover();
    if (m === "-") await srv.stop(); else servers.push(srv);
    proxies.push(proxy);
    port += 1;
  }
  const t0 = performance.now();
  const out = await new ConsensusPattern(vote, { threshold: 0.5 }).execute("Which option is correct?", proxies);
  const rec = { ts: Date.now(), label: LABEL, members: members.join(""), responders: out.results.filter((r) => r.response).length, success: out.success,
    value: out.metadata?.consensusValue ?? null, votes: out.metadata?.votes ?? null, wall_ms: performance.now() - t0 };
  appendJsonl(outFile, rec);
  console.log(`${LABEL} members ${rec.members}: success ${rec.success}, value ${rec.value}, votes ${JSON.stringify(rec.votes)}, ${(rec.wall_ms / 1000).toFixed(1)} s`);
  for (const s of servers) await s.stop();
}
process.exit(0);
