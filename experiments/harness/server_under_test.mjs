// Server process for the communication-cost experiment (B1). It prints "READY <port>" when it listens.
// usage: node server_under_test.mjs <clone> <mode> <port>
//   mode = base           bare Express application with the same routes and canned replies (the floor)
//          stem           the gateway as the default entrypoint mounts it, agent with the no-op LLM client
//          stem_silent    the same with logging switched off
//          stem_hardened  the same as stem with API-key authentication, rate limiting, security headers,
//                         audit log and metrics switched on
import path from "node:path";
import { createRequire } from "node:module";
import { loadStem, buildAgent, startGateway } from "./lib.mjs";

const [clone, mode, portArg] = process.argv.slice(2);
const port = Number(portArg);

if (mode === "base") {
  const require = createRequire(path.join(path.resolve(clone), "packages/standard-interface/package.json"));
  const express = require("express");
  const app = express();
  app.use(express.json());
  const reply = {
    taskId: "00000000-0000-0000-0000-000000000000", status: "completed",
    content: 'Completed chain-of-thought analysis for "question" request.', artifacts: [],
    metadata: { strategy: "chain_of_thought", confidence: 0.875, stepsExecuted: 1 },
  };
  app.post("/api/v1/chat", (_req, res) => res.json(reply));
  app.post("/a2a", (req, res) => res.json({ jsonrpc: "2.0", id: req.body?.id ?? null, result: reply }));
  const sse = (_req, res) => {
    res.writeHead(200, { "Content-Type": "text/event-stream", "Cache-Control": "no-cache", Connection: "keep-alive" });
    for (let i = 0; i < 5; i++) res.write(`data: ${JSON.stringify({ type: "STEP", index: i })}\n\n`);
    res.write(`data: ${JSON.stringify(reply)}\n\n`);
    res.end();
  };
  app.post("/ag-ui", sse);
  app.post("/a2ui/render", sse);
  app.listen(port, "127.0.0.1", () => console.log(`READY ${port}`));
} else {
  const stem = await loadStem(clone);
  const built = await buildAgent(stem);
  const cfg = {};
  if (mode === "stem_silent") cfg.logLevel = "silent";
  if (mode === "stem_hardened") {
    cfg.auth = { enabled: true, apiKey: { keys: { "load-test-key": { id: "load-test", roles: ["user"], permissions: ["*"] } } } };
    cfg.rateLimit = { requestsPerMinute: 1e9, burst: 1e9 };
    cfg.securityHeaders = true;
    cfg.auditLog = true;
    cfg.metrics = true;
  }
  await startGateway(stem, built, port, cfg);
  console.log(`READY ${port}`);
}
