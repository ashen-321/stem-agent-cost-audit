// Exploration only: start one agent in-process with the no-op LLM client, mount the gateway on a local port,
// and send one task over A2A, to see the shapes that the harness has to handle.
// usage: node explore_shapes.mjs <path-to-stem-agent-clone>
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = path.resolve(process.argv[2]);
const imp = (p) => import(pathToFileURL(path.join(root, p)).href);
const core = await imp("packages/agent-core/dist/index.js");
const mem = await imp("packages/memory-system/dist/index.js");
const mcp = await imp("packages/mcp-integration/dist/index.js");
const gw = await imp("packages/standard-interface/dist/index.js");
const caller = await imp("packages/caller-layer/dist/index.js");

console.log("agent-core exports:", Object.keys(core).join(", "));
console.log("standard-interface exports:", Object.keys(gw).join(", "));
console.log("caller-layer exports:", Object.keys(caller).join(", "));

const config = core.AgentCoreConfigSchema.parse({});
console.log("llm config:", JSON.stringify(config.agent.llm));
console.log("server config:", JSON.stringify(config.agent.server), "cost:", JSON.stringify(config.agent.cost));
const emb = new mem.NoOpEmbeddingProvider();
const memoryManager = new mem.MemoryManager({
  episodic: new mem.EpisodicMemory(new mem.InMemoryEpisodicStore(), emb),
  semantic: new mem.SemanticMemory(new mem.InMemorySemanticStore(), emb),
  procedural: new mem.ProceduralMemory(new mem.InMemoryProceduralStore(), emb),
  userContext: new mem.UserContextManager(new mem.InMemoryUserContextStore()),
});
const mcpManager = new mcp.MCPManager({ configs: [], serverFactory: async () => { throw new Error("no servers"); } });
const agent = new core.StemAgent(config, mcpManager, memoryManager);
await agent.initialize();
const gateway = new gw.Gateway(agent, { host: "127.0.0.1", port: 18080, mcpManager, memoryManager });
await gateway.start();

const proxy = new caller.AgentProxy({ endpoint: "http://127.0.0.1:18080", maxRetries: 0 });
const card = await proxy.discover();
console.log("agent card:", JSON.stringify(card).slice(0, 600));
const t0 = performance.now();
const res = await proxy.sendTask("What is 17 * 23? Answer with the number only.");
console.log("latency ms:", (performance.now() - t0).toFixed(1));
console.log("response keys:", Object.keys(res));
console.log("response:", JSON.stringify(res).slice(0, 1500));
await gateway.stop();
await agent.shutdown();
process.exit(0);
