// Shared helpers for the experiment harness. Nothing here changes the system under test:
// the packages are loaded from a built clone of the repository, whose path is passed in.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

export async function loadStem(cloneDir) {
  const root = path.resolve(cloneDir);
  const imp = (p) => import(pathToFileURL(path.join(root, p)).href);
  const [core, mem, mcp, gw, caller, personaLoader] = await Promise.all([
    imp("packages/agent-core/dist/index.js"),
    imp("packages/memory-system/dist/index.js"),
    imp("packages/mcp-integration/dist/index.js"),
    imp("packages/standard-interface/dist/index.js"),
    imp("packages/caller-layer/dist/index.js"),
    imp("dist/persona-loader.js"),
  ]);
  return { root, core, mem, mcp, gw, caller, personaLoader };
}

/** One agent with in-memory stores, as the default entrypoint builds it (src/server.ts), plus an optional LLM client.
 *  The configuration schema takes its defaults from the environment when the module is loaded, so per-agent settings
 *  (models, cost limits) are passed to the parser explicitly as `configOverrides`, e.g. { agent: { llm: {...} } }. */
export async function buildAgent(stem, { personaPath, llmClient, configOverrides, registerSkills = true } = {}) {
  const { core, mem, mcp, personaLoader } = stem;
  const config = core.AgentCoreConfigSchema.parse(configOverrides ?? {});

  const emb = new mem.NoOpEmbeddingProvider();
  const memoryManager = new mem.MemoryManager({
    episodic: new mem.EpisodicMemory(new mem.InMemoryEpisodicStore(), emb),
    semantic: new mem.SemanticMemory(new mem.InMemorySemanticStore(), emb),
    procedural: new mem.ProceduralMemory(new mem.InMemoryProceduralStore(), emb),
    userContext: new mem.UserContextManager(new mem.InMemoryUserContextStore()),
  });
  const mcpManager = new mcp.MCPManager({ configs: [], serverFactory: async () => { throw new Error("no MCP servers in this experiment"); } });
  const persona = personaPath ? personaLoader.loadPersona(personaPath) : undefined;
  const agent = llmClient
    ? new core.StemAgent(config, mcpManager, memoryManager, persona, llmClient)   // needs the injection point (stem-agent-llm)
    : new core.StemAgent(config, mcpManager, memoryManager, persona);
  await agent.initialize();
  let registeredSkills = [];
  // src/server.ts registers the persona's starter skills; an experiment can leave them out (registerSkills = false).
  if (persona && registerSkills) registeredSkills = await personaLoader.registerPersonaDomainSkills(persona, agent.getSkillManager());
  return { agent, config, memoryManager, mcpManager, persona, registeredSkills };
}

export async function startGateway(stem, built, port, gatewayConfig = {}) {
  const gateway = new stem.gw.Gateway(built.agent, {
    host: "127.0.0.1", port, mcpManager: built.mcpManager, memoryManager: built.memoryManager, ...gatewayConfig,
  });
  await gateway.start();
  return gateway;
}

export function percentile(sorted, p) {
  if (sorted.length === 0) return NaN;
  const i = (sorted.length - 1) * p;
  const lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

export function summarize(latenciesMs) {
  const s = [...latenciesMs].sort((a, b) => a - b);
  const mean = s.reduce((a, b) => a + b, 0) / Math.max(s.length, 1);
  return { n: s.length, mean, p50: percentile(s, 0.5), p95: percentile(s, 0.95), p99: percentile(s, 0.99), max: s[s.length - 1] };
}

export function appendJsonl(file, obj) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.appendFileSync(file, JSON.stringify(obj) + "\n");
}

export function readJsonl(file) {
  if (!fs.existsSync(file)) return [];
  return fs.readFileSync(file, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
