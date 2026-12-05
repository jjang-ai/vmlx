import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

const hoisted = vi.hoisted(() => {
  const settings = new Map<string, string>();
  const sessions = new Map<string, any>();
  const startCalls: any[] = [];
  const stopCalls: any[] = [];
  const wakeCalls: any[] = [];
  const waitCalls: any[] = [];
  let transitionChain: Promise<void> = Promise.resolve();
  let transitionDepth = 0;

  return {
    settings,
    sessions,
    startCalls,
    stopCalls,
    wakeCalls,
    waitCalls,
    reset() {
      settings.clear();
      sessions.clear();
      startCalls.length = 0;
      stopCalls.length = 0;
      wakeCalls.length = 0;
      waitCalls.length = 0;
      transitionChain = Promise.resolve();
      transitionDepth = 0;
    },
    db: {
      getSetting: vi.fn((k: string) => settings.get(k)),
      setSetting: vi.fn((k: string, v: string) => {
        settings.set(k, v);
      }),
      getSessions: vi.fn(() => Array.from(sessions.values())),
      getSession: vi.fn((id: string) => sessions.get(id)),
      updateSession: vi.fn((id: string, patch: any) => {
        const cur = sessions.get(id);
        if (cur) sessions.set(id, { ...cur, ...patch });
      }),
    },
    sessionManager: {
      touchSession: vi.fn(),
      preflightSessionStart: vi.fn(async () => {}),
      stopUntrackedLocalEnginesForSingleModel: vi.fn(async () => {}),
      waitForSessionLifecycleSettled: vi.fn(async (id: string) => {
        waitCalls.push(id);
        const s = sessions.get(id);
        if (s) s.status = "running";
        return "running";
      }),
      withSingleModelTransition: vi.fn(async <T>(fn: () => Promise<T>): Promise<T> => {
        if (transitionDepth > 0) return fn();
        const prev = transitionChain.catch(() => {});
        let release!: () => void;
        const cur = new Promise<void>((r) => {
          release = r;
        });
        transitionChain = prev.then(() => cur);
        await prev;
        transitionDepth += 1;
        try {
          return await fn();
        } finally {
          transitionDepth -= 1;
          release();
        }
      }),
      startSession: vi.fn(async (id: string, opts?: any) => {
        startCalls.push({ id, opts });
        const s = sessions.get(id);
        if (s) s.status = "running";
      }),
      stopSession: vi.fn(async (id: string) => {
        stopCalls.push(id);
        const s = sessions.get(id);
        if (s) s.status = "stopped";
      }),
      wakeSession: vi.fn(async (id: string) => {
        wakeCalls.push(id);
        const s = sessions.get(id);
        if (s) s.status = "running";
        return { success: true };
      }),
    },
  };
});

vi.mock("../src/main/database", () => ({ db: hoisted.db }));
vi.mock("../src/main/sessions", () => ({ sessionManager: hoisted.sessionManager }));
vi.mock("../src/main/model-config-registry", () => ({
  detectModelConfigFromDir: vi.fn((modelPath: string) => {
    if (modelPath.includes("vl-model")) {
      return {
        family: "qwen4-exp",
        isMultimodal: true,
        supportsThinking: true,
        toolParser: "qwen3_coder",
        reasoningParser: "qwen3",
        runtimeModalities: ["text", "vision", "video"],
        maxContextLength: 262144,
      };
    }
    return {
      family: "qwen3",
      isMultimodal: false,
      supportsThinking: true,
      maxContextLength: 32768,
    };
  }),
  resolveEffectiveModelFamily: vi.fn((_path: string, family?: string) => family || "qwen3"),
}));

import { ApiGateway } from "../src/main/api-gateway";
import { GATEWAY_SINGLE_MODEL_MODE_KEY } from "../src/shared/gatewaySettingsKeys";

function makeSession(overrides: Record<string, any>) {
  const { config, pendingConfig, ...rest } = overrides;
  return {
    id: overrides.id,
    modelPath: overrides.modelPath ?? `/models/${overrides.modelName || overrides.id}`,
    modelName: overrides.modelName ?? overrides.id,
    host: "127.0.0.1",
    port: overrides.port ?? 18000,
    status: overrides.status ?? "stopped",
    type: overrides.type ?? "local",
    createdAt: 1700000000000,
    ...rest,
    config: typeof config === "string" ? config : JSON.stringify(config ?? {}),
    ...(pendingConfig !== undefined
      ? {
          pendingConfig:
            typeof pendingConfig === "string" ? pendingConfig : JSON.stringify(pendingConfig),
        }
      : {}),
  };
}

async function startMockBackend(
  handler: (req: any, res: any, body: string) => void,
): Promise<{ server: Server; port: number }> {
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => handler(req, res, Buffer.concat(chunks).toString("utf8")));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return { server, port: (server.address() as AddressInfo).port };
}

async function getFreePort(): Promise<number> {
  const srv = createServer();
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const port = (srv.address() as AddressInfo).port;
  await new Promise<void>((resolve) => srv.close(() => resolve()));
  return port;
}

describe("ApiGateway Smart-Swap & Gateway Parity Integration (Bugs #1-#20)", () => {
  let gateway: ApiGateway;
  const backends: Server[] = [];

  beforeEach(async () => {
    hoisted.reset();
    vi.clearAllMocks();
    hoisted.settings.set(GATEWAY_SINGLE_MODEL_MODE_KEY, "true");
    gateway = new ApiGateway();
    const port = await getFreePort();
    await gateway.start(port, "127.0.0.1");
  });

  afterEach(async () => {
    await gateway.stop();
    await Promise.all(
      backends.splice(0).map((s) => new Promise<void>((r) => s.close(() => r()))),
    );
  });

  it("Bug #5: /v1/messages auto-switches models, accepts x-api-key, forwards Bearer, and returns Anthropic error envelopes", async () => {
    const seenHeaders: Record<string, string | string[] | undefined>[] = [];
    const backendB = await startMockBackend((req, res) => {
      seenHeaders.push(req.headers);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          id: "msg_1",
          type: "message",
          role: "assistant",
          content: [{ type: "text", text: "hello from B" }],
        }),
      );
    });
    backends.push(backendB.server);

    hoisted.sessions.set(
      "model-a",
      makeSession({
        id: "model-a",
        modelName: "model-a",
        port: 19001,
        status: "running",
        config: { servedModelName: "model-a" },
      }),
    );
    hoisted.sessions.set(
      "model-b",
      makeSession({
        id: "model-b",
        modelName: "model-b",
        port: backendB.port,
        status: "stopped",
        config: { servedModelName: "model-b", apiKey: "secret-anthropic-key" },
      }),
    );

    const base = `http://127.0.0.1:${gateway.activePort}`;

    // Wrong auth returns Anthropic-formatted 401 envelope
    const unauth = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-api-key": "wrong-key" },
      body: JSON.stringify({ model: "model-b", max_tokens: 16, messages: [{ role: "user", content: "hi" }] }),
    });
    expect(unauth.status).toBe(401);
    const unauthJson = await unauth.json();
    expect(unauthJson.type).toBe("error");
    expect(unauthJson.error?.type).toBe("authentication_error");

    // Valid x-api-key unloads model-a, starts model-b, and forwards Authorization: Bearer
    const ok = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": "secret-anthropic-key",
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({ model: "model-b", max_tokens: 16, messages: [{ role: "user", content: "hi" }] }),
    });
    expect(ok.status).toBe(200);
    const okJson = await ok.json();
    expect(okJson.content?.[0]?.text).toBe("hello from B");
    expect(hoisted.stopCalls).toEqual(["model-a"]);
    expect(hoisted.startCalls.map((c) => c.id)).toEqual(["model-b"]);
    expect(seenHeaders[0]?.authorization).toBe("Bearer secret-anthropic-key");
  });

  it("Bug #3: drains an active in-flight stream on Model A before unloading Model A for Model B", async () => {
    let releaseStreamA!: () => void;
    let streamAStarted!: () => void;
    const streamAStartedPromise = new Promise<void>((r) => {
      streamAStarted = r;
    });
    let streamAFinishedBeforeStop = false;

    const backendA = await startMockBackend((_req, res) => {
      res.writeHead(200, { "Content-Type": "text/event-stream" });
      res.write('data: {"choices":[{"delta":{"content":"part1"}}]}\n\n');
      streamAStarted();
      new Promise<void>((r) => {
        releaseStreamA = r;
      }).then(() => {
        res.write('data: {"choices":[{"delta":{"content":"part2"}}]}\n\ndata: [DONE]\n\n');
        res.end();
      });
    });
    const backendB = await startMockBackend((_req, res) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ choices: [{ message: { content: "from-B" } }] }));
    });
    backends.push(backendA.server, backendB.server);

    hoisted.sessions.set(
      "model-a",
      makeSession({ id: "model-a", modelName: "model-a", port: backendA.port, status: "running" }),
    );
    hoisted.sessions.set(
      "model-b",
      makeSession({ id: "model-b", modelName: "model-b", port: backendB.port, status: "stopped" }),
    );

    let streamAClosed = false;
    hoisted.sessionManager.stopSession.mockImplementationOnce(async (id: string) => {
      streamAFinishedBeforeStop = streamAClosed;
      hoisted.stopCalls.push(id);
      hoisted.sessions.get(id).status = "stopped";
    });

    const base = `http://127.0.0.1:${gateway.activePort}`;
    const reqA = fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "model-a", stream: true, messages: [{ role: "user", content: "a" }] }),
    }).then(async (r) => {
      const txt = await r.text();
      streamAClosed = true;
      return txt;
    });

    await streamAStartedPromise;
    // Kick off swap to Model B while Model A's stream is still active
    const reqB = fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "model-b", stream: false, messages: [{ role: "user", content: "b" }] }),
    });

    // Give B's swap loop a moment to enter drain wait, confirm A was NOT killed yet
    await new Promise((r) => setTimeout(r, 120));
    expect(hoisted.stopCalls).toEqual([]);

    // Finish stream A; B should now unload A and complete
    releaseStreamA();
    const [textA, resB] = await Promise.all([reqA, reqB]);
    expect(textA).toContain("part2");
    expect(resB.status).toBe(200);
    expect((await resB.json()).choices[0].message.content).toBe("from-B");
    expect(streamAFinishedBeforeStop).toBe(true);
    expect(hoisted.stopCalls).toEqual(["model-a"]);
  });

  it("Bug #6 & #8: awaits already-loading target via waitForSessionLifecycleSettled and fast-fails on stopped/standby", async () => {
    const backendB = await startMockBackend((_req, res) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true }));
    });
    backends.push(backendB.server);

    hoisted.sessions.set(
      "loading-b",
      makeSession({ id: "loading-b", modelName: "loading-b", port: backendB.port, status: "loading" }),
    );
    const base = `http://127.0.0.1:${gateway.activePort}`;
    const res = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "loading-b", messages: [{ role: "user", content: "hi" }] }),
    });
    expect(res.status).toBe(200);
    expect(hoisted.waitCalls).toEqual(["loading-b"]);
    expect(hoisted.startCalls).toEqual([]);

    // Bug #8: if startSession resolves while DB status remains stopped, _doJitLoad fails fast (<500ms) instead of 180s
    hoisted.sessions.set(
      "flaky-c",
      makeSession({ id: "flaky-c", modelName: "flaky-c", port: 19999, status: "stopped" }),
    );
    hoisted.sessionManager.startSession.mockImplementationOnce(async () => {
      // Simulate process dying cleanly back to stopped
      hoisted.sessions.get("flaky-c").status = "stopped";
    });
    const t0 = Date.now();
    const failRes = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "flaky-c", messages: [{ role: "user", content: "hi" }] }),
    });
    expect(failRes.status).toBe(503);
    expect(Date.now() - t0).toBeLessThan(2000);
  });

  it("Bug #9: timeout=0 ('No limit') resolves to 24h instead of 0ms", () => {
    const ms = (gateway as any).effectiveGatewayProxyTimeoutMs(
      {
        id: "s1",
        modelPath: "/models/m",
        modelName: "m",
        host: "127.0.0.1",
        port: 8000,
        status: "running",
        config: JSON.stringify({ timeout: 0 }),
      },
      Buffer.from("{}"),
    );
    expect(ms).toBe(86_400_000);
  });

  it("Bug #11, #12, #13, #15, #16: offline capabilities?no_wake=1, GET /v1/models/:id, query strings, stopped cancel, remote exclusion, exact :tag, /api/embed errors, /api/show VLM", async () => {
    const errBackend = await startMockBackend((_req, res) => {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: { message: "Embedding model not loaded" } }));
    });
    backends.push(errBackend.server);

    hoisted.sessions.set(
      "qwen-base",
      makeSession({ id: "qwen-base", modelName: "qwen", port: errBackend.port, status: "running" }),
    );
    hoisted.sessions.set(
      "qwen-coder",
      makeSession({ id: "qwen-coder", modelName: "qwen-coder", port: 19002, status: "stopped" }),
    );
    hoisted.sessions.set(
      "vlm-stopped",
      makeSession({
        id: "vlm-stopped",
        modelName: "vl-model",
        modelPath: "/models/vl-model",
        port: 19003,
        status: "stopped",
      }),
    );
    hoisted.sessions.set(
      "remote-1",
      makeSession({ id: "remote-1", modelName: "gpt-remote", port: 443, status: "running", type: "remote" }),
    );

    const base = `http://127.0.0.1:${gateway.activePort}`;

    // Remote excluded from /v1/models?foo=1, /health?foo=1, /api/tags?foo=1, /api/ps?foo=1
    const modelsRes = await fetch(`${base}/v1/models?foo=1`);
    expect(modelsRes.status).toBe(200);
    const modelsJson = await modelsRes.json();
    expect(modelsJson.data.map((m: any) => m.id)).not.toContain("gpt-remote");

    const healthRes = await fetch(`${base}/health?check=1`);
    expect(healthRes.status).toBe(200);
    expect((await healthRes.json()).backends.map((b: any) => b.id)).not.toContain("remote-1");

    const tagsRes = await fetch(`${base}/api/tags?ts=1`);
    expect(tagsRes.status).toBe(200);
    expect((await tagsRes.json()).models.map((m: any) => m.name)).not.toContain("gpt-remote");

    const psRes = await fetch(`${base}/api/ps?ts=1`);
    expect(psRes.status).toBe(200);
    expect((await psRes.json()).models.map((m: any) => m.name)).toEqual(["qwen"]);

    // Bug #11: /v1/models/:id/capabilities?no_wake=1 returns offline caps WITHOUT starting or swapping!
    const capsRes = await fetch(`${base}/v1/models/vl-model/capabilities?no_wake=1`);
    expect(capsRes.status).toBe(200);
    const capsJson = await capsRes.json();
    expect(capsJson.status).toBe("stopped");
    expect(capsJson.capabilities?.vision).toBe(true);
    expect(hoisted.startCalls).toEqual([]);
    expect(hoisted.stopCalls).toEqual([]);

    // Offline GET /v1/models/:id
    const singleRes = await fetch(`${base}/v1/models/qwen-coder`);
    expect(singleRes.status).toBe(200);
    expect((await singleRes.json()).id).toBe("qwen-coder");
    expect(hoisted.startCalls).toEqual([]);

    // Bug #12: POST cancel with stopped model returns 404 without unloading running model or starting stopped model
    const cancelRes = await fetch(`${base}/v1/chat/completions/req123/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "qwen-coder" }),
    });
    expect(cancelRes.status).toBe(404);
    expect(hoisted.startCalls).toEqual([]);
    expect(hoisted.stopCalls).toEqual([]);

    // Bug #13: resolveSession prefers exact baseName ("qwen:latest" -> "qwen", NOT "qwen-coder");
    // empty string falls back to running model, while bare ":latest" (empty baseName) returns undefined.
    const resolved = (gateway as any).resolveSession("qwen:latest");
    expect(resolved?.id).toBe("qwen-base");
    expect((gateway as any).resolveSession("")?.id).toBe("qwen-base");
    expect((gateway as any).resolveSession(":latest")).toBeUndefined();

    // Bug #16a: /api/show detects VLM vision capability from bundle metadata
    const showRes = await fetch(`${base}/api/show`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "vl-model" }),
    });
    expect(showRes.status).toBe(200);
    const showJson = await showRes.json();
    expect(showJson.capabilities).toContain("vision");

    // Bug #16b: /api/embed forwards 4xx/5xx error status from backend instead of 200 empty embeddings
    const embedRes = await fetch(`${base}/api/embed`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "qwen", input: "hello" }),
    });
    expect(embedRes.status).toBe(400);
    expect((await embedRes.json()).error).toContain("Embedding model not loaded");
  });
});
