import { createServer, Server } from "node:http";
import { AddressInfo } from "node:net";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const dbMock = vi.hoisted(() => ({
  getSetting: vi.fn(),
  setSetting: vi.fn(),
  getSessions: vi.fn(),
  getSession: vi.fn(),
}));

const sessionManagerMock = vi.hoisted(() => ({
  touchSession: vi.fn(),
  startSession: vi.fn(),
  stopSession: vi.fn(),
  wakeSession: vi.fn(),
  preflightSessionStart: vi.fn(),
}));

vi.mock("../src/main/database", () => ({ db: dbMock }));
vi.mock("../src/main/sessions", () => ({ sessionManager: sessionManagerMock }));
vi.mock("../src/main/model-config-registry", () => ({
  detectModelConfigFromDir: vi.fn(() => ({ family: "hy-v3" })),
}));

interface BackendHandle {
  server: Server;
  port: number;
  bodies: any[];
  paths: string[];
}

interface AuthCaptureBackendHandle extends BackendHandle {
  authHeaders: Array<string | undefined>;
}

function listen(server: Server, port = 0): Promise<number> {
  return new Promise((resolve) => {
    server.listen(port, "127.0.0.1", () => {
      resolve((server.address() as AddressInfo).port);
    });
  });
}

function close(server: Server): Promise<void> {
  return new Promise((resolve) => server.close(() => resolve()));
}

async function freePort(): Promise<number> {
  const server = createServer();
  const port = await listen(server);
  await close(server);
  return port;
}

async function startCaptureBackend(): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.setHeader("Content-Type", "application/json");
      res.end(
        JSON.stringify({
          id: "chatcmpl-gateway-test",
          object: "chat.completion",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "ok" },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
      );
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startDetailErrorBackend(detail: unknown = "lfm2 does not expose a native thinking-off/instruct mode", status = 400): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.writeHead(status, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          detail,
        }),
      );
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startStreamingChatBackend(warnings = false): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
      });
      res.write(
        'data: {"choices":[{"delta":{"content":"hel"},"finish_reason":null}]}\n\n',
      );
      res.write(
        'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}\n\n',
      );
      res.write(
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n',
      );
      if (warnings) res.write('data: {"choices":[],"warnings":["image_controls: effective 252x252"]}\n\n');
      res.write("data: [DONE]\n\n");
      res.end();
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startStreamingThinkingBackend(rawCompletion = false): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
      });
      if (!rawCompletion) {
        res.write(
          'data: {"choices":[{"delta":{"reasoning_content":"plan "},"finish_reason":null}]}\n\n',
        );
        res.write(
          'data: {"choices":[{"delta":{"reasoning_content":"then act"},"finish_reason":null}]}\n\n',
        );
      }
      res.write(rawCompletion
        ? 'data: {"choices":[{"text":"answer","finish_reason":null}]}\n\n'
        : 'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":null}]}\n\n',
      );
      res.write(
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
      );
      res.write(
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4}}\n\n',
      );
      res.write("data: [DONE]\n\n");
      res.end();
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startReasoningOnlyErrorBackend(error: any = { message: "The model produced reasoning_content but no visible answer and no tool call.", type: "invalid_response_error", code: "reasoning_only_no_content" }): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
      });
      res.write(
        'data: {"choices":[{"delta":{"reasoning_content":"private plan"},"finish_reason":null}]}\n\n',
      );
      res.write(
        'data: {"choices":[],"warnings":["The model ended normally while still in its reasoning phase."]}\n\n',
      );
      res.write(
        `data: ${JSON.stringify({ error })}\n\n`,
      );
      res.write("data: [DONE]\n\n");
      res.end();
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startEmbeddingBackend(): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.setHeader("Content-Type", "application/json");
      res.end(
        JSON.stringify({
          object: "list",
          data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2, 0.3] }],
          model: "target-alias",
          usage: { prompt_tokens: 2, total_tokens: 2 },
        }),
      );
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startAuthCaptureBackend(): Promise<AuthCaptureBackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const authHeaders: Array<string | undefined> = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      authHeaders.push(req.headers.authorization);
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.setHeader("Content-Type", "application/json");
      if (req.url === "/v1/embeddings") {
        res.end(
          JSON.stringify({
            object: "list",
            data: [{ object: "embedding", index: 0, embedding: [0.1, 0.2] }],
            model: "hy3-model",
            usage: { prompt_tokens: 1, total_tokens: 1 },
          }),
        );
        return;
      }
      res.end(
        JSON.stringify({
          id: "chatcmpl-auth-capture",
          object: "chat.completion",
          choices: [
            {
              index: 0,
              message: { role: "assistant", content: "ok" },
              finish_reason: "stop",
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
      );
    });
  });
  return { server, port: await listen(server), bodies, paths, authHeaders };
}

async function startSlowStreamingChatBackend(): Promise<
  BackendHandle & { responseClosed: Promise<void> }
> {
  const bodies: any[] = [];
  const paths: string[] = [];
  let resolveClosed!: () => void;
  const responseClosed = new Promise<void>((resolve) => {
    resolveClosed = resolve;
  });
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.on("close", resolveClosed);
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
      });
      res.write(
        'data: {"choices":[{"delta":{"content":"first"},"finish_reason":null}]}\n\n',
      );
      const interval = setInterval(() => {
        res.write(
          'data: {"choices":[{"delta":{"content":"later"},"finish_reason":null}]}\n\n',
        );
      }, 25);
      res.on("close", () => clearInterval(interval));
    });
  });
  return { server, port: await listen(server), bodies, paths, responseClosed };
}

async function startSlowNonStreamingChatBackend(): Promise<
  BackendHandle & { requestReceived: Promise<void>; responseClosed: Promise<void> }
> {
  const bodies: any[] = [];
  const paths: string[] = [];
  let resolveReceived!: () => void;
  let resolveClosed!: () => void;
  const requestReceived = new Promise<void>((resolve) => {
    resolveReceived = resolve;
  });
  const responseClosed = new Promise<void>((resolve) => {
    resolveClosed = resolve;
  });
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      paths.push(req.url || "");
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.on("close", resolveClosed);
      resolveReceived();
      // Deliberately do not send response headers. This models non-streaming
      // inference, where the backend response callback does not run until the
      // entire generation has completed.
    });
  });
  return {
    server,
    port: await listen(server),
    bodies,
    paths,
    requestReceived,
    responseClosed,
  };
}

async function startPrematureStreamingBackend(): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      const path = req.url || "";
      paths.push(path);
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      res.writeHead(200, {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
      });
      if (path === "/v1/responses") {
        res.write(
          'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"partial"}\n\n',
        );
      } else if (path === "/v1/messages") {
        res.write(
          'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}\n\n',
        );
      } else {
        res.write(
          'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n',
        );
      }
      setTimeout(() => res.socket?.destroy(), 10);
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startPrematureNonStreamingBackend(): Promise<BackendHandle> {
  const bodies: any[] = [];
  const paths: string[] = [];
  const attempts = new Map<string, number>();
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
    req.on("end", () => {
      const path = req.url || "";
      paths.push(path);
      const raw = Buffer.concat(chunks).toString("utf8");
      bodies.push(raw ? JSON.parse(raw) : {});
      const attempt = (attempts.get(path) || 0) + 1;
      attempts.set(path, attempt);
      res.writeHead(200, { "Content-Type": "application/json" });
      if (attempt === 1) {
        res.write('{"partial":');
        setTimeout(() => res.socket?.destroy(), 10);
        return;
      }
      res.end(JSON.stringify({ object: "gateway.recovery", path, ok: true }));
    });
  });
  return { server, port: await listen(server), bodies, paths };
}

async function startGateway(sessionPort: number): Promise<{ gateway: any; port: number }> {
  const sessions = [
    {
      id: "hy3",
      modelPath: "/models/Hy3-preview-JANGTQ2",
      modelName: "hy3-model",
      host: "127.0.0.1",
      port: sessionPort,
      status: "running",
      type: "local",
      config: JSON.stringify({ servedModelName: "hy3-model" }),
      createdAt: Date.now(),
      updatedAt: Date.now(),
    },
  ];
  dbMock.getSetting.mockImplementation((key: string) =>
    key === "gateway_single_model_mode" ? "false" : undefined,
  );
  dbMock.getSessions.mockReturnValue(sessions);
  dbMock.getSession.mockImplementation((id: string) =>
    sessions.find((session) => session.id === id),
  );

  const { ApiGateway } = await import("../src/main/api-gateway");
  const gateway = new ApiGateway();
  const port = await freePort();
  await gateway.start(port, "127.0.0.1");
  return { gateway, port };
}

async function postJson(
  url: string,
  body: any,
  headers: Record<string, string> = { "Content-Type": "application/json" },
): Promise<any> {
  const response = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify(body),
  });
  expect(response.status).toBe(200);
  return response.json();
}

describe("Ollama gateway request translation behavior", () => {
  let backend: BackendHandle | undefined;
  let gateway: any | undefined;

  beforeEach(() => {
    vi.clearAllMocks();
    backend = undefined;
    gateway = undefined;
  });

  afterEach(async () => {
    if (gateway) await gateway.stop();
    if (backend) await close(backend.server);
  });

  it("preserves FastAPI detail messages and status for Ollama chat and generate", async () => {
    backend = await startDetailErrorBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const requests = [
      ["/api/chat", { model: "hy3-model", stream: false, messages: [] }],
      ["/api/chat", { model: "hy3-model", stream: true, messages: [] }],
      ["/api/generate", { model: "hy3-model", stream: false, prompt: "hi" }],
      ["/api/generate", { model: "hy3-model", stream: true, prompt: "hi" }],
    ] as const;

    for (const [route, body] of requests) {
      const response = await fetch(`http://127.0.0.1:${started.port}${route}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      expect(response.status).toBe(400);
      expect(await response.json()).toEqual({
        error: "lfm2 does not expose a native thinking-off/instruct mode",
      });
    }

    expect(backend.paths).toEqual([
      "/v1/chat/completions",
      "/v1/chat/completions",
      "/v1/chat/completions",
      "/v1/chat/completions",
    ]);
  });

  it.each([
    ["/api/chat", false, false], ["/api/chat", true, false],
    ["/api/generate", false, false], ["/api/generate", true, false],
    ["/api/generate", false, true], ["/api/generate", true, true],
  ])("preserves backend cache and phase receipts (%s stream=%s raw=%s)", async (route, stream, raw) => {
    // Real restart receipt: only 33 of 6250 prompt tokens were computed.
    const usage = {
      prompt_tokens: 6250, completion_tokens: 213, total_tokens: 6463,
      prompt_tokens_details: {cached_tokens: 6217, cache_detail: "native-glm+disk"},
      vmlx_prefill: {tokens: 33, seconds: 0.7449556249775924, scope: "model_prefill_and_prompt_state"},
    };
    const server = createServer((req, res) => {
      expect(req.headers["x-vmlx-stream-usage"]).toBe("incremental");
      req.resume();
      req.on("end", () => {
        if (stream) {
          res.writeHead(200, {"Content-Type": "text/event-stream"});
          res.write('data: {"choices":[{"delta":{"content":"answer"},"text":"answer","finish_reason":"stop"}]}\n\n');
          res.write(`data: ${JSON.stringify({choices: [], usage})}\n\n`);
          res.end('data: [DONE]\n\n');
        } else {
          res.setHeader("Content-Type", "application/json");
          res.end(JSON.stringify({choices: [{message: {content: "answer"}, text: "answer", finish_reason: "stop"}], usage}));
        }
      });
    });
    backend = {server, port: await listen(server), bodies: [], paths: []};
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const response = await fetch(`http://127.0.0.1:${started.port}${route}`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({model: "hy3-model", stream, raw, prompt: "hi", messages: [{role: "user", content: "hi"}]}),
    });
    expect(response.status).toBe(200);
    const payload = await response.text();
    const rows = stream ? payload.trim().split("\n").map(line => JSON.parse(line)) : [JSON.parse(payload)];
    const terminals = rows.filter(row => row.done);
    expect(terminals).toHaveLength(1);
    expect(terminals[0]).toMatchObject({prompt_eval_count: 6250, eval_count: 213,
      vmlx_usage: {prompt_tokens_details: usage.prompt_tokens_details, vmlx_prefill: usage.vmlx_prefill}});
    expect(terminals[0]).not.toHaveProperty("eval_duration");
    expect(terminals[0]).not.toHaveProperty("prompt_eval_duration");
  });

  it.each([false, true])("measures chat total duration in nanoseconds (stream=%s)", async (stream) => {
    backend = stream ? await startStreamingChatBackend() : await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const start = process.hrtime.bigint();
    const response = await fetch(`http://127.0.0.1:${started.port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({model: "hy3-model", stream, messages: [{role: "user", content: "hi"}]}),
    });
    const payload = await response.text();
    const elapsed = Number(process.hrtime.bigint() - start);
    const rows = stream ? payload.trim().split("\n").map((line) => JSON.parse(line)) : [JSON.parse(payload)];
    const terminals = rows.filter((row) => row.done);
    expect(response.status).toBe(200);
    expect(terminals).toHaveLength(1);
    expect(Number.isSafeInteger(terminals[0].total_duration)).toBe(true);
    expect(terminals[0].total_duration).toBeGreaterThan(0);
    expect(terminals[0].total_duration).toBeLessThanOrEqual(elapsed);
    expect(terminals[0]).not.toHaveProperty("eval_duration");
    expect(terminals[0]).not.toHaveProperty("prompt_eval_duration");
  });

  it("omits unset and negative sentinels while forwarding explicit neutral sampling overrides", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "hi" }],
    });
    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "hi" }],
      options: { num_predict: -1, top_k: -1 },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "hy3-model",
      stream: false,
      prompt: "hi",
      options: { num_predict: 0, top_k: 0 },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "hi" }],
      options: {
        num_predict: 12,
        temperature: 0.4,
        top_p: 0.82,
        top_k: 20,
        min_p: 0.03,
        repeat_penalty: 1.08,
      },
    });

    expect(backend.bodies[0]).not.toHaveProperty("max_tokens");
    expect(backend.bodies[0]).not.toHaveProperty("top_k");
    expect(backend.bodies[0]).not.toHaveProperty("temperature");
    expect(backend.bodies[0]).not.toHaveProperty("top_p");
    expect(backend.bodies[0]).not.toHaveProperty("min_p");
    expect(backend.bodies[0]).not.toHaveProperty("repetition_penalty");
    expect(backend.bodies[1]).not.toHaveProperty("max_tokens");
    expect(backend.bodies[1]).not.toHaveProperty("top_k");
    expect(backend.bodies[2]).not.toHaveProperty("max_tokens");
    expect(backend.bodies[2].top_k).toBe(0);
    expect(backend.bodies[3].max_tokens).toBe(12);
    expect(backend.bodies[3].temperature).toBe(0.4);
    expect(backend.bodies[3].top_p).toBe(0.82);
    expect(backend.bodies[3].top_k).toBe(20);
    expect(backend.bodies[3].min_p).toBe(0.03);
    expect(backend.bodies[3].repetition_penalty).toBe(1.08);
    expect(backend.paths).toEqual([
      "/v1/chat/completions",
      "/v1/chat/completions",
      "/v1/chat/completions",
      "/v1/chat/completions",
    ]);
  });

  it("forwards Ollama video and audio extensions as typed media content parts", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{
        role: "user",
        content: "Inspect both.",
        videos: ["AAAAIGZ0eXA="],
        audio: "SUQz",
      }],
    });

    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].messages).toEqual([{
      role: "user",
      content: [
        { type: "text", text: "Inspect both." },
        { type: "video_url", video_url: {
          url: "data:video/mp4;base64,AAAAIGZ0eXA=",
        } },
        { type: "audio_url", audio_url: {
          url: "data:audio/wav;base64,SUQz",
        } },
      ],
    }]);
  });

  it("forwards the top-level images array on /api/generate as media parts", async () => {
    // Ollama puts media at the TOP LEVEL of an /api/generate body, not inside
    // a message. The gateway built a plain string here, so a vision request
    // became text-only and the model answered about nothing, with no error —
    // the exact regression the Python route already fixed. /api/chat was
    // never affected.
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "vl-model",
      stream: false,
      prompt: "What colour is the left half?",
      images: ["iVBORw0KGgo="],
    });

    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].messages).toEqual([{
      role: "user",
      content: [
        { type: "text", text: "What colour is the left half?" },
        { type: "image_url", image_url: {
          url: "data:image/png;base64,iVBORw0KGgo=",
        } },
      ],
    }]);
  });

  it("keeps /api/generate text-only prompts as plain strings", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "text-model",
      stream: false,
      prompt: "Say OK.",
    });

    expect(backend.bodies[0].messages).toEqual([
      { role: "user", content: "Say OK." },
    ]);
  });

  it.each(["chat", "generate"])("preserves %s media controls and invalid values for engine validation", async (lane) => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const controls = {
      video_fps: 2, video_max_frames: 8, video_max_pixels: 200000,
      video_min_pixels: 65536, video_total_pixels: 1000000,
      video_resized_height: 256, video_resized_width: 256,
      video_token_budget: 512, image_token_budget: 1120, image_max_pixels: 0,
      image_min_pixels: 65536, image_resized_height: 256,
      image_resized_width: 256, media_controls_strict: false,
    };
    await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
      model: "text-model", stream: false, prompt: "Hello",
      messages: [{ role: "user", content: "Hello" }],
      options: { ...controls, image_token_budget: 280, media_controls_strict: true, image_max_pixels: 200000 },
      image_token_budget: 1120,
      image_max_pixels: 0, media_controls_strict: false,
      video_fps: null,
    });
    expect(backend.bodies[0]).toMatchObject(controls);
    await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
      model: "text-model", stream: false, prompt: "Hello",
      messages: [{ role: "user", content: "Hello" }],
    });
    for (const field of Object.keys(controls)) {
      expect(backend.bodies[1]).not.toHaveProperty(field);
    }
  });

  it.each(["chat", "generate"])("retains %s backend validation details without echoing input", async (lane) => {
    backend = await startDetailErrorBackend([
      { loc: ["body", "image_max_pixels"], msg: "Value error, image_max_pixels must be a whole number >= 1", input: "private-input" },
    ], 422);
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    for (const stream of [false, true]) {
      const response = await fetch(`http://127.0.0.1:${started.port}/api/${lane}`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: "text-model", prompt: "hi", messages: [], stream }),
      });
      expect(response.status).toBe(422);
      const wire = await response.text();
      expect(wire).toContain("image_max_pixels must be a whole number");
      expect(wire).not.toContain("private-input");
    }
  });

  it.each(["chat", "generate"])("retains %s effective media notices before one terminal", async (lane) => {
    backend = await startStreamingChatBackend(true);
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const response = await fetch(`http://127.0.0.1:${started.port}/api/${lane}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "text-model", prompt: "hi", messages: [], stream: true }),
    });
    const rows = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
    const content = rows.map(row => lane === "chat" ? row.message?.content || "" : row.response || "").join("");
    expect(content).toBe("hello\n\n[vMLX notice] image_controls: effective 252x252");
    expect(rows.filter(row => row.done)).toHaveLength(1);
    expect(rows.at(-1)).toMatchObject({ done: true, eval_count: 2, prompt_eval_count: 2 });
  });

  it.each(["chat", "generate"])("preserves %s typed invalid-request stream error codes", async (lane) => {
    backend = await startReasoningOnlyErrorBackend({ message: "Processor floor exceeds requested budget", type: "invalid_request_error", code: "media_controls_unmeetable" });
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const response = await fetch(`http://127.0.0.1:${started.port}/api/${lane}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "text-model", prompt: "hi", messages: [], stream: true }),
    });
    const rows = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
    expect(rows.at(-1)).toEqual({ error: "media_controls_unmeetable: Processor floor exceeds requested budget" });
    expect(rows.filter(row => row.error)).toHaveLength(1);
    expect(rows.some(row => row.done)).toBe(false);
  });

  it("forwards the Ollama seed on both chat and generate", async () => {
    // The Python route honours options.seed and top-level seed; the gateway
    // dropped both, so the identical request was reproducible against the
    // engine port and silently non-deterministic through the gateway.
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "text-model",
      stream: false,
      messages: [{ role: "user", content: "Say OK." }],
      options: { seed: 4242 },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "text-model",
      stream: false,
      prompt: "Say OK.",
      seed: 99,
    });

    expect(backend.bodies[0].seed).toBe(4242);
    expect(backend.bodies[1].seed).toBe(99);
  });

  it("omits the seed entirely when the client did not send one", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "text-model",
      stream: false,
      messages: [{ role: "user", content: "Say OK." }],
    });

    expect("seed" in backend.bodies[0]).toBe(false);
  });

  it("normalizes prior Ollama assistant thinking before text and media history forwarding", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [
        { role: "user", content: "first" },
        {
          role: "assistant",
          thinking: "PRIVATE-PLAN-TEXT",
          content: "visible text",
        },
        {
          role: "assistant",
          thinking: "PRIVATE-PLAN-MEDIA",
          content: "visible media",
          images: ["aW1hZ2U="],
        },
        {
          role: "assistant",
          thinking: "",
          content: "empty private rail",
        },
        {
          role: "assistant",
          thinking: "ALIAS-MUST-NOT-WIN",
          reasoning_content: "CANONICAL-PRIVATE-PLAN",
          content: "canonical wins",
        },
        { role: "user", content: "second" },
      ],
    });

    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].messages).toEqual([
      { role: "user", content: "first" },
      {
        role: "assistant",
        reasoning_content: "PRIVATE-PLAN-TEXT",
        content: "visible text",
      },
      {
        role: "assistant",
        reasoning_content: "PRIVATE-PLAN-MEDIA",
        content: [
          { type: "text", text: "visible media" },
          {
            type: "image_url",
            image_url: { url: "data:image/png;base64,aW1hZ2U=" },
          },
        ],
      },
      {
        role: "assistant",
        content: "empty private rail",
      },
      {
        role: "assistant",
        reasoning_content: "CANONICAL-PRIVATE-PLAN",
        content: "canonical wins",
      },
      { role: "user", content: "second" },
    ]);
    expect(JSON.stringify(backend.bodies[0].messages)).not.toContain('"thinking"');
  });

  it("preserves malformed Ollama num_predict for backend validation instead of silently changing budgets", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "bad" }],
      options: { num_predict: "not-a-number" },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "hy3-model",
      stream: false,
      prompt: "bad",
      options: { num_predict: "Infinity" },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "decimal" }],
      options: { num_predict: 12.9 },
    });

    expect(backend.bodies[0].max_tokens).toBe("not-a-number");
    expect(backend.bodies[1].max_tokens).toBe("Infinity");
    expect(backend.bodies[2].max_tokens).toBe(12.9);
  });

  it("omits malformed Ollama context values instead of poisoning max_prompt_tokens", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "bad context" }],
      options: { num_ctx: "not-a-number" },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "hy3-model",
      stream: false,
      prompt: "bad context",
      options: { max_context_tokens: "Infinity" },
    });
    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "decimal context" }],
      options: { num_ctx: 4096.9 },
    });

    expect(backend.bodies[0]).not.toHaveProperty("max_prompt_tokens");
    expect(backend.bodies[1]).not.toHaveProperty("max_prompt_tokens");
    expect(backend.bodies[2].max_prompt_tokens).toBe(4096);
  });

  it.each(["chat", "generate"])("does not force enable_thinking when Ollama thinking controls are omitted on %s", async (lane) => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    // Reuse the gateway across explicit and omitted controls: a prior request
    // must not change the next request's native template default.
    for (const think of [undefined, true, undefined, false, undefined]) {
      await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
        model: "hy3-model", stream: false, prompt: "hello",
        messages: [{ role: "user", content: "hello" }],
        ...(think === undefined ? {} : { think }),
      });
      const forwarded = backend.bodies.at(-1);
      expect(backend.paths.at(-1)).toBe("/v1/chat/completions");
      expect(forwarded.messages).toEqual([{ role: "user", content: "hello" }]);
      if (think === undefined) {
        expect(forwarded).not.toHaveProperty("enable_thinking");
      } else {
        expect(forwarded.enable_thinking).toBe(think);
      }
      expect(forwarded).not.toHaveProperty("reasoning_effort");
      expect(forwarded).not.toHaveProperty("chat_template_kwargs");
    }
    expect(backend.bodies).toHaveLength(5);
  });

  it.each(["chat", "generate"])("forwards Ollama native effort levels and explicit overrides on %s", async (lane) => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const levels = ["minimal", "low", "medium", "high", "xhigh", "max"];
    for (const effort of levels) {
      await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
        model: "hy3-model", stream: false, prompt: "hello",
        messages: [{ role: "user", content: "hello" }],
        think: ` ${effort.toUpperCase()} `,
      });
      expect(backend.bodies.at(-1)).toMatchObject({
        enable_thinking: true, reasoning_effort: effort,
      });
    }
    await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
      model: "hy3-model", stream: false, prompt: "hello",
      messages: [{ role: "user", content: "hello" }],
      think: "low", reasoning_effort: "high",
    });
    expect(backend.bodies.at(-1)).toMatchObject({ enable_thinking: true, reasoning_effort: "high" });
    await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
      model: "hy3-model", stream: false, prompt: "hello",
      messages: [{ role: "user", content: "hello" }],
      think: "none", reasoning_effort: "high",
    });
    expect(backend.bodies.at(-1).enable_thinking).toBe(false);
    expect(backend.bodies.at(-1)).not.toHaveProperty("reasoning_effort");
    // Explicit null matches the direct Python adapter's setdefault semantics.
    await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
      model: "hy3-model", stream: false, prompt: "hello",
      messages: [{ role: "user", content: "hello" }],
      think: "low", reasoning_effort: null,
    });
    expect(backend.bodies.at(-1).enable_thinking).toBe(true);
    expect(backend.bodies.at(-1)).not.toHaveProperty("reasoning_effort");
    for (const controls of [{}, { think: "unknown-effort" }]) {
      await postJson(`http://127.0.0.1:${started.port}/api/${lane}`, {
        model: "hy3-model", stream: false, prompt: "hello",
        messages: [{ role: "user", content: "hello" }], ...controls,
      });
      expect(backend.bodies.at(-1)).not.toHaveProperty("enable_thinking");
      expect(backend.bodies.at(-1)).not.toHaveProperty("reasoning_effort");
    }
  });

  it("does not coerce string false enable_thinking into reasoning on", async () => {
    backend = await startCaptureBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "off" }],
      enable_thinking: "false",
      reasoning_effort: "high",
    });
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "hy3-model",
      stream: false,
      prompt: "off",
      enable_thinking: "false",
      reasoning_effort: "high",
    });

    expect(backend.bodies[0].enable_thinking).toBe(false);
    expect(backend.bodies[0]).not.toHaveProperty("reasoning_effort");
    expect(backend.bodies[1].enable_thinking).toBe(false);
    expect(backend.bodies[1]).not.toHaveProperty("reasoning_effort");
  });

  it("forwards bearer auth through translated Ollama chat, generate, and embeddings routes", async () => {
    const authBackend = await startAuthCaptureBackend();
    backend = authBackend;
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const headers = {
      "Content-Type": "application/json",
      Authorization: "Bearer gateway-session-key",
    };

    await postJson(`http://127.0.0.1:${started.port}/api/chat`, {
      model: "hy3-model",
      stream: false,
      messages: [{ role: "user", content: "hi" }],
    }, headers);
    await postJson(`http://127.0.0.1:${started.port}/api/generate`, {
      model: "hy3-model",
      stream: false,
      prompt: "hi",
    }, headers);
    await postJson(`http://127.0.0.1:${started.port}/api/embeddings`, {
      model: "hy3-model",
      input: "hi",
    }, headers);

    expect(authBackend.paths).toEqual([
      "/v1/chat/completions",
      "/v1/chat/completions",
      "/v1/embeddings",
    ]);
    expect(authBackend.authHeaders).toEqual([
      "Bearer gateway-session-key",
      "Bearer gateway-session-key",
      "Bearer gateway-session-key",
    ]);
  });

  it("requires configured session bearer before gateway-owned model lists and Ollama routing", async () => {
    const authBackend = await startAuthCaptureBackend();
    backend = authBackend;
    const sessions = [
      {
        id: "secure",
        modelPath: "/models/Secure-JANG",
        modelName: "secure-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "running",
        type: "local",
        config: JSON.stringify({
          servedModelName: "secure-model",
          apiKey: "gateway-session-key",
        }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "false" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const getStatus = async (path: string, authorization?: string) => {
      const response = await fetch(`http://127.0.0.1:${port}${path}`, {
        headers: authorization ? { Authorization: authorization } : {},
      });
      return response.status;
    };

    expect(await getStatus("/v1/models")).toBe(401);
    expect(await getStatus("/v1/models", "Bearer wrong-key")).toBe(401);
    expect(await getStatus("/v1/models", "Bearer gateway-session-key")).toBe(200);
    expect(await getStatus("/api/tags")).toBe(401);
    expect(await getStatus("/api/tags", "Bearer wrong-key")).toBe(401);
    expect(await getStatus("/api/tags", "Bearer gateway-session-key")).toBe(200);
    expect(await getStatus("/api/ps", "Bearer wrong-key")).toBe(401);
    expect(await getStatus("/api/ps", "Bearer gateway-session-key")).toBe(200);

    const wrongChat = await fetch(`http://127.0.0.1:${port}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer wrong-key",
      },
      body: JSON.stringify({
        model: "secure-model",
        stream: false,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(wrongChat.status).toBe(401);
    expect(authBackend.paths).toEqual([]);

    const okChat = await fetch(`http://127.0.0.1:${port}/api/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer gateway-session-key",
      },
      body: JSON.stringify({
        model: "secure-model",
        stream: false,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(okChat.status).toBe(200);
    expect(authBackend.paths).toEqual(["/v1/chat/completions"]);
    expect(authBackend.authHeaders).toEqual(["Bearer gateway-session-key"]);
  });

  it("auto-switches by model id in single-model mode before preserving streaming deltas", async () => {
    backend = await startStreamingChatBackend();
    const sessions = [
      {
        id: "target",
        modelPath: "/models/Target-JANG",
        modelName: "target-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "stopped",
        type: "local",
        config: JSON.stringify({ servedModelName: "target-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
      {
        id: "other",
        modelPath: "/models/Other-JANG",
        modelName: "other-model",
        host: "127.0.0.1",
        port: await freePort(),
        status: "running",
        type: "local",
        config: JSON.stringify({ servedModelName: "other-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "true" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );
    sessionManagerMock.stopSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "stopped";
    });
    sessionManagerMock.startSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "running";
    });

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const response = await fetch(`http://127.0.0.1:${port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "target-alias",
        stream: true,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    const text = await response.text();

    expect(response.status).toBe(200);
    expect(sessionManagerMock.stopSession).toHaveBeenCalledWith("other");
    expect(sessionManagerMock.startSession).toHaveBeenCalledWith("target", {
      launchOrigin: "gateway",
    });
    expect(sessionManagerMock.touchSession).toHaveBeenCalledWith("target");
    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].model).toBe("target-alias");
    expect(text).toContain('"content":"hel"');
    expect(text).toContain('"content":"lo"');
    expect(text).toContain('"done":true');
  });

  it("auto-switches single-model Ollama chat while emitting incremental content chunks", async () => {
    backend = await startStreamingChatBackend();
    const sessions = [
      {
        id: "target",
        modelPath: "/models/Target-JANG",
        modelName: "target-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "stopped",
        type: "local",
        config: JSON.stringify({ servedModelName: "target-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
      {
        id: "other",
        modelPath: "/models/Other-JANG",
        modelName: "other-model",
        host: "127.0.0.1",
        port: await freePort(),
        status: "running",
        type: "local",
        config: JSON.stringify({ servedModelName: "other-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "true" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );
    sessionManagerMock.stopSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "stopped";
    });
    sessionManagerMock.startSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "running";
    });

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const response = await fetch(`http://127.0.0.1:${port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "target-alias",
        stream: true,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    const text = await response.text();
    const chunks = text
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));

    expect(response.status).toBe(200);
    expect(sessionManagerMock.stopSession).toHaveBeenCalledWith("other");
    expect(sessionManagerMock.startSession).toHaveBeenCalledWith("target", {
      launchOrigin: "gateway",
    });
    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(chunks.map((chunk) => chunk.message.content)).toEqual([
      "hel",
      "lo",
      "",
    ]);
    expect(chunks.map((chunk) => chunk.done)).toEqual([false, false, true]);
    expect(chunks[2].done_reason).toBe("stop");
    expect(chunks[2].eval_count).toBe(2);
    expect(chunks[2].prompt_eval_count).toBe(2);
  });

  it.each([false, true])("generate waits for usage after finish_reason (raw=%s)", async (raw) => {
    backend = await startStreamingThinkingBackend(raw);
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const response = await fetch(`http://127.0.0.1:${started.port}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "hy3-model", stream: true, raw, prompt: "hi" }),
    });
    const chunks = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
    expect(response.status).toBe(200);
    expect(backend.paths).toEqual([raw ? "/v1/completions" : "/v1/chat/completions"]);
    expect(chunks.map(chunk => chunk.response || "").join("")).toBe("answer");
    expect(chunks.map(chunk => chunk.thinking || "").join("")).toBe(raw ? "" : "plan then act");
    expect(chunks.filter(chunk => chunk.done)).toHaveLength(1);
    expect(chunks.at(-1)).toMatchObject({
      response: "", done: true, done_reason: "stop",
      eval_count: 4, prompt_eval_count: 3,
    });
    expect(chunks.at(-1)).not.toHaveProperty("thinking");
  });

  it("streams thinking exactly once and leaves the terminal message empty", async () => {
    backend = await startStreamingThinkingBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const response = await fetch(`http://127.0.0.1:${started.port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "hy3-model",
        stream: true,
        think: true,
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    const chunks = (await response.text())
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));

    expect(response.status).toBe(200);
    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].enable_thinking).toBe(true);
    expect(chunks.map((chunk) => chunk.message.thinking || "").join(""))
      .toBe("plan then act");
    expect(chunks.map((chunk) => chunk.message.content || "").join(""))
      .toBe("answer");
    expect(chunks.at(-1)).toMatchObject({
      message: { role: "assistant", content: "" },
      done: true,
      done_reason: "stop",
      eval_count: 4,
      prompt_eval_count: 3,
    });
    expect(chunks.at(-1).message).not.toHaveProperty("thinking");
  });

  it.each(["/api/chat", "/api/generate"])(
    "preserves actual partial usage on terminal errors for %s", async (route) => {
      const usage = {
        prompt_tokens: 689, completion_tokens: 32, total_tokens: 721,
        prompt_tokens_details: {cached_tokens: 681, cache_detail: "block-disk+ssm"},
      };
      const server = createServer((req, res) => {
        req.resume();
        req.on("end", () => {
          res.writeHead(200, {"Content-Type": "text/event-stream"});
          res.write(`data: ${JSON.stringify({
            error: {type: "invalid_response_error", code: "tool_calls_rejected", message: "Hidden tool markup"},
            usage,
          })}\n\n`);
          res.write(`data: ${JSON.stringify({choices: [], usage})}\n\n`);
          res.end("data: [DONE]\n\n");
        });
      });
      backend = {server, port: await listen(server), bodies: [], paths: []};
      const started = await startGateway(backend.port);
      gateway = started.gateway;
      const response = await fetch(`http://127.0.0.1:${started.port}${route}`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model: "hy3-model", stream: true, prompt: "report",
          messages: [{role: "user", content: "report"}]}),
      });
      const rows = (await response.text()).trim().split("\n").map(line => JSON.parse(line));
      expect(rows).toEqual([{
        error: "Hidden tool markup", prompt_eval_count: 689, eval_count: 32,
        vmlx_usage: {prompt_tokens_details: usage.prompt_tokens_details},
      }]);
    },
  );

  it("maps a reasoning-only Chat stream failure to one native Ollama error row", async () => {
    backend = await startReasoningOnlyErrorBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const response = await fetch(`http://127.0.0.1:${started.port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "hy3-model",
        stream: true,
        think: true,
        messages: [{ role: "user", content: "reason without an answer" }],
      }),
    });
    const chunks = (await response.text())
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));

    expect(response.status).toBe(200);
    expect(chunks).toEqual([
      {
        model: "hy3-model",
        created_at: expect.any(String),
        message: {
          role: "assistant",
          content: "",
          thinking: "private plan",
        },
        done: false,
      },
      {
        model: "hy3-model", created_at: expect.any(String), done: false,
        message: { role: "assistant", content: "\n\n[vMLX notice] The model ended normally while still in its reasoning phase." },
      },
      {
        error:
          "The model produced reasoning_content but no visible answer and no tool call.",
      },
    ]);
    expect(chunks.some((chunk) => chunk.done === true)).toBe(false);
  });

  it("maps a reasoning-only Generate stream failure to one native Ollama error row", async () => {
    backend = await startReasoningOnlyErrorBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const response = await fetch(
      `http://127.0.0.1:${started.port}/api/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "hy3-model",
          stream: true,
          think: true,
          prompt: "reason without an answer",
        }),
      },
    );
    const chunks = (await response.text())
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));

    expect(response.status).toBe(200);
    expect(chunks).toEqual([
      {
        model: "hy3-model",
        created_at: expect.any(String),
        response: "",
        thinking: "private plan",
        done: false,
      },
      {
        model: "hy3-model", created_at: expect.any(String), done: false,
        response: "\n\n[vMLX notice] The model ended normally while still in its reasoning phase.",
      },
      {
        error:
          "The model produced reasoning_content but no visible answer and no tool call.",
      },
    ]);
    expect(chunks.some((chunk) => chunk.done === true)).toBe(false);
  });

  it("auto-switches single-model Ollama generate while emitting incremental response chunks", async () => {
    backend = await startStreamingChatBackend();
    const sessions = [
      {
        id: "target",
        modelPath: "/models/Target-JANG",
        modelName: "target-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "stopped",
        type: "local",
        config: JSON.stringify({ servedModelName: "target-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
      {
        id: "other",
        modelPath: "/models/Other-JANG",
        modelName: "other-model",
        host: "127.0.0.1",
        port: await freePort(),
        status: "running",
        type: "local",
        config: JSON.stringify({ servedModelName: "other-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "true" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );
    sessionManagerMock.stopSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "stopped";
    });
    sessionManagerMock.startSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "running";
    });

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const response = await fetch(`http://127.0.0.1:${port}/api/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "target-alias",
        stream: true,
        prompt: "hi",
      }),
    });
    const text = await response.text();
    const chunks = text
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));

    expect(response.status).toBe(200);
    expect(sessionManagerMock.stopSession).toHaveBeenCalledWith("other");
    expect(sessionManagerMock.startSession).toHaveBeenCalledWith("target", {
      launchOrigin: "gateway",
    });
    expect(sessionManagerMock.touchSession).toHaveBeenCalledWith("target");
    expect(backend.paths).toEqual(["/v1/chat/completions"]);
    expect(backend.bodies[0].model).toBe("target-alias");
    expect(backend.bodies[0].messages).toEqual([
      { role: "user", content: "hi" },
    ]);
    expect(chunks.map((chunk) => chunk.response)).toEqual(["hel", "lo", ""]);
    expect(chunks.map((chunk) => chunk.done)).toEqual([false, false, true]);
    expect(chunks[2].done_reason).toBe("stop");
    expect(chunks[2].eval_count).toBe(2);
    expect(chunks[2].prompt_eval_count).toBe(2);
  });

  it("passes the Ollama no-truncation request to the embedding engine", async () => {
    backend = await startEmbeddingBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const url = `http://127.0.0.1:${started.port}/api/embed`;
    const body = { model: "hy3-model", input: ["one", "two"] };

    await postJson(url, { ...body, truncate: false });
    await postJson(url, body);

    expect(backend.bodies).toEqual([{ ...body, truncate: false }, body]);

    const invalidResp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...body, truncate: "false" }),
    });
    expect(invalidResp.status).toBe(400);
    const invalidJson = await invalidResp.json();
    expect(String(invalidJson.error || "").toLowerCase()).toContain("truncate");
  });

  it("returns the flat vector for legacy Ollama prompts only", async () => {
    backend = await startEmbeddingBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;
    const url = `http://127.0.0.1:${started.port}`;
    const body = { model: "hy3-model", prompt: "hello" };

    const legacy = await postJson(`${url}/api/embeddings`, body);
    const modern = await postJson(`${url}/api/embed`, body);

    expect(legacy.embedding).toEqual([0.1, 0.2, 0.3]);
    expect(legacy.embeddings).toEqual([legacy.embedding]);
    expect(modern).not.toHaveProperty("embedding");
    expect(modern.embeddings).toEqual(legacy.embeddings);
    expect(backend.bodies.map((request) => request.input)).toEqual(["hello", "hello"]);
  });

  it("auto-switches single-model Ollama embeddings before proxying embedding data", async () => {
    backend = await startEmbeddingBackend();
    const sessions = [
      {
        id: "target",
        modelPath: "/models/Target-JANG-Embedding",
        modelName: "target-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "standby",
        type: "local",
        config: JSON.stringify({
          servedModelName: "target-alias",
          embeddingModel: "target-embed",
        }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
      {
        id: "other",
        modelPath: "/models/Other-JANG",
        modelName: "other-model",
        host: "127.0.0.1",
        port: await freePort(),
        status: "running",
        type: "local",
        config: JSON.stringify({ servedModelName: "other-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "true" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );
    sessionManagerMock.stopSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "stopped";
    });
    sessionManagerMock.wakeSession.mockImplementation(async (id: string) => {
      const session = sessions.find((item) => item.id === id);
      if (session) session.status = "running";
      return { success: true };
    });

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const response = await fetch(`http://127.0.0.1:${port}/api/embeddings`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "target-embed",
        input: "hello",
      }),
    });
    const body = await response.json();

    expect(response.status).toBe(200);
    expect(sessionManagerMock.stopSession).toHaveBeenCalledWith("other");
    expect(sessionManagerMock.wakeSession).toHaveBeenCalledWith("target");
    expect(sessionManagerMock.startSession).not.toHaveBeenCalled();
    expect(sessionManagerMock.touchSession).toHaveBeenCalledWith("target");
    expect(backend.paths).toEqual(["/v1/embeddings"]);
    expect(backend.bodies[0]).toEqual({
      model: "target-embed",
      input: "hello",
    });
    expect(body).toEqual({
      model: "target-embed",
      embeddings: [[0.1, 0.2, 0.3]],
      total_duration: 0,
    });
  });

  it("aborts Ollama backend streaming when the client disconnects mid-response", async () => {
    backend = await startSlowStreamingChatBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const controller = new AbortController();
    const response = await fetch(`http://127.0.0.1:${started.port}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "hy3-model",
        stream: true,
        messages: [{ role: "user", content: "hi" }],
      }),
      signal: controller.signal,
    });
    const reader = response.body!.getReader();
    const first = await reader.read();
    expect(Buffer.from(first.value || []).toString("utf8")).toContain("first");

    controller.abort();

    await Promise.race([
      backend.responseClosed,
      new Promise((_, reject) =>
        setTimeout(() => reject(new Error("backend stream stayed open")), 250),
      ),
    ]);
  });

  it("aborts a generic non-stream backend before response headers when the client disconnects", async () => {
    backend = await startSlowNonStreamingChatBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const controller = new AbortController();
    const responsePromise = fetch(
      `http://127.0.0.1:${started.port}/v1/chat/completions`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "hy3-model",
          stream: false,
          messages: [{ role: "user", content: "keep generating" }],
        }),
        signal: controller.signal,
      },
    );

    await backend.requestReceived;
    controller.abort();
    await expect(responsePromise).rejects.toMatchObject({ name: "AbortError" });

    await Promise.race([
      backend.responseClosed,
      new Promise((_, reject) =>
        setTimeout(() => reject(new Error("backend request stayed open")), 250),
      ),
    ]);
  });

  it("terminates premature backend streams with protocol-native failures and no false success", async () => {
    backend = await startPrematureStreamingBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const requests = [
      {
        path: "/v1/chat/completions",
        body: {
          model: "hy3-model",
          stream: true,
          messages: [{ role: "user", content: "chat" }],
        },
      },
      {
        path: "/v1/responses",
        body: { model: "hy3-model", stream: true, input: "responses" },
      },
      {
        path: "/v1/messages",
        body: {
          model: "hy3-model",
          stream: true,
          max_tokens: 32,
          messages: [{ role: "user", content: "anthropic" }],
        },
      },
      {
        path: "/api/chat",
        body: {
          model: "hy3-model",
          stream: true,
          messages: [{ role: "user", content: "ollama" }],
        },
      },
    ];

    const outputs: string[] = [];
    for (const request of requests) {
      const response = await fetch(`http://127.0.0.1:${started.port}${request.path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request.body),
      });
      expect(response.status).toBe(200);
      outputs.push(await response.text());
    }

    expect(outputs[0]).toContain("partial");
    expect(outputs[0]).toContain('"code":"backend_connection_closed"');
    expect(outputs[0]).not.toContain("[DONE]");

    expect(outputs[1]).toContain("event: response.output_text.delta");
    expect(outputs[1]).toContain("event: response.failed");
    expect(outputs[1]).toContain('"status":"failed"');
    expect(outputs[1]).not.toContain("event: response.completed");

    expect(outputs[2]).toContain("event: content_block_delta");
    expect(outputs[2]).toContain("event: error");
    expect(outputs[2]).toContain('"type":"api_error"');
    expect(outputs[2]).not.toContain("event: message_stop");

    const ollamaLines = outputs[3]
      .trim()
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line));
    expect(ollamaLines[0]).toMatchObject({
      message: { content: "partial" },
      done: false,
    });
    expect(ollamaLines.at(-1)).toEqual({
      error: "Backend connection closed before response completed",
    });
    expect(ollamaLines.some((line) => line.done === true)).toBe(false);

    expect(backend.paths).toEqual([
      "/v1/chat/completions",
      "/v1/responses",
      "/v1/messages",
      "/v1/chat/completions",
    ]);
  });

  it("keeps non-stream JSON atomic across premature backend loss and immediate recovery", async () => {
    backend = await startPrematureNonStreamingBackend();
    const started = await startGateway(backend.port);
    gateway = started.gateway;

    const requests = [
      {
        path: "/v1/chat/completions",
        body: {
          model: "hy3-model",
          stream: false,
          messages: [{ role: "user", content: "chat" }],
        },
      },
      {
        path: "/v1/responses",
        body: { model: "hy3-model", stream: false, input: "responses" },
      },
      {
        path: "/v1/messages",
        body: {
          model: "hy3-model",
          stream: false,
          max_tokens: 32,
          messages: [{ role: "user", content: "anthropic" }],
        },
      },
    ];

    for (const request of requests) {
      const failed = await fetch(`http://127.0.0.1:${started.port}${request.path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request.body),
      });
      expect(failed.status).toBe(502);
      expect(await failed.json()).toEqual({
        error: {
          message: "Backend connection closed before response completed",
          type: "server_error",
          code: "backend_connection_closed",
        },
      });

      const recovered = await fetch(
        `http://127.0.0.1:${started.port}${request.path}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(request.body),
        },
      );
      expect(recovered.status).toBe(200);
      expect(await recovered.json()).toEqual({
        object: "gateway.recovery",
        path: request.path,
        ok: true,
      });
    }
  });

  it("refuses single-model Ollama routes when previous local model cannot unload", async () => {
    backend = await startCaptureBackend();
    const sessions = [
      {
        id: "target",
        modelPath: "/models/Target-JANG",
        modelName: "target-model",
        host: "127.0.0.1",
        port: backend.port,
        status: "stopped",
        type: "local",
        config: JSON.stringify({ servedModelName: "target-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
      {
        id: "other",
        modelPath: "/models/Other-JANG",
        modelName: "other-model",
        host: "127.0.0.1",
        port: await freePort(),
        status: "running",
        type: "local",
        config: JSON.stringify({ servedModelName: "other-alias" }),
        createdAt: Date.now(),
        updatedAt: Date.now(),
      },
    ];
    dbMock.getSetting.mockImplementation((key: string) =>
      key === "gateway_single_model_mode" ? "true" : undefined,
    );
    dbMock.getSessions.mockReturnValue(sessions);
    dbMock.getSession.mockImplementation((id: string) =>
      sessions.find((session) => session.id === id),
    );
    sessionManagerMock.stopSession.mockRejectedValue(new Error("still running"));

    const { ApiGateway } = await import("../src/main/api-gateway");
    gateway = new ApiGateway();
    const port = await freePort();
    await gateway.start(port, "127.0.0.1");

    const routeBodies = [
      ["/api/chat", { model: "target-alias", stream: false, messages: [] }],
      ["/api/generate", { model: "target-alias", stream: false, prompt: "hi" }],
      ["/api/embeddings", { model: "target-alias", input: "hi" }],
    ] as const;

    for (const [route, requestBody] of routeBodies) {
      const response = await fetch(`http://127.0.0.1:${port}${route}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody),
      });
      const body = await response.json();

      expect(response.status).toBe(503);
      expect(body.code).toBe("single_model_unload_failed");
    }

    expect(sessionManagerMock.stopSession).toHaveBeenCalledTimes(routeBodies.length);
    expect(sessionManagerMock.stopSession).toHaveBeenCalledWith("other");
    expect(sessionManagerMock.startSession).not.toHaveBeenCalled();
    expect(sessionManagerMock.wakeSession).not.toHaveBeenCalled();
    expect(sessionManagerMock.touchSession).not.toHaveBeenCalled();
    expect(backend.paths).toEqual([]);
    expect(backend.bodies).toEqual([]);
  });

  it("hardens Ollama /api/embeddings and /api/embed validation, empty input, and index order", async () => {
    const server = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
      req.on("end", () => {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        res.writeHead(200, { "Content-Type": "application/json" });
        if (Array.isArray(body.input)) {
          // Deliberately return out-of-order OpenAI indices to verify sorting
          res.end(
            JSON.stringify({
              object: "list",
              data: [
                { object: "embedding", index: 1, embedding: [2.0, 2.5] },
                { object: "embedding", index: 0, embedding: [1.0, 1.5] },
              ],
            }),
          );
          return;
        }
        res.end(
          JSON.stringify({
            object: "list",
            data: [
              {
                object: "embedding",
                index: 0,
                embedding: body.input === "" ? [0.0, 0.0] : [0.25, 0.75],
              },
            ],
          }),
        );
      });
    });
    const backendPort = await listen(server);
    backend = { server, port: backendPort, bodies: [], paths: [] };
    const started = await startGateway(backendPort);
    gateway = started.gateway;

    // Non-object JSON payloads must return 400 (never 404 or 500)
    for (const raw of ["null", "[]", '"hello"', "123"]) {
      for (const route of ["/api/embeddings", "/api/embed"]) {
        const bad = await fetch(`http://127.0.0.1:${started.port}${route}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: raw,
        });
        expect(bad.status).toBe(400);
      }
    }

    // Explicit empty input "" must NOT fall through to legacy prompt
    const emptyInput = await postJson(
      `http://127.0.0.1:${started.port}/api/embeddings`,
      { model: "hy3-model", input: "", prompt: "fallback-ignored" },
    );
    expect(emptyInput.embeddings).toEqual([[0.0, 0.0]]);
    expect(emptyInput.embedding).toBeUndefined();

    // Legacy prompt on /api/embeddings returns flat embedding alongside embeddings
    const legacy = await postJson(
      `http://127.0.0.1:${started.port}/api/embeddings`,
      { model: "hy3-model", prompt: "hello" },
    );
    expect(legacy.embeddings).toEqual([[0.25, 0.75]]);
    expect(legacy.embedding).toEqual([0.25, 0.75]);

    // Out-of-order backend indices must be sorted deterministically
    const ordered = await postJson(
      `http://127.0.0.1:${started.port}/api/embed`,
      { model: "hy3-model", input: ["first", "second"] },
    );
    expect(ordered.embeddings).toEqual([
      [1.0, 1.5],
      [2.0, 2.5],
    ]);
    expect(ordered.embedding).toBeUndefined();
  });
});
