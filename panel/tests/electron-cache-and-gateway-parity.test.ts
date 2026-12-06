import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  estimateModelLaunchMemory,
  launchResidentProfileForModelType,
  MODEL_LAUNCH_FIXED_OVERHEAD_BYTES,
} from "../src/main/modelLaunchMemory";
import { inspectEngramResidentWeights } from "../src/main/qwenFileBackedResidency";

const hoisted = vi.hoisted(() => {
  const settings = new Map<string, string>();
  const sessions = new Map<string, any>();
  const stopCalls: string[] = [];
  const startCalls: string[] = [];
  const touchCalls: string[] = [];
  return {
    settings,
    sessions,
    stopCalls,
    startCalls,
    touchCalls,
    reset() {
      settings.clear();
      sessions.clear();
      stopCalls.length = 0;
      startCalls.length = 0;
      touchCalls.length = 0;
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
      touchSession: vi.fn((id: string) => {
        touchCalls.push(id);
      }),
      preflightSessionStart: vi.fn(async () => {}),
      stopUntrackedLocalEnginesForSingleModel: vi.fn(async () => {}),
      withSingleModelTransition: vi.fn(async <T>(fn: () => Promise<T>): Promise<T> => fn()),
      startSession: vi.fn(async (id: string) => {
        startCalls.push(id);
        const s = sessions.get(id);
        if (s) s.status = "running";
      }),
      stopSession: vi.fn(async (id: string) => {
        stopCalls.push(id);
        const s = sessions.get(id);
        if (s) s.status = "stopped";
      }),
      wakeSession: vi.fn(async (id: string) => {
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
  detectModelConfigFromDir: vi.fn(() => ({
    family: "qwen3",
    isMultimodal: false,
    supportsThinking: true,
    maxContextLength: 32768,
  })),
  resolveEffectiveModelFamily: vi.fn((_p: string, f?: string) => f || "qwen3"),
}));

import { ApiGateway } from "../src/main/api-gateway";
import { GATEWAY_SINGLE_MODEL_MODE_KEY } from "../src/shared/gatewaySettingsKeys";

function writeSafetensors(
  path: string,
  tensors: Record<string, { dtype: string; shape: number[]; byteLength: number }>,
): void {
  const header: Record<string, any> = {};
  let offset = 0;
  for (const [name, spec] of Object.entries(tensors)) {
    header[name] = {
      dtype: spec.dtype,
      shape: spec.shape,
      data_offsets: [offset, offset + spec.byteLength],
    };
    offset += spec.byteLength;
  }
  const headerBuf = Buffer.from(JSON.stringify(header), "utf8");
  const lenBuf = Buffer.alloc(8);
  lenBuf.writeBigUInt64LE(BigInt(headerBuf.length), 0);
  writeFileSync(path, Buffer.concat([lenBuf, headerBuf, Buffer.alloc(offset)]));
}

describe("Electron parity: opaque windows, Engram residency, sleep-wake, auxiliary smart-swap", () => {
  it("enforces opaque backgroundColor and transparent:false on every BrowserWindow", () => {
    const indexSrc = readFileSync(resolve(__dirname, "../src/main/index.ts"), "utf8");
    const sessionsSrc = readFileSync(resolve(__dirname, "../src/main/sessions.ts"), "utf8");
    for (const [name, src] of [
      ["index.ts", indexSrc],
      ["sessions.ts", sessionsSrc],
    ] as const) {
      const matches = [...src.matchAll(/new BrowserWindow\(\{([\s\S]*?)\}\)/g)];
      expect(matches.length, `${name} should define BrowserWindow`).toBeGreaterThan(0);
      for (const m of matches) {
        expect(m[1], `${name} BrowserWindow missing backgroundColor`).toContain("backgroundColor:");
        expect(m[1], `${name} BrowserWindow missing transparent: false`).toContain("transparent: false");
      }
    }
  });

  it("wires powerMonitor suspend/resume immediate idle sweep in SessionManager", () => {
    const sessionsSrc = readFileSync(resolve(__dirname, "../src/main/sessions.ts"), "utf8");
    expect(sessionsSrc).toContain("powerMonitor.on('suspend', this.handleSystemSuspend)");
    expect(sessionsSrc).toContain("powerMonitor.on('resume', this.handleSystemResume)");
    expect(sessionsSrc).toContain("this.checkIdleSessions('power_resume')");
    expect(sessionsSrc).toContain("idle_after_sleep");
  });

  it("discounts disk-backed Hy4 Engram embedding tables from launch GPU RAM residency", () => {
    const dir = join(
      tmpdir(),
      `vmlx-hy4-engram-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    );
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, "config.json"),
      JSON.stringify({
        model_type: "hy_v4_flash",
        text_config: { engram_layer_ids: [2, 12] },
      }),
    );
    // 2 disk-backed Engram BF16 tables (2000 bytes each) + 1 resident tensor (512 bytes)
    writeSafetensors(join(dir, "model-00001-of-00002.safetensors"), {
      "model.layers.1.engram_layer.multi_head_embedding.embedding.weight": {
        dtype: "BF16",
        shape: [100, 10],
        byteLength: 2000,
      },
      "model.layers.11.engram_layer.multi_head_embedding.embedding.weight": {
        dtype: "BF16",
        shape: [100, 10],
        byteLength: 2000,
      },
    });
    writeSafetensors(join(dir, "model-00002-of-00002.safetensors"), {
      "model.embed_tokens.weight": {
        dtype: "BF16",
        shape: [16, 16],
        byteLength: 512,
      },
    });
    writeFileSync(
      join(dir, "model.safetensors.index.json"),
      JSON.stringify({
        weight_map: {
          "model.layers.1.engram_layer.multi_head_embedding.embedding.weight":
            "model-00001-of-00002.safetensors",
          "model.layers.11.engram_layer.multi_head_embedding.embedding.weight":
            "model-00001-of-00002.safetensors",
          "model.embed_tokens.weight": "model-00002-of-00002.safetensors",
        },
      }),
    );

    expect(launchResidentProfileForModelType("hy_v4_flash").streamsWeights).toBe(true);
    const inspected = inspectEngramResidentWeights(dir);
    expect(inspected).toEqual({
      source: "indexed-tensor-headers",
      residentTensorBytes: 512,
      fileBackedEngramBytes: 4000,
      engramLayerCount: 2,
    });

    const est = estimateModelLaunchMemory(dir, 4512, 128 * 1024 ** 3);
    expect(est.source).toBe("indexed-tensor-headers");
    expect(est.fileBackedEngramBytes).toBe(4000);
    expect(est.expectedResidentBytes).toBe(512);
    expect(est.launchResidentBytes).toBe(512 + MODEL_LAUNCH_FIXED_OVERHEAD_BYTES);
    expect(est.launchAdmissionBytes).toBe(512 + MODEL_LAUNCH_FIXED_OVERHEAD_BYTES);
  });

  describe("Gateway auxiliary protection & single-model settle", () => {
    let backendA: Server;
    let backendB: Server;
    let portA: number;
    let portB: number;
    let gateway: ApiGateway;
    let gwPort: number;
    let receivedHeadersA: Record<string, any> = {};

    beforeEach(async () => {
      hoisted.reset();
      receivedHeadersA = {};
      hoisted.settings.set(GATEWAY_SINGLE_MODEL_MODE_KEY, "true");

      backendA = createServer((req, res) => {
        receivedHeadersA = { ...req.headers };
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "chatcmpl-a",
            object: "chat.completion",
            choices: [{ index: 0, message: { role: "assistant", content: "ok-a" }, finish_reason: "stop" }],
          }),
        );
      });
      backendB = createServer((_req, res) => {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            id: "chatcmpl-b",
            object: "chat.completion",
            choices: [{ index: 0, message: { role: "assistant", content: "ok-b" }, finish_reason: "stop" }],
          }),
        );
      });
      await new Promise<void>((r) => backendA.listen(0, "127.0.0.1", r));
      await new Promise<void>((r) => backendB.listen(0, "127.0.0.1", r));
      portA = (backendA.address() as AddressInfo).port;
      portB = (backendB.address() as AddressInfo).port;

      hoisted.sessions.set("sess-a", {
        id: "sess-a",
        type: "local",
        host: "127.0.0.1",
        port: portA,
        status: "running",
        modelName: "model-a",
        modelPath: "/models/model-a",
        config: "{}",
      });
      hoisted.sessions.set("sess-b", {
        id: "sess-b",
        type: "local",
        host: "127.0.0.1",
        port: portB,
        status: "stopped",
        modelName: "model-b",
        modelPath: "/models/model-b",
        config: "{}",
      });

      gateway = new ApiGateway();
      gwPort = await new Promise<number>((resolvePort, reject) => {
        const tmp = createServer();
        tmp.listen(0, "127.0.0.1", () => {
          const p = (tmp.address() as AddressInfo).port;
          tmp.close(() => resolvePort(p));
        });
        tmp.on("error", reject);
      });
      await gateway.start(gwPort, "127.0.0.1");
    });

    afterEach(async () => {
      delete process.env.VMLX_SINGLE_MODEL_SETTLE_MS;
      await gateway.stop();
      await new Promise<void>((r) => backendA.close(() => r()));
      await new Promise<void>((r) => backendB.close(() => r()));
    });

    it("blocks cross-model auxiliary swap with 409 without stopping active interactive session", async () => {
      const res = await fetch(`http://127.0.0.1:${gwPort}/v1/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-VMLX-Cache-Intent": "auxiliary",
        },
        body: JSON.stringify({
          model: "model-b",
          messages: [{ role: "user", content: "generate title" }],
          stream: false,
        }),
      });
      expect(res.status).toBe(409);
      const data = (await res.json()) as any;
      expect(data.error?.code).toBe("auxiliary_swap_blocked");
      expect(hoisted.stopCalls).toEqual([]);
      expect(hoisted.startCalls).toEqual([]);
      expect(hoisted.sessions.get("sess-a")?.status).toBe("running");

      // Same protection for Ollama /api/chat with body cache_intent: "auxiliary"
      const ollamaRes = await fetch(`http://127.0.0.1:${gwPort}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "model-b",
          cache_intent: "auxiliary",
          messages: [{ role: "user", content: "title" }],
          stream: false,
        }),
      });
      expect(ollamaRes.status).toBe(409);
      expect(hoisted.stopCalls).toEqual([]);
    });

    it("allows auxiliary request on already-running session without resetting idle timer", async () => {
      const res = await fetch(`http://127.0.0.1:${gwPort}/v1/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-VMLX-Cache-Intent": "auxiliary",
        },
        body: JSON.stringify({
          model: "model-a",
          messages: [{ role: "user", content: "title" }],
          stream: false,
        }),
      });
      expect(res.status).toBe(200);
      expect(receivedHeadersA["x-vmlx-cache-intent"]).toBe("auxiliary");
      expect(hoisted.touchCalls).toEqual([]);
    });

    it("applies configured single-model settle wait when smart-swapping interactive models", async () => {
      process.env.VMLX_SINGLE_MODEL_SETTLE_MS = "120";
      const t0 = Date.now();
      const res = await fetch(`http://127.0.0.1:${gwPort}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: "model-b",
          messages: [{ role: "user", content: "hello" }],
          stream: false,
        }),
      });
      const elapsed = Date.now() - t0;
      expect(res.status).toBe(200);
      expect(hoisted.stopCalls).toEqual(["sess-a"]);
      expect(hoisted.startCalls).toEqual(["sess-b"]);
      expect(hoisted.touchCalls).toEqual(["sess-b"]);
      expect(elapsed).toBeGreaterThanOrEqual(100);
    });
  });
});
