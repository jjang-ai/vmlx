import { describe, it, expect } from "vitest";
import { readFileSync } from "fs";
import { join } from "path";

const PANEL_SRC = join(__dirname, "..", "src");

describe("Remote session auth persistence & cookie isolation (issue #260)", () => {
  it("remoteFetch sets credentials: 'omit' by default so Electron cookies never leak into Bearer API calls", () => {
    const chatSrc = readFileSync(join(PANEL_SRC, "main/ipc/chat.ts"), "utf-8");
    const match = chatSrc.match(/const remoteFetch:[\s\S]*?net\.fetch\([^\n]+/);
    expect(match).not.toBeNull();
    expect(match![0]).toContain('credentials: "omit"');
  });

  it("createRemoteSession preserves stored remoteApiKey when omitted on update/reconnect", () => {
    const sessionsSrc = readFileSync(
      join(PANEL_SRC, "main/sessions.ts"),
      "utf-8",
    );
    const start = sessionsSrc.indexOf("async createRemoteSession(");
    expect(start).toBeGreaterThan(-1);
    const body = sessionsSrc.slice(start, start + 1200);
    expect(body).toContain("if (params.remoteApiKey !== undefined)");
    expect(body).toContain("updates.remoteApiKey = params.remoteApiKey");
    expect(body).toContain("if (params.remoteOrganization !== undefined)");
  });

  it("detects unrecoverable encrypted remote API keys before falsely succeeding on public /v1/models", () => {
    const dbSrc = readFileSync(join(PANEL_SRC, "main/database.ts"), "utf-8");
    expect(dbSrc).toContain("hasUnrecoverableRemoteApiKey(id: string): boolean");
    expect(dbSrc).toContain('if (!raw || !raw.startsWith("enc:")) return false;');

    const sessionsSrc = readFileSync(
      join(PANEL_SRC, "main/sessions.ts"),
      "utf-8",
    );
    const start = sessionsSrc.indexOf("private async _connectRemoteSession(");
    expect(start).toBeGreaterThan(-1);
    const body = sessionsSrc.slice(start, start + 900);
    expect(body).toContain("db.hasUnrecoverableRemoteApiKey(session.id)");
    expect(body).toContain("macOS Keychain");
  });
});
