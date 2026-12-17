import { describe, expect, it } from "vitest"
import { readFileSync } from "node:fs"
import { resolve } from "node:path"

describe("InlineToolCall DiffView non-string resilience (mlxstudio#136)", () => {
  it("normalizes non-string oldText/newText before calling .split()", () => {
    const src = readFileSync(
      resolve(__dirname, "../src/renderer/src/components/chat/InlineToolCall.tsx"),
      "utf-8"
    )
    expect(src).toContain("function normalizeDiffText(value: unknown): string")
    expect(src).toContain("const normalizedOld = normalizeDiffText(oldText)")
    expect(src).toContain("const normalizedNew = normalizeDiffText(newText)")
    expect(src).not.toContain("newText.split(")
    expect(src).not.toContain("oldText.split(")
  })
})
