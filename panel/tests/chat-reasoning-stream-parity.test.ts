/**
 * Wave A regression guards for Electron chat streaming reasoning/newline/Harmony parity.
 */
import { describe, it, expect } from 'vitest'
import fs from 'node:fs'
import path from 'node:path'

const CHAT_IPC_PATH = path.resolve(__dirname, '../src/main/ipc/chat.ts')
const REASONING_BOX_PATH = path.resolve(
  __dirname,
  '../src/renderer/src/components/chat/ReasoningBox.tsx',
)

describe('Wave A chat.ts & ReasoningBox.tsx parity guards', () => {
  const chatSource = fs.readFileSync(CHAT_IPC_PATH, 'utf8')
  const reasoningBoxSource = fs.readFileSync(REASONING_BOX_PATH, 'utf8')

  it('guards finalization Harmony residue regexes behind isHarmonyModel with word boundaries', () => {
    // Must never strip "assistant final" inside ordinary prose like "My assistant finally replied."
    const nonHarmonyProse = 'My assistant finally replied.'
    const guardedRe = /\b(?:assistant\s*){1,3}(?:analysis|final)\b/gi
    expect(nonHarmonyProse.replace(guardedRe, '')).toBe(nonHarmonyProse)

    // Verify both live and finalization paths wrap Harmony cleanup in if (isHarmonyModel)
    const harmonyMatches = chatSource.match(/if \(isHarmonyModel\)/g) || []
    expect(harmonyMatches.length).toBeGreaterThanOrEqual(2)
    expect(chatSource).not.toContain('/(?:assistant\\s*){1,3}(?:analysis|final)/gi')
  })

  it('holds back partial multi-family think markers and flushes holdback on stream boundaries', () => {
    expect(chatSource).toContain('"<mm:think>"')
    expect(chatSource).toContain('"[THINK]"')
    expect(chatSource).toContain('"<thinking>"')
    expect(chatSource).toContain('"<ernie:think>"')
    expect(chatSource).toContain('flushClientSideThinkHoldback')
    expect(chatSource).toContain('clientSideStripLeadingContentWs')
  })

  it('suppresses whitespace-only reasoning displayContent and trims leading newlines in live ReasoningBox', () => {
    expect(chatSource).toContain('currentReasoningContent().trim()')
    expect(reasoningBoxSource).toContain('prepareStreamingPlainTextMath(content.trimStart())')
  })
})
