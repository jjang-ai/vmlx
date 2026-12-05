import { existsSync } from 'fs'
import { totalmem } from 'os'
import { describe, expect, it } from 'vitest'
import { detectModelConfigFromDir } from '../src/main/model-config-registry'
import { findBundledDflash2Drafter } from '../src/main/dflash2Bundle'
import { estimateModelFileBytes, estimateModelLaunchMemory } from '../src/main/modelLaunchMemory'
import { normalizeDetectedFamilyName } from '../src/shared/detectedFamilyNames'
import { isRuntimeVideoCapable } from '../src/shared/videoCapableFamilies'
import { historyIsStableAcrossToolAuthorization } from '../src/shared/nativeReasoningHistory'
import { resolveSlowFamilyTimeoutSeconds } from '../src/shared/slowFamilyTimeouts'

describe('qwen4-moe panel parity', () => {
  it('maps qwen4_moe / qwen4_moe_text consistently across shared helpers', () => {
    expect(normalizeDetectedFamilyName('qwen4_moe')).toBe('qwen4-moe')
    expect(normalizeDetectedFamilyName('qwen4_moe_text')).toBe('qwen4-moe')
    expect(isRuntimeVideoCapable({ normalizedFamily: 'qwen4-moe' })).toBe(true)
    expect(historyIsStableAcrossToolAuthorization('qwen4-moe')).toBe(true)
    expect(resolveSlowFamilyTimeoutSeconds(300, 'qwen4-moe')).toBe(900)
  })

  const liveBundle = '/Volumes/EricMLWork/models/OsaurusAI/Qwen4-35B-A3B-JANGHT2.3'
  it.skipIf(!existsSync(liveBundle))('detects Qwen4-35B-A3B-JANGHT2.3 efforts, bundled DFlash2, and 11.92 GiB SSD PLE discount', () => {
    const det = detectModelConfigFromDir(liveBundle)
    expect(det.family).toBe('qwen4-moe')
    expect(det.toolParser).toBe('qwen')
    expect(det.reasoningParser).toBe('qwen3')
    expect(det.isMultimodal).toBe(true)
    expect(det.defaultEnableThinking).toBe(true)
    expect(det.supportedReasoningEfforts).toEqual(['low', 'high', 'xhigh'])
    expect(det.defaultReasoningEffort).toBe('high')
    expect(det.nativeMtp?.supported).toBe(true)

    const df = findBundledDflash2Drafter(liveBundle)
    expect(df).toBe(`${liveBundle}/dflash2`)

    const fileBytes = estimateModelFileBytes(liveBundle)
    const mem = estimateModelLaunchMemory(liveBundle, fileBytes, totalmem())
    expect(mem.source).toBe('indexed-tensor-headers')
    // 11.92 GiB file-backed PLE table excluded (~12.8 GB decimal)
    expect(mem.fileBackedPleBytes).toBeGreaterThan(12e9)
    expect(mem.expectedResidentBytes).toBeLessThan(13e9)
  })
})
