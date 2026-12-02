import { mkdtempSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { afterEach, describe, expect, it } from 'vitest'
import { detectModelConfigFromDir } from '../src/main/model-config-registry'
import { normalizeDetectedFamilyName } from '../src/shared/detectedFamilyNames'

const tempDirs: string[] = []

function makeTempBundle(): string {
  const dir = mkdtempSync(join(tmpdir(), 'ling32-air-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    rmSync(dir, { recursive: true, force: true })
  }
})

describe('Ling-3.2-Air (bailing_moe_v3_vl) panel parity & Native MTP detection', () => {
  it('detects OsaurusAI/Ling-3.2-Air-JANGHT2.5 with glm47 tools, qwen3 reasoning, VL, and Layer-42 Native MTP', () => {
    const dir = makeTempBundle()
    writeFileSync(
      join(dir, 'config.json'),
      JSON.stringify({
        model_type: 'bailing_moe_v3_vl',
        vision_config: { depth: 27, hidden_size: 1152 },
        text_config: {
          model_type: 'bailing_hybrid',
          num_hidden_layers: 42,
          num_nextn_predict_layers: 1,
          max_position_embeddings: 1048576,
        },
      }),
    )
    writeFileSync(
      join(dir, 'jang_config.json'),
      JSON.stringify({
        format: 'jangtq2',
        architecture: 'bailing_moe_v3_vl',
        mtp: { included: true, layer_index: 42 },
      }),
    )
    writeFileSync(
      join(dir, 'chat_template.jinja'),
      '{%- if enable_thinking is not defined -%}{%- set enable_thinking = true -%}{%- endif -%}{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}',
    )
    writeFileSync(
      join(dir, 'model.safetensors.index.json'),
      JSON.stringify({
        weight_map: {
          'model.layers.0.attention.q_proj.weight': 'model-00001.safetensors',
          'model.layers.42.eh_proj.weight': 'model-00008.safetensors',
          'model.visual.patch_embed.proj.weight': 'model-00008.safetensors',
        },
      }),
    )

    const detected = detectModelConfigFromDir(dir)
    expect(detected.family).toBe('ling3-vl')
    expect(detected.cacheType).toBe('hybrid')
    expect(detected.toolParser).toBe('glm47')
    expect(detected.reasoningParser).toBe('qwen3')
    expect(detected.supportsThinking).toBe(true)
    expect(detected.supportsInstructMode).toBe(true)
    expect(detected.honorsEnableThinking).toBe(true)
    expect(detected.thinkInTemplate).toBe(true)
    expect(detected.isMultimodal).toBe(true)
    expect(detected.usePagedCache).toBe(false)
    expect(detected.maxContextLength).toBe(1048576)

    const mtp = detected.nativeMtp
    expect(mtp).toBeDefined()
    expect(mtp?.supported).toBe(true)
    expect(mtp?.runtimeScope).toBe('text+vl')
    expect(mtp?.defaultMode).toBe('auto')
    expect(mtp?.depth).toBe(1)
  })

  it('preserves legacy bailing_hybrid -> ling plain-chat contract and normalizes ling3_vl', () => {
    const dir = makeTempBundle()
    writeFileSync(
      join(dir, 'config.json'),
      JSON.stringify({
        model_type: 'bailing_hybrid',
        num_hidden_layers: 32,
      }),
    )
    const legacy = detectModelConfigFromDir(dir)
    expect(legacy.family).toBe('ling')
    expect(legacy.toolParser).toBe('deepseek')
    expect(legacy.supportsThinking).toBeFalsy()

    expect(normalizeDetectedFamilyName('ling3_vl')).toBe('ling3-vl')
    expect(normalizeDetectedFamilyName('bailing_moe_v3_vl')).toBe('ling3-vl')
    expect(normalizeDetectedFamilyName('bailing_hybrid')).toBe('ling')
  })
})
