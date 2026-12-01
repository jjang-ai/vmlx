import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import {
  buildFp8KvCacheLaunchArgs,
  isFp8KvCacheCompatible,
  isFp8KvCacheEffective,
} from '../src/shared/fp8KvCachePolicy'
import { bundledDsparkMethod, findBundledDsparkDrafter } from '../src/main/dsparkBundle'
import { detectModelConfigFromDir } from '../src/main/model-config-registry'

const read = (rel: string) => readFileSync(resolve(__dirname, '..', rel), 'utf8')

describe('Native FP8 KV cache and DFly2 / VL MTP parity', () => {
  it('computes identical launch args and compatibility across standard, hybrid, and composite families', () => {
    expect(isFp8KvCacheCompatible({ family: 'qwen3' })).toBe(true)
    expect(isFp8KvCacheCompatible({ family: 'nemotron-h' })).toBe(true)
    expect(isFp8KvCacheCompatible({ family: 'gemma4' })).toBe(true)
    expect(isFp8KvCacheCompatible({ family: 'lyber-hy4' })).toBe(false)
    expect(isFp8KvCacheCompatible({ family: 'deepseek-v4' })).toBe(false)
    expect(isFp8KvCacheCompatible({ family: 'qwen3', isTurboQuant: true })).toBe(false)

    expect(buildFp8KvCacheLaunchArgs({ mode: 'auto', family: 'qwen3' })).toEqual([])
    expect(buildFp8KvCacheLaunchArgs({ mode: 'on', family: 'qwen3' })).toEqual(['--fp8-kv-cache', 'on'])
    expect(buildFp8KvCacheLaunchArgs({ mode: 'off', family: 'qwen3' })).toEqual(['--fp8-kv-cache', 'off'])
    expect(buildFp8KvCacheLaunchArgs({ mode: 'on', family: 'lyber-hy4' })).toEqual([])

    expect(isFp8KvCacheEffective({ mode: 'auto', family: 'qwen3', detectedFp8AttentionKv: true })).toBe(true)
    expect(isFp8KvCacheEffective({ mode: 'off', family: 'qwen3', detectedFp8AttentionKv: true })).toBe(false)
  })

  it('wires buildFp8KvCacheLaunchArgs into both sessions.ts and SessionSettings.tsx plus ? compatibility guide', () => {
    const main = read('src/main/sessions.ts')
    const preview = read('src/renderer/src/components/sessions/SessionSettings.tsx')
    const form = read('src/renderer/src/components/sessions/SessionConfigForm.tsx')
    expect(main).toContain('buildFp8KvCacheLaunchArgs(')
    expect(preview).toContain('buildFp8KvCacheLaunchArgs(')
    expect(form).toContain('data-vmlx-control="fp8-kv-help"')
    expect(form).toContain('data-vmlx-control="setting-fp8KvCache"')
  })

  it('auto-detects bundled DFly2 for both lyber_hy4_text and outer lyber_hy4 configs', () => {
    const root = mkdtempSync(join(tmpdir(), 'vmlx-hy4-test-'))
    try {
      writeFileSync(join(root, 'config.json'), JSON.stringify({
        model_type: 'lyber_hy4',
        text_config: { model_type: 'lyber_hy4_text' },
      }))
      const dflyDir = join(root, 'dfly2')
      mkdirSync(dflyDir)
      writeFileSync(join(dflyDir, 'config.json'), JSON.stringify({ model_type: 'hy4_dfly2' }))
      writeFileSync(join(dflyDir, 'model.safetensors.index.json'), JSON.stringify({ weight_map: {} }))

      expect(findBundledDsparkDrafter(root)).toBe(dflyDir)
      expect(bundledDsparkMethod(root)).toBe('dfly2')
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })

  it('auto-detects FP8 KV scales and mixed FP8+MXFP4 metadata strictly from config.json + index without regex', () => {
    const root = mkdtempSync(join(tmpdir(), 'vmlx-fp8-detect-'))
    try {
      writeFileSync(join(root, 'config.json'), JSON.stringify({
        model_type: 'qwen3',
        quantization_config: {
          quant_method: 'compressed-tensors',
          kv_cache_scheme: { num_bits: 8, type: 'float' },
          config_groups: {
            attn: { format: 'float-quantized', weights: { num_bits: 8, type: 'float' } },
            mlp: { format: 'mxfp4-pack-quantized', weights: { num_bits: 4, type: 'float' } },
          },
        },
      }))
      const detected = detectModelConfigFromDir(root)
      expect(detected.fp8AttentionKv).toBe(true)
      expect(detected.fp8WeightScheme).toBe('mixed_fp8_mxfp4')
    } finally {
      rmSync(root, { recursive: true, force: true })
    }
  })
})
