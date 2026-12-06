import { afterEach, describe, expect, it } from 'vitest'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { detectModelConfigFromDir } from '../src/main/model-config-registry'
import {
  bundledDsparkDefault,
  bundledDsparkMethod,
  findBundledDsparkDrafter,
} from '../src/main/dsparkBundle'
import { buildNativeMtpLaunchArgs, resolveNativeMtpStartupMode } from '../src/shared/nativeMtpLaunchArgs'

const tempDirs: string[] = []

function makeBundle(
  config: Record<string, unknown>,
  jangConfig?: Record<string, unknown>,
  weightKeys?: string[],
): string {
  const dir = mkdtempSync(join(tmpdir(), 'vmlx-specdec-priority-'))
  tempDirs.push(dir)
  writeFileSync(join(dir, 'config.json'), JSON.stringify(config, null, 2))
  if (jangConfig) {
    writeFileSync(join(dir, 'jang_config.json'), JSON.stringify(jangConfig, null, 2))
  }
  if (weightKeys && weightKeys.length > 0) {
    const weight_map: Record<string, string> = {}
    for (const k of weightKeys) weight_map[k] = 'model-00001-of-00001.safetensors'
    writeFileSync(join(dir, 'model.safetensors.index.json'), JSON.stringify({ weight_map }))
    writeFileSync(join(dir, 'model-00001-of-00001.safetensors'), Buffer.alloc(16))
  }
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()
    if (dir) rmSync(dir, { recursive: true, force: true })
  }
})

describe('Speculative auto-detection, default-ON, and strict priority', () => {
  it('detects LiLiCorr structurally with defaultMode auto (ON by default) even when native MTP exists', () => {
    const dir = makeBundle(
      { model_type: 'nemotron_h', num_hidden_layers: 52, mtp_num_hidden_layers: 2 },
      undefined,
      ['mtp.layers.0.mixer.in_proj.weight'],
    )
    const lilicorrDir = join(dir, 'lilicorr')
    mkdirSync(lilicorrDir, { recursive: true })
    writeFileSync(
      join(lilicorrDir, 'config.json'),
      JSON.stringify({
        architectures: ['LiLiCorrDraftModel'],
        dflash_config: { lilicorr_enabled: true },
        block_size: 8,
        hidden_size: 4096,
      }),
    )
    writeFileSync(join(lilicorrDir, 'model.safetensors'), Buffer.alloc(16))

    const detected = detectModelConfigFromDir(dir)
    expect(detected.nativeMtp?.supported).toBe(true)
    expect(detected.nativeMtp?.adapter).toBe('nemotron_lilicorr')
    expect(detected.nativeMtp?.defaultMode).toBe('auto')
    expect(detected.nativeMtp?.depthSource).toBe('lilicorr-bundled')
    expect(
      resolveNativeMtpStartupMode(detected.family, undefined, detected.nativeMtp?.defaultMode),
    ).toBe('adaptive')
  })

  it('detects Native MTP for qwen4_exp_vl, qwen4_moe_vl, and jang_config mtp.num_hidden_layers', () => {
    for (const modelType of ['qwen4_exp_vl', 'qwen4_moe_vl']) {
      const dir = makeBundle(
        { model_type: modelType, text_config: { model_type: 'qwen4_exp_text', num_hidden_layers: 48 } },
        { mtp: { num_hidden_layers: 1 } },
        ['mtp.layers.0.self_attn.q_proj.weight', 'mtp.fc.weight', 'mtp.norm.weight'],
      )
      const detected = detectModelConfigFromDir(dir)
      expect(detected.nativeMtp?.supported).toBe(true)
      expect(detected.nativeMtp?.depth).toBeGreaterThanOrEqual(1)
      expect(
        resolveNativeMtpStartupMode(detected.family, undefined, detected.nativeMtp?.defaultMode),
      ).toBe('adaptive')
    }
  })

  it('excludes Nano Omni (config_omni.json) from nemotron_h Native MTP detection', () => {
    const dir = makeBundle(
      { model_type: 'nemotron_h', mtp_num_hidden_layers: 1 },
      undefined,
      ['mtp.layers.0.mixer.in_proj.weight'],
    )
    writeFileSync(join(dir, 'config_omni.json'), JSON.stringify({ omni: true }))
    const detected = detectModelConfigFromDir(dir)
    expect(detected.nativeMtp).toBeUndefined()
  })

  it('detects bundled DFly2/DSpark structurally and gives DFlash2 strict priority over DSpark & Native MTP', () => {
    const dir = makeBundle({
      model_type: 'lyber_hy4',
      text_config: { model_type: 'lyber_hy4_text', num_hidden_layers: 48 },
    })
    const dflyDir = join(dir, 'dfly2')
    mkdirSync(dflyDir, { recursive: true })
    writeFileSync(join(dflyDir, 'config.json'), JSON.stringify({ model_type: 'hy4_dfly2', block_size: 4 }))
    writeFileSync(join(dflyDir, 'model.safetensors'), Buffer.alloc(16))

    const drafterPath = findBundledDsparkDrafter(dir)
    expect(drafterPath).toBe(dflyDir)
    expect(bundledDsparkMethod(dir)).toBe('dfly2')
    expect(bundledDsparkDefault(dir)).toBe(true)

    // When DFlash2 or DSpark/DFly2 is active, Native MTP is explicitly disabled.
    expect(
      buildNativeMtpLaunchArgs({
        supported: true,
        mode: 'adaptive',
        externalSpeculativeActive: true,
      }),
    ).toEqual(['--disable-native-mtp'])
  })

  it('filters standalone drafter models out of chat model discovery and exposes SpecDec controls without name regex', () => {
    const modelsIpc = readFileSync('src/main/ipc/models.ts', 'utf8')
    expect(modelsIpc).toContain('LiLiCorrDraftModel')
    expect(modelsIpc).toContain('hy4_dfly2')
    expect(modelsIpc).toContain('configDeclaresMimoDflash')

    const configForm = readFileSync(
      'src/renderer/src/components/sessions/SessionConfigForm.tsx',
      'utf8',
    )
    expect(configForm).toContain('bundledDspark')
    expect(configForm).toContain('detectedNativeMtp')
    expect(configForm).toContain('dsparkOverridden')
    // Library drafter discovery must run structurally for all model families (not gated on qwen38Dense27b).
    const modelsDiscovery = readFileSync('src/main/ipc/models.ts', 'utf8')
    expect(modelsDiscovery).toContain('bundledDraftFits')
  })
})
