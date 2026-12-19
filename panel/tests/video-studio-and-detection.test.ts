import { describe, expect, it } from 'vitest'
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { detectVideoModelForLocalDirectory, inspectLocalVideoModel } from '../src/shared/videoLocalModel'
import { resolveImageModelForLocalDirectory, resolveLocalImageModelDirectory } from '../src/shared/imageLocalModel'
import { videoRuntimeSnapshot } from '../src/shared/videoCapabilities'
import { consolePageForMode, restoreAppMode } from '../src/renderer/src/lib/consoleNavigation'
import { buildVideoCurl, buildVideoPython, buildVideoJavaScript } from '../src/renderer/src/components/api/CodeSnippets'
import { readFileSync } from 'fs'

function withTempDir(fn: (dir: string) => void): void {
  const dir = mkdtempSync(join(tmpdir(), 'vmlx-media-test-'))
  try {
    fn(dir)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

describe('Zero-regex local video & image bundle detection', () => {
  it('detects MiniMax H3 Video & Turbo strictly from JSON metadata even on opaque folder names', () => {
    withTempDir((root) => {
      const opaque = join(root, 'folder_alpha_999')
      mkdirSync(opaque)
      writeFileSync(join(opaque, 'config.json'), JSON.stringify({
        model_type: 'minimax_h3',
        partition: 'video',
        turbo: true,
        default_steps: 8,
        quantization: { bits: 4 },
      }))
      const det = detectVideoModelForLocalDirectory(opaque)
      expect(det).not.toBeNull()
      expect(det?.family).toBe('minimax_h3')
      expect(det?.modelId).toBe('minimax-h3-turbo')
      expect(det?.turbo).toBe(true)
      expect(det?.quantize).toBe(4)

      const inspected = inspectLocalVideoModel(opaque)
      expect(inspected.success).toBe(true)
      if (inspected.success) expect(inspected.detected?.family).toBe('minimax_h3')
    })
  })

  it('does NOT misclassify MiniMax H3 Image-only bundle as Video, and detects it as Image Turbo', () => {
    withTempDir((root) => {
      const opaque = join(root, 'completely_unrelated_name')
      mkdirSync(join(opaque, 'diffusion_models'), { recursive: true })
      mkdirSync(join(opaque, 'vae'), { recursive: true })
      writeFileSync(join(opaque, 'config.json'), JSON.stringify({
        model_type: 'minimax_h3_image',
        partition: 'image',
        pdd_sigmas: [1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
      }))
      writeFileSync(join(opaque, 'vae', 'config.json'), JSON.stringify({ latent_channels: 24 }))

      expect(detectVideoModelForLocalDirectory(opaque)).toBeNull()
      const imgRes = resolveLocalImageModelDirectory(opaque, 0)
      expect(imgRes?.kind).toBe('model')
      const imgDef = resolveImageModelForLocalDirectory(opaque)
      expect(imgDef?.id).toBe('minimax-h3-image-turbo')
      expect(imgDef?.mfluxClass).toBe('MiniMaxH3Image')
    })
  })

  it('detects Wan 2.2, LTX-2 Turbo, and Ideogram 4 from metadata without name regex', () => {
    withTempDir((root) => {
      const wanDir = join(root, 'opaque_w')
      mkdirSync(wanDir)
      writeFileSync(join(wanDir, 'config.json'), JSON.stringify({
        model_type: 'ti2v',
        t5_vocab_size: 256384,
        vae_stride: [4, 8, 8],
      }))
      expect(detectVideoModelForLocalDirectory(wanDir)?.family).toBe('wan')

      const ltxDir = join(root, 'opaque_l')
      mkdirSync(ltxDir)
      writeFileSync(join(ltxDir, 'model_index.json'), JSON.stringify({
        _class_name: 'LTX2Pipeline',
        distilled: true,
      }))
      const ltxDet = detectVideoModelForLocalDirectory(ltxDir)
      expect(ltxDet?.family).toBe('ltx2')
      expect(ltxDet?.modelId).toBe('ltx-2-turbo')
      expect(ltxDet?.turbo).toBe(true)

      const ideoDir = join(root, 'opaque_i')
      mkdirSync(join(ideoDir, 'transformer'), { recursive: true })
      mkdirSync(join(ideoDir, 'unconditional_transformer'), { recursive: true })
      expect(resolveLocalImageModelDirectory(ideoDir, 0)?.kind).toBe('model')
      expect(resolveImageModelForLocalDirectory(ideoDir)?.id).toBe('ideogram-4')
    })
  })

  it('parses /health video snapshot, supports video console navigation, and fixes all ImageModelPicker class values', () => {
    const snap = videoRuntimeSnapshot({
      status: 'healthy',
      model_loaded: true,
      model_type: 'video',
      video: { loaded: true, family: 'minimax_h3', turbo_supported: true, turbo_default: true, max_reference_images: 9 },
    })
    expect(snap.status).toBe('running')
    expect(snap.capabilities?.family).toBe('minimax_h3')
    expect(snap.capabilities?.max_reference_images).toBe(9)

    expect(consolePageForMode('video')).toBe('chat')
    expect(restoreAppMode('video')).toBe('video')

    expect(buildVideoCurl('http://127.0.0.1:8080', null, 'minimax-h3-turbo')).toContain('/v1/videos/generations')
    expect(buildVideoPython('http://127.0.0.1:8080', 'secret', 'minimax-h3-turbo')).toContain('"turbo": True')
    expect(buildVideoJavaScript('http://127.0.0.1:8080', null, 'minimax-h3-turbo')).toContain('/v1/videos/generations')

    // Regression guard: ensure the 5 previously broken mfluxClass dropdown values stay fixed
    const pickerSrc = readFileSync(join(__dirname, '../src/renderer/src/components/image/ImageModelPicker.tsx'), 'utf8')
    expect(pickerSrc).toContain('value="FIBOEdit"')
    expect(pickerSrc).toContain('value="MOSSImage"')
    expect(pickerSrc).toContain('value="MingImage"')
    expect(pickerSrc).toContain('value="BooguImage"')
    expect(pickerSrc).toContain('value="LensImage"')
    expect(pickerSrc).not.toContain('value="FiboEdit"')
    expect(pickerSrc).not.toContain('value="Moss"')
    expect(pickerSrc).not.toContain('value="Ming"')
    expect(pickerSrc).not.toContain('value="Boogu"')
    expect(pickerSrc).not.toContain('value="Lens"')
  })
})
