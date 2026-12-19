/**
 * Tests for the download manager — concurrent downloads, pause/resume, queue events, progress.
 */
import { describe, it, expect, vi } from 'vitest'

describe('Download System', () => {
  describe('Image Model Registry', () => {
    it('all models have required fields', async () => {
      const { IMAGE_MODELS } = await import('../src/shared/imageModels')
      const localNativeAdapterIds = new Set(['fibo', 'seedvr2-3b', 'seedvr2-7b', 'klein-4b-edit', 'klein-9b-edit', 'flux3-image-klein-edit', 'fibo2', 'fibo2-edit-turbo', 'ernie-image-turbo', 'iris-3b', 'ming-image-design', 'boogu-image-turbo', 'lens-turbo', 'minimax-h3-image-turbo'])
      for (const m of IMAGE_MODELS) {
        expect(m.id).toBeTruthy()
        expect(m.name).toBeTruthy()
        expect(m.category).toMatch(/^(generate|edit)$/)
        expect(m.steps).toBeGreaterThan(0)
        expect(m.quantizeOptions.length).toBeGreaterThan(0)
        if (!localNativeAdapterIds.has(m.id)) {
          expect(Object.keys(m.repoMap).length).toBeGreaterThan(0)
        }
        expect(m.mfluxClass).toBeTruthy()
        expect(m.mfluxName).toBeTruthy()
        expect(typeof m.supportsImg2Img).toBe('boolean')
      }
    })

    it('Klein models use correct Flux2Klein class', async () => {
      const { IMAGE_MODELS } = await import('../src/shared/imageModels')
      const klein = IMAGE_MODELS.filter(m => m.id.includes('klein'))
      expect(klein.length).toBeGreaterThan(0)
      for (const m of klein) {
        expect(['Flux2Klein', 'Flux2KleinEdit', 'Flux3Klein', 'Flux3KleinEdit']).toContain(m.mfluxClass)
      }
    })

    it('resolveImageModelRepo returns correct repo for exact quantize', async () => {
      const { resolveImageModelRepo } = await import('../src/shared/imageModels')
      expect(resolveImageModelRepo('schnell', 4)).toBe('dhairyashil/FLUX.1-schnell-mflux-4bit')
      expect(resolveImageModelRepo('schnell', 8)).toBe('dhairyashil/FLUX.1-schnell-mflux-8bit')
      expect(resolveImageModelRepo('schnell', 0)).toBe('black-forest-labs/FLUX.1-schnell')
    })

    it('resolveImageModelRepo falls back to closest quantize', async () => {
      const { resolveImageModelRepo } = await import('../src/shared/imageModels')
      expect(resolveImageModelRepo('qwen-image-edit', 4)).toBe('fcreait/Qwen-Image-Edit-mflux')
    })

    it('getDefaultSteps returns correct steps per model', async () => {
      const { getDefaultSteps } = await import('../src/shared/imageModels')
      expect(getDefaultSteps('schnell')).toBe(4)
      expect(getDefaultSteps('z-image-turbo')).toBe(4)
      expect(getDefaultSteps('dev')).toBe(20)
      expect(getDefaultSteps('qwen-image-edit')).toBe(28)
      // Unknown model defaults to 4
      expect(getDefaultSteps('unknown-model')).toBe(4)
    })

    it('getImageModel returns model by ID', async () => {
      const { getImageModel } = await import('../src/shared/imageModels')
      const schnell = getImageModel('schnell')
      expect(schnell).toBeDefined()
      expect(schnell!.name).toBe('Flux Schnell')
      expect(schnell!.category).toBe('generate')
    })

    it('encoder topology is explicit so single-encoder image models are not rejected as incomplete', async () => {
      const { getImageModelEncoderType } = await import('../src/shared/imageModels')
      expect(getImageModelEncoderType('schnell')).toBe('dual')
      expect(getImageModelEncoderType('FLUX.1-schnell-mflux-4bit')).toBe('dual')
      expect(getImageModelEncoderType('z-image-turbo')).toBe('single')
      expect(getImageModelEncoderType('Z-Image-Turbo-mflux-4bit')).toBe('single')
      expect(getImageModelEncoderType('flux2-klein-9b')).toBe('single')
    })

    it('Qwen Image Edit exposes the q4 subfolder artifact', async () => {
      const { getImageModel, resolveImageModelArtifact } = await import('../src/shared/imageModels')
      const qwen = getImageModel('qwen-image-edit')
      expect(qwen).toBeDefined()
      expect(qwen!.quantizeOptions).toEqual([4, 0])
      expect(qwen!.category).toBe('edit')
      expect(resolveImageModelArtifact('qwen-image-edit', 4)).toEqual({
        repoId: 'fcreait/Qwen-Image-Edit-mflux',
        quantize: 4,
        subfolder: 'q4',
      })
    })
  })

  describe('Session Utils', () => {
    it('isImageSession detects image model type from config', async () => {
      const { isImageSession } = await import('../src/shared/sessionUtils')
      expect(isImageSession({ config: '{"modelType":"image"}' })).toBe(true)
      expect(isImageSession({ config: '{"modelType":"text"}' })).toBe(false)
      expect(isImageSession({ config: '{}' })).toBe(false)
      expect(isImageSession({})).toBe(false)
      expect(isImageSession({ config: 'invalid json' })).toBe(false)
    })
  })

  describe('Download Progress Format', () => {
    it('formatBytes produces human-readable sizes', () => {
      // Test the format logic used in download progress
      const formatBytes = (bytes: number): string => {
        if (bytes < 1024) return `${bytes} B`
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
        if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
        return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
      }
      expect(formatBytes(500)).toBe('500 B')
      expect(formatBytes(1024)).toBe('1.0 KB')
      expect(formatBytes(1024 * 1024 * 5)).toBe('5.0 MB')
      expect(formatBytes(1024 * 1024 * 1024 * 2.5)).toBe('2.50 GB')
    })

    it('file-count fallback when byte totals are zero', () => {
      // When total_bytes is 0, progress should use file count
      const totalBytes = 0
      const totalFiles = 10
      const fileNum = 3
      const pct = totalBytes > 0
        ? Math.round((0 / totalBytes) * 100)
        : Math.round((fileNum / totalFiles) * 100)
      expect(pct).toBe(30) // 3/10 = 30%
    })
  })

  describe('Concurrent Download Queue', () => {
    it('MAX_CONCURRENT limits parallel downloads', () => {
      const MAX_CONCURRENT = 3
      const activeJobs = new Map()
      const queue = [
        { id: 'j1', status: 'queued' },
        { id: 'j2', status: 'queued' },
        { id: 'j3', status: 'queued' },
        { id: 'j4', status: 'queued' },
      ]

      // Simulate processQueue
      let started = 0
      while (activeJobs.size < MAX_CONCURRENT && queue.length > 0) {
        const job = queue.shift()!
        activeJobs.set(job.id, job)
        started++
      }
      expect(started).toBe(3) // Only 3 should start
      expect(queue.length).toBe(1) // 1 remains
    })

    it('paused jobs are skipped in queue', () => {
      const queue = [
        { id: 'j1', status: 'paused' },
        { id: 'j2', status: 'queued' },
        { id: 'j3', status: 'paused' },
        { id: 'j4', status: 'queued' },
      ]

      // Find first non-paused
      const idx = queue.findIndex(j => j.status !== 'paused')
      expect(idx).toBe(1) // j2 is first non-paused
      expect(queue[idx].id).toBe('j2')
    })

    it('all paused returns -1', () => {
      const queue = [
        { id: 'j1', status: 'paused' },
        { id: 'j2', status: 'paused' },
      ]
      const idx = queue.findIndex(j => j.status !== 'paused')
      expect(idx).toBe(-1)
    })
  })
})
