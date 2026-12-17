import { describe, expect, it } from 'vitest'
import { IMAGE_MODELS, getImageModel } from '../src/shared/imageModels'
import { VIDEO_MODELS, getVideoModel } from '../src/shared/videoModels'
import { imageEditBody } from '../src/shared/imageNativeInputs'

describe('Expanded Image & Video Model Registries + Multi-Ref Edit', () => {
  it('registers MiniMax H3 Image, FLUX 3 Klein, Ideogram 4 quants, Qwen Image 2.1 Turbo quants, and Edit 2511', () => {
    expect(IMAGE_MODELS.length).toBeGreaterThanOrEqual(29)
    expect(getImageModel('minimax-h3-image')?.quantizeOptions).toEqual([4, 8, 0])
    expect(getImageModel('ideogram-4')?.quantizeOptions).toEqual([4, 8, 0])
    expect(getImageModel('qwen-image-2.1-turbo')?.quantizeOptions).toEqual([4, 6, 8, 0])
    expect(getImageModel('flux3-image-klein')?.mfluxClass).toBe('Flux3Klein')
    expect(getImageModel('flux3-image-klein-edit')?.mfluxClass).toBe('Flux3KleinEdit')
    expect(getImageModel('qwen-image-edit-2511')?.quantizeOptions).toEqual([3, 4, 6, 8, 0])
    expect(getImageModel('krea-2')?.mfluxClass).toBe('Krea2')
    expect(getImageModel('fibo2-edit-turbo')?.mfluxClass).toBe('Fibo2Edit')
  })

  it('registers Wan 2.1/2.2, LTX-2.3/2.5, MiniMax H3/Turbo, and Seedance video models', () => {
    expect(VIDEO_MODELS.length).toBeGreaterThanOrEqual(9)
    expect(getVideoModel('wan2.2-ti2v-5b')?.family).toBe('wan')
    expect(getVideoModel('ltx-2.5')?.supportsAudio).toBe(true)
    expect(getVideoModel('minimax-h3-turbo')?.defaultSteps).toBe(8)
    expect(getVideoModel('seedance-2.0')?.remoteOnly).toBe(true)
  })

  it('serializes multi-reference images and advanced edit params cleanly in imageEditBody', () => {
    const body = imageEditBody({
      model: 'qwen-image-2.1',
      prompt: 'Combine both subjects',
      imageBase64: 'data:image/png;base64,AAA',
      referenceImagesBase64: ['data:image/png;base64,BBB', 'CCC'],
      width: 1024,
      height: 1024,
      steps: 8,
      guidance: 1.0,
      strength: 0.75,
      scheduler: 'linear',
      useKvCache: true,
      outputFormat: 'webp',
    })
    expect(body.image).toBe('AAA')
    expect(body.images).toEqual(['AAA', 'BBB', 'CCC'])
    expect(body.scheduler).toBe('linear')
    expect(body.use_kv_cache).toBe(true)
    expect(body.output_format).toBe('webp')
  })
})
