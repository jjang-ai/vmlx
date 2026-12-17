import { describe, expect, it } from 'vitest'
import {
  isMediaGenerationCandidate,
  isMfluxImageCandidate,
  mlxMediaSearchParams,
} from '../src/shared/mfluxImageDiscovery'

describe('Image & Video HuggingFace discovery matching', () => {
  it('accepts strict mflux image models', () => {
    const repo = {
      id: 'filipstrand/FLUX.1-schnell-mflux-4bit',
      library_name: 'mflux',
      pipeline_tag: 'text-to-image',
      tags: ['mflux', 'safetensors'],
      siblings: [
        { rfilename: 'transformer/model.safetensors' },
        { rfilename: 'text_encoder/model.safetensors' },
      ],
    }
    expect(isMfluxImageCandidate(repo)).toBe(true)
    expect(isMediaGenerationCandidate(repo)).toBe(true)
  })

  it('accepts curated pure-MLX image & video repos (MiniMax H3, Wan 2.2, LTX-2.5, Ideogram 4, Qwen Image 2.1)', () => {
    for (const id of [
      'ddalcu/MiniMax-H3-Image-MLX-Serve-4bit',
      'goodmai/Wan2.2-TI2V-5B-PV-MACaQ-4bit-MXFP4-MLX',
      'pipenetwork/MiniMax-H3-MLX-4bit',
      'Mrbizarro/ltx-2.5-mlx-q4',
      'OsaurusAI/ideogram-4-mflux-4bit',
      'mflux-community/qwen-image-2-1-turbo-mflux-q4',
    ]) {
      expect(isMediaGenerationCandidate({ id })).toBe(true)
    }
  })

  it('accepts generic MLX text-to-video and image-to-video repos with safetensors weights', () => {
    const wanRepo = {
      id: 'mlx-community/Wan2.2-T2V-14B-4bit',
      library_name: 'mlx',
      pipeline_tag: 'text-to-video',
      tags: ['mlx', 'safetensors'],
      siblings: [{ rfilename: 'model.safetensors' }],
    }
    expect(isMediaGenerationCandidate(wanRepo)).toBe(true)
  })

  it('rejects LoRA, GGUF, EXL3, ControlNet, and weightless model cards', () => {
    expect(
      isMediaGenerationCandidate({
        id: 'user/flux-anime-lora',
        library_name: 'mlx',
        pipeline_tag: 'text-to-image',
        tags: ['mlx', 'lora', 'safetensors'],
        siblings: [{ rfilename: 'adapter.safetensors' }],
      }),
    ).toBe(false)

    expect(
      isMediaGenerationCandidate({
        id: 'user/wan-2.2-gguf',
        library_name: 'mlx',
        pipeline_tag: 'text-to-video',
        tags: ['mlx', 'gguf'],
        siblings: [{ rfilename: 'model.gguf' }],
      }),
    ).toBe(false)

    expect(
      isMediaGenerationCandidate({
        id: 'user/empty-video-card',
        library_name: 'mlx',
        pipeline_tag: 'text-to-video',
        tags: ['mlx'],
        siblings: [{ rfilename: 'README.md' }],
      }),
    ).toBe(false)
  })

  it('builds expanded MLX media search params', () => {
    const out = mlxMediaSearchParams(new URLSearchParams({ search: 'wan' }))
    expect(out.get('filter')).toBe('mlx')
    expect(out.get('search')).toBe('wan')
    expect(out.getAll('expand[]')).toContain('pipeline_tag')
    expect(out.getAll('expand[]')).toContain('siblings')
  })
})
