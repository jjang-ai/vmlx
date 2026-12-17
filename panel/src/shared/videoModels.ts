/**
 * Single source of truth for Video Generation models (Wan 2.1/2.2, LTX-2/2.3/2.5,
 * MiniMax H3 / H3 Turbo Video+Audio, and Seedance remote API).
 * Mirrors vmlx_engine/video_gen.py VIDEO_MODELS.
 */

export type VideoFamily = 'wan' | 'ltx2' | 'minimax_h3' | 'seedance'

export interface VideoModelDef {
  id: string
  family: VideoFamily
  name: string
  desc: string
  defaultWidth: number
  defaultHeight: number
  defaultFrames: number
  defaultFps: number
  defaultSteps: number
  defaultGuidance: number
  supportsI2V: boolean
  supportsAudio: boolean
  supportsLastFrame?: boolean
  supportsReferenceImages?: boolean
  maxReferenceImages?: number
  supportsLora?: boolean
  remoteOnly?: boolean
  quantizeOptions: number[]
  repoMap: Record<number, string>
  tier: 'small' | 'medium' | 'large'
}

export const VIDEO_MODELS: VideoModelDef[] = [
  {
    id: 'wan2.2-ti2v-5b', family: 'wan', name: 'Wan 2.2 TI2V 5B',
    desc: 'Fast unified Text-to-Video & Image-to-Video (5B)',
    defaultWidth: 1280, defaultHeight: 704, defaultFrames: 81, defaultFps: 24,
    defaultSteps: 50, defaultGuidance: 5.0, supportsI2V: true, supportsAudio: false,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: {
      4: 'goodmai/Wan2.2-TI2V-5B-PV-MACaQ-4bit-MXFP4-MLX',
      8: 'Anes1032/Wan2.2-TI2V-5B-mlx-q8',
      0: 'SceneWorks/wan2.2-ti2v-5b-mlx',
    },
    tier: 'small',
  },
  {
    id: 'wan2.2-t2v-a14b', family: 'wan', name: 'Wan 2.2 T2V A14B',
    desc: 'High-quality MoE Text-to-Video (A14B dual transformer)',
    defaultWidth: 1280, defaultHeight: 704, defaultFrames: 81, defaultFps: 24,
    defaultSteps: 40, defaultGuidance: 4.0, supportsI2V: false, supportsAudio: false,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: { 4: 'goodmai/Wan2.2-T2V-A14B-PV-MACaQ-4bit-MXFP4-MLX' },
    tier: 'large',
  },
  {
    id: 'wan2.2-i2v-a14b', family: 'wan', name: 'Wan 2.2 I2V A14B',
    desc: 'High-quality MoE Image-to-Video (A14B)',
    defaultWidth: 1280, defaultHeight: 704, defaultFrames: 81, defaultFps: 24,
    defaultSteps: 40, defaultGuidance: 3.5, supportsI2V: true, supportsAudio: false,
    supportsLora: true, quantizeOptions: [8, 0],
    repoMap: { 8: 'Anes1032/Wan2.2-I2V-A14B-mlx-q8' },
    tier: 'large',
  },
  {
    id: 'wan2.1-t2v-1.3b', family: 'wan', name: 'Wan 2.1 T2V 1.3B',
    desc: 'Lightweight 1.3B Text-to-Video for 16-32 GB Macs',
    defaultWidth: 832, defaultHeight: 480, defaultFrames: 81, defaultFps: 16,
    defaultSteps: 30, defaultGuidance: 6.0, supportsI2V: false, supportsAudio: false,
    supportsLora: true, quantizeOptions: [4, 8, 0], repoMap: {},
    tier: 'small',
  },
  {
    id: 'ltx-2.5', family: 'ltx2', name: 'LTX-2.5 Audio+Video',
    desc: 'Synchronized Audio + Video generation (T2V & I2V)',
    defaultWidth: 768, defaultHeight: 512, defaultFrames: 97, defaultFps: 24,
    defaultSteps: 20, defaultGuidance: 3.0, supportsI2V: true, supportsAudio: true,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: {
      4: 'Mrbizarro/ltx-2.5-mlx-q4',
      8: 'MrMofer/ltx-2.5-mlx-q8',
      0: 'mlx-community/ltx-2.5-mlx',
    },
    tier: 'medium',
  },
  {
    id: 'ltx-2.3', family: 'ltx2', name: 'LTX-2.3 Audio+Video',
    desc: 'Joint Audio + Video diffusion (T2V & I2V)',
    defaultWidth: 768, defaultHeight: 512, defaultFrames: 97, defaultFps: 24,
    defaultSteps: 25, defaultGuidance: 3.0, supportsI2V: true, supportsAudio: true,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: {
      4: 'dgrauet/ltx-2.3-mlx-q4',
      8: 'dgrauet/ltx-2.3-mlx-q8',
    },
    tier: 'medium',
  },
  {
    id: 'minimax-h3', family: 'minimax_h3', name: 'MiniMax H3 Video+Audio',
    desc: '33B joint video + stereo 32 kHz audio (T2V, I2V, Ref2VA, FL2VA)',
    defaultWidth: 1280, defaultHeight: 736, defaultFrames: 121, defaultFps: 24,
    defaultSteps: 30, defaultGuidance: 1.0, supportsI2V: true, supportsAudio: true,
    supportsLastFrame: true, supportsReferenceImages: true, maxReferenceImages: 4,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: {
      4: 'pipenetwork/MiniMax-H3-MLX-4bit',
      8: 'pipenetwork/MiniMax-H3-MLX-8bit',
      0: 'pipenetwork/MiniMax-H3-MLX-bf16',
    },
    tier: 'large',
  },
  {
    id: 'minimax-h3-turbo', family: 'minimax_h3', name: 'MiniMax H3 Turbo (8-step)',
    desc: 'Fast 8-step distilled MiniMax H3 Video + Stereo Audio',
    defaultWidth: 1280, defaultHeight: 736, defaultFrames: 121, defaultFps: 24,
    defaultSteps: 8, defaultGuidance: 1.0, supportsI2V: true, supportsAudio: true,
    supportsLastFrame: true, supportsReferenceImages: true, maxReferenceImages: 4,
    supportsLora: true, quantizeOptions: [4, 8, 0],
    repoMap: {
      4: 'ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit',
      8: 'ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit',
    },
    tier: 'large',
  },
  {
    id: 'seedance-2.0', family: 'seedance', name: 'Seedance 2.0 (Remote API)',
    desc: 'Connect any Seedance / OpenAI-compatible remote video endpoint',
    defaultWidth: 1280, defaultHeight: 720, defaultFrames: 121, defaultFps: 24,
    defaultSteps: 30, defaultGuidance: 5.0, supportsI2V: true, supportsAudio: true,
    supportsLastFrame: true, supportsReferenceImages: true, maxReferenceImages: 4,
    remoteOnly: true, quantizeOptions: [0], repoMap: {},
    tier: 'small',
  },
]

export function getVideoModel(id: string): VideoModelDef | undefined {
  return VIDEO_MODELS.find(m => m.id === id)
}
