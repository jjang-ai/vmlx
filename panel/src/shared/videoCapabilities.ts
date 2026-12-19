import type { VideoFamily } from './videoModels'

/**
 * Runtime capabilities for the active video generation session as reported
 * on /health (`video` block) or derived from the selected VideoModelDef.
 */
export interface VideoCapabilities {
  loaded: boolean
  model?: string | null
  family?: VideoFamily | null
  model_path?: string | null
  text_encoder_path?: string | null
  quantize?: number | null
  quantize_options?: number[]
  default_width?: number
  default_height?: number
  default_frames?: number
  default_fps?: number
  default_steps?: number
  default_guidance?: number
  supports_i2v?: boolean
  supports_audio?: boolean
  supports_last_frame?: boolean
  supports_reference_images?: boolean
  max_reference_images?: number
  supports_reference_videos?: boolean
  max_reference_videos?: number
  supports_reference_audios?: boolean
  max_reference_audios?: number
  supports_lora?: boolean
  supports_remote_only?: boolean
  turbo_supported?: boolean
  turbo_default?: boolean
  turbo_steps?: number | null
  turbo_guidance?: number | null
  supports_precision_control?: boolean
  precision_options?: string[]
  dit_mode_options?: string[]
  backend_options?: string[]
  schedulers?: string[]
  tiling_options?: string[]
  installed_backends?: Record<string, boolean>
  error?: string
}

export type VideoServerStatus = 'stopped' | 'starting' | 'running' | 'standby' | 'error'

export function videoRuntimeSnapshot(body: unknown): { status: VideoServerStatus; capabilities: VideoCapabilities | null } {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return { status: 'error', capabilities: null }
  }
  const health = body as Record<string, any>
  if (health.wake_in_progress === true || health.status === 'no_model' || health.status === 'loading') {
    return { status: 'starting', capabilities: null }
  }
  const video = health.video && typeof health.video === 'object' && !Array.isArray(health.video)
    ? health.video as VideoCapabilities
    : null
  const loaded = video ? video.loaded === true && health.model_loaded !== false
    : health.model_type === 'video' && health.model_loaded === true
  if (health.status === 'standby_soft' || health.status === 'standby_deep') {
    return { status: 'standby', capabilities: loaded ? video : null }
  }
  return health.status === 'healthy' && loaded
    ? { status: 'running', capabilities: video }
    : { status: 'error', capabilities: null }
}
