/**
 * Canonical policy for Native FP8 KV Cache (E4M3FN) across the Electron UI,
 * CLI command preview (SessionSettings.tsx), and process launcher (sessions.ts).
 *
 * Unlike the retired stored-only q4/q8 codec (`--kv-cache-quantization`),
 * `--fp8-kv-cache` configures LIVE GPU E4M3FN attention KV caches (`Fp8KVCache`,
 * `RotatingFp8KVCache`, `BatchFp8KVCache`) with fused Metal FP8 SDPA across
 * decode, speculative verification, prefill, continuous batching, and SSD/RAM
 * tiers, while preserving exact full-precision SSM/Mamba/GDN companion state.
 */

import { normalizeDetectedFamilyName } from './detectedFamilyNames'

export type Fp8KvCacheMode = 'auto' | 'on' | 'off'

/**
 * Families whose attention layers use custom non-KV compressed latents or sparse
 * indexers (MLA, SWA+CSA/HCA, sparse MSA, KDA/MLA/DSA, CCA) rather than standard
 * `KVCache` / `RotatingKVCache` slots.
 */
export const CUSTOM_NON_KV_ATTENTION_FAMILIES = new Set([
  'deepseek-v4',
  'minimax_m3',
  'glm5-next',
  'openpangu_v2',
  'ernie5_5',
  'hy4-flash',
  'lyber-hy4',
  'zaya',
  'zaya1-vl',
  'ling3-vl',
  'ergo',
  'nanbeige',
])

export interface Fp8KvCachePolicyInput {
  mode?: string | null
  family?: string | null
  isTurboQuant?: boolean
  detectedFp8AttentionKv?: boolean
}

export function normalizeFp8KvCacheMode(raw?: string | null): Fp8KvCacheMode {
  const v = String(raw || '').trim().toLowerCase()
  if (v === 'on' || v === 'fp8') return 'on'
  if (v === 'off' || v === 'none') return 'off'
  return 'auto'
}

export function isFp8KvCacheCompatible(input: Fp8KvCachePolicyInput): boolean {
  const rawFam = String(input.family || '').trim().toLowerCase()
  const fam = rawFam ? (normalizeDetectedFamilyName(rawFam) ?? rawFam) : ''
  if (fam && CUSTOM_NON_KV_ATTENTION_FAMILIES.has(fam)) return false
  if (input.isTurboQuant) return false
  return true
}

/**
 * True when live `Fp8KVCache` will run in the engine (either explicitly turned
 * on, or left on `auto` for a checkpoint that declares calibrated FP8 KV scales).
 */
export function isFp8KvCacheEffective(input: Fp8KvCachePolicyInput): boolean {
  if (!isFp8KvCacheCompatible(input)) return false
  const mode = normalizeFp8KvCacheMode(input.mode)
  if (mode === 'on') return true
  if (mode === 'off') return false
  return !!input.detectedFp8AttentionKv
}

/**
 * Shared launch argv builder consumed by BOTH `sessions.ts` and
 * `SessionSettings.tsx` so the preview and spawned command never diverge.
 */
export function buildFp8KvCacheLaunchArgs(input: Fp8KvCachePolicyInput): string[] {
  if (!isFp8KvCacheCompatible(input)) return []
  const mode = normalizeFp8KvCacheMode(input.mode)
  if (mode === 'on') return ['--fp8-kv-cache', 'on']
  if (mode === 'off') return ['--fp8-kv-cache', 'off']
  return []
}
