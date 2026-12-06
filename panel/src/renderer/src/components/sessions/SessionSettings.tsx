import { useDflash2Selection } from '../../hooks/useDflash2Selection'
import { useState, useEffect, useRef } from 'react'
import { resolveSlowFamilyTimeoutSeconds } from '../../../../shared/slowFamilyTimeouts'
import { ArrowLeft, ChevronRight } from 'lucide-react'
import {
  SessionConfigForm,
  SessionConfig,
  DEFAULT_CONFIG,
  RESET_CONFIG,
  DSV4_MAX_CACHE_BLOCKS,
  DSV4_PAGED_CACHE_BLOCK_SIZE,
  commitActiveSettingsInput,
} from './SessionConfigForm'
import { useTranslation } from '../../i18n'
import { hasLiveLocalSession } from '../../../../shared/sessionConfigLifecycle'
import { buildCacheLaunchArgs } from '../../../../shared/cacheLaunchArgs'
import {
  DISABLE_JANG_AFFINE_JIT_DEFAULT_ENV,
  isLagunaMixedSwaTurboQuantEffective,
  shouldDisableLagunaJitDefault,
} from '../../../../shared/lagunaCachePolicy'
import { buildMcpPolicyArgs } from '../../../../shared/mcpPolicy'
import { resolveEffectiveReasoningParser } from '../../../../shared/reasoningParserAliases'
import { resolveEffectiveToolParser } from '../../../../shared/toolParserAliases'
import { buildToolLaunchArgs } from '../../../../shared/toolLaunchArgs'
import {
  isZayaCcaFamily,
  normalizeDetectedFamilyName,
  usesExactTypedPromptDiskCache,
  usesGlmNativeSsdPool,
  resolveGlmDiskCacheControls,
  resolveGlmConcurrencyControls,
} from '../../../../shared/detectedFamilyNames'
import {
  applyBundleDsv4PoolQuantToSessionConfig,
  applyBundleGenerationDefaultsToSessionConfig,
} from '../../../../shared/sessionGenerationDefaults'
import {
  cacheTypeRequiresPaged,
} from '../../../../shared/cacheTypeCapabilities'
import { computeEffectiveJit, resolveRequestedJit } from '../../../../shared/jitPolicy'
import { buildFp8KvCacheLaunchArgs, isFp8KvCacheEffective } from '../../../../shared/fp8KvCachePolicy'
import {
  filterAdditionalArgs,
  finitePositiveInteger,
} from '../../../../shared/launchArgValues'
import { buildNativeMtpLaunchArgs, buildNativeMtpLaunchEnvironment, nativeMtpSessionChoice, resolveNativeMtpStartupMode } from '../../../../shared/nativeMtpLaunchArgs'

interface Session {
  id: string
  modelPath: string
  modelName?: string
  host: string
  port: number
  pid?: number
  status: 'running' | 'stopped' | 'error' | 'loading' | 'standby'
  config: string
  createdAt: number
  updatedAt: number
}

interface SessionSettingsProps {
  sessionId: string
  onBack: () => void
}







// The CLI preview must show what launch ACTUALLY passes. It knew only
// deepseek-v4, so it displayed --timeout 300 for six of the seven slow families
// whose launch passes 900 — a UI-truthfulness bug. Shares one table with
// sessions.ts, chat.ts and the gateway now.
function effectiveSessionTimeoutSeconds(config: Partial<SessionConfig>, family?: string): number {
  const configured = config.timeout
  if (configured != null && configured <= 0) return 86400
  return resolveSlowFamilyTimeoutSeconds(
    configured,
    normalizeDetectedFamilyName(family),
  )
}





const IMAGE_ADDITIONAL_ARG_BLOCKLIST = new Set([
  '--host',
  '--port',
  '--uds',
  '--api-key',
  '--rate-limit',
  '--timeout',
  '--inference-endpoints',
  '--wake-timeout',
  '--log-level',
  '--allowed-origins',
  '--image-mode',
  '--image-quantize',
  '--served-model-name',
  '--mflux-class',
  '--mcp-config',
  '--mcp-disabled-servers',
  '--mcp-disabled-tools',
  '--mcp-enabled-servers',
  '--mcp-enabled-tools',
])

const TEXT_ADDITIONAL_ARG_BLOCKLIST = new Set([
  ...IMAGE_ADDITIONAL_ARG_BLOCKLIST,
  '--chat-template',
  '--chat-template-kwargs',
  '--continuous-batching',
  '--no-continuous-batching',
  '--enable-prefix-cache',
  '--disable-prefix-cache',
  '--use-paged-cache',
  '--no-paged-cache',
  '--enable-vision-memory-cache',
  '--no-vision-memory-cache',
  '--vision-memory-cache-size',
  '--paged-cache-block-size',
  '--max-cache-blocks',
  '--kv-cache-quantization',
  '--kv-cache-group-size',
  '--fp8-kv-cache',
  '--max-num-seqs',
  '--prefill-batch-size',
  '--prefill-step-size',
  '--completion-batch-size',
  '--max-tokens',
  '--max-prompt-tokens',
  '--stream-interval',
  '--ssm-state-cache-size',
  '--ssm-state-cache-mb',
  '--enable-jit',
  '--no-jit',
  '--no-memory-aware-cache',
  '--prefix-cache-size',
  '--prefix-cache-max-bytes',
  '--cache-memory-mb',
  '--cache-memory-percent',
  '--cache-ttl-minutes',
  '--enable-disk-cache',
  '--disk-cache-dir',
  '--disk-cache-max-gb',
  '--enable-block-disk-cache',
  '--disable-block-disk-cache',
  '--block-disk-cache-dir',
  '--block-disk-cache-max-gb',
  '--block-disk-cache-max-percent',
  '--smelt',
  '--smelt-experts',
  '--flash-moe',
  '--flash-moe-slot-bank',
  '--flash-moe-prefetch',
  '--flash-moe-io-split',
  '--distributed',
  '--distributed-mode',
  '--worker-nodes',
  '--cluster-secret',
  '--speculative-model',
  '--no-bundled-dflash2',
  '--dspark',
  '--dfly2-verify',
  '--num-draft-tokens',
  '--native-mtp-depth',
  '--native-mtp-depth-policy',
  '--native-mtp-sampling-policy',
  '--disable-native-mtp',
  '--enable-pld',
  '--pld-summary-interval',
  '--is-mllm',
  '--enable-auto-tool-choice',
  '--tool-call-parser',
  '--reasoning-parser',
  '--embedding-model',
  '--default-temperature',
  '--default-top-p',
  '--default-top-k',
  '--default-min-p',
  '--default-repetition-penalty',
  '--default-enable-thinking',
])

const DSV4_ADDITIONAL_ARG_BLOCKLIST = new Set([
  '--continuous-batching',
  '--no-continuous-batching',
  '--host',
  '--port',
  '--uds',
  '--api-key',
  '--rate-limit',
  '--timeout',
  '--inference-endpoints',
  '--wake-timeout',
  '--log-level',
  '--allowed-origins',
  '--served-model-name',
  '--dsv4-enable-prefix-cache',
  '--enable-prefix-cache',
  '--disable-prefix-cache',
  '--use-paged-cache',
  '--no-paged-cache',
  '--enable-vision-memory-cache',
  '--no-vision-memory-cache',
  '--vision-memory-cache-size',
  '--paged-cache-block-size',
  '--max-cache-blocks',
  '--kv-cache-quantization',
  '--kv-cache-group-size',
  '--fp8-kv-cache',
  '--max-num-seqs',
  '--prefill-batch-size',
  '--prefill-step-size',
  '--completion-batch-size',
  '--max-tokens',
  '--max-prompt-tokens',
  '--stream-interval',
  '--prefill-keep-alloc',
  '--no-state-machine-stops',
  '--ssm-state-cache-size',
  '--ssm-state-cache-mb',
  '--enable-jit',
  '--no-jit',
  '--no-memory-aware-cache',
  '--prefix-cache-size',
  '--prefix-cache-max-bytes',
  '--cache-memory-mb',
  '--cache-memory-percent',
  '--cache-ttl-minutes',
  '--enable-disk-cache',
  '--disk-cache-dir',
  '--disk-cache-max-gb',
  '--enable-block-disk-cache',
  '--disable-block-disk-cache',
  '--block-disk-cache-dir',
  '--block-disk-cache-max-gb',
  '--block-disk-cache-max-percent',
  '--image-mode',
  '--image-quantize',
  '--mflux-class',
  '--smelt',
  '--smelt-experts',
  '--flash-moe',
  '--flash-moe-slot-bank',
  '--flash-moe-prefetch',
  '--flash-moe-io-split',
  '--distributed',
  '--distributed-mode',
  '--worker-nodes',
  '--cluster-secret',
  '--speculative-model',
  '--no-bundled-dflash2',
  '--dspark',
  '--dfly2-verify',
  '--num-draft-tokens',
  '--native-mtp-depth',
  '--native-mtp-depth-policy',
  '--native-mtp-sampling-policy',
  '--disable-native-mtp',
  '--enable-pld',
  '--pld-summary-interval',
  '--is-mllm',
  '--model-family',
  '--text-only',
  '--mcp-config',
  '--mcp-disabled-servers',
  '--mcp-disabled-tools',
  '--mcp-enabled-servers',
  '--mcp-enabled-tools',
  '--omni-backend',
  '--enable-auto-tool-choice',
  '--tool-call-parser',
  '--reasoning-parser',
  '--embedding-model',
  '--default-temperature',
  '--default-top-p',
  '--default-top-k',
  '--default-min-p',
  '--default-repetition-penalty',
  '--default-enable-thinking',
  '--chat-template',
  '--chat-template-kwargs',
])


/**
 * Build a preview of the CLI command from config.
 * This MUST mirror the logic in sessions.ts buildArgs() exactly.
 * When editing buildArgs(), update this function too (and vice versa).
 */
export function buildCommandPreview(
  modelPath: string,
  config: SessionConfig,
  detected?: { toolParser?: string; reasoningParser?: string; supportsThinking?: boolean; isMultimodal?: boolean; forceTextOnly?: boolean; runtimeModalities?: string[]; isTurboQuant?: boolean; usePagedCache?: boolean; enableAutoToolChoice?: boolean; cacheType?: string; cacheSubtype?: string; family?: string; nativeGlmSsd?: boolean; dsv4PoolQuantDefault?: boolean; architectureHints?: Record<string, string | number | boolean>; nativeMtp?: { supported?: boolean; adapter?: 'nemotron_lilicorr'; depth?: number; depthSource?: string; defaultMode?: 'auto' | 'off'; blockedReason?: string } } | null,
  detectedDflash2Path = '',
  hasBundledDrafter = false,
  explicitDflash2?: boolean,
  bundledDspark: false | { default: boolean; textLane?: boolean } = false,
): string {
  const parts = ['vmlx-engine serve', modelPath]
  const requestedDistributed = !!(config as any).distributedEnabled
  const requestedFlashMoe = !!(config as any).flashMoe
  const detectedFamily = normalizeDetectedFamilyName(detected?.family)
  const dsv4Active = detectedFamily === 'deepseek-v4'
  const m3Active = detectedFamily === 'minimax_m3'
  const nativeGlmSsd = usesGlmNativeSsdPool(detected, config)
  const exactTypedPromptDiskCache = usesExactTypedPromptDiskCache(detectedFamily, nativeGlmSsd)
  const diskControls = resolveGlmDiskCacheControls(detectedFamily, nativeGlmSsd, config)
  const effectiveSmelt = !!(config as any).smelt && !dsv4Active
  // User explicitly toggled multimodal OFF (Force Off) — must beat detected VL.
  // M3 native media bypasses generic MLLM loading; explicit Force Off wins.
  const userForceTextOnly = config.isMultimodal === false
  const m3MediaActive = m3Active && !userForceTextOnly && !detected?.forceTextOnly
  const hy4MediaActive = detectedFamily === 'hy4-flash' && !userForceTextOnly && !detected?.forceTextOnly
  // Omni media is injected into the Nemotron-H text decoder by the engine;
  // attachments stay enabled without advertising the generic mlx_vlm route.
  const omniBackendActive = detectedFamily === 'nemotron-h' &&
    detected?.isMultimodal === true &&
    !userForceTextOnly &&
    !detected?.forceTextOnly
  const isVLM = dsv4Active || effectiveSmelt || detected?.forceTextOnly || userForceTextOnly || m3MediaActive || hy4MediaActive || omniBackendActive ? false
    : detected?.isMultimodal ? true
      : config.isMultimodal === true ? true
        : false
  const zayaCcaActive = isZayaCcaFamily(detectedFamily)
  const turboQuantActive = !!detected?.isTurboQuant
  const fp8KvActive = isFp8KvCacheEffective({
    mode: config.fp8KvCache,
    family: detectedFamily,
    isTurboQuant: turboQuantActive,
    detectedFp8AttentionKv: !!(detected as any)?.fp8AttentionKv,
  })
  const hybridCacheActive = cacheTypeRequiresPaged(detected?.cacheType)
  const effectiveDistributed = requestedDistributed && !dsv4Active
  const effectiveFlashMoe = requestedFlashMoe && !effectiveDistributed && !dsv4Active
  if (dsv4Active && typeof detected?.dsv4PoolQuantDefault === 'boolean') {
    parts[0] = `DSV4_POOL_QUANT=${detected.dsv4PoolQuantDefault ? '1' : '0'} ${parts[0]}`
  }
  const lagunaMixedSwaTurboQuantActive = isLagunaMixedSwaTurboQuantEffective({
    detected,
    kvCacheQuantization: config.kvCacheQuantization,
    explicitKvCacheQuantizationApplied:
      config.continuousBatching !== false &&
      config.enablePrefixCache !== false &&
      !!config.kvCacheQuantization &&
      config.kvCacheQuantization !== 'auto',
  })
  const effectiveEnableJit = computeEffectiveJit({
      enableJitRequested: resolveRequestedJit(config.enableJit),
      isMultimodal: isVLM,
      flashMoeActive: effectiveFlashMoe,
      distributedActive: effectiveDistributed,
      dsv4Active,
      m3Active,
      zayaCcaActive,
      turboQuantActive,
      fp8KvActive,
      lagunaMixedSwaTurboQuantActive,
      hybridCacheActive,
      exactTypedCacheActive: detectedFamily === 'openpangu_v2' || detectedFamily === 'ernie5_5' || detectedFamily === 'hy4-flash',
    })
  if (shouldDisableLagunaJitDefault({
    detected,
    kvCacheQuantization: config.kvCacheQuantization,
    explicitKvCacheQuantizationApplied:
      config.continuousBatching !== false &&
      config.enablePrefixCache !== false &&
      !!config.kvCacheQuantization &&
      config.kvCacheQuantization !== 'auto',
    enableJitRequested: resolveRequestedJit(config.enableJit),
  })) {
    parts[0] = `${DISABLE_JANG_AFFINE_JIT_DEFAULT_ENV}=1 vmlx-engine serve`
  }

  // Server settings
  parts.push('--host', config.host)
  parts.push('--port', config.port.toString())
  parts.push('--timeout', effectiveSessionTimeoutSeconds(config, detectedFamily).toString())

  // API credentials are never embedded in the command preview.
  const rateLimit = finitePositiveInteger(config.rateLimit)
  if (rateLimit != null) parts.push('--rate-limit', rateLimit.toString())

  // Concurrent processing
  const concurrency = resolveGlmConcurrencyControls(detectedFamily, config)
  const effectiveMaxNumSeqs = dsv4Active ? 1 : finitePositiveInteger(concurrency.maxNumSeqs)
  if (effectiveMaxNumSeqs && effectiveMaxNumSeqs > 0) parts.push('--max-num-seqs', effectiveMaxNumSeqs.toString())
  const prefillBatchSize = finitePositiveInteger(concurrency.prefillBatchSize)
  if (!dsv4Active && prefillBatchSize != null) parts.push('--prefill-batch-size', prefillBatchSize.toString())
  const prefillStepSize = finitePositiveInteger(config.prefillStepSize)
  if (prefillStepSize != null) parts.push('--prefill-step-size', prefillStepSize.toString())
  const completionBatchSize = finitePositiveInteger(concurrency.completionBatchSize)
  if (!dsv4Active && completionBatchSize != null) parts.push('--completion-batch-size', completionBatchSize.toString())

  if (isVLM) parts.push('--is-mllm')
  else if (!dsv4Active && !effectiveSmelt && !m3MediaActive && !hy4MediaActive && !omniBackendActive && (detected?.isMultimodal || detectedFamily === 'lyber-hy4') && (userForceTextOnly || detected?.forceTextOnly)) {
    // Model autodetects as VL but must run TEXT-ONLY (user Force-Off, or a family
    // whose VL runtime path isn't wired). Mirrors buildArgs: --text-only forces
    // is_mllm_model->False so the engine doesn't re-autodetect VL from config.json.
    parts.push('--text-only')
  }
  const effectiveSpeculativeModel = config.speculativeModel || detectedDflash2Path
  const dflash2Speculative = !dsv4Active && (config.speculativeModel
    ? (explicitDflash2 ?? /dflash2/i.test(config.speculativeModel))
    : !!detectedDflash2Path)
  // A bundled DSpark drafter (<bundle>/dspark) is on by default (sessions.ts). MiniCPM-V-4.7 drafts on the
  // single-request lane; MiniMax-M3 / M3.1 and DeepSeek-V4.1 (textLane) keep batching and the cache stack as
  // configured. The DSV4 family drops an external draft model, so it never overrides V4.1's draft.
  const dsparkChoice = config.useBundledDspark
  const dsparkOverridden = !dsv4Active && (!!config.speculativeModel || dflash2Speculative)
  const dsparkActive = !!bundledDspark && (dsparkChoice ?? bundledDspark.default) && !dsparkOverridden
  const dsparkSingleRequest = dsparkActive && !(bundledDspark && bundledDspark.textLane)
  const cacheStackActive = dsv4Active
    ? true
    : dflash2Speculative || dsparkSingleRequest
      ? false
      : config.continuousBatching !== false
  if (cacheStackActive) {
    parts.push('--continuous-batching')
  } else {
    parts.push('--no-continuous-batching')
  }

    // Parser resolution: User explicit choice -> Detected config -> Fallback
  // (mirrors buildArgs: user choice wins over detection)
  // "" = user chose "None" → engine needs the literal "none" flag to opt out
  // (absence auto-configures from the registry). Mirrors buildArgs in sessions.ts.
  const effectiveToolParser = resolveEffectiveToolParser({
    configuredParser: config.toolCallParser,
    detectedParser: detected?.toolParser,
  })
  const effectiveAutoTool = config.enableAutoToolChoice ?? detected?.enableAutoToolChoice
  const effectiveReasoningParser = resolveEffectiveReasoningParser({
    configuredParser: config.reasoningParser,
    detectedParser: detected?.reasoningParser,
    supportsThinking: detected?.supportsThinking,
  })

  // One shared builder owns every cache-tier and SSD-budget token shown here
  // and spawned by sessions.ts. Do not rebuild this fragment in the renderer.
  const cacheLaunch = buildCacheLaunchArgs({
    // DSpark's multi-turn session tier is native speculative state like DFlash2's: it keeps the SSD settings.
    nativeSpeculativeCache: dflash2Speculative || dsparkSingleRequest,
    nativeRamCache: dsparkSingleRequest && detectedFamily === 'lyber-hy4',
    continuousBatching: cacheStackActive,
    enablePrefixCache: config.enablePrefixCache !== false,
    usePagedCache: !exactTypedPromptDiskCache && config.usePagedCache === true,
    enableDiskCache: !dflash2Speculative && !dsparkSingleRequest && !!diskControls.enableDiskCache,
    enableBlockDiskCache: dflash2Speculative || dsparkSingleRequest ? config.enableBlockDiskCache !== false : exactTypedPromptDiskCache ? false : !!diskControls.enableBlockDiskCache,
    cacheMemoryPercent: config.cacheMemoryPercent,
    effectivePagedCacheBlockSize: dsv4Active
      ? DSV4_PAGED_CACHE_BLOCK_SIZE
      : config.pagedCacheBlockSize,
    maxCacheBlocks: config.maxCacheBlocks,
    diskCacheDir: config.diskCacheDir,
    diskCacheMaxGb: config.diskCacheMaxGb,
    blockDiskCacheDir: config.blockDiskCacheDir,
    blockDiskCacheMaxGb: config.blockDiskCacheMaxGb,
    blockDiskCacheMaxPercent: config.blockDiskCacheMaxPercent,
    typedPromptSsdPool: exactTypedPromptDiskCache,
  })
  parts.push(...cacheLaunch.args)

  // Production Electron sessions keep architecture-native cache state exactly;
  // the command preview therefore never advertises a generic stored codec.

  // Performance
  parts.push(...buildFp8KvCacheLaunchArgs({
    mode: config.fp8KvCache,
    family: detectedFamily,
    isTurboQuant: turboQuantActive,
    detectedFp8AttentionKv: !!(detected as any)?.fp8AttentionKv,
  }))
  const streamInterval = finitePositiveInteger(config.streamInterval)
  if (streamInterval != null) parts.push('--stream-interval', streamInterval.toString())
  const maxTokens = finitePositiveInteger(config.maxTokens)
  if (maxTokens != null) {
    parts.push('--max-tokens', maxTokens.toString())
  }
  const maxContextLength = finitePositiveInteger(config.maxContextLength)
  if (maxContextLength != null) {
    parts.push('--max-prompt-tokens', maxContextLength.toString())
  }
  // Tool integration — mirrors buildArgs in sessions.ts
  parts.push(...buildToolLaunchArgs({
    toolParser: effectiveToolParser,
    enableAutoToolChoice: effectiveAutoTool,
  }))
  if (effectiveReasoningParser) parts.push('--reasoning-parser', effectiveReasoningParser)
  if (config.mcpConfig) parts.push('--mcp-config', config.mcpConfig)
  parts.push(...buildMcpPolicyArgs(config))

  // Smelt mode (partial expert loading)
  if (effectiveSmelt) {
    parts.push('--smelt')
    const pct = finitePositiveInteger((config as any).smeltExperts) ?? 50
    if (pct !== 50) {
      parts.push('--smelt-experts', pct.toString())
    }
  }

  // Flash MoE (SSD expert streaming)
  if (effectiveFlashMoe) {
    parts.push('--flash-moe')
    const slotBank = finitePositiveInteger((config as any).flashMoeSlotBank)
    if (slotBank != null) {
      parts.push('--flash-moe-slot-bank', slotBank.toString())
    }
    const prefetch = (config as any).flashMoePrefetch
    if (prefetch && prefetch !== 'none') {
      parts.push('--flash-moe-prefetch', prefetch)
    }
    const ioSplit = finitePositiveInteger((config as any).flashMoeIoSplit)
    if (ioSplit != null) {
      parts.push('--flash-moe-io-split', ioSplit.toString())
    }
  }

  // Distributed compute
  if (effectiveDistributed) {
    parts.push('--distributed')
    const mode = (config as any).distributedMode || 'pipeline'
    if (mode !== 'pipeline') {
      parts.push('--distributed-mode', mode)
    }
  }

  // Served model name
  if (config.servedModelName) parts.push('--served-model-name', config.servedModelName)

  // Custom chat template
  if ((config as any).chatTemplate) parts.push('--chat-template', '"..."')

  // Manual model-family override (--model-family)
  if (config.modelFamily && config.modelFamily !== 'auto') {
    parts.push('--model-family', config.modelFamily)
  }

  // Speculative decoding
  const loopedNanbeige = detected?.family === 'nanbeige' || detected?.architectureHints?.cacheSchema === 'looped_kv_v1'
  const compatibleExternalSpeculative = !!effectiveSpeculativeModel && (
    dflash2Speculative
      ? !dsv4Active
      : !dsv4Active && !isVLM && !cacheStackActive && !loopedNanbeige
  )
  if (!config.speculativeModel && config.useBundledDflash2 === false && hasBundledDrafter) {
    parts.push('--no-bundled-dflash2')
  }
  if (bundledDspark) {
    parts.push('--dspark', dsparkOverridden ? 'off' : dsparkChoice === undefined ? 'auto' : dsparkActive ? 'on' : 'off')
    if (dsparkSingleRequest && detectedFamily === 'lyber-hy4') {
      parts.push('--dfly2-verify', config.dfly2FastVerify ? 'fast' : 'exact')
    }
  }
  if (compatibleExternalSpeculative) {
    parts.push('--speculative-model', effectiveSpeculativeModel)
    const numDraftTokens = finitePositiveInteger(config.numDraftTokens)
    if (numDraftTokens != null && numDraftTokens !== 3) {
      parts.push('--num-draft-tokens', numDraftTokens.toString())
    }
  }

  // Native in-model MTP mirrors sessions.ts, including priority DFlash2 > DFly2/DSpark > Native MTP.
  const nativeMtp = detected?.nativeMtp
  if (!dsv4Active && nativeMtp?.supported) {
    parts.push(...buildNativeMtpLaunchArgs({
      supported: true,
      mode: nativeMtpSessionChoice(config, nativeMtp.adapter),
      modelDefaultMode: nativeMtp.defaultMode,
      externalSpeculativeActive: compatibleExternalSpeculative || dsparkActive,
    }))
  }

  // Generation defaults are resolved inside vmlx_engine.server from
  // jang_config/generation_config. The panel preview must not synthesize
  // --default-* flags that would override the engine's bundle lookup.

  // Embedding model
  if (config.embeddingModel) parts.push('--embedding-model', config.embeddingModel)

  // Thinking defaults are resolved by the engine and explicit chat/API requests.

  // Match the launcher exactly. Omitting --enable-jit is not an explicit Off:
  // the engine may auto-enable affine-JANG JIT when neither polarity is sent.
  if (effectiveEnableJit) parts.push('--enable-jit')
  else parts.push('--no-jit')

  if (omniBackendActive && (config as any).omniBackend && (config as any).omniBackend !== 'stage1') {
    parts.push('--omni-backend', (config as any).omniBackend)
  }

  if (config.logLevel && config.logLevel !== 'INFO') {
    parts.push('--log-level', config.logLevel)
  }
  if (config.corsOrigins && config.corsOrigins !== '*') {
    parts.push('--allowed-origins', config.corsOrigins)
  }

  if (config.additionalArgs && config.additionalArgs.trim()) {
    try {
      const filtered = filterAdditionalArgs(
        config.additionalArgs,
        dsv4Active ? DSV4_ADDITIONAL_ARG_BLOCKLIST : TEXT_ADDITIONAL_ARG_BLOCKLIST,
      )
      if (filtered.length) parts.push(...filtered)
    } catch (error) {
      return '# ' + (error instanceof Error ? error.message : 'Invalid Additional Arguments')
    }
  }

  const quote = (value: string) => /^[A-Za-z0-9_./:=@,+%-]+$/.test(value)
    ? value : "'" + value.replace(/'/g, "'\"'\"'") + "'"
  const command = parts.map((part, index) => index === 0 ? part : quote(part)).join(' \\\n  ')
  const env = buildNativeMtpLaunchEnvironment({
    supported: nativeMtp?.supported === true,
    adapter: nativeMtp?.adapter,
    mode: nativeMtpSessionChoice(config, nativeMtp?.adapter),
    modelDefaultMode: nativeMtp?.defaultMode,
    externalSpeculativeActive: parts.includes('--disable-native-mtp'),
  })
  const prefix = Object.entries(env).map(([key, value]) => `${key}=${quote(value)} `).join('')
  return (config.apiKey ? '# Set VLLM_API_KEY in the environment before running.\n' : '') + prefix + command
}

export function SessionSettings({ sessionId, onBack }: SessionSettingsProps) {
  const { t } = useTranslation()
  const [session, setSession] = useState<Session | null>(null)
  const [config, setConfig] = useState<SessionConfig>(DEFAULT_CONFIG)
  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [restarting, setRestarting] = useState(false)
  const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null)
  const [showPreview, setShowPreview] = useState(false)
  const [previewMetadataState, setPreviewMetadataState] = useState<'loading' | 'ready' | 'unavailable'>('loading')
  const [detectedConfig, setDetectedConfig] = useState<{ toolParser?: string; reasoningParser?: string; supportsThinking?: boolean; cacheType?: string; cacheSubtype?: string; isMultimodal?: boolean; forceTextOnly?: boolean; runtimeModalities?: string[]; isTurboQuant?: boolean; usePagedCache?: boolean; enableAutoToolChoice?: boolean; family?: string; nativeGlmSsd?: boolean; dsv4PoolQuantDefault?: boolean; architectureHints?: Record<string, string | number | boolean>; maxContextLength?: number; nativeMtp?: { supported?: boolean; adapter?: 'nemotron_lilicorr'; depth?: number; depthSource?: string; defaultMode?: 'auto' | 'off'; blockedReason?: string } } | null>(null)
  const [previewDrafters, setPreviewDrafters] = useState<Array<{ path: string; bundled?: boolean }>>([])
  const [previewDspark, setPreviewDspark] = useState<false | { default: boolean; textLane?: boolean }>(false)
  const explicitDflash2 = useDflash2Selection(config.speculativeModel || '')
  const sessionIdRef = useRef(sessionId)
  const resetRequestRef = useRef(0)
  sessionIdRef.current = sessionId

  useEffect(() => {
    let active = true
    resetRequestRef.current += 1
    setDetectedConfig(null)
    setPreviewDrafters([])
    setPreviewDspark(false)
    setPreviewMetadataState('loading')
    const load = async () => {
      const s = await window.api.sessions.get(sessionId)
      if (s && active) {
        // A corrupt saved config must still render its recovery message/form.
        setSession(s)
        // Parse stored config JSON, merge with defaults
        try {
          const stored = JSON.parse(s.pendingConfig || s.config)
          const base = { ...DEFAULT_CONFIG, ...stored }
          // Do not expose DEFAULT_CONFIG while the bundle lookup is pending,
          // and merge only bundle-owned default* metadata into any edit made
          // after the persisted config becomes visible.
          setConfig(base)
          setDirty(false)
          const generationDefaults = await window.api.models.getGenerationDefaults(s.modelPath).catch(() => null)
          if (active) {
            setConfig(current => applyBundleGenerationDefaultsToSessionConfig(current, generationDefaults))
          }
        } catch {
          if (active) {
            setConfig(DEFAULT_CONFIG)
            setMessage({ type: 'error', text: t('sessions.settings.configCorrupt') })
            setDirty(true)
          }
        }
        // Load auto-detected config for preview resolution
        try {
          const [det, drafters, dspark] = await Promise.all([
            window.api.models.detectConfig(s.modelPath),
            window.api.models.dflash2Drafters(s.modelPath, false).catch(() => []),
            window.api.models.dsparkDrafter ? window.api.models.dsparkDrafter(s.modelPath).catch(() => null) : null,
          ])
          if (active) {
            setConfig(current => applyBundleDsv4PoolQuantToSessionConfig(current, det))
            setPreviewDrafters(drafters)
            setPreviewDspark(dspark ? { default: dspark.default !== false, textLane: dspark.textLane === true } : false)
            setDetectedConfig(det && det.family !== 'unknown' ? det : null)
            setPreviewMetadataState(det && det.family !== 'unknown' ? 'ready' : 'unavailable')
          }
        } catch (_) {
          if (active) {
            setDetectedConfig(null)
            setPreviewMetadataState('unavailable')
          }
        }
      }
    }
    load()
    return () => { active = false }
  }, [sessionId])

  // Listen for session status changes
  useEffect(() => {
    const unsubStopped = window.api.sessions.onStopped((data: any) => {
      if (data.sessionId === sessionId) {
        setSession(prev => prev ? { ...prev, status: 'stopped', pid: undefined } : prev)
        setRestarting(false)
      }
    })
    const unsubReady = window.api.sessions.onReady((data: any) => {
      if (data.sessionId === sessionId) {
        setSession(prev => prev ? { ...prev, status: 'running' } : prev)
        setRestarting(false)
        setMessage({ type: 'success', text: t('sessions.settings.restartedToast') })
      }
    })
    const unsubError = window.api.sessions.onError((data: any) => {
      if (data.sessionId === sessionId) {
        setSession(prev => prev ? { ...prev, status: 'error' } : prev)
        setRestarting(false)
        setMessage({ type: 'error', text: t('sessions.settings.restartFailed', { error: data.error }) })
      }
    })
    return () => {
      unsubStopped()
      unsubReady()
      unsubError()
    }
  }, [sessionId])

  const handleChange = <K extends keyof SessionConfig>(key: K, value: SessionConfig[K]) => {
    setConfig(prev => ({ ...prev, [key]: value }))
    setDirty(true)
    setMessage(null)
  }

  const handleSave = async () => {
    setSaving(true)
    setMessage(null)
    try {
      const result = await window.api.sessions.update(sessionId, config)
      if (result.success) {
        setDirty(false)
        setMessage({
          type: 'success',
          text: result.restartRequired
            ? t('sessions.settings.savedRestartRequired', { keys: result.changedKeys?.join(', ') ?? '' })
            : t('sessions.settings.savedToast')
        })
        // Refresh session data
        const s = await window.api.sessions.get(sessionId)
        if (s) setSession(s)
      } else {
        setMessage({ type: 'error', text: result.error || t('sessions.settings.saveFailed') })
      }
    } catch (e) {
      setMessage({ type: 'error', text: (e as Error).message })
    } finally {
      setSaving(false)
    }
  }

  const handleSaveAndRestart = async () => {
    setSaving(true)
    setMessage(null)
    try {
      // Save first
      const saveResult = await window.api.sessions.update(sessionId, config)
      if (!saveResult.success) {
        setMessage({ type: 'error', text: saveResult.error || t('sessions.settings.saveFailed') })
        setSaving(false)
        return
      }
      setDirty(false)

      // ONE atomic main-process operation. Orchestrating stop + start as two
      // IPC calls let an explicit user Stop land between them; the queued
      // start then captured the post-Stop epoch and spawned an engine the UI
      // no longer tracked. restartSession carries the restart generation so a
      // later Stop always wins.
      setRestarting(true)
      setMessage({ type: 'success', text: t('sessions.settings.stopping') })
      const restartResult = await window.api.sessions.restart(sessionId)
      if (!restartResult.success) {
        setMessage({ type: 'error', text: t('sessions.settings.restartFailed', { error: restartResult.error ?? '' }) })
        setRestarting(false)
      }
      // Success/failure will be handled by event listeners above

      // Refresh session data
      const s = await window.api.sessions.get(sessionId)
      if (s) setSession(s)
    } catch (e) {
      setMessage({ type: 'error', text: (e as Error).message })
      setRestarting(false)
    } finally {
      setSaving(false)
    }
  }

  const handleReset = async () => {
    const resetSessionId = sessionId
    const resetRequest = ++resetRequestRef.current
    const resetStillCurrent = () => (
      sessionIdRef.current === resetSessionId
      && resetRequestRef.current === resetRequest
    )
    const base = { ...RESET_CONFIG, host: config.host, port: config.port }
    // Re-run model detection to get proper defaults for this model
    if (session?.modelPath) {
      try {
        const detected = await window.api.models.detectConfig(session.modelPath)
        if (!resetStillCurrent()) return
        if (detected && detected.family !== 'unknown') {
          base.nativeMtpMode = resolveNativeMtpStartupMode(detected.family, undefined, detected.nativeMtp?.defaultMode)
          // Reset restores model-derived Auto, not a sticky explicit On/Off.
          base.enableAutoToolChoice = undefined
          if (detected.family === 'deepseek-v4') {
            base.dsv4PrefixCache = true
            base.dsv4PoolQuant = typeof detected.dsv4PoolQuantDefault === 'boolean'
              ? detected.dsv4PoolQuantDefault
              : undefined
            base.enablePrefixCache = true
            base.usePagedCache = false
            base.enableDiskCache = false
            base.enableBlockDiskCache = true
            base.kvCacheQuantization = 'auto'
            base.pagedCacheBlockSize = DSV4_PAGED_CACHE_BLOCK_SIZE
            base.maxCacheBlocks = DSV4_MAX_CACHE_BLOCKS
          } else if (usesExactTypedPromptDiskCache(detected.family, usesGlmNativeSsdPool(detected))) {
            base.enablePrefixCache = true
            base.usePagedCache = false
            base.enableDiskCache = true
            base.enableBlockDiskCache = false
            base.noMemoryAwareCache = false
            base.kvCacheQuantization = 'auto'
          } else {
            base.usePagedCache = false
            base.enableDiskCache = false
            // Generic exact/partial-prefix L2 is independent of paged RAM.
            // The launch policy still suppresses this for model families with
            // explicit typed/native cache exceptions.
            base.enableBlockDiskCache = true
          }
          // VLM models: set isMultimodal flag unless this model has a
          // runtime forceTextOnly policy. Set both sides explicitly: leaving
          // this undefined lets updateSessionConfig merge an old Force On
          // value back into the reset configuration even though the preview
          // and launch detector are text-only.
          base.isMultimodal = detected.forceTextOnly === true
            ? false
            : detected.isMultimodal === true
        }
      } catch (_) {
        if (!resetStillCurrent()) return
      }
      // Bundle generation defaults are independent of family/cache detection.
      // Keep hydrating them even if detectConfig cannot classify the model.
      const generationDefaults = await window.api.models.getGenerationDefaults(session.modelPath).catch(() => null)
      if (!resetStillCurrent()) return
      Object.assign(base, applyBundleGenerationDefaultsToSessionConfig(base, generationDefaults))
    }
    if (!resetStillCurrent()) return
    setConfig(base)
    setDirty(true)
    setMessage(null)
  }

  if (!session) {
    return (
      <div className="flex items-center justify-center h-full">
        <p className="text-muted-foreground">{t('sessions.settings.loading')}</p>
      </div>
    )
  }

  const shortName = session.modelName || session.modelPath.split('/').pop() || session.modelPath
  const isRunning = hasLiveLocalSession(session)

  return (
    <div className="p-6 overflow-auto h-full" data-vmlx-surface="session-settings" data-vmlx-session-id={sessionId}>
      <div className="max-w-2xl mx-auto">
        {/* Header */}
        <div className="flex items-center gap-3 mb-6">
          <button onClick={onBack} className="text-muted-foreground hover:text-foreground flex items-center gap-1">
            <ArrowLeft className="h-3.5 w-3.5" /> {t('common.back')}
          </button>
          <h1 className="text-2xl font-bold">{t('sessions.settings.title')}</h1>
        </div>

        {/* Session Info */}
        <div className="mb-4 p-3 bg-card border border-border rounded">
          <div className="flex items-center justify-between">
            <div>
              <span className="text-xs text-muted-foreground">{t('sessions.settings.modelLabel')}</span>
              <p className="font-medium text-sm truncate" title={session.modelPath}>{shortName}</p>
              <p className="text-xs text-muted-foreground truncate">{session.modelPath}</p>
            </div>
            <div className="text-right text-sm">
              <span className={`inline-flex items-center gap-1.5 ${isRunning ? 'text-primary' : 'text-muted-foreground'}`}>
                <span className={`w-2 h-2 rounded-full ${isRunning ? 'bg-primary' : 'bg-muted-foreground'}`} />
                {restarting ? t('status.restarting') : session.status}
              </span>
              <p className="text-xs text-muted-foreground" data-vmlx-control="session-effective-endpoint">{session.host}:{session.port}</p>
            </div>
          </div>
        </div>

        {/* Running warning */}
        {isRunning && !restarting && (
          <div className="mb-4 p-3 bg-warning/10 border border-warning/30 rounded-lg text-sm text-warning">
            {t('sessions.settings.runningWarning')}
          </div>
        )}

        {/* Status message */}
        {message && (
          <div className={`mb-4 p-3 rounded-lg text-sm ${message.type === 'success'
            ? 'bg-primary/10 border border-primary/30 text-primary'
            : 'bg-destructive/10 border border-destructive/30 text-destructive'
            }`}>
            {message.text}
          </div>
        )}

        {/* Config Form */}
        <SessionConfigForm config={config} onChange={handleChange} onReset={handleReset} detectedCacheType={detectedConfig?.cacheType} detectedUsePagedCache={detectedConfig?.usePagedCache} detectedCacheSubtype={detectedConfig?.cacheSubtype} detectedFamily={detectedConfig?.family} detectedNativeGlmSsd={detectedConfig?.nativeGlmSsd} detectedArchitectureHints={detectedConfig?.architectureHints} detectedToolParser={detectedConfig?.toolParser} detectedReasoningParser={detectedConfig?.reasoningParser} detectedEnableAutoToolChoice={detectedConfig?.enableAutoToolChoice} detectedIsTurboQuant={detectedConfig?.isTurboQuant} detectedFp8AttentionKv={(detectedConfig as any)?.fp8AttentionKv} detectedFp8WeightScheme={(detectedConfig as any)?.fp8WeightScheme} detectedIsMultimodal={detectedConfig?.isMultimodal} detectedForceTextOnly={detectedConfig?.forceTextOnly} detectedRuntimeModalities={detectedConfig?.runtimeModalities} detectedMaxContext={detectedConfig?.maxContextLength} detectedNativeMtp={(detectedConfig as any)?.nativeMtp} modelType={(() => { try { return JSON.parse(session.config || '{}').modelType } catch { return undefined } })()} sessionId={sessionId} modelIdentity={`${session.modelName || ''} ${session.modelPath}`} modelPath={session.modelPath} />

        {/* Command Preview */}
        <div className="mt-4">
          <button
            onClick={() => setShowPreview(!showPreview)}
            className="text-xs text-muted-foreground hover:text-foreground"
          >
            <ChevronRight className={`h-4 w-4 transition-transform ${showPreview ? 'rotate-90' : ''}`} /> {t('sessions.settings.cliCommandPreview')}
          </button>
          {showPreview && (
            <div className="mt-2" data-vmlx-control="cli-preview" aria-busy={previewMetadataState === 'loading'}>
              {previewMetadataState === 'loading' ? (
                <p role="status" className="text-xs text-muted-foreground">{t('sessions.settings.cliMetadataLoading')}</p>
              ) : (
                <>
                  {previewMetadataState === 'unavailable' && (
                    <p role="status" className="mb-2 text-xs text-muted-foreground">{t('sessions.settings.cliMetadataUnavailable')}</p>
                  )}
                  <pre className="p-3 bg-background/80 text-primary text-xs font-mono rounded-lg overflow-x-auto whitespace-pre-wrap">
                    {buildCommandPreview(session.modelPath, config, detectedConfig, previewDrafters.find(d => config.speculativeModel ? d.path === config.speculativeModel : d.bundled && config.useBundledDflash2 !== false)?.path || '', previewDrafters.some(d => d.bundled), explicitDflash2, previewDspark)}
                  </pre>
                </>
              )}
            </div>
          )}
        </div>

        {/* Actions */}
        <div className="flex flex-wrap gap-3 mt-6 pb-6">
          <button data-vmlx-control="session-settings-back" onClick={onBack} className="px-4 py-2 border border-border rounded hover:bg-accent">
            {t('common.back')}
          </button>
          <button
            data-vmlx-control="session-settings-save"
            onPointerDown={commitActiveSettingsInput}
            onClick={handleSave}
            disabled={!dirty || saving || restarting}
            className="px-6 py-2 bg-primary text-primary-foreground rounded hover:bg-primary/90 font-medium disabled:opacity-40"
          >
            {saving && !restarting
              ? t('common.saving')
              : t(isRunning ? 'sessions.settings.saveForNextRestart' : 'sessions.settings.saveSettings')}
          </button>
          {isRunning && (
            <button
              data-vmlx-control="session-settings-save-restart"
              onPointerDown={commitActiveSettingsInput}
              onClick={handleSaveAndRestart}
              disabled={saving || restarting}
              className="px-6 py-2 bg-success text-success-foreground rounded hover:bg-success/90 font-medium disabled:opacity-40"
            >
              {restarting ? t('sessions.settings.restarting') : t('sessions.settings.saveAndRestart')}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
