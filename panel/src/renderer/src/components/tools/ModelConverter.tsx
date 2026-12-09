import { useState, useEffect } from 'react'
import { ArrowLeft, CheckCircle2, XCircle, Play, Settings2, FolderOpen, AlertTriangle } from 'lucide-react'
import { useStreamingOperation } from './useStreamingOperation'
import { LogViewer } from './LogViewer'
import { getJangCompatWarning } from '../../lib/jangCompat'
import { useTranslation } from '../../i18n'

type QuantMode = 'mlx' | 'jang'
type Preset = 'balanced' | 'quality' | 'compact' | 'custom' | string

const MLX_PRESETS: Record<string, { bits: number; groupSize: number; labelKey: string; descKey: string }> = {
  balanced: { bits: 4, groupSize: 64, labelKey: 'tools.converter.presetBalancedLabel', descKey: 'tools.converter.presetBalancedDesc' },
  quality: { bits: 8, groupSize: 64, labelKey: 'tools.converter.presetQualityLabel', descKey: 'tools.converter.presetQualityDesc' },
  compact: { bits: 3, groupSize: 64, labelKey: 'tools.converter.presetCompactLabel', descKey: 'tools.converter.presetCompactDesc' },
}

const MLX_MODES = ['affine', 'mxfp4', 'nvfp4', 'mxfp8'] as const
const MLX_MODE_DEFAULTS: Record<string, { bits?: number; groupSize: number; allowedBits: number[]; allowedGroupSizes: number[] }> = {
  default: { groupSize: 64, allowedBits: [2, 3, 4, 6, 8], allowedGroupSizes: [32, 64, 128] },
  affine: { groupSize: 64, allowedBits: [2, 3, 4, 6, 8], allowedGroupSizes: [32, 64, 128] },
  mxfp4: { bits: 4, groupSize: 32, allowedBits: [4], allowedGroupSizes: [32] },
  nvfp4: { bits: 4, groupSize: 16, allowedBits: [4], allowedGroupSizes: [16] },
  mxfp8: { bits: 8, groupSize: 32, allowedBits: [8], allowedGroupSizes: [32] },
}

function normalizeMlxMode(raw?: string): string {
  const lowered = (raw || 'default').trim().toLowerCase()
  return (MLX_MODES as readonly string[]).includes(lowered) ? lowered : 'default'
}

const JANG_PRESETS: Record<string, { profile: string; method: string; label: string; desc: string; avgBits: string }> = {
  // 2-bit tier — ultra compact (attention MUST be protected at 2-bit)
  jang_2s: { profile: 'JANG_2S', method: 'mse', label: '2S — Tight', desc: '6-bit attn, 4-bit embed, 2-bit MLP', avgBits: '~2.3' },
  jang_2m: { profile: 'JANG_2M', method: 'mse', label: '2M — Balanced', desc: '8-bit attn, 4-bit embed, 2-bit MLP', avgBits: '~2.5' },
  jang_2l: { profile: 'JANG_2L', method: 'mse', label: '2L — Quality', desc: '8-bit attn, 6-bit embed, 2-bit MLP (proven 73% MMLU on 122B)', avgBits: '~2.7' },
  jang_1l: { profile: 'JANG_1L', method: 'mse', label: '1L — Max Quality 2-bit', desc: '8-bit attn+embed, 2-bit MLP (proven 6/6 free-form)', avgBits: '~2.4' },
  // 3-bit tier — only attention needs protection at 3-bit+
  jang_3s: { profile: 'JANG_3S', method: 'mse', label: '3S — Compact', desc: '6-bit attn, 3-bit everything else', avgBits: '~3.1' },
  jang_3m: { profile: 'JANG_3M', method: 'mse', label: '3M — Recommended', desc: '8-bit attn, 3-bit everything else', avgBits: '~3.2' },
  jang_3l: { profile: 'JANG_3L', method: 'mse', label: '3L — Protected', desc: '8-bit attn, 4-bit embed, 3-bit MLP', avgBits: '~3.4' },
  // 4-bit tier — standard quality, ~2% overhead on MoE for 8-bit attention
  jang_4s: { profile: 'JANG_4S', method: 'mse', label: '4S — Light', desc: '6-bit attn, 4-bit everything else', avgBits: '~4.1' },
  jang_4m: { profile: 'JANG_4M', method: 'mse', label: '4M — Standard', desc: '8-bit attn, 4-bit everything else (~2% overhead on MoE)', avgBits: '~4.2' },
  jang_4l: { profile: 'JANG_4L', method: 'mse', label: '4L — Premium', desc: '8-bit attn, 6-bit embed, 4-bit MLP', avgBits: '~4.5' },
  // 6-bit tier — near lossless
  jang_6m: { profile: 'JANG_6M', method: 'mse', label: '6M — Near Lossless', desc: '8-bit attn, 6-bit everything else', avgBits: '~6.2' },
}

interface ModelConverterProps {
  initialModelPath?: string | null
  onBack: () => void
  onServe?: (modelPath: string) => void
  models?: Array<{ name: string; path: string }>
}

export function ModelConverter({ initialModelPath, onBack, onServe, models = [] }: ModelConverterProps) {
  const { t } = useTranslation()
  const [modelPath, setModelPath] = useState(initialModelPath || '')
  const [quantMode, setQuantMode] = useState<QuantMode>('jang')
  const [preset, setPreset] = useState<Preset>('jang_3m')
  const [bits, setBits] = useState(4)
  const [groupSize, setGroupSize] = useState(64)
  const [mode, setMode] = useState('default')
  const [dtype, setDtype] = useState('')
  const [jangMethod, setJangMethod] = useState('mse')
  // Custom JANG mixed-precision settings
  const [customCritical, setCustomCritical] = useState(8)
  const [customImportant, setCustomImportant] = useState(4)
  const [customCompress, setCustomCompress] = useState(3)
  const [outputDir, setOutputDir] = useState('')
  const [force, setForce] = useState(false)
  const [skipVerify, setSkipVerify] = useState(false)
  const [trustRemoteCode, setTrustRemoteCode] = useState(false)

  const [success, setSuccess] = useState<boolean | null>(null)
  const [outputPath, setOutputPath] = useState<string | undefined>()
  const [detectedModelType, setDetectedModelType] = useState<string | null>(null)

  // Detect model_type from source bundle so we can warn about risky
  // profile/family combos before the user starts a conversion. Pure-frontend
  // helper at lib/jangCompat; no IPC inside the helper itself.
  useEffect(() => {
    let cancelled = false
    if (!modelPath || !modelPath.startsWith('/')) {
      setDetectedModelType(null)
      return
    }
    const api = (window as any).api?.models
    if (!api?.detectConfig) return
    api.detectConfig(modelPath).then((cfg: { model_type?: string; family?: string } | null) => {
      if (cancelled) return
      setDetectedModelType(cfg?.model_type || cfg?.family || null)
    }).catch(() => {
      if (cancelled) return
      setDetectedModelType(null)
    })
    return () => { cancelled = true }
  }, [modelPath])

  const jangCompatWarning = (() => {
    if (quantMode !== 'jang') return null
    if (!(preset in JANG_PRESETS)) return null
    const profile = JANG_PRESETS[preset].profile
    return getJangCompatWarning(detectedModelType, profile)
  })()

  const { running, logLines, wasCancelled, completion, operation, start, cancel } = useStreamingOperation()

  useEffect(() => {
    if (operation?.command !== 'convert') return
    const args = operation.args
    const option = (name: string) => {
      const index = args.indexOf(name)
      return index >= 0 ? args[index + 1] : undefined
    }
    setModelPath(args[0] || '')
    setOutputDir(option('--output') || '')
    setForce(args.includes('--force'))
    setSkipVerify(args.includes('--skip-verify'))
    setTrustRemoteCode(args.includes('--trust-remote-code'))

    const profile = option('--jang-profile')
    if (profile) {
      setQuantMode('jang')
      const presetEntry = Object.entries(JANG_PRESETS).find(([, value]) => value.profile === profile)
      if (presetEntry) {
        setPreset(presetEntry[0])
      } else if (profile.startsWith('CUSTOM_')) {
        const custom = profile.split('_').slice(1).map(Number)
        if (custom.length === 3 && custom.every(Number.isFinite)) {
          setCustomCritical(custom[0])
          setCustomImportant(custom[1])
          setCustomCompress(custom[2])
          setPreset('jang_custom')
        }
      }
      setJangMethod(option('--jang-method') || 'mse')
      return
    }

    setQuantMode('mlx')
    const restoredMode = normalizeMlxMode(option('--mode'))
    const modeDefaults = MLX_MODE_DEFAULTS[restoredMode] || MLX_MODE_DEFAULTS.default
    const rawBits = Number(option('--bits') || modeDefaults.bits || 4)
    const rawGroupSize = Number(option('--group-size') || modeDefaults.groupSize || 64)
    const restoredBits = modeDefaults.allowedBits.includes(rawBits)
      ? rawBits
      : (modeDefaults.bits ?? modeDefaults.allowedBits[0])
    const restoredGroupSize = modeDefaults.allowedGroupSizes.includes(rawGroupSize)
      ? rawGroupSize
      : modeDefaults.groupSize
    setBits(restoredBits)
    setGroupSize(restoredGroupSize)
    setMode(restoredMode)
    setDtype(option('--dtype') || '')
    const matchingPreset = Object.entries(MLX_PRESETS).find(([, value]) => (
      restoredMode === 'default' && value.bits === restoredBits && value.groupSize === restoredGroupSize
    ))
    setPreset(matchingPreset?.[0] || 'custom')
  }, [operation])

  useEffect(() => {
    if (!completion) return
    setSuccess(completion.success)
    if (!completion.success) return
    const pathLine = logLines.find((l: string) => l.match(/^\s*Output(?:\s+path)?:\s/))
    if (pathLine) {
      setOutputPath(pathLine.replace(/^\s*Output(?:\s+path)?:\s*/, '').trim())
    }
  }, [completion, logLines])

  // Derive progress status from log lines for the progress indicator
  const progressStatus = (() => {
    if (!running || logLines.length === 0) return null
    // Look for common progress patterns from jang_tools and mlx-lm
    for (let i = logLines.length - 1; i >= Math.max(0, logLines.length - 20); i--) {
      const line = logLines[i]
      // jang_tools: "Quantizing layer 15/32" or "Layer 15/32"
      const layerMatch = line.match(/(?:layer|Layer)\s+(\d+)\s*[/]\s*(\d+)/i)
      if (layerMatch) {
        const current = parseInt(layerMatch[1])
        const total = parseInt(layerMatch[2])
        return { label: t('tools.converter.quantizingLayer', { current, total }), percent: Math.round((current / total) * 100) }
      }
      // Percentage patterns: "45%" or "45.2%"
      const pctMatch = line.match(/(\d+(?:\.\d+)?)\s*%/)
      if (pctMatch) {
        const pct = Math.min(100, Math.round(parseFloat(pctMatch[1])))
        return { label: line.trim().slice(0, 60), percent: pct }
      }
      // Phase detection
      if (/calibrat/i.test(line)) return { label: t('tools.converter.calibrating'), percent: undefined }
      if (/quantiz/i.test(line)) return { label: t('tools.converter.quantizing'), percent: undefined }
      if (/saving|writing/i.test(line)) return { label: t('tools.converter.savingWeights'), percent: 90 }
      if (/smoke.*test|verif/i.test(line)) return { label: t('tools.converter.verifyingOutput'), percent: 95 }
      if (/download/i.test(line)) return { label: t('image.picker.downloadingModel'), percent: undefined }
      if (/load/i.test(line)) return { label: t('chat.interface.loadingBanner'), percent: undefined }
    }
    return { label: t('tools.converter.converting'), percent: undefined }
  })()

  useEffect(() => {
    if (initialModelPath) setModelPath(initialModelPath)
  }, [initialModelPath])

  useEffect(() => {
    if (preset in MLX_PRESETS) {
      const p = MLX_PRESETS[preset]
      setBits(p.bits)
      setGroupSize(p.groupSize)
      setMode('default')
    } else if (preset in JANG_PRESETS) {
      setJangMethod(JANG_PRESETS[preset].method)
    }
  }, [preset])

  const runConvert = async () => {
    if (!modelPath.trim() || running) return
    setSuccess(null)
    setOutputPath(undefined)

    const isJang = preset in JANG_PRESETS || preset === 'jang_custom'
    // For custom mix, create a dynamic profile name that jang-tools will interpret
    const jangProfile = preset === 'jang_custom'
      ? `CUSTOM_${customCritical}_${customImportant}_${customCompress}`
      : (isJang ? JANG_PRESETS[preset].profile : undefined)
    const { ipcResult, allLines } = await start(() =>
      window.api.developer.convert({
        model: modelPath.trim(),
        output: outputDir || undefined,
        bits,
        groupSize,
        mode: mode !== 'default' ? mode : undefined,
        dtype: dtype || undefined,
        force,
        skipVerify,
        trustRemoteCode,
        jangProfile,
        jangMethod: isJang ? jangMethod : undefined,
      })
    )

    if (ipcResult?.cancelled) {
      setSuccess(false)
    } else {
      const ok = ipcResult?.success ?? false
      setSuccess(ok)
      if (ok) {
        // Match both "Output path: /path" (MLX) and "  Output: /path" (JANG)
        const pathLine = allLines?.find((l: string) => l.match(/^\s*Output(?:\s+path)?:\s/))
        if (pathLine) setOutputPath(pathLine.replace(/^\s*Output(?:\s+path)?:\s*/, '').trim())
      }
    }
  }

  const handleBrowseOutput = async () => {
    try {
      const dir = await window.api.developer.browseOutputDir()
      if (dir) setOutputDir(dir)
    } catch { /* dialog cancelled or unavailable */ }
  }

  return (
    <div className="p-6 overflow-auto h-full">
      <div className="max-w-3xl mx-auto space-y-6">
        <button
          onClick={onBack}
          className="text-xs text-muted-foreground hover:text-foreground inline-flex items-center gap-1"
        >
          <ArrowLeft className="h-3 w-3" />
          {t('common.back')}
        </button>

        <h2 className="text-2xl font-bold">{t('tools.converter.modelConverter')}</h2>
        <p className="text-sm text-muted-foreground">
          {t('tools.converter.convertHfDesc')}
        </p>

        {/* Quantization Mode Toggle */}
        <div className="space-y-2">
          <label className="text-sm font-medium">{t('tools.converter.format')}</label>
          <div className="flex gap-2">
            <button
              onClick={() => { setQuantMode('jang'); setPreset('jang_3m') }}
              disabled={running}
              className={`flex-1 px-4 py-2.5 text-sm rounded-lg border transition-colors ${
                quantMode === 'jang'
                  ? 'border-violet-500 bg-violet-500/10 text-violet-400'
                  : 'border-border hover:bg-accent text-muted-foreground'
              }`}
            >
              <span className="font-medium">JANG</span>
              <span className="text-xs block mt-0.5 opacity-75">{t('tools.converter.mixedAdaptive')}</span>
            </button>
            <button
              onClick={() => { setQuantMode('mlx'); setPreset('balanced') }}
              disabled={running}
              className={`flex-1 px-4 py-2.5 text-sm rounded-lg border transition-colors ${
                quantMode === 'mlx'
                  ? 'border-primary bg-primary/10 text-primary'
                  : 'border-border hover:bg-accent text-muted-foreground'
              }`}
            >
              <span className="font-medium">{t('tools.converter.mlxUniform')}</span>
              <span className="text-xs block mt-0.5 opacity-75">{t('tools.converter.standardUniform')}</span>
            </button>
          </div>
        </div>

        {/* Model input */}
        <div className="space-y-2">
          <label className="text-sm font-medium">{t('tools.converter.sourceModel')}</label>
          <p className="text-xs text-muted-foreground">
            {t('tools.converter.localPathOrRepo')}
          </p>
          <input
            type="text"
            value={modelPath}
            onChange={e => setModelPath(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && runConvert()}
            placeholder={t('tools.converter.sourcePlaceholder')}
            className="w-full px-3 py-2 bg-background border border-input rounded text-sm focus:outline-none focus:ring-1 focus:ring-ring"
            list="convert-model-paths"
            disabled={running}
          />
          <datalist id="convert-model-paths">
            {models.map(m => (
              <option key={m.path} value={m.path}>{m.name}</option>
            ))}
          </datalist>
        </div>

        {/* Presets */}
        <div className="space-y-3">
          <label className="text-sm font-medium">{t('tools.converter.profile')}</label>
          <div className="grid grid-cols-2 gap-2">
            {quantMode === 'jang' ? (
              <>
                {['2-bit', '3-bit', '4-bit', '6-bit'].map(tier => {
                  const tierKeys = Object.entries(JANG_PRESETS).filter(([, p]) => {
                    if (tier === '2-bit') return p.profile.startsWith('JANG_2') || p.profile === 'JANG_1L'
                    if (tier === '3-bit') return p.profile.startsWith('JANG_3')
                    if (tier === '4-bit') return p.profile.startsWith('JANG_4')
                    if (tier === '6-bit') return p.profile.startsWith('JANG_6')
                    return false
                  })
                  if (tierKeys.length === 0) return null
                  return (
                    <div key={tier} className="col-span-2">
                      <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">{t('convert.tier', { tier })}</p>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                        {tierKeys.map(([key, p]) => (
                          <button
                            key={key}
                            onClick={() => setPreset(key)}
                            disabled={running}
                            className={`p-2 text-left border rounded transition-colors ${
                              preset === key
                                ? 'border-violet-500 bg-violet-500/5'
                                : 'border-border hover:bg-accent'
                            }`}
                          >
                            <div className="flex items-center gap-1">
                              <p className="text-xs font-medium">{p.label}</p>
                              <span className="text-[9px] px-1 py-0.5 rounded bg-violet-500/15 text-violet-400">{p.avgBits}</span>
                            </div>
                            <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{p.desc}</p>
                          </button>
                        ))}
                      </div>
                    </div>
                  )
                })}
                {/* Custom mix option */}
                <div className="col-span-2">
                  <p className="text-[10px] text-muted-foreground uppercase tracking-wider mb-1">{t('tools.converter.customMix')}</p>
                  <button
                    onClick={() => setPreset('jang_custom')}
                    disabled={running}
                    className={`w-full p-2 text-left border rounded transition-colors ${
                      preset === 'jang_custom'
                        ? 'border-violet-500 bg-violet-500/5'
                        : 'border-border hover:bg-accent'
                    }`}
                  >
                    <p className="text-xs font-medium">{t('tools.converter.customChooseBits')}</p>
                    <p className="text-[10px] text-muted-foreground mt-0.5">{t('tools.converter.customHint')}</p>
                  </button>
                  {preset === 'jang_custom' && (
                    <div className="grid grid-cols-3 gap-2 mt-2">
                      <div>
                        <label className="text-[10px] text-muted-foreground">{t('tools.converter.criticalAttention')}</label>
                        <select value={customCritical} onChange={e => setCustomCritical(Number(e.target.value))} disabled={running} className="w-full px-2 py-1 bg-background border border-input rounded text-xs">
                          {[2,3,4,5,6,8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                        </select>
                      </div>
                      <div>
                        <label className="text-[10px] text-muted-foreground">{t('tools.converter.importantEmbeddings')}</label>
                        <select value={customImportant} onChange={e => setCustomImportant(Number(e.target.value))} disabled={running} className="w-full px-2 py-1 bg-background border border-input rounded text-xs">
                          {[2,3,4,5,6,8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                        </select>
                      </div>
                      <div>
                        <label className="text-[10px] text-muted-foreground">{t('tools.converter.compressMlpFfn')}</label>
                        <select value={customCompress} onChange={e => setCustomCompress(Number(e.target.value))} disabled={running} className="w-full px-2 py-1 bg-background border border-input rounded text-xs">
                          {[2,3,4,5,6,8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                        </select>
                      </div>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <>
                {Object.entries(MLX_PRESETS).map(([key, p]) => (
                  <button
                    key={key}
                    onClick={() => setPreset(key as Preset)}
                    disabled={running}
                    className={`p-3 text-left border rounded-lg transition-colors ${
                      preset === key
                        ? 'border-primary bg-primary/5'
                        : 'border-border hover:bg-accent'
                    }`}
                  >
                    <p className="text-sm font-medium">{t(p.labelKey)}</p>
                    <p className="text-xs text-muted-foreground mt-0.5">{t(p.descKey)}</p>
                  </button>
                ))}
                <button
                  onClick={() => setPreset('custom')}
                  disabled={running}
                  className={`p-3 text-left border rounded-lg transition-colors ${
                    preset === 'custom'
                      ? 'border-primary bg-primary/5'
                      : 'border-border hover:bg-accent'
                  }`}
                >
                  <div className="flex items-center gap-1.5">
                    <Settings2 className="h-3.5 w-3.5" />
                    <p className="text-sm font-medium">{t('tools.converter.customFull')}</p>
                  </div>
                  <p className="text-xs text-muted-foreground mt-0.5">{t('tools.converter.fullControl')}</p>
                </button>
              </>
            )}
          </div>
        </div>

        {/* JANG method selector */}
        {quantMode === 'jang' && (
          <div className="space-y-2">
            <label className="text-sm font-medium">{t('tools.converter.quantizationMethod')}</label>
            <select
              value={jangMethod}
              onChange={e => setJangMethod(e.target.value)}
              disabled={running}
              className="w-full px-3 py-2 bg-background border border-input rounded text-sm"
            >
              <option value="mse">{t('tools.converter.mseOptimal')}</option>
              <option value="rtn">{t('tools.converter.rtnFast')}</option>
              <option value="mse-all">{t('tools.converter.mseEverywhere')}</option>
            </select>
          </div>
        )}

        {/* JANG hybrid compatibility warning */}
        {jangCompatWarning && (
          <div
            role="alert"
            data-vmlx-tone="warning"
            data-testid="jang-compat-warning"
            className="flex items-start gap-2 p-3 border border-amber-500/40 bg-amber-500/5 rounded-lg"
          >
            <AlertTriangle className="h-4 w-4 text-amber-500 mt-0.5 shrink-0" />
            <div className="text-xs text-amber-200">
              <p className="font-medium">{t('tools.converter.compatNoteFor', { type: detectedModelType ?? '' })}</p>
              <p className="mt-0.5 opacity-90">{jangCompatWarning}</p>
            </div>
          </div>
        )}

        {/* Advanced options (MLX custom preset only) */}
        {quantMode === 'mlx' && preset === 'custom' && (
          <div className="space-y-4 p-4 border border-border rounded-lg">
            <h3 className="text-sm font-medium">{t('tools.converter.advancedSettings')}</h3>

            <div className="grid grid-cols-2 gap-4">
              {(() => {
                const modeSpec = MLX_MODE_DEFAULTS[mode] || MLX_MODE_DEFAULTS.default
                const bitsLocked = modeSpec.allowedBits.length === 1
                const groupLocked = modeSpec.allowedGroupSizes.length === 1
                return (
                  <>
                    <div className="space-y-1">
                      <label className="text-xs font-medium">{t('tools.converter.bits')}</label>
                      <select
                        value={bits}
                        onChange={e => setBits(Number(e.target.value))}
                        disabled={running || bitsLocked}
                        className="w-full px-3 py-2 bg-background border border-input rounded text-sm"
                      >
                        {[2, 3, 4, 6, 8].filter(b => modeSpec.allowedBits.includes(b)).map(b => (
                          <option key={b} value={b}>{b}-bit</option>
                        ))}
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label className="text-xs font-medium">{t('tools.converter.groupSize')}</label>
                      <select
                        value={groupSize}
                        onChange={e => setGroupSize(Number(e.target.value))}
                        disabled={running || groupLocked}
                        className="w-full px-3 py-2 bg-background border border-input rounded text-sm"
                      >
                        {[16, 32, 64, 128].filter(g => modeSpec.allowedGroupSizes.includes(g)).map(g => (
                          <option key={g} value={g}>{g}</option>
                        ))}
                      </select>
                    </div>
                  </>
                )
              })()}

              <div className="space-y-1">
                <label className="text-xs font-medium">{t('tools.converter.mode')}</label>
                <select
                  value={mode}
                  onChange={e => {
                    const nextMode = e.target.value
                    setMode(nextMode)
                    const defaults = MLX_MODE_DEFAULTS[nextMode]
                    if (defaults) {
                      setGroupSize(defaults.groupSize)
                      if (defaults.bits !== undefined) setBits(defaults.bits)
                    }
                  }}
                  disabled={running}
                  className="w-full px-3 py-2 bg-background border border-input rounded text-sm"
                >
                  <option value="default">{t('tools.converter.modeDefault')}</option>
                  {MLX_MODES.map(m => (
                    <option key={m} value={m}>{m}</option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-medium">{t('tools.converter.nonQuantizedDtype')}</label>
                <select
                  value={dtype}
                  onChange={e => setDtype(e.target.value)}
                  disabled={running}
                  className="w-full px-3 py-2 bg-background border border-input rounded text-sm"
                >
                  <option value="">{t('tools.converter.dtypeAuto')}</option>
                  <option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option>
                </select>
              </div>
            </div>

          </div>
        )}

        {/* Options (shared between MLX and JANG) */}
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={force} onChange={e => setForce(e.target.checked)} disabled={running} className="rounded border-input" />
            <span className="text-muted-foreground">{t('tools.converter.forceOverwrite')}</span>
          </label>
          {quantMode === 'mlx' && (
            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={skipVerify} onChange={e => setSkipVerify(e.target.checked)} disabled={running} className="rounded border-input" />
              <span className="text-muted-foreground">{t('tools.converter.skipVerification')}</span>
            </label>
          )}
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={trustRemoteCode} onChange={e => setTrustRemoteCode(e.target.checked)} disabled={running} className="rounded border-input" />
            <span className="text-muted-foreground">{t('tools.converter.trustRemoteCode')}</span>
          </label>
        </div>

        {/* Output directory */}
        <div className="space-y-2">
          <label className="text-sm font-medium">{t('tools.converter.outputDirectory')}</label>
          <p className="text-xs text-muted-foreground">{t('tools.converter.leaveEmptyAutoName')}</p>
          <div className="flex gap-2">
            <input
              type="text"
              value={outputDir}
              onChange={e => setOutputDir(e.target.value)}
              placeholder={quantMode === 'jang' ? t('convert.outputDirPlaceholderJang') : t('convert.outputDirPlaceholderMlx')}
              className="flex-1 px-3 py-2 bg-background border border-input rounded text-sm focus:outline-none focus:ring-1 focus:ring-ring"
              disabled={running}
            />
            <button
              onClick={handleBrowseOutput}
              disabled={running}
              className="px-3 py-2 text-sm border border-input rounded hover:bg-accent transition-colors disabled:opacity-50"
              title={t('tools.converter.browseTitle')}
            >
              <FolderOpen className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Progress indicator */}
        {running && progressStatus && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span className="truncate">{progressStatus.label}</span>
              {progressStatus.percent != null && <span>{progressStatus.percent}%</span>}
            </div>
            <div className="w-full h-1.5 bg-accent rounded-full overflow-hidden">
              {progressStatus.percent != null ? (
                <div
                  className="h-full bg-primary rounded-full transition-all duration-300"
                  style={{ width: `${progressStatus.percent}%` }}
                />
              ) : (
                <div className="h-full bg-primary rounded-full animate-pulse" style={{ width: '100%', opacity: 0.5 }} />
              )}
            </div>
          </div>
        )}

        {/* Action buttons */}
        <div className="flex gap-3">
          {running ? (
            <button
              onClick={cancel}
              className="px-6 py-2.5 text-sm bg-destructive text-destructive-foreground rounded-md hover:bg-destructive/90 flex items-center gap-2"
            >
              {t('tools.converter.cancelConversion')}
            </button>
          ) : (
            <button
              onClick={runConvert}
              disabled={!modelPath.trim()}
              className="px-6 py-2.5 text-sm bg-primary text-primary-foreground rounded-md hover:bg-primary/90 disabled:opacity-50 flex items-center gap-2"
            >
              <Play className="h-4 w-4" />
              {quantMode === 'jang' ? t('convert.convertToJang') : t('convert.convertToMlx')}
            </button>
          )}
        </div>

        {/* Status */}
        {success !== null && (
          <div className={`p-4 rounded-lg border flex items-center gap-3 ${
            success ? 'bg-green-500/10 border-green-500/20' : 'bg-destructive/10 border-destructive/20'
          }`}>
            {success ? (
              <>
                <CheckCircle2 className="h-5 w-5 text-green-500" />
                <div className="flex-1">
                  <p className="text-sm font-medium">{t('tools.converter.conversionComplete')}</p>
                  {outputPath && <p className="text-xs text-muted-foreground mt-0.5">{outputPath}</p>}
                </div>
                {outputPath && onServe && (
                  <button
                    onClick={() => onServe(outputPath)}
                    className="px-3 py-1.5 text-xs bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5"
                  >
                    <Play className="h-3 w-3" />
                    {t('tools.converter.serveModel')}
                  </button>
                )}
              </>
            ) : (
              <>
                <XCircle className="h-5 w-5 text-destructive" />
                <p className="text-sm font-medium">{wasCancelled ? t('convert.conversionCancelled') : t('convert.conversionFailed')}</p>
              </>
            )}
          </div>
        )}

        <LogViewer logLines={logLines} running={running} defaultOpen />
      </div>
    </div>
  )
}
