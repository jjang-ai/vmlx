import { useState, useEffect } from 'react'
import {
  ArrowLeft,
  CheckCircle2,
  XCircle,
  Play,
  Settings2,
  FolderOpen,
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Loader2,
} from 'lucide-react'
import { useStreamingOperation } from './useStreamingOperation'
import { LogViewer } from './LogViewer'
import { getJangCompatWarning } from '../../lib/jangCompat'
import { useTranslation } from '../../i18n'

type QuantMode = 'jang' | 'jangh' | 'janght' | 'mlx'
type Preset = 'balanced' | 'quality' | 'compact' | 'custom' | string

interface PlanPreview {
  model_type?: string
  architecture?: string
  param_count_billions?: number
  is_moe?: boolean
  n_routed_experts?: number
  source_weight_gb?: number
  family?: {
    family: string
    display_name: string
    has_vision?: boolean
    has_audio?: boolean
    has_mtp?: boolean
    has_dflash2?: boolean
    has_dspark?: boolean
    has_ple_or_engram?: boolean
  } | null
  capabilities?: {
    reasoning_parser?: string | null
    tool_parser?: string | null
    cache_type?: string | null
  } | null
  recommendation?: {
    recommended?: {
      family?: string
      profile?: string
      method?: string
      hadamard?: boolean
    }
    beginner_summary?: string
    warnings?: string[]
  } | null
  plan?: {
    canonical_tag?: string
    whole_model_bpw?: number
    resident_gib?: number
    excluded_ple_gib?: number
    excluded_drafter_gib?: number
    total_disk_gib?: number
  } | null
}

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
  // 2-bit tier
  jang_2s: { profile: 'JANG_2S', method: 'mse', label: '2S', desc: '6-bit attn, 4-bit embed, 2-bit MLP', avgBits: '~2.3' },
  jang_2m: { profile: 'JANG_2M', method: 'mse', label: '2M', desc: '8-bit attn, 4-bit embed, 2-bit MLP', avgBits: '~2.5' },
  jang_2l: { profile: 'JANG_2L', method: 'mse', label: '2L', desc: '8-bit attn, 6-bit embed, 2-bit MLP', avgBits: '~2.7' },
  jang_1l: { profile: 'JANG_1L', method: 'mse', label: '1L', desc: '8-bit attn+embed, 2-bit MLP', avgBits: '~2.4' },
  // 3-bit tier
  jang_3s: { profile: 'JANG_3S', method: 'mse', label: '3S', desc: '6-bit attn, 3-bit rest', avgBits: '~3.1' },
  jang_3m: { profile: 'JANG_3M', method: 'mse', label: '3M', desc: '8-bit attn, 3-bit rest', avgBits: '~3.2' },
  jang_3l: { profile: 'JANG_3L', method: 'mse', label: '3L', desc: '8-bit attn, 4-bit embed, 3-bit MLP', avgBits: '~3.4' },
  // 4-bit tier
  jang_4s: { profile: 'JANG_4S', method: 'mse', label: '4S', desc: '6-bit attn, 4-bit rest', avgBits: '~4.1' },
  jang_4m: { profile: 'JANG_4M', method: 'mse', label: '4M', desc: '8-bit attn, 4-bit rest (~2% MoE overhead)', avgBits: '~4.2' },
  jang_4l: { profile: 'JANG_4L', method: 'mse', label: '4L', desc: '8-bit attn, 6-bit embed, 4-bit MLP', avgBits: '~4.5' },
  jang_4k: { profile: 'JANG_4K', method: 'mse', label: '4K', desc: 'Budget-neutral K-quant 4-bit default', avgBits: '~4.0' },
  // 6-bit tier
  jang_6m: { profile: 'JANG_6M', method: 'mse', label: '6M', desc: '8-bit attn, 6-bit rest (near lossless)', avgBits: '~6.2' },
}

const JANGH_PRESETS: Record<string, { profile: string; bits: number; label: string; desc: string; avgBits: string }> = {
  jangh_2: { profile: 'JANGH2', bits: 2, label: 'JANGH2', desc: '2-bit H32 odd-cubic GPTQ + unit-gain', avgBits: '~2.3' },
  jangh_3: { profile: 'JANGH3', bits: 3, label: 'JANGH3', desc: '3-bit H32 odd-cubic (beats 3-bit affine)', avgBits: '~3.2' },
  jangh_4: { profile: 'JANGH4', bits: 4, label: 'JANGH4', desc: '4-bit H32 odd-cubic near-lossless', avgBits: '~4.2' },
}

const JANGHT_PRESETS: Record<string, { profile: string; bpw: number; label: string; desc: string; avgBits: string }> = {
  janght_1_5: { profile: 'JANGHT1.5', bpw: 1.5, label: 'JANGHT 1.5', desc: 'Ultra-compact MoE trellis + Hadamard', avgBits: '1.5 bpw' },
  janght_2_0: { profile: 'JANGHT2.0', bpw: 2.0, label: 'JANGHT 2.0', desc: 'Compact MoE + protected trunk', avgBits: '2.0 bpw' },
  janght_2_3: { profile: 'JANGHT2.3', bpw: 2.3, label: 'JANGHT 2.3', desc: 'Balanced MoE sweet spot', avgBits: '2.3 bpw' },
  janght_2_5: { profile: 'JANGHT2.5', bpw: 2.5, label: 'JANGHT 2.5', desc: 'High-fidelity mixed trellis + Hadamard', avgBits: '2.5 bpw' },
  janght_3_0: { profile: 'JANGHT3.0', bpw: 3.0, label: 'JANGHT 3.0', desc: 'Near-lossless MoE + 8-bit head/attn', avgBits: '3.0 bpw' },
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
  const [preset, setPreset] = useState<Preset>('jang_4m')
  const [bits, setBits] = useState(4)
  const [groupSize, setGroupSize] = useState(64)
  const [mode, setMode] = useState('default')
  const [dtype, setDtype] = useState('')
  const [jangMethod, setJangMethod] = useState('mse')
  const [customCritical, setCustomCritical] = useState(8)
  const [customImportant, setCustomImportant] = useState(4)
  const [customCompress, setCustomCompress] = useState(3)

  // Modern JANG / JANGH / JANGHT pipeline options
  const [targetBpw, setTargetBpw] = useState('')
  const [targetGib, setTargetGib] = useState('')
  const [v2Fractional, setV2Fractional] = useState(false)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [macInt8, setMacInt8] = useState(true)
  const [hadamard, setHadamard] = useState(false)
  const [smoothquant, setSmoothquant] = useState(false)
  const [calibrationMode, setCalibrationMode] = useState<'weights' | 'activations'>('weights')
  const [imatrixPath, setImatrixPath] = useState('')
  const [smoothquantStats, setSmoothquantStats] = useState('')
  const [hessiansDir, setHessiansDir] = useState('')
  const [jangBlockSize, setJangBlockSize] = useState(0)
  const [pageAlign16k, setPageAlign16k] = useState(true)
  const [opKind, setOpKind] = useState<'convert' | 'calibrate'>('convert')

  const [outputDir, setOutputDir] = useState('')
  const [force, setForce] = useState(false)
  const [skipVerify, setSkipVerify] = useState(false)
  const [trustRemoteCode, setTrustRemoteCode] = useState(false)

  const [success, setSuccess] = useState<boolean | null>(null)
  const [outputPath, setOutputPath] = useState<string | undefined>()
  const [detectedModelType, setDetectedModelType] = useState<string | null>(null)
  const [planPreview, setPlanPreview] = useState<PlanPreview | null>(null)
  const [planLoading, setPlanLoading] = useState(false)

  // Live header-only family & allocation plan preview for local model folders
  useEffect(() => {
    let cancelled = false
    const trimmed = modelPath.trim()
    if (!trimmed || !trimmed.startsWith('/')) {
      setDetectedModelType(null)
      setPlanPreview(null)
      setPlanLoading(false)
      return
    }
    const modelsApi = (window as any).api?.models
    if (modelsApi?.detectConfig) {
      modelsApi.detectConfig(trimmed).then((cfg: { model_type?: string; family?: string } | null) => {
        if (!cancelled) setDetectedModelType(cfg?.model_type || cfg?.family || null)
      }).catch(() => {
        if (!cancelled) setDetectedModelType(null)
      })
    }

    const devApi = (window as any).api?.developer
    if (!devApi?.plan) return
    const timer = setTimeout(() => {
      setPlanLoading(true)
      const planMode =
        quantMode === 'janght' ? 'janght' :
        quantMode === 'jangh' ? 'jangh' : 'affine'
      const parsedBpw =
        quantMode === 'janght' && preset in JANGHT_PRESETS
          ? JANGHT_PRESETS[preset].bpw
          : quantMode === 'jangh' && preset in JANGH_PRESETS
            ? JANGH_PRESETS[preset].bits
            : (parseFloat(targetBpw) || undefined)
      const parsedGib = parseFloat(targetGib) || undefined
      devApi.plan({
        model: trimmed,
        mode: planMode,
        targetBpw: parsedGib ? undefined : parsedBpw,
        targetGib: parsedGib,
        v2Fractional,
      }).then((res: { success: boolean; plan?: PlanPreview }) => {
        if (cancelled) return
        if (res?.success && res.plan) {
          setPlanPreview(res.plan)
          if (res.plan.model_type) setDetectedModelType(res.plan.model_type)
        } else {
          setPlanPreview(null)
        }
      }).catch(() => {
        if (!cancelled) setPlanPreview(null)
      }).finally(() => {
        if (!cancelled) setPlanLoading(false)
      })
    }, 300)

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [modelPath, quantMode, preset, targetBpw, targetGib, v2Fractional])

  const jangCompatWarning = (() => {
    if (quantMode !== 'jang') return null
    if (!(preset in JANG_PRESETS)) return null
    return getJangCompatWarning(detectedModelType, JANG_PRESETS[preset].profile)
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

    const pipeline = option('--jang-pipeline')
    const profile = option('--jang-profile')
    if (pipeline === 'janght' || profile?.startsWith('JANGHT')) {
      setQuantMode('janght')
      const found = Object.entries(JANGHT_PRESETS).find(([, v]) => v.profile === profile)
      setPreset(found ? found[0] : 'janght_custom')
      return
    }
    if (pipeline === 'jangh' || profile?.startsWith('JANGH')) {
      setQuantMode('jangh')
      const found = Object.entries(JANGH_PRESETS).find(([, v]) => v.profile === profile)
      setPreset(found ? found[0] : 'jangh_custom')
      return
    }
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
    const imatrixLine = logLines.find((l: string) => l.match(/^\s*Imatrix\s+path:\s/i))
    if (imatrixLine) {
      setImatrixPath(imatrixLine.replace(/^\s*Imatrix\s+path:\s*/i, '').trim())
    }
    const sqLine = logLines.find((l: string) => l.match(/^\s*SmoothQuant\s+stats\s+path:\s/i))
    if (sqLine) {
      setSmoothquantStats(sqLine.replace(/^\s*SmoothQuant\s+stats\s+path:\s*/i, '').trim())
      setSmoothquant(true)
    }
  }, [completion, logLines])

  const progressStatus = (() => {
    if (!running || logLines.length === 0) return null
    for (let i = logLines.length - 1; i >= Math.max(0, logLines.length - 20); i--) {
      const line = logLines[i]
      const layerMatch = line.match(/(?:layer|Layer)\s+(\d+)\s*[/]\s*(\d+)/i)
      if (layerMatch) {
        const current = parseInt(layerMatch[1])
        const total = parseInt(layerMatch[2])
        return { label: t('tools.converter.quantizingLayer', { current, total }), percent: Math.round((current / total) * 100) }
      }
      const pctMatch = line.match(/(\d+(?:\.\d+)?)\s*%/)
      if (pctMatch) {
        const pct = Math.min(100, Math.round(parseFloat(pctMatch[1])))
        return { label: line.trim().slice(0, 60), percent: pct }
      }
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

  const applyRecommendation = () => {
    const rec = planPreview?.recommendation?.recommended
    if (!rec) return
    const recProfile = (rec.profile || 'JANG_4K').toUpperCase()
    setQuantMode('jang')
    const entry = Object.entries(JANG_PRESETS).find(([, v]) => v.profile === recProfile)
    if (entry) {
      setPreset(entry[0])
    } else {
      setPreset('jang_4k')
    }
    if (rec.method) setJangMethod(rec.method)
    if (typeof rec.hadamard === 'boolean') setHadamard(rec.hadamard)
  }

  const runCalibration = async () => {
    if (!modelPath.trim() || running) return
    setOpKind('calibrate')
    setSuccess(null)
    const devApi = (window as any).api?.developer
    if (!devApi?.calibrate) return
    const { ipcResult, allLines } = await start(() =>
      devApi.calibrate({
        model: modelPath.trim(),
        mode: calibrationMode,
        backend: 'auto',
        blockSize: jangBlockSize || undefined,
      })
    )
    if (ipcResult?.cancelled) {
      setSuccess(false)
    } else {
      const ok = ipcResult?.success ?? false
      setSuccess(ok)
      if (ok && allLines) {
        const imLine = allLines.find((l: string) => l.match(/^\s*Imatrix\s+path:\s/i))
        if (imLine) setImatrixPath(imLine.replace(/^\s*Imatrix\s+path:\s*/i, '').trim())
        const sqLine = allLines.find((l: string) => l.match(/^\s*SmoothQuant\s+stats\s+path:\s/i))
        if (sqLine) {
          setSmoothquantStats(sqLine.replace(/^\s*SmoothQuant\s+stats\s+path:\s*/i, '').trim())
          setSmoothquant(true)
        }
      }
    }
  }

  const runConvert = async () => {
    if (!modelPath.trim() || running) return
    setOpKind('convert')
    setSuccess(null)
    setOutputPath(undefined)

    const isJangLegacy = quantMode === 'jang'
    const isJangh = quantMode === 'jangh'
    const isJanght = quantMode === 'janght'

    let jangProfile: string | undefined
    let jangPipeline: 'auto' | 'legacy' | 'affine' | 'jangh' | 'janght' | undefined
    let parsedBpw: number | undefined
    let parsedGib: number | undefined
    let janghBits: number | undefined

    if (isJangLegacy) {
      jangProfile =
        preset === 'jang_custom'
          ? `CUSTOM_${customCritical}_${customImportant}_${customCompress}`
          : (JANG_PRESETS[preset]?.profile || 'JANG_4M')
      jangPipeline = 'legacy'
    } else if (isJangh) {
      jangPipeline = 'jangh'
      if (preset in JANGH_PRESETS) {
        jangProfile = JANGH_PRESETS[preset].profile
        janghBits = JANGH_PRESETS[preset].bits
      } else {
        jangProfile = 'JANGH'
        parsedBpw = parseFloat(targetBpw) || undefined
        parsedGib = parseFloat(targetGib) || undefined
      }
    } else if (isJanght) {
      jangPipeline = 'janght'
      if (preset in JANGHT_PRESETS) {
        jangProfile = JANGHT_PRESETS[preset].profile
        parsedBpw = JANGHT_PRESETS[preset].bpw
      } else {
        jangProfile = 'JANGHT'
        parsedBpw = parseFloat(targetBpw) || undefined
        parsedGib = parseFloat(targetGib) || undefined
      }
    }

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
        jangMethod: isJangLegacy ? jangMethod : undefined,
        jangPipeline,
        targetBpw: parsedBpw,
        targetGib: parsedGib,
        v2Fractional: isJanght ? v2Fractional : undefined,
        janghBits,
        hadamard: isJangLegacy ? hadamard : undefined,
        smoothquant: !isJangLegacy ? undefined : smoothquant,
        smoothquantStats: smoothquantStats.trim() || undefined,
        hessians: hessiansDir.trim() || undefined,
        macInt8,
        pageAlign: pageAlign16k ? 16384 : 0,
        blockSize: jangBlockSize > 0 ? jangBlockSize : undefined,
        calibrationMethod: isJangLegacy && !imatrixPath.trim() ? calibrationMode : undefined,
        imatrixPath: imatrixPath.trim() || undefined,
      })
    )

    if (ipcResult?.cancelled) {
      setSuccess(false)
    } else {
      const ok = ipcResult?.success ?? false
      setSuccess(ok)
      if (ok) {
        const pathLine = allLines?.find((l: string) => l.match(/^\s*Output(?:\s+path)?:\s/))
        if (pathLine) setOutputPath(pathLine.replace(/^\s*Output(?:\s+path)?:\s*/, '').trim())
      }
    }
  }

  const handleBrowseOutput = async () => {
    try {
      const dir = await window.api.developer.browseOutputDir()
      if (dir) setOutputDir(dir)
    } catch { /* cancelled */ }
  }

  const handleBrowseModel = async () => {
    try {
      const devApi = (window as any).api?.developer
      const dir = devApi?.browseModelDir ? await devApi.browseModelDir() : await devApi?.browseOutputDir?.()
      if (dir) setModelPath(dir)
    } catch { /* cancelled */ }
  }

  const handleBrowseFile = async (setter: (val: string) => void, directory = false) => {
    try {
      const devApi = (window as any).api?.developer
      if (!devApi?.browseFile) return
      const picked = await devApi.browseFile({
        directory,
        extensions: directory ? undefined : ['safetensors'],
      })
      if (picked) setter(picked)
    } catch { /* cancelled */ }
  }

  const convertButtonLabel =
    quantMode === 'janght'
      ? t('tools.converter.convertToJanght')
      : quantMode === 'jangh'
        ? t('tools.converter.convertToJangh')
        : quantMode === 'jang'
          ? t('convert.convertToJang')
          : t('convert.convertToMlx')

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

        <div>
          <h2 className="text-2xl font-bold">{t('tools.converter.modelConverter')}</h2>
          <p className="text-sm text-muted-foreground mt-1">
            {t('tools.converter.convertHfDesc')}
          </p>
        </div>

        {/* Format selector — 4 clean monochrome options */}
        <div className="space-y-2">
          <label className="text-sm font-medium">{t('tools.converter.format')}</label>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {([
              { id: 'jang', title: 'JANG', desc: t('tools.converter.mixedAdaptive'), defaultPreset: 'jang_4m' },
              { id: 'jangh', title: t('tools.converter.janghName'), desc: t('tools.converter.janghDesc'), defaultPreset: 'jangh_3' },
              { id: 'janght', title: t('tools.converter.janghtName'), desc: t('tools.converter.janghtDesc'), defaultPreset: 'janght_2_3' },
              { id: 'mlx', title: t('tools.converter.mlxUniform'), desc: t('tools.converter.standardUniform'), defaultPreset: 'balanced' },
            ] as const).map(opt => (
              <button
                key={opt.id}
                onClick={() => { setQuantMode(opt.id); setPreset(opt.defaultPreset) }}
                disabled={running}
                className={`px-3 py-2.5 text-left rounded-lg border transition-colors ${
                  quantMode === opt.id
                    ? 'border-primary bg-primary/10 text-foreground'
                    : 'border-border bg-card hover:bg-accent text-muted-foreground'
                }`}
              >
                <span className="text-sm font-medium block">{opt.title}</span>
                <span className="text-[11px] block mt-0.5 text-muted-foreground leading-snug">{opt.desc}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Source Model input + folder picker */}
        <div className="space-y-2">
          <label className="text-sm font-medium">{t('tools.converter.sourceModel')}</label>
          <p className="text-xs text-muted-foreground">
            {t('tools.converter.localPathOrRepo')}
          </p>
          <div className="flex gap-2">
            <input
              type="text"
              value={modelPath}
              onChange={e => setModelPath(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && runConvert()}
              placeholder={t('tools.converter.sourcePlaceholder')}
              className="flex-1 px-3 py-2 bg-background border border-input rounded text-sm focus:outline-none focus:ring-1 focus:ring-ring"
              list="convert-model-paths"
              disabled={running}
            />
            <button
              onClick={handleBrowseModel}
              disabled={running}
              className="px-3 py-2 text-sm border border-input rounded hover:bg-accent transition-colors disabled:opacity-50"
              title={t('tools.converter.browseModelDir')}
            >
              <FolderOpen className="h-4 w-4" />
            </button>
          </div>
          <datalist id="convert-model-paths">
            {models.map(m => (
              <option key={m.path} value={m.path}>{m.name}</option>
            ))}
          </datalist>
        </div>

        {/* Live Detected Model Plan card */}
        {(planLoading || planPreview) && (
          <div className="p-3.5 rounded-lg border border-border bg-card space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                {planLoading && <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground shrink-0" />}
                <p className="text-xs font-medium text-foreground">
                  {planLoading ? t('tools.converter.planningModel') : t('tools.converter.planSummary')}
                </p>
              </div>
              {planPreview?.recommendation?.recommended?.profile && (
                <button
                  onClick={applyRecommendation}
                  disabled={running}
                  className="text-xs px-2.5 py-1 rounded border border-border hover:bg-accent text-foreground shrink-0"
                >
                  {t('tools.converter.applyRecommended')} ({planPreview.recommendation.recommended.profile})
                </button>
              )}
            </div>
            {planPreview && (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs">
                <div>
                  <span className="text-muted-foreground block text-[11px]">{t('tools.converter.familyLabel')}</span>
                  <span className="font-mono text-foreground">
                    {planPreview.family?.family || planPreview.model_type || '—'}
                  </span>
                </div>
                {planPreview.capabilities && (
                  <div>
                    <span className="text-muted-foreground block text-[11px]">{t('tools.converter.parsersLabel')}</span>
                    <span className="font-mono text-foreground">
                      {planPreview.capabilities.reasoning_parser || '—'} / {planPreview.capabilities.tool_parser || '—'}
                    </span>
                  </div>
                )}
                {planPreview.plan && (
                  <div>
                    <span className="text-muted-foreground block text-[11px]">{t('tools.converter.estimatedResident')}</span>
                    <span className="font-mono tabular-nums text-foreground">
                      {`${planPreview.plan.resident_gib?.toFixed(2) ?? '0.00'} GB (${planPreview.plan.whole_model_bpw?.toFixed(2) ?? '0.00'} bpw)`}
                    </span>
                  </div>
                )}
                {planPreview.plan?.excluded_ple_gib ? (
                  <div>
                    <span className="text-muted-foreground block text-[11px]">{t('tools.converter.ssdTableSize')}</span>
                    <span className="font-mono tabular-nums text-foreground">
                      {`${planPreview.plan.excluded_ple_gib.toFixed(2)} GB`}
                    </span>
                  </div>
                ) : null}
              </div>
            )}
          </div>
        )}

        {/* Presets */}
        <div className="space-y-3">
          <label className="text-sm font-medium">{t('tools.converter.profile')}</label>

          {quantMode === 'jang' && (
            <div className="space-y-2.5">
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
                  <div key={tier}>
                    <p className="text-[11px] text-muted-foreground mb-1">{t('convert.tier', { tier })}</p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                      {tierKeys.map(([key, p]) => (
                        <button
                          key={key}
                          onClick={() => setPreset(key)}
                          disabled={running}
                          className={`p-2 text-left border rounded-md transition-colors ${
                            preset === key
                              ? 'border-primary bg-primary/10 text-foreground'
                              : 'border-border bg-card hover:bg-accent'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-medium">{p.label}</span>
                            <span className="text-[10px] font-mono tabular-nums text-muted-foreground">{p.avgBits}</span>
                          </div>
                          <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{p.desc}</p>
                        </button>
                      ))}
                    </div>
                  </div>
                )
              })}

              {/* Custom 3-tier mix */}
              <div>
                <p className="text-[11px] text-muted-foreground mb-1">{t('tools.converter.customMix')}</p>
                <button
                  onClick={() => setPreset('jang_custom')}
                  disabled={running}
                  className={`w-full p-2.5 text-left border rounded-md transition-colors ${
                    preset === 'jang_custom'
                      ? 'border-primary bg-primary/10'
                      : 'border-border bg-card hover:bg-accent'
                  }`}
                >
                  <p className="text-xs font-medium">{t('tools.converter.customChooseBits')}</p>
                  <p className="text-[11px] text-muted-foreground mt-0.5">{t('tools.converter.customHint')}</p>
                </button>
                {preset === 'jang_custom' && (
                  <div className="grid grid-cols-3 gap-2 mt-2">
                    <div>
                      <label className="text-[11px] text-muted-foreground">{t('tools.converter.criticalAttention')}</label>
                      <select value={customCritical} onChange={e => setCustomCritical(Number(e.target.value))} disabled={running} className="w-full px-2 py-1.5 bg-background border border-input rounded text-xs">
                        {[2, 3, 4, 5, 6, 8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-muted-foreground">{t('tools.converter.importantEmbeddings')}</label>
                      <select value={customImportant} onChange={e => setCustomImportant(Number(e.target.value))} disabled={running} className="w-full px-2 py-1.5 bg-background border border-input rounded text-xs">
                        {[2, 3, 4, 5, 6, 8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                      </select>
                    </div>
                    <div>
                      <label className="text-[11px] text-muted-foreground">{t('tools.converter.compressMlpFfn')}</label>
                      <select value={customCompress} onChange={e => setCustomCompress(Number(e.target.value))} disabled={running} className="w-full px-2 py-1.5 bg-background border border-input rounded text-xs">
                        {[2, 3, 4, 5, 6, 8].map(b => <option key={b} value={b}>{b}-bit</option>)}
                      </select>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {quantMode === 'jangh' && (
            <div className="space-y-2">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {Object.entries(JANGH_PRESETS).map(([key, p]) => (
                  <button
                    key={key}
                    onClick={() => setPreset(key)}
                    disabled={running}
                    className={`p-2.5 text-left border rounded-md transition-colors ${
                      preset === key ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-medium">{p.label}</span>
                      <span className="text-[10px] font-mono tabular-nums text-muted-foreground">{p.avgBits}</span>
                    </div>
                    <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{p.desc}</p>
                  </button>
                ))}
                <button
                  onClick={() => setPreset('jangh_custom')}
                  disabled={running}
                  className={`p-2.5 text-left border rounded-md transition-colors ${
                    preset === 'jangh_custom' ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
                  }`}
                >
                  <span className="text-xs font-medium block">{t('tools.converter.customTarget')}</span>
                  <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{t('tools.converter.customTargetDesc')}</p>
                </button>
              </div>
              {preset === 'jangh_custom' && (
                <div className="grid grid-cols-2 gap-3 p-3 border border-border rounded-lg">
                  <div className="space-y-1">
                    <label className="text-xs font-medium">{t('tools.converter.targetBpwLabel')}</label>
                    <input type="number" step="0.1" min="1.5" max="6.0" value={targetBpw} onChange={e => setTargetBpw(e.target.value)} placeholder="3.0" className="w-full px-3 py-1.5 bg-background border border-input rounded text-sm" disabled={running} />
                  </div>
                  <div className="space-y-1">
                    <label className="text-xs font-medium">{t('tools.converter.targetGibLabel')}</label>
                    <input type="number" step="0.5" min="1" value={targetGib} onChange={e => setTargetGib(e.target.value)} placeholder="" className="w-full px-3 py-1.5 bg-background border border-input rounded text-sm" disabled={running} />
                  </div>
                </div>
              )}
            </div>
          )}

          {quantMode === 'janght' && (
            <div className="space-y-2.5">
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {Object.entries(JANGHT_PRESETS).map(([key, p]) => (
                  <button
                    key={key}
                    onClick={() => setPreset(key)}
                    disabled={running}
                    className={`p-2.5 text-left border rounded-md transition-colors ${
                      preset === key ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-medium">{p.label}</span>
                      <span className="text-[10px] font-mono tabular-nums text-muted-foreground">{p.avgBits}</span>
                    </div>
                    <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{p.desc}</p>
                  </button>
                ))}
                <button
                  onClick={() => setPreset('janght_custom')}
                  disabled={running}
                  className={`p-2.5 text-left border rounded-md transition-colors ${
                    preset === 'janght_custom' ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
                  }`}
                >
                  <span className="text-xs font-medium block">{t('tools.converter.customTarget')}</span>
                  <p className="text-[10px] text-muted-foreground mt-0.5 leading-tight">{t('tools.converter.customTargetDesc')}</p>
                </button>
              </div>
              {preset === 'janght_custom' && (
                <div className="grid grid-cols-2 gap-3 p-3 border border-border rounded-lg">
                  <div className="space-y-1">
                    <label className="text-xs font-medium">{t('tools.converter.targetBpwLabel')}</label>
                    <input type="number" step="0.1" min="1.2" max="4.5" value={targetBpw} onChange={e => setTargetBpw(e.target.value)} placeholder="2.3" className="w-full px-3 py-1.5 bg-background border border-input rounded text-sm" disabled={running} />
                  </div>
                  <div className="space-y-1">
                    <label className="text-xs font-medium">{t('tools.converter.targetGibLabel')}</label>
                    <input type="number" step="0.5" min="1" value={targetGib} onChange={e => setTargetGib(e.target.value)} placeholder="" className="w-full px-3 py-1.5 bg-background border border-input rounded text-sm" disabled={running} />
                  </div>
                </div>
              )}
              <label className="flex items-center gap-2 text-xs">
                <input type="checkbox" checked={v2Fractional} onChange={e => setV2Fractional(e.target.checked)} disabled={running} className="rounded border-input" />
                <span className="text-muted-foreground">{t('tools.converter.v2Fractional')}</span>
              </label>
            </div>
          )}

          {quantMode === 'mlx' && (
            <div className="grid grid-cols-2 gap-2">
              {Object.entries(MLX_PRESETS).map(([key, p]) => (
                <button
                  key={key}
                  onClick={() => setPreset(key as Preset)}
                  disabled={running}
                  className={`p-3 text-left border rounded-lg transition-colors ${
                    preset === key ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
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
                  preset === 'custom' ? 'border-primary bg-primary/10' : 'border-border bg-card hover:bg-accent'
                }`}
              >
                <div className="flex items-center gap-1.5">
                  <Settings2 className="h-3.5 w-3.5" />
                  <p className="text-sm font-medium">{t('tools.converter.customFull')}</p>
                </div>
                <p className="text-xs text-muted-foreground mt-0.5">{t('tools.converter.fullControl')}</p>
              </button>
            </div>
          )}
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

        {/* Calibration & Optimization drawer (JANG / JANGH / JANGHT) */}
        {quantMode !== 'mlx' && (
          <div className="border border-border rounded-lg overflow-hidden bg-card">
            <button
              type="button"
              onClick={() => setShowAdvanced(prev => !prev)}
              className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-medium text-foreground hover:bg-accent/50 transition-colors"
            >
              <span>{t('tools.converter.calibrationAndOpt')}</span>
              {showAdvanced ? <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" /> : <ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />}
            </button>
            {showAdvanced && (
              <div className="p-4 border-t border-border space-y-3 bg-background">
                <label className="flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={macInt8} onChange={e => setMacInt8(e.target.checked)} disabled={running} className="rounded border-input" />
                  <span className="text-foreground">{t('tools.converter.macInt8Opt')}</span>
                </label>
                <label className="flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={pageAlign16k} onChange={e => setPageAlign16k(e.target.checked)} disabled={running} className="rounded border-input" />
                  <span className="text-muted-foreground">{t('tools.converter.pageAlign16k')}</span>
                </label>
                {quantMode === 'jang' && (
                  <>
                    <label className="flex items-center gap-2 text-xs">
                      <input type="checkbox" checked={hadamard} onChange={e => setHadamard(e.target.checked)} disabled={running} className="rounded border-input" />
                      <span className="text-muted-foreground">{t('tools.converter.hadamardRot')}</span>
                    </label>
                    <label className="flex items-center gap-2 text-xs">
                      <input type="checkbox" checked={smoothquant} onChange={e => setSmoothquant(e.target.checked)} disabled={running} className="rounded border-input" />
                      <span className="text-muted-foreground">{t('tools.converter.smoothquantFold')}</span>
                    </label>
                  </>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                  <div className="space-y-1">
                    <label className="text-[11px] text-muted-foreground">{t('tools.converter.calibrationModeLabel')}</label>
                    <div className="flex gap-1.5">
                      <select
                        value={calibrationMode}
                        onChange={e => setCalibrationMode(e.target.value as 'weights' | 'activations')}
                        disabled={running}
                        className="flex-1 px-2.5 py-1.5 bg-background border border-input rounded text-xs"
                      >
                        <option value="weights">{t('tools.converter.calibWeights')}</option>
                        <option value="activations">{t('tools.converter.calibActivations')}</option>
                      </select>
                      <button
                        type="button"
                        onClick={runCalibration}
                        disabled={running || !modelPath.trim()}
                        className="px-2.5 py-1.5 text-xs border border-border rounded hover:bg-accent text-foreground disabled:opacity-50 whitespace-nowrap"
                      >
                        {running && opKind === 'calibrate' ? t('tools.converter.calibratingNow') : t('tools.converter.runCalibration')}
                      </button>
                    </div>
                  </div>
                  {quantMode === 'jang' && (
                    <div className="space-y-1">
                      <label className="text-[11px] text-muted-foreground">{t('tools.converter.blockSizeLabel')}</label>
                      <select
                        value={jangBlockSize}
                        onChange={e => setJangBlockSize(Number(e.target.value))}
                        disabled={running}
                        className="w-full px-2.5 py-1.5 bg-background border border-input rounded text-xs"
                      >
                        <option value={0}>{t('tools.converter.autoOption')}</option>
                        <option value={32}>32</option>
                        <option value={64}>64</option>
                        <option value={128}>128</option>
                      </select>
                    </div>
                  )}
                </div>

                {quantMode === 'jang' && (
                  <div className="space-y-1">
                    <label className="text-[11px] text-muted-foreground">{t('tools.converter.imatrixFileLabel')}</label>
                    <div className="flex gap-1.5">
                      <input type="text" value={imatrixPath} onChange={e => setImatrixPath(e.target.value)} disabled={running} className="flex-1 px-2.5 py-1.5 bg-background border border-input rounded text-xs font-mono" />
                      <button type="button" onClick={() => handleBrowseFile(setImatrixPath)} disabled={running} className="px-2.5 py-1.5 border border-input rounded hover:bg-accent" title={t('tools.converter.browseFile')}>
                        <FolderOpen className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label className="text-[11px] text-muted-foreground">{t('tools.converter.smoothquantStatsLabel')}</label>
                    <div className="flex gap-1.5">
                      <input type="text" value={smoothquantStats} onChange={e => setSmoothquantStats(e.target.value)} disabled={running} className="flex-1 px-2.5 py-1.5 bg-background border border-input rounded text-xs font-mono" />
                      <button type="button" onClick={() => handleBrowseFile(setSmoothquantStats)} disabled={running} className="px-2.5 py-1.5 border border-input rounded hover:bg-accent" title={t('tools.converter.browseFile')}>
                        <FolderOpen className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1">
                    <label className="text-[11px] text-muted-foreground">{t('tools.converter.hessiansDirLabel')}</label>
                    <div className="flex gap-1.5">
                      <input type="text" value={hessiansDir} onChange={e => setHessiansDir(e.target.value)} disabled={running} className="flex-1 px-2.5 py-1.5 bg-background border border-input rounded text-xs font-mono" />
                      <button type="button" onClick={() => handleBrowseFile(setHessiansDir, true)} disabled={running} className="px-2.5 py-1.5 border border-input rounded hover:bg-accent" title={t('tools.converter.browseTitle')}>
                        <FolderOpen className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}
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
                      <select value={bits} onChange={e => setBits(Number(e.target.value))} disabled={running || bitsLocked} className="w-full px-3 py-2 bg-background border border-input rounded text-sm">
                        {[2, 3, 4, 6, 8].filter(b => modeSpec.allowedBits.includes(b)).map(b => (
                          <option key={b} value={b}>{b}-bit</option>
                        ))}
                      </select>
                    </div>
                    <div className="space-y-1">
                      <label className="text-xs font-medium">{t('tools.converter.groupSize')}</label>
                      <select value={groupSize} onChange={e => setGroupSize(Number(e.target.value))} disabled={running || groupLocked} className="w-full px-3 py-2 bg-background border border-input rounded text-sm">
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
                <select value={dtype} onChange={e => setDtype(e.target.value)} disabled={running} className="w-full px-3 py-2 bg-background border border-input rounded text-sm">
                  <option value="">{t('tools.converter.dtypeAuto')}</option>
                  <option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option>
                </select>
              </div>
            </div>
          </div>
        )}

        {/* Shared checkboxes */}
        <div className="space-y-2">
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={force} onChange={e => setForce(e.target.checked)} disabled={running} className="rounded border-input" />
            <span className="text-muted-foreground">{t('tools.converter.forceOverwrite')}</span>
          </label>
          <label className="flex items-center gap-2 text-xs">
            <input type="checkbox" checked={skipVerify} onChange={e => setSkipVerify(e.target.checked)} disabled={running} className="rounded border-input" />
            <span className="text-muted-foreground">{t('tools.converter.skipVerification')}</span>
          </label>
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
              placeholder={quantMode === 'mlx' ? t('convert.outputDirPlaceholderMlx') : t('convert.outputDirPlaceholderJang')}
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

        {/* Progress bar */}
        {running && progressStatus && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span className="truncate">{progressStatus.label}</span>
              {progressStatus.percent != null && <span className="font-mono tabular-nums">{progressStatus.percent}%</span>}
            </div>
            <div className="w-full h-1.5 bg-accent rounded-full overflow-hidden">
              {progressStatus.percent != null ? (
                <div className="h-full bg-primary rounded-full transition-all duration-300" style={{ width: `${progressStatus.percent}%` }} />
              ) : (
                <div className="h-full bg-primary rounded-full" style={{ width: '100%', opacity: 0.5 }} />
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
              {convertButtonLabel}
            </button>
          )}
        </div>

        {/* Completion status */}
        {success !== null && (
          <div className={`p-4 rounded-lg border flex items-center gap-3 ${
            success ? 'bg-card border-border' : 'bg-destructive/10 border-destructive/20'
          }`}>
            {success ? (
              <>
                <CheckCircle2 className="h-5 w-5 text-green-500 shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium">
                    {opKind === 'calibrate' ? t('tools.converter.calibrationComplete') : t('tools.converter.conversionComplete')}
                  </p>
                  {outputPath && opKind === 'convert' && (
                    <p className="text-xs font-mono text-muted-foreground mt-0.5 truncate">{outputPath}</p>
                  )}
                </div>
                {outputPath && opKind === 'convert' && onServe && (
                  <button
                    onClick={() => onServe(outputPath)}
                    className="px-3 py-1.5 text-xs bg-primary text-primary-foreground rounded hover:bg-primary/90 flex items-center gap-1.5 shrink-0"
                  >
                    <Play className="h-3 w-3" />
                    {t('tools.converter.serveModel')}
                  </button>
                )}
              </>
            ) : (
              <>
                <XCircle className="h-5 w-5 text-destructive shrink-0" />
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
