/**
 * Canonical catalog of built-in tools, categories, and Global Default Tools
 * configuration applied automatically to newly created chats (mlxstudio#152).
 */

export type BuiltinToolCategoryId =
  | 'file'
  | 'search'
  | 'shell'
  | 'webSearch'
  | 'fetchUrl'
  | 'git'
  | 'utilities'

export type BuiltinToolCategoryOverrideKey =
  | 'fileToolsEnabled'
  | 'searchToolsEnabled'
  | 'shellEnabled'
  | 'webSearchEnabled'
  | 'fetchUrlEnabled'
  | 'gitEnabled'
  | 'utilityToolsEnabled'

export interface BuiltinToolCategorySpec {
  id: BuiltinToolCategoryId
  overrideKey: BuiltinToolCategoryOverrideKey
  labelKey: string
  helpKey: string
  tools: readonly string[]
}

export const BUILTIN_TOOL_CATEGORIES: readonly BuiltinToolCategorySpec[] = [
  {
    id: 'file',
    overrideKey: 'fileToolsEnabled',
    labelKey: 'chat.settings.toolFileIO',
    helpKey: 'chat.settings.toolFileIOHelp',
    tools: [
      'read_file',
      'write_file',
      'edit_file',
      'patch_file',
      'batch_edit',
      'copy_file',
      'move_file',
      'delete_file',
      'create_directory',
      'list_directory',
      'insert_text',
      'replace_lines',
      'apply_regex',
      'read_image',
      'read_video',
    ],
  },
  {
    id: 'search',
    overrideKey: 'searchToolsEnabled',
    labelKey: 'chat.settings.toolSearch',
    helpKey: 'chat.settings.toolSearchHelp',
    tools: [
      'search_files',
      'find_files',
      'file_info',
      'get_diagnostics',
      'get_tree',
      'diff_files',
    ],
  },
  {
    id: 'shell',
    overrideKey: 'shellEnabled',
    labelKey: 'chat.settings.toolShell',
    helpKey: 'chat.settings.toolShellHelp',
    tools: [
      'run_command',
      'run_applescript',
      'spawn_process',
      'get_process_output',
    ],
  },
  {
    id: 'webSearch',
    overrideKey: 'webSearchEnabled',
    labelKey: 'chat.settings.toolWebSearch',
    helpKey: 'chat.settings.toolWebSearchHelp',
    tools: ['ddg_search', 'web_search'],
  },
  {
    id: 'fetchUrl',
    overrideKey: 'fetchUrlEnabled',
    labelKey: 'chat.settings.toolUrlFetch',
    helpKey: 'chat.settings.toolUrlFetchHelp',
    tools: ['fetch_url'],
  },
  {
    id: 'git',
    overrideKey: 'gitEnabled',
    labelKey: 'chat.settings.toolGit',
    helpKey: 'chat.settings.toolGitHelp',
    tools: ['git'],
  },
  {
    id: 'utilities',
    overrideKey: 'utilityToolsEnabled',
    labelKey: 'chat.settings.toolUtilities',
    helpKey: 'chat.settings.toolUtilitiesHelp',
    tools: [
      'count_tokens',
      'clipboard_read',
      'clipboard_write',
      'get_current_datetime',
    ],
  },
] as const

export const ALL_TOGGLEABLE_BUILTIN_TOOL_NAMES: ReadonlySet<string> = new Set(
  BUILTIN_TOOL_CATEGORIES.flatMap((c) => c.tools),
)

export const GLOBAL_DEFAULT_TOOLS_SETTING_KEY = 'global_default_tools_json'

export interface GlobalDefaultToolsConfig {
  /** When true, newly created chats automatically inherit these exact tool defaults. */
  enabled: boolean
  /** Whether built-in tools are enabled on newly created chats. */
  builtinToolsEnabled: boolean
  /** Optional default workspace directory for file/shell/git tools. */
  workingDirectory?: string
  maxToolIterations?: number
  toolResultMaxChars?: number
  hideToolStatus: boolean
  fileToolsEnabled: boolean
  searchToolsEnabled: boolean
  shellEnabled: boolean
  webSearchEnabled: boolean
  braveSearchEnabled: boolean
  fetchUrlEnabled: boolean
  gitEnabled: boolean
  utilityToolsEnabled: boolean
  /** Individual built-in tool names disabled even if their parent category is enabled. */
  disabledTools: string[]
}

export const DEFAULT_GLOBAL_TOOLS_CONFIG: GlobalDefaultToolsConfig = {
  enabled: false,
  builtinToolsEnabled: false,
  workingDirectory: undefined,
  maxToolIterations: undefined,
  toolResultMaxChars: undefined,
  hideToolStatus: false,
  fileToolsEnabled: true,
  searchToolsEnabled: true,
  shellEnabled: true,
  webSearchEnabled: true,
  braveSearchEnabled: false,
  fetchUrlEnabled: true,
  gitEnabled: true,
  utilityToolsEnabled: true,
  disabledTools: [],
}

export function normalizeDisabledTools(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  const seen = new Set<string>()
  const out: string[] = []
  for (const item of value) {
    if (typeof item !== 'string') continue
    const trimmed = item.trim()
    if (!trimmed || seen.has(trimmed)) continue
    if (!ALL_TOGGLEABLE_BUILTIN_TOOL_NAMES.has(trimmed)) continue
    seen.add(trimmed)
    out.push(trimmed)
  }
  return out
}

export function sanitizeGlobalDefaultToolsConfig(raw: unknown): GlobalDefaultToolsConfig {
  const src =
    raw && typeof raw === 'object' && !Array.isArray(raw)
      ? (raw as Record<string, unknown>)
      : {}

  const clampNum = (v: unknown, lo: number, hi: number): number | undefined => {
    if (typeof v !== 'number' || !Number.isFinite(v)) return undefined
    return Math.max(lo, Math.min(hi, Math.floor(v)))
  }

  const workingDirectory =
    typeof src.workingDirectory === 'string' && src.workingDirectory.trim()
      ? src.workingDirectory.trim()
      : undefined

  return {
    enabled: src.enabled === true,
    builtinToolsEnabled: src.builtinToolsEnabled === true,
    workingDirectory,
    maxToolIterations: clampNum(src.maxToolIterations, 1, 100),
    toolResultMaxChars: clampNum(src.toolResultMaxChars, 100, 500000),
    hideToolStatus: src.hideToolStatus === true,
    fileToolsEnabled: src.fileToolsEnabled !== false,
    searchToolsEnabled: src.searchToolsEnabled !== false,
    shellEnabled: src.shellEnabled !== false,
    webSearchEnabled: src.webSearchEnabled !== false,
    braveSearchEnabled: src.braveSearchEnabled === true,
    fetchUrlEnabled: src.fetchUrlEnabled !== false,
    gitEnabled: src.gitEnabled !== false,
    utilityToolsEnabled: src.utilityToolsEnabled !== false,
    disabledTools: normalizeDisabledTools(src.disabledTools),
  }
}

export function parseGlobalDefaultToolsConfig(rawJson: string | null | undefined): GlobalDefaultToolsConfig {
  if (!rawJson) return { ...DEFAULT_GLOBAL_TOOLS_CONFIG, disabledTools: [] }
  try {
    return sanitizeGlobalDefaultToolsConfig(JSON.parse(rawJson))
  } catch {
    return { ...DEFAULT_GLOBAL_TOOLS_CONFIG, disabledTools: [] }
  }
}
