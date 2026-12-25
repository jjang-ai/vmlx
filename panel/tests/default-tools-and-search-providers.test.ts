import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { createServer, type Server, type IncomingMessage, type ServerResponse } from 'node:http'
import {
  BUILTIN_TOOL_CATEGORIES,
  DEFAULT_GLOBAL_TOOLS_CONFIG,
  normalizeDisabledTools,
  parseGlobalDefaultToolsConfig,
  sanitizeGlobalDefaultToolsConfig,
} from '../src/shared/toolDefaults'
import {
  WEB_SEARCH_PRESET_TEMPLATES,
  extractJsonField,
  extractJsonResultsArray,
  isValidSearchEndpointUrl,
  providerApiKeySettingKey,
  renderSearchBodyTemplate,
  sanitizeWebSearchProvider,
} from '../src/shared/webSearchProviders'
import { isSecretSettingKey } from '../src/main/ipc-security'
import {
  buildNewChatInheritedOverrides,
  sanitizeChatOverrides,
} from '../src/main/chat-override-policy'
import { buildChatSettingsResetOverrides } from '../src/shared/chatSettingsResetPolicy'

// ─── Part A: Global Default Tools & Per-Tool Granularity ────────────────────

describe('global default tools configuration (mlxstudio#152)', () => {
  it('sanitizes defaults, clamps limits, and strips unknown tool names', () => {
    const clean = sanitizeGlobalDefaultToolsConfig({
      enabled: true,
      builtinToolsEnabled: true,
      workingDirectory: '  /tmp/workspace  ',
      maxToolIterations: 500,
      toolResultMaxChars: 50,
      fileToolsEnabled: true,
      shellEnabled: false,
      disabledTools: ['delete_file', 'run_command', 'delete_file', 'not_a_real_tool', ''],
    })

    expect(clean.enabled).toBe(true)
    expect(clean.builtinToolsEnabled).toBe(true)
    expect(clean.workingDirectory).toBe('/tmp/workspace')
    expect(clean.maxToolIterations).toBe(100)
    expect(clean.toolResultMaxChars).toBe(100)
    expect(clean.shellEnabled).toBe(false)
    expect(clean.disabledTools).toEqual(['delete_file', 'run_command'])
  })

  it('falls back cleanly on invalid or absent JSON', () => {
    expect(parseGlobalDefaultToolsConfig(null)).toEqual(DEFAULT_GLOBAL_TOOLS_CONFIG)
    expect(parseGlobalDefaultToolsConfig('{bad json')).toEqual(DEFAULT_GLOBAL_TOOLS_CONFIG)
  })

  it('covers all 7 tool categories with non-empty tool lists', () => {
    expect(BUILTIN_TOOL_CATEGORIES.length).toBe(7)
    for (const cat of BUILTIN_TOOL_CATEGORIES) {
      expect(cat.tools.length).toBeGreaterThan(0)
    }
    expect(normalizeDisabledTools(['read_file', 'git', 'bogus'])).toEqual(['read_file', 'git'])
  })

  it('propagates disabledTools into new chats and preserves them across settings reset', () => {
    const inherited = buildNewChatInheritedOverrides(
      { chatId: 'chat-new' },
      {
        builtinToolsEnabled: true,
        shellEnabled: false,
        webSearchEnabled: true,
        disabledTools: ['delete_file', 'clipboard_write'],
      },
    )
    expect(inherited.builtinToolsEnabled).toBe(true)
    expect(inherited.shellEnabled).toBe(false)
    expect(inherited.disabledTools).toEqual(['delete_file', 'clipboard_write'])

    const sanitized = sanitizeChatOverrides({
      chatId: 'chat-new',
      builtinToolsEnabled: true,
      disabledTools: ['delete_file', 'fake_tool', 'delete_file'],
    })
    expect(sanitized.disabledTools).toEqual(['delete_file'])

    const reset = buildChatSettingsResetOverrides({
      temperature: 0.9,
      builtinToolsEnabled: true,
      disabledTools: ['delete_file'],
    })
    expect(reset.temperature).toBeUndefined()
    expect(reset.builtinToolsEnabled).toBe(true)
    expect(reset.disabledTools).toEqual(['delete_file'])
  })
})

// ─── Part B: Extensible Web Search Providers & Live HTTP Execution ──────────

describe('web search providers schema, security, and presets (mlxstudio#152)', () => {
  it('validates endpoint URLs safely including local SearXNG while blocking non-HTTP schemes', () => {
    expect(isValidSearchEndpointUrl('https://api.tavily.com/search')).toBe(true)
    expect(isValidSearchEndpointUrl('http://localhost:8080/search')).toBe(true)
    expect(isValidSearchEndpointUrl('http://127.0.0.1:8888/search?q={{query}}&n={{count}}')).toBe(true)
    expect(isValidSearchEndpointUrl('file:///etc/passwd')).toBe(false)
    expect(isValidSearchEndpointUrl('javascript:alert(1)')).toBe(false)
    expect(isValidSearchEndpointUrl('')).toBe(false)
  })

  it('stores every custom provider API key under a secret setting key blocked from settings:get', () => {
    expect(isSecretSettingKey(providerApiKeySettingKey('brave'))).toBe(true)
    expect(providerApiKeySettingKey('brave')).toBe('braveApiKey')
    expect(isSecretSettingKey(providerApiKeySettingKey('tavily-abc'))).toBe(true)
    expect(isSecretSettingKey(providerApiKeySettingKey('acedata_google-1'))).toBe(true)
    expect(isSecretSettingKey(providerApiKeySettingKey('custom-my-api'))).toBe(true)
  })

  it('ships presets for Brave, Tavily, Exa, SearXNG, Ace Data Cloud Google SERP, and Custom API', () => {
    expect(Object.keys(WEB_SEARCH_PRESET_TEMPLATES).sort()).toEqual([
      'acedata_google',
      'brave',
      'custom',
      'exa',
      'searxng',
      'tavily',
    ])
    expect(WEB_SEARCH_PRESET_TEMPLATES.acedata_google.endpoint).toBe(
      'https://api.acedata.cloud/serp/google',
    )
    expect(WEB_SEARCH_PRESET_TEMPLATES.searxng.authType).toBe('none')
    expect(WEB_SEARCH_PRESET_TEMPLATES.tavily.method).toBe('POST')
  })

  it('renders JSON body templates safely with proper escaping and numeric count', () => {
    const body = renderSearchBodyTemplate(WEB_SEARCH_PRESET_TEMPLATES.tavily.bodyTemplate!, {
      query: 'hello "mlx" \\ world',
      count: 7,
    })
    const parsed = JSON.parse(body)
    expect(parsed.query).toBe('hello "mlx" \\ world')
    expect(parsed.max_results).toBe(7)
  })

  it('extracts nested results and fallback fields via dot-path notation', () => {
    const payload = {
      data: {
        items: [
          { meta: { title: 'Doc 1' }, link: 'https://example.com/1', text: 'First snippet' },
        ],
      },
    }
    const arr = extractJsonResultsArray(payload, 'organic,data.items')
    expect(arr).toHaveLength(1)
    expect(extractJsonField(arr[0], 'title,meta.title')).toBe('Doc 1')
    expect(extractJsonField(arr[0], 'url,link')).toBe('https://example.com/1')
    expect(extractJsonField(arr[0], 'snippet,text')).toBe('First snippet')
  })

  it('sanitizes custom provider records cleanly', () => {
    const clean = sanitizeWebSearchProvider({
      id: 'my-searx',
      name: '  Local SearXNG  ',
      preset: 'searxng',
      endpoint: 'http://127.0.0.1:8080/search',
      method: 'GET',
      authType: 'none',
      extraParams: { format: 'json', engines: 'duckduckgo' },
      resultsPath: 'results',
      titleField: 'title',
      urlField: 'url',
      snippetField: 'content',
    })
    expect(clean?.name).toBe('Local SearXNG')
    expect(clean?.extraParams).toEqual({ format: 'json', engines: 'duckduckgo' })
  })
})

describe('custom web search provider HTTP execution against real mock endpoints', () => {
  let server: Server
  let baseUrl = ''
  let lastRequest: {
    method: string
    url: string
    headers: Record<string, string | string[] | undefined>
    body: string
  } | null = null

  beforeAll(async () => {
    server = createServer((req: IncomingMessage, res: ServerResponse) => {
      let body = ''
      req.on('data', (chunk) => {
        body += chunk.toString()
      })
      req.on('end', () => {
        lastRequest = {
          method: req.method || 'GET',
          url: req.url || '/',
          headers: req.headers,
          body,
        }

        if (req.url?.startsWith('/searxng')) {
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(
            JSON.stringify({
              results: [
                {
                  title: 'SearXNG Result 1',
                  url: 'https://mlx.studio/docs',
                  content: 'Self-hosted SearXNG result snippet.',
                },
              ],
            }),
          )
          return
        }

        if (req.url?.startsWith('/acedata')) {
          if (req.headers.authorization !== 'Bearer ace-secret-token-999') {
            res.writeHead(401, { 'Content-Type': 'text/plain' })
            res.end('Unauthorized token ace-secret-token-999')
            return
          }
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(
            JSON.stringify({
              organic: [
                {
                  title: 'Ace Data Google Result',
                  link: 'https://github.com/jjang-ai/mlxstudio',
                  snippet: 'Google SERP via Ace Data Cloud.',
                },
              ],
            }),
          )
          return
        }

        if (req.url?.startsWith('/tavily')) {
          res.writeHead(200, { 'Content-Type': 'application/json' })
          res.end(
            JSON.stringify({
              results: [
                {
                  title: 'Tavily Result',
                  url: 'https://tavily.com/demo',
                  content: 'Tavily search answer content.',
                },
              ],
            }),
          )
          return
        }

        res.writeHead(404)
        res.end('Not found')
      })
    })

    await new Promise<void>((resolve) => {
      server.listen(0, '127.0.0.1', () => {
        const addr = server.address() as { port: number }
        baseUrl = `http://127.0.0.1:${addr.port}`
        resolve()
      })
    })
  })

  afterAll(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()))
  })

  it('executes SearXNG GET + Ace Data Cloud POST + Tavily POST and redacts leaked keys on error', async () => {
    const { runHttpSearchProvider } = await import('../src/main/tools/webSearchHttp')

    // 1. Self-hosted SearXNG (GET, no auth, format=json)
    const searxOut = await runHttpSearchProvider(
      {
        id: 'searx-local',
        ...WEB_SEARCH_PRESET_TEMPLATES.searxng,
        endpoint: `${baseUrl}/searxng`,
      },
      'apple silicon mlx',
      3,
      null,
    )
    expect(searxOut.ok).toBe(true)
    expect(searxOut.hits).toHaveLength(1)
    expect(searxOut.hits[0].title).toBe('SearXNG Result 1')
    expect(lastRequest?.method).toBe('GET')
    expect(lastRequest?.url).toContain('q=apple+silicon+mlx')
    expect(lastRequest?.url).toContain('format=json')

    // 2. Ace Data Cloud Google SERP (POST, Bearer auth, organic[].link)
    const aceOut = await runHttpSearchProvider(
      {
        id: 'ace-1',
        ...WEB_SEARCH_PRESET_TEMPLATES.acedata_google,
        endpoint: `${baseUrl}/acedata`,
      },
      'mlxstudio',
      5,
      'ace-secret-token-999',
    )
    expect(aceOut.ok).toBe(true)
    expect(aceOut.hits[0].title).toBe('Ace Data Google Result')
    expect(aceOut.hits[0].url).toBe('https://github.com/jjang-ai/mlxstudio')
    expect(JSON.parse(lastRequest!.body)).toEqual({ query: 'mlxstudio', number: 5 })

    // 3. Key redaction on error response (never echo API keys in tool output)
    const badAceOut = await runHttpSearchProvider(
      {
        id: 'ace-1',
        ...WEB_SEARCH_PRESET_TEMPLATES.acedata_google,
        endpoint: `${baseUrl}/acedata`,
      },
      'mlxstudio',
      5,
      'wrong-key-12345',
    )
    expect(badAceOut.ok).toBe(false)
    expect(badAceOut.error).not.toContain('wrong-key-12345')

    // 4. Tavily POST
    const tavilyOut = await runHttpSearchProvider(
      {
        id: 'tavily-1',
        ...WEB_SEARCH_PRESET_TEMPLATES.tavily,
        endpoint: `${baseUrl}/tavily`,
      },
      'qwen4',
      4,
      'tvly-demo-key',
    )
    expect(tavilyOut.ok).toBe(true)
    expect(tavilyOut.hits[0].title).toBe('Tavily Result')
    expect(lastRequest?.headers.authorization).toBe('Bearer tvly-demo-key')
  })
})

describe('server API isolation & older-chat immutability invariants', () => {
  it('keeps Server API gateway completely isolated from in-app chat default tools', async () => {
    const fs = await import('node:fs')
    const path = await import('node:path')
    const gatewaySrc = fs.readFileSync(
      path.resolve(__dirname, '../src/main/api-gateway.ts'),
      'utf-8',
    )
    for (const forbidden of [
      'getGlobalDefaultToolsConfig',
      'GLOBAL_DEFAULT_TOOLS_SETTING_KEY',
      'disabled_tools_json',
      'getChatOverrides',
      'defaultTools',
      'builtinToolsEnabled',
    ]) {
      expect(gatewaySrc).not.toContain(forbidden)
    }
  })

  it('guarantees saving global default tools only writes settings and never mutates existing/older chats', async () => {
    const fs = await import('node:fs')
    const path = await import('node:path')
    const webSearchSrc = fs.readFileSync(
      path.resolve(__dirname, '../src/main/tools/webSearch.ts'),
      'utf-8',
    )
    // Extract setGlobalDefaultToolsConfig body
    const m = webSearchSrc.match(/export function setGlobalDefaultToolsConfig[\s\S]*?\n\}/)
    expect(m).toBeTruthy()
    const body = m![0]
    expect(body).toContain('db.setSetting(GLOBAL_DEFAULT_TOOLS_SETTING_KEY')
    // Must NEVER touch chat_overrides or update existing chats
    expect(body).not.toContain('setChatOverrides')
    expect(body).not.toContain('chat_overrides')
    expect(body).not.toContain('updateChat')

    // Verify globalDefaultTools is only read at new-chat creation time in ipc/chat.ts
    const chatIpcSrc = fs.readFileSync(
      path.resolve(__dirname, '../src/main/ipc/chat.ts'),
      'utf-8',
    )
    const calls = [...chatIpcSrc.matchAll(/getGlobalDefaultToolsConfig\s*\(/g)]
    expect(calls).toHaveLength(1)
  })

  it('canonicalizes harmony reasoning parser alias alongside all registered engine parsers', async () => {
    const { canonicalizeReasoningParserForCli } = await import('../src/shared/reasoningParserAliases')
    expect(canonicalizeReasoningParserForCli('harmony')).toBe('openai_gptoss')
    expect(canonicalizeReasoningParserForCli('qwen3')).toBe('qwen3')
    expect(canonicalizeReasoningParserForCli('muse_glimmer')).toBe('muse_glimmer')
    expect(canonicalizeReasoningParserForCli('hy4')).toBe('hy4')
    expect(canonicalizeReasoningParserForCli('ernie')).toBe('ernie')
    expect(canonicalizeReasoningParserForCli('minimax_m3')).toBe('minimax_m3')
    expect(canonicalizeReasoningParserForCli('inkling')).toBe('inkling')
    expect(canonicalizeReasoningParserForCli('ergo')).toBe('ergo')
  })
})
