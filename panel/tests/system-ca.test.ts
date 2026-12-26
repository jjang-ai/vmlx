import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { createServer, type Server } from 'node:https'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import tls from 'node:tls'
import { WEB_SEARCH_PRESET_TEMPLATES } from '../src/shared/webSearchProviders'
import { trustSystemCertificateAuthorities } from '../src/main/system-ca'

describe('system certificate authorities', () => {
  it('is loaded from the main process entrypoint', () => {
    const main = readFileSync(join(__dirname, '../src/main/index.ts'), 'utf8')
    expect(main).toContain("import './system-ca'")
  })

  it.skipIf(typeof (tls as { setDefaultCACertificates?: unknown }).setDefaultCACertificates !== 'function')(
    'adds OS roots to the default TLS store',
    () => {
      trustSystemCertificateAuthorities()
      const readCerts = (tls as typeof tls & {
        getCACertificates(type: 'default' | 'system'): string[]
      }).getCACertificates
      const defaults = new Set(readCerts('default'))
      const system = readCerts('system')
      expect(system.length).toBeGreaterThan(0)
      for (const cert of system) {
        expect(defaults.has(cert)).toBe(true)
      }
    },
  )
})

describe('search provider TLS errors', () => {
  let server: Server
  let endpoint = ''
  let certDir = ''

  beforeAll(async () => {
    certDir = mkdtempSync(join(tmpdir(), 'vmlx-search-tls-'))
    const keyPath = join(certDir, 'key.pem')
    const certPath = join(certDir, 'cert.pem')
    execFileSync('openssl', [
      'req', '-x509', '-newkey', 'rsa:2048', '-nodes',
      '-keyout', keyPath, '-out', certPath, '-days', '1',
      '-subj', '/CN=127.0.0.1',
    ])

    server = createServer(
      {
        key: readFileSync(keyPath),
        cert: readFileSync(certPath),
      },
      (_req, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ results: [] }))
      },
    )

    await new Promise<void>((resolve) => {
      server.listen(0, '127.0.0.1', () => {
        const addr = server.address() as { port: number }
        endpoint = `https://127.0.0.1:${addr.port}/search`
        resolve()
      })
    })
  })

  afterAll(async () => {
    await new Promise<void>((resolve) => server.close(() => resolve()))
    rmSync(certDir, { recursive: true, force: true })
  })

  it('reports the certificate cause instead of a bare fetch failure', async () => {
    const { runHttpSearchProvider } = await import('../src/main/tools/webSearchHttp')
    const out = await runHttpSearchProvider(
      {
        id: 'searx-tls',
        ...WEB_SEARCH_PRESET_TEMPLATES.searxng,
        endpoint,
      },
      'mlx',
      3,
      null,
    )

    expect(out.ok).toBe(false)
    expect(out.error).toMatch(/fetch failed/i)
    expect(out.error).toMatch(/certificate|self.signed|unable to verify/i)
  })
})
