import { resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

export interface TrustedRendererOriginOptions {
  /** Absolute path to the packaged/built renderer root directory (`.../out/renderer`). */
  rendererRootDir: string
  /** Active Vite dev server URL when running in development mode (`ELECTRON_RENDERER_URL`). */
  devRendererUrl?: string | null
}

const guardedIpcTargets = new WeakSet<object>()
const lockedWebContentsSet = new WeakSet<object>()

/**
 * Returns true only for HTTP(S) URLs suitable for opening in the OS browser
 * via `shell.openExternal` from an explicit `window.open` / `target="_blank"`.
 */
export function isSafeExternalHttpUrl(rawUrl: string): boolean {
  if (typeof rawUrl !== 'string' || !rawUrl.trim()) return false
  try {
    const parsed = new URL(rawUrl)
    return parsed.protocol === 'https:' || parsed.protocol === 'http:'
  } catch {
    return false
  }
}

/**
 * Validates HuggingFace `<namespace>/<repo>` identifiers before building
 * upstream URLs so path-traversal or query/fragment injection is rejected.
 */
export function isSafeHfRepoId(repoId: string): boolean {
  if (typeof repoId !== 'string') return false
  if (repoId.includes('..') || repoId.length > 256) return false
  return /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/.test(repoId)
}

/**
 * Identifies secret setting keys (`hf_api_key`, `braveApiKey`, etc.) that must
 * never be returned in plaintext to the renderer via `settings:get`.
 * The renderer checks secret presence exclusively via `settings:has`.
 */
export function isSecretSettingKey(key: string): boolean {
  if (typeof key !== 'string' || !key.trim()) return true
  return /(api_?key|secret|token|password)/i.test(key)
}

/**
 * Strips `remoteApiKey` from session records before returning them over IPC.
 */
export function redactSessionSecrets<T extends { remoteApiKey?: string } | null | undefined>(
  session: T
): T {
  if (!session || typeof session !== 'object') return session
  if (!('remoteApiKey' in session) || session.remoteApiKey === undefined) return session
  return { ...session, remoteApiKey: undefined }
}

/**
 * Checks whether a frame/navigation URL belongs to the trusted vMLX renderer.
 * Only `file://` documents inside `rendererRootDir` (production/packaged) or
 * the exact `devRendererUrl` origin (local Vite dev server) are trusted.
 */
export function isTrustedRendererUrl(
  rawUrl: string,
  options: TrustedRendererOriginOptions
): boolean {
  if (typeof rawUrl !== 'string' || !rawUrl.trim()) return false
  try {
    const parsed = new URL(rawUrl)
    if (parsed.protocol === 'file:') {
      const targetPath = resolve(fileURLToPath(parsed))
      const rootDir = resolve(options.rendererRootDir)
      if (process.platform === 'win32' || process.platform === 'darwin') {
        const targetLower = targetPath.toLowerCase()
        const rootLower = rootDir.toLowerCase()
        return targetLower === rootLower || targetLower.startsWith(rootLower + sep)
      }
      return targetPath === rootDir || targetPath.startsWith(rootDir + sep)
    }

    if (options.devRendererUrl) {
      const allowedDev = new URL(options.devRendererUrl)
      if (
        (allowedDev.protocol === 'http:' || allowedDev.protocol === 'https:') &&
        parsed.origin === allowedDev.origin
      ) {
        return true
      }
    }

    return false
  } catch {
    return false
  }
}

export interface IpcSenderEventLike {
  senderFrame?: { url?: string } | null
  sender?: {
    getURL?: () => string
    mainFrame?: unknown
  } | null
}

/**
 * Verifies that an incoming `ipcMain.handle` or `ipcMain.on` call originated
 * from the top-level frame of a trusted vMLX renderer document.
 */
export function assertTrustedIpcSender(
  event: IpcSenderEventLike | null | undefined,
  options: TrustedRendererOriginOptions
): void {
  const senderFrame = event?.senderFrame ?? null
  const sender = event?.sender ?? null

  if (sender?.mainFrame && senderFrame && senderFrame !== sender.mainFrame) {
    throw new Error('[SECURITY] Blocked IPC from non-main frame')
  }

  const candidateUrl =
    (typeof senderFrame?.url === 'string' && senderFrame.url) ||
    (typeof sender?.getURL === 'function' ? sender.getURL() : '')

  if (!isTrustedRendererUrl(candidateUrl, options)) {
    throw new Error(
      `[SECURITY] Blocked IPC from untrusted sender origin: ${candidateUrl || '<empty>'}`
    )
  }
}

export interface GuardableIpcMain {
  handle: (channel: string, listener: (event: any, ...args: any[]) => any) => void
  on: (channel: string, listener: (event: any, ...args: any[]) => void) => any
}

/**
 * Installs an idempotent sender-origin guard around `ipcMain.handle` and
 * `ipcMain.on` so every IPC channel registered afterward rejects untrusted
 * frames before invoking the handler body.
 */
export function installTrustedIpcGuard(
  ipcMainTarget: GuardableIpcMain,
  getOptions: () => TrustedRendererOriginOptions
): void {
  if (guardedIpcTargets.has(ipcMainTarget)) return
  guardedIpcTargets.add(ipcMainTarget)

  const rawHandle = ipcMainTarget.handle.bind(ipcMainTarget)
  const rawOn = ipcMainTarget.on.bind(ipcMainTarget)

  ipcMainTarget.handle = (channel: string, listener: (event: any, ...args: any[]) => any) => {
    rawHandle(channel, (event: any, ...args: any[]) => {
      assertTrustedIpcSender(event, getOptions())
      return listener(event, ...args)
    })
  }

  ipcMainTarget.on = (channel: string, listener: (event: any, ...args: any[]) => void) => {
    return rawOn(channel, (event: any, ...args: any[]) => {
      try {
        assertTrustedIpcSender(event, getOptions())
      } catch (err) {
        console.warn((err as Error).message)
        return
      }
      listener(event, ...args)
    })
  }
}

export interface LockableWebContents {
  setWindowOpenHandler?: (
    handler: (details: any) => { action: 'deny' | 'allow' }
  ) => void
  on: (
    event: any,
    listener: (...args: any[]) => void
  ) => unknown
}

/**
 * Locks a `WebContents` instance so it can never navigate away from the
 * trusted vMLX renderer (`will-navigate`, `will-redirect`,
 * `will-frame-navigate`, `will-attach-webview`), while routing explicit
 * `window.open` / `target="_blank"` HTTP(S) links to `openExternal`.
 */
export function lockWebContentsNavigation(
  contents: LockableWebContents,
  getOptions: () => TrustedRendererOriginOptions,
  openExternal?: (url: string) => void
): void {
  if (!contents || lockedWebContentsSet.has(contents)) return
  lockedWebContentsSet.add(contents)

  if (typeof contents.setWindowOpenHandler === 'function') {
    contents.setWindowOpenHandler(({ url }) => {
      if (isSafeExternalHttpUrl(url)) {
        openExternal?.(url)
      }
      return { action: 'deny' }
    })
  }

  contents.on('will-navigate', (event: { preventDefault: () => void }, navigationUrl: string) => {
    if (!isTrustedRendererUrl(navigationUrl, getOptions())) {
      event.preventDefault()
    }
  })

  contents.on('will-redirect', (event: { preventDefault: () => void }, redirectUrl: string) => {
    if (!isTrustedRendererUrl(redirectUrl, getOptions())) {
      event.preventDefault()
    }
  })

  contents.on(
    'will-frame-navigate',
    (event: { url?: string; isMainFrame?: boolean; preventDefault: () => void }) => {
      if (!event.url || !isTrustedRendererUrl(event.url, getOptions())) {
        event.preventDefault()
      }
    }
  )

  contents.on('will-attach-webview', (event: { preventDefault: () => void }) => {
    event.preventDefault()
  })
}
