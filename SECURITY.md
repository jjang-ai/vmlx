# Security Policy

## Supported Versions

Security fixes are released on the latest `1.6.x` release line of **vMLX** / **MLX Studio**.

| Version | Supported |
| ------- | --------- |
| `>= 1.6.89` | Yes |
| `< 1.6.89` | Upgrade recommended |

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately rather than opening a public GitHub issue with exploit details:

- GitHub Private Vulnerability Reporting: <https://github.com/jjang-ai/vmlx/security/advisories/new>
- Maintainer contact via project website: <https://vmlx.net> / <https://mlx.studio>

Please include:
1. Affected version, platform, and configuration.
2. Reproduction steps or minimal proof-of-concept.
3. Expected security boundary vs. observed behavior.

We investigate reports promptly, validate fixes across every owning defense-in-depth layer, and credit reporters in `SECURITY.md` and release notes (using your preferred name/handle or anonymously upon request).

## Security Acknowledgments

- **2026 — Download-Tab Untrusted README Navigation & IPC Bridge Exposure (Fixed in `1.6.89`)**:
  Thank you to the independent security researcher who responsibly reported that untrusted Hugging Face `README.md` HTML rendered in the Download tab (`<meta http-equiv="refresh">`, `<iframe>`, `<form>`, or unquoted event handlers) could trigger top-level renderer navigation to an external origin while retaining the preload `window.api` IPC bridge (`settings.get('hf_api_key')`, session/chat IPC).
  - **Defense-in-depth remediation**:
    1. Escaped all untrusted raw HTML prior to markdown rendering and enforced `DOMPurify` tag/attribute/URI allowlists (`sanitizeReadmeHtml.ts`) plus intercepted external README link clicks.
    2. Hardened renderer CSP (`base-uri 'none'; form-action 'none'; frame-ancestors 'none'; frame-src 'none'; object-src 'none'`).
    3. Locked all `WebContents` (`mainWindow`, `downloadWindow`, and `web-contents-created`) via `will-navigate`, `will-redirect`, `will-frame-navigate`, and `will-attach-webview`.
    4. Gated `preload` `contextBridge.exposeInMainWorld` strictly to the trusted `file://` renderer (or active dev-server origin).
    5. Installed a main-process IPC sender-origin guard (`assertTrustedIpcSender`), made secret settings (`hf_api_key`, `braveApiKey`, `*apiKey*/*secret*/*token*`) strictly write-only/presence-only (`settings:get` returns `null`), and redacted `remoteApiKey` from IPC session payloads.
