import { useState, useEffect, useRef, useMemo, useCallback } from 'react'
import { ChevronRight, Maximize2, Minimize2 } from 'lucide-react'
import {
  prepareStreamingPlainTextMath,
  renderChatMarkdownHtml,
} from './mathMarkdown'
import { useTranslation } from '../../i18n'
import { sanitizeChatHtml } from './sanitizeChatHtml'

interface ReasoningBoxProps {
  content: string
  isStreaming: boolean
  isDone: boolean
}


export function ReasoningBox({ content, isStreaming, isDone }: ReasoningBoxProps) {
  const { t } = useTranslation()
  const [isCollapsed, setIsCollapsed] = useState(false)
  const [isMaximized, setIsMaximized] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const userScrolledUp = useRef(false)
  const userToggledRef = useRef(false)

  // Auto-expand when streaming starts (reset user toggle tracking for new stream)
  useEffect(() => {
    if (isStreaming && !isDone) {
      userToggledRef.current = false
      setIsCollapsed(false)
    }
  }, [isStreaming, isDone])

  // Auto-collapse when reasoning ends — skip if user manually toggled or maximized
  useEffect(() => {
    if (isDone && !isStreaming && !isMaximized && !userToggledRef.current) {
      const timer = setTimeout(() => setIsCollapsed(true), 1000)
      return () => clearTimeout(timer)
    }
    return undefined
  }, [isDone, isStreaming, isMaximized])

  // Auto-scroll to bottom when new content arrives (unless user scrolled up)
  useEffect(() => {
    if (!userScrolledUp.current && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }, [content])

  // Reset scroll tracking when streaming starts
  useEffect(() => {
    if (isStreaming && !isDone) {
      userScrolledUp.current = false
    }
  }, [isStreaming, isDone])

  const handleScroll = () => {
    if (!scrollRef.current) return
    const { scrollTop, scrollHeight, clientHeight } = scrollRef.current
    const atBottom = scrollHeight - scrollTop - clientHeight < 30
    userScrolledUp.current = !atBottom
  }

  // Render markdown through the shared chat pipeline (renderChatMarkdownHtml
  // carries the unified marked options — the rail previously parsed with
  // default options and silently collapsed single newlines the bubble kept).
  // During active streaming, the typewriter updates content every rAF frame —
  // parsing markdown 60fps would cause heavy CPU load on long chains
  // (DeepSeek R1 at 30K+ chars). Instead, render plain text during streaming
  // and only parse markdown when done.
  const renderedHtml = useMemo(() => {
    if (!content) return ''
    if (isStreaming && !isDone) return ''  // plain text path during streaming
    return sanitizeChatHtml(renderChatMarkdownHtml(content))
  }, [content, isStreaming, isDone])

  // Handle copy button clicks inside code blocks (same as MessageBubble)
  const handleProseClick = useCallback((e: React.MouseEvent) => {
    const btn = (e.target as HTMLElement).closest('.code-copy-btn') as HTMLElement | null
    if (!btn) return
    const code = btn.closest('pre')?.querySelector('code')
    if (code) {
      navigator.clipboard.writeText(code.textContent || '')
      btn.textContent = t('chat.reasoning.copied')
      setTimeout(() => { btn.textContent = t('chat.reasoning.copy') }, 1500)
    }
  }, [t])

  if (!content) return null

  const label = isStreaming && !isDone ? t('chat.reasoning.thinking') : t('chat.reasoning.reasoning')

  return (
    <div
      data-vmlx-proof-reasoning-rail="true"
      data-vmlx-proof-reasoning-state={isStreaming && !isDone ? 'streaming' : 'complete'}
      className={`mb-3 rounded-xl border overflow-hidden transition-all duration-200 ${
      isStreaming && !isDone
        ? 'border-primary/35 shadow-[inset_0_1px_0_rgba(255,255,255,0.05)]'
        : 'border-border/70'
    } bg-card/85`}
    >
      <div className="w-full px-3 py-2 flex items-center gap-2 text-xs text-muted-foreground">
        <button
          onClick={() => { userToggledRef.current = true; setIsCollapsed(!isCollapsed) }}
          className="flex items-center gap-2 hover:text-foreground transition-colors"
        >
          <ChevronRight className={`h-3.5 w-3.5 transition-transform duration-150 ${isCollapsed ? '' : 'rotate-90'}`} />
          <span className={`font-medium ${isStreaming && !isDone ? 'vmlx-shimmer-text' : ''}`}>
            {label}
            {isStreaming && !isDone && (
              <span className="inline-flex ml-1">
                <span className="animate-pulse">...</span>
              </span>
            )}
          </span>
        </button>
        <span className="ml-auto flex items-center gap-2">
          <span className="text-[10px] opacity-60">{t('chat.reasoning.charsSuffix', { n: content.length })}</span>
          <button
            onClick={() => setIsMaximized(!isMaximized)}
            className="text-[10px] opacity-40 hover:opacity-80 transition-opacity"
            title={isMaximized ? t('chat.reasoning.restoreTitle') : t('chat.reasoning.maximizeTitle')}
          >
            {isMaximized ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
          </button>
        </span>
      </div>

      {!isCollapsed && (
        <div
          data-vmlx-proof-reasoning-content="true"
          ref={scrollRef}
          onScroll={handleScroll}
          className={`px-3 py-2 border-t border-border text-xs text-muted-foreground overflow-y-auto ${isMaximized ? '' : 'max-h-[300px]'}`}
          style={{ lineHeight: '1.6' }}
        >
          {isStreaming && !isDone ? (
            <div className="whitespace-pre-wrap">{prepareStreamingPlainTextMath(content.trimStart())}</div>
          ) : (
            <div
              className="prose prose-invert prose-xs max-w-none break-words overflow-x-auto [&_pre]:overflow-x-auto [&_code]:break-all [&_pre]:text-[11px] [&_p]:my-1 [&_ul]:my-1 [&_ol]:my-1 [&_li]:my-0.5 [&_h1]:text-sm [&_h2]:text-xs [&_h3]:text-xs [&_pre]:my-1.5 [&_pre]:rounded [&_blockquote]:my-1"
              dangerouslySetInnerHTML={{ __html: renderedHtml }}  // sanitized via DOMPurify
              onClick={handleProseClick}
            />
          )}
          {isStreaming && !isDone && (
            <span className="vmlx-stream-caret" />
          )}
        </div>
      )}
    </div>
  )
}
