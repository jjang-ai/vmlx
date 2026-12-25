import { useAppState } from '../../contexts/AppStateContext'
import { useTranslation } from '../../i18n'
import { consolePageForMode } from '../../lib/consoleNavigation'
import type { AppMode } from '../../types/app-state'

export function ConsoleSubnavigation() {
  const { state, setMode } = useAppState()
  const { t } = useTranslation()
  const page = consolePageForMode(state.mode)
  const items: Array<[AppMode, string]> = page === 'chat'
    ? [['chat', t('app.mode.chat')], ['image', t('app.mode.image')], ['video', t('app.mode.video', { defaultValue: 'Video' })]]
    : page === 'server'
      ? [['server', t('app.mode.server')], ['api', t('app.mode.api')]]
      : [['tools', t('console.libraryTools')], ['models', t('console.findDownload')]]
  return (
    <nav aria-label={t('console.sections')} data-vmlx-section="console-subnavigation"
      className="flex shrink-0 items-center border-b border-border/60 px-4 py-1.5 bg-background">
      <div className="inline-flex items-center gap-1 p-0.5 rounded-lg bg-card">
        {items.map(([mode, label]) => {
          const active = state.mode === mode
          return (
            <button key={mode} data-vmlx-control={`section-${mode}`} aria-current={active ? 'page' : undefined}
              onClick={() => setMode(mode)}
              className={`h-7 px-3 rounded-[6px] text-[12px] font-medium ${
                active
                  ? 'bg-accent text-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              }`}>
              {label}
            </button>
          )
        })}
      </div>
    </nav>
  )
}
