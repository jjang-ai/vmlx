import { MessageSquare, Server, Layers, Settings } from 'lucide-react'
import { useAppState } from '../../contexts/AppStateContext'
import { useTranslation } from '../../i18n'
import { consolePageForMode } from '../../lib/consoleNavigation'
import { Sidebar } from './Sidebar'

interface ConsoleSidebarProps {
  onChatSelect: (chatId: string, modelPath: string) => void
  onNewChat: () => void
}

export function ConsoleSidebar({ onChatSelect, onNewChat }: ConsoleSidebarProps) {
  const { state, setMode, dispatch } = useAppState()
  const { t } = useTranslation()
  const page = consolePageForMode(state.mode)
  const collapsed = state.sidebarCollapsed
  return (
    <aside data-vmlx-section="console-sidebar"
      className={`shrink-0 border-r border-border/70 bg-card/55 flex flex-col min-h-0 ${collapsed ? 'w-[58px]' : 'w-[248px] max-[900px]:w-[200px]'}`}>
      <div className={`py-4 flex items-center gap-2.5 ${collapsed ? 'px-3 justify-center' : 'px-4'}`} aria-label="MLX Studio">
        <img
          src="./app-icon-64.png"
          width={28}
          height={28}
          alt="MLX Studio"
          data-vmlx-control="app-logo"
          className="shrink-0 rounded-[7px] ring-1 ring-white/10 shadow-sm"
        />
        {!collapsed && (
          <div className="flex items-baseline gap-1.5 min-w-0">
            <span className="text-[15px] font-semibold tracking-tight text-foreground truncate">MLX Studio</span>
          </div>
        )}
      </div>
      <nav aria-label={t('console.pages')} className="px-2 pb-3 space-y-0.5 border-b border-border/60">
        {([
          ['chat', '01', t('console.chatImages'), MessageSquare],
          ['server', '02', t('console.serversApi'), Server],
          ['models', '03', t('console.models'), Layers],
        ] as const).map(([mode, number, label, Icon]) => {
          const active = page === mode
          return <button key={mode} data-vmlx-control={`mode-${mode}`}
            data-vmlx-state={active ? 'active' : 'inactive'} aria-current={active ? 'page' : undefined}
            title={label} aria-label={label}
            onClick={() => {
              if (mode === 'models') setMode('tools')
              else {
                setMode(mode)
                if (mode === 'server' && state.serverPanel === 'about') dispatch({ type: 'SET_SERVER_PANEL', panel: 'dashboard' })
              }
            }}
            className={`w-full min-h-9 flex items-center gap-2.5 rounded-lg text-left text-[13px] transition-all active:scale-[0.99] ${
              collapsed ? 'justify-center px-0' : 'px-2.5'
            } ${
              active
                ? 'bg-accent text-foreground font-medium shadow-[inset_0_1px_0_rgba(255,255,255,0.06)] ring-1 ring-white/[0.06]'
                : 'text-muted-foreground hover:bg-accent/50 hover:text-foreground'
            }`}>
            <Icon className={`h-3.5 w-3.5 shrink-0 ${active ? 'text-foreground' : 'text-muted-foreground/80'}`} />
            {!collapsed && <div className="min-w-0 flex-1 truncate">{!collapsed && <span>{label}</span>}</div>}
            {!collapsed && <span className="font-mono text-[10px] tabular-nums text-muted-foreground/50">{number}</span>}
          </button>
        })}
      </nav>
      {/* Retain history/search state across primary-page changes. */}
      <div className="flex-1 min-h-0" hidden={collapsed}>
        <Sidebar embedded collapsed={false} currentChatId={state.activeChatId}
          onNewChat={() => { setMode('chat'); onNewChat() }}
          onChatSelect={(id, path) => { setMode('chat'); onChatSelect(id, path) }} />
      </div>
      <button data-vmlx-control="console-preferences" title={t('console.preferences')}
        aria-label={t('console.preferences')}
        className={`mt-auto border-t border-border/60 py-3 text-[12.5px] flex items-center gap-2 text-muted-foreground hover:bg-accent/50 hover:text-foreground transition-colors ${
          collapsed ? 'justify-center px-0' : 'px-4 text-left'
        }`}
        onClick={() => { setMode('server'); dispatch({ type: 'SET_SERVER_PANEL', panel: 'about' }) }}>
        <Settings className="h-3.5 w-3.5 shrink-0 opacity-80" />
        {!collapsed && <span className="truncate">{t('console.preferences')}</span>}
      </button>
    </aside>
  )
}
