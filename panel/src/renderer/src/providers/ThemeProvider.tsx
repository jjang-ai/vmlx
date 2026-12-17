import { useLayoutEffect, type ReactNode } from 'react'

// Studio Graphite is the unified minimalist dark-grey theme. The dark utility
// variant remains active for all semantic tokens; OS appearance changes do not
// override the studio surface palette.
export function ThemeProvider({ children }: { children: ReactNode }) {
  useLayoutEffect(() => {
    const root = document.documentElement
    root.classList.remove('light')
    root.classList.add('dark')
    root.dataset.theme = 'studio-graphite'
    // Migrate only the old appearance preference, never the user profile.
    try { localStorage.setItem('vmlx-theme', 'studio-graphite') } catch { /* restricted storage */ }
  }, [])
  return <>{children}</>
}
