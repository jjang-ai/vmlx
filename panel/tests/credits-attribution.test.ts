import { describe, expect, it } from 'vitest'
import { readFileSync } from 'fs'
import { join } from 'path'

const PANEL_ROOT = join(__dirname, '..')
const REPO_ROOT = join(PANEL_ROOT, '..')
const LOCALES = ['en', 'es', 'ja', 'ko', 'zh', 'ru'] as const

describe('co-owner & core contributor attribution (Jinho Jang & hornsan1)', () => {
  it('credits hornsan1 in repository CODEOWNERS, pyproject.toml, README, and panel/package.json', () => {
    const codeowners = readFileSync(join(REPO_ROOT, '.github', 'CODEOWNERS'), 'utf8')
    expect(codeowners).toContain('@jjang-ai')
    expect(codeowners).toContain('@hornsan1')

    const pyproject = readFileSync(join(REPO_ROOT, 'pyproject.toml'), 'utf8')
    expect(pyproject).toContain('name = "Jinho Jang"')
    expect(pyproject).toContain('name = "hornsan1"')

    const readme = readFileSync(join(REPO_ROOT, 'README.md'), 'utf8')
    expect(readme).toContain('https://github.com/hornsan1')

    const pkg = JSON.parse(readFileSync(join(PANEL_ROOT, 'package.json'), 'utf8'))
    const contributorNames = (pkg.contributors ?? []).map((c: { name: string }) => c.name)
    expect(contributorNames).toContain('Jinho Jang')
    expect(contributorNames).toContain('hornsan1')
  })

  it('configures native macOS About panel and renderer About/API surfaces with hornsan1', () => {
    const mainIndex = readFileSync(join(PANEL_ROOT, 'src', 'main', 'index.ts'), 'utf8')
    expect(mainIndex).toContain('setAboutPanelOptions')
    expect(mainIndex).toContain('hornsan1')

    const appTsx = readFileSync(join(PANEL_ROOT, 'src', 'renderer', 'src', 'App.tsx'), 'utf8')
    expect(appTsx).toContain('https://github.com/hornsan1')
    expect(appTsx).toContain("t('app.about.creator')")

    const apiDashboard = readFileSync(
      join(PANEL_ROOT, 'src', 'renderer', 'src', 'components', 'api', 'ApiDashboard.tsx'),
      'utf8',
    )
    expect(apiDashboard).toContain("t('api.credit')")
  })

  it('localizes api.credit and app.about.creator with hornsan1 across all 5 locales', () => {
    for (const locale of LOCALES) {
      const catalog = JSON.parse(
        readFileSync(
          join(PANEL_ROOT, 'src', 'renderer', 'src', 'i18n', 'locales', `${locale}.json`),
          'utf8',
        ),
      )
      expect(catalog.api?.credit, `${locale} api.credit`).toContain('Jinho Jang')
      expect(catalog.api?.credit, `${locale} api.credit`).toContain('hornsan1')
      expect(catalog.app?.about?.creator, `${locale} app.about.creator`).toContain('Jinho Jang')
      expect(catalog.app?.about?.creator, `${locale} app.about.creator`).toContain('hornsan1')
    }
  })
})
