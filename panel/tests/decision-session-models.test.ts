import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { getDecisionSessionModels } from '../src/shared/decisionSessionModels'
import { SessionCard } from '../src/renderer/src/components/sessions/SessionCard'

vi.mock('../src/renderer/src/contexts/SessionsContext', () => ({
  useSessionsContext: () => ({ loadProgress: new Map() }),
}))

const encoderArgs = '--session-embedding "/models/local encoder" --session-embedding-name embed-local '
  + '--session-reranker="/models/local reranker" --session-reranker-name=rank-local'

describe('configured decision session models', () => {
  it('shares custom endpoint aliases with the server card and keeps one lifecycle control group', () => {
    const config = { additionalArgs: `--systemone ${encoderArgs}`, servedModelName: 'decision-local' }
    expect(getDecisionSessionModels(config, 'model-folder')).toEqual([
      { kind: 'decision', name: 'decision-local', endpoint: '/v1/systemone' },
      { kind: 'embedding', name: 'embed-local', endpoint: '/v1/embeddings' },
      { kind: 'reranker', name: 'rank-local', endpoint: '/v1/rerank' },
    ])
    const noop = () => {}
    const html = renderToStaticMarkup(createElement(SessionCard, {
      session: {
        id: 'proof-session', modelPath: '/models/model-folder', host: '127.0.0.1',
        port: 8000, status: 'stopped', config: JSON.stringify(config),
        createdAt: 0, updatedAt: 0, modelPathMissing: false,
      },
      onOpen: noop, onConfigure: noop, onStart: noop, onStop: noop,
      onDelete: noop, onRepoint: noop, onSleep: noop, onWake: noop,
    }))
    for (const [role, name, endpoint] of [
      ['decision', 'decision-local', '/v1/systemone'],
      ['embedding', 'embed-local', '/v1/embeddings'],
      ['reranker', 'rank-local', '/v1/rerank'],
    ]) {
      const item = html.match(new RegExp(`data-vmlx-model-role="${role}"[^>]*>(.*?)</li>`))?.[1]
      expect(item).toContain(name)
      expect(item).toContain(endpoint)
    }
    expect(html.match(/data-vmlx-section="session-card-actions"/g)).toHaveLength(1)
  })

  it('omits encoders with incomplete configuration and uses the decision fallback name', () => {
    expect(getDecisionSessionModels({ additionalArgs: '--systemone --session-embedding-name embed-local' }, 'model-folder')).toEqual([
      { kind: 'decision', name: 'model-folder', endpoint: '/v1/systemone' },
    ])
  })

  it.each([encoderArgs, `-- --systemone ${encoderArgs}`, '--systemone "unterminated', 42])(
    'omits model nodes for unsupported launch arguments %s', (additionalArgs) => {
      expect(getDecisionSessionModels({ additionalArgs }, 'model-folder')).toEqual([])
    },
  )
})