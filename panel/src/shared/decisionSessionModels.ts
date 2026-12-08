import { splitAdditionalArgs } from './launchArgValues'

type DecisionSessionModel = {
  kind: 'decision' | 'embedding' | 'reranker'
  name: string
  endpoint: string
}

export function getDecisionSessionModels(
  config: { additionalArgs?: unknown; servedModelName?: string },
  fallbackName: string,
): DecisionSessionModel[] {
  if (typeof config.additionalArgs !== 'string') return []
  let args: string[]
  try {
    args = splitAdditionalArgs(config.additionalArgs)
  } catch {
    return []
  }
  const terminator = args.indexOf('--')
  if (terminator !== -1) args = args.slice(0, terminator)
  if (!args.includes('--systemone')) return []

  function value(flag: string): string | undefined {
    let result: string | undefined
    for (const [index, arg] of args.entries()) {
      if (arg === flag) result = args[index + 1]
      else if (arg.startsWith(`${flag}=`)) result = arg.slice(flag.length + 1)
    }
    return result && !result.startsWith('--') ? result : undefined
  }

  const models: DecisionSessionModel[] = [
    { kind: 'decision', name: config.servedModelName || fallbackName, endpoint: '/v1/systemone' },
  ]
  const embedding = value('--session-embedding-name')
  if (embedding && value('--session-embedding')) {
    models.push({ kind: 'embedding', name: embedding, endpoint: '/v1/embeddings' })
  }
  const reranker = value('--session-reranker-name')
  if (reranker && value('--session-reranker')) {
    models.push({ kind: 'reranker', name: reranker, endpoint: '/v1/rerank' })
  }
  return models
}