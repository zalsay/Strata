import { AsyncLocalStorage } from 'node:async_hooks'
import { ToolResultPruner } from '@deepseek-ai/dsh-compaction-tool-result-pruner'

// Only the ordinary pressure pass has Decision's retention policy. A model
// switch, a confirmed overflow and another session still get native recovery.
const protectedSession = new AsyncLocalStorage()

export function withDecisionRetention(session, run) {
  return protectedSession.run(session, run)
}

export default class DecisionPruner extends ToolResultPruner {
  pruneSession(session) {
    if (protectedSession.getStore() === session) return { pruned: [], charsRemoved: 0 }
    return super.pruneSession(session)
  }
}
