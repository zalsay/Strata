import { isDeepStrictEqual } from 'node:util'
import { assistantStreamFirstTokenTime, createUserMessage } from '@deepseek-ai/dsh-llm'
import { askJev, create4bClient, decisionModelRoute, decisionTask } from './magpie-jev.mjs'
import { attachToolDecisions, attachToolPreview, decisionEnabled, matchesDecisionRoute, sameRoute } from './tool-output.mjs'
import { attachToolSelection } from './tool-selector.mjs'

export const name = 'agent-decision'
export const inject = ['tools', 'spillStore', 'credentials']
const defaultPrefix = '[Jev]'

export function apply(ctx, config) {
  if (!config.providers && config.provider !== 'strata') return
  if (!['jev', 'local-4b', 'magpie-4b'].includes(config.backend)) throw new Error('Unsupported decision backend')
  if ((config.toolDecisions || config.toolSelection) && config.backend === 'jev') {
    throw new Error('Tool decisions require a Decision 4B backend')
  }
  attachDecisionLoop(ctx, config)
  if (config.backend !== 'jev') {
    console.info('[dsh-decision] ' + config.backend + ' ready, scope=%s, Jev=%s, tool decisions=%s, tool selection=%s, compaction=checkpoint-v1',
      config.providers ? 'per-provider' : 'strata',
      config.testPrefix ? 'prefix' : 'off', config.toolDecisions ? 'on' : 'off', config.toolSelection ? 'select_tool+call_tool' : 'off')
  } else {
    const mode = (config.testPrefix ?? defaultPrefix) ? 'prefix' : 'auto'
    console.info('[dsh-decision] Jev ready, mode=%s, read paging enabled', mode)
  }
}

const guidance = {
  answer: '优先利用已有信息回答，避免重复取数。',
  inspect: '先用已有证据定位原因，区分观察和推断。',
  change: '按用户指定的范围处理，检查变更是否达到目标。',
  research: '核对资料来源及适用版本。'
}

function reminder(text) {
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: { kind: 'decision-advice', form: 'notice', summary: '任务提示' }
  })
}

function duration(start, end) {
  return start != null && end != null ? Math.max(0, end - start) : undefined
}

// Use the same first-delta clock as DSH sessionStats. Count parallel tools
// by the time between the first dispatch and the last result, not their sum.
function measureStep(state, { type, data, time }) {
  if (type === 'step/start') {
    state.step = { start: time, tools: 0, failures: 0, resultBytes: 0 }
    return
  }
  const step = state.step
  if (!step) return
  if (type === 'assistant/message' || type === 'assistant/attempt') {
    step.first ??= assistantStreamFirstTokenTime(data.stream ?? [])
    if (type === 'assistant/message') {
      step.reply = time
      step.usage = data.usage
    }
  } else if (type === 'tool/call') {
    step.dispatch ??= time
  } else if (type === 'tool/result') {
    step.settled = time
    step.tools++
    if (data.message.isError) step.failures++
    for (const block of data.message.content) {
      if (block.type === 'text') step.resultBytes += Buffer.byteLength(block.text)
    }
  } else if (type === 'step/end') {
    const usage = step.usage
    console.info('[dsh-decision] step', JSON.stringify({
      run: state.run, turn: data.turn, step: data.step, backend: state.backend, route: state.policy?.route,
      decisionMs: state.decisionMs, focus: state.policy?.focus, fallback: state.fallback,
      elapsedMs: duration(step.start, time), firstTokenMs: duration(step.start, step.first),
      modelMs: duration(step.start, step.reply), toolWallMs: duration(step.dispatch, step.settled),
      tools: step.tools, failures: step.failures, resultBytes: step.resultBytes,
      inputTokens: usage?.inputTokens, cacheReadTokens: usage?.cacheReadTokens,
      cacheWriteTokens: usage?.cacheWriteTokens, outputTokens: usage?.outputTokens
    }))
    state.step = undefined
  }
}

export function attachDecisionLoop(ctx, config, decideJev = askJev) {
  const turns = new WeakMap()
  let run = 0
  let localBusy = false
  const backend = config.backend ?? 'jev'
  const scorer = backend === 'jev' ? undefined : create4bClient(
    backend,
    ctx.get('credentials'),
    mainProvider => decisionModelRoute(config, mainProvider),
  )
  const prefix = config.testPrefix ?? (scorer ? '' : defaultPrefix)
  if (scorer && prefix && prefix !== defaultPrefix) throw new Error('Expected [Jev] for explicit Jev requests')
  const timeoutMs = config.timeoutMs ?? 4000
  const localTimeoutMs = config.localTimeoutMs ?? 4000
  for (const ms of [timeoutMs, localTimeoutMs, config.selectionTimeoutMs ?? localTimeoutMs]) {
    if (!Number.isInteger(ms) || ms < 1 || ms > 60000) throw new Error('Invalid decision timeoutMs')
  }
  const lifetime = new AbortController()
  ctx.effect(() => () => lifetime.abort())
  const routes = new Map()
  const resetTools = scorer && config.toolSelection
    ? attachToolSelection(ctx, config, lifetime.signal, scorer.tool, bindRoute)
    : undefined
  if (resetTools) {
    ctx.on('llm-pi-ai/request-headers', (request, headers, next) => {
      const result = next()
      if (request.provider === 'strata' && matchesDecisionRoute(config, request)
        && (request.purpose === 'compaction' || request.purpose === 'decision-warmup')) {
        result.set('X-Strata-Purpose', request.purpose)
      }
      return result
    })
  }

  function cancelAdvice(session) {
    turns.get(session)?.controller.abort()
    turns.delete(session)
  }
  function close(session) {
    routes.delete(session)
    resetTools?.(session)
    cancelAdvice(session)
  }
  function bindRoute(session, selection) {
    const previous = routes.get(session)
    if (sameRoute(previous, selection)) return previous
    if (previous) close(session)
    const route = { provider: selection.provider, model: selection.model }
    routes.set(session, route)
    return route
  }
  if (config.providers) {
    ctx.on('loader/volatile-update', () => {
      for (const [session, route] of routes) {
        if (!matchesDecisionRoute(config, route)) close(session)
      }
    })
  }
  ctx.on('session/event', (session, event) => {
    const state = turns.get(session)
    if (event.type === 'turn/end') return close(session)
    if (event.type === 'model/selection' || event.type === 'request/header') {
      const selection = event.type === 'model/selection' ? event.data : event.data.header.config
      if (!sameRoute(routes.get(session), selection) || !matchesDecisionRoute(config, selection)) return close(session)
    }
    if (state) measureStep(state, event)
  })
  ctx.on('agent/disposed', ({ agent }) => close(agent.session))

  async function plan(session, state, task) {
    // The local scorer has one inference context. Never queue behind another session.
    const useLocal = state.backend !== 'jev'
    if (useLocal && localBusy) {
      state.fallback = 'busy'
      return
    }
    const start = performance.now()
    const timeout = AbortSignal.timeout(useLocal ? localTimeoutMs : timeoutMs)
    const signal = AbortSignal.any([state.controller.signal, lifetime.signal, timeout])
    if (useLocal) localBusy = true
    try {
      const policy = useLocal
        ? await scorer.task(task, signal, state.route?.provider)
        : await decideJev(ctx.get('credentials'), task, signal)
      if (signal.aborted || turns.get(session) !== state) return
      const elapsed = Math.round(performance.now() - start)
      state.decisionMs = elapsed
      if (!policy) {
        state.fallback = 'uncertain'
        ctx.logger.info('decision: no reliable choice in %d ms', elapsed)
        return
      }
      state.policy = state.preserveText ? { ...policy, focus: 'exact' } : policy
      state.pending = guidance[policy.route]
      if (policy.verify) state.pending += '结束前核对用户要求的验证结果。'
      ctx.logger.info('decision: %s route=%s focus=%s verify=%s in %d ms', state.backend, policy.route, state.policy.focus, policy.verify, elapsed)
    } catch (error) {
      if (state.controller.signal.aborted || lifetime.signal.aborted) return
      state.decisionMs = Math.round(performance.now() - start)
      state.fallback = timeout.aborted ? 'timeout' : 'unavailable'
      const reason = timeout.aborted ? 'timeout' : error?.name ?? 'request failed'
      ctx.logger.warn('decision: %s, continuing with standard context', reason)
    } finally {
      if (useLocal) localBusy = false
    }
  }

  // A late result is consumed only by a natural later step. It never wakes an idle agent.
  ctx.on('agent/pre-step', async ({ agent, messages, turn, signal, modelSelection }, next) => {
    const entry = await next()
    const session = agent.session
    if (entry.kind !== 'enter' || signal.aborted || !decisionEnabled(config, agent, modelSelection)) {
      close(session)
      return entry
    }
    bindRoute(session, modelSelection)
    const user = messages.findLast(message => message.source.kind === 'user')
    if (user) {
      // Steering can add a new user message to an already captured tool step.
      cancelAdvice(session)
      const task = decisionTask(user, backend, prefix)
      if (!task) return entry
      const state = {
        turn, run: ++run, controller: new AbortController(),
        backend: task.backend, preserveText: task.preserveText, task,
        route: routes.get(session)
      }
      turns.set(session, state)
      const cancel = () => close(session)
      signal.addEventListener('abort', cancel, { once: true, signal: state.controller.signal })
      void plan(session, state, task.brief)
      return entry
    }

    const state = turns.get(session)
    if (state?.turn !== turn) return entry
    const hints = []
    if (state.pending) {
      hints.push('任务建议（以用户指令为准）：' + state.pending)
      state.pending = undefined
    }
    if (state.failure?.count >= 2 && !state.failure.warned) {
      hints.push('同一工具以相同参数连续失败两次。先检查错误和前提，换一个有依据的办法，避免原样重试。')
      state.failure.warned = true
    }
    if (hints.length === 0) return entry
    return { ...entry, messages: [...entry.messages, reminder(hints.join('\n'))] }
  })

  ctx.on('tools/result', (exec, result) => {
    if (!exec.agent || exec.parent || exec.signal.aborted) return
    if (config.toolSelection && exec.name === 'call_tool') return
    if (!decisionEnabled(config, exec.agent, exec.agent.session.requestHeader()?.config)) return
    const state = turns.get(exec.agent.session)
    if (!state) return
    if (!result.isError) {
      state.failure = undefined
      return
    }
    const last = state.failure
    if (last?.name === exec.name && isDeepStrictEqual(last.args, exec.arguments)) {
      last.count++
    } else {
      state.failure = { name: exec.name, args: exec.arguments, count: 1, warned: false }
    }
  })

  const policyFor = session => turns.get(session)?.policy
  if (config.toolDecisions) {
    attachToolDecisions(ctx, config, session => turns.get(session), lifetime.signal, scorer.tool)
  } else {
    attachToolPreview(ctx, config, policyFor)
  }
  return policyFor
}
