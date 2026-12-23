import { isDeepStrictEqual } from 'node:util'
import z from '@deepseek-ai/schemastery'
import { assembleContextFor } from '@deepseek-ai/dsh-agent'
import { toolPairingBalancedAfter, toolPairingBalancedBefore } from '@deepseek-ai/dsh-compaction'
import { BasicCompactionEngine } from '@deepseek-ai/dsh-compaction-basic'
import { BlockAssembler, createUserMessage } from '@deepseek-ai/dsh-llm'
import { withDecisionRetention } from './decision-pruner.mjs'
import { fileToolName, singleCall, startFilePlan } from './file-plan.mjs'
import { sameRoute } from './tool-output.mjs'

// The standard preset can mount an engine per agent. Strata has one FIFO.
let backgroundJob
const overlapRatio = 0.5

function decisionTools(tools) {
  return tools?.length === 2 && tools.some(t => t.name === 'select_tool') && tools.some(t => t.name === 'call_tool')
}

// Check both the durable header and the live host registry. The latter
// reflects the provider switch immediately, even between two model calls.
function enabled(ctx, agent) {
  const header = agent.session.requestHeader()
  return !agent.session.header.delegationDepth && decisionTools(header?.tools)
    && sameRoute(header.config, agent.model.current()) && decisionTools(ctx.tools.getAll(agent))
}

// Leave the configured recent tail intact, including any open tool batch.
// Skip a range that could barely pay for its own checkpoint.
export function planOverlap(session, measurement, config) {
  const { config: route } = session.requestHeader()
  const context = session.requestContext()
  if (!sameRoute(route, context) || !context.contextWindow || !measurement.nodes.length) return
  const window = context.contextWindow
  if (measurement.totalTokens < window * overlapRatio) return
  const policy = config.modelPolicies.find(p => sameRoute(p, route)) ?? {}
  const budget = window - (route.maxTokens ?? 0)
  const threshold = Math.floor(Math.min(window * (policy.thresholdRatio ?? config.thresholdRatio),
    budget - (policy.headroomTokens ?? config.headroomTokens)))
  const tail = policy.retainTokens !== undefined || policy.retainRatio !== undefined ? policy : config
  const retain = tail.retainTokens ?? Math.floor(budget * tail.retainRatio)
  if (retain >= threshold) return
  const { nodes } = measurement
  const first = session.eventAt(nodes[0].seq)?.type === 'system/message' ? 1 : 0
  // The meter can anchor total pressure to provider usage while still pricing
  // individual replies at four characters per token. Use the active turn's
  // reported output for retention only. DSH validates shrinkage at node prices.
  const turn = measurement.baseline?.kind === 'usage' ? session.eventAt(nodes.at(-1).seq)?.data.turn : undefined
  let cut = nodes.length
  let recent = 0
  while (cut > first) {
    const node = nodes[--cut]
    const event = session.eventAt(node.seq)
    let tokens = node.tokens
    if (turn !== undefined && event?.type === 'assistant/message' && event.data.turn === turn
      && sameRoute(event.data.message.source, route) && event.data.usage?.outputTokens > 0) {
      tokens = event.data.usage.outputTokens
    }
    recent += tokens
    if (recent >= retain) break
  }
  while (cut > first && !toolPairingBalancedAfter(session, nodes[cut - 1].seq)) cut--
  if (cut <= first) return
  const span = nodes.slice(first, cut)
  const tokens = span.reduce((sum, node) => sum + node.tokens, 0)
  if (tokens < (policy.maxTokens ?? config.maxTokens) + window * 0.02) return
  return { start: span[0].seq, end: span.at(-1).seq, tokens, threshold }
}

function summaryInput(session, end) {
  const nodes = session.surface.nodes
  const messages = nodes.slice(0, nodes.indexOf(end) + 1)
    .map(seq => session.deriveEventMessage(session.eventAt(seq))).filter(Boolean)
  return { tools: session.requestHeader().tools, messages }
}

function completedFileReceipt(name, result) {
  const { meta, message } = result
  if (name === 'apply_patch' && meta?.stopped === false && message.content.length === 1) {
    const block = message.content[0]
    if (block.type === 'text' && block.text.startsWith('Success. Updated the following files:\n')) return block.text
  }
  if ((name === 'write' || name === 'edit') && typeof meta?.path === 'string' && meta.path.length) {
    return `文件操作 ${name} 已完成：${JSON.stringify(meta.path)}。`
  }
}

function completedFile(session, route) {
  const [start, end] = session.surface.nodes.slice(-2)
  if (end === undefined) return
  const assistant = session.eventAt(start)
  const result = session.eventAt(end)
  const call = singleCall(assistant, route)
  if (!call || result?.type !== 'tool/result' || call.id !== result.data.message.toolCallId
    || assistant.data.turn !== result.data.turn || assistant.data.step !== result.data.step
    || result.data.message.isError) return
  const receipt = completedFileReceipt(fileToolName(call), result.data)
  if (!receipt || !toolPairingBalancedBefore(session, start) || !toolPairingBalancedAfter(session, end)) return
  return { assistant, result, call, receipt }
}

// Price each pair at the native meter's density and issue its adjacent prune
// record. Two replacements in one batch preserve any intervening notices.
function replacePair(meter, assistant, result, text, source) {
  const start = assistant.seq
  const end = result.seq
  const notes = assistant.data.message.content.filter(block => block.type === 'text')
  const message = createUserMessage({
    source: { ...source, form: 'notice' },
    content: [
      { type: 'text', text },
      ...(notes.length ? [{ type: 'text', text: '此前的模型说明：' }, ...notes] : [])
    ]
  })
  const shadowedTokenCount = meter.estimateMessage(assistant.data.message)
    + meter.estimateMessage(result.data.message)
  const savedTokens = shadowedTokenCount - meter.estimateMessage(message)
  const shadowedSeqs = [start, end]
  const events = [
    ['compaction/prune', { shadowedRange: { start, end }, shadowedSeqs, shadowedTokenCount }],
    ['user/message', message, {
      surfaceOp: { op: 'replace', startSeq: start, endSeq: end },
      sourceEventSeqs: shadowedSeqs
    }]
  ]
  return { events, savedTokens }
}

function referenceCompletedFile(session, meter, file, lines, selector) {
  if (!lines && file.call.arguments.length < 4096) return
  let receipt = file.receipt + '\n需要当前文件正文时可按路径读取。'
  const replacements = []
  if (lines) {
    const plan = '先前规划摘录（仅供参考，完成状态以工具回执为准）\n' + lines.map(line => '- ' + line).join('\n')
    if (selector) {
      replacements.push(replacePair(meter, selector.selection, selector.result, plan,
        { kind: 'decision-file-plan', summary: '文件操作规划摘录' }))
    } else {
      receipt += '\n' + plan
    }
  }
  replacements.push(replacePair(meter, file.assistant, file.result, receipt,
    { kind: 'decision-file-reference', summary: '已完成的文件操作' }))
  const savedTokens = replacements.reduce((sum, item) => sum + item.savedTokens, 0)
  if (savedTokens < 512) return
  session.append(replacements.flatMap(item => item.events))
  console.info('[dsh-decision] file reference', JSON.stringify({
    session: session.id, start: selector?.selection.seq ?? file.assistant.seq, end: file.result.seq,
    savedTokens, planLines: lines?.length ?? 0
  }))
}

// Preview the same rebuild DSH will admit on the next step. Never append a
// speculative system update or send an assistant call without its results.
export function warmPrefix(session, updates) {
  const replacements = new Map()
  for (const { message, intent } of updates) {
    if (intent.surfaceOp?.op !== 'replace') return
    replacements.set(intent.surfaceOp.startSeq, message)
  }
  const nodes = session.surface.nodes
  if (!replacements.has(nodes[0])) return
  let end = nodes.length
  while (end && !toolPairingBalancedAfter(session, nodes[end - 1])) end--
  const messages = []
  for (const seq of nodes.slice(0, end)) {
    const message = replacements.get(seq) ?? session.deriveEventMessage(session.eventAt(seq))
    if (message?.content.length) messages.push(message)
  }
  if (messages.some(m => m.source?.kind === 'compact-checkpoint')) return messages
}

export default class AdaptiveCompaction extends BasicCompactionEngine {
  static inject = [...BasicCompactionEngine.inject, 'tools', 'systemPrompt']
  static Config = z.object({
    ...BasicCompactionEngine.Config.dict,
    jevFilePlans: z.dict(z.boolean()).default({})
  })

  constructor(ctx, { jevFilePlans = {}, ...config } = {}) {
    super(ctx, config)
    this.jobs = new Map()
    this.filePlans = new Map()
    this.retryAfter = new WeakMap()
    this.prepared = new WeakMap()
    const cancel = session => {
      this.jobs.get(session)?.controller.abort()
      this.filePlans.get(session)?.controller.abort()
      this.filePlans.delete(session)
    }
    const cancelAll = () => {
      for (const session of this.jobs.keys()) cancel(session)
      for (const session of this.filePlans.keys()) cancel(session)
    }
    ctx.effect(() => cancelAll)
    ctx.on('agent/disposed', ({ agent }) => cancel(agent.session))
    ctx.on('loader/volatile-update', cancelAll)
    ctx.on('session/event', (session, event) => {
      const job = this.jobs.get(session)
      // The next pre-step joins this job even when a tool returns immediately.
      if (job && event.type === 'step/end') job.stepEnded = true
      if (['turn/start', 'turn/end', 'model/selection', 'request/header'].includes(event.type)) cancel(session)
    })
    if (!this.config.auto) return
    // DSH dispatches the selected native tool here after approval and guards.
    // Its enclosing call_tool also waits for the Decision result scorer.
    ctx.on('tools/execute', (exec, next) => {
      const { agent, name, signal } = exec
      if (agent && exec.definition && !exec.parent && !signal.aborted && !['select_tool', 'call_tool'].includes(name)) {
        if (['write', 'edit', 'apply_patch'].includes(name)
          && jevFilePlans[agent.session.requestHeader()?.config.provider] === true
          && enabled(ctx, agent) && !this.filePlans.has(agent.session)) {
          const plan = startFilePlan(exec, ctx.get('credentials'))
          if (plan) this.filePlans.set(agent.session, plan)
        }
        this.start(agent, signal, 'tools')
      }
      return next()
    })
    // A selection may be the last tool in the turn. Start as soon as Decision
    // returns, without depending on a subsequent call_tool dispatch.
    ctx.on('tools/result', ({ agent, name, signal, parent }, result) => {
      if (name === 'select_tool' && agent && !parent && !signal.aborted && !result.isError) {
        this.start(agent, signal, 'tools')
      }
    })
  }

  async finishFile(agent, signal) {
    const { session } = agent
    const plan = this.filePlans.get(session)
    try {
      const file = completedFile(session, session.requestHeader().config)
      if (!file) return
      let lines
      if (plan && plan.writeSeq === file.assistant.seq && plan.generation === session.surface.replaceGeneration) {
        const cancel = () => plan.controller.abort()
        signal.addEventListener('abort', cancel, { once: true })
        try {
          lines = await plan.done
        } finally {
          signal.removeEventListener('abort', cancel)
        }
        signal.throwIfAborted()
        if (plan.controller.signal.aborted || !enabled(this.ctx, agent)
          || plan.generation !== session.surface.replaceGeneration
          || session.surface.nodes.at(-1) !== file.result.seq) return
      }
      referenceCompletedFile(session, this.ctx.tokenMeter, file, lines, lines ? plan.selector : undefined)
    } finally {
      if (plan && this.filePlans.get(session) === plan) {
        plan.controller.abort()
        this.filePlans.delete(session)
      }
    }
  }

  async compactIfNeeded(agent, trigger, signal) {
    const job = this.jobs.get(agent.session)
    if (job?.stepEnded) {
      signal.throwIfAborted()
      const cancel = () => job.controller.abort()
      signal.addEventListener('abort', cancel, { once: true })
      try {
        await job.done
      } finally {
        signal.removeEventListener('abort', cancel)
      }
      signal.throwIfAborted()
    }
    const run = () => super.compactIfNeeded(agent, trigger, signal)
    if (!enabled(this.ctx, agent)) return run()
    if (trigger === 'pressure') {
      signal.throwIfAborted()
      await this.finishFile(agent, signal)
      signal.throwIfAborted()
    }
    const result = trigger === 'pressure' ? await withDecisionRetention(agent.session, run) : await run()
    // A pressure pass may compact several ranges. Warm only the final surface.
    if (result) await this.start(agent, signal, trigger)
    signal.throwIfAborted()
    return result
  }

  async compactNow(agent, signal, sourceCommandId) {
    const result = await super.compactNow(agent, signal, sourceCommandId)
    if (result && agent.status === 'idle' && !agent.inbox.hasPending) this.start(agent, signal, 'manual')
    return result
  }

  start(agent, signal, trigger) {
    const { session } = agent
    if (this.jobs.has(session) || session.requestHeader()?.config.provider !== 'strata') return
    if (trigger === 'tools' && performance.now() < (this.retryAfter.get(session) ?? 0)) return
    const job = { controller: new AbortController(), trigger }
    this.jobs.set(session, job)
    // A long summary can use the entire 8k output budget. Give the subsequent
    // warmup its own deadline instead of the last seconds of the summary's.
    const operation = AbortSignal.any([signal, job.controller.signal])
    job.done = this.runJob(agent, operation, job).catch(error => {
      if (operation.aborted && !job.phase) return
      console.info('[dsh-decision] compaction', JSON.stringify({
        trigger, phase: job.phase ?? 'plan', status: operation.aborted ? 'cancelled' : 'failed',
        session: session.id, error: error?.name
      }))
    }).finally(() => {
      this.jobs.delete(session)
    })
    return job.done
  }

  async runJob(agent, signal, job) {
    const { session } = agent
    if (signal.aborted || !enabled(this.ctx, agent)) return
    const header = session.requestHeader()
    const meter = this.ctx.tokenMeter
    const generation = session.surface.replaceGeneration
    const current = () => generation === session.surface.replaceGeneration
      && enabled(this.ctx, agent) && isDeepStrictEqual(header, session.requestHeader())
    let plan
    let totalTokens
    if (job.trigger === 'tools') {
      const measurement = meter.measure(session, header)
      totalTokens = measurement.totalTokens
      plan = planOverlap(session, measurement, this.config)
      if (!plan) {
        if (totalTokens >= session.requestContext()?.contextWindow * overlapRatio) {
          console.info('[dsh-decision] compaction', JSON.stringify({
            session: session.id, seq: session.seq, status: 'skipped', totalTokens, reason: 'no-eligible-range'
          }))
        }
        return
      }
    }
    if (backgroundJob) {
      console.info('[dsh-decision] compaction', JSON.stringify({
        session: session.id, trigger: job.trigger, status: 'skipped', reason: 'busy'
      }))
      return
    }
    backgroundJob = job
    try {
      if (plan) {
        this.retryAfter.set(session, performance.now() + 60000)
        job.phase = 'summary'
        const input = summaryInput(session, plan.end)
        const started = performance.now()
        const summarySignal = AbortSignal.any([signal, AbortSignal.timeout(600000)])
        console.info('[dsh-decision] compaction', JSON.stringify({
          session: session.id, seq: session.seq, phase: 'summary', status: 'started', totalTokens, ...plan
        }))
        const result = await super.summarize(input, agent, summarySignal)
        summarySignal.throwIfAborted()
        if (!current()) return
        // Only open the durable transaction after the LLM returns. DSH checks
        // pairing, selected messages, shrinkage and surface stability again.
        this.prepared.set(signal, { input, result })
        try {
          await super.compactRegion(plan.start, plan.end, agent, signal)
        } finally {
          this.prepared.delete(signal)
        }
        console.info('[dsh-decision] compaction', JSON.stringify({
          session: session.id, status: 'committed', tokens: plan.tokens, summaryMs: Math.round(performance.now() - started),
          finishedDuringTools: !job.stepEnded
        }))
      }
      signal.throwIfAborted()
      job.phase = 'warmup'
      await this.warm(agent, header, AbortSignal.any([signal, AbortSignal.timeout(120000)]), job.trigger)
    } finally {
      backgroundJob = undefined
    }
  }

  async summarize(input, agent, signal) {
    const staged = this.prepared.get(signal)
    if (!staged) return super.summarize(input, agent, signal)
    signal.throwIfAborted()
    if (!isDeepStrictEqual(input, staged.input)) throw new Error('Compaction prefix changed')
    return staged.result
  }

  async warm(agent, header, signal, trigger) {
    const { session } = agent
    const assembly = await this.ctx.systemPrompt.assemble({
      ...assembleContextFor(agent, signal), modelSelection: agent.model.current()
    })
    signal.throwIfAborted()
    if (!enabled(this.ctx, agent) || !isDeepStrictEqual(header.tools, assembly.tools)) {
      console.info('[dsh-decision] warmup skipped: route or tools changed')
      return
    }
    const messages = warmPrefix(session, assembly.systemUpdates(false))
    if (!messages) {
      console.info('[dsh-decision] warmup skipped: no balanced checkpoint')
      return
    }
    const started = performance.now()
    const output = new BlockAssembler()
    // pi-ai Responses enforces a minimum of 16. The split server applies the
    // one-token warmup limit itself. Keep all blocks out of the agent loop.
    const stream = this.ctx.llm.stream({
      ...header.config, messages, tools: header.tools, toolHistory: session.toolHistory(),
      sessionId: session.id, signal, purpose: 'decision-warmup', maxTokens: 16
    })
    for await (const chunk of stream) output.push(chunk)
    signal.throwIfAborted()
    console.info('[dsh-decision] warmup', JSON.stringify({
      session: session.id, trigger, finish: output.finish.kind, error: output.finish.failure?.code,
      elapsedMs: Math.round(performance.now() - started),
      input: output.usage?.inputTokens, cached: output.usage?.cacheReadTokens, output: output.usage?.outputTokens
    }))
  }
}
