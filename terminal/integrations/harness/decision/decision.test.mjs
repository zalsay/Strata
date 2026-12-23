import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { test } from 'node:test'
import { setImmediate, setTimeout } from 'node:timers/promises'
import { parse } from 'yaml'
import { Config as fileToolConfig } from '@deepseek-ai/dsh-tool-fs'
import { defineTool, projectToolSchema } from '@deepseek-ai/dsh-tools'
import { executeToolBatch, ToolExecutionPipeline, ToolStep } from '@deepseek-ai/dsh-tools/pipeline'
import { apply, attachDecisionLoop } from './agent-loop.mjs'
import { askJev, create4bClient, decisionModelRoute, taskBrief } from './magpie-jev.mjs'
import { attachToolPreview } from './tool-output.mjs'
import { apply as applyLocal } from './index.mjs'
import { Config as decisionConfig } from './provider-plugin.mjs'
import { BasicCompactionEngine } from '@deepseek-ai/dsh-compaction-basic'
import { TokenMeter } from '@deepseek-ai/dsh-token-meter'
import { toolPairingBalancedAfter } from '@deepseek-ai/dsh-compaction'
import AdaptiveCompaction, { planOverlap, warmPrefix } from './adaptive-compaction.mjs'
import { planCandidates } from './file-plan.mjs'
import DecisionPruner, { withDecisionRetention } from './decision-pruner.mjs'

const route = { provider: 'strata', model: 'test' }
const agent = id => ({
  model: { current: () => route },
  session: { header: { id }, requestHeader: () => ({ config: route }) }
})
const user = text => ({ source: { kind: 'user' }, content: [{ type: 'text', text }] })

function replayFixture() {
  const events = ['system/message', 'user/message', 'assistant/message', 'tool/result', 'assistant/message']
    .map((type, seq) => ({
      type, seq, data: { message: { content: [type === 'assistant/message' ? { type: 'tool-call' } : { type: 'text', text: 'data' }] } }
    }))
  return {
    surface: { nodes: events.map(event => event.seq), replaceGeneration: 0 },
    eventAt: seq => events[seq],
    deriveEventMessage: event => event.data.message,
    requestHeader: () => ({ config: route }),
    requestContext: () => ({ ...route, contextWindow: 64000 })
  }
}

test('overlap begins at half pressure, protects the head, the entire recent tool pair and the open call', () => {
  const session = replayFixture()
  const policy = {
    thresholdRatio: 0.8, retainRatio: 0.16, headroomTokens: 65536,
    modelPolicies: [{ ...route, headroomTokens: 8192, maxTokens: 8192 }]
  }
  const nodes = [1500, 18800, 500, 11000, 200].map((tokens, seq) => ({ seq, tokens }))
  const plan = totalTokens => planOverlap(session, { totalTokens, nodes }, policy)
  assert.equal(plan(31999), undefined)
  assert.deepEqual(plan(32000), { start: 1, end: 1, tokens: 18800, threshold: 51200 })
  nodes[1].tokens = 1000
  assert.equal(plan(45000), undefined)
  policy.modelPolicies[0].retainTokens = 32000
  assert.equal(plan(51200), undefined)
})

test('a long first reply can be summarized once the same-turn output covers the retained tail', () => {
  const session = replayFixture()
  const nodes = [790, 997, 15648, 268, 6527].map((tokens, seq) => ({ seq, tokens }))
  const policy = { thresholdRatio: 0.8, retainRatio: 0.16, headroomTokens: 8192, maxTokens: 8192, modelPolicies: [] }
  const measurement = { baseline: { kind: 'usage' }, totalTokens: 42443, nodes }
  const tail = session.eventAt(4).data
  tail.message.source = route
  tail.turn = 1
  tail.usage = { outputTokens: 10239 }
  assert.equal(planOverlap(session, measurement, policy), undefined)
  tail.usage.outputTokens = 10394
  assert.deepEqual(planOverlap(session, measurement, policy), { start: 1, end: 3, tokens: 16913, threshold: 51200 })
  tail.message.source = { ...route, provider: 'other' }
  assert.equal(planOverlap(session, measurement, policy), undefined)
  tail.message.source = route
  measurement.baseline.kind = 'estimated'
  assert.equal(planOverlap(session, measurement, policy), undefined)
})

test('warmup projects the rebuilt head and checkpoint without adding orphan calls or editing history', () => {
  const session = replayFixture()
  const original = session.eventAt(0).data.message
  const checkpoint = session.eventAt(1).data.message
  checkpoint.source = { kind: 'compact-checkpoint' }
  const head = { content: [{ type: 'text', text: 'updated' }] }
  const update = { message: head, intent: { surfaceOp: { op: 'replace', startSeq: 0, endSeq: 0 } } }
  assert.equal(warmPrefix(session, []), undefined)
  assert.deepEqual(warmPrefix(session, [update]), [head, checkpoint, session.eventAt(2).data.message, session.eventAt(3).data.message])
  assert.equal(session.eventAt(0).data.message, original)
  assert.equal(session.surface.nodes.length, 5)
})

function compactionFixture(t, options = {}) {
  const { ctx, hooks } = fixture()
  ctx.reflect = { provide() {} }
  ctx.sessionProjections = { register() {} }
  const session = replayFixture()
  const tools = [{ name: 'select_tool' }, { name: 'call_tool' }]
  session.header = {}
  session.requestHeader = () => ({ config: route, tools })
  ctx.tools = { getAll: () => tools }
  const nodes = [1500, 28800, 500, 21000, 200].map((tokens, seq) => ({ seq, tokens }))
  ctx.tokenMeter = { measure: () => ({ totalTokens: 52000, nodes }) }
  const engine = new AdaptiveCompaction(ctx, { headroomTokens: 8192, ...options })
  const main = { ...agent('main'), session }
  const signal = new AbortController().signal
  t.mock.method(console, 'info', () => {})
  return { main, engine, signal, hooks, emit: type => hooks['session/event'](session, { type }) }
}

test('a short native tool starts one summary before step end even at half pressure', async t => {
  const { main, engine, signal, hooks, emit } = compactionFixture(t)
  const nodes = [1500, 18000, 500, 11000, 200].map((tokens, seq) => ({ seq, tokens }))
  engine.ctx.tokenMeter.measure = () => ({ totalTokens: 32000, nodes })
  const release = Promise.withResolvers()
  const summary = t.mock.method(BasicCompactionEngine.prototype, 'summarize', () => release.promise)
  const commit = t.mock.method(BasicCompactionEngine.prototype, 'compactRegion', async () => ({}))
  const warm = t.mock.method(engine, 'warm', async () => {})
  t.mock.method(engine, 'compactPressure', async () => null)
  const run = name => hooks['tools/execute']({ agent: main, name, signal, definition: {} }, async () => ({}))
  await run('call_tool')
  assert.equal(summary.mock.callCount(), 0)
  await Promise.all([run('read'), run('read')])
  emit('step/end')
  release.resolve({})
  await engine.compactIfNeeded(main, 'pressure', signal)
  assert.equal(summary.mock.callCount(), 1)
  assert.equal(commit.mock.callCount(), 1)
  assert.equal(warm.mock.callCount(), 1)
})

test('a successful Decision selection triggers compaction even without another native tool', async t => {
  const { main, engine, signal, hooks, emit } = compactionFixture(t)
  const exec = { agent: main, name: 'select_tool', signal, definition: {} }
  const summary = t.mock.method(BasicCompactionEngine.prototype, 'summarize', async () => ({}))
  const commit = t.mock.method(BasicCompactionEngine.prototype, 'compactRegion', async () => ({}))
  t.mock.method(engine, 'warm', async () => {})
  t.mock.method(engine, 'compactPressure', async () => null)
  await hooks['tools/execute'](exec, async () => ({}))
  hooks['tools/result'](exec, { isError: true })
  assert.equal(summary.mock.callCount(), 0)
  hooks['tools/result'](exec, { isError: false })
  emit('step/end')
  await engine.compactIfNeeded(main, 'pressure', signal)
  assert.equal(summary.mock.callCount(), 1)
  assert.equal(commit.mock.callCount(), 1)
})

test('turn cancellation still discards a summary that outlives a short tool', async t => {
  const { main, engine, signal, emit } = compactionFixture(t)
  const release = Promise.withResolvers()
  const summary = t.mock.method(BasicCompactionEngine.prototype, 'summarize', () => release.promise)
  const commit = t.mock.method(BasicCompactionEngine.prototype, 'compactRegion', async () => ({}))
  const warm = t.mock.method(engine, 'warm', async () => {})
  const pending = engine.start(main, signal, 'tools')
  emit('step/end')
  emit('turn/end')
  release.resolve({})
  await pending
  assert.equal(summary.mock.callCount(), 1)
  assert.equal(commit.mock.callCount(), 0)
  assert.equal(warm.mock.callCount(), 0)
})

test('step end joins an in-flight summary and its warmup, even when the tool finishes during warmup', async t => {
  const { main, engine, signal, emit } = compactionFixture(t)
  const started = Promise.withResolvers()
  const release = Promise.withResolvers()
  t.mock.method(BasicCompactionEngine.prototype, 'summarize', async () => ({}))
  t.mock.method(BasicCompactionEngine.prototype, 'compactRegion', async () => ({}))
  const pressure = t.mock.method(engine, 'compactPressure', async () => null)
  t.mock.method(engine, 'warm', async (_agent, _header, abort) => {
    started.resolve(abort)
    await release.promise
  })
  const pending = engine.start(main, signal, 'tools')
  const abort = await started.promise
  emit('step/end')
  const next = engine.compactIfNeeded(main, 'pressure', signal)
  await setImmediate()
  assert.equal(abort.aborted, false)
  assert.equal(pressure.mock.callCount(), 0)
  release.resolve()
  await Promise.all([pending, next])
  assert.equal(pressure.mock.callCount(), 1)
})

test('a successful pressure pass warms once, and a failed warmup preserves its committed result', async t => {
  const { main, engine, signal } = compactionFixture(t)
  const result = { shadowedSeqs: [1] }
  const pressure = t.mock.method(engine, 'compactPressure', async () => result)
  const warm = t.mock.method(engine, 'warm', async () => { throw new Error('offline') })
  assert.equal(await engine.compactIfNeeded(main, 'pressure', signal), result)
  assert.equal(warm.mock.callCount(), 1)
  assert.equal(warm.mock.calls[0].arguments[3], 'pressure')
  pressure.mock.mockImplementation(async () => null)
  assert.equal(await engine.compactIfNeeded(main, 'pressure', signal), null)
  assert.equal(warm.mock.callCount(), 1)
})

test('large completed writes become path receipts while failed and mixed calls keep their history', async t => {
  const { main, engine, signal } = compactionFixture(t)
  const { session } = main
  const meter = new TokenMeter(engine.ctx)
  engine.ctx.tokenMeter = meter
  const source = { kind: 'model', ...route }
  const code = 'file line\n'.repeat(1000)
  const call = { type: 'tool-call', id: 'write-1', name: 'call_tool',
    arguments: JSON.stringify({ name: 'write', arguments: { file_path: 'relative.py', content: code } }) }
  const modelMessage = { role: 'assistant', source, content: [{ type: 'text', text: '这里保留部署说明。' }, call] }
  const toolMessage = { role: 'tool', toolCallId: call.id, content: [{ type: 'text', text: 'Updated file' }] }
  const result = { message: toolMessage, turn: 1, step: 1, meta: { path: '/workspace/relative.py' } }
  const events = [
    { type: 'assistant/message', seq: 0, data: { message: modelMessage, turn: 1, step: 1 } },
    { type: 'tool/result', seq: 1, data: result }
  ]
  session.surface.nodes = [0, 1]
  session.eventAt = seq => events[seq]
  session.append = t.mock.fn(batch => {
    for (const [type, data, intent] of batch) events.push({ type, seq: events.length, data, ...intent })
    session.surface.nodes = [3]
    session.surface.replaceGeneration++
  })
  t.mock.method(engine, 'compactPressure', async () => null)
  toolMessage.isError = true
  await engine.compactIfNeeded(main, 'pressure', signal)
  toolMessage.isError = false
  modelMessage.content.push({ ...call, id: 'another' })
  await engine.compactIfNeeded(main, 'pressure', signal)
  modelMessage.content.pop()
  assert.equal(session.append.mock.callCount(), 0)
  await engine.compactIfNeeded(main, 'pressure', signal)
  await engine.compactIfNeeded(main, 'pressure', signal)
  assert.equal(session.append.mock.callCount(), 1)
  const [, , prune, reference] = events
  assert.equal(prune.type, 'compaction/prune')
  assert.deepEqual(prune.data, {
    shadowedRange: { start: 0, end: 1 },
    shadowedSeqs: [0, 1],
    shadowedTokenCount: meter.estimateMessage(modelMessage) + meter.estimateMessage(toolMessage)
  })
  assert.deepEqual(reference.surfaceOp, { op: 'replace', startSeq: 0, endSeq: 1 })
  assert.deepEqual(reference.sourceEventSeqs, [0, 1])
  const visible = reference.data.content.map(block => block.text).join('\n')
  assert.match(visible, /"\/workspace\/relative.py"/)
  assert.match(visible, /这里保留部署说明/)
  assert.doesNotMatch(visible, /file line/)
  assert.ok(JSON.parse(call.arguments).arguments.content === code)
  assert.ok(toolPairingBalancedAfter(session, reference.seq))
})

test('file planning filters secrets, file text, paths and fenced or inline code locally', () => {
  const conclusion = '最终采用文件事件通知。'
  const file = '下一步需要测试写入的正文。'
  const text = [
    conclusion, '验证 API_KEY=example。', '请检查 /tmp/settings。', '必须保留 https://example.org。',
    '~~~', '必须保留这个函数的原文。', '~~~', 'const x = use(data)', file, conclusion
  ].join('\n')
  const messages = [{ content: [{ type: 'text', text: '用户需要完整结果。' }, { type: 'reasoning', text }] }]
  assert.deepEqual(planCandidates(messages, JSON.stringify({ content: file })), [conclusion])
})

function planFixture(t, enabled = true) {
  const { main, engine, signal, hooks } = compactionFixture(t, { jevFilePlans: { strata: enabled } })
  const { session } = main
  const source = { kind: 'model', ...route }
  const plan = '最终采用文件事件通知。\n下一步需要测试并发写入。\n用户要求仅在本地验证。'
  const reasoning = { type: 'reasoning', text: plan + '\n~~~\n' + 'draft\n'.repeat(1000) + '~~~' }
  const select = { type: 'tool-call', name: 'select_tool', id: 's', arguments: '{}' }
  const write = { type: 'tool-call', name: 'call_tool', id: 'w',
    arguments: JSON.stringify({ name: 'write', arguments: { content: 'body\n'.repeat(1000) } }) }
  const assistant = (step, content) => ({ type: 'assistant/message', data: {
    turn: 1, step, message: { role: 'assistant', source, content }
  } })
  const result = (step, toolCallId, text) => ({ type: 'tool/result', data: {
    turn: 1, step, message: { role: 'tool', toolCallId, content: [{ type: 'text', text }] }
  } })
  const events = [
    assistant(1, [reasoning, select]), result(1, 's', 'loaded\n[{"name":"write"}]'),
    { type: 'user/message', data: { source: { kind: 'decision-advice' } } },
    assistant(2, [write]), result(2, 'w', 'OK')
  ].map((e, seq) => ({ ...e, seq }))
  events[4].data.meta = { path: '/workspace/saved.txt' }
  session.surface.nodes = [0, 1, 2, 3]
  session.eventAt = seq => events[seq]
  session.append = t.mock.fn()
  engine.ctx.tokenMeter = new TokenMeter(engine.ctx)
  engine.ctx.get = () => ({ resolve: async () => ({ value: 'test' }) })
  t.mock.method(engine, 'start', () => {})
  t.mock.method(engine, 'compactPressure', async () => null)
  const start = () => hooks['tools/execute'](
    { agent: main, name: 'write', callId: 'w', definition: {}, signal }, async () => 'started')
  const finish = () => {
    session.surface.nodes.push(4)
    return engine.compactIfNeeded(main, 'pressure', signal)
  }
  return { session, events, start, finish, hooks, engine }
}

function planReply(id = 's1', confidence = 0.93) {
  const choice = choice => ({ type: 'choice', confidence, choice })
  return Response.json({ model: 'typesafe/jev-1.16-20261216', answers: {
    decision: choice(id), pending: choice('s2'), constraint: choice('s3')
  } })
}

test('Jev overlaps the file operation and commits two priced pairs with the hint between them', async t => {
  const { session, start, finish, engine } = planFixture(t)
  const reply = Promise.withResolvers()
  const fetch = t.mock.method(globalThis, 'fetch', () => reply.promise)
  assert.equal(await start(), 'started')
  const body = JSON.parse(fetch.mock.calls[0].arguments[1].body)
  assert.equal(body.model, 'openrouter/typesafe/jev-1.16')
  assert.doesNotMatch(body.state, /draft|body|saved.txt/)
  const finished = finish()
  assert.equal(session.append.mock.callCount(), 0)
  reply.resolve(planReply())
  await finished
  const batch = session.append.mock.calls[0].arguments[0]
  assert.deepEqual(batch.map(([type]) => type), ['compaction/prune', 'user/message', 'compaction/prune', 'user/message'])
  assert.deepEqual(batch[0][1].shadowedSeqs, [0, 1])
  assert.deepEqual(batch[2][1].shadowedSeqs, [3, 4])
  assert.match(batch[1][1].content[0].text, /文件事件通知.*\n.*并发写入.*\n.*本地验证/)
  assert.match(batch[3][1].content[0].text, /saved.txt/)
  assert.doesNotMatch(JSON.stringify(batch), /draft|body/)
  assert.equal(engine.filePlans.size, 0)
})

test('a long plan on the write itself can accompany a short edit without replacing earlier history', async t => {
  const { start, session, events, finish } = planFixture(t)
  t.mock.method(globalThis, 'fetch', async () => planReply())
  events[2].data.source.kind = 'user'
  const output = events[3].data.message.content
  output[0].arguments = JSON.stringify({ name: 'write', arguments: { content: 'short' } })
  output.unshift(events[0].data.message.content[0])
  await start()
  await finish()
  const batch = session.append.mock.calls[0].arguments[0]
  assert.equal(batch.length, 2)
  assert.deepEqual(batch[0][1].shadowedSeqs, [3, 4])
  assert.match(batch[1][1].content[0].text, /先前规划摘录/)
})

test('unavailable or untrusted Jev selections retain the preceding planning step', async t => {
  const fetch = t.mock.method(globalThis, 'fetch')
  for (const answer of [() => planReply('s1', 0.4), () => planReply('unknown'),
    () => new Response(null, { status: 502 }), () => { throw new DOMException('timed out', 'TimeoutError') }]) {
    fetch.mock.mockImplementation(answer)
    const { start, finish, session } = planFixture(t)
    await start()
    await finish()
    const batch = session.append.mock.calls[0].arguments[0]
    assert.equal(batch.length, 2)
    assert.deepEqual(batch[0][1].shadowedSeqs, [3, 4])
  }
})

test('file planning honors opt-in, user interruptions, failed writes and live cancellation', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => planReply())
  const off = planFixture(t, false)
  await off.start()
  const interrupted = planFixture(t)
  interrupted.events[2].data.source.kind = 'user'
  await interrupted.start()
  const mismatch = planFixture(t)
  mismatch.events[1].data.message.content[0].text = 'loaded\n[{"name":"read"}]'
  await mismatch.start()
  assert.equal(fetch.mock.callCount(), 0)
  const failure = planFixture(t)
  await failure.start()
  failure.events[4].data.message.isError = true
  await failure.finish()
  assert.equal(failure.session.append.mock.callCount(), 0)
  const cancelled = planFixture(t)
  await cancelled.start()
  const finish = cancelled.finish()
  cancelled.hooks['loader/volatile-update']()
  await finish
  assert.equal(cancelled.session.append.mock.callCount(), 0)
  assert.equal(cancelled.engine.filePlans.size, 0)
})

test('Decision retention is scoped to a single pressure check, including across awaits', async () => {
  const session = replayFixture()
  const other = replayFixture()
  const pruner = Object.create(DecisionPruner.prototype)
  pruner.config = { thresholdChars: 8192 }
  let reads = 0
  for (const target of [session, other]) {
    const eventAt = target.eventAt
    target.eventAt = seq => { reads++; return eventAt(seq) }
  }
  await withDecisionRetention(session, async () => {
    await setImmediate()
    assert.deepEqual(pruner.pruneSession(session), { pruned: [], charsRemoved: 0 })
    assert.equal(reads, 0)
    pruner.pruneSession(other)
    assert.equal(reads, 5)
  })
  pruner.pruneSession(session)
  assert.equal(reads, 10)
})

function fixture() {
  const hooks = {}
  const saved = []
  const ctx = {
    on(event, handler) { hooks[event] = handler },
    effect(setup) { setup() },
    get() { return {} },
    logger: { info() {}, warn() {} },
    spillStore: {
      async saveText({ content }) {
        saved.push(content)
        return { locator: 'original.txt', retrievalHint: 'read original.txt' }
      }
    }
  }
  return { ctx, hooks, saved }
}

test('only a short, filtered, opted-in task reaches Jev', () => {
  const brief = text => taskBrief(user(text), '[Jev]')
  assert.equal(brief('plain text'), '')
  assert.equal(brief('[Jev] token=example'), '')
  assert.equal(brief('[Jev] 密码：示例'), '')
  assert.doesNotMatch(brief('[jev] inspect /var/tmp/log https://example.org'), /var|example/)
  assert.equal(Array.from(brief('[Jev] ' + '文'.repeat(400))).length, 320)
})

test('legacy single-route config remains restricted to its original Strata model', () => {
  for (const provider of ['gy', 'magpie', 'strata-780m', 'STRATA', '', undefined]) {
    const { ctx, hooks } = fixture()
    for (const backend of ['jev', 'local-4b', 'magpie-4b', 'local']) {
      const install = backend === 'local' ? applyLocal : apply
      install(ctx, { ...route, provider, backend, testPrefix: '[Jev]', toolSelection: true })
    }
    assert.deepEqual(hooks, {})
  }
})

test('a low-confidence route is ignored and an uncertain focus preserves full text', async t => {
  const route = { type: 'choice', choice: 'inspect', confidence: 0.3 }
  t.mock.method(globalThis, 'fetch', async () => Response.json({
    model: 'typesafe/jev-1.16', answers: { route }
  }))
  const credentials = { resolve: async () => ({ value: 'example' }) }
  const ask = () => askJev(credentials, 'inspect', new AbortController().signal)
  assert.equal(await ask(), undefined)
  route.confidence = 0.9
  assert.deepEqual(await ask(), { route: 'inspect', focus: 'exact', verify: false })
})

test('cancelled decisions stay isolated and advice is delivered once', async () => {
  const { ctx, hooks } = fixture()
  const pending = []
  const policy = attachDecisionLoop(ctx, route, (_, task, signal) => {
    const request = Promise.withResolvers()
    pending.push({ ...request, signal })
    return request.promise
  })
  const first = agent('first')
  const second = agent('second')
  const cancel = new AbortController()
  async function step(agent, text, signal = new AbortController().signal) {
    const messages = text ? [user(text)] : []
    const result = await hooks['agent/pre-step'](
      { agent, turn: 1, messages, signal, modelSelection: route },
      async () => ({ kind: 'enter', messages })
    )
    return result.messages
  }

  await step(first, '[Jev] inspect', cancel.signal)
  await step(second, '[Jev] inspect')
  cancel.abort()
  assert.equal(pending[0].signal.aborted, true)
  const decision = { route: 'inspect', focus: 'diagnostic' }
  for (const request of pending) request.resolve(decision)
  await Promise.all(pending.map(request => request.promise))
  assert.equal(policy(first.session), undefined)
  assert.equal(policy(second.session), decision)
  assert.equal((await step(second))[0].source.kind, 'decision-advice')
  assert.deepEqual(await step(second), [])

  const exec = { agent: second, name: 'read', arguments: {}, signal: new AbortController().signal }
  hooks['tools/result'](exec, { isError: true })
  hooks['tools/result'](exec, { isError: true })
  assert.match((await step(second))[0].content[0].text, /连续失败/)
  assert.deepEqual(await step(second), [])
  hooks['session/event'](second.session, { type: 'turn/end' })
  assert.equal(policy(second.session), undefined)
})

function localLoop(config = {}) {
  const { ctx, hooks } = fixture()
  const credentials = []
  ctx.get = () => ({
    async resolve(key) {
      credentials.push(key)
      return { value: 'example' }
    }
  })
  const policy = attachDecisionLoop(ctx, { ...route, backend: 'local-4b', testPrefix: '[Jev]', ...config })
  async function step(agent, text, modelSelection = route) {
    const messages = text ? [user(text)] : []
    const result = await hooks['agent/pre-step'](
      { agent, turn: 1, messages, signal: new AbortController().signal, modelSelection },
      async () => ({ kind: 'enter', messages })
    )
    return result.messages
  }
  return { step, policy, credentials }
}

function verdict(model = 'chinese-decision-4b', confidence = 0.9, choice = 'diagnostic') {
  return Response.json({ model, answers: {
    route: { type: 'choice', choice, confidence }
  } })
}

test('direct local tasks need no credential and only a leading [Jev] opts into Magpie', async t => {
  const { step, policy, credentials } = localLoop()
  const calls = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push({ url, init, body: JSON.parse(init.body) })
    if (url.includes(':3425/')) return verdict('typesafe/jev-1.16', 0.9, 'inspect')
    if (JSON.parse(init.body).state === '修改并验证') return verdict(undefined, 0.9, 'change')
    return verdict()
  })
  const main = agent('local')
  const child = agent('child')
  child.session.header.delegationDepth = 1
  await step(child, '检查报错')
  await step(main, '检查报错', { ...route, model: 'other' })
  await step(main, 'password=example')
  await step(main, '[Jev] 密码：示例')
  assert.equal(calls.length, 0)
  await step(main, '检查 /tmp/a 的报错，内容包括 [Jev]')
  await setImmediate()
  assert.equal(calls.length, 1)
  assert.equal(calls[0].url, 'http://127.0.0.1:18198/v1/decisions')
  assert.equal(calls[0].body.model, 'chinese-decision-4b')
  assert.deepEqual(Object.keys(calls[0].body.questions), ['route'])
  assert.doesNotMatch(calls[0].body.state, /tmp/)
  assert.equal(calls[0].init.redirect, 'error')
  assert.equal(new Headers(calls[0].init.headers).has('authorization'), false)
  assert.deepEqual(credentials, [])
  assert.equal(policy(main.session).focus, 'diagnostic')
  assert.match((await step(main))[0].content[0].text, /定位原因/)
  assert.deepEqual(await step(main), [])
  await step(main, '检查错误，逐行保留原文')
  await setImmediate()
  assert.equal(policy(main.session).focus, 'exact')
  await step(main, '[jev] 检查错误')
  await setImmediate()
  assert.equal(calls[2].url, 'http://127.0.0.1:3425/v1/decisions')
  assert.equal(calls[2].body.state, '检查错误')
  assert.deepEqual(credentials, ['MAGPIE_DSH_JEV_KEY'])
  assert.equal(policy(main.session).route, 'inspect')
  await step(main, '修改并验证')
  await setImmediate()
  assert.match((await step(main))[0].content[0].text, /验证结果/)
})

test('a busy or timed out local model never delays a step or retries through Jev', async t => {
  const { step, policy, credentials } = localLoop({ localTimeoutMs: 20, testPrefix: '' })
  let signal
  const fetch = t.mock.method(globalThis, 'fetch', (url, init) => {
    signal = init.signal
    return new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), { once: true })
    })
  })
  const first = agent('first')
  const second = agent('second')
  await step(first, 'inspect')
  await step(second, 'inspect')
  assert.equal(signal.aborted, false)
  assert.equal(fetch.mock.callCount(), 1)
  await setTimeout(40)
  assert.equal(signal.aborted, true)
  for (const item of [first, second]) {
    assert.equal(policy(item.session), undefined)
    assert.deepEqual(await step(item), [])
  }
  assert.deepEqual(credentials, [])
  assert.equal(fetch.mock.callCount(), 1)
})

test('local invalid or uncertain decisions preserve the default context', async t => {
  const { step, policy, credentials } = localLoop()
  const main = agent('main')
  const replies = [verdict('typesafe/jev-1.16'), verdict(undefined, 0.2), new Response(null, { status: 503 })]
  const fetch = t.mock.method(globalThis, 'fetch', async () => replies.shift())
  for (let i = 0; i < 3; i++) {
    await step(main, '查看日志')
    await setImmediate()
    assert.equal(policy(main.session), undefined)
    assert.deepEqual(await step(main), [])
  }
  assert.equal(fetch.mock.callCount(), 3)
  assert.deepEqual(credentials, [])
})

function readFixture(focus) {
  const { ctx, hooks, saved } = fixture()
  attachToolPreview(ctx, route, () => ({ focus }))
  const lines = Array.from({ length: 450 }, (_, index) => ({
    number: index + 1, text: index === 300 ? 'ERROR at line 301' : 'x'.repeat(40)
  }))
  const text = lines.map(line => line.text).join('\n')
  const result = {
    content: [{ type: 'text', text }],
    value: { lines, offset: 1, totalLines: lines.length }
  }
  const accept = { kind: 'accept' }
  const read = args => hooks['tools/post-execute'](
    { name: 'read', agent: agent('read'), arguments: args, signal: new AbortController().signal },
    result, async () => accept
  )
  return { ctx, read, saved, text, accept }
}

test('implicit and explicit read defaults page the same lines and save the original', async () => {
  const { read, saved, text, accept } = readFixture('summary')
  const page = await read({})
  assert.deepEqual((await read({ offset: 1, limit: fileToolConfig({}).readLimit })).value, page.value)
  assert.equal(page.value.offset, 1)
  assert.ok(page.value.lines.length > 0 && page.value.lines.length <= 120)
  const next = page.value.lines.length + 1
  assert.ok(page.additionalContexts[0].content[0].text.includes('offset=' + next + '，'))
  assert.equal(await read({ offset: next }), accept)
  assert.equal(await read({ limit: 50 }), accept)
  assert.deepEqual(saved, [text, text])
})

test('diagnostic pages include the first match, exact requests and failed saves keep the original', async () => {
  const { ctx, read, accept } = readFixture('diagnostic')
  const page = await read({})
  assert.ok(page.value.lines.some(line => line.number === 301))
  assert.equal(page.value.offset, page.value.lines[0].number)
  ctx.spillStore.saveText = async () => { throw new Error('disk full') }
  assert.equal(await read({}), accept)
  const exact = readFixture('exact')
  assert.equal(await exact.read({}), exact.accept)
  assert.deepEqual(exact.saved, [])
})

test('the local scorer selects a diagnostic excerpt from a long command result', async t => {
  const { ctx, hooks, saved } = fixture()
  applyLocal(ctx, { ...route, backend: 'local' })
  t.mock.method(globalThis, 'fetch', async () => Response.json({
    model: 'dsh-decision-0.8b',
    completion_probabilities: [{ top_logprobs: [{ token: 'A', logprob: -8 }, { token: 'B', logprob: 0 }] }]
  }))
  const exec = {
    name: 'bash', agent: agent('local'), arguments: { description: 'find failure' },
    signal: new AbortController().signal
  }
  const gap = 'x'.repeat(3500)
  const text = gap + ' ERROR one ' + gap + ' ERROR two ' + gap
  const result = await hooks['tools/post-execute'](exec, { content: [{ type: 'text', text }] },
    async () => ({ kind: 'accept' }))
  assert.match(result.content[0].text, /ERROR two/)
  assert.doesNotMatch(result.content[0].text, /ERROR one/)
  assert.deepEqual(saved, [text])
})

function toolsFixture(t, respond, config = {}) {
  const { ctx, hooks, saved } = fixture()
  const main = agent('main')
  const calls = []
  const accept = { kind: 'accept' }
  const events = []
  t.mock.method(console, 'info', (tag, value) => {
    if (tag === '[dsh-decision] tool') events.push(JSON.parse(value))
  })
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const body = JSON.parse(init.body)
    calls.push({ url, body })
    if (body.questions.route) return verdict(undefined, 0.12)
    return respond(body, init.signal)
  })
  attachDecisionLoop(ctx, { ...route, backend: 'local-4b', toolDecisions: true, ...config })
  async function begin(text) {
    const messages = [user(text)]
    await hooks['agent/pre-step']({
      agent: main, turn: 1, messages, signal: new AbortController().signal, modelSelection: route
    }, async () => ({ kind: 'enter', messages }))
    await setImmediate()
  }
  function run(name, text, options = {}) {
    const exec = { agent: main, name, signal: new AbortController().signal, ...options.exec }
    const result = { content: [{ type: 'text', text }], ...options.result }
    return hooks['tools/post-execute'](exec, result, async () => options.decision ?? accept)
  }
  return { ctx, hooks, main, calls, events, run, begin, saved, accept }
}

function toolVerdict(choice, confidence = 0.91, model = 'chinese-decision-4b') {
  return Response.json({ model, answers: { tool: { type: 'choice', choice, confidence } } })
}

test('the Web profile routes ordinary and formerly prefixed tasks through the Decision group', async t => {
  const patch = parse(await readFile(new URL('./cordis.patch.yml', import.meta.url), 'utf8'))
  const config = decisionConfig(patch.find(row => row.id === 'agent-decision-providers').config)
  const { step, policy, credentials } = localLoop({ ...config, providers: config.providers.get() })
  const main = agent('gateway')
  const models = []
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    models.push(JSON.parse(init.body).model)
    return verdict('jev-1.16')
  })
  for (const text of ['检查日志', '[Jev] 检查日志']) {
    await step(main, text)
    await setImmediate()
    assert.equal(policy(main.session)?.focus, 'diagnostic')
  }
  assert.deepEqual(models, ['group/decision', 'group/decision'])
  assert.deepEqual(credentials, ['MAGPIE_DSH_DECISION_KEY', 'MAGPIE_DSH_DECISION_KEY'])
})

test('Magpie scopes Decision and explicit Jev calls to separate credentials on Strata', async t => {
  const { step, policy, credentials } = localLoop({ backend: 'magpie-4b' })
  const main = agent('gateway')
  const models = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, 'http://127.0.0.1:3425/v1/decisions')
    assert.equal(new Headers(init.headers).get('authorization'), 'Bearer example')
    assert.equal(init.redirect, 'error')
    const { model } = JSON.parse(init.body)
    models.push(model)
    return model.startsWith('openrouter/') ? verdict('typesafe/jev-1.16', 0.9, 'inspect') : verdict()
  })
  await step(main, '检查日志')
  await setImmediate()
  assert.equal(policy(main.session).focus, 'diagnostic')
  await step(main, '[Jev] 检查日志')
  await setImmediate()
  assert.equal(policy(main.session).route, 'inspect')
  main.model.current = () => ({ ...route, provider: 'gy' })
  await step(main, '检查日志')
  await step(main, '[Jev] 检查日志')
  assert.deepEqual(models, ['llamacpp-decision/chinese-decision-4b', 'openrouter/typesafe/jev-1.16'])
  assert.deepEqual(credentials, ['MAGPIE_DSH_DECISION_KEY', 'MAGPIE_DSH_JEV_KEY'])
})

test('Magpie tool scoring re-resolves the key and never retries another route', async t => {
  const keys = ['first', 'second', undefined, 'last']
  const client = create4bClient('magpie-4b', {
    async resolve(ref) {
      assert.equal(ref, 'MAGPIE_DSH_DECISION_KEY')
      return { value: keys.shift() }
    }
  })
  const seen = []
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, 'http://127.0.0.1:3425/v1/decisions')
    assert.equal(JSON.parse(init.body).model, 'llamacpp-decision/chinese-decision-4b')
    seen.push(new Headers(init.headers).get('authorization'))
    if (seen.length === 3) return new Response(null, { status: 403 })
    return toolVerdict(seen.length === 1 ? 'read' : 'full')
  })
  const ask = criteria => client.tool('读取日志', { instructions: '选择', criteria }, new AbortController().signal)
  assert.equal((await ask({ read: '读取', none: '无' })).mode, 'read')
  assert.equal((await ask({ full: '完整', summary: '摘要' })).mode, 'full')
  await assert.rejects(ask({ read: '读取', none: '无' }), /missing credential/)
  await assert.rejects(ask({ read: '读取', none: '无' }), /HTTP 403/)
  assert.deepEqual(seen, ['Bearer first', 'Bearer second', 'Bearer last'])
})

test('Magpie groups accept member IDs but still require a valid decision from the offered choices', async t => {
  const config = { decisionProvider: 'group', decisionModel: 'decision' }
  const client = create4bClient('magpie-4b', {
    resolve: async ref => ({ value: ref })
  }, provider => decisionModelRoute(config, provider))
  const replies = [
    verdict('typesafe/jev-1.16-20261216'),
    toolVerdict('read', 1, 'jev-1.16'),
    toolVerdict('write', 1, 'jev-1.16'),
    toolVerdict('read', 1, ''),
  ]
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    assert.equal(JSON.parse(init.body).model, 'group/decision')
    return replies.shift()
  })
  const signal = new AbortController().signal
  const question = { instructions: '选择工具', criteria: { read: '读取', none: '无' } }
  const select = () => client.tool('读取日志', question, signal, 'gy')
  assert.equal((await client.task('检查报错', signal, 'strata')).focus, 'diagnostic')
  assert.deepEqual(await select(), { mode: 'read', confidence: 1 })
  assert.equal(await select(), undefined)
  assert.equal(await select(), undefined)
})

test('Decision requests use the configured provider and per-main-provider model', async t => {
  const config = {
    decisionProvider: 'llamacpp-decision',
    decisionModel: 'default-decision',
    decisionModels: { gy: 'gy-decision' }
  }
  const client = create4bClient('magpie-4b', {
    resolve: async ref => ({ value: ref })
  }, provider => decisionModelRoute(config, provider))
  const requests = []
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    const body = JSON.parse(init.body)
    requests.push(body)
    return verdict('gy-decision')
  })
  const answer = await client.task('inspect', new AbortController().signal, 'gy')
  assert.equal(answer.route, 'inspect')
  assert.equal(requests[0].model, 'llamacpp-decision/gy-decision')
  assert.equal(decisionModelRoute(config, 'strata').model, 'default-decision')
  assert.equal(await client.task('inspect', new AbortController().signal, 'strata'), undefined)
})

test('Decision config keeps defaults and accepts per-provider model overrides', () => {
  const parsed = decisionConfig({ providers: { strata: true } })
  assert.equal(parsed.decisionProvider.get(), 'llamacpp-decision')
  assert.equal(parsed.decisionModel.get(), 'chinese-decision-4b')
  assert.deepEqual(parsed.decisionModels.get(), {})
  const configured = decisionConfig({
    providers: { strata: true },
    decisionProvider: 'custom-decision',
    decisionModel: 'default-model',
    decisionModels: { strata: 'strata-model' }
  })
  assert.equal(configured.decisionProvider.get(), 'custom-decision')
  assert.equal(configured.decisionModel.get(), 'default-model')
  assert.deepEqual(configured.decisionModels.get(), { strata: 'strata-model' })
})

function selectionFixture(t, respond, config = {}) {
  const { ctx, hooks } = fixture()
  const main = agent('main')
  const executed = []
  const available = ['read', 'bash', 'job_list', 'job_output', 'custom'].map(name => defineTool({
    name, description: name,
    parameters: { path: { type: 'string', required: true } },
    isConcurrencySafe: () => name === 'read',
    presentCall: args => ({ title: name, path: args.path }),
    presentResult: (_args, result) => result.meta,
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
      presentationMeta: () => ({ name })
    },
    async execute(args, exec) {
      executed.push([exec.name, exec.callId, args])
      if (name === 'custom') {
        exec.deferContext(user('extra'))
        exec.concludeTurn()
      }
      return 'native result'
    }
  }))
  const calls = []
  let registry
  ctx.tools = {
    checkGuards() {},
    setHosts(hosts) {
      registry = hosts
      hosts.include({
        get: name => available.find(tool => tool.name === name),
        getAll: () => available
      })
    }
  }
  ctx.waterfall = (_scope, event, ...args) => hooks[event] ? hooks[event](...args) : args.at(-1)()
  ctx.events = { dispatch: (_mode, [, event]) => hooks[event] ? [hooks[event]] : [] }
  t.mock.method(console, 'info', () => {})
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, 'http://127.0.0.1:18198/v1/decisions')
    const body = JSON.parse(init.body)
    calls.push(body)
    return respond(body.questions.tool.criteria, init.signal)
  })
  apply(ctx, { ...route, backend: 'local-4b', toolSelection: true, toolDecisions: true, ...config })
  const names = (target = main) => registry.getAll(target).map(tool => tool.name)
  const selector = registry.get('select_tool', main)
  const exec = { name: 'select_tool', agent: main, signal: new AbortController().signal }
  const assemble = async (scope = main) => {
    const toolStep = ToolStep.capture(registry, scope)
    const sections = ['policy', 'tool:jobs', 'tool:read', 'tool:bash'].map(name => ({ name, text: name + ' instructions' }))
    const assembly = { sections }
    const result = await hooks['system-prompt/assemble'](assembly, { scope, toolStep }, async () => assembly)
    return { toolStep, sections: result.sections.filter(section => !section.retire) }
  }
  async function select(intent, step) {
    const { toolStep } = step ?? await assemble()
    return selector.execute({ intent }, { ...exec, toolStep })
  }
  const pipeline = new ToolExecutionPipeline(ctx, {
    get(name, scope, step) {
      const tool = registry.get(name, scope)
      if (tool && step.declares(tool)) return tool
    }
  })
  async function call(name, args, step) {
    const { toolStep } = step ?? await assemble()
    const block = { id: 'example', name: 'call_tool', arguments: JSON.stringify({ name, arguments: args }) }
    const batch = await executeToolBatch({ agent: toolStep.agent, signal: exec.signal, calls: [block], toolStep }, pipeline)
    return batch.results[0].result
  }
  return { available, calls, exec, hooks, main, names, registry, select, assemble, call, executed, ctx }
}

const fixedTools = ['select_tool', 'call_tool']

test('only direct enabled Strata maintenance calls carry the cache hint', t => {
  const providers = { strata: true, gy: true }
  const { hooks } = selectionFixture(t, () => toolVerdict('read'), { providers })
  function purpose(provider, purpose) {
    const headers = new Headers()
    const result = hooks['llm-pi-ai/request-headers']({ provider, model: 'test', purpose }, headers, () => headers)
    return result.get('X-Strata-Purpose')
  }
  assert.equal(purpose('strata', 'compaction'), 'compaction')
  assert.equal(purpose('strata', 'decision-warmup'), 'decision-warmup')
  assert.equal(purpose('strata', undefined), null)
  assert.equal(purpose('gy', 'compaction'), null)
  providers.strata = false
  assert.equal(purpose('strata', 'compaction'), null)
})

test('call_tool recovers one redundant envelope or a unique selected schema through native dispatch', async t => {
  const picks = ['read', 'bash']
  const { select, call, executed, ctx } = selectionFixture(t, criteria =>
    toolVerdict('read' in criteria ? picks.shift() : 'full'))
  const args = { path: 'file' }
  const wrapped = { name: 'read', arguments: args }
  assert.equal((await call(undefined, wrapped)).isError, true)
  assert.match(await select('读取文件'), /name="read".*path/)
  for (const [name, payload] of [
    [undefined, args], [undefined, wrapped], ['call_tool', wrapped], ['read', wrapped], ['read', JSON.stringify(args)]
  ]) {
    assert.equal((await call(name, payload)).isError, false)
  }
  assert.deepEqual(executed, Array(5).fill(['read', 'example', args]))
  assert.equal((await call('read', '{bad JSON')).isError, true)
  assert.equal((await call('call_tool', { ...wrapped, other: 'x' })).isError, true)
  assert.equal((await call('call_tool', { ...wrapped, name: 'bash' })).isError, true)
  await select('执行终端命令')
  assert.equal((await call(undefined, args)).isError, true)
  assert.equal((await call('bash', wrapped)).isError, true)
  ctx.tools.checkGuards = exec => exec.name === 'read' ? { reason: 'denied by guard' } : undefined
  assert.equal((await call('call_tool', wrapped)).error.message, 'denied by guard')
  assert.equal(executed.length, 5)
})

test('provider switches apply to all their models and revoke only their own tool choices', async t => {
  const providers = { strata: true }
  const { hooks, main, names, available, select, assemble, call } =
    selectionFixture(t, criteria => toolVerdict('read' in criteria ? 'read' : 'full'), { providers })
  const current = agent('other')
  const gy = { provider: 'gy', model: 'custom' }
  current.model.current = () => gy
  current.session.requestHeader = () => ({ config: gy })
  const native = available.map(tool => tool.name)
  assert.deepEqual(names(current), native)
  await select('读取文件')
  providers.gy = true
  hooks['loader/volatile-update']()
  assert.deepEqual(names(current), fixedTools)
  assert.equal((await call('read', { path: 'file' })).isError, false)
  const step = await assemble()
  providers.strata = false
  hooks['loader/volatile-update']()
  assert.deepEqual(names(main), native)
  assert.deepEqual(names(current), fixedTools)
  gy.model = 'another'
  assert.deepEqual(names(current), fixedTools)
  providers.strata = true
  hooks['loader/volatile-update']()
  await assert.rejects(select('读取文件', step), /已失效/)
  assert.equal((await call('read', { path: 'file' })).isError, true)
})

test('a provider switch cancels in-flight selection even when immediately re-enabled', async t => {
  const providers = { strata: true }
  const { hooks, select } = selectionFixture(t, async (_, signal) => {
    await setTimeout(1000, null, { signal })
    return toolVerdict('read')
  }, { providers })
  const pending = select('读取文件')
  await setImmediate()
  providers.strata = false
  hooks['loader/volatile-update']()
  providers.strata = true
  hooks['loader/volatile-update']()
  await assert.rejects(pending, /选择失败/)
})

test('switching between enabled providers or models invalidates stale headers and grants', async t => {
  const { hooks, main, select, assemble, call, executed } = selectionFixture(t,
    () => toolVerdict('read'), { providers: { strata: true, gy: true } })
  for (const next of [{ provider: 'gy', model: 'test' }, { provider: 'gy', model: 'second' }]) {
    await select('读取文件')
    const step = await assemble()
    main.model.current = () => next
    await assert.rejects(select('读取文件', step), /已失效/)
    hooks['session/event'](main.session, { type: 'model/selection', data: next })
    main.session.requestHeader = () => ({ config: next })
    await assert.rejects(select('读取文件', step), /已失效/)
    assert.equal((await call('read', { path: 'file' })).isError, true)
  }
  assert.deepEqual(executed, [])
})

test('disabling a provider cancels result scoring and skips explicit Jev', async t => {
  const providers = { strata: true }
  const { hooks, main, begin, run, calls, saved, accept } = toolsFixture(t, async (_, signal) => {
    await setTimeout(1000, null, { signal })
    return toolVerdict('summary')
  }, { providers, testPrefix: '[Jev]' })
  await begin('inspect')
  const pending = run('bash', 'x'.repeat(10000))
  await setImmediate()
  providers.strata = false
  hooks['loader/volatile-update']()
  assert.equal(await pending, accept)
  await begin('[Jev] inspect')
  assert.equal(await run('read', 'x'.repeat(10000)), accept)
  assert.equal(calls.length, 2)
  assert.deepEqual(saved, [])
})

test('pending advice follows only the original enabled provider and model', async () => {
  const providers = { strata: true, gy: true }
  const { ctx, hooks } = fixture()
  const main = agent('main')
  const gy = { provider: 'gy', model: 'other' }
  main.model.current = () => gy
  const policy = attachDecisionLoop(ctx, { providers }, async () => ({ route: 'inspect', focus: 'diagnostic' }))
  const step = messages => hooks['agent/pre-step']({
    agent: main, turn: 1, messages, signal: new AbortController().signal, modelSelection: gy
  }, async () => ({ kind: 'enter', messages }))
  await step([user('[Jev] inspect')])
  await setImmediate()
  assert.equal(policy(main.session).route, 'inspect')
  providers.strata = false
  hooks['loader/volatile-update']()
  assert.equal(policy(main.session).route, 'inspect')
  providers.gy = false
  hooks['loader/volatile-update']()
  providers.gy = true
  hooks['loader/volatile-update']()
  assert.equal(policy(main.session), undefined)
  assert.deepEqual((await step([])).messages, [])
})

test('selections append schemas and guidance while the tool prefix and system sections stay fixed', async t => {
  const picks = ['read', 'job_list', 'read']
  const { available, calls, exec, hooks, main, names, registry, select, assemble, executed } =
    selectionFixture(t, () => toolVerdict(picks.shift()))
  const prefix = () => JSON.stringify(registry.getAll(main).map(tool => projectToolSchema(tool, false)))
  const start = prefix()
  assert.deepEqual(names(), fixedTools)
  assert.equal(registry.get('read', main), undefined)
  const first = await assemble()
  const message = await select('读取 /tmp/sample.txt', first)
  assert.match(message, /tool:read instructions/)
  assert.doesNotMatch(message, /tool:bash/)
  assert.deepEqual(JSON.parse(message.split('\n')[1]), [projectToolSchema(available[0], false)])
  assert.doesNotMatch(calls[0].state, /sample/)
  assert.equal(registry.get('read', main), undefined)
  assert.equal(prefix(), start)
  await hooks['tools/post-execute'](exec, {}, async () => ({ kind: 'accept' }))
  assert.equal(calls.length, 1)
  const jobs = await select('查看后台作业')
  assert.deepEqual(JSON.parse(jobs.split('\n')[1]).map(tool => tool.name), ['job_list', 'job_output'])
  assert.equal(jobs.match(/tool:jobs instructions/g).length, 1)
  assert.equal(await select('读取文件'), message)
  assert.equal(prefix(), start)
  assert.deepEqual((await assemble()).sections, first.sections)
  assert.deepEqual(first.sections.map(s => s.name), ['policy'])
  assert.deepEqual(executed, [])
})

test('dispatch requires a previous step selection in this turn and the same live definition', async t => {
  const { available, calls, hooks, main, select, assemble, call, executed } =
    selectionFixture(t, criteria => toolVerdict('read' in criteria ? 'read' : 'full'))
  const args = { path: 'file' }
  const first = await assemble()
  await select('读取文件', first)
  assert.equal((await call('read', args, first)).isError, true)
  assert.equal((await call('read', args, await assemble(agent('other')))).isError, true)
  for (const name of ['bash', 'call_tool', 'select_tool']) assert.equal((await call(name, args)).isError, true)
  const count = calls.length
  const result = await call('read', args)
  assert.equal(result.isError, false)
  assert.deepEqual(result.content, [{ type: 'text', text: 'native result' }])
  assert.deepEqual(result.meta, { name: 'read' })
  assert.equal(calls.length, count + 1)
  assert.equal((await call('read', {})).isError, true)
  const step = await assemble()
  available[0] = { ...available[0] }
  assert.equal((await call('read', args, step)).isError, true)
  assert.equal((await call('read', args)).isError, true)
  await select('读取文件')
  hooks['session/event'](main.session, { type: 'turn/end' })
  assert.equal((await call('read', args)).isError, true)
  assert.deepEqual(executed, [['read', 'example', args]])
})

test('real tool permissions, approval identity and revalidation apply inside call_tool', async t => {
  const { ctx, hooks, available, select, call, executed } =
    selectionFixture(t, criteria => toolVerdict('bash' in criteria ? 'bash' : 'full'))
  const args = { path: 'script' }
  await select('执行终端命令')
  ctx.tools.checkGuards = exec => exec.name === 'bash' ? { reason: 'denied by guard' } : undefined
  assert.equal((await call('bash', args)).error.message, 'denied by guard')
  ctx.tools.checkGuards = () => undefined
  hooks['tools/pre-execute'] = (exec, next) => exec.name === 'bash' ? { kind: 'ask' } : next()
  const asked = []
  ctx.get = () => ({ request: async req => { asked.push(req.toolName); return 'rejected' } })
  assert.equal((await call('bash', args)).error.info.code, 'APPROVAL_REJECTED')
  assert.deepEqual(asked, ['bash'])
  ctx.get = () => ({ request: async () => {
    available[1] = { ...available[1] }
    return 'allowed-once'
  } })
  assert.equal((await call('bash', args)).isError, true)
  assert.deepEqual(executed, [])
})

test('call_tool delegates presentation and only parallelizes safe selected calls for that agent', async t => {
  const picks = ['read', 'bash']
  const { main, select, registry } = selectionFixture(t, () => toolVerdict(picks.shift()))
  const wrapper = registry.get('call_tool', main)
  const read = { name: 'read', arguments: { path: 'a' } }
  assert.equal(wrapper.isConcurrencySafe(read), false)
  await select('读取文件')
  await select('执行终端命令')
  assert.equal(wrapper.isConcurrencySafe(read), true)
  assert.equal(wrapper.isConcurrencySafe({ ...read, name: 'bash' }), false)
  assert.equal(registry.get('call_tool', agent('other')).isConcurrencySafe(read), false)
  assert.deepEqual(wrapper.presentCall(read), { title: 'read', path: 'a' })
  assert.deepEqual(wrapper.presentResult(read, { meta: { path: 'a' } }), { path: 'a' })
})

test('call_tool forwards deferred context and conclusion from the native operation', async t => {
  const { select, call } = selectionFixture(t, criteria =>
    toolVerdict(Object.keys(criteria).find(key => key.startsWith('extra_')) ?? 'full'))
  await select('自定义操作')
  const result = await call('custom', { path: 'test' })
  assert.equal(result.concludesTurn, true)
  assert.deepEqual(result.additionalContexts, [user('extra')])
})

test('switching providers cancels selection and restores the original root even with a stale header', async t => {
  const pending = Promise.withResolvers()
  const { available, calls, hooks, main, names, registry, select, assemble } = selectionFixture(t, (_, signal) => {
    signal.addEventListener('abort', () => pending.reject(signal.reason), { once: true })
    return pending.promise
  })
  const choosing = select('读取日志', await assemble())
  await setImmediate()
  const gy = { ...route, provider: 'gy' }
  main.model.current = () => gy
  hooks['session/event'](main.session, { type: 'model/selection', data: gy })
  await assert.rejects(choosing)
  assert.deepEqual(registry.getAll(main), available)
  assert.equal(registry.get('select_tool', main), undefined)
  await assert.rejects(select('再次查看'))
  main.model.current = () => route
  main.session.requestHeader = () => ({ config: gy })
  await assert.rejects(select('查看日志'))
  assert.equal(calls.length, 1)
  assert.deepEqual(names(), fixedTools)
  main.session.header.delegationDepth = 1
  assert.deepEqual(registry.getAll(main), available)
})

test('unknown choices, unavailable tools and timeouts never open the full registry', async t => {
  const picks = ['job_kill', 'none', 'custom']
  const { available, calls, names, select } = selectionFixture(t, async (criteria, signal) => {
    const pick = picks.shift()
    if (pick === 'custom') return toolVerdict(Object.keys(criteria).find(key => key.startsWith('extra_')))
    if (pick) return toolVerdict(pick)
    await setTimeout(80, undefined, { signal })
    return toolVerdict('bash')
  }, { localTimeoutMs: 6000, selectionTimeoutMs: 15 })
  await assert.rejects(select('password: example'))
  assert.equal(calls.length, 0)
  await assert.rejects(select('停止作业'))
  await select('未知操作')
  assert.deepEqual(names(), fixedTools)
  assert.match(await select('自定义操作'), /"name":"custom"/)
  assert.deepEqual(names(), fixedTools)
  await assert.rejects(select('查看进程'))
  assert.deepEqual(names(), fixedTools)
  available.length = 0
  assert.deepEqual(names(), [])
})

test('a different live provider skips tasks, explicit Jev, and tools even with a stale Strata header', async t => {
  const { main, calls, events, run, begin, saved, accept } = toolsFixture(t, () => toolVerdict('summary'), {
    testPrefix: '[Jev]'
  })
  main.model.current = () => ({ ...route, provider: 'gy' })
  await begin('inspect')
  await begin('[Jev] inspect')
  assert.equal(await run('bash', 'x'.repeat(16000)), accept)
  assert.deepEqual(calls, [])
  assert.deepEqual(events, [])
  assert.deepEqual(saved, [])
})

test('switching away from Strata cancels active and queued decisions and discards pending advice', async t => {
  const other = { ...route, provider: 'gy' }
  const { hooks, main, calls, run, begin, saved, accept } = toolsFixture(t, async (_, signal) => {
    await setTimeout(1000, null, { signal })
    return toolVerdict('summary')
  })
  await begin('inspect')
  const first = run('bash', 'x'.repeat(10000))
  const queued = run('grep', 'y'.repeat(11000))
  await setImmediate()
  main.model.current = () => other
  hooks['session/event'](main.session, { type: 'model/selection', data: other })
  assert.equal(await first, accept)
  assert.equal(await queued, accept)
  assert.equal(calls.length, 2)
  assert.deepEqual(saved, [])

  const { ctx, hooks: advice } = fixture()
  attachDecisionLoop(ctx, route, async () => ({ route: 'inspect', focus: 'diagnostic' }))
  main.model.current = () => route
  const step = messages => advice['agent/pre-step']({
    agent: main, turn: 2, messages, signal: new AbortController().signal, modelSelection: route
  }, async () => ({ kind: 'enter', messages }))
  await step([user('[Jev] inspect')])
  await setImmediate()
  advice['session/event'](main.session, { type: 'model/selection', data: other })
  advice['session/event'](main.session, { type: 'model/selection', data: route })
  assert.deepEqual((await step([])).messages, [])
})

test('one local decision per direct result regardless of tool, task confidence or payload type', async t => {
  const { run, begin, calls, events, accept, saved } = toolsFixture(t, () => toolVerdict('summary'))
  await begin('检查工具结果')
  const text = 'secret-marker'.repeat(1000)
  const block = { kind: 'block', feedback: [{ type: 'text', text }] }
  const replacement = { kind: 'accept', value: { key: 1 } }
  assert.equal(await run('apply_patch', 'done'), accept)
  assert.equal(await run('bash', text, { result: { isError: true } }), accept)
  assert.equal(await run('read_image', '', { result: { content: [{ type: 'image' }, { type: 'text', text }] } }), accept)
  assert.equal(await run('read', text, { exec: { arguments: { offset: 2 } } }), accept)
  assert.equal(await run('read', text, { exec: { arguments: { file_path: '/tmp/dsh-spill-x/log' } } }), accept)
  assert.equal(await run('custom', text, { decision: block }), block)
  assert.equal(await run('custom', text, { decision: replacement }), replacement)
  assert.equal(await run('custom', '🌐'.repeat(8192)), accept)
  const changed = await run('custom', text, { exec: { arguments: { command: 'sensitive-command' } } })
  assert.match(changed.content[0].text, /original.txt/)
  assert.deepEqual(saved, [text])
  assert.equal(calls.length, 10)
  assert.equal(events.length, 9)
  assert(calls.every(call => call.url === 'http://127.0.0.1:18198/v1/decisions'))
  assert(calls.slice(1).every(call => call.body.questions.tool))
  assert.doesNotMatch(JSON.stringify({ calls, events }), /secret-marker|sensitive-command/)
})

test('before the first model read, shorten long logs while retaining the failure, status and original', async t => {
  const { run, saved } = toolsFixture(t, () => toolVerdict('diagnostic'))
  const text = 'x'.repeat(1599) + '🏔' + 'x'.repeat(23000) + ' ERROR startup: 417 '
    + 'y'.repeat(25296) + '\n[exit code: 7]'
  const original = { kind: 'accept', additionalContexts: [user('notice')] }
  const result = await run('bash', text, { decision: original })
  assert.deepEqual(result.additionalContexts, original.additionalContexts)
  assert.deepEqual(saved, [text])
  assert.equal(Array.from(text).length, 49931)
  const view = result.content[0].text
  assert(view.isWellFormed())
  assert.match(view, /ERROR startup: 417/)
  assert.match(view, /\[exit code: 7\]$/)
  assert(Array.from(view).length <= 8192)
})

test('uncertain excerpts retain both hits and the native archive reference', async t => {
  const { run, saved } = toolsFixture(t, () => toolVerdict('target', 0.2))
  const gap = 'a'.repeat(140000)
  const text = gap + 'needle' + gap + ' ERROR middle ' + gap + 'Full grep result stored at: /tmp/dsh-spill-x/list'
  const decision = { kind: 'accept', content: [{ type: 'text', text }] }
  const result = await run('grep', 'unfiltered', { decision, exec: { arguments: { pattern: 'needle' } } })
  assert.deepEqual(saved, [text])
  assert.match(result.content[0].text, /needle.*ERROR middle.*dsh-spill-x\/list/s)
  assert(result.content[0].text.length < 8192)
})

test('respect explicit full text, child contexts, other routes and cancellation', async t => {
  const { run, begin, main, calls, accept, saved } = toolsFixture(t, () => toolVerdict('summary'))
  const text = 'x'.repeat(16384)
  await begin('保留完整原文')
  assert.equal(await run('bash', text), accept)
  assert.equal(await run('bash', text, { exec: { parent: {} } }), accept)
  assert.equal(await run('bash', text, { exec: { signal: AbortSignal.abort() } }), accept)
  main.session.header.delegationDepth = 1
  assert.equal(await run('bash', text), accept)
  main.session.header.delegationDepth = 0
  main.session.requestHeader = () => ({ config: { ...route, provider: 'other' } })
  assert.equal(await run('bash', text), accept)
  assert.equal(calls.length, 2)
  assert.deepEqual(saved, [])
})

test('invalid decisions, timeout and failed recovery storage keep the original', async t => {
  const replies = [
    toolVerdict('summary', 1, 'other'), toolVerdict('unknown'), toolVerdict('summary', -0.1),
    new Response(null, { status: 500 }), toolVerdict('summary')
  ]
  const { ctx, run, events, accept } = toolsFixture(t, async (_, signal) => {
    if (replies.length) return replies.shift()
    await setTimeout(200, null, { signal })
  }, { localTimeoutMs: 25 })
  ctx.spillStore.saveText = async () => { throw new Error('disk full') }
  for (let i = 0; i < 6; i++) assert.equal(await run('bash', 'x'.repeat(9600)), accept)
  assert.deepEqual(events.map(e => e.fallback), ['invalid', 'invalid', 'invalid', 'unavailable', 'spill', 'timeout'])
})

test('parallel tools wait for their own decision and cancelled work leaves the queue', async t => {
  const first = Promise.withResolvers()
  const { run, calls, accept } = toolsFixture(t, body =>
    body.state.startsWith('bash ') ? first.promise : toolVerdict('summary'))
  const controller = new AbortController()
  const active = run('bash', 'small')
  const cancelled = run('read', 'small', { exec: { signal: controller.signal } })
  const last = run('plugin_tool', 'b'.repeat(12000))
  await setImmediate()
  controller.abort()
  assert.equal(await cancelled, accept)
  assert.equal(calls.length, 1)
  first.resolve(toolVerdict('full'))
  assert.equal(await active, accept)
  assert.match((await last).content[0].text, /original.txt/)
  assert.equal(calls.length, 2)
})
