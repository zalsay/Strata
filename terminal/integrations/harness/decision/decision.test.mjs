import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Config as fileToolConfig } from '@deepseek-ai/dsh-tool-fs'
import { attachDecisionLoop } from './agent-loop.mjs'
import { askJev, taskBrief } from './magpie-jev.mjs'
import { attachToolPreview } from './tool-output.mjs'
import { apply as applyLocal } from './index.mjs'

const route = { provider: 'example', model: 'test' }
const agent = id => ({ session: { header: { id }, requestHeader: () => ({ config: route }) } })
const user = text => ({ source: { kind: 'user' }, content: [{ type: 'text', text }] })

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
