import { aborted } from 'node:util'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { Config as fileToolConfig } from '@deepseek-ai/dsh-tool-fs'
import { decisionTask } from './magpie-jev.mjs'

const defaultReadLimit = fileToolConfig({}).readLimit
const inlineLimit = 8192
const legacyTools = new Set(['read', 'bash', 'job_output', 'plugin_manager', 'cordis_inspect'])
const boundarySize = 900
const excerptSize = 1400
const maxWindows = 4
const diagnosticPattern = /\b(?:error|exception|fail(?:ed|ure)|timeout|panic|fatal)\b|异常|失败|错误|超时/iu

export function matchesDecisionRoute(config, selection) {
  if (!selection?.provider || !selection.model) return false
  const providers = config.providers
  if (providers !== undefined) {
    return Object.hasOwn(providers, selection.provider) && providers[selection.provider] === true
  }
  // Legacy single-route deployments must keep their original scope.
  return config.provider === 'strata' && selection.provider === config.provider && selection.model === config.model
}

export function sameRoute(left, right) {
  return !!left && left.provider === right?.provider && left.model === right?.model
}

// A pending model switch can precede its first request header, even when
// both providers have opted in.
export function decisionEnabled(config, agent, selection) {
  return matchesDecisionRoute(config, selection) && !agent.session.header.delegationDepth
    && sameRoute(selection, agent.model?.current())
}

export function toolEnabled(config, exec) {
  return !exec.parent && !exec.signal.aborted && !!exec.agent
    && decisionEnabled(config, exec.agent, exec.agent.session.requestHeader()?.config)
}

export function compact(text, length) {
  return text.replace(/<\|/g, '< |').replace(/\s+/g, ' ').trim().slice(0, length)
}

function diagnostics(points) {
  const middle = points.slice(boundarySize, -boundarySize)
  const text = middle.join('')
  const windows = []
  const seen = new Set()
  let previous = 0
  let position = 0
  for (const match of text.matchAll(new RegExp(diagnosticPattern, 'giu'))) {
    position += Array.from(text.slice(previous, match.index)).length
    previous = match.index
    if (position < windows.at(-1)?.end) continue
    const start = Math.max(0, Math.min(middle.length - excerptSize, position - 400))
    const previewStart = Math.min(middle.length - 72, Math.max(0, position - 22))
    const preview = compact(middle.slice(previewStart, previewStart + 72).join(''), 72)
    if (seen.has(preview)) continue
    seen.add(preview)
    windows.push({ preview, text: middle.slice(start, start + excerptSize).join(''), end: start + excerptSize })
    if (windows.length === maxWindows) break
  }
  return windows
}

// Replace the structured read window so DSH renders matching line numbers,
// continuation offset and UI metadata. Never split a source line.
function readPage(value, focus, target) {
  if (!Array.isArray(value?.lines) || value.offset !== 1 || !Number.isInteger(value.totalLines)) return
  const { lines } = value
  if (!lines.length || lines.some((line, i) => line.number !== i + 1 || typeof line.text !== 'string')) return
  let hit = 0
  let label = ''
  if (focus === 'target') {
    hit = lines.findIndex(line => line.text.includes(target))
    if (hit < 0) return
    label = '目标文本首次命中第 ' + (hit + 1) + ' 行。'
  }
  if (focus === 'diagnostic') {
    const matches = lines.filter(line => diagnosticPattern.test(line.text))
    if (!matches.length) return
    const first = matches[0].number
    hit = first - 1
    label = '本地已按行号顺序扫描原始工具结果第 1–' + lines.length + ' 行，'
      + '匹配 ERROR、异常、失败、超时等故障关键词（忽略大小写）共 ' + matches.length
      + ' 行，首次命中第 ' + first + ' 行。核对首个匹配可直接使用该行。'
  }
  const size = line => line.text.length + String(line.number).length + 3
  let start = hit
  let end = hit + 1
  let length = size(lines[hit])
  if (length > 4096) return
  // Keep a few preceding lines while leaving room for the failure and its details.
  while (start > 0 && hit - start < 10 && length + size(lines[start - 1]) <= 1024) {
    start--
    length += size(lines[start])
  }
  while (end < lines.length && end - start < 120 && length + size(lines[end]) <= 4096) {
    length += size(lines[end])
    end++
  }
  if (end - start === lines.length) return
  const page = { ...value, offset: start + 1, lines: lines.slice(start, end) }
  return { page, label }
}

function defaultRead(exec) {
  const { offset = 1, limit = defaultReadLimit, file_path } = exec.arguments ?? {}
  return offset === 1 && limit === defaultReadLimit && !String(file_path).includes('/dsh-spill-')
}

async function saveOriginal(ctx, exec, text) {
  const saved = await ctx.spillStore.saveText({
    owner: { sessionId: exec.agent.session.header.id },
    source: { kind: 'tool', toolName: exec.name, callId: exec.callId, label: 'result' },
    suggestedName: exec.name + '.txt',
    content: text
  })
  if (!saved?.locator) throw new Error('Missing spill locator')
  return saved
}

function pageDecision(decision, { page, label }, saved) {
  const nextLine = page.lines.at(-1).number + 1
  const hintText = [
    label + '当前展示第 ' + page.offset + '–' + (nextLine - 1) + ' 行，共 ' + page.totalLines + ' 行。',
    ...(nextLine <= page.totalLines ? ['需要续读时可用 read，offset=' + nextLine + '，limit=' + page.lines.length + '。'] : []),
    '本次读取的完整结果：' + saved.locator, saved.retrievalHint
  ].join('\n')
  const hint = createUserMessage({
    content: [{ type: 'text', text: hintText }],
    source: { kind: 'decision-page', form: 'notice', summary: '文件续读' }
  })
  return { ...decision, value: page, additionalContexts: [...(decision.additionalContexts ?? []), hint] }
}

export function attachToolPreview(ctx, config, policyFor, rankExcerpts) {
  async function select(exec, session, points, policy) {
    if (policy?.focus === 'summary') return null
    if (!policy && exec.name !== 'bash' && exec.name !== 'job_output') return null
    const windows = diagnostics(points)
    if (!rankExcerpts || windows.length < 2) return windows[0]
    return rankExcerpts(exec, session, windows)
  }

  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (decision.kind !== 'accept' || Object.hasOwn(decision, 'value')) return decision
    if (result.isError || !legacyTools.has(exec.name) || !toolEnabled(config, exec)) return decision
    if (exec.name === 'read' && !defaultRead(exec)) return decision
    const session = exec.agent.session
    const policy = policyFor?.(session)
    if (policyFor && (!policy || policy.focus === 'exact')) return decision
    const paginate = policy && exec.name === 'read'
    if (paginate && Object.hasOwn(decision, 'content')) return decision
    const content = decision.content ?? result.content
    if (content.length !== 1 || content[0].type !== 'text') return decision
    const text = content[0].text
    if (text.length <= inlineLimit || Buffer.byteLength(text) > 256 * 1024) return decision

    try {
      const points = Array.from(text)
      if (points.length <= inlineLimit) return decision
      const window = paginate && readPage(result.value, policy.focus)
      if (paginate && !window && policy.focus !== 'diagnostic') return decision
      const saved = await saveOriginal(ctx, exec, text)
      if (!toolEnabled(config, exec)) return decision
      if (window) return pageDecision(decision, window, saved)
      const excerpt = await select(exec, session, points, policy)
      if (!toolEnabled(config, exec)) return decision
      const keep = excerpt ? boundarySize : boundarySize + excerptSize / 2
      const preview = [
        points.slice(0, keep).join(''),
        ...(excerpt ? ['[…省略，以下为中间摘录…]', excerpt.text] : []),
        '[…省略，以下为结尾…]', points.slice(-keep).join(''),
        '完整工具结果：' + saved.locator, saved.retrievalHint
      ].join('\n')
      return { ...decision, content: [{ ...content[0], text: preview }] }
    } catch {
      // Never replace tool output if the complete text cannot be recovered.
      return decision
    }
  })
}

// Only bounded labels, size, and a filtered task brief reach the local scorer.
// Keep the tool's arguments, raw results and candidate text inside DSH.
function toolQuestion(exec, text, chars, task, protectedResult) {
  const name = compact(exec.name, 48)
  const size = name + ' ' + chars + '字，'
  const short = chars <= inlineLimit
  if (short || protectedResult) {
    return {
      state: size + (protectedResult ? '需要保留原样' : '简短'),
      question: retention,
      preserve: true
    }
  }

  const args = exec.arguments ?? {}
  const quoted = task?.brief.match(/[`“"]([^`”"\n]{2,80})[`”"]/u)?.[1]
  const target = [args.query, args.pattern, quoted].find(item =>
    typeof item === 'string' && item.length >= 2 && item.length <= 120 && text.includes(item))
  const diagnostic = diagnosticPattern.exec(text)
  const state = size + '过长超预算'
  if (!diagnostic && !target) return { state, question: retention }

  const criteria = {}
  if (diagnostic) criteria.diagnostic = '报错和故障位置'
  if (target) criteria.target = '指定目标附近的内容'
  criteria.summary = '整体概况'
  const goal = task?.brief ? '。任务：' + compact(task.brief, 96) : ''
  return {
    state: state + (diagnostic ? '，检出报错' : '') + (target ? '，命中目标' : '') + goal,
    question: { instructions: '优先看什么？', criteria },
    target, diagnosticIndex: diagnostic?.index
  }
}

const retention = { instructions: '需要精简吗？', criteria: { full: '内容短，保留', summary: '过长，摘录' } }

// Keep results in source order. Merge overlapping excerpts, leave terminal
// status markers at the end, and avoid copying a whole large log into an array.
function textPreview(text, plan, choice, saved) {
  const uncertain = choice.confidence < 0.7
  const keep = uncertain ? 2000 : 1600
  const ranges = [[0, keep], [text.length - keep, text.length]]
  function include(index) {
    ranges.push([Math.max(0, index - 400), Math.min(text.length, index + 1000)])
  }
  const showDiagnostic = plan.diagnosticIndex != null && (uncertain || choice.mode === 'diagnostic')
  if (showDiagnostic) include(plan.diagnosticIndex)
  if (plan.target && (uncertain || choice.mode === 'target')) include(text.indexOf(plan.target))
  const parts = []
  let end = 0
  for (let [start, stop] of ranges.sort((a, b) => a[0] - b[0])) {
    if (stop <= end) continue
    if (text.codePointAt(start - 1) > 0xffff) start--
    if (text.codePointAt(stop - 1) > 0xffff) stop++
    if (start > end) parts.push('\n[…省略…]\n')
    parts.push(text.slice(Math.max(start, end), stop))
    end = stop
  }
  const label = text.includes('/dsh-spill-') ? '本次返回原文（另有工具存档）：' : '完整工具结果：'
  const header = [label + saved.locator, saved.retrievalHint]
  if (showDiagnostic) header.push('按本次返回顺序扫描，摘录包含首次匹配的故障关键词（ERROR、异常、失败、超时等）。')
  const preview = [...header, parts.join('')].join('\n')
  return Array.from(preview).length <= inlineLimit ? preview : undefined
}

function charCount(text) {
  if (text.length < 65536) return Array.from(text).length
  let chars = 0
  for (const point of text) chars++
  return chars
}

// During hot reload a turn can already be in progress. Recover its text
// preference from the session only when a large result could be shortened.
function currentTask(session, config) {
  const user = session.deriveMessages?.().findLast(m => m.source?.kind === 'user')
  if (user) return decisionTask(user, config.backend, config.testPrefix ?? '') ?? { preserveText: true }
}

export function attachToolDecisions(ctx, config, stateFor, lifetime, askTool4b) {
  const timeoutMs = config.localTimeoutMs ?? 4000
  // The local scorer serves one request at a time. The same deadline covers
  // queueing and HTTP, so stale work never starts after a cancellation.
  let queue = Promise.resolve()
  function score(exec, plan, signal, mainProvider) {
    const pending = queue.then(() => {
      if (toolEnabled(config, exec)) return askTool4b(plan.state, plan.question, signal, mainProvider)
    })
    queue = pending.catch(() => {})
    return Promise.race([pending, aborted(signal, pending)])
  }

  // Run after native grep/glob retention on the way out of the waterfall,
  // so their complete match lists have already been saved.
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (lifetime.aborted || !toolEnabled(config, exec)) return decision
    // Keep selection schemas complete. The native call already scored its result.
    if (config.toolSelection && (exec.name === 'select_tool' || exec.name === 'call_tool')) return decision
    const session = exec.agent.session

    const start = performance.now()
    const turn = stateFor(session)
    const timeout = AbortSignal.timeout(timeoutMs)
    const signals = [exec.signal, lifetime, timeout]
    if (turn) signals.push(turn.controller.signal)
    const signal = AbortSignal.any(signals)
    const stats = { run: turn?.run, tool: exec.name, mode: 'full' }
    try {
      const content = decision.kind === 'block' ? decision.feedback : decision.content ?? result.content
      const text = content.filter(block => block.type === 'text').map(block => block.text).join('')
      stats.chars = charCount(text)
      const task = turn?.task ?? (stats.chars > inlineLimit ? currentTask(session, config) : undefined)
      const protectedResult = decision.kind !== 'accept' || Object.hasOwn(decision, 'value')
        || result.isError || result.concludesTurn || task?.preserveText || content.some(block => block.type !== 'text')
        || (exec.name === 'read' && (!defaultRead(exec) || Object.hasOwn(decision, 'content')))
      const plan = toolQuestion(exec, text, stats.chars, task, protectedResult)
      const choice = await score(exec, plan, signal, turn?.route?.provider ?? exec.agent.model?.current()?.provider)
      signal.throwIfAborted()
      if (!toolEnabled(config, exec)) return decision
      if (!choice) {
        stats.fallback = 'invalid'
        return decision
      }
      stats.choice = choice.mode
      stats.confidence = Number(choice.confidence.toFixed(2))
      if (plan.preserve || choice.mode === 'full') return decision

      const page = exec.name === 'read' && readPage(result.value, choice.mode, plan.target)
      if (exec.name === 'read' && !page) return decision
      const saved = await saveOriginal(ctx, exec, text)
      signal.throwIfAborted()
      if (!toolEnabled(config, exec)) return decision
      if (page) {
        stats.mode = choice.mode
        stats.lines = page.page.lines.length
        return pageDecision(decision, page, saved)
      }
      const preview = textPreview(text, plan, choice, saved)
      if (!preview) return decision
      stats.mode = choice.mode
      stats.previewChars = charCount(preview)
      return { ...decision, content: [{ type: 'text', text: preview }] }
    } catch {
      if (signal.aborted) stats.fallback = timeout.aborted ? 'timeout' : 'cancelled'
      else stats.fallback = stats.choice ? 'spill' : 'unavailable'
      return decision
    } finally {
      stats.elapsedMs = Math.round(performance.now() - start)
      console.info('[dsh-decision] tool', JSON.stringify(stats))
    }
  }, { prepend: true })
}
