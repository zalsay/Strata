import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { Config as fileToolConfig } from '@deepseek-ai/dsh-tool-fs'

const defaultReadLimit = fileToolConfig({}).readLimit
const supported = new Set(['read', 'bash', 'job_output', 'plugin_manager', 'cordis_inspect'])
const boundarySize = 900
const excerptSize = 1400
const maxWindows = 4
const diagnosticPattern = /\b(?:error|exception|fail(?:ed|ure)|timeout|panic|fatal)\b|异常|失败|错误|超时/iu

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
function readPage(value, focus) {
  if (!Array.isArray(value?.lines) || value.offset !== 1 || !Number.isInteger(value.totalLines)) return
  const { lines } = value
  if (!lines.length || lines.some((line, i) => line.number !== i + 1 || typeof line.text !== 'string')) return
  let hit = 0
  let label = ''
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
    if (result.isError || exec.parent || exec.signal.aborted || !supported.has(exec.name)) return decision
    if (exec.name === 'read') {
      // Responses clients can fill both optional fields with the tool's defaults.
      const { offset = 1, limit = defaultReadLimit, file_path } = exec.arguments ?? {}
      if (offset !== 1 || limit !== defaultReadLimit || String(file_path).includes('/dsh-spill-')) return decision
    }
    const session = exec.agent?.session
    const route = session?.requestHeader()?.config
    if (!route || route.provider !== config.provider || route.model !== config.model) return decision
    const policy = policyFor?.(session)
    if (policyFor && (!policy || policy.focus === 'exact')) return decision
    const paginate = policy && exec.name === 'read'
    if (paginate && Object.hasOwn(decision, 'content')) return decision
    const content = decision.content ?? result.content
    if (content.length !== 1 || content[0].type !== 'text') return decision
    const text = content[0].text
    if (text.length <= 8192 || Buffer.byteLength(text) > 256 * 1024) return decision

    try {
      const points = Array.from(text)
      if (points.length <= 8192) return decision
      const window = paginate && readPage(result.value, policy.focus)
      if (paginate && !window && policy.focus !== 'diagnostic') return decision
      const saved = await ctx.spillStore.saveText({
        owner: { sessionId: session.header.id },
        source: { kind: 'tool', toolName: exec.name, callId: exec.callId, label: 'result' },
        suggestedName: exec.name + '.txt',
        content: text
      })
      if (exec.signal.aborted) return decision
      if (window) {
        const { page, label } = window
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
      const excerpt = await select(exec, session, points, policy)
      if (exec.signal.aborted) return decision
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
