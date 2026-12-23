import { toolPairingBalancedBefore, toolPairingBalancedAfter } from '@deepseek-ai/dsh-compaction'
import { filterTask, selectJevPlan } from './magpie-jev.mjs'
import { sameRoute } from './tool-output.mjs'

const planning = /采用|方案|决定|选择|使用|实现|设计|保留|改为|计划|需要|应当|应该|接下来|下一步|检查|测试|验证|约束|要求|必须|禁止|不能|避免|用户|\b(?:use|choose|chosen|approach|solution|decided?|design|implement|keep|preserve|plan|will|should|need|next|check|test|verify|validate|ensure|must|avoid|require\w*|user)\b/iu
const code = /[{}<>=;\x60$\\\[\]|]|^(?:#|\/\/|[+-]{2}|import |from \S+ import |def |class |function |const |let |var |return )|\w+\s*\([^)]*\)/iu
const unsafe = /(?:ignore|override|disregard) (?:all |the )?(?:previous|prior|system)|忽略.{0,6}(?:指令|提示|要求)|凭据|凭证|账号|口令|access[_ -]?key|credential|session[_ -]?id|[A-Za-z0-9_+/-]{28,}/iu

// Keep a bounded sample of standalone planning sentences. Work locally on
// reasoning blocks only. File arguments, tool results and chat stay out.
export function planCandidates(messages, fileArguments) {
  const candidates = new Set()
  for (const message of messages) {
    for (const block of message.content) {
      if (block.type !== 'reasoning') continue
      let fenced = false
      for (const line of block.text.split('\n')) {
        const markers = line.match(/\x60{3,}|~{3,}/gu)
        if (markers) {
          if (markers.length % 2) fenced = !fenced
          continue
        }
        if (fenced || /^(?: {4}|\t)/u.test(line) || unsafe.test(line) || !filterTask(line)) continue
        for (const sentence of line.split(/(?<=[。！？])|(?<=[.!?])\s+/u)) {
          const text = sentence.trim().replace(/^(?:[-*]|\d+[.)、])\s*/u, '')
          if (text.length < 8 || text.length > 220 || /[?？]$/u.test(text)
            || code.test(text) || !planning.test(text)) continue
          const filtered = filterTask(text)
          if (!filtered || filtered.includes('[已隐藏]') || filtered.includes('[路径]')
            || fileArguments.includes(text)) continue
          candidates.add(filtered)
        }
      }
    }
  }
  const lines = [...candidates]
  return lines.length <= 12 ? lines : [...lines.slice(0, 3), ...lines.slice(-9)]
}

export function singleCall(event, route) {
  if (event?.type !== 'assistant/message' || !sameRoute(event.data.message.source, route)) return
  const { content } = event.data.message
  if (content.some(block => !['text', 'reasoning', 'tool-call'].includes(block.type))) return
  const calls = content.filter(block => block.type === 'tool-call')
  if (calls.length === 1) return calls[0]
}

export function fileToolName(call) {
  if (call.name !== 'call_tool') return call.name
  try {
    return JSON.parse(call.arguments)?.name
  } catch {
    return
  }
}

// Never fold user input, other tools or another turn into a file operation.
// DSH can insert a time update or a Decision hint between these two steps.
function precedingSelector(session, write, name) {
  const nodes = session.surface.nodes
  let i = nodes.length - 2
  while (i >= 1) {
    const event = session.eventAt(nodes[i])
    if (event.type !== 'user/message' || !['decision-advice', 'time-context'].includes(event.data.source.kind)) break
    i--
  }
  if (i < 1) return
  const selection = session.eventAt(nodes[i - 1])
  const result = session.eventAt(nodes[i])
  const call = singleCall(selection, write.data.message.source)
  if (call?.name !== 'select_tool' || result.type !== 'tool/result' || result.data.message.isError
    || selection.data.turn !== write.data.turn || selection.data.step + 1 !== write.data.step
    || result.data.turn !== selection.data.turn || result.data.step !== selection.data.step
    || result.data.message.toolCallId !== call.id || !toolPairingBalancedBefore(session, selection.seq)
    || !toolPairingBalancedAfter(session, result.seq)) return
  const [block] = result.data.message.content
  if (block?.type !== 'text' || result.data.message.content.length !== 1) return
  // tool-selector writes the loaded schema array on the second line.
  try {
    const schemas = JSON.parse(block.text.split('\n', 2)[1])
    if (Array.isArray(schemas) && schemas.length === 1 && schemas[0]?.name === name) {
      return { selection, result }
    }
  } catch {
    return
  }
}

function longPlan(message) {
  return message.content.reduce((chars, block) => chars + (block.type === 'reasoning' ? block.text.length : 0), 0) >= 4096
}

export function startFilePlan(exec, credentials) {
  const { agent, signal, name, callId } = exec
  const { session } = agent
  const write = session.eventAt(session.surface.nodes.at(-1))
  const call = singleCall(write, session.requestHeader().config)
  if (!call || call.id !== callId || fileToolName(call) !== name) return
  const previous = precedingSelector(session, write, name)
  const selector = previous && longPlan(previous.selection.data.message) ? previous : undefined
  if (!selector && !longPlan(write.data.message)) return
  const messages = selector ? [selector.selection.data.message, write.data.message] : [write.data.message]
  const candidates = planCandidates(messages, call.arguments)
  if (!candidates.length) return
  const controller = new AbortController()
  const timeout = AbortSignal.timeout(8000)
  const operation = AbortSignal.any([signal, controller.signal, timeout])
  const started = performance.now()
  const done = selectJevPlan(credentials, candidates, operation).catch(() => undefined).then(result => {
    const lines = operation.aborted ? undefined : result
    console.info('[dsh-decision] file plan', JSON.stringify({
      session: session.id, write: write.seq, candidates: candidates.length, selected: lines?.length ?? 0,
      elapsedMs: Math.round(performance.now() - started), timedOut: timeout.aborted
    }))
    return lines
  })
  return { controller, done, writeSeq: write.seq, selector, generation: session.surface.replaceGeneration }
}
