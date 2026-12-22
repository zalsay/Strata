// One compact decision request per user task. Only locally defined labels reach the agent.
const endpoint = 'http://127.0.0.1:3425/v1/decisions'
const model = 'openrouter/typesafe/jev-1.16'

const questions = {
  route: {
    type: 'choice',
    instructions: '按照本条用户消息的要求选择主要任务。建议、对比和询问可行性不代表授权修改。',
    criteria: {
      answer: '根据已知信息解释、设计或总结',
      inspect: '查看本地文件、代码、日志或运行状态，分析或排查问题',
      change: '明确要求实际编辑、修复、实现、部署或执行操作',
      research: '查找外部文档、最新信息或资料'
    }
  },
  focus: {
    type: 'choice',
    instructions: '若出现很长的工具输出，哪类信息最需要保留？',
    criteria: {
      diagnostic: '定位故障、失败原因和关键报错',
      summary: '结果概览、结构、开头与结尾',
      exact: '要求全文、精确逐行处理或必须保留原始细节'
    }
  },
  verify: {
    type: 'noul',
    instructions: '用户要求实际完成变更并验证效果，或明确要求运行验证吗？仅要求分析、规划时选否。'
  }
}

export function taskBrief(message, prefix = '') {
  const input = message.content.filter(block => block.type === 'text').map(block => block.text).join(' ').trim()
  if (!input.toLowerCase().startsWith(prefix.toLowerCase())) return ''
  const text = input.slice(prefix.length).trim()
  // Skip common secret formats. Never include history, tool output or attachments.
  if (/密码|密钥|口令|私钥|令牌|验证码|password|passwd|secret|token\s*[:：=]|api[_ -]?key|authorization|bearer\s|private key|cookie\s*[:：=]/iu.test(text)) return ''
  if (/sk-[\w-]{10,}|[:：]\s*\S{1,96}@|\b\w+[:：]\S{6,96}\d|\x60{3}/iu.test(text)) return ''
  const brief = text.replace(/(?:https?|ssh|ftp):\/\/\S+|[\w.+-]+@[\w.-]+|\b(?:\d{1,3}\.){3}\d{1,3}\b|[\w-]{30,}/giu, '[已隐藏]')
    .replace(/(?:[a-z]:[\\/]|\.?\.?\/|~\/)[^\s，。；、！？]+/giu, '[路径]')
    .replace(/\s+/gu, ' ').trim()
  return Array.from(brief).slice(0, 320).join('')
}

function choice(answers, key) {
  const answer = answers?.[key]
  if (answer?.type !== 'choice' || typeof answer.choice !== 'string') return
  if (!Object.hasOwn(questions[key].criteria, answer.choice)) return
  if (!Number.isFinite(answer.confidence) || answer.confidence < 0.7 || answer.confidence > 1) return
  return answer.choice
}

export async function askJev(credentials, task, signal) {
  const auth = await credentials.resolve('MAGPIE_DSH_JEV_KEY')
  if (!auth?.value) throw new Error('missing credential')
  signal.throwIfAborted()
  const response = await fetch(endpoint, {
    method: 'POST',
    redirect: 'error',
    signal,
    headers: { Authorization: 'Bearer ' + auth.value.trim(), 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, state: task, questions })
  })
  if (!response.ok) {
    await response.body?.cancel()
    throw new Error('HTTP ' + response.status)
  }
  const { answers, model: resolved } = await response.json()
  if (!/^typesafe\/jev-1\.16(?:-\d{8})?$/.test(resolved)) return
  const route = choice(answers, 'route')
  if (!route) return
  const verify = answers.verify
  return {
    route,
    focus: choice(answers, 'focus') ?? 'exact',
    verify: verify?.type === 'noul' && Number.isFinite(verify.noul) && verify.noul >= 0.8 && verify.noul <= 1
  }
}
