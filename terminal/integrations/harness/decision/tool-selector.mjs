import { defineTool, isPlainJsonRecord, projectToolSchema, ToolArgsError, validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import { executeToolBatch, NativeToolRegistry, ToolExecutionPipeline, ToolStep } from '@deepseek-ai/dsh-tools/pipeline'
import { filterTask } from './magpie-jev.mjs'
import { compact, decisionEnabled, matchesDecisionRoute, sameRoute, toolEnabled } from './tool-output.mjs'

// Related operations share a choice. Only definitions offered by the current
// root can enter a group, including after a change of preset or permissions.
const groups = [
  ['read', '读取文本文件内容'],
  ['grep', '按内容搜索文本或代码'],
  ['glob', '按文件名或路径找文件'],
  ['bash pwsh', '执行终端命令、运行测试、系统监控、检查硬件和进程'],
  ['apply_patch', '打补丁、多处修改、删除或移动文件'],
  ['edit', '替换已有文件中的文本'],
  ['write', '新建或覆盖整个文件'],
  ['read_image', '查看图片'],
  ['web_fetch', '抓取网页'],
  ['job_list job_output job_kill', '管理后台作业、查看输出'],
  ['skill', '加载技能说明'],
  ['plugin_manager', '管理插件'],
  ['cordis_inspect', '检查 Cordis API'],
  ['present', '向用户交付文件'],
  ['ask_user_question', '向用户提问或确认'],
  ['get_goal create_goal update_goal', '管理会话目标'],
  ['todo_write', '更新待办计划'],
  ['workflow', '运行多智能体工作流'],
  ['subagent subagent_fork list_subagent_models', '选择模型、派发子任务'],
  ['list_agents wait_agent send_message', '列表、等待、联系子智能体'],
  ['schedule_create schedule_list schedule_view schedule_edit', '管理定时任务'],
  ['web_search', '搜索互联网资料']
]

function candidates(tools) {
  const remaining = new Map(tools.map(tool => [tool.name, tool]))
  const options = []
  for (const [names, description] of groups) {
    const entries = names.split(' ').map(name => remaining.get(name)).filter(Boolean)
    if (!entries.length) continue
    for (const entry of entries) remaining.delete(entry.name)
    options.push({ key: entries[0].name, entries, description })
  }
  for (const tool of remaining.values()) {
    const description = compact(tool.name + ' ' + tool.description, 64)
    options.push({ key: 'extra_' + options.length, entries: [tool], description })
  }
  return options
}

async function choose(intent, tools, signal, askTool4b, mainProvider) {
  const options = candidates(tools)
  // The local choice endpoint supports 2–26 labels, including the no-match option.
  for (let offset = 0; offset < options.length; offset += 25) {
    const page = options.slice(offset, offset + 25)
    const criteria = Object.fromEntries(page.map(item => [item.key, item.description]))
    criteria.none = '没有合适的工具'
    const choice = await askTool4b(intent, {
      instructions: '选择下一步最合适的专用工具或工具组。系统查询用 bash。', criteria
    }, signal, mainProvider)
    signal.throwIfAborted()
    if (!choice) throw new Error('Invalid tool choice')
    if (choice.mode !== 'none') return page.find(item => item.key === choice.mode).entries
  }
  return []
}

function guidanceSection(tool) {
  if (tool.name.startsWith('job_')) return 'tool:jobs'
  if (tool.name.endsWith('_goal')) return 'tool:goal'
  if (tool.name.startsWith('schedule_')) return 'tool:schedule'
  return tool.guidance?.section ?? 'tool:' + tool.name
}

function callHint(tool) {
  const fields = tool.parameters.required ?? []
  return `name=${JSON.stringify(tool.name)}，arguments 直接填工具参数对象${fields.length ? '，必填字段 ' + fields.join('、') : ''}`
}

// Some Responses models repeat the function envelope inside arguments.
// Only unwrap an exact envelope. A valid native payload takes precedence.
function normalizeCall(input, allowed) {
  if (!isPlainJsonRecord(input) || Object.keys(input).some(k => k !== 'name' && k !== 'arguments')) return input
  let { name, arguments: args } = input
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args)
    } catch {
      throw new ToolArgsError(['arguments 必须是 JSON 对象。请直接传入参数对象，检查字符串转义。'])
    }
  }
  if (!isPlainJsonRecord(args)) return input
  const missing = name === undefined || name === ''
  const tool = allowed.find(t => t.name === name)
  const wrapped = Object.keys(args).length === 2 && typeof args.name === 'string' && isPlainJsonRecord(args.arguments)
  if (wrapped && (missing || name === 'call_tool' ||
    (name === args.name && tool && validateJsonSchemaValue(tool.parameters, args).length))) {
    return args
  }
  if (missing) {
    const [only] = allowed
    if (allowed.length !== 1 || !only.parameters.required?.length ||
      validateJsonSchemaValue(only.parameters, args).length) {
      throw new ToolArgsError(['请将已选工具的 name 和 arguments 作为两个并列参数传入。'])
    }
    name = only.name
  }
  return { name, arguments: args }
}

export function attachToolSelection(ctx, config, lifetime, askTool4b, bindRoute) {
  const root = new NativeToolRegistry()
  const sessions = new WeakMap()
  const steps = new WeakMap()
  const callers = new WeakMap()
  const enabled = agent => agent?.session && !agent.session.header.delegationDepth
    && matchesDecisionRoute(config, agent.model?.current())

  function activeStep(exec) {
    const step = steps.get(exec.toolStep)
    if (!step || lifetime.aborted || !toolEnabled(config, exec)
      || step.allowed.agent !== exec.agent || sessions.get(exec.agent.session) !== step.state
      || !sameRoute(step.state.route, exec.agent.model.current())) {
      throw new Error('工具选择已失效，请在当前请求重新使用 select_tool。')
    }
    return step
  }

  const selector = defineTool({
    name: 'select_tool',
    host: 'independent',
    description: '每轮需要工具时，先描述一个具体操作。Decision 返回工具名、参数和说明。下一步通过 call_tool 执行，本轮可重复使用。需要其他工具时再次选择。',
    parameters: {
      intent: { type: 'string', required: true, description: '简述下一步要做什么，省略命令参数、路径和敏感信息。' }
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }]
    },
    async execute({ intent }, exec) {
      const { state, guidance } = activeStep(exec)
      const brief = compact(filterTask(intent), 180)
      if (!brief) throw new ToolArgsError(['请用不含敏感信息的简短描述说明下一步操作。'])
      const { agent } = exec
      // Re-selection can recover a schema lost to context compaction.
      const available = root.getAll(agent).filter(tool => tool.name !== selector.name && tool.name !== caller.name)
      if (!available.length) return '当前没有可选工具。'
      const timeout = AbortSignal.timeout(config.selectionTimeoutMs ?? config.localTimeoutMs ?? 4000)
      const signal = AbortSignal.any([exec.signal, lifetime, state.controller.signal, timeout])
      const start = performance.now()
      const stats = { available: available.length }
      try {
        const selected = await choose(brief, available, signal, askTool4b, state.route?.provider)
        signal.throwIfAborted()
        activeStep(exec)
        // Never grant a replacement definition based on an earlier decision.
        const current = selected.filter(tool => root.get(tool.name, agent) === tool)
        stats.loaded = current.map(tool => tool.name)
        if (!current.length) return '没有匹配的工具。请换用更具体的操作描述。'
        const schemas = current.map(tool => projectToolSchema(tool, false))
        const notes = new Set(current.map(tool => guidance.get(guidanceSection(tool))).filter(Boolean))
        const response = [
          '下一步调用 call_tool，分两个参数传入：' + current.map(callHint).join('；或 ') + '。操作尚未执行。',
          JSON.stringify(schemas), ...notes
        ].join('\n')
        for (const tool of current) state.loaded.add(tool)
        return response
      } catch {
        stats.error = timeout.aborted ? 'timeout' : signal.aborted ? 'cancelled' : 'unavailable'
        throw new Error('本地 Decision 选择失败，未加载新工具。可稍后重试。')
      } finally {
        stats.elapsedMs = Math.round(performance.now() - start)
        console.info('[dsh-decision] select', JSON.stringify(stats))
      }
    }
  })

  // Check the exact native definition at preparation and again after approval.
  // Keep the real name/arguments for host resolution, guards and output policy.
  function resolveSelected(name, agent, step) {
    const state = sessions.get(agent.session)
    if (lifetime.aborted || !state || step?.agent !== agent || steps.get(step)?.state !== state
      || !decisionEnabled(config, agent, agent.session.requestHeader()?.config)
      || !sameRoute(state.route, agent.model.current())) return
    const tool = root.get(name, agent)
    if (tool && step.declares(tool) && state.loaded.has(tool)) return tool
  }
  const pipeline = new ToolExecutionPipeline(ctx, { get: resolveSelected })

  const validatedCaller = defineTool({
    name: 'call_tool',
    host: 'independent',
    description: '先调用 select_tool 并等待选择结果。执行时传两个并列参数，例如 name 传 read，arguments 传 {"file_path":"README.md"}。每次只包装一层。',
    parameters: {
      name: { type: 'string', required: true, description: '照抄 select_tool 选中的实际工具名，例如 read 或 write。' },
      arguments: { type: 'object', additionalProperties: true, required: true, description: '仅包含该工具 parameters 定义的字段，无参数时填写 {}。' }
    },
    output: {
      schema: { type: 'json' },
      render: (_args, result) => result.content,
      presentationMeta: (_args, result) => result.meta ?? null
    },
    async execute({ name, arguments: args }, exec) {
      const { state, allowed } = activeStep(exec)
      if (!resolveSelected(name, exec.agent, allowed)) {
        const choices = allowed.declarations.map(callHint)
        throw new ToolArgsError([choices.length
          ? '请使用本步已加载的工具：' + choices.join('；') + '。如需其他工具请先调用 select_tool。'
          : '本步没有已加载的工具。请先调用 select_tool，收到结果后再调用 call_tool。'])
      }
      const signal = AbortSignal.any([exec.signal, lifetime, state.controller.signal])
      // The outer batch owns the durable call/result pair. A second logged
      // batch would leave unmatched tool calls in Responses history.
      const batch = await executeToolBatch({
        agent: exec.agent, toolStep: allowed, signal,
        calls: [{ type: 'tool-call', id: exec.callId, name, arguments: JSON.stringify(args) }]
      }, pipeline)
      for (const message of batch.additionalContexts) exec.deferContext(message)
      if (batch.concluded) exec.concludeTurn()
      const { content, meta, isError, error } = batch.results[0].result
      const result = { content, isError }
      if (meta !== undefined) result.meta = meta
      if (isError) result.error = error
      return result
    }
  })

  const caller = {
    ...validatedCaller,
    execute(input, exec) {
      const { allowed } = activeStep(exec)
      return validatedCaller.execute(normalizeCall(input, allowed.declarations), exec)
    }
  }

  // A classifier receives only arguments. Bind it to the viewing agent so
  // independent reads can still overlap and mutations remain exclusive.
  function callerFor(agent) {
    if (!callers.has(agent)) {
      callers.set(agent, {
        ...caller,
        isConcurrencySafe(args) {
          if (typeof args?.name !== 'string' || !enabled(agent)) return false
          const tool = root.get(args.name, agent)
          return !!tool && sessions.get(agent.session)?.loaded.has(tool) === true
            && tool.isConcurrencySafe?.(args.arguments) === true
        },
        presentCall(args) {
          if (typeof args?.name === 'string') return root.get(args.name, agent)?.presentCall?.(args.arguments)
        },
        presentResult(args, result) {
          if (typeof args?.name === 'string') return root.get(args.name, agent)?.presentResult?.(args.arguments, result)
        }
      })
    }
    return callers.get(agent)
  }

  // Forward structured native errors (including approval denials) through
  // the outer dispatch without turning them into a successful text response.
  ctx.on('tools/execute', async (exec, next) => {
    if (exec.definition?.execute !== caller.execute) return next()
    const result = await next()
    if (!result.isError && result.value.isError) return result.value
    return result
  })

  // Keep the Responses tool prefix constant, including after a selection.
  ctx.tools.setHosts({
    register: root.register.bind(root),
    include: root.include.bind(root),
    get(name, agent) {
      if (!enabled(agent)) return root.get(name, agent)
      if (!root.getAll(agent).length) return
      if (name === selector.name) return selector
      if (name === caller.name) return callerFor(agent)
    },
    getAll(agent) {
      const tools = root.getAll(agent)
      if (!enabled(agent) || !tools.length) return tools
      return [selector, callerFor(agent)]
    }
  })

  // Guidance is registered separately from schemas in DSH.
  ctx.on('system-prompt/assemble', async (_assembly, context, next) => {
    const result = await next()
    if (!enabled(context.scope)) return result
    const entries = context.toolStep?.declarations ?? ctx.tools.getAll(context.scope)
    if (!entries.includes(selector)) return result
    // Pin selections before the model starts. Another select_tool in the
    // same batch cannot authorize an accompanying call_tool.
    if (context.toolStep) {
      const agent = context.scope
      const route = bindRoute(agent.session, agent.model.current())
      const state = sessions.get(agent.session) ?? { route, loaded: new Set(), controller: new AbortController() }
      sessions.set(agent.session, state)
      const allowed = ToolStep.capture({
        getAll: () => root.getAll(agent).filter(tool => state.loaded.has(tool))
      }, agent)
      const guidance = new Map(result.sections.filter(section => !section.retire).map(section => [section.name, section.text]))
      const step = { state, allowed, guidance }
      steps.set(context.toolStep, step)
      steps.set(allowed, step)
    }
    // Omitting a previously committed section leaves it active in the session.
    // DSH emits retirement only for instructions that were actually present.
    const sections = result.sections.map(section => {
      if (!section.name.startsWith('tool:') || section.retire) return section
      return { ...section, retire: true, text: section.name + ' 的说明已暂停，按需使用 select_tool 重新加载。' }
    })
    return { ...result, sections }
  })

  return session => {
    sessions.get(session)?.controller.abort()
    sessions.delete(session)
  }
}
