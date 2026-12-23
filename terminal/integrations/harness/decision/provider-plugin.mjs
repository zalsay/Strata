import z from '@deepseek-ai/schemastery'
import { apply as applyDecisionLoop } from './agent-loop.mjs'

export { inject } from './agent-loop.mjs'
export const name = 'agent-decision-providers'
export const Config = z.object({
  providers: z.dict(z.boolean()).default({}).volatile(),
  decisionProvider: z.string().default('llamacpp-decision').volatile(),
  decisionModel: z.string().default('chinese-decision-4b').volatile(),
  decisionModels: z.dict(z.string()).default({}).volatile(),
  backend: z.string().default('magpie-4b'),
  localTimeoutMs: z.number().default(6000),
  selectionTimeoutMs: z.number().default(12000),
  timeoutMs: z.number().default(8000),
  testPrefix: z.string().default('')
})

export function apply(ctx, config) {
  ctx.inject(['settings'], child => {
    child.effect(() => child.settings.configure({ auto: false }, ctx.fiber))
  })
  applyDecisionLoop(ctx, {
    ...config,
    get providers() { return config.providers.get() },
    get decisionProvider() { return config.decisionProvider.get() },
    get decisionModel() { return config.decisionModel.get() },
    get decisionModels() { return config.decisionModels.get() },
    toolSelection: true,
    toolDecisions: true
  })
}
