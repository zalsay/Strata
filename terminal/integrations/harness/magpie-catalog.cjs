/** Refresh the editable DSH Web profile from the Magpie model list at startup. */
const fs = require('node:fs/promises')
const { join } = require('node:path')
const { resolveDshHome } = require('@deepseek-ai/dsh-home-paths')
const { parse, parseDocument, isSeq } = require('yaml')

async function listModels(dshHome, provider, savedModels) {
  const source = await fs.readFile(join(dshHome, '.credentials.yaml'), 'utf8').catch(error => {
    if (error.code !== 'ENOENT') throw error
    return ''
  })
  const credentials = parse(source)
  const keyRef = provider.get('apiKeyEnv')
  const key = credentials?.refs?.[keyRef] || process.env[keyRef]
  if (!key) throw new Error('Magpie API key is missing from the DSH credential store')

  const baseUrl = provider.get('baseURL').replace(/\/$/, '')
  const response = await fetch(baseUrl + '/models', {
    headers: { Authorization: 'Bearer ' + key.trim() },
    redirect: 'error',
    signal: AbortSignal.timeout(8000),
  })
  if (!response.ok) throw new Error('Magpie model listing returned HTTP ' + response.status)

  const { data } = await response.json()
  const savedById = new Map(savedModels.map(model => [model.id, model]))
  const models = new Map()
  for (const item of data) {
    const id = item.id
    if (typeof id !== 'string' || !id || id.trim() !== id || models.has(id)) continue
    const profile = {
      id,
      name: item.display_name || id,
      reasoningEfforts: { medium: 'medium', high: 'high' },
    }
    const context = item.context_window || item.context_length
    if (Number.isInteger(context) && context > 0) profile.contextWindow = context
    models.set(id, { ...profile, ...savedById.get(id) })
  }
  if (!models.size) throw new Error('Magpie returned no models for the DSH credential')
  return [...models.values()]
}

async function main() {
  const dshHome = resolveDshHome()
  const directory = join(dshHome, 'profiles/web')
  const path = join(directory, 'cordis.patch.yml')
  const original = await fs.readFile(path, 'utf8')
  const document = parseDocument(original, {
    customTags: [{ tag: 'tag:yaml.org,2002:js', resolve: value => value }],
  })
  if (document.errors.length) throw document.errors[0]
  if (!isSeq(document.contents)) throw new Error('DSH Web patch must be a YAML sequence')

  const providerRow = document.contents.items.find(row => row.get('id') === 'llm-pi-ai')
  const provider = providerRow?.getIn(['config', 'providers', 'magpie'], true)
  if (!provider) return
  const saved = provider.get('models', true)
  const savedModels = isSeq(saved) ? saved.toJSON() : []

  let models
  try {
    models = await listModels(dshHome, provider, savedModels)
  } catch (error) {
    if (!savedModels.length) throw error
    console.error('DSH Magpie catalog: ' + error.message + '. Using the saved catalog.')
    return
  }
  provider.set('models', document.createNode(models))

  const defaultRow = document.contents.items.find(row => row.get('id') === 'agent-default-model')
  if (!defaultRow) {
    document.add({ id: 'agent-default-model', config: { provider: 'magpie', model: models[0].id } })
  } else if (defaultRow.getIn(['config', 'provider']) === 'magpie') {
    const current = defaultRow.getIn(['config', 'model'], true)
    if (current?.tag || !models.some(model => model.id === current?.value)) {
      defaultRow.setIn(['config', 'model'], document.createNode(models[0].id))
    }
  }
  const updated = document.toString()
  if (updated !== original) {
    const staging = await fs.mkdtemp(join(directory, '.magpie-catalog-'))
    try {
      const temporary = join(staging, 'cordis.patch.yml')
      await fs.writeFile(temporary, updated, { mode: 0o600 })
      if (await fs.readFile(path, 'utf8') !== original) {
        throw new Error('DSH profile changed during catalog refresh')
      }
      await fs.rename(temporary, path)
    } finally {
      await fs.rm(staging, { recursive: true, force: true })
    }
  }
  console.log('DSH Magpie catalog loaded ' + models.length + ' model(s)')
}

main().catch(error => {
  console.error('DSH Magpie catalog: ' + error.message)
  process.exitCode = 1
})
