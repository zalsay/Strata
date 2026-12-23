window.__ModuleLoader__.load({
  id: 'dsh-decision-providers',
  factory(require) {
    const { createElement: h, useEffect, useId, useState, useSyncExternalStore } = require('react')
    const { Switch } = require('@deepseek-ai/dsh-client-ui-primitives/client')
    const namespace = 'agent-decision-providers'
    const providerSlot = 'settings.models.provider-card'
    const footerSlot = 'settings.models.footer'
    const fallbackProvider = {
      id: 'llamacpp-decision',
      name: 'llama.cpp Decision',
      models: [{ id: 'chinese-decision-4b', name: 'chinese-decision-4b' }]
    }

    const catalogStore = { snapshot: { status: 'idle', value: null }, listeners: new Set(), loading: null }

    function notifyCatalog(snapshot) {
      catalogStore.snapshot = snapshot
      for (const listener of catalogStore.listeners) listener()
    }

    function loadCatalog(remote, force = false) {
      if (!force && catalogStore.snapshot.status === 'ready') return catalogStore.loading
      if (catalogStore.loading) return catalogStore.loading
      notifyCatalog({ status: 'loading', value: catalogStore.snapshot.value })
      catalogStore.loading = remote.models.catalog().then(response => {
        if (!response.ok) throw new Error(response.error?.message || '模型目录加载失败')
        notifyCatalog({ status: 'ready', value: response.value })
        return response.value
      }).catch(error => {
        notifyCatalog({ status: 'error', value: catalogStore.snapshot.value, error: error.message })
      }).finally(() => { catalogStore.loading = null })
      return catalogStore.loading
    }

    function useCatalog(remote) {
      const snapshot = useSyncExternalStore(
        listener => {
          catalogStore.listeners.add(listener)
          return () => catalogStore.listeners.delete(listener)
        },
        () => catalogStore.snapshot,
      )
      useEffect(() => {
        void loadCatalog(remote)
        if (typeof remote.$on !== 'function') return
        const events = ['llm/adapters-updated', 'llm/models-updated', 'settings/document-updated']
        const disposers = events.map(event => remote.$on(event, () => { void loadCatalog(remote, true) }))
        return () => disposers.forEach(dispose => dispose?.())
      }, [remote])
      return snapshot
    }

    function groupsFor(snapshot, provider, model) {
      const groups = [...(snapshot.value?.groups ?? [])]
      if (!groups.some(group => group.id === provider)) groups.unshift({
        ...fallbackProvider,
        id: provider,
        name: provider || fallbackProvider.name,
        models: [{ id: model || fallbackProvider.models[0].id, name: model || fallbackProvider.models[0].name }]
      })
      if (!groups.some(group => group.id === fallbackProvider.id)) groups.unshift(fallbackProvider)
      return groups
    }

    function modelOptions(groups, provider, selected) {
      const group = groups.find(item => item.id === provider) ?? groups[0]
      const models = [...(group?.models ?? [])]
      if (selected && !models.some(model => model.id === selected)) models.unshift({ id: selected, name: selected })
      return models
    }

    function Field({ label, children }) {
      return h('label', { style: { display: 'flex', alignItems: 'center', gap: 12, marginTop: 8 } },
        h('span', { style: { minWidth: 132, opacity: 0.82 } }, label), children)
    }

    function Select({ value, options, disabled, onChange, ariaLabel }) {
      return h('select', {
        value,
        disabled,
        'aria-label': ariaLabel,
        onChange: event => onChange(event.target.value),
        style: { flex: 1, minWidth: 0, height: 32, padding: '0 8px' }
      }, options.map(option => h('option', { key: option.id, value: option.id }, option.name || option.id)))
    }

    function DecisionModelCard({ form, remote }) {
      const { status, writable, value } = useSyncExternalStore(form.subscribe.bind(form), form.getSnapshot.bind(form))
      const catalog = useCatalog(remote)
      const [saving, setSaving] = useState(false)
      const [failed, setFailed] = useState(false)
      if (status !== 'ready') return null
      const provider = value?.decisionProvider || fallbackProvider.id
      const model = value?.decisionModel || fallbackProvider.models[0].id
      const groups = groupsFor(catalog, provider, model)
      const models = modelOptions(groups, provider, model)

      async function save(operations) {
        setSaving(true)
        setFailed(false)
        try {
          setFailed(!(await form.mutate(operations)))
        } catch {
          setFailed(true)
        } finally {
          setSaving(false)
        }
      }

      function changeProvider(next) {
        const nextModels = modelOptions(groups, next, '')
        void save([
          { op: 'set', path: ['decisionProvider'], value: next },
          { op: 'set', path: ['decisionModel'], value: nextModels[0]?.id || model },
          { op: 'set', path: ['decisionModels'], value: {} }
        ])
      }

      return h('div', { style: { marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--dsw-alias-border-l2)' } },
        h('div', { style: { fontWeight: 500 } }, 'Decision 模型'),
        h('div', { style: { opacity: 0.76, fontSize: '0.92em', marginTop: 3 } },
          '配置用于工具选择、工具结果裁剪和任务判断的 Decision Provider 与默认模型。'),
        h(Field, { label: 'Decision Provider' }, h(Select, {
          value: provider,
          options: groups,
          disabled: saving || !writable,
          ariaLabel: 'Decision Provider',
          onChange: changeProvider
        })),
        h(Field, { label: '默认模型 ID' }, h(Select, {
          value: model,
          options: models,
          disabled: saving || !writable,
          ariaLabel: 'Decision 默认模型 ID',
          onChange: next => void save([{ op: 'set', path: ['decisionModel'], value: next }])
        })),
        catalog.status === 'error' && h('div', { role: 'alert', style: { marginTop: 8 } }, '模型目录加载失败，当前保留已保存的模型。'),
        failed && h('div', { role: 'alert', style: { marginTop: 8 } }, '保存失败，请刷新后重试。'))
    }

    function apply(ctx) {
      const form = ctx.configForms.get(namespace)
      const subscribe = form.subscribe.bind(form)
      const snapshot = form.getSnapshot.bind(form)

      function ProviderSwitch({ provider, configured }) {
        const { status, writable, value } = useSyncExternalStore(subscribe, snapshot)
        const catalog = useCatalog(ctx.remote)
        const [saving, setSaving] = useState(false)
        const [failed, setFailed] = useState(false)
        const description = useId()
        if (!configured || status !== 'ready') return null
        const id = provider.provider
        const enabled = value?.providers?.[id] === true
        const decisionProvider = value?.decisionProvider || fallbackProvider.id
        const decisionModel = value?.decisionModels?.[id] || value?.decisionModel || fallbackProvider.models[0].id
        const groups = groupsFor(catalog, decisionProvider, decisionModel)
        const models = modelOptions(groups, decisionProvider, decisionModel)

        async function save(operations) {
          setSaving(true)
          setFailed(false)
          try {
            setFailed(!(await form.mutate(operations)))
          } catch {
            setFailed(true)
          } finally {
            setSaving(false)
          }
        }

        return h('div', { style: { marginTop: 8 } },
          h('div', { style: { display: 'flex', alignItems: 'center', gap: 16 } },
            h('div', { style: { flex: 1 } },
              h('div', { style: { fontWeight: 500 } }, 'Decision 与工具追加'),
              h('div', { id: description, style: { opacity: 0.76, fontSize: '0.92em', marginTop: 3 } },
                '由 Decision 选择工具，按需追加工具说明。适用于此供应商的所有模型。'),
              failed && h('div', { role: 'alert' }, '保存失败，请刷新后重试。')),
            h(Switch, {
              label: id + ' 的 Decision 与工具追加',
              checked: enabled,
              disabled: saving || !writable,
              title: writable ? undefined : '当前配置为只读',
              describedBy: description,
              onChange: next => void save([{ op: 'set', path: ['providers', id], value: next }])
            })),
          enabled && h(Field, { label: 'Decision 模型 ID' }, h(Select, {
            value: decisionModel,
            options: models,
            disabled: saving || !writable,
            ariaLabel: id + ' 的 Decision 模型 ID',
            onChange: next => void save([{ op: 'set', path: ['decisionModels', id], value: next }])
          }))
        )
      }

      for (const key of ['llm-pi-ai', 'llm-deepseek', 'llm-deepseek-account']) {
        ctx.effect(() => ctx.configForms.whileServed([namespace], () =>
          ctx.slots.inject(providerSlot, () => ctx.slots.register({ name: providerSlot, key }, ProviderSwitch))))
      }
      ctx.effect(() => ctx.configForms.whileServed([namespace], () =>
        ctx.slots.inject(footerSlot, () => ctx.slots.register(
          { name: footerSlot, id: 'decision-model-config', order: 10 },
          () => h(DecisionModelCard, { form, remote: ctx.remote })
        ))))
    }
    return { inject: ['slots', 'configForms', 'remote', 'remote.models'], apply }
  }
})
