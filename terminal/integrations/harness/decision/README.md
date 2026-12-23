# Optional DeepSeek Harness decision plugin

Tested with Node 24.24.0 and `@deepseek-ai/dsh` 0.3.0-rc.4. These steps assume an
npm installation with `node_modules/@deepseek-ai/dsh-llm` and
`node_modules/@deepseek-ai/dsh-tool-fs` in the DSH application directory.

## Provider switches in DSH Web

Copy this directory alongside the application's `node_modules`. Add both
rows from `cordis.patch.yml` to the Web profile's `cordis.patch.yml` in
place of the old Decision entry. Use a `file:///` URL pointing to the copied
`provider-plugin.mjs`. Keep configuration in the separate ID-only row so
the settings editor can update it live.

The sample sends task classification, tool selection and result scoring to
Magpie at `http://127.0.0.1:3425/v1/decisions`. Create the `group/decision`
route with Decision-capable members. Allow that route on the gateway key
stored in DSH as `MAGPIE_DSH_DECISION_KEY`. The group controls failover.
The plugin accepts the selected member's model ID and checks the answer
against the choices offered for that request. The sample allows 20 seconds
for each decision, including time spent switching providers.

Send messages normally. Remove any old `testPrefix` setting when migrating
to the group so messages starting with `[Jev]` also use the group. A remote
member can receive a filtered task brief of up to 320 characters. The plugin
filters common credentials, paths and addresses on a best-effort basis.

In Settings → Models, each configured provider has a **Decision 与工具追加**
switch. It controls task advice, on-demand tool loading and result scoring
for all models on that provider. Only `strata` starts enabled in the sample.
Other providers use native tools until enabled. Settings persist by provider
ID in the profile. Disabling a provider or changing model cancels pending
advice and invalidates its tool choices. Tool calls require a matching
current model and request header. Delegated agents keep their native tools.

The same Models page includes a **Decision 模型** card. Its Provider and
default model are saved as `decisionProvider` and `decisionModel`. An enabled
main-model provider can override the model ID in its own card, saved under
`decisionModels.<provider>`. The catalog is loaded from DSH's live model
directory, with `llamacpp-decision/chinese-decision-4b` retained as the
backward-compatible default. Magpie receives the selected route as
`<provider>/<model>` and direct local inference receives the selected model ID.

## Legacy Jev-only profiles

1. For legacy Jev-only deployments, load `agent-loop.mjs` under a separate
   entry ID with `backend: jev`, `provider: strata`, the exact main model
   ID in `model`, and `testPrefix: '[Jev]'`. Use one Decision entry per profile.
2. Configure Magpie at `http://127.0.0.1:3425/v1/decisions` with the
   `openrouter/typesafe/jev-1.16` route. Add a credential reference named
   `MAGPIE_DSH_JEV_KEY` to DSH. Keep the key in the credential store.
3. Start the configured profile with `dsh web`.
   Start a message with `[Jev]`, for example `[Jev] 检查日志中的首次报错`.

The plugin sends up to 320 characters of the current user message to Jev via
Magpie. This route can send text off the machine. Filtering common credentials,
paths and addresses is best effort. An empty `testPrefix` opts in every eligible
top-level task on the selected route.

The main model starts immediately. A confident decision can add a one-time hint
on a later step and select a summary, an error excerpt or full output. The
timeout is controlled by `timeoutMs`. A failed or late decision leaves the agent running.
Repeated identical tool failures trigger a separate reminder. Step logs include
timings, tool counts and token usage.

For large reads the plugin saves the complete tool result in DSH's spill store
before showing a page with line numbers and a continuation offset. An explicit
first line and default limit count as a default read. Other ranges, exact mode
and failed saves preserve the original result.

## Local Chinese Decision 4B and provider overrides

To call the local 4B model through Magpie, allow
`llamacpp-decision/chinese-decision-4b` on the Decision gateway key and
set these fields in the plugin config. Clear any per-provider model IDs
when switching back to a group.

```yaml
decisionProvider: llamacpp-decision
decisionModel: chinese-decision-4b
decisionModels:
  strata: chinese-decision-4b
```

For a direct connection use `backend: local-4b` with the same model ID and the scorer listening on
`http://127.0.0.1:18198/v1/decisions`. Both routes expect the scorer to accept
`{model, state, questions}`. It returns the model and a choice in
`answers.route` with a numeric confidence between 0 and 1.

Each eligible top-level message starts one asynchronous classification of the
filtered task. A diagnostic or summary choice can shorten large tool results.
Explicit requests for original text retain the full result. Low confidence,
busy, timeout and unavailable responses leave the standard context in place.

### On-demand tool loading

The provider switch enables `toolSelection` for Magpie and local scorers.
This uses DSH's host registry slot and requires that the scope have
no other host registry. Each top-level request with tools declares the same
two functions, `select_tool` and `call_tool`. Pass a short `intent` to the
selector. The scorer picks a tool or group from the current root. The result
appends the names, schemas and guidance to the conversation. This keeps the
Responses tool prefix stable. Repeat a selection to recover its schema after
compaction.

From the next model step, use `call_tool` with the selected `name` and an
`arguments` object. DSH applies its native permissions, approval and result
policies to the underlying call. Calls must match the exact definition that
was selected. Ending the turn or leaving the route clears the selection.

An invalid reply, timeout or missing match leaves the current selection in
place. Set `selectionTimeoutMs` to allow more time for a large tool list.
The selector reports its decision once in
`[dsh-decision] select`.
Each native call receives one output decision when enabled.

### Tool results

The provider switch also enables `toolDecisions` to request one synchronous
`answers.tool` choice per direct tool result on the selected main route.
This works even while task classification is pending. Internal programmatic
tool calls and delegated agents keep their own result handling. The
scorer gets the tool name, size, match flags and, when ranking excerpts, a
filtered task brief. DSH keeps the arguments and result text locally.

Results up to 8,192 Unicode code points, errors, rich content, explicit
ranges and requests for full text stay intact. For longer text the plugin
can save the original in the session spill store and show a page or excerpts
with a recovery path. An uncertain excerpt choice retains wider boundaries
and available matches. A timeout, invalid reply or failed save keeps the
existing result. `localTimeoutMs` includes time in the tool scoring queue.
The `[dsh-decision] tool` log shows the choice, applied mode and elapsed time.

### Optional adaptive compaction

In the standard preset's isolated `compaction` group, set the `name` of
`compaction-basic` to the file URL of `adaptive-compaction.mjs` and the
`name` of `tool-result-pruner` to the file URL of `decision-pruner.mjs`.
Keep both entries' existing IDs and model policies. New agents pick up the
edited preset. Ordinary pressure checks respect Decision's tool results.
Model switches and confirmed overflow use native recovery.

With Decision tools enabled, a completed standalone `write`, `edit` or
`apply_patch` with at least 4,096 characters of arguments can become a
file receipt on the next step. DSH checks the tool result and replaces the
paired model-visible messages when the estimated savings reach 512 tokens.
The receipt includes the confirmed paths and any visible assistant notes.
The session log retains the original messages and arguments.

For long file plans, set the following field in the adaptive
`compaction-basic` row's existing config.

~~~yaml
jevFilePlans:
  strata: true
~~~

This optional feature uses the provider's Decision switch and its own
`MAGPIE_DSH_JEV_KEY` for `openrouter/typesafe/jev-1.16` through Magpie.
It runs automatically without a task prefix. When a file operation or its
immediately preceding matching tool selection has at least 4,096 characters
of reasoning, the plugin filters planning sentences locally and sends up
to 12 of them to Jev via Magpie. The candidates can leave the machine.
Filtering code, paths and common credentials is best effort. Jev selects
the decision, pending work and constraint by ID while the tool runs.
DSH keeps the selected sentences only after a successful file receipt,
preserving intervening time and Decision notices. A failed request, an
8-second timeout or an uncertain choice keeps the earlier selection and
uses the ordinary file receipt policy. The log's `savedTokens` field uses
DSH's estimate. The next model usage sample refreshes prompt occupancy.

On the direct `strata` route with Decision enabled, the engine checks for
older, complete tool pairs from 50% of the context window. It checks when
a native tool starts and when Decision finishes a successful `select_tool`.
For a usage-based measurement, it counts the active model's reported output
tokens in the current turn toward the recent history to retain. As soon as
enough older history can be summarized, the engine starts the summary.
The next step waits for the checkpoint and warmup even if the tool has
already finished. A session can start one speculative summary per minute.

After a successful adaptive, pressure, overflow or idle manual compaction,
DSH previews the rebuilt system prompt and warms the balanced prefix on
the same direct Strata route. A running step waits for its summary and warmup.
The Responses adapter requests up to 16 tokens. The split server uses
`X-Strata-Purpose: decision-warmup` to stop at the message boundary with
one decode token. The output stays outside the conversation.
`X-Strata-Purpose: compaction` lets the server checkpoint the current
mirror before summarization and restore it on cancellation. Check the
`[dsh-decision]` timings and the next main request's cache usage together.

## Optional local excerpt scoring

To rank command diagnostics locally, start the CPU scorer with
`./decision/run-cpu.sh /path/to/chinese-decision-0.8b-Q8_0.gguf` on a host with
`llama-server` on PATH. Point the overlay at `index.mjs` and set `backend: local`.
This mode applies to all matching requests, including messages without a prefix.
It uses the tool description or up to 160 characters of task text and short
candidate excerpts at `127.0.0.1:18197/completion`. It provides tool previews only.

## Optional Magpie model sync

Copy [magpie-catalog.cjs](../magpie-catalog.cjs) alongside the application's
`node_modules` and run `node magpie-catalog.cjs` before starting DSH Web.
It reads `llm-pi-ai.config.providers.magpie` in the Web profile under
`DSH_HOME` (default `~/.dsh`). Set `baseURL` to the Magpie API root including
`/v1` and `apiKeyEnv` to a credential reference. This script uses
`@deepseek-ai/dsh-home-paths` and `yaml` from the DSH installation.

The script updates `profiles/web/cordis.patch.yml` from the provider's
`/models` response, preserves overrides for matching IDs and selects the first
available model when the Magpie default disappears. If the request fails, it
uses the saved catalog when available.

## Offline checks

Run `node --test decision/decision.test.mjs` from the application directory.
The tests simulate the decision services.
