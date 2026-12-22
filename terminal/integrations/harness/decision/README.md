# Optional DeepSeek Harness decision plugin

Tested with Node 24.24.0 and `@deepseek-ai/dsh` 0.3.0-rc.4. These steps assume an
npm installation with `node_modules/@deepseek-ai/dsh-llm` and
`node_modules/@deepseek-ai/dsh-tool-fs` in the DSH application directory.

## Jev via Magpie

1. Copy this `decision` directory into the DSH application directory, alongside
   `node_modules`. Edit the copied `cordis.patch.yml`. Set `name` to the absolute
   path of `agent-loop.mjs`. Set `provider` and `model` to the exact main route
   and model ID to which the plugin should apply.
2. Configure Magpie at `http://127.0.0.1:3425/v1/decisions` with the
   `openrouter/typesafe/jev-1.16` route. Add a credential reference named
   `MAGPIE_DSH_JEV_KEY` to DSH. Keep the key in the credential store.
3. From the application directory, run `dsh web --patch ./decision/cordis.patch.yml`.
   Start a message with `[Jev]`, for example `[Jev] 检查日志中的首次报错`.

The plugin sends up to 320 characters of the current user message to Jev via
Magpie. This route can send text off the machine. Filtering common credentials,
paths and addresses is best effort. An empty `testPrefix` opts in every eligible
top-level task on the selected route.

The main model starts immediately. A confident decision can add a one-time hint
on a later step and select a summary, an error excerpt or full output. The
sample timeout is 8 seconds. A failed or late decision leaves the agent running.
Repeated identical tool failures trigger a separate reminder. Step logs include
timings, tool counts and token usage.

For large reads the plugin saves the complete tool result in DSH's spill store
before showing a page with line numbers and a continuation offset. An explicit
first line and default limit count as a default read. Other ranges, exact mode
and failed saves preserve the original result.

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
The tests simulate both decision services.
