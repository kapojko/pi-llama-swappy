# pi-llama-swappy

A minimal [Pi](https://pi.dev) extension that adds a **llama-swappy** provider.

[llama-swappy](https://github.com/kapojko/llama-swappy) is an OpenAI-compatible
proxy that starts the requested llama.cpp model on demand and swaps it out
when a different model is requested. This extension registers it as a Pi
provider:

- **No custom streaming code** — llama-swappy speaks OpenAI chat completions,
  so all request handling and streaming delegate to Pi's built-in
  `openai-completions` implementation.
- **Dynamic model catalog** — on startup (and on `/model`, `/login`, or
  `pi update --models`) the provider fetches its model list and per-model
  settings (`contextSize`, `maxTokens`, `reasoning`) from the llama-swappy
  self-description endpoint `GET <endpoint>/llama-swappy/info`.
- **Thinking levels that fit the model** — on every model switch the
  extension applies the model's default thinking level (when the server
  reports one) and only offers `/thinking` levels the model's chat
  template actually accepts; unsupported levels are hidden and out-of-
  range levels are clamped to the nearest supported one (requires
  llama-swappy ≥ 1.16; see [Thinking levels](#thinking-levels)).
- **Cost is zero** — models run locally.
- **`/llama-swappy` command** — manage the server from the chat:

  ```
  /llama-swappy providers  # manage instances (add, delete, inspect)
  /llama-swappy list       # model catalog (● = loaded, ✕ = disabled, vision = accepts images, efforts = accepted thinking levels, * = default effort)
  /llama-swappy info       # server version, loaded model, poweroff state, selected Pi model
  /llama-swappy monitor    # hardware status: GPU, CPU, RAM, disks
  /llama-swappy unload     # unload the loaded model to free VRAM
  /llama-swappy reset      # reset the idle poweroff countdown (llama-swappy ≥ 1.19)
  ```

  The subcommands hit `GET /llama-swappy/info`, `GET
  /llama-swappy/monitor`, `POST /llama-swappy/unload` and `POST
  /llama-swappy/reset` on the server using the same credentials as model
  traffic. `unload` reports which model was stopped, or that none was
  loaded.

  `reset` returns the server's idle poweroff counter to the state it
  has just after a startup: the countdown is cancelled and the counter
  is disarmed — it arms again on the next model load and counts after
  the next load+unload cycle — and a note or an error from a blocked or
  failed poweroff is cleared (a `failed` counter recovers). It reports
  the state before and after the reset; when the poweroff feature is
  disabled in the server config it says so, and against a server older
  than 1.19 it reports that the endpoint does not exist yet.

  `monitor` shows the server's hardware heartbeat as a table (requires
  llama-swappy ≥ 1.5, and a `monitor` section enabled in its config;
  otherwise it reports that monitoring is disabled or that the server
  predates the endpoint). Rows are metrics grouped into device sections
  (per GPU, CPU, RAM, per-disk); columns are the current sample, the
  1-minute average, and — when llama-swappy's `monitor.logDir` logging is
  configured — today's and this week's maxima. Per GPU it lists
  temperatures (NVIDIA: one sensor; AMD: edge, junction and memory),
  utilization, VRAM used (of total), power, fan rpm, commanded fan duty,
  Δrpm (the fan-sweep witness), the fan switch count and spinning time over
  the day/week windows (llama-swappy ≥ 1.14), and the core/memory clock
  current/max pairs — the throttle witness. CPU, RAM and per-disk
  temperature/throughput complete the table (disks carry an `nvme`/`sata`
  kind and, where known, an hdd/ssd flag; llama-swappy ≥ 1.17). Fields the
  platform or driver does not provide are omitted.

  Models the server has switched off (`enabled: false` in its config,
  llama-swappy ≥ 1.15) are marked `✕ (disabled)` in `list` and are not
  registered as Pi models — the server would refuse to load them with
  403 anyway.

  `info` also reports the server's idle poweroff state — `disabled`,
  counting with a countdown, `waiting` (no model has been
  loaded+unloaded yet), `initiated` or `failed` with the error
  (requires llama-swappy ≥ 1.10; the line is omitted on older
  servers).

  (Requires llama-swappy ≥ 1.4 for `unload`; the fan telemetry rows in
  `monitor` need 1.14, the disabled-model flag 1.15, the reasoning-
  effort caps 1.16 and `reset` 1.19; `list` and `info` work on 1.2+.)

## Thinking levels

Different local models accept different reasoning-effort levels, and
llama-server answers a request naming a level the chat template does not
know with a 400. Recent llama.cpp builds report the template's accepted
levels via their `/props` endpoint; llama-swappy probes it when a model
loads, caches the result in the OS cache directory, and publishes it
through `/llama-swappy/info` (`reasoningEffortLevels`,
`reasoningEffortRejected`, `defaultReasoningEffort` — llama-swappy ≥
1.16).

The extension turns this into correct Pi behavior:

- `/thinking` offers only the levels the current model supports; every
  other level is hidden for it.
- Switching models applies the model's **default effort** (its run
  script's `--reasoning-effort` / `--chat-template-kwargs` value), so
  the level matches what the model was tuned for. Resuming a session
  keeps the level recorded in the session.
- A level the new model does not support is clamped to the nearest
  supported one (Pi's own rule: the next level up, or down if none is
  higher).

Engines without the `/props` capability report (older llama.cpp builds,
Strata runners) and servers older than 1.16 simply get no caps: the
extension leaves the thinking level as-is, exactly like before.

## Multiple instances

Besides the default `llama-swappy` provider you can register additional
instances, e.g. a second machine or a remote server:

```
/llama-swappy providers   →  Add instance…
```

Each instance is registered as its own provider `llama-swappy-<name>`, so its
models appear as `llama-swappy-<name>/<model-key>` in `/model` and its
endpoint and API key can be changed with `/login llama-swappy-<name>` at any
time. The instance list is persisted in `~/.pi/agent/llama-swappy.json`
(honors `PI_CODING_AGENT_DIR`); the main provider is implicit and cannot be
deleted.

With more than one instance configured, `list`, `info`, `monitor`,
`unload` and `reset` ask which
server to target (instance names plus `all`). You can also type the target
directly — `/llama-swappy info local` — or `all` to aggregate over every
instance. Deleting an instance does not remove its entry from Pi's
`auth.json`; `/logout llama-swappy-<name>` cleans that up.

## Configuration

Configure everything through Pi's built-in `/login` command:

```
/login llama-swappy            # main instance
/login llama-swappy-<name>     # extra instance (see "Multiple instances")
```

You will be prompted for:

1. **Endpoint** — the llama-swappy listen address, e.g. `http://127.0.0.1:12380`
   or `https://your.host`. With a reverse proxy that publishes the
   OpenAI proxy at `/v1` (as llama-swappy does), `/v1` is appended
   automatically — model traffic goes to `<endpoint>/v1/chat/completions`
   while the catalog is read from `<endpoint>/llama-swappy/info`.
2. **API key** — leave empty if the server does not require one

The endpoint and key are stored in Pi's credential storage
(`~/.pi/agent/auth.json`). You can also configure ambiently without
`/login` by setting environment variables `LLAMA_SWAPPY_ENDPOINT` (required)
and `LLAMA_SWAPPY_API_KEY` (optional).

## Install

```bash
pi install git:github.com/kapojko/pi-llama-swappy
```

Then pick your provider and model:

```
/model llama-swappy <model-key>
```

## Uninstall

```bash
pi remove git:github.com/kapojko/pi-llama-swappy
```

(`pi uninstall <source>` is an alias for `pi remove <source>`. To re-use
an ambient setup afterwards, the `LLAMA_SWAPPY_ENDPOINT` /
`LLAMA_SWAPPY_API_KEY` environment variables still apply.)

## Development

Load the extension directly, no build step needed:

```bash
pi --extension ./extensions/llama-swappy/index.ts
```

After editing a discovered extension in a running session, use `/reload`.

### Type check

Machine-independent — no hardcoded paths:

```bash
npm install
npm run check
```

`tsconfig.check.json` relies on plain Node module resolution; the pi packages
come from `devDependencies` (`>=0.87.1`), so any machine works. The installed
extensions never need building or type checking to run — `pi -e` loads
`index.ts` directly.
