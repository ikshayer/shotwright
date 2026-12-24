# Contract — MCP adapter over the orchestrator API

One agent must see this orchestrator's operations beside other MCP servers' tools. A client
runs several MCP servers side by side, so nothing is merged: the only missing piece is an
MCP server that speaks for this orchestrator. This contract pins it.

Read `CONTRACT.md` in this directory first. Everything there still holds; this file is
additional to it.

## Architecture

The adapter is a **pure client of a running orchestrator server**. It does not build a
FastAPI app, a `JobRunner`, an `OperationContext` or a store. Building an app in the
adapter process would start a second adapter job runner beside the server's, and the
server already owns the job queue and the GPU lease.

```
MCP client â”€â”€stdio JSON-RPCâ”€â”€â–¶ orchestrator.api.mcp â”€â”€loopback HTTP + tokenâ”€â”€â–¶ serve()
```

- **Tool discovery** is a `GET /tool-manifest` against the running server, so the tools an
  agent sees are exactly the routes the server it calls actually serves. No version skew is
  possible between the list and the server.
- **Tool calls** are one loopback HTTP request each, carrying `X-Loopback-Token`.

## Part A — server side (`orchestrator/api/manifest.py`, `orchestrator/api/app.py`)

### A1. The manifest publishes query parameters

`build_manifest` currently keeps only `"in": "path"` parameters. The four asset operations
(`search_assets`, `list_asset_categories`, `asset_preview`, `asset_browser`) take their
inputs as **query** parameters, so today they are published with no inputs but
`project_id` and are uncallable from the manifest. This is a defect; fix it.

- Query parameters become top-level properties of `input_schema`, exactly like path
  parameters, carrying their OpenAPI `schema` and listed in `required` when the OpenAPI
  parameter is required.
- Header parameters (`X-Loopback-Token`) are **never** published as inputs. The token is
  transport, not an argument an agent supplies.
- If a path parameter, a query parameter and `payload` would share a property name,
  `build_manifest` raises `ValueError` naming the route and the name. It never silently
  lets one shadow another.

### A2. Each tool says where its arguments go

Every tool's `http` object becomes:

```python
"http": {
    "method": "GET",                    # unchanged
    "path": "/projects/{project_id}",   # unchanged, still the template
    "path_params": ["project_id"],      # names substituted into the template, in order
    "query_params": [],                 # names sent as query string
    "body": None,                       # "json" | "multipart" | None
}
```

and every tool gains `"asynchronous": bool` — `True` exactly when the route's declared
success status is `202`. Derive it from the route (`route.status_code`), not by importing
`ASYNC_ADAPTER_OPERATIONS`; the route table is the single source.

Existing keys (`name`, `description`, `input_schema`, `http.method`, `http.path`, the
top-level `components`) keep their current meaning. Existing tests must still pass.

### A3. `GET /tool-manifest`

`create_app` registers one more route, `GET /tool-manifest`, returning
`build_manifest(app)` as JSON.

- It is a **transport meta-route**, like FastAPI's own `/openapi.json`, so it is **not** an
  entry in `OPERATIONS`, is registered with `include_in_schema=False`, and therefore is
  neither a tool, a CLI command nor part of the parity tests.
- It is built **per request** from `app.routes`. Never cache it on `app.state`; see
  `CONTRACT.md` "The manifest is keyed on the route name and never reads a cached schema".
- Each stage-gated tool includes internal `requires_stages` (all-of) and/or
  `requires_any_stages` (one any-of group) metadata in the manifest. MCP uses this generic
  metadata to refresh gated calls; it is not exposed in the MCP tool definition. Blocked
  operations appear in `hidden_tools` with their current blockers.
- It is a read: it passes through the existing middleware (Host, Origin) and needs no
  token, like every other `GET`.

## Part B — the adapter (`orchestrator/api/mcp.py`)

A single module. Standard library plus `orchestrator.platform` (`settings`, `containment`,
`loopback_token`) and `orchestrator.jobs.process_lifetime` at import time (plus a lazy
in-read import from `orchestrator.domain.entities` for field resources with
`schema_model` set: `camera-profile-fields`, `script-fields`, `shot-fields`) — no new
dependency, no MCP SDK. It must **not** be imported by `orchestrator/api/__init__.py`.

### B1. Interface — binding on implementation and tests alike

```python
TOOL_PREFIX = "pipeline_"
TOKEN_ENV = "SHOTWRIGHT_TOKEN"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first

@dataclass(frozen=True)
class HttpResponse:
    status: int
    content_type: str          # the Content-Type header, "" if absent
    body: bytes

class TransportError(Exception):
    """The server could not be reached or did not answer in time."""

class Transport(Protocol):
    def request(self, method: str, path: str, *,
                query: list[tuple[str, str]] | None = None,
                json_body: Any = None) -> HttpResponse: ...
    # `path` is already substituted and percent-encoded, e.g. "/projects/p%2F1".
    # `json_body=None` means send no body. Any status, 4xx/5xx included, is returned as an
    # HttpResponse; only failure to get a response at all raises TransportError.

class LoopbackTransport:            # implements Transport
    def __init__(self, base_url: str, token: str, *, timeout: float) -> None: ...

def tools_from_manifest(manifest: dict[str, Any]) -> list[dict[str, Any]]: ...   # pure

class McpServer:
    def __init__(self, transport: Transport) -> None: ...
    def handle(self, message: Any) -> dict[str, Any] | None: ...
    # One already-decoded JSON-RPC message in, the response object out, or None for a
    # notification. Never raises for any input.

def serve_stdio(server: McpServer, stdin: BinaryIO, stdout: BinaryIO) -> None: ...
def main(argv: Sequence[str] | None = None) -> int: ...
```

`python -m orchestrator.api.mcp [--settings settings.toml] [--timeout SECONDS] [--no-auto-start]` runs
`main`. Add a console script `shotwright-mcp = "orchestrator.api.mcp:main"` to
`pyproject.toml`. `--timeout` defaults to 120.

### B2. Configuration and startup

- The base URL comes from `Settings.server.host` / `.port` loaded through the shared
  `resolve_settings(..., verify_paths=False)` helper (`--settings` > `SHOTWRIGHT_SETTINGS` >
  per-user default `settings.toml` > `Settings()` defaults; the adapter starts no Blender,
  FFmpeg or ComfyUI directly, so their paths are checked by the server). Settings already
  refuses a non-loopback host; there is deliberately **no** `--url` override. An IPv6 host
  is bracketed in the URL.
- The token is read from the environment variable `SHOTWRIGHT_TOKEN`. If it is absent
  or empty, `main` writes one line to stderr naming the variable and returns `2` without
  reading stdin. It never reads a token from argv (argv is visible to other processes).
- The token must be visible ASCII (`0x21`–`0x7E`) only. Anything else — a trailing CR/LF
  from a copied file is the likely case — makes `main` return `2` with a message that
  does not contain it. (`http.client` rejects such a header with a `ValueError` quoting
  the whole value, which would otherwise travel back to the client.) `LoopbackTransport`
  enforces the same rule with `ValueError` at construction.
- If any command-line argument contains the token, `main` returns `2` saying the token
  must not be passed on the command line, and echoes nothing.
- An invalid command line returns `2` (not `SystemExit`) and **does not echo the
  arguments**: argparse's own message quotes them, so a token passed as `--token X` by
  mistake would be copied into stderr, which MCP clients commonly log to disk.
- Unless `--no-auto-start` is passed, `main` probes the configured server (`GET /health`,
  `GET /tool-manifest`, and token verification via `POST /health`, expecting HTTP `405`
  with `{"error": "http_error"}`), enforcing one overall wall-clock deadline across connect,
  status line, headers, chunk framing, and bounded response body size:
  - A token-authenticated `GET /server-info` reports the resolved settings file (or `null`
    for built-in defaults), resolved project root, whether that file changed since startup,
    and whether idle shutdown is enabled. Public `GET /health` never returns paths.
  - If a healthy Shotwright server accepts the token and both paths resolve to the same
    files as the client expects (case-insensitive on Windows and following links), `main`
    connects without owning it. A settings file changed in place is still usable and the
    adapter warns that the server has the older loaded settings and needs a restart.
  - A different settings file or project root is never used and is never stopped by MCP.
    The error names both identities, gives the complete `stop` (with `--port`) and `start`
    commands, the `"args"` that would point the AI app at the running server instead, and
    the different-port alternative. A server without `/server-info` is treated as an older
    version and is refused until it is stopped.
  - If the port answers with a rejected token (`401`), another rejecting/unexpected status
    (`403`/`500`/`302`/etc.), or non-Shotwright / oversized responses, `main` writes a
    clear diagnostic to stderr and returns `2` without starting a second server.
  - If nothing answers, `main` generates a fresh random `SHOTWRIGHT_INSTANCE_ID`
    (`secrets.token_hex(16)`) and starts `shotwright-serve` with the same resolved
    `--settings` if any, stdout/stderr redirected through the contained configuration
    root of the resolved settings file's directory (falling back to `default_settings_dir()`
    only when built-in defaults are in use) to `shotwright-serve.log`, and token and
    `SHOTWRIGHT_INSTANCE_ID` passed only via the inherited environment. On Windows, a
    gated bootstrap starts the server only after it is assigned to a per-child Job Object.
    The bootstrap stays alive until the adapter has the server PID and creation time and
    sees its health probe succeed, then exits to detach the server from parent-PID tree
    cleanup. It reports the server PID, creation time and any early exit code on its stdout,
    a pipe private to that launch; the token never travels on it, and the shared log carries
    no control messages. Server lifetime is measured before any Shotwright job is added:
    the adapter checks whether the gated bootstrap is in any Job Object. If it is not,
    `jobs_outlive_ai_session` is true. If it is, the job was inherited from the client's
    host, its ancestors cannot be queried, and `/health` returns false with a warning that
    says the lifetime is unknown. A server started without this verdict measures itself:
    true outside any job; false with the job-close warning when its innermost job has
    `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; otherwise, in a job, false and unknown. On POSIX,
    the server compares its session ID with the MCP client's recorded session ID and
    reports true when the server is confirmed in the separate session created by
    `start_new_session=True`.
    `main` waits up to a bounded wall-clock timeout for health and owns its child job only
    if the ready probe's `GET /health` reports its own `instance_id`. If a healthy
    Shotwright server answers with a different or absent `instance_id`, `main` stops its
    own child if it is still running and connects as non-owner without touching the other
    server. If its own server or bootstrap exits early, `main` probes once more first and
    connects to a healthy answering server (a concurrent launch may have won the port).
    On startup failure or timeout, `main` stops any child it started, reports the log path and redacted
    tail lines from the launch offset to stderr, and returns `2`. On session end, `main`
    closes its owned process handles without stopping the server; idle shutdown and
    `shotwright stop` remain the server's shutdown paths. Explicit cleanup during failed
    startup or restart still terminates the owned Windows Job Object or POSIX process
    group.
- With `--no-auto-start`, `main` still probes and checks the identity of any server already
  present, but never launches one. If none is present, reachability is reported per request
  (B5).
- `LoopbackTransport` sends the expected settings file and project root with every request;
  server middleware refuses a mismatch (409) before dispatch, so there is no gap between check
  and use. A server too old to read the headers is caught by a separate identity check before
  the first request and after any failed one (including a 409), which has the startup timeout.
  A server that accepts the connection but answers late is reported as busy, not lost, and
  nothing is sent. A check that fails is never an unknown outcome.
- When that check finds a mismatch or no server, the settings are read again and checked once
  more if they changed. The automatic restart also reads them again, and a refused connection
  is retried once when they now name another address.
- A change is never sent to a project root the AI has not been told about. The first change
  after the root moved returns "nothing was sent" with both roots; the next one goes through.
  Reads continue and their result names the new root.
- When the settings file changed after the server started, the server marks its responses
  with `X-Shotwright-Settings-Changed`, and the adapter adds the warning to one tool result per
  server instance.

### B3. `LoopbackTransport` — the token must reach only the orchestrator

- **No proxies.** urllib honours `HTTP_PROXY` and, on Windows, the registry proxy; either
  would send the token to a third party. Build the opener with `ProxyHandler({})`.
- **No redirects.** urllib forwards custom headers across a redirect. A 3xx is returned
  to the caller as an `HttpResponse`, never followed.
- Every request carries the resolved expected settings file and project root in URL-encoded
  headers; the server checks them before routing. `/server-info` and the refusal are available
  only to callers with the loopback token.
- `X-Loopback-Token` is sent on every request. `Accept: application/json`. A JSON body is
  sent as UTF-8 with `Content-Type: application/json`. No `Origin` header is sent.
- Connection refused, DNS/socket failure or timeout raise `TransportError` whose message
  names the base URL and says the orchestrator server may not be running. The message,
  and every other string the adapter emits, **never contains the token**.

### B4. `tools_from_manifest` — manifest tool → MCP tool

For each manifest tool, in manifest order:

- `name` = `TOOL_PREFIX + tool["name"]`. Another server can expose the same names (the
  FilmCraft editor's MCP server, evaluated in spike 24, has `render_preview` and
  `project_inspect`), so an unprefixed name would let an agent call the wrong server's tool.
- `description` = the manifest description; if `asynchronous`, append
  `" Asynchronous: answers 202 with a job record; poll pipeline_report_jobs for its state."`
- `inputSchema` = the manifest `input_schema` made **self-contained**: every
  `"$ref": "#/components/schemas/X"` is rewritten to `"#/$defs/X"`, and `$defs` holds the
  transitive closure of components that tool references (rewritten the same way) — not all
  components. Recursive references must terminate. A tool with no references has no
  `$defs`. A reference to a component that does not exist raises `ValueError`.
  **`discriminator.mapping` values are references too**: OpenAPI writes them as bare
  strings, not under a `$ref` key, so they are rewritten and counted toward the closure
  the same way. (Found by the implementer: `draft_script`, `revise_script`,
  `propose_shots` and `revise_shot` otherwise kept `#/components/` in their schema.)
- `annotations` = `{"readOnlyHint": True}` for `GET`, `{"readOnlyHint": False}` otherwise.
- **Upload operations (`http.body == "multipart"`) are excluded.** An MCP tool cannot carry
  file bytes sensibly, and having the adapter read arbitrary local paths for an agent is a
  surface this contract does not grant. Use the CLI's `--file` for uploads. This is an
  explicit, documented omission, not a silent one.
- The input manifest is not mutated.

### B5. `McpServer.handle` — JSON-RPC 2.0

| Message | Response |
|---|---|
| `initialize` | `protocolVersion`: the client's requested version if it is in `SUPPORTED_PROTOCOL_VERSIONS`, else `SUPPORTED_PROTOCOL_VERSIONS[0]`; `capabilities: {"tools": {"listChanged": false}}`; `instructions` includes: tools for stages that are not ready are hidden, call `pipeline_setup_status` to see their status and how to enable them, and project jobs run in submission order within two classes (queued short jobs—turntables, location/scene builds, stills, previews—go before long jobs; agy audio reviews keep their own lane); `serverInfo: {"name": "shotwright", "version": <package version>}` |
| any notification (no `id`) | `None` — including `notifications/initialized` and `notifications/cancelled`. An unexpected failure while handling one is written to stderr, never dropped. |
| `ping` | `result: {}` |
| `tools/list` | fetch `GET /tool-manifest` **fresh**, answer `{"tools": tools_from_manifest(...)}` using only its ready-stage `tools` array, and keep that manifest for routing calls. Hidden blocker metadata is not published as MCP tools. No pagination. |
| `tools/call` | see below |
| any other method | error `-32601` |
| not an object / no `jsonrpc: "2.0"` / no string `method` | error `-32600`, `id` echoed when it is a string or integer, else `null` |

`tools/list` failures — `TransportError`, a non-200 status, or a body that is not a
manifest — are JSON-RPC error `-32603` whose message says why. A manifest is unusable,
and fails discovery rather than the later call, if any tool lacks a string `name`, or an
`http` block with string `method` and `path`, list `path_params` and `query_params`, and
`body`. Never an empty tool list:
an empty list would look like a server with no tools.

**`tools/call`.** If no manifest is held yet, fetch one first, as `tools/list` does.

- If the cached manifest contains a callable tool with non-empty `requires_stages` or
  `requires_any_stages`, or its `hidden_tools` metadata identifies the requested operation,
  refresh `GET /tool-manifest`
  before deciding whether to dispatch. This refresh evaluates the server's current setup
  status. If the refresh still hides the operation, return a **tool error** (`isError: true`)
  naming the tool and each blocking stage, status and reason, and tell the caller to run
  `pipeline_setup_status`. If the stage is ready now, dispatch using the refreshed tool
  definition, even if the last `tools/list` hid it. A call that had to fetch its first
  manifest already has a current status snapshot and does not immediately fetch it again.
- Operations without stage requirements use their cached tool definition without a
  readiness refresh. Thus a cached `tools/list` does not trigger another setup-status
  evaluation for an ungated call.
- A name that is neither a published tool nor known hidden (not prefixed, genuinely
  unknown, or an excluded upload operation) remains JSON-RPC error `-32602`.
- `arguments` absent or `null` means `{}`; any other non-object is `-32602`. (`null` is
  accepted deliberately, for interoperability with clients that send it for no-argument
  tools.)
- **Argument routing**, from the tool's `http` block: each `path_params` name is
  substituted into the template, percent-encoded with `urllib.parse.quote(str(v), safe="")`.
  **Encoding alone does not isolate a segment**: the server percent-decodes the path
  before route matching, so `"p/assets/categories"` sent as `p%2Fassets%2Fcategories`
  reaches a *different operation* with the same verb, bypassing whatever approval the
  client gave for the named tool. So a path value that is empty, `"."`, `".."`, or
  contains `/` is a tool error naming the argument, and is never sent. (Found in review.) each `query_params` name present in
  the arguments is sent as a query pair — a list becomes repeated pairs, `bool` becomes
  `"true"`/`"false"`, `None` is omitted; when `body == "json"` and `payload` is present,
  it is sent as the JSON body.
- A missing required path parameter, or an argument the tool does not declare, is a
  **tool error** (below) naming the argument — not a protocol error — so the model can
  correct itself. The adapter does not otherwise validate against the schema; the server
  does, and its 422 is reported as a tool error.
- `TransportError` → tool error carrying the transport message.

**Tool results.** Every completed HTTP exchange is a `result` (never a JSON-RPC error),
with `isError` true exactly when the status is not 2xx:

- JSON response: one text content block whose text is
  `json.dumps({"http_status": status, "body": <decoded JSON>}, ensure_ascii=False)`.
  The status matters: `202` is how an agent learns a job was queued rather than done.
- `image/png|jpeg|webp` (`asset_preview`): one `{"type": "image", "data": <base64>,
  "mimeType": ...}` block.
- Any other content type (`asset_browser`'s HTML): one text block with the body decoded as
  UTF-8 (`errors="replace"`), preceded by nothing.
- A tool error that never reached the server (missing argument, transport failure):
  `isError: true` with one text block `{"error": "<message>"}`.

### B6. `serve_stdio`

- Reads `stdin` as **bytes**, one JSON-RPC message per line, decoded as UTF-8. On Windows
  the text-mode `sys.stdin` is the ANSI code page, so `main` passes `sys.stdin.buffer` and
  `sys.stdout.buffer`.
- Blank lines are skipped. A line that is not valid JSON or not valid UTF-8 answers
  `-32700` with `id: null`; `NaN`, `Infinity` and `-Infinity` are not JSON and are
  rejected the same way. A JSON array (a batch) answers `-32600` with `id: null`.
- Each response is `json.dumps(..., ensure_ascii=False)` encoded UTF-8 with
  `errors="backslashreplace"`, followed by `\n`, then flushed. A lone surrogate (legal in
  a JSON `\ud800` escape, not encodable as UTF-8) can only occur inside a JSON string, and
  there `backslashreplace` yields exactly its JSON escape — so no input can make encoding
  raise and end the loop. (Found in review: `"id": "\ud800"` previously killed it.) **Nothing else is ever written to stdout** — not a log line, not a warning.
  Diagnostics go to stderr.
- Returns at end of input. Requests are handled sequentially; a long synchronous call
  delays the next message. (Accepted for this version; async operations return 202
  promptly, so only synchronous operations block.)

## Part C — launching the server, and the one token source

The adapter is useless unless the server can be started with the same token, and until
now the only way was a Python snippet passing `token=` in source. Both entry points read
the token from the same place, through one module, so they cannot disagree about it.

### C1. `orchestrator/platform/loopback_token.py` — binding interface

```python
TOKEN_ENV = "SHOTWRIGHT_TOKEN"
INVALID_TOKEN_MESSAGE: str          # names TOKEN_ENV and the rule; never contains a token

class TokenError(Exception):
    """The token is missing, malformed, or exposed on the command line.
    Its message never contains the token."""

def is_valid_token(token: str) -> bool        # non-empty, every char in 0x21-0x7E
def read_token(argv: Sequence[str]) -> str
```

`read_token` reads `os.environ[TOKEN_ENV]` and raises `TokenError`, in this order: absent
or empty (message names `TOKEN_ENV`); not valid (`INVALID_TOKEN_MESSAGE`); contained in
any element of `argv` (says it must not be passed on the command line, and names
`TOKEN_ENV`). Standard library only.

`orchestrator/api/mcp.py` uses it and keeps no copy of these rules: `mcp.TOKEN_ENV`
remains importable (it is the same object), `LoopbackTransport` validates with
`is_valid_token`, and `mcp.main` uses the same token source for startup and requests.

The `shotwright start` CLI command uses the same gated launcher as MCP, with idle shutdown
disabled. It returns after health and identity checks and reports the URL, settings file,
project root, stop command, and measured `jobs_outlive_ai_session` result. A failed launch
stops its child and prints the redacted log tail. An already-running server is never replaced;
an idle-shutdown server is identified with the two commands that replace it. `shotwright stop`
accepts `--port` to name the server's address when the settings file does not. Starting it inside
an AI app may still inherit that app's Job Object, so its
lifetime warning tells the user to run it in their own terminal before opening the app.

### C2. `orchestrator/api/launch.py` — `shotwright-serve`

```python
def main(argv: Sequence[str] | None = None) -> int
```

`python -m orchestrator.api.launch [--settings settings.toml] [--project-root DIR] [--exit-on-stdin-eof]`,
and a console script `shotwright-serve = "orchestrator.api.launch:main"`. (Not `serve.py`:
`orchestrator/api/__init__.py` exports the function `serve`, and a submodule of that name
would replace the attribute.)

- The token comes from `read_token(argv)`; a `TokenError` prints its message to stderr and
  returns `2`. **No token is ever generated or printed**: a printed token lands in
  terminal scrollback and logs. The error points to `shotwright setup` (to create and
  store `SHOTWRIGHT_TOKEN` without displaying it) and, as a manual alternative, the
  non-displaying PowerShell `SetEnvironmentVariable` snippet from `README.md`.
- Settings: `load_settings(path, verify_paths=False)` when `--settings` is given, else
  `Settings()`; then `--project-root` overrides `project_root`; **then**, when `--settings`
  was given, `check_paths_exist` runs on the final settings and any issue is a
  `SettingsError` — this process does start adapters, unlike the MCP client. Verifying
  before the override (as first written here, and as the CLI still does) made
  `--settings` with `--project-root` fail whenever the file's own `project_root` did not
  exist, although it was about to be replaced. (Found end to end.) Finally the project
  root is checked through `ProjectRoot(...)`, so a missing one is reported before
  uvicorn starts.
- Every diagnostic either entry point prints that quotes user input (settings and path
  errors) passes through `loopback_token.redact(text, token)`: a token pasted into the
  wrong place in `settings.toml` would otherwise be quoted back. (Found in review.)
- **Known limit, not addressed:** uvicorn's access log records request URLs. The adapter
  sends the token only as a header, but a client that puts it in a query string would
  have it logged. Tracebacks propagating from `serve` are not redacted either.
- Then it reads `SHOTWRIGHT_INSTANCE_ID` from the environment (if present and non-empty)
  and calls `serve(settings, token, ...)` (passing `instance_id=...` when set, and
  `settings_path` plus the `idle_shutdown` launch mode, so the authenticated server identity
  reflects the loaded files and lifecycle, and `exit_on_stdin_eof=True` when
  `--exit-on-stdin-eof` is passed) from
  `orchestrator.api.app`, imported at module level as `serve` so a test can replace
  `launch.serve`. `GET /health` (unauthenticated) returns `status`, `instance_id`, and
  `jobs_outlive_ai_session`; when the latter is false it also returns `lifetime_warning`,
  which distinguishes a known Windows kill-on-close policy from a lifetime that
  could not be determined (including any Job Object inherited from the client's host). When `exit_on_stdin_eof` is enabled,
  a daemon thread watches stdin for EOF and triggers uvicorn's normal graceful shutdown
  (`server.should_exit = True`, running lifespan shutdown and `JobRunner.shutdown()`);
  without the flag, `serve` behaviour is unchanged.
  `GET /server-info` is token-gated and returns the resolved `settings_file` (or `null` for
  built-in defaults), resolved `project_root`, `settings_changed`, and
  `idle_shutdown_enabled`. No paths are added to public `GET /health`.
- `SettingsError` and `ContainmentError` (a missing project root) raised before serving
  starts print to stderr and return `2`. Nothing else is caught: a failure while serving
  is a real failure and propagates.
- Returns `0` when `serve` returns.

## Part D — reference documents as MCP resources

Agents driving the pipeline need the project's hard-won production guidance (first: what
makes a generated scene read as real rather than CGI) in the same session as the tools.
The adapter publishes such documents as read-only MCP **resources**. They are static files
shipped inside the package; reading one never contacts the orchestrator server, so it works
while the server is down.

### D1. Where the documents live

- Markdown files in `orchestrator/api/mcp_resources/`, shipped as package data
  (`pyproject.toml`: `[tool.setuptools.package-data]`, `"orchestrator.api" =
  ["mcp_resources/*.md"]`). Not under the repository's top-level `references/`, which holds
  third-party reference frames and is never packaged.
- Read with `importlib.resources.files("orchestrator.api") / "mcp_resources" / <file>`,
  decoded as UTF-8, **on every read** (no cache), so an edited document is served without a
  restart. Plain resources return the packaged file's exact text using the standard library
  alone. Field resources with `schema_model` set (`camera-profile-fields` -> `"CameraProfile"`,
  `script-fields` -> `"Script"`, `shot-fields` -> `"Shot"`) return the packaged text
  followed by the generated `<Model>.model_json_schema()` under `## <Model> JSON Schema`,
  built in-process at read time with no transport call.

### D2. The registry — binding interface

```python
RESOURCE_URI_PREFIX = "shotwright://references/"

@dataclass(frozen=True)
class ReferenceResource:
    slug: str          # URI suffix, e.g. "scene-realism"
    file: str          # file name inside mcp_resources/, e.g. "scene_realism.md"
    title: str         # human-readable
    description: str   # one sentence: what it is and when an agent should read it
    schema_model: str | None = None  # append live entities.<schema_model> JSON schema on read

REFERENCE_RESOURCES: tuple[ReferenceResource, ...]   # the single source; order = list order
```

`REFERENCE_RESOURCES` holds these entries, in this order:

| Slug | File | Read before |
|---|---|---|
| `scene-realism` | `scene_realism.md` | building, dressing or lighting a 3D scene |
| `horror-direction` | `horror_direction.md` | planning a horror scene or sequence (tension plan, viewer knowledge, escalation, scares) |
| `cinematography` | `cinematography.md` | framing, moving or lighting a shot, or emulating a recording device |
| `sound-design` | `sound_design.md` | spotting, designing, mixing or revising sound |
| `preview-review` | `preview_review.md` | judging a preview, take or edit |
| `camera-profile-fields` | `camera_profile_fields.md` | creating or revising a `CameraProfile` (includes live `CameraProfile` JSON schema) |
| `script-fields` | `script_fields.md` | drafting or revising a `Script` (includes live `Script` JSON schema) |
| `shot-fields` | `shot_fields.md` | proposing or revising a `Shot` (includes live `Shot` JSON schema) |

Each entry's description is one sentence saying when to read it, and the three field
references share the patch merge rule (non-empty objects merge recursively into model-typed
fields and matching-discriminator union fields; `{}`, mappings, lists, scalars, `null`, and
union objects switching discriminator replace whole). A resource's URI is
`RESOURCE_URI_PREFIX + slug`. The craft documents are the packaged, self-contained guidance.
The Claude Code skills under `.claude/skills/` point to them, and their evidence IDs trace to
`docs/filmmaking-knowledge/PROFESSIONAL_SOURCES.md`.

### D3. Protocol additions to `McpServer.handle`

| Message | Response |
|---|---|
| `initialize` | as B5, plus `capabilities.resources = {"subscribe": false, "listChanged": false}` and a top-level `instructions` string that names every resource URI and says when to read each one: `scene-realism` before building, dressing or lighting a 3D scene; `horror-direction` before planning a horror scene or sequence; `cinematography` before framing, moving or lighting a shot; `sound-design` before spotting or mixing sound; `preview-review` before judging a preview, take or edit; `camera-profile-fields` before creating or revising a `CameraProfile`; `script-fields` before drafting or revising a `Script`; `shot-fields` before proposing or revising a `Shot` |
| `resources/list` | `{"resources": [{"uri", "name": slug, "title", "description", "mimeType": "text/markdown"}, ...]}` in registry order. Static: needs no manifest and makes **no** transport request. No pagination. |
| `resources/templates/list` | `{"resourceTemplates": []}` |
| `resources/read` | params must be an object with a string `uri`, else `-32602`. A URI not in the registry is error `-32002` (the MCP "resource not found" code) whose message quotes the URI. Otherwise `{"contents": [{"uri", "mimeType": "text/markdown", "text": <file text>}]}` (with `<Model>.model_json_schema()` appended when `schema_model` is set). |
| `resources/subscribe`, `resources/unsubscribe` | `-32601` (subscribe is advertised as unsupported) |

- A registered document that is missing or unreadable from the package is `-32603` naming
  the file — a packaging defect, never an empty `text`.
- `resources/read` makes **no** transport request.
- Everything in B5 about tools is unchanged; `tools/list` still lists only tools.

### D4. Documentation

`README.md`'s MCP section gains one sentence saying the adapter also serves the reference
documents as resources and naming the `scene-realism` URI.

## Part E — Round S10: read back current scene entities

The following GET operations are read-only. They do not enqueue a job, require a setup
stage, or change a record:

| Operation | HTTP route and parameters | Response |
|---|---|---|
| `get_episode` | `GET /projects/{project_id}/episodes/{episode_id}`; path: `project_id`, `episode_id` | `{episode: <Episode + expected_version>, scripts: [compact Script heads], shots: [compact Shot heads]}`. Shots follow the Script beat order used by cut assembly; Shots without a mapped beat follow in `episode.shot_ids` order. If Script orderings conflict, the read falls back to `episode.shot_ids` so an unfinished Episode remains readable. Each Shot summary has `shot_id`, `version`, `narrative_beat`, `duration_sec`, `location_id`, `camera_profile`, `status`, `latest_output_id` (newest still, preview or master, otherwise null), and `expected_version`. Script summaries are ordered by the first mapped Shot in story order, then `script_id`; each has `script_id`, `version`, `logline`, and `expected_version`. For derivation, pass the Episode token as `expected_episode_version` and each Shot token in `expected_shot_versions`. |
| `get_script` | `GET /projects/{project_id}/episodes/{episode_id}/scripts/{script_id}`; path: `project_id`, `episode_id`, `script_id` | Full current Script plus `expected_version`; use it for `revise_script` or as `derive_script_scene_plan.expected_version`. |
| `get_shot` | `GET /projects/{project_id}/episodes/{episode_id}/shots/{shot_id}`; path: `project_id`, `episode_id`, `shot_id` | `{shot: <full Shot + expected_version>, camera_profile: {camera_id, version, expected_version}, location: {location_id, version, expected_version} | null}`. CameraProfile and Location fields name their current heads. Use each head token for its matching revise call or in the derivation maps. |
| `get_camera_profile` | `GET /projects/{project_id}/camera-profiles`; path: `project_id`, optional query: `camera_id` | With `camera_id`, the full current CameraProfile plus `expected_version`; without it, `{profiles: [...]}` with compact profile summaries, each carrying `camera_id`, `profile_name`, `version`, `camera_mode`, camera position/target, focal length, depth of field, focus distance, exposure, and `expected_version`. |

`get_location` also returns its current mutation token as `expected_version`. Pass it to
`revise_location`, or in `expected_location_versions` for derivation. A token is separate
from an entity's content `version`. Results from `create_episode`, `create_location`,
`create_camera_profile`, `draft_script`, `propose_shots`, `revise_location`,
`revise_camera_profile`, `revise_script`, and `revise_shot` carry `expected_version` on
each returned entity. `derive_script_scene_plan` returns compact `script`, `episode`,
`shots`, and `locations` heads; each head has the same `expected_version` field.

A `version_conflict` response retains `expected`, `actual`, and `current`, and also returns
top-level `expected_version: actual`. `expected_version` is the current mutation token to
pass on the next matching revise call; `current.version` remains the content version and
can differ.

## Part F — compact job selection and material previews

`report_jobs` accepts an optional repeated `job_type` query parameter with one or more
exact `AdapterKind` values. Unknown values produce `422 validation_error` and name all
known types. For an unfiltered list, rows omit null and empty fields except that `error` is
always present (null when there is no error). Rows contain `job_id`, `type`, `state`,
`created_at`, `started_at`, `finished_at`, `elapsed_sec` (rounded to 0.01 seconds),
`progress`, `current_phase`, any valued `run_id`, `episode_id`, `shot_id`, and `target_id`,
and the available `queued_sec`, `jobs_ahead`, and `waiting_for` queue context. Failures
retain the flat `error_kind` and `error_message` names, plus the compact `error` object;
`error_message` is capped at 250 characters and `error.message` is an 80-character preview;
the nested `truncated` flag marks a shortened preview. Rows also retain nonempty `attempts`,
resource metrics, and nonzero resource reservations. Rows contain `output_ids` and one
`output_path` when present. A row keeps one output id unless the job reports several;
rows include at most 2 ids and `output_ids_omitted` counts any remaining ids. `job_id`
lookup with `detail=true` returns the full record. The response
includes a `detail_hint` naming `report_jobs` and `wait_for_job`; a query for one `job_id`
retains today's compact detail, and `detail=true` retains the full record. Each
row with warnings includes `warnings_summary`, a compact count by warning code without
messages. `include_traceback=true` includes tracebacks in listed rows. The default list
is paged with `limit` (1–100) and `offset`.

`get_surface_map_preview` returns one labelled image sheet through the existing image
envelope. It includes each verified material map present, plus a low-side-light swatch
computed from diffuse, normal and roughness. The swatch is an
approximation, not a Blender render. A `metallic` map is included when the manifest has
one; the current MatFuse output also has a `specular` map. `generate_surface_maps.prompt`
and the stored material texture prompt have a 300-character limit. The optional
`generate_prop_reference.prompt` has a 1000-character limit; its `subject` has a
300-character limit, and measurements in its text tend to produce diagrams instead of
photographs.

## Part G — Round S11b: revise Locations with less repeated input

`create_location` and `revise_location` accept `script_source_location_id` and optional
`script_source_version` (current source version when omitted). The source must be another
Location in the same project. At submission, copy its `build_script`,
`structure_asset_ids`, and `material_overrides`; validate every bound asset and name any
missing asset in the error. On `revise_location`, target-only `structure_asset_ids` are
kept after the source's list without duplicates unless `structure_asset_ids` is sent
explicitly (`create_location` stays unchanged). The response's `script_source` is
`{location_id, version}`, adding `kept_structure_asset_ids` and
`dropped_material_overrides` when non-empty.
On both create and revise, `script_patch` may accompany the source and applies to the
copied script; each `old_text` must match exactly once. Fields sent in `location` or
`changes` override copied fields, and placement operations apply to the current head list.

`revise_location` keeps the `{location, invalidated}` response. `location` is compact and
contains `location_id`, `version`, `expected_version`, `changed_fields`,
`build_script_fingerprint`, `placement_count`, and `changed_placements` as
`[{index, placement}]`. It does not include the full placement list; `get_location` still
does.

A mutating tool body may be omitted when its request model has no required fields. Its
`payload` remains in the tool schema as optional, with the model's object schema intact.
This includes `cancel_job` and other no-required-field bodies.

If a prop reference, prop turntable, or Location build report is requested before its
producer finishes, return the standard `not_finished` error with `job_id` and `state` in
`details`; its message names both. A failed producer names its job. `build_scene` reuses
a verified prior Location structure when the current script and bound structure assets
match. It still builds a new Shot scene with the current
placements, materials, environment, and dimensions. A structure-input mismatch refuses
with the changed input named. An `AssetPlacement.shading_overrides` object whose values
are all `null` means no overrides.

## Test rules

- No GPU, Blender, ComfyUI or network beyond loopback.
- Drive `McpServer` through a `Transport` that forwards into the real app built by
  `create_app` (Starlette `TestClient` with `base_url="http://127.0.0.1:8765"`, adding the
  token header itself), so routing is exercised against the real route table rather than
  a fake one.
- `LoopbackTransport` is tested against a stdlib `http.server` on `127.0.0.1:0` in a
  thread: it sends the token, does not follow a 3xx, and ignores `HTTP_PROXY` /
  `http_proxy` set to an address that would fail.
- Required cases, at minimum: query parameters present in the manifest for all four asset
  operations; `/tool-manifest` equals `build_manifest(app)` and is not in the OpenAPI
  schema; every published MCP name carries the prefix and no published `inputSchema`
  contains `#/components/`; `create_asset` is absent; a path value `"../x"` stays inside
  its segment; a mutating call through the adapter succeeds with the token and the HTTP
  surface still refuses it without one; a 4xx is `isError: true` with the body intact; an
  async operation's 202 survives into the result text; an unknown tool is `-32602`; a
  notification gets no response; malformed JSON is `-32700`; `main` with no token returns
  `2` and writes nothing to stdout; no output anywhere contains the token.
- Part D, at minimum: `initialize` advertises `resources` and its `instructions` names the
  `scene-realism` URI; `resources/list` and `resources/read` succeed through a transport
  that **fails the test if called at all**; the listed URIs equal the registry's;
  `resources/read` returns the packaged file's exact text for plain resources, and the
  packaged text followed by a schema equal to `<Model>.model_json_schema()` for
  `camera-profile-fields`, `script-fields`, and `shot-fields`; an unknown URI is `-32002`; a
  missing or non-string `uri` is `-32602`; `resources/templates/list` is empty;
  `resources/subscribe` is `-32601`; a registry entry whose file does not exist yields
  `-32603` (patch the registry, do not delete the real file); `tools/list` contains no
  resource; and every `ReferenceResource.file` in the shipped registry exists.
