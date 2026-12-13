# Contract — One-step setup, settings resolution, and stage readiness

This contract governs per-user settings resolution, `shotwright setup`, the `setup_status`
API/CLI/MCP operation, and `shotwright-mcp` auto-start ownership. Phase 1 covers local
detection, validation, configuration, and status reporting with no network downloads;
Phases 2–4 extend the same registry and contract.

## 1. Settings resolution order (`orchestrator/platform/settings.py`)

`shotwright`, `shotwright-serve`, and `shotwright-mcp` resolve configuration through the
single helper `resolve_settings` / `resolve_settings_path`:

1. **Explicit `--settings <path>` flag** (`source = "flag"`). Fails with `SettingsError` if
   the file does not exist or is invalid.
2. **`SHOTWRIGHT_SETTINGS` environment variable** when non-empty (`source = "env"`). Fails
   with `SettingsError` if the target does not exist or is invalid.
3. **Per-user default file** (`source = "user_default"`):
   - Windows: `%APPDATA%\Shotwright\settings.toml` (falling back to
     `~/AppData/Roaming/Shotwright/settings.toml` when `APPDATA` is unset).
   - Elsewhere: `$XDG_CONFIG_HOME/shotwright/settings.toml` when `XDG_CONFIG_HOME` is
     non-empty, else `~/.config/shotwright/settings.toml`.
4. **Built-in defaults** (`source = "builtin_default"`): when no file exists at any of the
   above locations, `Settings()` defaults are used without path checks so existing tests
   and pre-configured machines continue working unchanged.

**Credential and containment invariants.**
- Secrets must never be written to `settings.toml`. `[credentials]` stores
  environment-variable *names* only, and unknown keys remain rejected (`extra="forbid"`).
- **Configuration root (`orchestrator/platform/containment.py`):** every directory
  creation and file write during setup and MCP auto-start (`settings.toml`, timestamped
  backups, staging temp files, POSIX `loopback_token`, `shotwright-serve.log`, and new
  `project_root` directories) passes through `ensure_root_directory` / `ProjectRoot`.
  For configuration files, the resolved settings directory (e.g., `%APPDATA%\Shotwright`,
  `$XDG_CONFIG_HOME/shotwright`, or the resolved parent of `--settings`) is wrapped in an
  explicit contained `ProjectRoot` outside any project root.
- **Target path resolution and link rejection:** explicit `--settings` and
  `SHOTWRIGHT_SETTINGS` paths (such as `--settings config/settings.toml`) are normalized
  to absolute paths without dereferencing symlinks or Windows junctions. A settings path
  that is a symlink or junction, or has a symlink/junction parent directory, is rejected
  with `ContainmentError` before any backup or write occurs; `shotwright setup` creates a
  new file at an absent `--settings` or `SHOTWRIGHT_SETTINGS` target with the same checks,
  and the absolute path is used for the `.mcp.json` snippet.

**Skipped stages in `check_paths_exist`.** When `[setup].skipped_stages` contains `"blender"`,
`"ffmpeg"`, or `"comfyui"`, `check_paths_exist` skips path existence checks for that stage's
paths (`binaries.blender_exe`, `binaries.ffmpeg_exe`, and
`binaries.comfyui_root` / `image_models.weights_dir` respectively). Stages with an `enabled`
flag (`trellis`, `matfuse`, `stable_audio`, `minimax_h3`, `indextts2`, `freesound`)
already skip path checks when `enabled = false`.

## 2. Loopback token handling (`orchestrator/platform/loopback_token.py`)

- `shotwright setup` keeps an existing valid `SHOTWRIGHT_TOKEN` found in the process
  environment or user-environment backend.
- If absent, it generates one with `secrets.token_hex(32)` and persists it through
  `UserEnvironmentBackend`:
  - **Windows:** writes `HKCU\Environment\SHOTWRIGHT_TOKEN` via `winreg` and broadcasts
    `WM_SETTINGCHANGE` (`"Environment"`) via `SendMessageTimeoutW` (using pointer-sized
    `PDWORD_PTR` result and checking the return value) so newly opened terminals inherit
    it. If the broadcast fails, setup reports a warning that the token was stored but new
    terminals may need a sign-out.
  - **POSIX:** atomically writes `loopback_token` inside the contained configuration root
    with `0600` permissions and prints `export SHOTWRIGHT_TOKEN="$(cat '<path>')"` for
    the user's shell profile.
- The token value is never printed to stdout/stderr, never logged, and never written to
  `settings.toml`. Any diagnostic quoting user input passes through `loopback_token.redact`.

## 3. Stage registry (`orchestrator/platform/setup.py`)

`STAGE_REGISTRY` is the single table-driven source used by both `shotwright setup` and
`setup_status`. Each entry declares `stage_id`, `label`, `optional`, `installable` (always
`False` in Phase 1), `has_enabled_flag`, `settings_paths`, `sources` (from pinned sources and
revisions), candidate detection, validation (reusing `orchestrator/platform/doctor.py`
per-stage callables), apply/disable transforms, and read-only status inspection.

| Stage ID | Optional | Controlling settings | Phase 1 installable |
|---|---|---|---|
| `blender` | No | `binaries.blender_exe` | `False` |
| `ffmpeg` | No | `binaries.ffmpeg_exe` | `False` |
| `comfyui` | No | `binaries.comfyui_root`, `image_models.weights_dir`, `image_models.default_profile` | `False` |
| `trellis` | Yes | `trellis.*` (`enabled` flag) | `False` |
| `matfuse` | Yes | `matfuse.*` (`enabled` flag) | `False` |
| `stable_audio` | Yes | `stable_audio.*` (`enabled` flag) | `False` |
| `minimax_h3` | Yes | `minimax_h3.*` (`enabled` flag) | `False` |
| `indextts2` | Yes | `indextts2.*` (`enabled` flag) | `False` |
| `qwen_review` | Yes | `qwen_review.*`, `setup.skipped_stages` | `False` |
| `freesound` | Yes | `freesound.*` (`enabled` flag), `credentials.freesound_*` | `False` |
| `ntsc_pipe` | Yes | `binaries.ntsc_pipe_exe`, `setup.skipped_stages` | `False` |

### Detection and validation rules

- **Candidate detection:** searches `PATH`, common Windows/POSIX install directories (such as
  `%ProgramFiles%\Blender Foundation` and `ffmpeg`), existing settings values, and
  `models.model_roots` / `image_models.weights_dir`. Non-existent paths (including
  unconfigured built-in defaults) are never returned as candidates, and `PATH` / standard
  install locations take precedence over unconfigured built-in fallback paths when no
  user settings file exists. Built-in default detection compares against each Pydantic
  field's `model_fields[...].default` rather than a separately imported constant.
- **Pinned weight verification:** `"found"` and `"pointed"` for pinned weights
  (ComfyUI image weights, Stable Audio, TRELLIS, and MatFuse) consistently require size
  then SHA-256 verification (never falling back to filename-only presence). Files are
  matched by filename and exact byte size first; SHA-256 is computed **only** when byte
  size matches (or when a `PinSpec` has no recorded size). `doctor` retains its cheaper
  presence/size check.
- **Doctor reuse:** binary/install validation calls the per-stage functions in
  `orchestrator/platform/doctor.py` (`check_blender_binary`, `check_ffmpeg_binary`,
  `check_comfyui_install`, `check_trellis`, `check_matfuse`, `check_stable_audio`,
  `check_ntsc_pipe`).
- **Spike-resident runtimes (`minimax_h3`, `qwen_review`):** report `"not yet installable or
  relocatable; skip"` when absent, and report found when the repo-relative `spikes/_work`
  runtime already exists.
- **Recording choices and post-apply status:** stages with an `enabled` flag record
  disabled/skipped as `enabled = false`; stages without `enabled` record skipped choices
  in `[setup].skipped_stages`. Setup must never invent admission reservations for stages
  whose settings contract requires operator-chosen reservations (`trellis`, `matfuse`,
  `stable_audio`, `minimax_h3`, `indextts2`): pointing at or detecting `trellis` or
  `matfuse` without explicit reservations records the validated paths with
  `enabled = false`, status `"misconfigured"`, and `next_step` naming
  `required_vram_gb`, `required_ram_gb`, `required_disk_gb`, and `enabled`. The wizard
  may show reference-machine values for missing reservation fields as a suggestion, filling
  only missing fields upon explicit interactive confirmation or explicit non-interactive
  opt-in (answers-file entry or `--accept-reference-reservations`) and never overwriting
  explicit or existing values. After applying a stage choice, the wizard derives
  each row's reported status and next action from the resulting settings via that stage's
  `status_fn` so disabled optional stages are never reported `ready`/`pointed` with
  `next_action = "None."`.
- **Atomic write & backup:** existing `settings.toml` is backed up atomically to a
  timestamped file (`settings.toml.bak.<UTC timestamp>`) in the same contained
  configuration root before atomically writing the new file through `ProjectRoot`.

## 4. `shotwright setup` CLI and non-interactive exit codes

`shotwright setup` is a CLI-only command (never an HTTP route or MCP tool). It is
re-runnable and idempotent, finishes with non-deep `doctor`, and prints a `.mcp.json` snippet
referencing the installed `shotwright-mcp` path and `${SHOTWRIGHT_TOKEN}` only.

Non-interactive flags: `--non-interactive`, `--answers <file.toml|.json>`, `--project-root`,
`--settings`, `--stage STAGE=PATH`, `--skip STAGE`, `--accept-found`,
`--accept-reference-reservations STAGE`, `--json`.

| Exit code | Meaning |
|---|---|
| `0` (`SETUP_EXIT_COMPLETE`) | Valid settings written, token present/stored, project root exists, and every non-optional stage (`blender`, `ffmpeg`, `comfyui`) is `ready` or `pointed`. |
| `3` (`SETUP_EXIT_INCOMPLETE`) | Valid settings written, token present/stored, project root exists, but one or more non-optional stages were skipped or left unresolved. |
| `1` (`SETUP_EXIT_FAILED`) | Invalid `--stage` path, invalid `--answers`, token validation/storage failure, or write failure. |
| `2` (`SETUP_EXIT_USAGE`) | Invalid CLI arguments. |

## 5. `setup_status` operation

`setup_status` (`GET /setup-status`) is a read-only, non-creator-only operation in
`OPERATIONS` (automatically published in OpenAPI, `/tool-manifest`, `pipeline_setup_status`
in MCP, and `shotwright setup-status` in CLI).

- Starts no workers or subprocess probes (CLI diagnostic operations skip `JobRunner`
  construction entirely), writes nothing (Freesound uses lock-free read-only token
  inspection `inspect_token_file_readonly`, reporting concurrent/unreadable reads as
  `"misconfigured"` / cannot confirm without creating a `.lock` file), and triggers no
  job reconciliation.
- Reports per-stage `status` in `{"ready", "skipped", "missing", "misconfigured"}`, `reason`,
  `settings_path` / `settings_paths`, `next_step`, and `source`:
  - `ready`: the stage is active (not skipped/disabled) and all required executables,
    directories, pinned weights, and credentials exist and pass static validation.
  - `skipped`: the stage was skipped (`stage_id` in `[setup].skipped_stages`, or
    `enabled = false` with no partial/stale paths configured).
  - `missing`: the stage's primary executable, install root, or runtime is not present on
    disk or `PATH` (nothing configured/found at that location). For `ffmpeg`, if
    `binaries.ffmpeg_exe` itself cannot be resolved, the stage is `missing` even if an
    unrelated `ffprobe` exists on `PATH`.
  - `misconfigured`: the stage is enabled or partially present, but its configuration is
    incomplete, inconsistent, or invalid (for example: `ffmpeg` is found without `ffprobe`,
    a configured binary path points to a directory rather than an executable file,
    `comfyui_root` exists without `python_embeded/python.exe` or valid `weights_dir`, an
    enabled optional stage lacks required sub-paths/reservations/credentials, or
    `stable_audio` paths are set while `enabled = false`).
- **Stable Audio's ComfyUI prerequisite:** when `stable_audio.enabled = true`, the
  `stable_audio` stage also checks the shared ComfyUI installation at
  `binaries.comfyui_root` with `doctor.check_comfyui_install` (portable root plus
  `python_embeded/python.exe`). It does not require the pinned image weights required by
  the separate `comfyui` stage. A missing ComfyUI root reports `stable_audio` as
  `missing`; an existing but invalid root, such as one without embedded Python, reports it
  as `misconfigured`. Once that runtime check passes, the stage still requires its own
  pinned Stable Audio weights and configured reservations before reporting `ready`.

## 6. MCP auto-start ownership (`orchestrator/api/mcp.py`)

Unless `--no-auto-start` is passed, `shotwright-mcp` probes the configured loopback address
on startup (`GET /health`, `GET /tool-manifest`, and token verification via `POST /health`
expecting HTTP `405` with `{"error": "http_error"}`), enforcing one overall wall-clock
deadline across connect, status line, headers, chunk framing, and bounded response body
reading on every probe:

- **Already running & token accepted:** connects without owning or stopping the server.
- **Port answers with rejected token (`401`), rejecting status (`403`/`500`/`302`), or
  non-Shotwright / oversized response:** fails with exit code `2` and a clear diagnostic
  without starting a second server.
- **Nothing answers:** generates a fresh per-spawn instance nonce (`secrets.token_hex(16)`),
  passes it to the child only through `SHOTWRIGHT_INSTANCE_ID` in the inherited
  environment, and launches `python -m orchestrator.api.launch --exit-on-stdin-eof`
  (passing `--settings` when resolved, `stdin=PIPE`, token only in inherited env,
  stdout/stderr redirected through the contained configuration root of the resolved
  settings file's directory — falling back to `default_settings_dir()` only when built-in
  defaults are in use — to `shotwright-serve.log`, on Windows assigned to a per-child
  kill-on-close Job Object with `CREATE_NO_WINDOW` + hidden console window, and on POSIX
  in `start_new_session=True`). `shotwright-serve` reads `SHOTWRIGHT_INSTANCE_ID` at
  startup (`null` when absent) and includes `"instance_id"` in the unauthenticated
  `GET /health` response. `shotwright-mcp` waits up to a bounded wall-clock timeout for
  readiness and owns the child process **only if the ready probe's `GET /health` reports
  that same `instance_id`** (and the child is still running). If a healthy Shotwright
  server answers with a different or absent `instance_id`, `shotwright-mcp` stops its own
  child if still running (cooperatively via stdin EOF, then forced tree kill if needed,
  never touching the other server) and connects as non-owner; if its own child exits
  before any healthy answer, it reports the exit code, log path, and redacted log tail.
- **Orderly shutdown & failure reporting:** on session end, `shotwright-mcp` closes the
  child's `stdin` pipe so `shotwright-serve --exit-on-stdin-eof` triggers uvicorn's
  normal graceful shutdown (lifespan shutdown and `JobRunner.shutdown()`), waits bounded,
  and if the child does not exit in time, forcibly terminates the entire child process
  tree (terminating and closing the per-child Windows Job Object or signalling the POSIX
  process group with `SIGKILL`), while keeping the parent-death Job Object backstop.
  Without `--exit-on-stdin-eof`, `shotwright-serve`'s behaviour is unchanged. On startup
  failure or timeout, it stops any child it started and reports the log path and the last
  redacted tail bytes bounded below by the launch offset.

## 7. Extension points for Phases 2–4

- **Phase 2 (pinned downloads):** sets `installable = True` on supported `StageSpec` entries,
  displays download size and licence, and inserts an `"install"` action alongside
  `"found"`, `"point"`, and `"skip"` without changing the registry shape or `[setup]` schema.
- **Phase 3 (isolated envs & relocations):** updates `minimax_h3`, `qwen_review`,
  `indextts2`, `trellis`, and `matfuse` detection/installers out of `spikes/_work`.
- **Phase 4 (implemented tool gating):** each `Operation` declares the setup stages it
  cannot work without in `requires_stages: tuple[str, ...] = ()`. Stage ids are checked
  against `STAGE_REGISTRY` when the operation table is imported; optional inputs or
  effects do not make an operation require a stage.
  - `create_app` injects one status provider into the app and its `setup_status` operation.
    The default is `get_setup_status(settings)`; tests may inject a controlled provider.
  - Each `build_manifest` call recomputes setup status from the server's settings and
    publishes only operations whose declared stages are all `ready`. `/tool-manifest`
    uses this filtered manifest. MCP `tools/list` fetches it fresh;
    `capabilities.tools.listChanged` remains `false`, so a client sees newly ready tools
    after reconnecting or listing again.
  - The HTTP routes and CLI commands remain registered and available regardless of stage
    status. Only manifest publication is gated.
  - The manifest carries blocker status and reason for known hidden operations so
    `tools/call` can return an `isError` tool result naming the tool and each blocking
    stage, and directing the caller to `pipeline_setup_status` for enablement steps.
    Genuinely unknown tool names remain JSON-RPC `-32602`.
