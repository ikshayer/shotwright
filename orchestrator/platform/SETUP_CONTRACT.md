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

The `agy_review` stage stores its executable, model, timeout and explicit
`upload_consent` under `[agy_review]`. Found means the configured executable resolves and
the bounded, no-shell `[resolved_executable, "--help"]` probe exits 0. Ready also requires
`upload_consent = true`. Setup does not inspect agy sign-in or quota. Readiness/status may
run this help probe; it never submits media or a prompt.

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
`setup_status`. Each entry declares `stage_id`, `label`, `optional`, `installable` (false for
non-downloadable stages and true for the Phase 2 pinned-weight stages), `has_enabled_flag`,
`settings_paths`, `sources` (from pinned sources and revisions), candidate detection,
validation (reusing `orchestrator/platform/doctor.py` per-stage callables), apply/disable
transforms, and read-only status inspection.

| Stage ID | Optional | Controlling settings | Phase 2 installable |
|---|---|---|---|
| `blender` | No | `binaries.blender_exe` | `False` |
| `location_sandbox` | Yes | `location_sandbox.profile_name`, `binaries.blender_exe` | `False` |
| `ffmpeg` | No | `binaries.ffmpeg_exe` | `False` |
| `comfyui` | No | `binaries.comfyui_root`, `image_models.weights_dir`, `image_models.default_profile` | `True` |
| `trellis` | Yes | `trellis.*` (`enabled` flag) | `True` |
| `matfuse` | Yes | `matfuse.*` (`enabled` flag) | `True` |
| `stable_audio` | Yes | `stable_audio.*` (`enabled` flag) | `True` |
| `minimax_h3` | Yes | `minimax_h3.*` (`enabled`, `runtime_dir`) | `False` |
| `indextts2` | Yes | `indextts2.*` (`enabled`, `runtime_dir`) | `False` |
| `agy_review` | Yes | `agy_review.*` (`upload_consent`), `setup.skipped_stages` | `False` |
| `qwen_review` | Yes | `qwen_review.*` (`runtime_dir`), `setup.skipped_stages` | `False` |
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
- **Phase 2 install pins:** `comfyui` installs the selected image profile's pins;
  `stable_audio` installs `STABLE_AUDIO_PINS`; `trellis` installs GGUF, safetensor,
  configuration, DINOv3, and BRIA pins; `matfuse` installs MatFuse and CLIP pins. Every
  install pin needs a recorded exact byte size and SHA-256. A future pin with `bytes = None`
  can still be found by hash, but cannot be installed until its exact size is recorded.
  Hugging Face page URLs remain the recorded `source`; setup derives a matching `/resolve/`
  download URL for page URLs at the same repository revision.
- **Destination paths:** ComfyUI weights go under `image_models.weights_dir` in their
  pinned category directories. Stable Audio uses its configured checkpoint and encoder
  paths, or the matching category paths under `image_models.weights_dir` when unset.
  TRELLIS model files go under
  `<trellis.comfyui_root or binaries.comfyui_root>/ComfyUI/models/Trellis2`; BRIA uses
  `trellis.rembg_model_path`, or `bria-rmbg.onnx` in that model directory when unset.
  MatFuse uses configured `matfuse.model_dir` and `matfuse.clip_dir`, or `matfuse` and
  `clip-ViT-B-16` directories under `image_models.weights_dir` when unset. Installed paths
  are applied through each stage's existing settings transform; reservations are never
  inferred from downloaded files.
- **Contained, verified downloads:** setup shows each file's pinned size, source, licence, and
  access requirement, total bytes, and free space on each destination volume before
  downloading. Before any download, it resolves every full destination path and refuses
  collisions between two pins (case-insensitive on Windows), naming both pins and the
  resolved path. It checks available space for every destination volume before the first
  download. A file already present with matching size and SHA-256 is reused. Other files
  stream to a temporary file beside the destination, within its configured root, then are
  checked for exact size and SHA-256 before atomic replacement. After all downloads and
  reuse, setup verifies the complete stage pin set again by exact size and SHA-256 before
  recording settings. Any interrupted or failed download removes its partial temporary
  file; interruption reports the file and confirms cleanup before preserving Click's
  interrupted exit status. Other failures identify the file and reason. All directory
  creation and writes use the path-containment helpers.
- **Licence acceptance and access:** interactive setup asks for one explicit yes/no
  confirmation per stage after showing the complete file/licence/access and disk-space
  summary. Non-interactive setup requires acceptance of every distinct licence ID used by
  that stage; `--accept-found` and existing settings do not accept licences. Stable Audio
  downloads require `HF_TOKEN` from the environment. The token is sent only as a Bearer
  header to `huggingface.co` hosts, is stripped on redirects to other hosts, and is never
  written to settings, reports, logs, errors, or output. Without a token, or on HTTP 401 or
  403, setup refuses the stage and explains that a Hugging Face token with access to the
  repository is required and how to request access.
- **Doctor reuse:** binary/install validation calls the per-stage functions in
  `orchestrator/platform/doctor.py` (`check_blender_binary`, `check_ffmpeg_binary`,
  `check_comfyui_install`, `check_trellis`, `check_matfuse`, `check_stable_audio`,
  `check_ntsc_pipe`).
- **Local runtimes (`minimax_h3`, `qwen_review`, `indextts2`):** their code and pinned
  static data ship in the `orchestrator` package. Each stage has one optional absolute
  `runtime_dir` setting. An explicit setting is authoritative. When unset, the shared
  resolver in `orchestrator/platform/runtime_locations.py` checks, in order, the existing
  `<user-runtimes-root>/<stage>` directory and then the existing legacy directory from its
  single `LEGACY_RUNTIME_PATHS` table; if neither exists it returns the user-runtimes path
  so status names the missing location. The Windows user-runtimes root is
  `%LOCALAPPDATA%/Shotwright/runtimes` (or `~/AppData/Local/Shotwright/runtimes` when
  unset); elsewhere it is `$XDG_DATA_HOME/shotwright/runtimes` (or
  `~/.local/share/shotwright/runtimes` when unset). H3's directory contains
  `local_runtime/` and `local_models/`; Qwen's contains `env/` and `model/`; IndexTTS-2's
  is the `index-tts` checkout containing its venv and checkpoints. `found` records the
  resolved absolute directory, and `point` validates and records a user-chosen directory.
  Status, setup detection, adapters, and model-free inspect operations use this resolver.
  These stages remain non-installable. Their missing/misconfigured reasons name the
  directory checked.
- **External agy review:** agy is not a local runtime and setup never signs in or checks
  account quota. The optional `agy_review` stage is found only after its resolved
  executable passes `--help`; it is ready only after explicit upload consent. The wizard
  explains that audio and joint-mode still frames are uploaded to Google through the
  user's own agy sign-in, results are not reproducible, and quota is limited. Interactive
  acceptance is a direct yes/no choice. Non-interactive setup requires
  `--accept-agy-upload-consent` or `accept_agy_upload_consent = true` in an answers file;
  `--accept-found` and a detected executable never imply consent.
- **Location build sandbox:** `[location_sandbox]` has `profile_name` (default
  `Shotwright.LocationBuilds`). Location builds run until completion or cancellation;
  there is no memory-limit setting. This optional stage is separate from `blender`, so script-built
  Locations can be unavailable without hiding existing unsandboxed Blender operations.
  Setup and `setup_status` do not create or delete an AppContainer profile, change ACLs,
  or ask for per-script consent. On Windows, read-only status checks for AppContainer API
  exports and inspects the configured Blender directory ACL. If read/execute access for
  ALL APPLICATION PACKAGES is absent, `next_step` gives the exact one-time command:
  `icacls "<Blender directory>" /grant *S-1-15-2-1:(OI)(CI)(RX)`. The status check cannot
  prove that a profile can be created without creating one; the first build creates and
  retains the configured persistent profile. On other platforms this stage is `missing`
  with a sandbox-unavailable reason, while the ordinary `blender` stage remains usable.
- **H3 receipt compatibility:** existing receipts are immutable and contain legacy
  repo-relative paths. Verification maps recorded paths under the legacy H3 runtime to the
  configured runtime, checks model files relative to the configured models directory, and
  still verifies the pinned sizes and SHA-256 values. The unchanged model catalog's
  historical `model_root` value is metadata; each model file is resolved from its pinned
  `model_relative_path`. No receipt is rewritten. Historical code hashes in H3 candidates
  and Qwen reviews remain run-time snapshots; readers do not compare them with today's
  code. DVR profile provenance continues to carry the unchanged hashes of the packaged
  measured JSON inputs.
- **Per-job outputs:** H3's direct Comfy session files live under the active project root
  at `_work/direct_comfy/`, and use that project's containment helper. This keeps transient
  job output with the project while the runtime and model files remain in the configured
  runtime directory.
- **Recording choices and post-apply status:** stages with an `enabled` flag record
  disabled/skipped as `enabled = false`; stages without `enabled` record skipped choices
  in `[setup].skipped_stages`. Setup must never invent admission reservations for stages
  whose settings contract requires operator-chosen reservations (`trellis`, `matfuse`,
  `stable_audio`, `minimax_h3`, `indextts2`): pointing at or detecting `trellis` or
  `matfuse` without explicit reservations records the validated paths with `enabled = false`,
  status "misconfigured", and `next_step` naming `required_vram_gb`,
  `required_ram_gb`, `required_disk_gb`, and `enabled`. The wizard may show
  reference-machine values for missing reservation fields as a suggestion, filling only
  missing fields upon explicit interactive confirmation or explicit non-interactive opt-in
  (answers-file entry or `--accept-reference-reservations`) and never overwriting explicit
  or existing values. An install choice uses this same reservation-confirmation path after
  verified weights are available; accepting licence terms does not accept reservations.
  Missing runtimes keep installed paths recorded and the stage not-ready, with `reason` and
  `next_step` naming the runtime still required. After applying a stage choice, the wizard
  derives each row's status and next action from the resulting settings via that stage's
  `status_fn` so disabled optional stages are never reported `ready`/`pointed` with
  `next_action = "None."`.
- **Atomic write & backup:** existing `settings.toml` is backed up atomically to a
  timestamped file (`settings.toml.bak.<UTC timestamp>`) in the same contained
  configuration root before atomically writing the new file through `ProjectRoot`.

## 4. `shotwright setup` CLI and non-interactive exit codes

`shotwright setup` is a CLI-only command (never an HTTP route or MCP tool). It is
re-runnable and idempotent, finishes with non-deep `doctor`, and prints a `.mcp.json` snippet
referencing the installed `shotwright-mcp` path and `${SHOTWRIGHT_TOKEN}` only.

Interactive choices for installable stages are `found`, `point`, `install`, and `skip`. The
`install` choice is followed by a per-stage yes/no confirmation after the complete download
summary is shown. For TRELLIS and MatFuse, the existing reservation helper then asks
separately whether to accept any suggested reference-machine reservations; a decline keeps
weights and paths but leaves the stage disabled/not-ready when its settings require those
reservations. Declining the install confirmation performs no weight download and leaves that
stage unresolved according to its existing setup rules.

Non-interactive flags: `--non-interactive`, `--answers <file.toml|.json>`, `--project-root`,
`--settings`, `--stage STAGE=PATH` (or `--stage STAGE=install` for an installable stage),
`--skip STAGE`, `--accept-found`, repeatable `--accept-licence ID`,
`--accept-reference-reservations STAGE`, `--accept-agy-upload-consent`, `--json`. The agy
consent flag is explicit consent to upload review WAVs and still frames to Google; it is
independent of `--accept-found`. Answers files may use:

```toml
accept_licences = ["apache-2.0"]
accept_reference_reservations = ["trellis"]
accept_agy_upload_consent = true

[stages]
comfyui = "install"
trellis = "install"
```

or:

```json
{
  "stages": {"comfyui": "install", "trellis": "install"},
  "accept_licences": ["apache-2.0"],
  "accept_reference_reservations": ["trellis"],
  "accept_agy_upload_consent": true
}
```

Acceptance IDs are `apache-2.0`, `stability-ai-community-license`, `mit`,
`dinov3-meta-custom`, `bria-cc-by-nc-4.0`, and `licence-not-stated`. They identify Apache-2.0,
Stability AI Community License (registration required; free commercial use below USD 1M annual
revenue; the user owns outputs), MIT, Meta's custom DINOv3 License, BRIA's CC BY-NC 4.0
(non-commercial; commercial use requires a BRIA agreement), and an explicit acknowledgement
that the CLIP source does not state a licence. Every distinct licence ID used by an install
must be accepted explicitly; acceptance is never inferred. For example,
`--stage comfyui=install --accept-licence apache-2.0` requests a ComfyUI image weight install.
Stable Audio additionally requires `HF_TOKEN` in the process environment.

| Exit code | Meaning |
|---|---|
| `0` (`SETUP_EXIT_COMPLETE`) | Valid settings written, token present/stored, project root exists, and every non-optional stage (`blender`, `ffmpeg`, `comfyui`) is `ready` or `pointed`. |
| `3` (`SETUP_EXIT_INCOMPLETE`) | Valid settings written, token present/stored, project root exists, but one or more non-optional stages were skipped or left unresolved. |
| `1` (`SETUP_EXIT_FAILED`) | Invalid `--stage` path, invalid `--answers`, token validation/storage failure, write failure, missing licence acceptance for an install, required Hugging Face access unavailable, insufficient disk space at preflight, or download/size/hash verification failure. The diagnostic names the affected file or licence ID, never a token. |
| `2` (`SETUP_EXIT_USAGE`) | Invalid CLI arguments. |

## 5. `setup_status` operation

`setup_status` (`GET /setup-status`) is a read-only, non-creator-only operation in
`OPERATIONS` (automatically published in OpenAPI, `/tool-manifest`, `pipeline_setup_status`
in MCP, and `shotwright setup-status` in CLI).

- Starts no workers. It runs only bounded read-only subprocess checks (agy's `--help` and,
  on Windows, `icacls` to inspect the Blender ACL; CLI diagnostic operations skip
  `JobRunner` construction entirely), writes nothing (Freesound uses lock-free read-only token
  inspection `inspect_token_file_readonly`, reporting concurrent/unreadable reads as
  `"misconfigured"` / cannot confirm without creating a `.lock` file), and triggers no
  job reconciliation.
- Reports per-stage `status` in `{"ready", "skipped", "missing", "misconfigured"}`, `reason`,
  `settings_path` / `settings_paths`, `next_step`, `source`, and `installable`:
  - `ready`: the stage is active (not skipped/disabled) and all required executables,
    directories, pinned weights, and credentials exist and pass static validation.
    For `agy_review`, this means the executable resolves, its `--help` exits 0, and
    `upload_consent = true`; setup does not inspect sign-in or quota.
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
- The optional `location_sandbox` status checks Windows, AppContainer API exports, the
  configured Blender executable, and the Blender directory's existing read/execute ACL
  for ALL APPLICATION PACKAGES. It runs `icacls` read-only and does not create or delete a
  profile or change permissions. If the ACE is missing, `next_step` gives the exact
  one-time `icacls "<Blender directory>" /grant *S-1-15-2-1:(OI)(CI)(RX)` command. It cannot
  prove profile creation without creating a profile, so the first Location build creates
  the persistent profile. On non-Windows platforms this stage is `missing`; normal
  Blender operations remain available through the independent `blender` stage.
- **Stable Audio's ComfyUI prerequisite:** when `stable_audio.enabled = true`, the
  `stable_audio` stage also checks the shared ComfyUI installation at
  `binaries.comfyui_root` with `doctor.check_comfyui_install` (portable root plus
  `python_embeded/python.exe`). It does not require the pinned image weights required by
  the separate `comfyui` stage. A missing ComfyUI root reports `stable_audio` as
  `missing`; an existing but invalid root, such as one without embedded Python, reports it
  as `misconfigured`. Once that runtime check passes, the stage still requires its own
  pinned Stable Audio weights and configured reservations before reporting `ready`.
- For an installable stage whose only unresolved requirement is absent pinned weights,
  `next_step` says that `shotwright setup` can install them. `setup_status` does not download
  or hash weights. Installing weights does not install a runtime: installed paths are recorded
  while the stage remains not-ready if ComfyUI portable, Stable Audio's shared ComfyUI
  prerequisite, the TRELLIS ComfyUI/nodes/Python runtime, or MatFuse Python runtime is
  missing; its reason/`next_step` explicitly names the missing runtime. Missing operator
  reservations also remain unresolved.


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

- **Phase 2 (pinned downloads):** implemented for `comfyui`, `stable_audio`, `trellis`, and
  `matfuse` by setting their existing `StageSpec.installable` values to `True`; the registry
  shape and `[setup]` schema are unchanged. Interactive setup adds `install` beside `found`,
  `point`, and `skip`. It lists every file, size, source, licence, access requirement, stage
  total, and destination-volume free space before a yes/no confirmation. Each anonymous pin
  uses its recorded source; Hugging Face `/blob/` page URLs map to `/resolve/` URLs at the
  same revision. Downloads use the standard library, stream beside the destination in a
  contained temporary file, check exact size and SHA-256, atomically replace the target, and
  remove partial files on failure. Verified existing files are reused. Setup preflights free
  space on every destination volume before downloading any stage file. Setup rejects
  resolved destination collisions before the first request and verifies every pin in the
  complete stage again before settings are recorded. Both install paths use the existing
  reservation confirmation helper; `--accept-reference-reservations STAGE` and the
  equivalent answers-file entry apply to installs as well as found/point choices. A download
  interruption removes the partial file, reports its pin, and keeps Click's normal interrupted
  exit status.
  - Non-interactive install syntax is `--stage STAGE=install`, a TOML `[stages]` value
    such as `comfyui = "install"`, or a JSON `stages` mapping value of `"install"`. Every
    distinct licence used by that stage also needs an explicit `--accept-licence ID` or a
    top-level `accept_licences = ["ID", ...]` answers-file entry. Supported IDs and terms are
    listed in §4 above. Missing acceptance refuses the install with exit code 1; it is never
    implied by `--accept-found` or stored settings. Interactive refusal downloads no bytes.
    The Stable Audio stage requires `HF_TOKEN` with access to its gated Hugging Face
    repository. Only Hugging Face hosts receive the Bearer header, and the secret never
    enters settings, reports, logs, errors, or output. No token, HTTP 401/403, insufficient
    disk space, or any verification/download failure refuses the stage with a diagnostic
    naming the access requirement, destination, or failed file.
  - Destinations follow the configured stage paths: ComfyUI uses `image_models.weights_dir`;
    Stable Audio uses its explicit pin paths or category subdirectories under that weights
    root; TRELLIS uses
    `<trellis.comfyui_root or binaries.comfyui_root>/ComfyUI/models/Trellis2` plus its
    configured BRIA path; MatFuse uses its model and CLIP directories. Safe defaults for
    unset weight paths are derived from `image_models.weights_dir`. No operator-chosen
    reservation is filled in. A stage remains not-ready after installation if its runtime or
    required reservations are missing, and status names what remains missing. Pins without
    exact byte sizes are not downloadable until the size is recorded.
- **Phase 3 (isolated envs & relocations):** complete for `minimax_h3`, `qwen_review`,
  and `indextts2`. Their tracked helper scripts, catalogs, and measured DVR defaults are
  package data; each runtime is resolved by its settings path or the shared user-runtime /
  legacy fallback rule in Section 3. No installer is added for these stages. TRELLIS and
  MatFuse already use settings-driven runtime paths and remain covered by their Phase 2
  registry entries.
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
  - `build_location` requires both `blender` and `location_sandbox`. HTTP submission
    checks both stages again before queueing, so registered HTTP routes fail closed even
    when a client bypasses the filtered tool manifest.


## 6. Any-of stage gating

An operation's `requires_stages` is an all-of list: every named stage must be ready.
`requires_any_stages` is one any-of group: at least one named stage must be ready. If an
operation has both, it is published only when all all-of stages and at least one alternative
are ready. The manifest records both metadata fields and hides a blocked operation with its
current blocker reasons. The MCP `tools/list` filter and call-time manifest refresh consume
this generic metadata; they do not special-case operation names. `review_audio` requires
`ffmpeg` and either `agy_review` or `qwen_review`. At request submission, the API checks the
selected backend again; automatic selection prefers ready agy, then ready Qwen.
