# Contract: audio sources (Freesound sourcing and local Stable Audio 3 Medium generation)

Status: binding, 2026-12-04. The parent session (Claude Opus) owns this contract, adjudication and the
live verification. Read `AGENTS.md` first; its invariants apply in full.

The creator's decisions (2026-12-04):
- Freesound originals are downloaded through OAuth2.
- Only CC0 and CC-BY sounds may be acquired.
- Stable Audio runs locally only.
- Use is **non-commercial for now**, and must be auditable later.

## 0. Goal

Two new capabilities, each exposed through the existing route table, so the CLI, HTTP, the manifest and MCP all derive automatically:

1. **Freesound.** Search Freesound and acquire one sound. The original file is fetched with OAuth2, normalised to WAV and registered as an `audio` Asset with provider-derived licence, attribution and provenance.
2. **Stable Audio.** Generate a sound effect or ambience from text, locally, with Stable Audio 3 Medium on the owned ComfyUI 0.44.0. It runs as a queued GPU job, and the result is registered as a generated `audio` Asset with a `GenerationRun` receipt.

Both produce ordinary `audio` Assets: RIFF/WAVE, under `assets/audio/<id>/`, within `upload.max_audio_bytes`. `assemble_cut` `audio_tracks` and the credits endpoint therefore use them unchanged.

## 1. Measured facts (parent, 2026-12-04)

### Freesound

Facts below are from a live read-only probe with the creator's OAuth token.

- **API.** The base is `https://freesound.org/apiv2`. Text search is `GET /search/text/?query=&filter=&fields=&page=&page_size=&sort=`.
- **Licence filters.**
  - `license:"Creative Commons 0"` returns only `http://creativecommons.org/publicdomain/zero/1.0/`.
  - `license:"Attribution"` returns both `https://creativecommons.org/licenses/by/4.0/` and `http://creativecommons.org/licenses/by/3.0/`. 3.0 was 3 of the first 15 results.
  - `license:"Attribution NonCommercial"` returns the `by-nc` 4.0/3.0 URLs.
  - The licence field of a result is that exact URL string. Note that the scheme differs: `http` for CC0 and BY-3.0, `https` for BY-4.0.
- **Result fields** used (`fields=`), with their measured types: `id` (int), `name`, `username`, `license`, `url` (the sound's canonical page, `https://freesound.org/people/<user>/sounds/<id>/`), `type` (original format, e.g. `wav`), `samplerate` (float), `channels` (int), `bitdepth` (int), `duration` (float, seconds), `filesize` (int, bytes), `previews` (dict with keys `preview-hq-mp3`, `preview-hq-ogg`, `preview-lq-mp3`, `preview-lq-ogg`, hosted on `cdn.freesound.org`).
- **Original download.** `GET /sounds/{id}/download/` with `Authorization: Bearer <access token>` answers **302** to an `https://cdn.freesound.org/...` URL **with a query string**. Treat it as signed: it must never be logged, persisted or returned. An unknown or unavailable sound returns 404.
- **OAuth2.**
  - Authorize URL: `https://freesound.org/apiv2/oauth2/authorize/` (`client_id`, `response_type=code`, PKCE S256).
  - Token URL: `https://freesound.org/apiv2/oauth2/access_token/`. It uses `grant_type=authorization_code` with a `code_verifier`, or `refresh_token`.
  - Access tokens last about 24 h. A refresh **rotates** the refresh token, so the new one must be persisted.
  - A working prototype is `_work/freesound-oauth/freesound_oauth.py` (gitignored). Read it; do not import it.
- **Terms.** The API is free only for non-commercial use. Commercial use needs a licence from UPF (https://freesound.org/docs/api/terms_of_use.html). Published limits are about 60 requests/min and 2000/day, and full-quality downloads are reportedly about 500/day. These are not measured; handle 429 as described in §4.
- **The creator's OAuth client.** The client id and secret are environment variables in the creator's gitignored `.env`, currently named `FREESOUND_CLIENT_ID` and `FREESOUND_API`. Settings name the variables (§3); the values are never in settings.

### Stable Audio 3 Medium

Facts below are from the spike `_work/stable-audio-medium-local-20261124/run_medium.py` and its `verification.json`.

- **Weights.** ComfyUI-native, from `https://huggingface.co/Comfy-Org/stable-audio-3`, revision `75aad8836271cb5a5123fb58304fae5d3bb4b0f9`:
  - `checkpoints/stable_audio_3_medium.safetensors`: 9,222,116,660 bytes, SHA-256 `48d9c65e290e7bcd5194e0633bfc2424a59ee9683f5c2d58762d997b7d8ce0b5`.
  - `text_encoders/t5gemma_b_b_ul2.safetensors`: 1,187,264,003 bytes, SHA-256 `1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e`.
- **Graph** (validated against `/object_info` on ComfyUI 0.44.0):
  - `CheckpointLoaderSimple`;
  - `CLIPLoader(type="stable_audio")`;
  - `CLIPTextEncode` ×2 (positive, and an empty or negative prompt);
  - `EmptyLatentAudio(seconds, batch_size=1)`;
  - `KSampler(steps=8, cfg=1.0, sampler_name="lcm", scheduler="simple", seed)`;
  - `VAEDecodeAudio`;
  - a FLAC `SaveAudio` node. Read the spike for the exact saver class and inputs.
- **Output.** FLAC, stereo, 44.1 kHz. The spike converted it with FFmpeg to `pcm_s24le` WAV.
- **Measured run.** Three clips (5, 6 and 12 s) took 169.3 s of wall time including startup and pin hashing. Generating the 5 s clip took 13.3 s. Peak GPU use was 5,995 MB, 5,048 MB over a baseline of 810 MB. The lowest available host RAM was 7.47 GB. VRAM returned to baseline after shutdown.
- **Licence.** Stability AI Community License: free commercial use under USD 1M annual revenue, with registration. The user owns the outputs (https://stability.ai/news-updates/meet-stable-audio-3-the-model-family-built-for-artistic-experimentation-with-open-weight-models and https://kb.stability.ai/knowledge-base/stable-audio-commerical-and-usage-licensing).
- **Maximum duration.** The model's maximum clip length is NOT measured. The implementer reads the `EmptyLatentAudio.seconds` bound from `/object_info` and the model card, and records the source. `settings.stable_audio.max_seconds` must not exceed it (§3).

## 2. Ownership, interfaces and file partition

The implementer and the test authors work in parallel from this contract and do not read each other's output. Production and test files are partitioned. Nobody edits a file outside their list. Report what is ambiguous instead of guessing.

**Implementer (Codex) owns production code only:**
- `orchestrator/adapters/freesound/{__init__,models,http,oauth,client}.py`: new.
- `orchestrator/service/freesound.py`: new.
- `orchestrator/adapters/comfyui/{audio_workflow,audio_runner}.py`: new.
- `orchestrator/adapters/comfyui/profiles.py`: add the audio pins only.
- `orchestrator/service/stable_audio.py`: new.
- `orchestrator/service/credits.py`: CC-BY-3.0 only, per §5.
- `orchestrator/service/runner.py`, `orchestrator/api/{routes,app,cli,errors}.py`, `orchestrator/platform/{settings,doctor}.py`: the integration points.
- READMEs beside the new adapters.

Behaviour of existing code is preserved. If the ComfyUI runtime pieces need a small generalisation to serve audio, make it a separate structural change with no behaviour change. The existing image tests must pass unchanged.

**Test author F (Freesound) owns:**
- `tests/adapters/freesound/` (new);
- `tests/service/test_freesound.py`;
- `tests/api/test_freesound_api.py`;
- `tests/platform/test_freesound_settings.py`;
- `tests/service/test_credits_cc_by_3.py`.

**Test author S (Stable Audio) owns:**
- `tests/adapters/comfyui/test_stable_audio_contract.py`;
- `tests/service/test_stable_audio.py`;
- `tests/api/test_stable_audio_api.py`;
- `tests/platform/test_stable_audio_settings.py`.

**Rules for both test authors:**
- Work from this contract and existing code and helpers only, never from the implementer's new files.
- No network, GPU, ComfyUI process or browser.
- Fakes are injected through the seams below.
- API tests must go through actual registration, so the Asset, its checksum and its rights survive reopening the store.
- If an existing test's expectations must change because of new operations (e.g. operation-count parity tests), say so in the report. Do not weaken unrelated assertions.

### Freesound public types (`adapters/freesound/models.py`; Pydantic, frozen, `extra=forbid`)

**`FreesoundSearchRequest`:**
- `q`: str, 1–200 characters, not blank.
- `licence`: `Literal["any", "cc0", "cc-by"] = "any"`. "any" means CC0 plus CC-BY only; NC and Sampling+ are never searchable.
- `min_duration_sec`: float ≥ 0, default 0.
- `max_duration_sec`: float > 0, ≤ 600, default 60; must be > `min_duration_sec`.
- `page`: int 1–10, default 1.
- `limit`: int 1–50, default 15.
- `sort`: `Literal["score", "duration_asc", "duration_desc", "downloads_desc", "rating_desc"] = "score"`.

**`FreesoundSound`** (a result):
- `sound_id`: int; `name`, `username`.
- `licence`: canonical id, one of `CC0-1.0`, `CC-BY-4.0`, `CC-BY-3.0`.
- `licence_url`: the canonical `https://` creativecommons URL.
- `source_url`: the sound page; `duration_sec`; `samplerate`; `channels`; `bitdepth` (int or None); `original_format`; `filesize`.
- `preview_url`: the hq-mp3 preview on `cdn.freesound.org`. It is public and contains no token.
- `attribution`: str, with the exact format in §5.

**`FreesoundSearchResult`:**
- `results`: list[FreesoundSound]; `page`; `has_more`; `total`.
- `credit`: `"Sounds from Freesound"`; `credit_url`: `"https://freesound.org"`.
- `api_terms_basis`: from settings, see §3.

**`FreesoundAcquireRequest`:**
- `sound_id`: int ≥ 1.
- `asset_id`: str | None, safe id `[a-z0-9][a-z0-9_-]{0,63}`, default `freesound-<sound_id>`.
- `expected_version`: required, int, must be 0. New Assets are immutable.

**`FreesoundConfigurationError(ValueError)`:** a safe message, mapped to 422 `provider_configuration_error` by the existing sole mapping in `api/errors.py`. Reuse the existing mapping; do not add a parallel one.

### Freesound seams

- `FreesoundHTTP(settings, *, opener=None, sleep=None)` with `get_json(path, params) -> dict` and `get_original(sound_id, *, max_bytes) -> tuple[bytes, str]`. The second returns the bytes and the original filename extension.
- `FreesoundTokens(settings, *, now=time.time, post=None)` with `access_token() -> str`. It refreshes when fewer than 300 s remain and persists the rotated refresh token atomically.
- `begin_login() -> LoginStart(authorize_url, ...)` and `complete_login(code) -> None` are used by the CLI only (§6).

### Freesound service (`service/freesound.py`)

- `search_freesound(store, settings, request, *, http=None) -> FreesoundSearchResult`.
- `acquire_freesound_sound(store, settings, request, *, http=None) -> Asset`.

Both validate the request and require an existing Project before any network call. Every mutation goes through the existing `register_asset`.

### Stable Audio public types (`adapters/comfyui/audio_workflow.py`; frozen, `extra=forbid`)

**`StableAudioRequest`:**
- `asset_id`: safe id as above, required.
- `prompt`: str, 1–1000 characters, not blank.
- `negative_prompt`: str, ≤ 1000 characters, default "".
- `seconds`: float > 0, ≤ `settings.stable_audio.max_seconds`.
- `seed`: StrictInt, 0 to 2³¹−1.
- `steps`: int 1–50, default 8.
- `cfg`: float 0–10, default 1.0.
- `sampler`: `Literal["lcm"] = "lcm"`. Widen it only with measured evidence.
- `expected_version`: StrictInt == 0.
- `episode_id`: str | None. Use it if the existing job record needs it; mirror the speech operations.

**`build_audio_workflow(request, object_info, *, output_prefix) -> dict`:** a pure function. It validates every node class and every input name and value against `/object_info`, exactly as `workflow.py` does for images. An unknown or changed schema raises a validation error and is never silently patched.

### Stable Audio runner (`adapters/comfyui/audio_runner.py`)

`StableAudioAdapter(root, settings, *, popen=subprocess.Popen, transport=None)` implements the same Adapter protocol the queue already uses: `require_ready()`, `invoke(request, job, *, queue, cancel)` returning `AdapterResult`, and a `worker` property that is a `WorkerControl`.

**Reuse** `runtime.py`'s `OwnedComfyWorker`, `HttpTransport` and `build_command`, the pin verification and cancellation rules, and the shared `GpuExecutionSlot`. Do not write a second ComfyUI launcher.

Run steps:
1. Verify the pinned weights' size and SHA-256 before launch, through `profiles.py`. Extend `PinSpec.category` with `"checkpoints"`; it is needed for the checkpoint.
2. Launch with `--disable-all-custom-nodes` and the offline environment.
3. Fetch `/object_info`, build and submit the graph, then observe history until ComfyUI completes, the AI cancels, or the owned process exits. Per-request HTTP timeouts only bound an individual request; they do not impose a total job duration.
4. Take exactly one FLAC output.
5. Convert it with FFmpeg to `pcm_s24le` WAV, keeping 44.1 kHz stereo. Check the result with the existing WAV inspection where one exists.
6. Retain `workflow.json`, `object-info.json`, `metadata.json` and the job log in the run directory, like the image runner.
7. Shut the owned process down.

### Stable Audio service (`service/stable_audio.py`)

`submit_stable_audio(...)` mirrors the speech submission path: an `AdapterRequest` with VRAM, RAM and disk reservations from settings. Success persistence saves the `GenerationRun` and the `Asset` in one `store.command()`, like `persist_tts_success`. The receipt holds:
- `tool="comfyui-stable-audio"`;
- `tool_version`, the ComfyUI version plus the pin digests;
- `invocation`, the graph JSON;
- `seed`; `settings`;
- `input_paths`; `output_paths`; `output_hashes`;
- `resource_metrics`, the peak VRAM and the wall time.

## 3. Settings (`platform/settings.py`)

### `[freesound]` (`FreesoundSettings`)

| Field | Default and rule |
|---|---|
| `enabled` | `false` |
| `api_terms_basis` | `Literal["non_commercial", "commercial_licence"]`. Required when enabled; there is no default. It is recorded in every manifest and result. |
| `token_file` | `Path \| None`, required when enabled. Must be absolute and outside the repo and any project root. |
| `user_agent` | `"shotwright/0.1"`. Must name `shotwright`; CR/LF are rejected. |
| `request_timeout_seconds` | `30`, positive and finite. |
| `max_attempts` | `3`, between 1 and 5. |
| `max_download_bytes` | `100 MiB`, ≥ 1 MiB. |

**Credentials.** Add `freesound_client_id` and `freesound_client_secret` as allowed keys in `Settings.credentials`. Each maps to an environment variable **name**. Values are resolved at use with `resolve_credential` and registered as runtime secrets.

**The token file holds only** `{schema_version, access_token, refresh_token, expires_at, scope}`.
- It is written atomically (temp file plus replace) with a contained-write helper rooted at the token file's own directory. This is the one sanctioned write outside a project root, and it carries a note citing this contract.
- Both tokens are registered as runtime secrets when loaded.
- A missing, malformed or expired-and-unrefreshable token raises `FreesoundConfigurationError` with the hint `run shotwright freesound-login`.

### `[stable_audio]` (`StableAudioSettings`, shaped like `Indextts2Settings`)

| Field | Default and rule |
|---|---|
| `enabled` | `false` |
| `required_vram_gb`, `required_ram_gb`, `required_disk_gb` | Explicit, and required when enabled, as the existing validator does for IndexTTS-2. Parent-measured starting values: VRAM 6.5, RAM 6, disk 12. |
| `max_seconds` | Default 30. Validated ≤ the measured model maximum (§1). |

**Weights** are found through the existing `models.model_roots` search, never a hard-coded `_work` path.

## 4. Freesound behaviour

**Search**
- Search sends the licence filter **server-side** (`license:"Creative Commons 0"`, `license:"Attribution"`, or both OR-ed for "any"), plus `duration:[min TO max]`.
- It then **re-classifies every result client-side** by exact licence URL. Results that don't match are dropped and logged as a count only.
- An unrecognised licence URL is never mapped by substring.
- Search writes nothing.

**Licence map:** exact URL → canonical id. Accept both `http` and `https` spellings of exactly these three:
- `creativecommons.org/publicdomain/zero/1.0/` → `CC0-1.0`
- `creativecommons.org/licenses/by/4.0/` → `CC-BY-4.0`
- `creativecommons.org/licenses/by/3.0/` → `CC-BY-3.0`

Everything else, including by-nc, sampling+ and unknown values, is refused with `UNRESOLVED_LICENSE` **before download**.

**Acquire steps**
1. Check `expected_version` before network or writes.
2. Fetch `GET /sounds/{id}/?fields=...` fresh. Never trust a client-supplied licence.
3. Classify the licence (refuse before download).
4. Check `filesize` against `freesound.max_download_bytes` and free disk.
5. Fetch the original:
   - The Bearer token goes **only** to `https://freesound.org/apiv2/...`.
   - Follow at most 3 redirects manually.
   - Each hop must be `https`, port 443, with no userinfo. Allowed hosts are exactly `freesound.org` and `cdn.freesound.org`.
   - Strip Authorization on every redirect.
   - Stream with the byte cap enforced while reading.
6. Content-address the raw bytes under `assets/provider_cache/<sha256>`.
7. Normalise to WAV with FFmpeg (the binary from settings):
   - If the original is WAV and ≤ 24-bit PCM, copy the audio as PCM without resampling (`pcm_s16le` or `pcm_s24le` matching the source bit depth).
   - Otherwise decode to `pcm_s24le` at the source rate and channel count.
   - Never change rate, channels or loudness. Cut assembly resamples later.
   - The output must be valid RIFF/WAVE and ≤ `upload.max_audio_bytes`. If it would exceed that, refuse with a clear message naming the duration limit. Do not truncate.
8. Write the acquisition manifest to `assets/provider_cache/manifests/<asset_id>-<uuid>.json`. Its fields come from an allowlist:
   - `provider="freesound"`, `sound_id`, `source_url`, `username`;
   - `licence`, `licence_url`;
   - `original_format`, `original_sha256`, `original_filesize`;
   - the FFmpeg version, `normalised_sha256`, `samplerate`, `channels`, `duration_sec`;
   - `api_terms_basis`, `acquired_at`.

   No tokens or signed URLs.
9. Call `register_asset(..., asset_type="audio", generated=False, provider="freesound", source_url=<sound page>, license=<canonical id>, attribution=<§5>, attribution_surface_required=<True for CC-BY>, reuse_scope="project")`.

**Errors** use the closed `JobErrorKind` mapping, as `adapters/assets/CONTRACT.md` does:
- 429 → `PROVIDER_RATE_LIMIT`, retried within `max_attempts`, with Retry-After capped at 60 s. There are no real sleeps in tests.
- Other 4xx are terminal (404 says the sound does not exist or isn't downloadable).
- 5xx and network errors → `WORKER_UNREACHABLE`.
- A bad payload or failed decode → `CORRUPT_ARTIFACT`.
- Licence failures → `UNRESOLVED_LICENSE`.
- Disk failures → `DISK_EXHAUSTED`.
- A 401 after a refresh → `FreesoundConfigurationError` (login again).
- Errors carry no raw response body, token or signed URL.

## 5. Attribution and credits

**Attribution string:**
`"<name>" by <username> (https://freesound.org/people/<username>/sounds/<id>/), licensed under <CC BY 4.0|CC BY 3.0|CC0 1.0> (<canonical licence URL>)`

For CC0, `attribution_surface_required` is false but the author credit is kept.

**`credits.py` changes, and only these:**
- add `"CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/"` to `_LICENSE_URLS`;
- `_canonical_license` accepts `CC-BY-3.0` and `CCBY3.0`;
- `publication_required` is true for `CC-BY-4.0` **or** `CC-BY-3.0`, with the same completeness check.

All other credits behaviour is unchanged.

**Generated Stable Audio Assets:**
- `license="Stability-AI-Community-License-output"`;
- `model_or_voice_license="Stability AI Community License (Stable Audio 3 Medium, revision 75aad88)"`;
- `generated=True`, `provider="stable-audio-3-medium"`, `reuse_scope="project"`.

Credits will list these as unrecognised-licence publication blockers. That is deliberate and consistent with TTS and procedural audio: clearing generated audio for publication is a creator decision, not code. Do not change it.

## 6. Operations (`api/routes.py` `OPERATIONS`; the manifest, MCP and CLI derive from it)

| Name | Method and path | Body or query | Result |
|---|---|---|---|
| `search_freesound` | `GET /projects/{project_id}/assets/freesound/search` | query = `FreesoundSearchRequest` | 200 `FreesoundSearchResult` |
| `acquire_freesound_sound` | `POST /projects/{project_id}/assets/freesound/acquire` | `FreesoundAcquireRequest` | 200 registered `Asset`; mutating |
| `inspect_stable_audio` | `GET /stable-audio` | — | readiness: enabled flag, pins present with size match, configured limits. No hashing here and no secrets. |
| `generate_stable_audio` | `POST /projects/{project_id}/assets/audio/stable-audio` | `StableAudioRequest` | 202 job (add to `ASYNC_ADAPTER_OPERATIONS` and to the CLI async list); mutating |

- **A new `AdapterKind.GENERATE_AUDIO`** is in `_GPU_KINDS`. Its adapter is constructed lazily in `app.py` like `TTS_INDEXTTS2` and uses the configured resource reservations for admission.
- **`freesound-login` is a CLI-only command.** It is not in `OPERATIONS`, so it can never be an MCP tool.
  - It runs `begin_login()`, prints the authorize URL and opens the browser.
  - It reads the code from stdin without echoing it, then runs `complete_login(code)`.
  - It prints only "logged in; token saved to <token_file>".
- **Doctor:** add two cheap checks.
  - Freesound: enabled, credentials env vars present, and the token file present and parseable. Report presence only, never values.
  - Stable Audio: enabled, and the pins present with matching sizes.

## 7. Required verification

**Test author F covers:**
- the exact licence map, including http/https spellings, refusal of by-nc, sampling+ and unknown before any download call, and no substring matching;
- server-side filter construction and client-side re-classification;
- duration bounds;
- token refresh at under 300 s with rotation persisted atomically; a corrupt or missing token file → configuration error; tokens never in errors, logs, results or manifests;
- redirect policy: Authorization stripped, the host allowlist, refusal of http or other hosts **before opening**, the 3-hop limit, and the byte cap enforced mid-stream;
- normalisation, with tiny real fixtures generated **in the test at run time**:
  - WAV 16-bit → `pcm_s16le` copy;
  - FLAC → `pcm_s24le`;
  - rate and channels preserved;
  - over-cap → refusal;
- the manifest allowlist;
- the round trip through actual `register_asset`, with the Asset reopened from a fresh store;
- CC-BY-3.0 in credits: publication required, an incomplete attribution raises, and CC-BY-4.0 and CC0 behaviour is unchanged;
- settings validation (`api_terms_basis` required when enabled; `token_file` absolute and outside roots);
- MCP: both Freesound operations are tools, and `freesound-login` is absent from the manifest.

**Test author S covers:**
- the graph built against an `/object_info` fixture (extend a *copy* of the subset in your own test data if needed), with schema drift refused;
- request validation, including `seconds` above `max_seconds`;
- pin verification failure → `MISSING_MODEL_ARTIFACT`, before launch;
- the fake ComfyUI process and transport: success, one FLAC output → WAV, the receipt fields, the Asset registered with the §5 licence fields, cancellation and owned-process failure, and no output or two outputs → `CORRUPT_ARTIFACT`;
- the 202 job flow through the API and CLI;
- settings validators;
- `inspect_stable_audio` without hashing.

**The parent then:**
- runs the full suite and Ruff;
- reviews security and licensing;
- runs one live Freesound search and acquisition of a small CC0 sound, and one live Stable Audio generation of a 5 s clip once disk headroom allows;
- records both in a new spike (33, now summarised in `docs/SPIKE_FINDINGS.md`).

Nothing is reported complete that was not run.

## Amendment 1: pre-dispatch review adjudication (parent, 2026-12-04; binding, later wins)

An independent gpt-6.1-sol review raised 20 findings against §§0–7. The parent checked each one against the code, and all are accepted. The decisions below replace any conflicting text above.

### A1.1 Stable Audio is a Shot-bound sidecar take, like IndexTTS-2

`runner.py:71-81` defines sidecar take kinds: the output sits beside the Shot, has its own `run_id`, and doesn't change the Shot.

**Kind sets.** `AdapterKind.GENERATE_AUDIO = "generate_audio"` joins `_GPU_KINDS`, `_SIDECAR_KINDS` **and** `_TAKE_KINDS`, exactly like `TTS_INDEXTTS2`. `_take_persistence` gains a branch to `service.stable_audio.persist_stable_audio_success` and `persist_stable_audio_terminal`.

**The route** replaces §6's project-level path:

`POST /projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/audio/stable-audio`

The body is `StableAudioBody`:
- `prompt`, `negative_prompt`, `seconds`, `seed`, `steps`, `cfg`, `sampler` as in §2;
- `expected_version`: StrictInt, which is **the Shot's mutation token**, with the same semantics as `IndexTts2SpeechBody`.

There is no caller `asset_id`: the Asset id is `stable-audio-<run_id>`, mirroring `tts-<run_id>`. The response is `{job_id, state, run_id, asset_id}`.

**The composed `StableAudioRequest`** adds `run_id`, `shot_id`, `episode_id` and `shot_version` (`compose_stable_audio_request(store, shot_id=, episode_id=, body=, run_id=)` mirrors `compose_indextts2_request`). It is submitted as:

`AdapterRequest(kind=GENERATE_AUDIO, payload={"request": <request>, "expected_version": body.expected_version}, record_id=shot_id, record_version=shot.version, episode_id=..., required_*_gb from settings)`

**The adapter interface** mirrors `IndexTTS2Adapter` exactly:
- `require_ready()`;
- `invoke(request, job, *, queue, cancel)` returning `AdapterResult(artifact_path=<final WAV project-relative path>, value=StableAudioResult)`;
- `close()`;
- `worker`.

`StableAudioResult` is frozen and holds `wav_path`, `wav_sha256`, `samplerate`, `channels`, `duration_sec`, `run_dir` and `generation_run: GenerationRun`. Cancellation, owned-process failure and terminal persistence follow the TTS take semantics (one outcome per cancel).

**`inspect_stable_audio`** stays at `GET /models/stable-audio`, beside `inspect_tts` at `/models/tts`.

### A1.2 Seed

`AGENTS.md` invariant 5 derives seeds for **shot render and degradation** stages. Generated audio Assets already take an explicit caller seed: `episode_sound.py` uses `seed: StrictInt 0..2³¹−1`. Stable Audio follows that precedent:
- `seed` is required and explicit, within 0–2³¹−1;
- it is passed unmodified to `KSampler.seed`;
- it is recorded in `GenerationRun.seed`.

There is no derivation and no silent default.

### A1.3 Receipt encoding

- **`GenerationRun.invocation`** is the graph serialised as JSON with sorted keys and compact separators, as `comfyui/runner.py:237` does.
- **`settings`** is `{prompt_sha256, negative_prompt_sha256, seconds, steps, cfg, sampler, scheduler: "simple", comfyui_version, pins: {role: {sha256, bytes}}}`.
- **`output_paths`** are the final WAV plus the retained `workflow.json`, `object-info.json` and `metadata.json`.
- **`output_hashes`** cover every output path.
- **`resource_metrics`** are `{gpu_peak_used_mb, gpu_baseline_mb, wall_seconds, generation_seconds}`.

### A1.4 Weights: explicit pinned paths; no `model_roots`

`comfyui/runner.py:389` forbids ambient model roots. §3's "`models.model_roots` search" is withdrawn.

**`StableAudioSettings` adds:**
- `checkpoint_path: Path | None`;
- `text_encoder_path: Path | None`.

Both must be absolute and are required when enabled.

**`PinSpec` changes:**
- It gains `bytes: int | None = None`. Image pins keep `None`, so their behaviour is unchanged.
- `category` gains `"checkpoints"`.
- The audio profile pins both files with the §1 sizes and SHA-256 values.

**Pin outcomes, checked in order before launch:**
1. A missing file → `MISSING_MODEL_ARTIFACT`.
2. A symlink or reparse point follows the image runner's existing policy exactly.
3. A size mismatch → `CORRUPT_ARTIFACT`. This is checked before hashing.
4. A SHA-256 mismatch → `CORRUPT_ARTIFACT`, as at `runner.py:225`.

**Model config.** The runtime `models.yaml` is written like `_write_model_config`, with `checkpoints` and `text_encoders` taken from the pin parents. Ambient extra model roots stay forbidden.

`inspect_stable_audio` and the doctor report presence and size only; they never hash.

### A1.5 Job lifetime and input limits

- **Job lifetime.** A stable-audio job continues until generation and conversion complete, the AI cancels it, a real resource failure occurs, or its owned process exits. Report phase, progress and elapsed time; none is a stop threshold. A readiness HTTP timeout applies to an individual request and polling continues while the owned server is alive.
- **No automatic retries** for GPU generation.
- **Maximum duration.** The implementer reads the `EmptyLatentAudio.seconds` maximum from the live `/object_info` at run time.
  - A request above it fails pre-submission with a request-validation error naming the limit.
  - `settings.stable_audio.max_seconds` defaults to 30. The parent measures the true ceiling during live verification and amends the default.

### A1.6 Freesound login, tokens and OAuth endpoints

**Login.** `begin_login(settings) -> LoginStart`:
- `LoginStart` is frozen and holds `authorize_url`, `state` (32 bytes, urlsafe), `code_verifier` (held in memory only, never written to disk) and `expires_at`, 600 s after creation.
- The authorize URL carries `client_id`, `response_type=code`, `state`, `code_challenge` and `code_challenge_method=S256`.

`complete_login(settings, start, code)`:
- It refuses an expired or already-used `LoginStart`, which is single-use.
- It refuses a code that is empty, longer than 512 characters, or contains whitespace.
- It exchanges the code with the `code_verifier`.

The CLI runs both steps in one process and reads the code from stdin without echoing it. Freesound shows the code to the user instead of calling back, so `state` cannot be validated from a callback. It is still sent, and the single-use, in-memory verifier is the binding.

**OAuth POSTs** go to two fixed constants: `https://freesound.org/apiv2/oauth2/access_token/` and the authorize URL. Rules:
- Any 3xx response is refused as a configuration error; POSTs never follow redirects.
- Responses are capped at 64 KiB.
- Errors are raised `from None` whenever the cause could contain a URL, body or token.

**Token file location.**
- Resolve the token file (with `strict=False`, then its parent with `strict=True`), the repository root and every configured project root, following junctions.
- Refuse a token file inside any of those roots.
- Require it to be under `Path.home()`, so it inherits the user profile's private ACL. No custom ACL code is needed.
- Writes go through `ProjectRoot(<resolved token parent>)`, the existing containment authority (`containment.py:158`), with temp-plus-replace.

**Refresh race.**
- A cross-process exclusive lock file `<token_file>.lock` serialises re-reading, refreshing and atomically replacing the token. Use the non-blocking lock technique of `GpuExecutionSlot`, with a bounded retry of 30 s total.
- Extracting a shared file-lock helper from `gpu_slot.py` is permitted, as a no-behaviour-change refactor.
- Newly received tokens are registered as runtime secrets **immediately**, before they are written.

### A1.7 Errors and credentials

- `FreesoundConfigurationError` **subclasses `ProviderConfigurationError`** with `provider="freesound"`, so the existing `api/errors.py:196` mapping applies unchanged.
- The credential keys `freesound_client_id` and `freesound_client_secret` are documented, not added to an allowlist; the existing validation covers variable names only.
- A `KeyError` or an empty value from `resolve_credential` becomes `FreesoundConfigurationError`.

### A1.8 Duplicates, caps and disk (both services)

- `expected_version` is StrictInt. Before any network call or launch, each service rejects an `asset_id` that already exists. `register_asset`'s locked recheck arbitrates the final race.
- `register_asset` substitutes the actual size for the limit (`assets.py:219`), so **each service enforces `settings.upload.max_audio_bytes` itself** on the final WAV before registering.
- **Freesound** also:
  - enforces `max_download_bytes` while streaming;
  - checks free disk ≥ raw size + estimated WAV size + 64 MiB before FFmpeg.
- **Stable Audio** pre-checks `seconds × 44100 × 2 channels × 3 bytes + 1 KiB ≤ max_audio_bytes` before submission.

### A1.9 ComfyUI audio output containment

Before opening or converting the FLAC named in history, validate the output descriptor, mirroring `comfyui/runner.py:294`:
- `type == "output"`;
- the filename matches `^<output_prefix>_\d{5}_\.flac$`;
- `subfolder` equals the expected one;
- the resolved path lies inside this attempt's own output directory.

Exactly one output is accepted.

### A1.10 WAV integrity (shared helper)

`inspect_wav` in TTS (`adapters/tts/core.py:506`) rejects multichannel audio and doesn't check sample width. Leave it unchanged.

Add a new module `orchestrator/adapters/audio_wav.py`, owned by the implementer, with `inspect_audio_wav(path, *, max_bytes) -> WavInfo(samplerate, channels, bits, frames, duration_sec)`. It:
- parses the RIFF/WAVE chunks;
- checks that the RIFF size and data-chunk size match the file length, and that the data length is a whole number of frames;
- accepts PCM 16 or 24 bit and 1 or 2 channels;
- refuses anything else.

**Normalisation policy for Freesound** (replaces §4 step 7):
- 8-bit sources → `pcm_s16le`;
- 16-bit → `pcm_s16le`;
- 24-bit, 32-bit integer or float, and lossy or unknown bit depths → `pcm_s24le`.
- Rate is preserved.
- More than 2 channels is refused before download with a request-level error ("only mono or stereo sounds are supported"). Channels come from the fresh metadata.

### A1.11 Ownership additions

**The implementer also owns:**
- `orchestrator/adapters/comfyui/runtime.py`, for structural generalisation only, with no behaviour change;
- `orchestrator/jobs/gpu_slot.py`, for the optional file-lock extraction only;
- `orchestrator/adapters/audio_wav.py`.

All existing tests must pass **unchanged**, and the implementer edits no tests.

**`freesound-login` is the one sanctioned CLI-only command.**
- The implementer adds a named set `CLI_ONLY_COMMANDS = {"freesound-login"}` to `api/cli.py`.
- **Test author F** owns the narrow change to `tests/api/test_parity.py`. It allows exactly that one CLI-only command; every other parity assertion stays.

**The CLI** adds `generate_stable_audio` to the async tuple at `cli.py:69` and to `_LOCALLY_OWNED_JOBS` (`cli.py:72`) with the label `"Stable Audio"`. The completed-result fields are as in A1.1.

## Amendment 2: corrections from test author S (parent-verified, 2026-12-04; binding, later wins)

### A2.1 The audio output filename has no trailing underscore (corrects A1.9)

ComfyUI 0.44.0 names audio output `f"{filename}_{counter:05}.{format}"`. This is `comfy_api/latest/_ui.py:288`, the helper `SaveAudio` uses. Images use `_{counter:05}_.png` at `_ui.py:146`; the trailing underscore applies to images only.

The A1.9 filename rule is therefore `^<output_prefix>_\d{5}\.flac$`.

The saver is the core `SaveAudio` node. It is present but marked deprecated in 0.44.0, which is pinned and immutable. Keep it, because the spike validated it. Do not switch to `SaveAudioAdvanced` without a live schema check.

### A2.2 The receipt `settings` must be flat scalars (corrects A1.3)

`GenerationRun.settings` is `dict[str, str | bool | int | float]` (`entities.py:1471`). The pins are flattened:
- `pin_checkpoint_sha256`, `pin_checkpoint_bytes`;
- `pin_text_encoder_sha256`, `pin_text_encoder_bytes`.

The other A1.3 keys are unchanged and already scalar.

### A2.3 Settled seams (resolves the test authors' reported ambiguities; the implementer conforms)

- **Freesound exports.** `FreesoundHTTP`, `FreesoundTokens`, `begin_login`, `complete_login`, `LoginStart` and `FreesoundConfigurationError` are importable from `orchestrator.adapters.freesound`. The request and result types are importable from `orchestrator.adapters.freesound.models`.
- **`get_original`** returns the extension without a dot, lower case (`"wav"`).
- **`post=`** is a callable `post(url: str, form: dict[str, str]) -> tuple[int, bytes]`, returning the status and a body of at most 64 KiB. `FreesoundTokens(settings, *, now=time.time, post=None)` and `complete_login(settings, start, code, *, post=None)` both accept it.
- **`now`** returns epoch seconds. `expires_at` is epoch seconds, equal to `now() + expires_in`. The token file has `schema_version: 1`.
- **A 401 on an API call** triggers one refresh attempt.
  - If the refresh is refused (400 or 401 from the token endpoint), the result is `FreesoundConfigurationError` with the hint `run shotwright freesound-login`.
  - If the refresh fails on the network, the result is `WORKER_UNREACHABLE`.
- **`complete_login`** consumes the `LoginStart` on any attempt, successful or not. A failed exchange requires a new `begin_login`.
- **When `freesound.enabled` is false,** both services raise `FreesoundConfigurationError("freesound is disabled; set [freesound] enabled = true")` before any network call. When `stable_audio.enabled` is false, `generate_stable_audio` answers 422 naming `stable_audio`, as a disabled IndexTTS-2 does.
- **`max_seconds` and the A1.8 byte pre-check** are enforced at submission, in the API path. The composed request is checked before any job exists.

## Amendment 3: post-implementation adjudication (parent, 2026-12-04; binding, later wins)

The parent ran the new test files against the first implementation and had an independent gpt-6.1-sol review it. Each item below was checked against the code.

### A3.1 Test corrections (the tests were wrong)

The test authors could not be resumed, so the parent made these narrow edits and recorded them here:
- **Normalisation follows the provider's bit depth, whatever the container.** A 16-bit FLAC becomes `pcm_s16le`, per A1.10. §7's "FLAC → `pcm_s24le`" applies only to FLAC deeper than 16 bits.
- **FLAC fixture names** drop the trailing underscore, per A2.1.
- **Retained files live in `<run_dir>/attempt-0001/`**, like the image runner's `attempt-NNNN` (`comfyui/runner.py:201`). The run is never retried, so there is exactly one attempt. `StableAudioResult.run_dir` stays the run-level directory.
- **The MCP bridge carries a JSON body under one `payload` argument** (`api/mcp.py` `_route`, `api/manifest.py`). The test reads the body schema there.
- **The descriptor-refusal test** checks for a converted `audio.wav`, not any `.wav`. The fake ComfyUI writes its own refused `.wav` output into the runtime tree.
- **The credits fixture** creates its project directory before opening `ProjectRoot`.

### A3.2 Implementation corrections (the implementation was wrong)

1. **The owned ComfyUI is shut down after every take:** on success, failure and cancel (§2 step 7). Stable Audio holds about 6 GB of VRAM, and it must not stay resident after the GPU slot is released.
2. **Success persistence is all-or-nothing.** If the Asset save fails, no `completed` receipt may remain. Mirror the TTS take recovery: the terminal path verifies the Asset exists; otherwise it marks the receipt failed and discards the take.
3. **Loaders name the verified files.** The graph's `CheckpointLoaderSimple` and text-encoder loader use the basenames of the pinned paths that were hashed. Each name must appear in `/object_info`'s choices. A verified file must never be shadowed by an unverified file with a canonical name in the same directory.
4. **Freesound URLs and exceptions.**
   - Refuse any URL containing whitespace, a control character or DEL before opening it.
   - Convert every transport exception (including `http.client.InvalidURL` and `HTTPException`) into a safe `JobError` raised `from None`. A signed CDN path or query must never appear in an error, log or receipt.
5. **Each invocation is tracked independently.** The adapter is cached across takes, but progress and elapsed time belong to the current job and do not enforce a time limit.
6. **A take cancelled before dispatch still gets its terminal receipt.** `runner.py` currently skips cancelled pending jobs and persists a terminal receipt only for `AUDIO_REVIEW`. Every `_TAKE_KINDS` member now goes through `_take_persistence`'s terminal path. This also corrects the same pre-existing gap for IndexTTS-2.
7. **Graph validation checks link types.** Each linked input's declared type must equal the upstream node's output type at the referenced index.
8. **The FLAC is probed before conversion.** Codec `flac`, 44 100 Hz, 2 channels, checked with ffprobe; anything else → `CORRUPT_ARTIFACT`.
9. **A refresh that fails on the network → `WORKER_UNREACHABLE`**, per A2.3. Only a 400 or 401 from the token endpoint is a `FreesoundConfigurationError`.
10. **FFmpeg conversion remains part of the same job.** HTTP polling intervals do not limit the conversion or total job duration.
11. **Freesound acquisition write failures** with `ENOSPC` → `DISK_EXHAUSTED`. Containment errors pass through unchanged.
12. **Credits for `audio_refs` (a pre-existing defect).**
    - `credits.py` adds each Shot `audio_ref` with an empty binding and an expected type of `"audio"`.
    - `_load_verified_asset` then demands a bound checksum and path, so every Shot with `audio_refs` makes credit collection fail.
    - An `audio_ref` is bound to the matched Asset's own registered `file_path` and `checksum`. The file is still verified against that checksum.

### A3.3 Rejected

- **Checking the live `EmptyLatentAudio` maximum at submission.** It would need ComfyUI booted before a job exists. Submission enforces the configured `max_seconds`, and the runner enforces the live bound. The parent sets the `max_seconds` default from a live measurement (spike 33).

### A3.4 Corrections to A3.2 after the fix round (parent, 2026-12-04)

- **A3.2 item 6 is withdrawn.** `tests/service/test_audiopost.py::test_cancelled_before_dispatch_has_no_generation_run` pins a deliberate existing rule: a take that never dispatched leaves no `GenerationRun` and no files. Stable Audio follows it, and the runner change is reverted. `AUDIO_REVIEW` remains the one kind that writes a receipt for a pre-dispatch cancel.
- **A3.2 item 9 is refined.**
  - A transport failure, or a 5xx, during a 401-triggered refresh → `WORKER_UNREACHABLE`.
  - A refused 3xx, a 400 or 401, an oversize response or a malformed body from the token endpoint → `FreesoundConfigurationError`. None of these is fixed by retrying.
- **A test correction.** `test_a_401_after_refresh_is_a_configuration_error` now makes the refresh succeed and the API answer 401 again. Its earlier setup let the refresh fail on the blocked network, which is `WORKER_UNREACHABLE` under A2.3.
