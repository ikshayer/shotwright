# Contract — text-to-speech adapter: IndexTTS-2 (GPU)

Drafted 2026-11-16, before code, so that the implementer and a blind test author work
from the same statement. Where this file and the PRD disagree, the PRD wins; say so.

## 0. Why, and what is out of scope

PRD FR-08 covers diegetic voice synthesis (spike 05):

- **Diegetic voice** (someone the recording caught speaking): prosody is the point.
  **IndexTTS-2**, GPU, separates speaker timbre (a reference clip) from emotion.

This contract adds **synthesis only**: the operation writes one WAV take and registers
it as a voice `Asset` with full provenance. Out of scope, and must not be started:
mixing, `PerformanceEdit`, `AudioPostProfile` (FR-32), loudness normalisation,
resampling, attaching takes to a Shot (the agent does that with the existing
`revise_shot`, by adding the asset id to `audio_refs`). `emo_audio_prompt` was out of scope
here until the 2026-11-16 amendment in 3.3 added it as emotion mode `reference`.

## 1. Runtime layout (settings-driven)

`[indextts2].runtime_dir` is an optional absolute path to the IndexTTS-2 checkout. The
shared runtime resolver uses that path when set. When unset, it checks the user runtime
location, then the existing legacy checkout; if neither exists it reports the user runtime
location as missing. Its Windows root is `%LOCALAPPDATA%/Shotwright/runtimes/indextts2`
(with an `AppData/Local` fallback); elsewhere it is `$XDG_DATA_HOME/shotwright/runtimes/indextts2`
(with `~/.local/share` fallback). The existing creator machine needs no settings file.

The runtime directory is the checkout root. Inside it, the repository is `.`, the Windows
interpreter is `.venv/Scripts/python.exe` (POSIX uses `.venv/bin/python`), and checkpoints
are in `checkpoints/`. The existing Windows environment stays in its current location,
since its paths are absolute. The adapter never installs, downloads, copies, moves, or
modifies the runtime or weights. A take IndexTTS-2 clones from a reference inherits that
reference's `reuse_scope`.

## 2. Settings

Top-level section in `orchestrator/platform/settings.py`, an `_Section` subclass (so unknown
keys are rejected), **disabled by default**:

```toml
[indextts2]
enabled = false
runtime_dir = "/absolute/path/to/index-tts"  # optional; checkout root
required_vram_gb = 8.0           # required when enabled; strict finite positive numbers
required_ram_gb = 12.0
required_disk_gb = 1.0
startup_allowance_seconds = 300.0  # > 0; model load (measured 42-53 s, spike 05)
execution_timeout_seconds = 900.0  # > 0
use_fp16 = true
```

- `runtime_dir`, when set, must be absolute. When unset, the shared runtime resolver checks
  the default user runtime directory and then the legacy checkout; setup status, inspect, and
  the adapter use the same resolved path.
- `[indextts2]` follows `MinimaxH3Settings` exactly: when `enabled`, every reservation must
  be set; reservations reject booleans, strings, non-finite and non-positive values.
- The numbers above are **example operator policy, not measured minima**. No VRAM figure
  for IndexTTS-2 exists; the only measured fact is spike 05 Finding 5 (load failed with
  6.0 GB physical RAM free, succeeded with 13.6 GB free). The README must say so.
- A disabled engine refuses its operation with an error that names the settings section,
  the same way a disabled `[minimax_h3]` does.

## 3. Operations

Added to `OPERATIONS` in `orchestrator/api/routes.py`. HTTP, CLI and MCP then follow
automatically. `generate_indextts2_speech` joins `ASYNC_ADAPTER_OPERATIONS` (HTTP 202).

| name | method | path | async |
|---|---|---|---|
| `inspect_tts` | GET | `/models/tts` | no |
| `generate_indextts2_speech` | POST | `/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/speech/indextts2` | yes |

Summary must say enough for an agent to choose correctly, e.g. *"Synthesise a diegetic
voice take with IndexTTS-2 on the GPU, cloning a consented speaker reference and steering
emotion"*.

### 3.1 `inspect_tts`

Model-free, like `inspect_h3`: it must not import torch or onnxruntime, start the
runtime, or hash large files. It returns for `indextts2`: `enabled`, `runtime_present`
(interpreter file exists), `checkpoints_present` (`config.yaml` exists). Plus a `limitations` list.

### 3.2 Common request rules (`generate_indextts2_speech` body)

- `extra="forbid"`; pydantic model declared next to the service, as `H3GenerateBody` is.
- `expected_version`: the Shot's current mutation token (`StrictInt`). A stale value is
  refused exactly as `generate_h3_candidate` refuses it.
- **Exactly one** of `text` or `text_file`. `text_file` is a project-relative UTF-8 file
  read through `ProjectRoot` (containment applies). The text is used byte-for-byte after
  UTF-8 decoding; whitespace and line endings are preserved, not normalised.
- The text must contain a non-whitespace character and be at most **8,192 UTF-8 bytes**.
- Validation happens synchronously, before a job is submitted; an invalid request creates
  no job and writes no files.

### 3.3 `generate_indextts2_speech` body

| field | type | rule |
|---|---|---|
| `expected_version` | int | see 3.2 |
| `text` / `text_file` | str | see 3.2 |
| `speaker_asset_id` | str | a registered voice reference, section 5.2 |
| `emotion` | object | discriminated on `mode`, below |

`emotion` is one of:

- `{"mode": "none"}`
- `{"mode": "vector", "happy": f, "angry": f, "sad": f, "afraid": f, "disgusted": f,
  "melancholic": f, "surprised": f, "calm": f}` — all eight keys required, each finite and
  in [0.0, 1.0], at least one greater than 0. Passed to IndexTTS-2 as `emo_vector` in
  exactly that order.
- `{"mode": "text", "description": str}` — non-blank, at most 500 characters. Passed as
  `use_emo_text=True, emo_text=description`.
- *(Amended 2026-11-16.)* `{"mode": "reference", "emotion_asset_id": str, "strength": f}` —
  emotion taken from a recorded performance while the voice stays the speaker's
  (IndexTTS-2's `emo_audio_prompt`, `emo_alpha = strength`). `strength` is finite, in (0, 1],
  default 1.0. The clip is a person's voice even though the take will not sound like them,
  so it obeys every speaker-reference rule: a registered `.wav` of type `voice` or `audio`,
  bytes matching its checksum, `voice_consent` set (5.2), verified at submission, re-checked
  at execution, and handed to the worker as a private hashed copy (`input/emotion.wav`,
  deleted after the run). IndexTTS-2 reads at most its first 15 s. The report records the
  clip's id, hash, consent, reuse scope and strength; the `GenerationRun` lists it as an
  input; the take's `reuse_scope` is the most restrictive of the speaker's and the emotion
  clip's; the take's `voice_consent` is the speaker's, since the speaker is whose voice it is.

**Vector weights and the speaker's own delivery** (measured 2026-11-16): IndexTTS-2 mixes
`emovec = Σ wᵢ·eᵢ + (1 − Σ wᵢ)·speaker_emotion` (`infer_v2.py:580`). Weights summing below 1
fill the remainder from the speaker clip's own delivery, so a flat speaker clip needs weights
summing to about 0.9–1.0 to be heard; spike 05's audible variants did. The operation's field
description says so, for agents.

No seed field: IndexTTS-2 sampling is not deterministic, and the report must say so.

## 4. Execution

### 4.1 Jobs

- `generate_indextts2_speech` binds the job to the Shot (budgets and the job journal key on the Shot),
  through the existing `JobRunner`. `AdapterKind` member: `TTS_INDEXTTS2`.
- `TTS_INDEXTTS2` is a **GPU** kind: `queue.run` with the lease, budget checks and
  watchdog, reservations taken from `[indextts2]`, retries per shot **zero** (no automatic
  retries, same as H3).
- It does not modify the Shot, its status, its approval, or any `ShotOutput`. It behaves
  like H3 candidates in that respect: a take is an input the agent may choose to attach.

### 4.2 IndexTTS-2 subprocess

- One subprocess per job: `[indextts_python, "-B", "-I", <helper>, <request.json>]` with
  cwd set to the IndexTTS-2 repo. The helper is a committed, stdlib-plus-`indextts` script,
  `orchestrator/adapters/tts/indextts2_worker.py`; it must not import `orchestrator`.
- Environment adds `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. All auxiliary models
  load from `checkpoints/` (local folders with `local_files_only=True`); a run that would
  need the network must fail, never download (FR-16).
- The helper constructs `IndexTTS2(cfg_path=..., model_dir=..., use_fp16=<setting>)`,
  calls `infer(spk_audio_prompt=<reference wav>, text=..., output_path=<tmp wav>, ...)`,
  and writes a JSON result file: load seconds, generation seconds, and
  `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` in bytes. These are the
  first VRAM measurements of IndexTTS-2 in this project; they go into the report.
- The process must be killable by the lease and watchdog: whatever worker object the GPU
  lease requires must expose this subprocess (its pid, terminate), so cancellation, the
  startup allowance and the execution timeout all end the process and release the GPU.
  The implementer reads `orchestrator/jobs/lease.py` and the H3 worker to satisfy this.

### 4.3 Output validation

The temporary WAV is opened with the stdlib `wave` module and must be PCM, 1 or 2
channels, a positive sample rate, and more than zero frames. Only then is it renamed to
its final name. Native sample rate and channels are kept: no resampling, no loudness
change (FR-08's -18 LUFS target applies to the final mix, later).

## 5. Provenance, consent and registration

### 5.1 Files

A successful run writes, through `ProjectRoot` only:

```
generated/tts/{shot_id}/v{shot_version:04d}/{run_id}/
    take.wav
    text.txt          the exact text, UTF-8
    report.json
    logs/stderr.txt   the subprocess stderr
    logs/stdout.txt   the subprocess stdout
```

`report.json` records at least: `engine` (`indextts2`), engine version (IndexTTS-2's git
commit, `config.yaml` SHA-256, and weights digest), speaker identity (`speaker_asset_id`,
its checksum, its `voice_consent`), the request settings, `text_sha256`, the output's
`sha256`, `sample_rate`, `channels`, `duration_seconds`, timings, the VRAM figures from 4.2,
and `"deterministic": false`. A `GenerationRun` is saved for every run, successful or not; a
failed or cancelled run leaves no `take.wav` and no registered Asset. *(Amended 2026-11-16.)*
A job cancelled before dispatch never started a run, so it has no `GenerationRun`; the job
journal records its cancellation. A cancel that arrives as a run completes yields exactly
one outcome: completed with its Asset, or cancelled with neither Asset nor `take.wav`.

### 5.2 Voice consent on Assets (FR-16)

FR-16: *"Voice identity requires consent, not merely a licence ... the two are recorded
separately on the asset."* Two optional fields are added to `Asset`:

- `voice_consent`: `"synthetic"` | `"creator_own_voice"` | `"licensed_for_cloning"` | `None`
- `voice_consent_basis`: free text — who consented, how, when, or which licence permits
  cloning. Required, non-blank, whenever `voice_consent` is set to a non-`synthetic` value.

Both default to `None`, so existing registry records still load (FR-28).

*(Amended 2026-11-17, creator decision.)* A fourth value, `"licensed_recording"`, records a
recording licensed for reuse but not for cloning, such as a clip from an openly licensed
emotional-speech dataset (CREMA-D: ODbL + DbCL). It requires a non-blank
`voice_consent_basis` naming the licence and a `source_url`, like the other non-synthetic
values. Such a clip may be an IndexTTS-2 **emotion reference** only: it lends delivery, not
identity. Used as a `speaker_asset_id` it is refused before any job, and a speaker whose
consent changes to it after submission is refused at execution by the 3.3 re-check. A take
never inherits `licensed_recording`; its `voice_consent` is always the speaker's.

An IndexTTS-2 `speaker_asset_id` is accepted only if the Asset exists, its `type` is
`voice` or `audio`, its file is a `.wav` whose bytes match its registered checksum, and
`voice_consent` is one of the three clonable values above. Anything else is refused before
a job is submitted, with a message that names the missing consent.

### 5.3 Registering a take

On success the take is registered as an `Asset` in place (no copy):

| field | IndexTTS-2 |
|---|---|
| `asset_id` | `tts-{run_id}` |
| `type` | `voice` |
| `generated` | `True` |
| `provider` | `indextts2` |
| `file_path` / `checksum` | the take |
| `model_or_voice_license` | `"bilibili Model Use License (IndexTTS-2; royalty-free below 100M MAU / RMB 1bn)"` |
| `voice_consent` | inherited from the speaker reference |
| `voice_consent_basis` | inherited from the speaker reference |
| `license` | see below |
| `reuse_scope` | the speaker reference's `reuse_scope` |

**`license` is an open creator decision, not settled here.** `credits.py` treats any
licence other than CC0-1.0 / CC-BY-4.0 as a publication blocker. Until the creator decides
how generated speech is classified, takes record `license = "Generated speech; rights
classification pending creator decision"`, which the credits check will report as a
blocker. That is deliberate: it keeps the question visible instead of guessing.

### 5.4 Uploading a human reference clip

`create_asset` (the multipart upload) gains audio: `.wav` files whose bytes start with
`RIFF....WAVE`, `type` `voice` or `audio`, stored under `assets/audio/{asset_id}/`, with
their own size limit in `UploadLimits`. The registration form accepts `voice_consent` and
`voice_consent_basis` with the rule in 5.2; a `type=voice` upload without `voice_consent` is
refused. *(Amended 2026-11-16.)* `source_url` is not required when `voice_consent` is
`creator_own_voice`: the recording is the creator's own act and has no URL, and the basis
records its provenance. Every other non-generated asset still requires it. TTS failures map
to their own error codes (`validation_error` with `field="speech_request"`, 422, and
`tts_setup_unavailable`, 503), not H3's. That `field` applies to semantic refusals made by
the TTS service (a missing `text_file`, missing consent, an unknown speaker); a body the
request schema itself rejects (blank text, unknown keys, wrong types) gets the shared
request-validation envelope that every operation uses. Multipart operations are not MCP tools, so a human voice reference can only enter
through HTTP or the CLI. That is acceptable: it is the creator's act.

## 6. Errors

Use the existing `JobError` taxonomy and the H3 error mapping as the model: validation
failures are client errors before any job exists; a missing runtime or weight mismatch is
a setup/artifact error naming the path; timeouts, cancellation and subprocess failures are job
failures recorded on the `GenerationRun`. Subprocess stderr goes to the log file, and the
error message carries its last few lines.

## 7. Documentation

`orchestrator/adapters/tts/README.md`: what IndexTTS-2 is for, the settings block with
the "example policy, not measured minima" warning, the runtime layout, the consent rules,
and the open licence decision.

## 8. Rules for the test author

- Test against this contract and the existing public surfaces only. Do not read the
  implementation.
- No test may start the real IndexTTS-2.
- Fake the subprocess boundary (injectable `popen`, as the PostProfile and H3 tests do).
- Report contract ambiguities as findings; never resolve them by guessing in a test.

## 9. The implementer must report

Every place the code had to differ from this contract and why; what in the lease/worker
protocol was awkward for a per-job subprocess; anything left unimplemented.
