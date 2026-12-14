# Text-to-speech adapter (IndexTTS-2)

IndexTTS-2 provides **synthesis only**: `generate_indextts2_speech` writes one WAV take and
registers it as a voice `Asset`. There is no mixing, loudness normalisation, resampling,
`PerformanceEdit` or `AudioPostProfile` here. Attaching a take to a Shot is the agent's
job: add the asset id to the Shot's `audio_refs` with `revise_shot`. The contract is
`CONTRACT.md`.

| | IndexTTS-2 |
|---|---|
| For | diegetic voice (someone the recording caught speaking): prosody is the point |
| Runs on | GPU, under the lease, budget and watchdog |
| Operation | `generate_indextts2_speech` |
| Inputs | a consented `speaker_asset_id` and an `emotion` (`none`, `vector`, `text`, `reference`) |
| Deterministic | **no**, there is no seed |

`inspect_tts` (`GET /models/tts`) reports presence only: it starts no process, imports no
torch or onnxruntime and hashes nothing.

## Directing emotion (IndexTTS-2)

- **`reference`** — the most direct control: record yourself (or anyone who consents)
  performing the emotion, register the `.wav` with `voice_consent`, and pass it as
  `emotion_asset_id`. The voice stays the speaker clip's; only the delivery is borrowed.
  Any words will do. IndexTTS-2 reads at most the first 15 s. `strength` (0–1) scales it;
  lower it if the performer's own voice character starts to leak into the take.
- **`vector`** — eight weights. Whatever they leave below a sum of 1 is filled with the
  speaker clip's own delivery, so with a flat speaker clip use weights summing to about
  0.9–1.0, e.g. `afraid 0.7, calm 0.2` (spike 05).
- **`text`** — a description such as `"terrified, voice shaking"`.

A raw take is only part of a performance: spike 05's approved result also needed a
`PerformanceEdit` (widened pauses, breaths) and an audio degradation profile (FR-32).

## Settings

Disabled by default. When disabled, it refuses its operation, naming `[indextts2]`.

```toml
[indextts2]
enabled = false
# runtime_dir = "D:/local-models/index-tts"  # optional absolute checkout path; see Runtime layout
required_vram_gb = 8.0             # required when enabled; strict finite positive numbers
required_ram_gb = 12.0
required_disk_gb = 1.0
startup_allowance_seconds = 300.0  # model load
execution_timeout_seconds = 900.0  # generation, counted from the end of the load
use_fp16 = true
```

**The numbers above are example operator policy, not measured minima.** No VRAM figure for
IndexTTS-2 exists. The only measurement is spike 05 Finding 5: model load failed with 6.0 GB
of physical RAM free and succeeded with 13.6 GB free; model load took 42-53 s. Every run
writes `torch.cuda.max_memory_allocated()` / `max_memory_reserved()` into its `report.json`
and the job's `resource_metrics`, so the first real runs measure it.

IndexTTS-2 jobs run with zero automatic retries. Their hard wall clock is
`startup_allowance_seconds + execution_timeout_seconds`; the adapter enforces the two
allowances separately and the lease/watchdog backstops the sum.

## Runtime layout

`[indextts2].runtime_dir` is an optional absolute path to the `index-tts` checkout. When
it is unset, the shared runtime resolver checks the user runtime directory first and then
the existing legacy checkout; if neither exists, status reports the user runtime directory
as missing. The user runtime root is `%LOCALAPPDATA%/Shotwright/runtimes/indextts2` on
Windows and `$XDG_DATA_HOME/shotwright/runtimes/indextts2` elsewhere, with the platform
standard local-data fallback when the variable is unset. On the creator's existing machine,
no settings file is needed: the resolver finds the checkout in its current legacy location.

The runtime directory is the checkout root. The adapter never installs, downloads, moves,
or modifies the checkout. Keep the existing Windows virtual environment in place because
it embeds absolute paths.

| Item | Path relative to `runtime_dir` |
|---|---|
| IndexTTS-2 repo | `.` (git commit `d9e41aac89fd00b3d71497fddb287b7f24613712`, checked before every run) |
| IndexTTS-2 interpreter | `.venv/Scripts/python.exe` on Windows; `.venv/bin/python` elsewhere |
| IndexTTS-2 checkpoints | `checkpoints` (`config.yaml` SHA-256 `ea9c2815...6539081` and pinned weights, checked before every run) |

## IndexTTS-2 supervision

Each job spawns one `indextts2_worker.py` process (`-B -I`, cwd = the IndexTTS-2 repo,
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). The worker never calls
`ensure_models_available`; every auxiliary model is passed as an explicit local path and a
missing one is an error, not a download. `python indextts2_worker.py --check <repo>` imports the
runtime and prints versions without loading a model.

The GPU lease needs a stable worker identity before any process exists, so
`IndexTTS2WorkerControl` reports this process's pid (as H3 does) and its `terminate()` /
`unload()` kill the current attempt's process tree. The watchdog deadline, the startup
allowance, the execution timeout and job cancellation all end the process.

## Voice consent (FR-16)

Voice identity needs consent, not merely a licence; the two are recorded separately on the
`Asset` as `voice_consent` (`synthetic`, `creator_own_voice`, `licensed_for_cloning`,
`licensed_recording`) and `voice_consent_basis` (who consented and how, or which licence
permits cloning; required for every value except `synthetic`).

- An IndexTTS-2 `speaker_asset_id` must be an Asset of type `voice` or `audio`, a `.wav`
  whose bytes match its registered checksum, with a clonable `voice_consent`
  (`synthetic`, `creator_own_voice`, `licensed_for_cloning`). Anything else is refused
  before a job is submitted.
- A `licensed_recording` clip is permitted as an `emotion` reference only, never as a
  speaker reference.
- A human reference clip enters through `create_asset` (multipart: HTTP or the CLI, not MCP):
  `.wav` files starting `RIFF....WAVE`, stored under `assets/audio/{asset_id}/`, limited by
  `[upload] max_audio_bytes` (default 50 MiB). A `type=voice` upload without `voice_consent` is
  refused.
- An IndexTTS-2 take inherits the consent and basis of its speaker reference, and its
  `reuse_scope` is the most restrictive of the speaker and emotion references.

## Files and provenance

```
generated/tts/{shot_id}/v{shot_version:04d}/{run_id}/
    take.wav  text.txt  report.json  logs/stderr.txt  logs/stdout.txt
```

`report.json` records the engine and version, the speaker identity, the request settings,
`text_sha256`, the output `sha256`, `sample_rate`, `channels`, `duration_seconds`, timings,
the VRAM figures and `"deterministic": false`. A `GenerationRun` is saved for every run that
reaches the adapter; a failed or cancelled run leaves no `take.wav` and no Asset. The take
is registered in place as `tts-{run_id}`. Native sample rate and channels are kept.

## Open decision: licence classification

`credits.py` treats any licence other than CC0-1.0 or CC-BY-4.0 as a publication blocker.
Until the creator decides how generated speech is classified, takes record
`license = "Generated speech; rights classification pending creator decision"`, which the
credits check reports as a blocker. That is deliberate: it keeps the question visible.
