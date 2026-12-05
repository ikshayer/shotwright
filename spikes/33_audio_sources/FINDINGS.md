# Spike 33: audio sources, live verification

This spike checks the Freesound and Stable Audio adapters
(`orchestrator/adapters/AUDIO_SOURCES_CONTRACT.md`) against the real services. Each
result below states what was run; nothing here is inferred from tests.

## Stable Audio 3 Medium: verified end to end (2026-12-04)

One 5-second take went through the whole production path: the REST route, `JobRunner`,
`StableAudioAdapter`, the owned ComfyUI 0.44.0 child, FLAC output, FFmpeg conversion,
and the Asset and `GenerationRun` persistence.

- **Inspect.** `GET /models/stable-audio` returned 200. It reported both pins present at
  their exact sizes (9,222,116,660 and 1,187,264,003 bytes) without hashing.
- **Submit.** The route returned 202 with `job_id`, `run_id` and
  `asset_id = stable-audio-<run_id>`.
- **Job.** Completed on attempt 1.
  - Wall time 185.75 s, of which 39.0 s was generation.
  - Startup, meaning pin hashing of 10.4 GB plus server boot, was therefore about 147 s.
  - GPU baseline 2,157 MB, peak 7,565 MB: about 5.4 GB for the model.
- **Output.** `pcm_s24le`, 44,100 Hz, 2 channels, 5.016 s, stored at
  `generated/stable_audio/s1/v0001/<run_id>/attempt-0001/audio.wav`. Alongside it are
  `workflow.json`, `object-info.json`, `metadata.json`, `pin-manifest.json` and
  `job.jsonl`.
  - The ComfyUI FLAC was named `audio_00001.flac`, confirming A2.1: no trailing
    underscore.
  - The whole project, including the runtime tree, used 3.5 MB of disk.
- **Asset.** `type=audio`, `generated=true`, `provider=stable-audio-3-medium`,
  `license=Stability-AI-Community-License-output`, `reuse_scope=project`. The model
  licence names revision `75aad88`.
- **Shutdown.** After the take, no ComfyUI or Python process remained and VRAM returned to
  baseline (1,869 MB).

### Settings changed from these measurements

- **`startup_allowance_seconds`: 156 → 220.** The old value left a 9 s margin over the
  measured 147 s, and every take pays the startup because the worker is shut down after
  each one.
- **Documented `required_disk_gb`: 12 → 1.** A take writes a few megabytes.

### Duration ceiling: not yet measured

- **What the live `/object_info` says.** `EmptyLatentAudio.seconds` has a default of 47.6,
  a minimum of 1 and a maximum of 1000. The 1000 is a UI bound, not a model limit.
- **Why it is still unmeasured.** A probe of 47.6 s and 90 s takes was submitted and was
  generating when Claude Code's memory-pressure reaper stopped it. The system had run
  critically low on host RAM. Free RAM afterwards was 10 GB, with no process left
  behind.
- **Effect on settings.** `max_seconds` stays capped at 30 until a longer take is measured
  at a time when host memory allows it.
- **Lowest-RAM point.** The checkpoint loads into host memory, and the spike's lowest
  available RAM was 7.47 GB. RAM, not VRAM, is the resource to watch.

## Freesound: not yet verified live

The OAuth login is interactive (`cctv-pipeline freesound-login`): the creator authorises in
the browser and pastes the code. It has not been run with the production adapter, so live
search and acquisition are unverified.

What the earlier API probe established, and the contract encodes:
- licence URLs come back exactly as three spellings;
- downloads 302 to a signed `cdn.freesound.org` URL;
- the API is free for non-commercial use only.

## Not verified

- A Freesound search, and a CC0 acquisition registered as an Asset, against the live API.
- Any Stable Audio take longer than 5 s.
- The behaviour of the RAM guard under real memory pressure during a take.
