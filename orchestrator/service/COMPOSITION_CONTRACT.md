# Contract — composing adapter requests from domain records (FR-04, FR-21, FR-14)

Written by the orchestrator. Implementation and tests come from **different agents working
in parallel from this file**, neither reading the other's output. Where they disagree, this
file decides and the disagreement is reported, never patched away.

## Why this exists

`build_scene` fails, and thanks to the diagnosability work the record now says why:

```
error_origin: adapter   cause: ValidationError
traceback: ... runner.py:103  RenderRequest.model_validate(payload)
8 validation errors for RenderRequest
  shot_version / run_id / degrade_seed / duration_sec / camera_profile / scene  Field required
  project_id / episode_id  Extra inputs are not permitted
```

The raw route payload reaches the adapter because **nothing turns domain records into the
adapter's typed request.** The integration contract says `payload` is "the adapter's own
request model, passed through untouched", which means something upstream must build it.
Nothing does. This is that something.

## Where it lives, and what it may not do

A new module in the service layer: `orchestrator/service/compose.py`. The service layer is
where work spanning store and domain belongs.

It **reads** records and **returns** typed requests. It writes nothing, mutates nothing,
and holds no lock. It is pure given a store, which is what makes it testable without GPU,
Blender or FFmpeg.

**It must not invent a profile, a seed or a resolution at call time.** Every value comes
from a record or from `Settings`; a default that exists only in composition code is a
second source of truth, which this project has been bitten by repeatedly.

## The three creation gaps that block it

`RenderRequest` needs a **`CameraProfile` entity** — not the `"dvr-2005"` *string* that
`Shot.camera_profile` holds. `PostProfileSpec` needs a **`PostProfile` entity**. Neither
has a creation operation, so neither record can exist. This is the same class of gap as the
missing episode creation, and the whole-table guard cannot catch it because there is no
route at all to fail.

**Binding:**

1. Add `create_camera_profile` and `create_post_profile`, following `create_episode`:
   persist a domain-validated entity, creation not revision, entering the service boundary
   under the command lock with no cascade, conflict rather than overwrite (`create_camera_profile`
   clones `based_on` and merges `overrides` with `camera_id` from the path; `create_post_profile`
   checks URL/body identifier matching). Both reachable from HTTP **and** CLI (AT-10), and both
   must appear in the operation table and `orchestrator/api/CONTRACT.md`.
2. **`create_project` materialises the named defaults into the project.** `Project` already
   carries `output_profile: "dvr-2005"`, and the PRD names that profile, so a text-only
   Phase 1 run must work without anyone authoring a profile first. Materialise them as
   ordinary project-local records — **not** read from code at render time, because
   invariant 1 makes project-local JSON the source of truth. Record where the default came
   from so it is traceable.
3. The defaults' *content* comes from what is already measured. `dvr-2005` is named
   throughout the PRD; spike 01 measured the degradation chain and
   `orchestrator/service/data/post_profile.json` (promoted from spike 01) holds a real profile. **Use the
   measured file; do not compose a new chain by hand.** If a field has no measured value,
   say so rather than inventing one.

## What to compose, and where each value comes from

### `RenderRequest` (Blender, for `build_scene` and `render_preview`)

| Field | Source |
|---|---|
| `shot_id` | the `Shot` |
| `shot_version` | the content version from `load_with_version` — a **content** version, never a mutation token |
| `run_id` | generated per attempt, and recorded on the `Job` so the artifact is traceable |
| `degrade_seed` | **`Shot.degrade_seed`** — it already exists on the record |
| `duration_sec` | `Shot.duration_sec` |
| `camera_profile` | the `CameraProfile` record named by `Shot.camera_profile` |
| `scene` | a `SceneSpec` — see below |
| `mode` | `"preview"` for `render_preview`, `"master"` for a final render |
| `engine` | `"eevee"`. The engine id on this machine is `BLENDER_EEVEE`, **not** `BLENDER_EEVEE_NEXT`. Cycles stays opt-in and has never been run here |
| `master_resolution`, `samples`, `gpu_device` | leave the model's defaults unless `Settings` carries a value |

**Do not derive the stage seeds.** `orchestrator/domain/seeds.py` already provides
`derive_seed(shot_id, degrade_seed, stage, maximum)` and the adapters call it themselves.
Composition supplies the **base** `degrade_seed` only. Deriving it here would duplicate the
derivation and break determinism's single source (invariant 5).

### SceneSpec and Location structure

Every Shot requires a Location. Its current successful, hash-verified GenerationRun
provides the structure .blend; composition binds that receipt to RenderRequest and
places separately sourced props, materials, environment, and Shot direction in the typed
request. build_scene opens the structure, applies those bindings, performs geometry
checks against Blender's evaluated structure, and saves the shot scene. Rendering uses the
saved shot scene. A missing or stale Location build fails with a request to run
build_location first. Structure scripts and their asset helper are documented in
shotwright://references/location-scripts.

### `PostProfileSpec` (FR-21, for degradation)

`identity` is the `PostProfile` record named by `Shot.post_profile` or `Project.output_profile`.
`overlay` and encoder quality (`preset`, `crf`, `pix_fmt`, `threads`) come from that
`PostProfile` record, while `output_fps`, `storage_resolution`, `sample_aspect_ratio`,
`artifact_schedule`, and `encode.codec` come directly from the `CameraProfile` passed to
`compose_post_profile_spec`. FR-21 supports **frame-indexed drop/freeze and `in_recording`
overlays only** — timestamp-unstable events are deferred to P1 by creator decision (`on_playback`
overlays were later implemented at cut assembly).

## Out of scope, and why

**`generate_media` is excluded.** `ImageRequest` requires `models: tuple[ModelPin, ...]`,
and each `ModelPin` needs a path, a SHA256, a source and a licence id. Those hashes exist
only as **prose in §8.4** — there is no machine-readable pinned-model manifest, and
`Settings.models` carries only roots and an extra-paths file. Composing a `ModelPin` would
mean inventing provenance for executable model weights, which FR-25 forbids outright.
Report it; do not build it. A pinned manifest is its own piece of work.

## Test rules

- No GPU, Blender, ComfyUI, FFmpeg or network. Composition is pure given a store, so test
  it directly against real records.
- Required cases: a composed `RenderRequest` validates and carries the shot's own
  `degrade_seed`, `duration_sec` and content version; `shot_version` is the content version
  and not a mutation token; a missing `CameraProfile` record fails with a clear error rather
  than a validation cascade; `mode` differs between preview and master; the composed
  request round-trips through `RenderRequest.model_validate` without extras; the same shot
  composes identically twice except for `run_id` (determinism, invariant 5); a
  `PostProfileSpec` composes from the project's named profile; and composition performs no
  writes.
- Creation cases for both new operations mirror `create_episode`'s: creates, conflicts
  rather than overwrites, invalid payload is 422 from the entity's own validators,
  API/CLI parity driven from the route table (with URL/body identifier mismatch 400 on
  `create_post_profile`, and `camera_id` taken from the path and refused in `overrides` on
  `create_camera_profile`).
- One case must assert `create_project` materialised the defaults, and that a render can be
  composed on a freshly created project **without any profile authoring**.

## Verification

```
D:\Work\video_pipeline\.venv\Scripts\python.exe -m pytest -o addopts="" -q
D:\Work\video_pipeline\.venv\Scripts\python.exe -m ruff check orchestrator/ tests/ --output-format=concise
```

Baseline on `main`: **1291 passed, 31 skipped**, ruff clean, about 153 s.

**The real criterion is the pipeline.** `build_scene` must stop failing on
`RenderRequest` validation. Drive the CLI walkthrough — project, episode, script, shots,
build-scene — and report the resulting job record. If Blender then fails for a *Blender*
reason, that is progress and the record will now say so; if it succeeds, say what it wrote.

## Amendment 1 — adjudication, and what the pipeline now hits instead

**Composition works.** `build_scene` passes `RenderRequest` validation and the job reaches
`running`. Verified independently by re-running the CLI walkthrough: the project contains
`camera_profiles/dvr-2005/v0001.json`, `post_profiles/dvr-2005.json`, the episode, the
script at `v0001` and the shot at `v0001` — all as project-local records, so invariant 1
holds and nothing is read out of code at render time.

Suite after reconciliation: **1323 passed, 33 skipped**, ruff clean.

### Ratified, including two places the implementation beat this contract

- **`compose_render_request(store, *, shot_id, episode_id, run_id, mode)`** is the
  signature. The contract named the module but not its functions — the same omission that
  produced the `AdapterRequest` mismatch — so the test author assumed positional ids and
  no `run_id`. The implementation is better on both counts and the tests moved:
  keyword-only arguments make transposing two same-typed id strings impossible, and
  `episode_id`/`shot_id` are exactly that hazard; and taking `run_id` as an **input** keeps
  composition pure, which is what makes "deterministic except `run_id`" testable without
  patching randomness. The determinism test is now stronger for it — two *different*
  run ids, every other field identical.
- **`PostProfile` was extended in the domain**, with `PostProfileOverlay` and
  `PostProfileEncode`, rather than composition reading the measured spike JSON at call
  time. Under Option B (2026-12-13), `output_fps`, `storage_resolution`,
  `sample_aspect_ratio`, `artifact_schedule`, and `encode.codec` were removed from
  `PostProfile`/`PostProfileEncode` so they live solely on `CameraProfile`, while
  `PostProfile` retains `PostProfileOverlay` and `PostProfileEncode` quality settings
  (`preset`, `crf`, `pix_fmt`, `threads`) and `compose_post_profile_spec` derives the
  format/cadence/schedule/codec fields directly from the `CameraProfile`.
- `compose.py` performs no writes, takes no lock and derives no stage seeds; it supplies the
  base `Shot.degrade_seed` only, leaving `domain/seeds.py` the single source of derivation.
- Location structure is created by the owning Script's Blender build script and recorded
  by a version-bound GenerationRun; Shot composition requires its matching verified
  receipt and never supplies built-in geometry.

### Three test reconciliations, all toward the implementation

`test_adapters.py` seeded a `Shot` with no `CameraProfile`, so `/scene` and `/preview`
correctly answered `404 "Shot 'x' references missing CameraProfile 'dvr-2005'"` — an
incomplete fixture, not a routing fault. Its `r"degrad|post.?profile"` matcher also caught
`create_post_profile` and demanded `202` from a creation route; narrowed to `r"degrad"`.
And the profile had to be written with `store.create()`, since `CameraProfile` is a
`VersionedEntity` and the store refuses `save()` with a message that says exactly that.

### Historical diagnosis: watchdog false failures (superseded by Round 1a)

The following log and analysis record a past failure mode; they are retained as historical
debugging evidence and do not define current job termination behavior. Round 1a removed
throughput/stall termination. Current jobs continue until completion or AI cancellation,
subject to genuine resource admission and dead-process checks.

```
error_kind: budget_exceeded
error_message: "VRAM thrash suspected: job progress rate fell below configured floor"
traceback: queue.py _fail_throughput_stall
error_origin: null
states: queued, queued, queued, running, queued, failed, failed
```

At the time, the throughput watchdog killed a healthy render. Two defects were found:

1. **A render reported no progress, so it was indistinguishable from a stall.** The floor
   attempted to catch VRAM thrash. Once the startup allowance lapsed, a job whose `progress`
   stayed at `0.0` was failed — and the Blender adapter did not report progress during the
   render. §8.4 measures 0.56–0.63 s/frame, so a 12-second shot at a 60 fps master is
   several minutes of legitimate silence.

   At that point, adapter reviews requested `throughput_floor_per_second=0` because real
   render progress was not yet reported. Round 1a removed the throughput floor and stall
   watchdog; progress remains observational and informs the AI.

2. **Historical startup-allowance finding.** `resources.startup_allowance_seconds` then defaulted
   to `74.0`, and §8.4's measured cold Blender shader cache is **~74 s**. A bound equal to
   its own measurement fails about half the time. This is the same error already corrected
   once for ComfyUI, where a 33.5 s clean-boot figure was used as a bound for work that also
   hashes multi-gigabyte files. A bound must exceed its measurement.

3. **`error_origin` is `null` for queue-raised failures that are not `INTERNAL`.** The
   diagnosability work sets `job_queue` only when the kind is `INTERNAL`, so a
   queue-raised `BUDGET_EXCEEDED` failures named no layer. That watchdog failure path has
   been removed; unrelated queue-raised failures still identify `job_queue` as their origin.

### Still open

- **`generate_media` remains uncomposable**, and correctly untouched: `ImageRequest` needs
  `ModelPin`s carrying path, SHA256, source and licence, and those hashes exist only as
  prose in §8.4. Composing one would mean inventing provenance for executable model
  weights, which FR-25 forbids. A machine-readable pinned manifest is its own work.
- **`degrade_media` is not wired to a composed request.** `compose_post_profile_spec` exists
  and is validated against the measured profile, but the contract never said how to select
  the master and font paths a degrade request needs.
- **`create_project`'s three record writes share a lock but have no multi-file recovery
  rule**, and materialising the defaults requires the spike files to be present at creation
  time. Both were reported rather than papered over.
- The measured spike does **not** cover the default `CameraProfile`'s rebuild-triggering
  optics and lighting; those keep domain defaults, and the limitation is recorded in the
  PostProfile provenance rather than hidden.
