# Shot Fields, AnomalySpec Variants, Validation, and Merge Rules

Reference for `pipeline_propose_shots` (`shots`) and `pipeline_revise_shot` (`changes` +
`expected_version`). When shots originate from a structured `Script`, prefer
`pipeline_derive_script_scene_plan` instead of authoring shots manually.
Use `pipeline_get_episode` for the compact Shot list in story order or `pipeline_get_shot`
for one full current Shot and its resolved CameraProfile and Location heads. Use the
returned `expected_version` mutation token for `pipeline_revise_shot`; it can differ from
the Shot's content `version`. For derivation, use each Shot token in
`expected_shot_versions`; `get_location` tokens go in `expected_location_versions`.
Propose, revise, and derive results return the same token.

## Creation vs Revision

- `pipeline_propose_shots`: appends a non-empty list of version-1 draft `Shot`s to an existing `Episode` (`404` if missing) and appends any new `shot_id`s to `Episode.shot_ids`.
  - Required fields per Shot: `shot_id`, `episode_id` (must match the path `episode_id`; `400` on mismatch), `camera_profile`, `duration_sec` (`> 0`).
  - Duplicate `(episode_id, shot_id)` entries in the same batch are refused (`422`). If any `shot_id` already exists in the Episode, the call answers `409` before writing any Shot.
  - Server-enforced on creation: `version=1`, `supersedes=null`, `status="draft"`, `approval_review_id=null` (`schema_version` defaults to `2`).
  - Appending new Shots to `Episode.shot_ids` revokes the Episode's cut approval and runs cut-wide `on_playback` overlay preflight against the cut resolution.
- `pipeline_revise_shot`: revises an existing `Shot` by merging non-empty `changes` onto the current head after CAS on `expected_version` (`409` on conflict, `404` if missing).
  - Server-managed keys refused in `changes`: `shot_id`, `episode_id`, `version`, `supersedes`, `schema_version`, `status`, `approval_review_id`.
  - Fixed fields set automatically by the service: `version` increments by 1, `supersedes` is set to the prior version, `status` resets to `"draft"`, and `approval_review_id` is cleared to `null`.
  - Revising a Shot revokes the Episode's cut approval and runs cut-wide `on_playback` overlay preflight whenever the cut resolution or the Shot's `camera_profile` changes.

## Patch Merge Rules (`pipeline_revise_shot`)

- Non-empty objects merge recursively into model-typed fields (and matching-discriminator union fields); `{}`, mappings, lists, scalars, `null`, and union objects switching discriminator replace whole.
- `figure_params` is a mapping (`dict[str, float | str | bool]`): sending `figure_params` replaces the entire mapping (to add, update, or remove keys in one revision, or clear it with `{"figure_params": {}}`).
- `anomaly` is a discriminated union (`discriminator="kind"`): when `Shot.anomaly` is set and `changes.anomaly` keeps the same `kind` (or omits `kind`), it merges recursively (including nested `timing`); when `Shot.anomaly` is `null` or `changes.anomaly` specifies a different `kind`, the new object replaces the old variant in one revision.
- Lists (`asset_ids`, `audio_refs`, `artifact_schedule`, `dependencies`, `creator_authored`), scalars, and `null` replace the base value whole.

## `camera_profile` and `camera_profile_version` Rule

- `camera_profile_version` (`int >= 1 | null`, default `null`) pins the `CameraProfile` version accepted during framing approval (post-only fields continue to resolve from the latest `CameraProfile`).
- `camera_profile_version` is **not** server-managed. If `camera_profile_version` is currently set on the head Shot and `changes` modifies `camera_profile`, you **must** also pass `"camera_profile_version": null` in `changes`; otherwise the revision is refused (`422`) until framing is re-accepted against the new profile.

## Shot Fields

### Identity & Structure

- `shot_id` (`str`, required on propose, refused in `changes`): identifier of the Shot within the Episode.
- `episode_id` (`str`, required on propose and must match the URL path, refused in `changes`): owning Episode identifier.
- `duration_sec` (`float > 0`, required on propose): Shot runtime in seconds.
- `beat_id` (`str | null`, default `null`): linked `Beat.beat_id`.
- `narrative_beat` (`str`, default `""`): prose description of the shot's narrative beat.
- `dependencies` (`list[str]`, default `[]`): upstream record ids whose revisions invalidate this Shot when approved.

### Scene, Camera & Post Binding

- `location_id` (`str | null`, default `null`): project `Location.location_id`. Build the selected Location with `pipeline_build_location` before `pipeline_build_scene`; the Shot scene opens that Location's verified structure `.blend`.
- `camera_id` (`str | null`, default `null`): descriptive camera identifier.
- `camera_profile` (`str`, required, non-empty, no default): `CameraProfile.camera_id` used for scene rendering and degradation (choose a project `CameraProfile` such as `consumer-2002`, `dvr-2005`, or `low-light-bw`, or create one with `pipeline_create_camera_profile`).
- `camera_profile_version` (`int >= 1 | null`, default `null`): pinned `CameraProfile` version from framing approval.
- `post_profile` (`str | null`, default `null`): optional `PostProfile.name` override (inherits `Project.output_profile` when `null`).
- `camera_motion` (`"locked" | "handheld" | null`, default `null`): per-shot camera motion (`"locked"` disables drift, `"handheld"` enables it on `non_cctv` profiles and is invalid for fixed-mount `cctv` profiles; `null` follows the `CameraProfile`'s default motion).
- `focus_distance_m` (`float > 0 | null`, default `null`): per-shot focus distance in metres when the CameraProfile's `depth_of_field` aperture f-stop is set. Null inherits the profile's focus distance, which itself defaults to the camera-to-target distance. This can change focus for an insert without changing the lens or camera aim.
- `framing` (`str`, default `""`): framing and composition notes.

### Routing, Assets & Audio

- `production_method` (`"blender" | "image_composite" | "blender_with_insert" | "image_to_video" | "sourced_media" | null`, default `null`): primary production method.
- `fallback_method` (`"blender" | "image_composite" | "blender_with_insert" | "image_to_video" | "sourced_media" | null`, default `null`): fallback production method.
- `routing_rationale` (`str`, default `""`): explanation for routing choice.
- `asset_ids` (`list[str]`, default `[]`): registered project `Asset` ids referenced by the Shot.
- `audio_refs` (`list[str]`, default `[]`): project-relative audio asset file paths attached to the Shot (must stay inside the project root).
- `figure_params` (`dict[str, float | str | bool]`, default `{}`): scalar figure parameters.

### Timing, Seeds & Degradation

- `event_sec` (`float >= 0 | null`, default `null`): anomaly event offset within the Shot in seconds; must satisfy `event_sec <= duration_sec`, and is required whenever `anomaly` is non-null.
- `anomaly` (`AnomalySpec | null`, default `null`): typed anomaly specification (see below).
- `degrade_seed` (`int >= 0`, default `0`): deterministic seed for post-processing noise and degradation.
- `motion_seed` (`int >= 0`, default `0`): deterministic seed for procedural camera motion.
- `motion_model_semver` (`str`, default `"0.1.0"`): `MAJOR.MINOR.PATCH` version string for the camera motion model.
- `artifact_schedule` (`list[ArtifactScheduleEntry]`, default `[]`): list of `{type, start_frame: int >= 0, count: int >= 1}` entries (`type` such as `"drop"`, `"freeze"`, `"timestamp_jump"`).
- `degradation_level` (`int >= 0`, default `0`): integer degradation level.

### Framing & Review/Authoring Metadata

- `framing_status` (`"none" | "pending" | "approved"`, default `"none"`): framing approval gate state (when `"pending"`, production render is blocked until approved).
- `framing_panel_ref` (`str | null`, default `null`): project-relative path to a framing panel image (must stay inside the project root).
- `creator_authored` (`list[str]` / `set[str]`, default `[]`): field names authored by the creator that automated passes must not overwrite (serialized sorted).
- `approval_notes` (`str`, default `""`): optional notes attached to review/approval.
- Server-managed (`status`, `approval_review_id`, `version`, `supersedes`, `schema_version`): cannot be set in `changes`.

## Location `AssetPlacement` semantics

`Location.placements` dress a Location with registered model Assets. Each `position` is a
Location-space point in metres (`X`, `Y`, `Z`, with `+Z` up) for the placement's anchor.
The default `anchor="bbox_center"` preserves existing projects: it puts the center of the
imported model's native bounding box at `position`. Use `anchor="base_center"` for furniture
and standing props to put the center of the bottom face at `position`, or `anchor="origin"`
to put the GLB origin there.

For new requests, use `rotation_degrees: [x, y, z]` in degrees with Euler order `XYZ`.
The older `rotation` field remains radians in the same `XYZ` order for stored projects and
backward compatibility. The model front is `model_geometry.front_axis` when known. A GLB
without front metadata has no assumed semantic front; Blender's glTF convention maps glTF
`+Z` to Location `-Y`, which is only a forward-axis convention. Generated props also carry
`front_yaw_deg` chosen from their turntable; that facing correction rotates around `+Z` before
the placement transform.

`dimensions` is a target `[width, depth, height]` envelope in metres after front correction.
Acquired `model_geometry.dimensions_m` are measured in native GLB axes. If a 90° or 270°
`front_yaw_deg` correction swaps X and Y, swap the first two dimensions to preserve native
scale with `fit_mode="exact"`. Otherwise use the acquired dimensions directly. `exact`
scales each corrected axis independently and may distort the model; `contain` uses one
uniform scale and may leave gaps. `build_scene` returns final world
bounds, the signed gap to the nearest surface below in cm, and intersection measurements
for each placement; these measurements are warnings to guide review.

## `AnomalySpec` Variants (`discriminator="kind"`)

Every `AnomalySpec` forbids extra keys and non-finite floats, and accepts:

- `timing` (`{duration_sec: float > 0}`, default `{duration_sec: 1.0}`): duration after `Shot.event_sec`.
- `subtlety` (`int`, `1-5`, default `3`): anomaly subtlety level.

Figure variants (`static_silhouette`, `linear_walk_path`, `appear_disappear`, `partial_occlusion`) also require:
`height_m: float > 0`, `width_m: float > 0`, `depth_m: float > 0`, `minimum_distance_m: float > 0`, `maximum_on_frame_height_px: int > 0`, and optional `figure_asset_id: str | null` (default `null`, non-blank if provided).

- `static_silhouette`: figure fields + `position: [x, y, z]`.
- `linear_walk_path`: figure fields + `path: [[x, y, z], ...]` (`min_length=2`, no repeated consecutive points).
- `appear_disappear`: figure fields + `position: [x, y, z]`.
- `partial_occlusion`: figure fields + `position: [x, y, z]`, `occluder: str` (non-blank).
- `light_flicker`: `light_name: str` (non-blank), `flicker_fraction: float` (`0 < x <= 1`), `frequency_hz: float > 0`.
- `door_or_object_movement`: `target_object: str` (non-blank), `path: [[x, y, z], ...]` (`min_length=2`, no repeated consecutive points).
- `object_appearing_disappearing`: `target_object: str` (non-blank).
