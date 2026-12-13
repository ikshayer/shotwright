# Script Fields, Embedded Scenes, Validation, and Merge Rules

Reference for `pipeline_draft_script` (`script`) and `pipeline_revise_script` (`changes` +
`expected_version`). Once drafted and revised, use `pipeline_derive_script_scene_plan` to
materialize `Location` and `Shot` records from the `Script`.

## Creation vs Revision

- `pipeline_draft_script`: persists an agent-authored `Script` as version 1 inside an existing `Episode` (`404` if the Episode is missing).
  - Required fields in `script`: `script_id`, `episode_id` (must match the path `episode_id`; `400` on mismatch), `logline`.
  - Optional fields in `script`: `beats` (default `[]`), `beat_to_shot` (default `{}`), `scenes` (default `[]`).
  - Server-enforced on creation: `version` must be `1`, `supersedes` must be `null`, `approval_review_id` must be `null` (`schema_version` defaults to `2`). An existing `script_id` returns `409`; use `pipeline_revise_script` afterwards.
- `pipeline_revise_script`: revises the named head `Script` (`script_id`) by merging non-empty `changes` after CAS on `expected_version` (`409` on conflict, `404` if the Episode or Script is missing).
  - Server-managed keys refused in `changes`: `script_id`, `episode_id`, `version`, `supersedes`, `schema_version`, `approval_review_id`.
  - Fixed fields set automatically by the service: `version` increments by 1, `supersedes` is set to the prior version, and `approval_review_id` is cleared to `null`.
  - Returns `{"script": <Script>, "invalidated": [<shot_id>, ...]}`.

## Patch Merge Rules (`pipeline_revise_script`)

- Non-empty objects merge recursively into model-typed fields (and matching-discriminator union fields); `{}`, mappings, lists, scalars, `null`, and union objects switching discriminator replace whole.
- `beat_to_shot` is a mapping (`dict[str, str]`): sending `beat_to_shot` replaces the entire mapping (so you can add, update, or remove entries in one revision, or clear it with `{"beat_to_shot": {}}`).
- Lists (`beats`, `scenes`), scalars (`logline`), and `null` replace the base value whole.

## Top-Level Script Fields

- `script_id` (`str`, required on draft, refused in `changes`): identifier of the Script within the Episode.
- `episode_id` (`str`, required on draft and must match the URL path, refused in `changes`): owning Episode identifier.
- `logline` (`str`, required on draft, settable in `changes`): concise premise/logline. Pure narrative metadata — changing `logline` alone invalidates no Shots and revokes no cut approvals.
- `beats` (`list[Beat]`, default `[]`): ordered list of narrative beats. Each `beat_id` must be unique within the `Script`.
- `beat_to_shot` (`dict[str, str]`, default `{}`): mapping from `beat_id` to `shot_id`. Required by `pipeline_derive_script_scene_plan`, where every beat must map 1-to-1 to a unique `shot_id`.
- `scenes` (`list[Location]`, default `[]`): embedded `Location` blueprints consumed by `pipeline_derive_script_scene_plan` to create or revise project `Location` records.

## `Beat` and `BeatSceneDirection` Fields

Each element in `Script.beats` has:

- `beat_id` (`str`, required): unique identifier within the `Script`.
- `target_sec` (`float > 0`, required): planned beat duration in seconds.
- `subtlety` (`int`, `1-5`, required): horror subtlety rating.
- `anomaly` (`str | null`, default `null`): optional prose note describing the beat's anomaly.
- `narration_text` (`str | null`, default `null`): optional narration/voiceover text.
- `caption_text` (`str | null`, default `null`): optional caption or title text.
- `scene_direction` (`BeatSceneDirection | null`, default `null`): structured production direction required on every beat by `pipeline_derive_script_scene_plan`:
  - `location_id` (`str`, required, pattern `^[A-Za-z0-9_-]{1,64}$`): must match a `Location.location_id` in `Script.scenes` when deriving.
  - `camera_profile` (`str`, default `"dvr-2005"`): registered `CameraProfile.camera_id` for the derived Shot.
  - `framing` (`str`, default `""`): framing note copied onto the derived Shot.
  - `event_sec` (`float >= 0 | null`, default `null`): event offset within the beat; must not exceed `Beat.target_sec`, and is required when `scene_direction.anomaly` is non-null.
  - `anomaly` (`AnomalySpec | null`, default `null`): typed anomaly specification (see `shotwright://references/shot-fields` for `AnomalySpec` variants and constraints).

## Embedded `Location` Blueprints (`Script.scenes`)

Each element in `Script.scenes` is an embedded `Location` record (`extra="forbid"`):

- `location_id` (`str`, required): unique across `Script.scenes`.
- Blueprint version/approval rule: every entry in `Script.scenes` must be an unapproved version-1 record (`version == 1`, `supersedes is None`, `approval_review_id is None`).
- Room & lighting fields: `base_shell` (`"american_living_room"`, default `"american_living_room"`), `scene_look` (`"bright" | "low_key"`, default `"bright"`), `environment` (`EnvironmentBinding | null`, `{asset_id, strength >= 0, rotation_rad}`, default `null`).
- Geometry, materials & provenance:
  - `placements` (`list[AssetPlacement]`, default `[]`): `{asset_id, position: [x, y, z], dimensions: [w, d, h] > 0, rotation: [rx, ry, rz], fit_mode: "exact" | "contain", surface_detail?: {material_asset_id, normal_strength: 0-1}}`.
  - `material_overrides` (`dict[str, PBRTextureSet]`, default `{}`): nonblank room material name to `{maps: {base_color, normal_gl?, roughness?, metallic?, arm?}, uv_scale: [u, v] > 0, normal_strength >= 0, ao_strength: 0-1}`.
  - `asset_ids` (`list[str]`, default `[]`): unique nonempty ids reserved for non-geometry resources (textures/HDRIs). Must not overlap `placements[].asset_id`, `material_overrides` map ids, or `environment.asset_id`.
  - `blend_path` (`str | null`, default `null`), `geometry_provenance` (`str`, default `""`), `camera_rigs` (`list[str]`, default `[]`).

## Invalidation, Cut Approval Revocation, and Overlay Preflight

- Approved Shots whose `beat_id`, `dependencies`, `shot_id`, or `location_id` are affected by added, removed, or modified `beats`, changed `beat_to_shot` entries, or changed `scenes` (ignoring `version`, `supersedes`, `schema_version`, `approval_review_id`) transition to `stale`.
- Episodes with affected Shots lose any active cut approval (`approved_cut_version`, `approved_cut_output_id`, and `approval_review_id` are cleared). Non-approved affected Shots are fenced in the cascade journal so stale reviews cannot be reused.
- Editing `logline` alone invalidates no Shots and revokes no cut approvals.
- Both `pipeline_draft_script` and `pipeline_revise_script` run the cut-wide `on_playback` overlay preflight against the first shot's cut resolution (`422` if a playback clock overlay would not fit).
