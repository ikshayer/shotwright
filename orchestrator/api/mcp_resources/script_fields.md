# Script fields, Location blueprints, and validation

Reference for `pipeline_draft_script` (`script`), `pipeline_revise_script` (`changes` and
`expected_version`), and `pipeline_derive_script_scene_plan`. A Script owns its embedded
Location blueprints. A scene may instead explicitly reuse an existing Location by ID.
Read `shotwright://references/location-scripts` for the Blender build-script rules.
Use `pipeline_get_episode` to read its Script and Shot heads, or `pipeline_get_script` for
the full current Script. The returned `expected_version` is the mutation token to pass to
`pipeline_revise_script`; it is distinct from Script `version`. Draft, revise, and derive
results return `expected_version` tokens too. For derivation, pass the Script token as
`expected_version`, the Episode token from `get_episode` as `expected_episode_version`,
and each Shot and Location token in `expected_shot_versions` and
`expected_location_versions`; these are store mutation tokens, not content versions.

## Creation and revision

- `pipeline_draft_script` stores a version 1 Script in an existing Episode. Required
  fields are `script_id`, matching `episode_id`, and `logline`. `beats`, `beat_to_shot`,
  and `scenes` default to empty collections. The service enforces
  `version=1`, `supersedes=null`, and `approval_review_id=null` (`schema_version` defaults
  to `2`).
- `pipeline_revise_script` merges `changes` onto the head after comparing
  `expected_version`. Server-managed keys refused in `changes`: `script_id`,
  `episode_id`, `version`, `supersedes`, `schema_version`, `approval_review_id`. Lists
  replace in full; nonempty model objects merge recursively. The service increments the
  version, links `supersedes`, clears approval, and reports invalidated Shots.
- Changes to `beats`, `beat_to_shot`, or `scenes` can stale approved Shots and revoke cut
  approval. A `logline`-only change does not invalidate Shots.

## Top-level `Script` fields

- `script_id` (`str`, required on draft, refused in `changes`): identifier of this Script within the Episode.
- `episode_id` (`str`, required on draft and must match the path, refused in `changes`): owning Episode ID.
- `logline` (`str`, required on draft): concise premise; changing it alone invalidates no Shots.
- `beats` (`list[Beat]`, default `[]`): ordered narrative beats with unique `beat_id` values.
- `beat_to_shot` (`dict[str, str]`, default `{}`): mapping from each `beat_id` to one unique Shot ID.
- `scenes` (`list[Location | LocationReuseReference]`, default `[]`): Location blueprints or explicit reuse references with unique IDs across the list.

## `Beat` and `BeatSceneDirection` fields

Each item in `beats` is a `Beat` (`extra="forbid"`):
- `beat_id` (`str`, required): unique beat ID within the Script.
- `target_sec` (`float > 0`, required): target beat duration in seconds.
- `subtlety` (`int` `1–5`, required): subtlety level from 1 through 5.
- `anomaly` (`str | null`, default `null`): prose anomaly note on the beat.
- `narration_text` (`str | null`, default `null`): optional narration/voiceover text.
- `caption_text` (`str | null`, default `null`): optional caption text.
- `scene_direction` (`BeatSceneDirection | null`, default `null`): required on every beat to derive a Shot; fields:
  - `location_id` (`str`, required, `[A-Za-z0-9_-]{1,64}`): ID of a blueprint or reused Location in `Script.scenes`.
  - `camera_profile` (`str`, required, non-empty, no default): registered `CameraProfile.camera_id` (such as `consumer-2002`, `dvr-2005`, `low-light-bw`, or one created with `pipeline_create_camera_profile`).
  - `framing` (`str`, default `""`): framing note copied to the derived Shot.
  - `event_sec` (`float >= 0 | null`, default `null`): event offset in seconds; must satisfy `event_sec <= target_sec` and is required whenever `anomaly` is non-null.
  - `anomaly` (`AnomalySpec | null`, default `null`): typed anomaly specification (see `shotwright://references/shot-fields`).

## `Script.scenes`: blueprints and explicit reuse

Each entry in `scenes` has a unique Location ID across `scenes` and is one of:

1. **Location blueprint** (a version-1 `Location`): must be unowned and unapproved
   (`version=1`, `supersedes=null`, `approval_review_id=null`, `owner_script_id=null`,
   `owner_episode_id=null`). Derivation assigns ownership (`owner_script_id`,
   `owner_episode_id`) to this Script and creates or revises only Locations already owned
   by this Script. If an ID is standalone or belongs to a different Script or Episode,
   choose a new ID or use the reuse form.
2. **Explicit reuse reference**: `{"reuse_location_id": "<existing-location-id>"}`
   (`[A-Za-z0-9_-]{1,64}`). Derivation reads this Location without revising it; reuse IDs
   do not appear in `expected_location_versions`.

Location blueprint fields:
- `location_id` (`str`, required, `[A-Za-z0-9_-]{1,64}`): unique Location ID.
- `build_script` (`str`, required): nonblank UTF-8 Blender Python source, at most 256 KiB. Builds the place's structure only (not props or shots).
- `structure_asset_ids` (`list[str]`, default `[]`): unique safe asset IDs (`[A-Za-z0-9_-]{1,64}`) the build script may read via `asset_path(asset_id)`.
- `placements` (`list[AssetPlacement]`, default `[]`): prop assets placed in the scene; each entry (`extra="forbid"`) has:
  - `asset_id` (`str`, required, non-blank): registered model Asset ID.
  - `position` (`tuple[float, float, float]`, required): Location-space `[x, y, z]` metres (`+Z` up) for the selected `anchor`. The historic/default `bbox_center` anchor keeps old projects' meaning; `base_center` places the bottom-face center for furniture and standing props; `origin` places the model's GLB origin.
  - `dimensions` (`tuple[float, float, float]`, required, each `> 0`): target `[w, d, h]` in metres.
  - `anchor` (`"bbox_center" | "base_center" | "origin"`, default `"bbox_center"`): `bbox_center` preserves legacy behavior; choose `base_center` for a furniture footprint or `origin` for the model origin.
  - `rotation_degrees` (`tuple[float, float, float] | null`, default `null`): Euler XYZ rotation in degrees. Prefer this field for new requests; if omitted, legacy `rotation` is used.
  - `rotation` (`tuple[float, float, float]`, default `[0.0, 0.0, 0.0]`): legacy Euler XYZ rotation in radians, retained for stored projects.
  - `fit_mode` (`"exact" | "contain"`, default `"exact"`): `exact` scales each corrected Location axis independently to fill the target envelope and can distort proportions; `contain` scales uniformly and may leave gaps. Acquired `model_geometry.dimensions_m` are in native GLB axes. If a registered 90° or 270° `front_yaw_deg` correction swaps X and Y, swap the first two target dimensions when using `exact` to preserve native size. `model_geometry.up_axis` gives the Location up axis (`+Z`); `front_axis` gives semantic front when known. Otherwise, glTF `+Z` maps to Location `-Y` by the import convention, but this does not identify semantic front; inspect the provider preview/source. Generated props use selected `front_yaw_deg` around `+Z`. `render_prop_turntable` is for generated TRELLIS runs.
  - `surface_detail` (`SurfaceDetail | null`, default `null`): optional `{material_asset_id: str, normal_strength: float 0..1 = 0.35}` MatFuse map overlay.
  - `weathering` (`Weathering | null`, default `null`): per-placement material aging that leaves the registered model unchanged. Optional `dust`, `grime`, `wear`, `rust`, and `stains` values are each `0..1`; optional `tint` is an RGB multiply, `saturation` is a saturation multiplier (`1.0` preserves the source), and `seed` is an integer for repeatable procedural patterns. Every colour layer works from the model's own colour: dust collects on upward-facing surfaces as a faint grey film (it drifts the colour toward a mid grey, so it never brightens beyond that); grime and stains darken it; wear desaturates it toward its luminance at edges; rust affects metallic areas and keeps its own hue. See `shotwright://references/scene-realism` for starting presets.
  - `shading_overrides` (`{metallic?, roughness?} | null`, default `null`): constant `0..1` values forced onto this placement's model materials, replacing any texture-driven value for that channel. An object whose values are all `null` is treated as no overrides. Use `{"metallic": 0}` for a painted body that TRELLIS marked as bare metal (it otherwise renders silver). The model file is unchanged.
  - `material_overrides` (`dict[str, PBRTextureSet]`, default `{}`): map from non-blank structure material names (checked against a verified build with the current script and bound structure assets) to a `PBRTextureSet`:
  - `maps` (`dict["base_color" | "normal_gl" | "roughness" | "metallic" | "arm", str]`, required): map role to safe asset ID (`base_color` required).
  - `uv_scale` (`tuple[float, float]`, default `[1.0, 1.0]`, both `> 0`).
  - `normal_strength` (`float >= 0`, default `1.0`).
  - `ao_strength` (`float` `0..1`, default `0.0`).
- `environment` (`EnvironmentBinding | null`, default `null`): optional HDRI binding `{asset_id: str, strength: float >= 0 = 1.0, rotation_rad: float = 0.0}`.
- `camera_rigs` (`list[str]`, default `[]`): optional rig labels.

Run `pipeline_build_location` for each current blueprint before `pipeline_build_scene`.
Derivation validates ownership, IDs, timing, and registered assets; Blender validates
material names, structure clearance, visibility, and mesh intersections after the build.
