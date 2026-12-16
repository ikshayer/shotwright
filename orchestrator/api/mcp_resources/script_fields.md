# Script fields, Location blueprints, and validation

Reference for `pipeline_draft_script` (`script`), `pipeline_revise_script` (`changes` and
`expected_version`), and `pipeline_derive_script_scene_plan`. A Script owns its embedded
Location blueprints. A scene may instead explicitly reuse an existing Location by ID.
Read `shotwright://references/location-scripts` for the Blender build-script rules.

## Creation and revision

- `pipeline_draft_script` stores a version 1 Script in an existing Episode. Required
  fields are `script_id`, matching `episode_id`, and `logline`. `beats`, `beat_to_shot`,
  and `scenes` default to empty collections. The service enforces
  `version=1`, `supersedes=null`, and `approval_review_id=null`.
- `pipeline_revise_script` merges `changes` onto the head after comparing
  `expected_version`. Server-managed fields cannot be changed. Lists replace in full;
  nonempty model objects merge recursively. The service increments the version, links
  `supersedes`, clears approval, and reports invalidated Shots.
- Changes to beats, `beat_to_shot`, or scenes can stale approved Shots and revoke cut
  approval. A `logline`-only change does not invalidate Shots.

## Top-level Script fields

- `script_id`: identifier of this Script within the Episode.
- `episode_id`: owning Episode and must match the route.
- `logline`: concise premise; changing it alone invalidates no Shots.
- `beats`: ordered narrative beats with unique `beat_id` values.
- `beat_to_shot`: mapping from each `beat_id` to one unique Shot ID.
- `scenes`: list of either Location blueprints or explicit reuse references, described
  below.

## Scene directions

Each beat can contain `scene_direction` with:

- `location_id`: ID of a blueprint or explicitly reused Location in `Script.scenes`.
- `camera_profile`: registered CameraProfile ID (required; no default). Choose a project `CameraProfile` such as `consumer-2002`, `dvr-2005`, or `low-light-bw`, or create one with `pipeline_create_camera_profile`.
- `framing`: framing note copied to the derived Shot.
- `event_sec`: optional event offset; it must fit within `target_sec` and is required
  when the direction contains an anomaly.
- `anomaly`: optional typed anomaly specification. See
  `shotwright://references/shot-fields` for its variants and constraints.

Every beat needs a direction to derive a Shot. Its `target_sec` must be positive and its
`subtlety` is 1 through 5.

## `Script.scenes`: blueprints and explicit reuse

Each scene entry is one of these forms:

1. A Location blueprint object with a unique `location_id`. It must be an unapproved
   version 1 record (`version=1`, `supersedes=null`, `approval_review_id=null`). Supply
   `build_script` and optional `structure_asset_ids`, `placements`, `material_overrides`,
   and `environment`. Derivation assigns ownership to this Script and creates or revises
   only Locations already owned by this Script. If its ID is standalone or belongs to a
   different Script or Episode, choose a new ID or use the explicit reuse form. Shotwright
   stores both owner_script_id and owner_episode_id on each derived Location.
2. An explicit reuse reference: `{"reuse_location_id": "existing-location-id"}`.
   Derivation reads this Location without revising it. Reuse IDs do not appear in
   `expected_location_versions`.

Location blueprint fields:

- `build_script`: UTF-8 Blender Python source, nonblank and at most 256 KiB. It builds
  the place's structure; it does not build the shot or its props.
- `structure_asset_ids`: registered textures, HDRIs, or models the script is allowed to
  read. These assets become Location dependencies.
- `placements`: separately sourced or generated prop assets with a `position`, positive
  `dimensions`, optional Euler `rotation`, `fit_mode` (`exact` or `contain`), and
  optional `surface_detail` map binding.
- `material_overrides`: map from material names created by the structure script to a
  `PBRTextureSet`. Material names are checked against the latest successful build for
  this Location version.
- `environment`: optional registered HDRI binding with `asset_id`, nonnegative
  `strength`, and `rotation_rad`.

Run `pipeline_build_location` for each current blueprint before `pipeline_build_scene`.
Derivation validates ownership, IDs, timing, and registered assets; Blender must validate
material names, structure clearance, visibility, and mesh intersections after the build.
