# Location contract — script-built places

A Location is any interior or exterior place. Its structure is produced by the Location's
inline Blender Python `build_script` (UTF-8, at most 256 KiB). `structure_asset_ids` names
the registered assets that script may read. Props remain separately sourced or generated
and are positioned through `AssetPlacement`. `material_overrides` targets material names
in a successful structure build with matching script and bound assets; Blender validates
those names when building a shot scene. `environment` retains its registered asset binding.

`build_script`, `structure_asset_ids`, placements, material overrides, and environment
participate in Location versioning and invalidate dependent Shot scenes. The structure
receipt is bound to the script and checksummed `structure_asset_ids`; a change to either
requires `build_location`. Placements, material overrides, and environment are applied
when composing the new Shot scene and do not change the structure bytes. Every declared
structure asset is checksum-verified and is a Location dependency. There is no separate
Location artifact store.

## Script ownership and reuse

A raw Location value in `Script.scenes` is a blueprint owned by that Script in its Episode.
Derivation creates or revises only those blueprints and sets both `owner_script_id` and
`owner_episode_id`. The fields are either both absent (standalone Location) or both
present. A blueprint ID that
already belongs to a standalone Location or another Script is refused with guidance to
use `{"reuse_location_id": "..."}` or choose a new ID. A reuse reference is read-only
during derivation and requires no Location mutation token. Beat directions may target
either a blueprint or an explicit reuse reference. A standalone `create_location` has no
owner.

`revise_location` preserves its project-wide invalidation sweep: dependent Shots in every
Episode become stale when Location content changes. Neither ownership field can be
changed by revision.

## Build receipts and shot composition

`build_location` runs only through the sandboxed Blender adapter and records a
`GenerationRun` tied to `(target_kind="location", target_id, target_version)`. Its
`input_hashes` keys are `script` and `asset:<asset_id>`; `output_paths` and `output_hashes`
receipt `structure.blend`, the report, and previews. A Shot scene requires a completed,
hash-valid receipt whose script and bound-asset hashes match the current Location. A
matching receipt can be reused across Location versions when only placements, material
overrides, environment, or other scene bindings changed. If the script or a bound asset
changed, Shotwright names that build input and asks for `build_location` first. The new
scene always composes the current Location version and its current scene bindings.

When a successful Location structure build supersedes the structure used by a selected
Shot scene, Shotwright first persists a recoverable `LocationStructure` cascade containing
the Location version, build run id, structure path and hash, the selected prior structure
hashes, and the affected `(episode_id, shot_id, version)` rows. It writes this journal
before saving the successful GenerationRun. A crash after the GenerationRun save leaves
the cascade pending; approval is fenced until normal cascade recovery replays gate
revocation and Shot staleness. If a crash happens after the journal but before the run is
saved, recovery conservatively finishes the staleness operation; the absent run receipt
still prevents `build_scene` from accepting the unrecorded structure.

The invalidation scan compares only the latest append-ordered SCENE receipt for each
current Shot content version, matching scene composition's selection rule. Older retained
scene artifacts remain packageable history and cannot re-trigger staleness after a newer
scene receipt supersedes them. The durable fence remains bound to the affected Shot
version, so its old Review cannot approve the Location structure change.

`build_scene` opens that verified structure, applies Location placements, named material
overrides, and environment, then adds Shot content and its camera. It runs structure-aware
geometry checks in Blender and saves a shot-scene `.blend`; renders consume that saved
scene. Structure scripts create structure, materials, and practical lights. They do not
create cameras, figures, anomalies, or soft/organic props. The MCP reference
`shotwright://references/location-scripts` documents units, origin conventions, helper
access, and authoring rules.
If a build or render finds that the bound Location structure changed, the guidance is
`rebuild the scene: the Location structure changed`.

## Stored records

No migration is performed. Loading a legacy Location with removed built-in-scene fields
raises `LocationSchemaError` with the removed field names and directs the user to create a
new Location with `build_script` and `structure_asset_ids`, then relink its Script and
Shots. One invalid Location does not prevent listing or loading unrelated project records.
