# Location build scripts

Use `pipeline_build_location` to run a Location's `build_script` in the Windows
AppContainer sandbox (single-attempt, runs until complete or cancelled). Monitor elapsed
time, progress, and phase; you decide whether to keep waiting or stop it.
Send the Location's current `expected_version`; optional
`preview_views` contains zero to six `{position, target, lens_mm}` camera requests. Wait
for completion with `pipeline_wait_for_job` (up to 300 s per call; re-call while progressing
or check `pipeline_report_jobs` for `elapsed_sec` and `current_phase`, or cancel via
`pipeline_cancel_job`), then call `pipeline_get_location_build_report`
with the job's `run_id` to read the verified report and preview images. Build the Location
before its Shot scene. The accepted request stays bound to that Location version if you
revise the Location while the build is queued or running; the report says whether it was
still current at completion. A later `build_scene` can reuse the verified structure when
its `build_script` and bound `structure_asset_ids` still match the build receipt.

Embedded Location blueprints belong to their Script. To use a Location owned by another
Script or a standalone Location, add an explicit reuse reference; Script derivation never
revises a reused Location.

## Inspecting and revising a Location

Call `pipeline_get_location` before editing. Its response includes the current version,
all placements, `structure_asset_ids`, material and environment bindings, and the build script
path and full SHA-256. Its `expected_version` is the mutation token for
`pipeline_revise_location`, and may differ from the content `version`. The script contains
the structure and practical-light definitions; pass `include_script=true` to return its
source text. `pipeline_get_episode` shows the Episode's Scripts and Shots in story order;
`pipeline_get_shot` returns one Shot with its CameraProfile and Location head ids and
versions and mutation tokens. Use the Location token in `expected_location_versions` when
calling `derive_script_scene_plan`. A conflict's top-level `expected_version` is the token
to pass on the next revision.

For a small prop edit, call `revise_location` with `expected_version` and
`placement_edits: [{index, set: {...}}]`. Indices refer to the current head placements
list. A `set` object merges into that placement, so changing only `asset_id` retains its
existing dimensions and other omitted fields. A new placement can be appended with
`placement_additions`; omitted dimensions use the registered model's nominal or measured
dimensions when available. Remove entries with `placement_removals: [index, ...]`. Edits
and removals use indices from the same original list; additions are appended afterward.

`changes.placements` and `location.placements` replace the full list. Other non-empty
model objects recursively merge; lists, mappings, scalars, and null replace their values.
Placement operations may accompany `changes` for other Location fields, but not a full
`placements` replacement, `location`, or `script_patch`. A small revise reply reports
`location_id`, `version`, `expected_version`, `changed_fields`, `build_script_fingerprint`,
`placement_count`, and only `changed_placements: [{index, placement}]`; call
`get_location` for all placements.

To reuse a build script, set `script_source_location_id`; optionally set
`script_source_version` to a historical content version (omitted uses the current version).
The source must be another Location in this project. At submission, its `build_script`,
`structure_asset_ids`, and `material_overrides` are copied. Any missing bound asset is named
in the error. On `revise_location`, target-only `structure_asset_ids` are kept after the
source's list without duplicates unless `structure_asset_ids` is supplied explicitly
(`create_location` is unchanged). On `create_location`, omit `location.build_script`;
`script_patch` can be sent with the source on create or revise, and each exact replacement
applies to the copied script. Fields supplied in `location` or `changes` override copied
fields; placement operations apply to the current head placements. The reply's
`script_source` names the source `location_id` and content `version`, plus
`kept_structure_asset_ids` and `dropped_material_overrides` when non-empty; later source
edits do not alter this copy.
Every successful revision creates the next Location version and invalidates its dependent
Shots, so call `build_scene` again to include the current placements and other bindings.

## What the script builds

A Location can describe any indoor or outdoor place. Use its script to shape the place:
walls, floors, ceilings, stairs, ground, terrain, fixed architectural shapes, materials,
and practical lights. For photograph-like props, furniture, and organic objects, sourced or
generated models usually read better than hand-built geometry; see `scene-realism` for that
workflow. Use metres, Z up, and put the floor or ground datum at Z=0. Add a source comment
that names the landmark at the origin. Location previews show the script-built Location,
materials, and lights. They do not include `Location.placements`; call `build_scene` to add
placed props, then
`render_preview` for framing or `render_master` to see the dressed, lit scene.

## Preview renderer and lighting

The Location inspector renders with Blender `BLENDER_EEVEE`, 640×360 PNG at 100%, and
the saved scene's view transform (AgX for a new scene unless the script explicitly chooses
another transform). It does not override `taa_render_samples` or exposure: both come from
the saved scene. If the script leaves samples untouched, Blender uses its default. The
inspector adds no automatic fill light.

## Window glass and exterior views

Use one material recipe for both Cycles and EEVEE. Start a Principled BSDF window pane at
Transmission Weight `1.0`, IOR `1.45-1.52` (about `1.48`), and roughness `0.0-0.1`. In
Blender 5.2 the input names are `Transmission Weight`, `IOR`, and `Roughness`. Keep the
pane visible to camera rays. For Blender 5.2 EEVEE, enable Raytraced Transmission with
`pane_material.use_raytrace_refraction = True` and turn on scene ray tracing with
`scene.eevee.use_raytracing = True`; these settings let the transmissive pane show the
backdrop plane beyond the window. Set `pane_object.visible_shadow = False` if the pane is
blocking the window's shadow rays into the room. Do not use alpha-blend material settings
as a substitute for transmission; that can look acceptable in one engine and fail in the
other.

For a thin dirt film, mix the glass shader with a second Principled shader that has
Transmission Weight `0`, a neutral dusty colour, and roughness around `0.5-0.7`. Drive the
Mix Shader factor with a sparse Noise Texture/ColorRamp mask and keep the film coverage
subtle (start around `0.02-0.08`). This creates lightly rough, diffuse dirt patches while
leaving the main pane transmissive.

For an image exterior, place a plane outside the window and connect its image texture to an
Emission shader. For a broad environment view and reflections, connect an Environment
Texture to the World Background. Both approaches work in Cycles and EEVEE and do not depend
on EEVEE-only alpha or backdrop settings. Keep a real exterior light or environment for
illumination; an emissive image plane is primarily a visible view.

For interiors, add practical lights when no light reaches the room from outside. Begin
with AgX, exposure 0 EV, and gamma 1.0. For a small room, try a Sun at 15-30 W/m^2 in a
clear afternoon, 5-15 W/m^2 in low winter sun, and 1-5 W/m^2 for overcast daylight. Use a
broad low-strength world or HDRI for cloudy fill instead of a hard sun. At night, represent moonlight with 1-2 W/m^2 for a dim visible image at 0 EV. This is a film-lighting approximation, roughly
1000x literal moon irradiance near 0.001 W/m^2, which will look almost black at 0 EV.

World `Strength` is a unitless multiplier, not a physical light measurement. Start a
neutral sky/HDRI around 0.1-0.3 and adjust for the image's brightness. In EEVEE, world
illumination reaches the room indirectly through Light Probes; place and update a probe.
For a window opening about 2.4 x 1.1 m, a rectangular area light near 20 W can light a
grey room about 2 m away. In Cycles, place a rectangular area light marked as a **Portal**
just over each window or door opening, spanning the opening and facing into the room. A
portal guides environment-light sampling through that opening and can reduce noise; it is
not a light source and does not replace the world or exterior illumination. Portals are a
Cycles tool; EEVEE uses its ray tracing and light probes instead. EEVEE interiors need ray
tracing and denoising for clean indirect light.

For a point practical about 2.2 m from the lit surface, start near 10 W for a 40 W
incandescent equivalent, 25 W for 60 W, or 50 W for 100 W. These are Blender radiometric
scene-scale values, not the bulbs' electrical wattage. Use warm colour around 2700-3000 K.
A tiny Blender 5.2 CPU Cycles probe with an 18% grey card, AgX, 0 EV, and a black world
measured a 0.41-0.45 sRGB card from a 15-20 W/m^2 sun, about 0.92 sRGB from a 1000 W/m^2
sun, and 0.46 sRGB from a 20 W window area light at the dimensions and distance above. A
white world at strength 0.2 measured about 0.38 sRGB. EEVEE uses the same scene-scale
starting values, but its indirect-light approximation and probes affect the final result.
Start scene exposure at 0 EV; +1 EV doubles the image exposure and -1 EV halves it. Tune
the saved scene exposure after checking the preview, not the strength of every lamp at
once.

Face orientation matters for camera and figure placement checks. On a ray from a point
to its first surface hit, a **front face** has a normal pointing back toward the ray
origin (`normal · ray_direction < 0`); a **back face** has a normal pointing away from
the origin (`normal · ray_direction > 0`). Use outward normals for solid objects. For an
inward-facing room shell, point the normals toward the traversable room interior so a
camera in the room sees front faces. Shotwright tests each connected mesh component with
16 deterministic, well-spread Fibonacci-sphere rays. It counts a point as inside solid
material only when at least 9 rays first hit a back face. Misses and front faces count
against that vote, so an open surface such as a ground plane is ignored when it does not
produce a strict majority. Reversing normals can therefore change whether a camera or
figure is treated as embedded in solid material.

**Strong realism advice:** Download a fitting model (`search_assets` / `acquire_asset`) or generate one
(`generate_prop_reference` → `generate_prop_mesh` → `render_prop_turntable` →
`register_prop`, plus optional `generate_surface_maps`) and place it through
`AssetPlacement`. Hand-built prop geometry often reads as CGI; scripted architectural
connectors and trim can still be useful. See `shotwright://references/scene-realism` for the full prop workflow,
expected job times (jobs run until done or cancelled — inspect `elapsed_sec`, `progress`, and `current_phase` via `wait_for_job` or `report_jobs`), and scene
dressing rules. The script also does not create cameras, figures, anomalies, or shot
animation; Shotwright adds placements, material overrides, the environment, shot-specific
figure/anomaly elements, and the shot camera after opening the structure. Name each
material intended for `material_overrides`; those names are checked against a verified
build whose script and bound structure assets match this Location. A placement-only
Location revision reuses the same hash-verified structure; script or bound-asset changes
require `build_location` before `build_scene`.

## Available helper

The sandbox adds a small `shotwright_location` module to Python's import path. `asset_path(asset_id)`
returns a filesystem path for an ID in the Location's `structure_asset_ids` and raises for
undeclared IDs. Use it to load registered texture, HDRI, or model data that the structure
script needs. Those registered assets are the only project assets staged for the script.

For a rug, poster, label, or handwritten page, inspect a generated prop reference with
`get_prop_reference`, then call `create_texture_from_reference` to register its image as
a texture. Supply `physical_size_m: [width, height]` in metres; optionally crop using
`crop_rect: [left, top, right, bottom]` in normalized 0–1 image coordinates from the
top-left. Crop edges are rounded to the nearest pixel and must enclose a non-empty area.
`tiling_intent` can be `single_use` (default), `repeat`, or `seamless` and is
metadata for planning UV mapping. Use the returned `asset_id` in `structure_asset_ids`,
load it with `bpy.data.images.load(asset_path(asset_id))`, size the surface and map its UVs,
and pack the image data. For an existing named structure material, the new texture ID also
works as a `base_color` map in `material_overrides`.

`declare_interior_region(id, xy_min_m, xy_max_m, floor_z_m, ceiling_z_m)` optionally records
one axis-aligned interior region in Location coordinates. The XY bounds are `[x, y]` pairs in
metres; floor and ceiling are Z coordinates in metres. IDs use letters, digits, `_`, or `-`,
must be unique. The helper stores the validated declarations as JSON in the structure scene.
The hash-verified Location build report returns `interior_regions` and
`interior_regions_sha256`; the enclosing `structure_blend_sha256` binds the declarations to
the built structure.

During `build_scene`, each placed model is checked against a declared region containing its
footprint center; if none contains the center, the worker checks the region with the largest
XY overlap. When regions share the same XY footprint, it prefers the region with the greatest
vertical overlap with the placed model, or the nearest floor/ceiling when the model does not
overlap either room vertically. It warns when the model is over 1 cm taller than the declared
floor-to-ceiling clearance, extends more than 1 cm below the floor or above the ceiling, or
its footprint extends more than 1 cm beyond the region. These checks only add placement-report
warnings. A placement fully outside every declared region is treated as unassigned and gets no
room-clearance warning, since the Location may also contain exterior placements.

```python
import bpy
from shotwright_location import asset_path, declare_interior_region

# Optional interior envelope for placement clearance warnings.
declare_interior_region(
    "living-room",
    xy_min_m=(-2.5, -2.0),
    xy_max_m=(2.5, 3.0),
    floor_z_m=0.0,
    ceiling_z_m=2.45,
)

# Origin landmark: the center of the north entrance.
bpy.ops.mesh.primitive_plane_add(size=8.0, location=(0.0, 0.0, 0.0))
ground = bpy.context.object
ground.name = "Ground"
```

Scripts run with Blender background mode, factory startup, and auto-execution disabled,
inside a Windows AppContainer with no network access. The script may use Blender Python
and the declared asset paths. Keep geometry, materials, and light creation self-contained;
pack any asset data the resulting `.blend` needs. The sandbox has no memory limit. On
platforms without Windows AppContainer support, `pipeline_build_location`
fails closed and reports that the sandbox is unavailable.

The trusted inspector and downstream scene worker use the same `.blend` safety policy.
It checks external dependencies, sequencer media, mesh-cache and replay-cache paths,
linked libraries, disk physics caches, compositor and file-writing nodes, shader-script
nodes, and drivers. It traverses material, world, light, and node-group trees, including
their embedded drivers. Registered assets must be packed into the structure before the
author stage saves it; temporary staging paths are not accepted as durable dependencies.

## Report and repeatability

The default `get_location_build_report` response starts with status, warnings, per-view
mean/median luma and near-black pixel fraction, image references, counts, and bounds.
Pass `include_logs=true` to include one combined log. The near-black warning uses median
luma at or below 16/255 or at least 75% of pixels at or below 16/255, so a bright window
cannot hide a mostly dark view. If scene lights were recorded, the warning lists their
names, types, and strengths and says the view is underexposed; adjust their aim, occlusion,
strength, world/probe contribution, or exposure. Without recorded lights, check the
world/probe or add a source. Previews include a top-down plan and eye-height views derived
from structure bounds when no custom views are sent.

Shotwright records hashes for the script, declared assets, structure `.blend`, report,
and previews. Repeating a build with identical inputs is deterministic where Blender
allows; Blender versions, GPU drivers, render paths, and script calls that use unseeded
randomness can change output bytes or pixels.
