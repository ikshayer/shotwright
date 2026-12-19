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
before its Shot scene.

Embedded Location blueprints belong to their Script. To use a Location owned by another
Script or a standalone Location, add an explicit reuse reference; Script derivation never
revises a reused Location.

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
the `Standard` view transform. It does not override `taa_render_samples` or exposure:
both come from the saved scene. If the script leaves samples untouched, Blender uses its
default. The inspector adds no automatic fill light.

For interiors, add practical lights when no light reaches the room from outside. In
EEVEE, world/HDRI illumination reaches surfaces indirectly through a Light Probe; a
bright world by itself may leave an interior dark. For a sky or HDRI visible through a
window, start the World `Strength` at 1.0 (a unitless multiplier, not a physical light
measurement), capture it in a Light Probe for room contribution, and judge the window and
interior together. A sun through a window is a clear directional source: use about 1000
W/m² in clear sun, 500 W/m² when cloudy, or 200 W/m² under overcast sky. Moonlight at
night can start around 0.001 W/m². For Blender lights in
physical units, an 800 lm bulb is about 2.1 W, a 1000 lm bulb 2.9 W, and a 1500 lm PAR38
about 4 W. Use the actual light type and size so nearby surfaces receive believable
falloff.

Transmission glass can block EEVEE shadow rays and make a room go black. For a window
pane, set `pane.visible_shadow = False` while leaving it visible to camera rays. Start
scene exposure at 0 EV; +1 EV doubles the image exposure and -1 EV halves it. Tune the
saved scene exposure after checking the preview, not the strength of every lamp at once.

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
material intended for `material_overrides`; those names are checked against the latest
successful build for the current Location version.

## Available helper

The sandbox adds a small `shotwright_location` module to Python's import path. Its only
helper is `asset_path(asset_id)`, which returns a filesystem path for an ID in the
Location's `structure_asset_ids`. It raises for undeclared IDs. Use it to load registered
texture, HDRI, or model data that the structure script needs. Those registered assets are
the only project assets staged for the script.

```python
import bpy
from shotwright_location import asset_path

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
