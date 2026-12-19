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

A Location can describe any indoor or outdoor place. The script creates **only the
structure of the place**: walls, floors, ceilings, stairs, ground, terrain, simple fixed
architectural shapes, materials, and practical lights. Use metres, Z up, and put the floor
or ground datum at Z=0. Add a source comment that names the landmark at the origin. Every
Location script must light its scene with practical lights, world lighting, or both; the
preview render does not add automatic lighting.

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

**Do not build props, furniture, or organic objects in `build_script`.** Download a
fitting model (`search_assets` / `acquire_asset`) or generate one
(`generate_prop_reference` → `generate_prop_mesh` → `render_prop_turntable` →
`register_prop`, plus optional `generate_surface_maps`) and place it through
`AssetPlacement`. See `shotwright://references/scene-realism` for the full prop workflow,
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

The build report records success or failure, Blender exit code, bounded stdout/stderr
tails, traceback, object names and types, world-space bounds, materials, triangle counts,
lights, overall bounds, and preview images. Without custom views it renders a top-down
plan and eye-height perspectives derived from the structure bounds. Previews are small
EEVEE renders made during the sandboxed run.
The report warns when a preview's mean Rec. 709 luma is 16 or lower on the 0-255 scale.
This near-black threshold means the scene probably has no light or world; add practical
lights or world lighting and rebuild the Location.

Shotwright records hashes for the script, declared assets, structure `.blend`, report,
and previews. Repeating a build with identical inputs is deterministic where Blender
allows; Blender versions, GPU drivers, render paths, and script calls that use unseeded
randomness can change output bytes or pixels.
