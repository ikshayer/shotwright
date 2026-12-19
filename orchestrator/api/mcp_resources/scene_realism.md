# Scene realism — what makes a generated 3D set read as real, not CGI

Reference for agents building or dressing a Blender scene for this pipeline. It distils
lessons from taking an abandoned apartment interior from "obviously CGI" to "looks like
real life" over a series of verified passes. The guidance is ordered by how much each item
contributed.

## 1. Making props: prefer downloads or generation

For a photograph-like set, keep the Location script focused on architecture (walls, floors,
ceilings, stairs, ground, terrain, and fixed architectural shapes) and prefer a sourced or
generated model for props, furniture, and organic objects. Hand-built prop geometry often
reads as CGI, while real models carry small wear and material variation. This is strong
craft advice; the script remains yours to direct. For props, either:

- **Download a fitting model** with `search_assets` → `asset_preview` → `acquire_asset`, or
- **Generate a prop** from a photograph one reviewed step at a time:
  1. **`generate_prop_reference`** (Z-Image RealGen): pass one `subject` (and optional
     `prompt`). Wait with `wait_for_job`, then inspect the image with
     **`get_prop_reference`**. When `prompt` is omitted, the service uses:
     `Documentary product photograph of one real, aged object: {subject}. Plain light-grey studio backdrop, even diffuse light, no hard shadows, whole object in frame.`
  2. **`generate_prop_mesh`** (TRELLIS): accepts only a completed reference created by
     `generate_prop_reference` (uploaded or sourced photos must not be sent to TRELLIS).
     Wait with `wait_for_job`, then call **`render_prop_turntable`** and wait with
     `wait_for_job`, then inspect the four-view sheet (yaw 0/90/180/270, camera fixed on
     `−Y`) with **`get_prop_turntable`** and choose the yaw whose front faces the camera.
  3. **`register_prop`**: pass `turntable_run_id`, `front_yaw_deg`, and real-world
     `nominal_dimensions_m`, then place the registered model Asset via `AssetPlacement`
     with authoritative `dimensions`.
  4. **`generate_surface_maps`** (MatFuse, optional): generates diffuse, normal,
     roughness, and specular maps as a material Asset; set `surface_detail` on a model
     placement to overlay normal and roughness while keeping the GLB's own colour and
     metallic maps.

For Poly Haven, textures expose provider map names from that asset's file catalog (common
examples: `Diffuse`, `nor_gl`, `Roughness`, `AO`, `Metal`) and download as JPG or PNG.
Use `map` for one, `maps` for a selected set, or `all_maps: true` to acquire all offered
maps in one call; map sets return one Asset record per map. HDRIs use map `hdri` and format
`hdr` or `exr`. Invalid map errors list the available names. Assets are stored under
`assets/models/<id>/`, `assets/textures/<id>/`, or `assets/hdris/<id>/` by type.

Acquired GLB models include `model_geometry` when their bounds can be read cheaply:
measured native dimensions and bounds in metres; the Location up axis is `+Z`
(`up_axis: "+Z"`). GLB does not generally declare a semantic front, so its front axis
(`front_axis`) can be unknown; inspect the provider
preview/source or rotate it in `build_scene` and inspect `render_preview` before choosing
facing. (Turntables are for generated TRELLIS runs.) If `model_geometry` is absent, call
`measure_asset` for local GLB bounds.
For `AssetPlacement`, `exact` fits each dimension independently and may distort the
model; `contain` uses uniform scale and may leave gaps. Preserve the native scale of a
real-world-scaled download by setting `dimensions` to its reported `dimensions_m` and
using `exact`.

**Jobs run until complete or cancelled.** Monitor `elapsed_sec`, `progress`, and
`current_phase` with `wait_for_job` (up to 300 s per call; call again while work continues)
or `report_jobs`. You decide whether to keep waiting or stop a job with `cancel_job`.

| Step | Observed timing | Output |
|---|---|---|
| `generate_prop_reference` (Z-Image cold start) | ~3–4 min typical | 768 × 768 image |
| `generate_prop_mesh` (`standard` detail) | ~7.5 min typical | ~25k faces |
| `generate_prop_mesh` (`hero` detail) | ~7.7 min typical | ~100k faces, ~13 MB GLB |
| `render_prop_turntable` | ~20 s typical | four-view sheet |
| `generate_surface_maps` (MatFuse) | ~1.5 min typical | four 256 px maps |

TRELLIS's server takes 0.5–1.5 min to start of that mesh time.

For flat textiles such as rugs and wall carpets, use the reviewed photograph as the texture
instead of reconstructing the fabric as a mesh.

- A photograph of a real object carries the wear nobody thinks to model: chipped varnish,
  dust in a moulding, a bald walking line in a rug, rust at a thread.
- Prompt for exactly one object, its era, its material and its decay. Say what must **not**
  be in the picture: a door *without* its casing, a cabinet that hangs rather than stands,
  a frame with an *empty* opening.

## 2. Review the reference before you build on it

- Inspect each generated reference before meshing. If the form, proportion or composition is
  wrong, stop before the more expensive TRELLIS step; generation jobs are not automatically
  retried.
- **Reject wrong form, proportion or composition outright** (for example: a door with its
  frame attached when only a door leaf was wanted, a floor-standing cabinet when a hanging
  one was needed, or wrong aspect proportions).
- Render a **turntable** of every TRELLIS mesh (yaw 0/90/180/270) with
  `render_prop_turntable`, then use `get_prop_turntable` to choose and record the yaw whose
  front faces the camera. The render is a new immutable turntable run; never infer the
  facing from the mesh alone.
- Expect reconstruction artefacts (such as a sliver of backdrop shadow inside a picture
  frame's opening) and remove them by rule, not by hand.
- Read every turntable cell for **loose fragments**. A rotary telephone's coiled cord can
  come back with a detached curl beside the base that floats or clips once placed, so check
  it before registering.
- Fine surface damage in the reference does not always survive meshing. If the wear matters
  to the shot, add it with a surface-detail overlay or choose another reference.

## 3. Fit to the room that is actually there

- **Ray-cast the real surface across the object's whole footprint** and stand off the most
  protruding hit. Walls have peeling paper and crack curves; a single centre ray leaves
  objects floating or buried.
- `register_prop` stores `nominal_dimensions_m` as a starting size. The placement's
  `dimensions` remain authoritative: turntable yaw θ means a +θ rotation about +Z
  (counter-clockwise from above) to turn the front toward −Y. The worker applies that
  facing rotation, then fits and places the model using the placement dimensions.
- For a MatFuse overlay, set `surface_detail` to
  `{"material_asset_id": "<material-id>", "normal_strength": 0.35}`. Strength may be
  adjusted from 0 to 1; the normal and roughness maps use the model's own UVs.
- Scale uniformly by default. Allow **bounded** non-uniform stretch only (about 1.3× at
  most); beyond that mouldings and rails visibly change thickness.
- Measure features on the mesh itself (a frame's opening, a shade's mouth) instead of
  assuming them from the prompt.
- **Hide replaced objects; never delete them.** Every pass stays reversible.
- **Check the placement from the shot camera, not just in 3D.** A correctly hung
  photograph can be occluded by a coat on a rack protruding 0.26 m from the wall.

## 4. Make the rooms agree with each other

- One floor material through the whole flat. Different boards in adjacent rooms read as a
  game level.
- Era-correct wall finishes: patterned wallpaper in living spaces, real paint (not flat
  colour) in service spaces.
- Tile without seams: crop the texture to its **measured repeat period** (autocorrelation),
  phase the crop between motifs, and crossfade one repeat at the edge.
- Match decay to the hero room, so the whole interior ages together.

## 5. Lighting carries the mood

- Location previews use Blender `BLENDER_EEVEE`, 640×360 PNG at 100%, and the `Standard`
  view transform. The inspector does not override saved-scene samples or exposure; when
  a script leaves samples untouched, Blender uses its default. Previews show the built
  structure and lights, not placed props; build the Shot scene to see the dressed set.
- EEVEE world/HDRI contribution is indirect through a Light Probe. An interior with no
  sun or practical source can stay black even with a bright world; place a probe and add
  a plausible window or lamp source. For a sky/HDRI seen through a window, start World
  `Strength` at **1.0** (a unitless multiplier, not physical irradiance), capture it in a
  probe for room contribution, then judge the window and interior together.
- A sun through a window can start at **1000 W/m²** in clear weather, **500 W/m²** cloudy,
  or **200 W/m²** overcast. At night, moonlight is about **0.001 W/m²**. For Blender lights in
  physical units, start near **2.1 W** for an 800 lm bulb, **2.9 W** for 1000 lm, and
  **4 W** for a 1500 lm PAR38. Keep source size and distance plausible.
- Start exposure at **0 EV**; **+1 EV doubles** exposure and **-1 EV halves** it. Adjust
  exposure after checking the whole view, since a bright window can coexist with a dark
  interior.
- Practical, dim, warm light: **3000 K through a slight yellow filter**. 2000 K reads
  orange, not old. Transmission glass can block EEVEE shadow rays; for a window pane set
  `visible_shadow=False` so daylight reaches the room. Keep a bulb below an opaque shade's
  disc, or it shadows the entire room.
- Trim per room. After a global change, some rooms (such as kitchen and bathroom) read too
  bright and need their own factor.
- Translate the director's words into numbers and iterate: "too bright / needs dread" →
  much dimmer; "too dark" → ×1.7; "kitchen and bathroom a little less" → ×0.7 there.

## 6. Tell a story with the objects

Props that say *who lived here* do more for realism than more props.

- Start from a **character brief** (for example: an ordinary, quiet, solitary office clerk
  born around 1955) and choose objects that tell it: a studio family portrait, a work group
  photo where they stand apart, a parent portrait with a mourning ribbon, a solitary holiday
  snapshot.
- **Consistent faces from text alone** (no identity conditioning installed): repeat the same
  written description of each person in every prompt.
  - Small faces in group shots exaggerate details — a mole or "dark circles" becomes an ink
    blot or make-up. Use a plainer description for group shots.
  - Ask for the degree you mean ("just slightly weary eyes"), not the symptom ("dark
    circles"), which the model overdraws.
  - Mirror a print if needed to keep an asymmetric feature (a mole) on the same side.
- **Avoid uniformity.** Real collections never match: vary frame size and proportion (a big
  studio print, a tall portrait, a wide group photo, a small snapshot frame).

## 7. Verify every pass the same way

Each pass builds only on the **last verified bundle** and re-runs the same checks before it
counts:

- camera configuration unchanged;
- a dense doorway ray sweep clear;
- every previously packed image byte-identical;
- final renders made from the **reopened** saved scene, not the live session;
- a receipt (hashes, evidence) and a pass note recorded.

## 8. Keep the generation pipeline running safely

Never relax a guard to get a run through.

- **Z-Image VRAM margin:** foreign VRAM drifts by gigabytes. Run one reference image per
  worker and do not lower the 512 MiB margin. Prop jobs are not automatically retried;
  inspect the failed job before submitting a new request.
- **TRELLIS isolation:** its managed ComfyUI uses a per-run base directory, verified custom
  nodes, and links to hash-verified model files. Close other memory-heavy programs before a
  mesh job: a `standard` mesh can hit the host's low-memory guard even with ~15 GB RAM
  free at the start.
- **MatFuse** runs under its own configured environment's interpreter, offline. Its decay
  prompts can return unrelated planks, bricks, stone or bark; inspect the maps before
  using the material.
- Managed workers capture stdout and stderr in the run log; never pipe a worker's stderr
  through PowerShell's error stream. Write JSON as UTF-8 **without** a BOM.
- A job killed for low memory is reported and restarted only with the user's go-ahead.
