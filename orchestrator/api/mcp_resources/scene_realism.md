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
  1. **`generate_prop_reference`** (Z-Image RealGen): pass one `subject` (up to 300
     characters) and optional `prompt` (up to 1000 characters). Measurements in the text
     tend to produce diagrams instead of photographs; use visual descriptions when a
     photograph is intended. Wait with `wait_for_job`, then inspect the image with
     **`get_prop_reference`**. When `prompt` is omitted, the service uses:
     `Documentary product photograph of one real, aged object: {subject}. Plain light-grey studio backdrop, even diffuse light, no hard shadows, whole object in frame.`
  2. **`generate_prop_mesh`** (TRELLIS): accepts only a completed reference created by
     `generate_prop_reference` (uploaded or sourced photos must not be sent to TRELLIS).
     Wait with `wait_for_job`, then call **`render_prop_turntable`** and wait with
     `wait_for_job`, then inspect the four-view sheet (yaw 0/90/180/270, camera fixed on
     `−Y`, looking down about 25°) with **`get_prop_turntable`** and choose the yaw whose front
     faces the camera. The turntable uses soft neutral light and no dielectric specular so you
     read the baked colour; gloss and metal are judged in the scene.
     Submit the turntable as soon as its mesh completes: queued turntables are scheduled
     before queued production jobs, while sharing the GPU lane and never interrupting work
     that has already started.
  3. **`register_prop`**: pass `turntable_run_id`, `front_yaw_deg`, and real-world
     `nominal_dimensions_m`, then place the registered model Asset via `AssetPlacement`
     with authoritative `dimensions`.
  4. **`generate_surface_maps`** (MatFuse, optional): its text prompt is limited to 300
     characters. It generates diffuse, normal, roughness, and specular maps as a material
     Asset. After it completes, call **`get_surface_map_preview`** with the returned
     `material_asset_id` and inspect the labelled map sheet and approximate low-side-light
     swatch. The swatch uses the normal and roughness maps; it is an
     approximation, not a Blender render. Then set `surface_detail` on a model placement
     to overlay normal and roughness while keeping the GLB's own colour and metallic maps.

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
For `AssetPlacement`, `exact` fits each corrected Location axis independently and may
distort the model; `contain` uses uniform scale and may leave gaps. Acquired
`model_geometry.dimensions_m` are measured in native GLB axes. If a registered 90° or 270°
`front_yaw_deg` correction swaps X and Y, swap the first two target dimensions when using
`exact` to preserve the download's native scale. Otherwise, use the measured dimensions as
the target.

`position` is the Location-space point in metres for the selected anchor (`X`, `Y`, `Z`,
with `+Z` up). The default `anchor="bbox_center"` preserves old placements: it puts the
center of the imported model's native bounding box at `position`. Choose
`anchor="base_center"` for furniture and standing props to put the center of the bottom
face there, or `anchor="origin"` to put the GLB origin there. For new requests use
`rotation_degrees: [x, y, z]` in Euler `XYZ` order. The legacy `rotation` field remains
radians in the same order so existing Location records keep their meaning. The semantic
front is `model_geometry.front_axis` when known. Otherwise, the glTF import convention maps
glTF `+Z` to Location `-Y`, but this is only a forward-axis convention; it does not identify
the asset's semantic front. Generated-prop `front_yaw_deg` from the turntable is applied
around `+Z` before placement.

`build_scene` returns a placement report with each model's final world bounding box, signed
gap to the nearest surface below in cm, and measured intersections with structure or other
placed models. It also warns when axis-to-axis fit scaling differs by more than 1.25:1. A
Location script can declare optional axis-aligned interior envelopes with
`declare_interior_region`; its hash-verified build report includes every declaration and a
canonical SHA-256. Build-scene placement checks select an XY region by footprint center or
largest overlap, then use Z overlap or floor/ceiling distance to distinguish stacked rooms.
They warn for models over 1 cm taller than the declared clearance, outside the floor/ceiling
by more than 1 cm, or extending beyond the XY footprint by more than 1 cm. Placements fully
outside all declared regions are treated as unassigned, since the Location may also contain
exterior placements. The checks are warnings and do not refuse a build.

After editing a Location, call `build_scene` again so the Shot receives its current
placements, material bindings, environment, and dimensions. `build_scene` reuses the
hash-verified Location structure when its script and declared structure assets still match;
changed script or bound assets need `build_location` first.

## Weathering downloaded and generated props

Downloaded and generated models arrive with the materials in their source file, so a
downloaded asset looks new by default. Give each `AssetPlacement` an optional `weathering`
block to age that placement in the scene. Shotwright duplicates the imported material data
for each placement before applying it; the registered asset file stays unchanged. Procedural
patterns use the placement's integer `seed`, so set different seeds on repeated props when
you want different dust and stain patterns.

- `dust` (`0..1`) settles on upward-facing surfaces and raises roughness. It drifts the
  surface's own colour toward a mid dust grey: dark wood gets a faint grey film, pale surfaces
  dull slightly, and nothing goes above that grey or the original colour.
- `grime` (`0..1`) darkens lower areas and concave creases, multiplying the surface's own
  colour down with a slight warm cast.
- `wear` (`0..1`) desaturates the surface's own colour toward its luminance, slightly
  darkened, around edges and reduces gloss on painted areas. On thin shells the edge mask can
  cover a whole panel; keep wear low there.
- `rust` (`0..1`) adds rusty colour where the material is metallic.
- `stains` (`0..1`) adds broad, low-frequency marks such as water rings, darkening the
  surface's own colour.
- `tint` is an optional RGB colour multiplier; `saturation` multiplies colour saturation
  (`1.0` keeps the source saturation, below `1.0` mutes it).
- `seed` is an integer used to vary the procedural patterns deterministically.

Useful starting values are `dust: 0.65, grime: 0.65, wear: 0.5, rust: 0.35, stains: 0.4,
saturation: 0.85` for a set abandoned for years; `dust: 0.15, grime: 0.1, wear: 0.1,
rust: 0.0, stains: 0.05, saturation: 0.95` for a lived-in space; and all effect values
at `0` with `saturation: 1.0` for a new object. These are art-direction starting points,
not measurements of elapsed time.

Grime, stains and wear never brighten a surface, and dust only drifts it toward a mid grey,
so dark generated props stay dark under weathering; judge weathering on a still, not on the
turntable. `saturation` below 1 also mutes toward luminance.

TRELLIS sometimes marks a painted body as bare metal (metallic about 0.9), which renders
silver. Set `shading_overrides: {"metallic": 0}` (and optionally `roughness`) on that
`AssetPlacement` to force constant values onto the placed model's materials. If every
provided override value is `null`, Shotwright treats it as no overrides.

Put dust and grime on an object with `weathering`; do not make a thin alpha-blended film
plane over a table, sill, appliance or other prop. Those planes read as floating screens in
Cycles and often look detached in either engine. Use a separate decal mesh for a paper,
rug or spill, and make it opaque or give it a proper transmission material.

**Jobs run until complete or cancelled.** Monitor `elapsed_sec`, `progress`, and
`current_phase` with `wait_for_job` (up to 300 s per call; call again while work continues)
or `report_jobs`. You decide whether to keep waiting or stop a job with `cancel_job`.

| Step | Observed timing | Output |
|---|---|---|
| `generate_prop_reference` (Z-Image cold start) | ~3–4 min typical | 768 × 768 image |
| `generate_prop_mesh` (`standard` detail) | 6–27 min, often ~12 | ~25k faces |
| `generate_prop_mesh` (`hero` detail) | 6–27 min, often ~12 | ~100k faces, ~13 MB GLB |
| `render_prop_turntable` | ~20 s typical | four-view sheet |
| `generate_surface_maps` (MatFuse) | ~1.5 min typical | four 256 px maps |

TRELLIS's server takes 0.5–1.5 min to start of that mesh time.

For flat textiles such as rugs and wall carpets, as well as a poster, label or handwritten
page, generate a face-on photograph with `generate_prop_reference` and inspect it with
`get_prop_reference`. Register the image as a texture with `create_texture_from_reference`.
Send `reference_asset_id`, `physical_size_m: [width, height]` in metres and, optionally,
`crop_rect: [left, top, right, bottom]` in normalized 0–1 image coordinates (top-left origin).
The optional `tiling_intent` (`single_use`, `repeat`, or `seamless`) records the intended use
without modifying seams. The tool returns a new registered texture `asset_id` and retains
the image's provenance. Add the ID to the Location's `structure_asset_ids` and load it in
the build script using `asset_path`, or use it as the `base_color` map of a named
`material_overrides` texture set. Use geometry dimensions and UV mapping to match the
recorded physical size.

- A photograph of a real object carries the wear nobody thinks to model: chipped varnish,
  dust in a moulding, a bald walking line in a rug, rust at a thread.
- Prompt for exactly one object, its era, its material and its decay. Say what must **not**
  be in the picture: a door *without* its casing, a cabinet that hangs rather than stands,
  a frame with an *empty* opening.

## 2. Review the reference before you build on it

- Use **`render_preview`** to check composition and framing. It is a quick inspection
  render and may be flat grey; use **`render_still`** to judge the photographic look,
  lighting, and materials at a selected frame.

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

- Location previews use Blender `BLENDER_EEVEE`, 640x360 PNG at 100%, and preserve the
  saved scene's view transform: AgX for a new scene unless the script explicitly chooses
  another transform. The inspector does not override saved-scene samples or exposure.
  Previews show the built structure and lights, not placed props; build the Shot scene to
  see the dressed set.
- Start with AgX, exposure **0 EV**, and gamma **1.0**. The values below are renderer-scale
  starting points for a small, roughly 4 m room; they are not household electrical watts.
  Light distance, colour, surface reflectance, window size, and HDRI pixel values all change
  the result, so check the render before tuning individual sources.
- For a Sun light, try **15-30 W/m^2** for a clear afternoon, **5-15 W/m^2** for low winter
  sun, and **1-5 W/m^2** for overcast daylight. Use a broad, low-strength environment for
  cloudy fill rather than raising a hard sun. At night, **1-2 W/m^2** gives a dim visible
  moonlight look at 0 EV; this is a film-lighting
  approximation, roughly 1000x literal moon irradiance near **0.001 W/m^2**, which renders
  almost black at that exposure.
- World `Strength` is a unitless multiplier, not irradiance. Start a neutral sky/HDRI at
  **0.1-0.3**; a dimmer HDRI may need more and a bright one less. EEVEE receives world
  illumination indirectly; place and update a Light Probe for the room. A bright window can
  coexist with dark room surfaces, so judge the window and interior together.
- A rectangular **2.4 x 1.1 m** area light beside a window can start near **20 W** when
  illuminating a grey room about **2 m** away. Scale with the opening and distance. In
  Cycles, use area-light portals at windows and door openings to guide environment-light
  sampling; portals reduce noise and do not replace the environment or a real light source.
  For clean EEVEE interiors, enable ray tracing and its denoising options.
- For a point practical about **2.2 m** from the lit surface, start around **10 W** for a
  40 W incandescent equivalent, **25 W** for 60 W, and **50 W** for 100 W. These Blender
  radiometric values are scene-scale approximations, not a conversion from bulb wall power.
  Use a warm colour near **2700-3000 K**. For window glass and an engine-independent
  exterior recipe, see the `location-scripts` glass section. In EEVEE, a transmissive pane
  can block shadow rays; set `visible_shadow=False` when that prevents daylight reaching
  the room. Keep a bulb below an opaque shade's disc, or it shadows the entire room.
- In a Blender 5.2 CPU Cycles probe with a 96 x 96 render, an 18% rough grey card, AgX,
  0 EV, and a black world, a **15-20 W/m^2** sun rendered the card at about **0.41-0.45
  sRGB**. A **1000 W/m^2** sun rendered it at about **0.92 sRGB**. A **20 W** window area
  light at the dimensions and distance above gave about **0.46 sRGB**. A white world at
  strength **0.2** gave about **0.38 sRGB**. These measurements set the starting ranges;
  scene geometry and materials still matter.
- Exposure remains an intentional camera choice: **+1 EV doubles** the image exposure
  and **-1 EV halves** it. The lighting defaults above assume no exposure compensation.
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

## 8. What earlier scenes taught (advice, not rules)

- Improve one scene over several rounds. Look at each still at full size, list the few things
  that still look fake, and make that list the next round.
- Get light, layout and camera right with simple props before spending time on new ones.
  Lighting tends to become convincing first; cloth, tiles and clean metal take longest.
- Generate shapes, and script the parts that must touch, hang or line up. Measure the contact
  by casting rays on the real mesh: an object can look attached in a wide and still float.
- Lettering and numbers rarely survive meshing. Print them from the reference image instead.
- Thin or draped cloth often works better as a cloth simulation than as a generated mesh.
- Solve a pose or a small clue for every camera that sees it, and check its size in frame.
- Give wear a cause, such as a leak, a hand or a shoe. Even dirt over everything looks added.
- Queue meshes while there is other work to do, not in front of a still you are waiting for.
- Share one script between the states of a room, with a single value that switches the state.

## 9. Keep the generation pipeline running safely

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
