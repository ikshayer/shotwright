# Scene realism — what makes a generated 3D set read as real, not CGI

Reference for agents building or dressing a Blender scene for this pipeline. It distils the
AT-18 connected-apartment work (spike 30, `spikes/30_at18_found_footage/_work/`), where an
abandoned Soviet-era flat was taken from "obviously CGI" to "looks like real life" over a
series of verified passes. The pass-by-pass record is
`spikes/30_at18_found_footage/_work/z-image-handoff/HANDOFF.md`.

The guidance is ordered by how much each item contributed.

## 1. Generate objects from photographs, do not model them

Hand-built geometry was the largest single tell. Replace it with generated assets, one
reviewed step at a time:

1. Call **`generate_prop_reference`** (Z-Image RealGen) with one subject, then wait for the
   job and inspect the returned image with **`get_prop_reference`**. When `prompt` is
   omitted, the service records this fixed template with the subject inserted:

   `Documentary product photograph of one real, aged object: {subject}. Plain light-grey studio backdrop, even diffuse light, no hard shadows, whole object in frame.`

2. Judge the image before calling **`generate_prop_mesh`**. That operation accepts only a
   completed prop reference made by `generate_prop_reference`; uploaded, registered or
   sourced photographs need a separate rights contract and must not be sent to TRELLIS.
3. After meshing, call **`render_prop_turntable`**, wait for the job, then inspect its
   immutable sheet with **`get_prop_turntable`**. The cells are yaw 0/90/180/270, with the
   camera fixed on −Y; choose the cell whose front faces the camera.
4. Call **`register_prop`** with that `turntable_run_id` and yaw, plus dimensions measured
   from a real-world reference size. Then place the resulting model Asset and set the
   placement's authoritative `dimensions`.
5. Optionally call **`generate_surface_maps`** and set the placement's `surface_detail` to
   its material Asset. MatFuse makes diffuse, normal, roughness and specular maps; the
   placement overlay uses only normal and roughness, keeping the GLB's own colour and
   metallic maps.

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
- **Reject wrong form, proportion or composition outright.** Rejected in AT-18: a door with
  its frame attached, a floor-standing medicine cabinet, a 3:1 runner where a 3:2 carpet was
  needed, a son whose "dark circles" rendered as eyeliner.
- Render a **turntable** of every TRELLIS mesh (yaw 0/90/180/270) with
  `render_prop_turntable`, then use `get_prop_turntable` to choose and record the yaw whose
  front faces the camera. The render is a new immutable turntable run; never infer the
  facing from the mesh alone.
- Expect reconstruction artefacts (a sliver of backdrop shadow inside a picture frame's
  opening) and remove them by rule, not by hand.
- Read every turntable cell for **loose fragments**. A rotary telephone's coiled cord came
  back with a small detached curl beside the base; a fragment like that floats or clips once
  placed, so check it before registering.
- Fine surface damage in the reference does not always survive meshing. The same telephone's
  cracked casing came back nearly smooth and glossy. If the wear matters to the shot, add it
  with a surface-detail overlay or choose another reference.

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
- **Check the placement from the shot camera, not just in 3D.** A correctly hung photograph
  was invisible because a coat on a rack 0.26 m proud of the wall occluded the whole wall
  beyond it from the doorway camera.

## 4. Make the rooms agree with each other

- One floor material through the whole flat. Different boards in adjacent rooms read as a
  game level.
- Era-correct wall finishes: patterned wallpaper in living spaces, real paint (not flat
  colour) in service spaces.
- Tile without seams: crop the texture to its **measured repeat period** (autocorrelation),
  phase the crop between motifs, and crossfade one repeat at the edge.
- Match decay to the hero room, so the whole interior ages together.

## 5. Lighting carries the mood

- Practical, dim, warm light: **3000 K through a slight yellow filter**. 2000 K reads
  orange, not old.
- Glass fittings should emit from their own glass and not block shadow rays. Keep a bulb
  *below* an opaque shade's disc, or it shadows the entire room.
- Trim per room. After a global change, some rooms (here the kitchen and bathroom) read too
  bright and need their own factor.
- Translate the director's words into numbers and iterate: "the light should cause
  nyctophobia" → much dimmer; "too dark" → ×1.7; "kitchen and bathroom a little less" →
  ×0.7 there.

## 6. Tell a story with the objects

Props that say *who lived here* do more for realism than more props.

- Start from a **character brief** (here: an ordinary, quiet, solitary office clerk born
  about 1955) and choose objects that tell it: a studio family portrait, his own portrait,
  a work group photo where he stands apart, his parents in a frame with a black mourning
  ribbon, a New Year's Eve snapshot of him alone at the kitchen table.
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
- the doorway ray sweep clear (5,412 rays in AT-18);
- every previously packed image byte-identical;
- final renders made from the **reopened** saved scene, not the live session;
- a receipt (hashes, evidence) and a HANDOFF entry for the pass.

## 8. Keep the generation pipeline running safely

Never relax a guard to get a run through.

- **Z-Image VRAM margin:** foreign VRAM drifts by gigabytes. Run one reference image per
  worker and do not lower the 512 MiB margin. Prop jobs are not automatically retried; inspect
  the failed job before submitting a new request.
- **TRELLIS isolation:** its managed ComfyUI uses a per-run base directory, a verified copy
  of exactly the approved custom nodes, and links to hash-verified model files. The BRIA
  background-removal model is staged inside that runtime. Retained outputs are copied out
  before the runtime is removed; the install and user-profile model files are never cleaned
  up by the adapter.
- **Budget the chain.** Measured on a 12 GB laptop GPU (RTX 5070 Ti), each step run alone:

  | Step | Wall time | Output |
  |---|---|---|
  | Prop reference (Z-Image), ComfyUI cold | 3–4 min | 768 × 768 image |
  | Mesh, `standard` detail | about 7.5 min | about 25k faces |
  | Mesh, `hero` detail | about 7.7 min | about 100k faces, 13 MB GLB |
  | Turntable | about 20 s | four-view sheet |
  | Surface maps (MatFuse) | about 1.5 min | four 256 px maps |

  TRELLIS's server takes 0.5–1.5 min to start of that. Close other memory-heavy programs
  before a mesh job: one `standard` mesh was stopped by the host's low-memory guard with
  about 15 GB of RAM free at the start.
- **MatFuse** must run under its own configured environment's interpreter, offline. Its
  decay prompts can return unrelated planks, bricks, stone or bark; inspect the maps before
  using the material.
- Managed workers capture stdout and stderr in the run log; never pipe a worker's stderr
  through PowerShell's error stream. Write JSON as UTF-8 **without** a BOM.
- A job killed for low memory is reported and restarted only with the user's go-ahead.
