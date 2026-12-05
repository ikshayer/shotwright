# Contract: prop generation (Z-Image reference → TRELLIS.2 mesh → turntable facing → MatFuse surface maps)

Status: draft for review, parent (Claude), 2026-12-05. This contract is binding. Later amendments win over
earlier text.

## 0. Goal

Make the prop chain that built the apartment and lift sets usable over MCP. Until now it ran only
from ad-hoc authoring scripts. The chain is:

1. **Z-Image** makes a documentary product photograph of one real, aged object.
2. **TRELLIS.2** turns that photograph into a textured GLB.
3. **The AI looks at a turntable sheet** and decides which way the mesh faces.
4. **The GLB is registered** as an orchestrator Asset with its facing and real-world size, so a
   Location can place it.
5. **MatFuse** makes surface-detail maps (normal and roughness) that a placement can overlay on
   the GLB's own textures.

**Creator decisions (2026-12-05):**
- One tool per step. Each step is checked before the next one costs GPU time.
- TRELLIS runs in a **managed second ComfyUI**, the existing `comfyui-trellis` install, reusing the
  tested ComfyUI runtime.
- The first round covers **turntable, facing and fit**. Anchors and the clipping, upright and
  floating checks are a later round.

The served guidance (`orchestrator/api/mcp_resources/scene_realism.md`) already describes this
chain. It must be updated to name the new tools (§8).

## 1. Measured facts

These come from the investigation of 2026-12-05. The paths are the reference machine's; the
settings never hard-code them.

### TRELLIS.2

**Model and install**
- **Model:** TRELLIS.2-4B, GGUF Q8_0. Weights are in `D:\Work\trellis2-gguf` (11 GB), junctioned
  into `ComfyUI\models\Trellis2\{decoders,encoders,refiner,shape,texture}`. The source is
  `https://huggingface.co/Aero-Ex/Trellis2-GGUF` at revision
  `edf81aef93af0823ac8721da3c9cd3c52d539f87`. `PROVENANCE.json` in that directory lists every file's
  SHA-256.
- **Extra models:**
  - DINOv3 `Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors` (SHA `dcb2e451…8179`, full value
    in `spikes/30_at18_found_footage/generate_trellis_sofa.py`);
  - BRIA RMBG `bria-rmbg.onnx` (SHA `5b486f08…9958`), stored at
    `%USERPROFILE%\.rembg\models\bria-rmbg\`.
- **Runtime:** a separate ComfyUI at `D:\Work\comfyui-trellis`. It has its own `.venv` (Python
  3.11.9, torch 2.8.0+cu128) and is launched by `run_trellis.bat` on port 8189.
- **Custom nodes:** `ComfyUI-Trellis2` (visualbruno), `ComfyUI-Trellis2-GGUF` (Aero-Ex) and
  `ComfyUI-GGUF` (city96, required but undocumented upstream). Install bugs are recorded in
  `spikes/16_trellis_assets/TRELLIS_INSTALL_NOTES.md`.
- **The main ComfyUI is unchanged.** It still runs with `--disable-all-custom-nodes`, and TRELLIS
  never enters it.

**Graph** (`spikes/16_trellis_assets/run_trellis.py:28-65`)
- `Trellis2LoadImageWithTransparency_GGUF`.
- `Trellis2PreProcessImage_GGUF`: `remove_background=True`, `padding=0`.
- `Trellis2LoadModel_GGUF`: `modelname="TRELLIS.2-4B"`, `model_format="GGUF Q8_0"`,
  `backend="flash_attn"`, `low_vram=True`, `keep_models_loaded=False`.
- `Trellis2MeshWithVoxelGenerator_GGUF`: `seed`, `pipeline_type`, three step counts of 12,
  `max_num_tokens=49152`, `sparse_structure_resolution=32`, `max_views=4`,
  `use_tiled_decoder=True`.
- `Trellis2PostProcessAndUnWrapAndRasterizer_GGUF`: `texture_size`, `target_face_num`,
  `remesh=True`, `simplify_method="Cumesh"`, `uv_unwrap_method="Xatlas"`,
  `dual_contouring_resolution`, `remove_floaters=True`, `remove_inner_faces=True`.
- `Trellis2ExportMesh_GGUF`: `file_format="glb"`.

**Detail levels**

| Level | `pipeline_type` | `target_face_num` | `texture_size` | `dual_contouring_resolution` | Measured |
|---|---|---|---|---|---|
| `clutter` | `512` | 10000 | 512 | 512 | AT-18 prop class |
| `standard` | `1024_cascade` | 25000 | 1024 | 1024 | 135 s; peak 4,377 MiB device |
| `hero` | `1024_cascade` | 100000 | 2048 | 1024 | 544 s; device peak 9,409 MiB over a 3,319 baseline; worker RAM 9.15 GiB |

**Inputs and outputs**
- **Input:** one image. Use an isolated subject on a plain white or grey backdrop with even,
  diffuse light; hard shadows bake into the albedo. Background removal runs inside the graph. Do
  not use the two-view workflow.
- **Output:** a GLB with a base-colour and metallic-roughness texture and UVs. It is not
  watertight. Its extent is normalised to about 1.0 on the up axis.
- **No post-hoc decimation.** It wrecks the UVs; set `target_face_num` at generation.

**Pitfalls**
- **Background-removal disk:** each run copies the 977 MB `bria-rmbg.onnx` into `cache/onnx/`.
  `lift_assets/cleanup_trellis_cache.py` deletes only a copy whose SHA matches the pin.
- **Host-RAM failure:** BRIA's host-RAM allocation failed once at hero settings. Setting
  `OMP_NUM_THREADS=1` fixed it.
- **Never run beside another GPU stage.** The shared `GpuExecutionSlot` already serialises this.

### MatFuse

**Runtime and pins**
- **Runner:** `spikes/30_at18_found_footage/_work/matfuse-cabinet/run_matfuse.py`. It runs under
  the `comfyui-trellis` `.venv` interpreter; the orchestrator venv has no torch.
- **Pins:** `gvecchio/MatFuse` at `5b8131f9559c5f35b52a5d4e49df380fa7cf3fd5` and
  `sentence-transformers/clip-ViT-B-16` at `42c4db70fce292a90130d00f1870933906461299`. The
  per-file size and SHA are in `pinned-source.json`. It runs offline (`HF_HUB_OFFLINE=1`).
- **Today's prompts are hard-coded** in the script. This contract adds a free-text prompt.

**Inputs and outputs**
- **Input:** text only. Image, sketch and palette conditioning use MatFuse's own placeholders.
- **Sampling:** seed 70707, 50 steps, guidance 4.0, 256×256, fp16, DDIM.
- **Outputs:** `diffuse`, `normal`, `roughness` and `specular` PNGs, 256×256 RGB. There is no
  metallic or height map.
- **Use in Blender** (`apartment-generated-props/props.py:253-286`): only normal and roughness are
  overlaid on the GLB's own UVs. The normal is OpenGL (+V in green), applied through a
  `ShaderNodeNormalMap` with default strength 0.35. TRELLIS's albedo and metallic are kept.

**Measurements and limits**
- **Measured run:** 35-39 s; peak 4,018 MiB over a 2,027 MiB baseline.
- **Known limit:** text prompts for decay (flaking paint, rust, stained ceramic, wool) returned
  planks, bricks, stone and bark. The tool must report its prompt honestly; quality is the AI's
  judgment, made by looking at the maps.

### Z-Image reference images

- **Existing support:** the profile `z_image_realgen` on the main ComfyUI, through the existing
  image runner.
- **Measured:** 96.8 s queue-to-history at 768×768, peak 11,691 of 12,227 MiB.
- **Pitfall:** the 512 MiB VRAM margin trips at model load. Run one image per fresh worker and
  retry; never relax the guard.

### Licences: not verified

- **TRELLIS.2 GGUF:** the repository publishes no licence. Upstream `microsoft/TRELLIS.2-4B` is
  believed to be MIT.
- **DINOv3:** Meta's DINOv3 licence. Not recorded.
- **BRIA RMBG:** BRIA's model licence, believed non-commercial. Not recorded.
- **MatFuse and CLIP ViT-B/16:** not recorded.
- **Z-Image INT8 checkpoint:** Apache-2.0. The text encoder, VAE and RealGen LoRA are not recorded.

## 2. Operations

All five are listed in `OPERATIONS` (`api/routes.py`), so HTTP, the CLI and MCP derive from them.
All are agent-visible; none is creator-only.

| Operation | Method and path | Kind |
|---|---|---|
| `generate_prop_reference` | `POST /projects/{project_id}/props/references` | queued GPU job (main ComfyUI) |
| `generate_prop_mesh` | `POST /projects/{project_id}/props/meshes` | queued GPU job (TRELLIS ComfyUI) |
| `render_prop_turntable` | `POST /projects/{project_id}/props/meshes/{run_id}/turntable` | queued Blender job |
| `register_prop` | `POST /projects/{project_id}/props/meshes/{run_id}/register` | synchronous |
| `generate_surface_maps` | `POST /projects/{project_id}/props/surface-maps` | queued GPU job (MatFuse worker) |

Each operation's description must state what it returns and which step comes next. The agent
reads only these descriptions and the guidance.

**Job binding.** Prop jobs are project-level, not shot-bound. The queue's `AdapterRequest` and
`Job` carry a record id. Bind prop jobs to the target id: the reference asset id, the mesh run id
or the material id. If the job model needs a structural change to carry a non-shot binding, make
it as a separate, behaviour-preserving change and say so in the report.

## 3. Ownership and file partition

The implementer and the test authors work in parallel from this contract and do not read each
other's output. Report anything ambiguous instead of guessing.

### Implementer (Codex) owns production code only

**New files**
- `orchestrator/adapters/comfyui/trellis_workflow.py`: pure graph builder.
- `orchestrator/adapters/comfyui/trellis_runner.py`: TRELLIS adapter.
- `orchestrator/adapters/matfuse/{__init__,worker,runner}.py`. `worker.py` is the script run by the
  MatFuse interpreter, adapted from `run_matfuse.py`.
- `orchestrator/service/props.py`: the services for all five operations.
- `orchestrator/adapters/blender/turntable.py`: the turntable render, run through the existing
  Blender adapter and worker.
- READMEs beside the new adapters.

**Integration points to edit**
- `orchestrator/adapters/comfyui/{runtime,profiles,workflow,runner}.py`: structural
  generalisations only (§4.2, §4.1).
- `orchestrator/adapters/blender/worker.py`: `model_frame` and `surface_detail` on import (§4.4,
  §4.5).
- `orchestrator/domain/entities.py`: `ModelFrame`, `Asset.model_frame`,
  `AssetPlacement.surface_detail`.
- `orchestrator/service/runner.py`, `orchestrator/api/{routes,app,cli,errors,mcp}.py`,
  `orchestrator/platform/{settings,doctor}.py`, `orchestrator/service/credits.py`.
- `orchestrator/api/mcp_resources/scene_realism.md`: name the tools (§8).

Existing behaviour is preserved. The existing image, audio, Blender and MCP tests must pass
unchanged.

### Test author P (reference, mesh and registration) owns

- `tests/adapters/comfyui/test_trellis_contract.py`
- `tests/service/test_prop_reference.py`
- `tests/service/test_prop_mesh_and_register.py`
- `tests/api/test_props_api.py`
- `tests/platform/test_trellis_settings.py`

### Test author M (MatFuse, turntable and overlay) owns

- `tests/adapters/matfuse/` (new)
- `tests/service/test_surface_maps.py`
- `tests/adapters/blender/test_turntable_contract.py`
- `tests/adapters/blender/test_model_frame_and_surface_detail.py`
- `tests/platform/test_matfuse_settings.py`

### Rules for both test authors

- **No real processes:** no GPU, network, ComfyUI process, Blender process or MatFuse process.
  Inject fakes through the seams below. Use the existing fake ComfyUI and Blender patterns in
  `tests/`.
- **API tests go through real registration and persistence.** An Asset and its `model_frame`
  must survive reopening the store.
- **Report expected changes to existing tests** (for example operation-count parity) instead of
  weakening unrelated assertions.

## 4. Behaviour

### 4.1 `generate_prop_reference`

**Body** (`PropReferenceBody`, frozen, `extra=forbid`):
- `asset_id`: safe id `[a-z0-9][a-z0-9_-]{0,63}`. Required, and must not already exist.
- `subject`: str, 1-300 characters, not blank. It names the object, for example "a 1970s Soviet
  enamel saucepan, chipped".
- `prompt`: str | None, ≤ 1000 characters. If omitted, the service composes it from `subject` with
  the fixed product-photo template in `scene_realism.md`: documentary product photograph of one
  real, aged object, plain light-grey studio backdrop, even diffuse light, no hard shadows, whole
  object in frame. The composed prompt is recorded.
- `seed`: StrictInt 0 to 2³¹−1.
- `profile`: `Literal["z_image_realgen", "z_image"] = "z_image_realgen"`.
- `width` and `height`: 768 each by default; multiples of 64; 512-1024.
- `expected_version`: StrictInt == 0.

**Implementation**
- Reuse the existing image runner and profiles. The runner's `ImageRequest` is shot-bound
  (`shot_id`, `shot_version`). Generalise its binding to a shot or a project asset as a
  structural, behaviour-preserving change. Existing image tests stay unchanged.

**On success**
- Save the `GenerationRun` and the `Asset` in one `store.command()`.
- The Asset has `type="reference"`, `generated=True` and `provider="comfyui-z-image"`.
- `license` is the checkpoint's recorded licence, Apache-2.0. `model_or_voice_license` lists every
  pinned component and marks unrecorded ones `"unverified"`.
- `reuse_scope="project"`.

The response carries the asset id, the image path and the image itself as base64. The MCP adapter
renders it as image content, as `sample_references` already does (`mcp.py`
`_render_reference_samples`), so the AI can judge the reference before meshing it.

### 4.2 `generate_prop_mesh` (TRELLIS)

**Body** (`PropMeshBody`):
- `reference_asset_id`: an existing Asset whose `type` is `"reference"` or `"image"`, with a
  verified checksum. The file is rehashed at use.
- `detail`: `Literal["clutter", "standard", "hero"] = "standard"`. Exactly the §1 table.
- `seed`: StrictInt, default 70707.
- `label`: str | None, ≤ 80 characters, free text for the run.

**Runtime**
- Generalise `runtime.py` so that `OwnedComfyWorker` and `build_command` take a **ComfyUI profile**
  (root, python executable, port, extra environment, custom-nodes on or off) instead of reading
  `settings.binaries.comfyui_root` directly. The main profile behaves exactly as today; this is a
  structural change, made first and separately.
- **The TRELLIS profile:**
  - root from `settings.trellis.comfyui_root`;
  - python from `settings.trellis.python_exe`;
  - port from `settings.trellis.port`;
  - custom nodes enabled;
  - environment `OMP_NUM_THREADS=1`, `HF_HUB_OFFLINE=1`.

**Pins verified before launch** (size and SHA-256, through `profiles.py`):
- every TRELLIS.2 GGUF file listed in the install's `PROVENANCE.json`, copied into `profiles.py` as
  pins (the contract does not trust the file at run time);
- DINOv3;
- the BRIA ONNX at `settings.trellis.rembg_model_path`.

**Custom-node pins.** For each of the three custom-node directories, record the git commit
measured from the install in `profiles.py`. Before launch, verify that each directory's `HEAD`
matches. A mismatch is `invalid_manifest` and nothing is launched. Custom nodes are third-party
code that runs with full access, so they are pinned like weights.

**Graph**
- `build_trellis_workflow(request, object_info, *, input_name, output_prefix) -> dict` is pure.
- It validates every node class, input name, value and link type against `/object_info`, exactly
  as the image and audio builders do. An unknown or changed schema raises and is never patched.
- The input image is copied into the owned runtime's `input/` directory under a fresh name.
- Take exactly one GLB output. Its path must resolve inside the owned runtime's output directory
  (reuse the A1.9 audio containment rules). Copy it into the run directory as `mesh.glb`.

**Checks before success**
- The GLB parses: glTF 2.0 magic, version and JSON chunk.
- It has at least one mesh and one texture image.
- Its face count is within 10% of `target_face_num`.

These checks use a small pure reader in `trellis_runner.py`; no new dependency.

**Cleanup after every run, success or failure**
- Delete the BRIA ONNX copy under the TRELLIS install's `cache/onnx/`, **only** if its SHA-256
  matches the pin.
- Shut the owned process down (A3.2 #1 of the audio contract).

**Run outputs**
- The run directory retains `workflow.json`, `object-info.json`, `metadata.json`,
  `pin-manifest.json`, `mesh.glb` and the job log.
- The `GenerationRun` has `tool="comfyui-trellis2"`, the pin digests and custom-node commits in
  `tool_version`, and flat scalar `settings` (A2.2 of the audio contract).
- **No Asset is created here.** Registration needs the facing decision (§4.4).

### 4.3 `render_prop_turntable`

**Input:** `run_id` of a completed `generate_prop_mesh` run whose `mesh.glb` still matches its
recorded hash. It runs as a queued Blender job through the existing Blender adapter and its
supervision.

**Render**
- Import the GLB.
- Normalise it so its longest side is 1.0 m and it rests on Z=0.
- Render four 512×512 views at object yaw 0°, 90°, 180° and 270°, with the camera fixed on the -Y
  axis looking toward +Y, slightly above the object's centre.
- Use neutral even lighting and the Workbench or EEVEE engine, chosen by the implementer and
  recorded.

**Contact sheet**
- Compose a 1024×1024 sheet, 2×2 in yaw order.
- Label each cell with its yaw using Pillow's built-in default font. The development overlay
  typeface is not cleared for this use.
- Write `turntable.png` into the mesh run's directory. Record its SHA-256 in a sidecar
  `turntable.json`, with the yaw order and the camera convention.

**Response:** the sheet's path, its hash and the image as base64, rendered as MCP image content as
in §4.1. The description must say: *the front is the side facing the camera; pass the yaw whose
cell shows the front to `register_prop`.*

### 4.4 `register_prop`

**Body:**
- `asset_id`: safe id. Required, new.
- `front_yaw_deg`: `Literal[0, 90, 180, 270]`.
- `nominal_dimensions_m`: three floats, each > 0 and ≤ 20 (width, depth, height after the facing
  is applied).
- `turntable_sha256`: required. It must equal the current `turntable.json` hash for this run,
  which proves the facing was chosen from the sheet that exists.
- `expected_version`: StrictInt == 0.

**Behaviour**
- Copy `mesh.glb` into `assets/models/<asset_id>/mesh.glb` through the existing `register_asset`
  path. Rehash it.
- Create the Asset with:
  - `type="model"`, `generated=True`, `provider="comfyui-trellis2"`;
  - the licence per §6;
  - `model_frame=ModelFrame(front_yaw_deg, nominal_dimensions_m, turntable_sha256, source_run_id)`.
- Save it in one `store.command()`.
- Registration of the same run twice under different asset ids is allowed: one mesh can be
  registered as two props.

**`ModelFrame`** (frozen, in `entities.py`) is optional on `Asset`, with default `None`, so
existing records load unchanged.

**Blender worker (§3 edit)**
- When it imports an asset whose `model_frame` is set, it first rotates the asset about Z so its
  front faces -Y, then applies the placement transform. Without a `model_frame`, import behaves
  exactly as today.
- `AssetPlacement.dimensions` stays authoritative for fitting. `nominal_dimensions_m` is a
  default the AI can copy into a placement; the worker does not use it implicitly.

### 4.5 `generate_surface_maps` (MatFuse) and the placement overlay

**Body:**
- `material_id`: safe id. New.
- `prompt`: str, 1-300 characters, not blank.
- `seed`: StrictInt, default 70707.
- `expected_version`: StrictInt == 0.

Steps 50, guidance 4.0 and 256×256 are fixed. Widen them only with measured evidence.

**Runner**
- Launch `orchestrator/adapters/matfuse/worker.py` with `settings.matfuse.python_exe`, as one
  supervised subprocess per job. Reuse the supervision pattern of the IndexTTS-2 worker:
  cancellation, deadline, kill-tree and a JSON request/result file. Do not write a third launcher
  style.
- Verify the pins before launch, from `settings.matfuse.model_dir` and `settings.matfuse.clip_dir`
  against pins copied into a pin table from `pinned-source.json`.
- The environment is offline: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
- Never pipe the child's stderr into a PowerShell error stream. Capture it to the run log (memory:
  PowerShell 5.1 stderr kills workers).

**Outputs**
- Four 256×256 PNGs. Verify their size, mode and that they decode.
- Register four Assets `"<material_id>-{diffuse,normal,roughness,specular}"`, each
  `type="texture"`, `generated=True`, `provider="matfuse"`, licence per §6.
- Save them with the `GenerationRun` in one `store.command()`.

**Overlay**
- `AssetPlacement.surface_detail: SurfaceDetail | None = None`, where
  `SurfaceDetail(normal_asset_id, roughness_asset_id, normal_strength: float = 0.35)` and the
  strength is between 0 and 1.
- When it is set, the worker plugs the normal map (OpenGL convention, Non-Color) through a
  `ShaderNodeNormalMap` at that strength into every Principled BSDF of the imported asset. It also
  plugs the roughness map (Non-Color) into Roughness, on the GLB's own UVs.
- Base colour and metallic are untouched.
- Both referenced Assets must exist with `type="texture"`; otherwise the Location is invalid
  before any build.
- A change to `surface_detail` is rebuild-relevant, like any placement change.

## 5. Settings (`platform/settings.py`)

### `[trellis]` (`TrellisSettings`, shaped like `StableAudioSettings`)

| Field | Default and rule |
|---|---|
| `enabled` | `false` |
| `comfyui_root`, `python_exe` | Paths. Required when enabled, absolute, and verified to exist (`verify_paths`). |
| `port` | `8189`, and must differ from `binaries.comfyui_port`. |
| `rembg_model_path` | Absolute. Required when enabled. |
| `required_vram_gb`, `required_ram_gb`, `required_disk_gb` | Per detail level, as a mapping `{clutter, standard, hero}`. Required when enabled; no silent default. Measured starting values: VRAM 3 / 5 / 7, RAM 6 / 8 / 11, disk 2 / 2 / 2. |
| `startup_allowance_seconds` | Unmeasured. Default 300. The implementer measures nothing; the parent measures live and amends. |
| `execution_timeout_seconds` | `1200` |

### `[matfuse]` (`MatfuseSettings`)

| Field | Default and rule |
|---|---|
| `enabled` | `false` |
| `python_exe`, `model_dir`, `clip_dir` | Required when enabled, absolute, verified. |
| `required_vram_gb`, `required_ram_gb`, `required_disk_gb` | Required when enabled. Measured starting values: VRAM 3, RAM 4, disk 0.1. |
| `execution_timeout_seconds` | `300` |

**References** use the existing image settings and reservations.

**The turntable** uses the existing Blender settings. Reservation: VRAM 1, RAM 2, disk 0.1.

**`doctor`** reports both sections: disabled, ready, or blocked with the missing piece. It does
not hash weights (the hashing cost stays in the job, as for Stable Audio).

## 6. Rights and credits

None of the licences in §1 is verified, so every generated prop output is a **publication
blocker** until the creator clears it, exactly like Stable Audio takes.

| Output | `license` | `model_or_voice_license` |
|---|---|---|
| Reference image | `"Apache-2.0"` (Z-Image checkpoint) | names the text encoder, VAE and LoRA as `"unverified"` |
| Mesh | `"unverified-generated-output"` | `"TRELLIS.2-4B GGUF (Aero-Ex, no licence published; upstream believed MIT); DINOv3 (Meta DINOv3 licence, unverified); BRIA RMBG (unverified, believed non-commercial)"` |
| Surface maps | `"unverified-generated-output"` | `"MatFuse (gvecchio, unverified); CLIP ViT-B/16 (unverified)"` |

- `reuse_scope="project"` on every output.
- `credits.py` must report each of these as a publication blocker with its reason. Add the
  licence id to the existing blocker classification; do not add a parallel mechanism.

## 7. Required verification

### Test author P
- **Reference:** the composed prompt when `prompt` is omitted; the binding generalisation leaves
  shot image requests byte-identical.
- **Graph:** the TRELLIS graph matches §1 per detail level and is validated against a recorded
  `object_info` fixture; an unknown node or input fails.
- **Pins:**
  - each weight pin and the custom-node HEAD check refuse a mismatch before launch;
  - the BRIA copy is deleted only on a matching SHA.
- **Output handling:**
  - exactly one contained GLB;
  - the GLB reader rejects bad magic, missing meshes or textures, and face counts outside 10%.
- **Registration:**
  - `register_prop` refuses a stale `turntable_sha256`, an unknown run, a run with a changed
    `mesh.glb` and an existing asset id;
  - the Asset and its `model_frame` survive reopening the store.
- **Rights:** credits list mesh and reference outputs as blockers.
- **Settings:** port collision, required reservations, and absolute paths.

### Test author M
- **MatFuse worker:**
  - the request and result contract;
  - pins refused on mismatch;
  - offline environment;
  - stderr captured;
  - four maps verified and four Assets registered atomically.
- **Turntable:** a fake Blender run produces the 2×2 sheet; the sidecar hash matches; the
  response carries the image.
- **Worker import, tested as pure planning or a fake `bpy`:**
  - `model_frame` yaw is applied before the placement;
  - no `model_frame` means unchanged behaviour;
  - `surface_detail` wiring and strength;
  - a missing or wrong-type map asset invalidates the Location.
- **Settings:** required fields and absolute paths.

### Parent (after implementation)
- A live run of each step on the reference machine.
- Then measure startup times and amend the settings, as for Stable Audio.

## 8. Guidance update

`scene_realism.md` §1 ("Generate objects from photographs, do not model them") and §8 (pipeline
safety) must name the tools in order:
1. `generate_prop_reference`, then judge the returned image.
2. `generate_prop_mesh`.
3. `render_prop_turntable`, then pick the front.
4. `register_prop`, with `nominal_dimensions_m` measured from a real-world reference size.
5. A placement with `dimensions`.
6. Optionally `generate_surface_maps` and `surface_detail`.

It keeps the existing pitfalls and adds the MatFuse decay-prompt limit.
