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
    in `git show 228533a:spikes/30_at18_found_footage/generate_trellis_sofa.py`);
  - BRIA RMBG `bria-rmbg.onnx` (SHA `5b486f08…9958`), stored at
    `%USERPROFILE%\.rembg\models\bria-rmbg\`.
- **Runtime:** a separate ComfyUI at `D:\Work\comfyui-trellis`. It has its own `.venv` (Python
  3.11.9, torch 2.8.0+cu128) and is launched by `run_trellis.bat` on port 8189.
- **Custom nodes:** `ComfyUI-Trellis2` (visualbruno), `ComfyUI-Trellis2-GGUF` (Aero-Ex) and
  `ComfyUI-GGUF` (city96, required but undocumented upstream). Install bugs are recorded in
  `git show 228533a:spikes/16_trellis_assets/TRELLIS_INSTALL_NOTES.md` (digest: spike 16 in `docs/SPIKE_FINDINGS.md`).
- **The main ComfyUI is unchanged.** It still runs with `--disable-all-custom-nodes`, and TRELLIS
  never enters it.

**Graph** (`git show 228533a:spikes/16_trellis_assets/run_trellis.py`, lines 28-65)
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
- **Host RAM reservation:** the profile owns both resource defaults. Its current
  `required_ram_gb = 0.0` is deliberately the lowest defensible value: the retained
  `prop_reference` job records include VRAM metrics but no host-RAM samples, and the
  pinned ComfyUI 0.44.0 logs only report pinned-memory capacity (about 12.7 GB) and
  DynamicVRAM, not the job's RAM peak or minimum available RAM. Model file sizes and
  pinned-memory capacity are not job RAM measurements. A positive value would risk
  blocking successful jobs at an unrecorded free-memory level.

### Recorded component licences and access

- **Z-Image files** (diffusion model, text encoder, and VAE) and the **RealGen V2 LoRA** from
  `nynxz/RealGen-V2` are Apache-2.0 and anonymously downloadable.
- **TRELLIS.2 files** from `Aero-Ex/Trellis2-GGUF` (GGUF, safetensor, and configuration files)
  are MIT and anonymously downloadable. The mirrored DINOv3 file uses Meta's custom DINOv3
  License, despite the mirror's MIT tag; the upstream
  `facebook/dinov3-vitl16-pretrain-lvd1689m` repository is gated, while the pinned mirror is
  anonymous. **BRIA RMBG-2.0** is CC BY-NC 4.0; commercial use requires an agreement with
  BRIA. Its pinned rembg release is anonymously downloadable.
- **MatFuse** files from `gvecchio/MatFuse` are MIT. For the pinned
  `sentence-transformers/clip-ViT-B-16` files, the source does not state a licence. Both
  sources are anonymously downloadable.

These component facts are recorded with the pins and are shown during setup. Recording a
component licence does not by itself establish rights in a generated output or clear it for
publication; §6 retains the output review and publication policy.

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
- `license` is the checkpoint's recorded licence, Apache-2.0. `model_or_voice_license` lists
  every pinned component and its recorded licence, including the Apache-2.0 Z-Image files and
  RealGen V2 LoRA when selected by the profile.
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
  cancellation, process-tree cleanup and a JSON request/result file. Do not write a third
  launcher style. The worker runs until completion, cancellation or process/resource failure.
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

### `[matfuse]` (`MatfuseSettings`)

| Field | Default and rule |
|---|---|
| `enabled` | `false` |
| `python_exe`, `model_dir`, `clip_dir` | Required when enabled, absolute, verified. |
| `required_vram_gb`, `required_ram_gb`, `required_disk_gb` | Required when enabled. Measured starting values: VRAM 3, RAM 4, disk 0.1. |

**References** use the existing image settings and reservations.

**The turntable** uses the existing Blender settings. Reservation: VRAM 1, RAM 2, disk 0.1.

**`doctor`** reports both sections: disabled, ready, or blocked with the missing piece. It does
not hash weights (the hashing cost stays in the job, as for Stable Audio).

## 6. Rights and credits

Component licence metadata is recorded in §1, but that alone does not determine the licence or
publication rights for generated outputs. Every generated prop output remains a **publication
blocker** until the creator clears its applicable output and source-rights requirements,
exactly like Stable Audio takes.

| Output | `license` | `model_or_voice_license` |
|---|---|---|
| Reference image | `"Apache-2.0"` (Z-Image checkpoint) | `"Z-Image INT8, Qwen 3 4B text encoder, and AE VAE (Comfy-Org, Apache-2.0); RealGen V2 LoRA (nynxz, Apache-2.0)"` |
| Mesh | `"unverified-generated-output"` | `"TRELLIS.2 GGUF, safetensor, and configuration files (Aero-Ex, MIT); DINOv3 (Meta DINOv3 License, custom); BRIA RMBG-2.0 (CC BY-NC 4.0; commercial use requires a BRIA agreement)"` |
| Surface maps | `"unverified-generated-output"` | `"MatFuse (gvecchio, MIT); CLIP ViT-B/16 (licence not stated by the source)"` |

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

## Amendment 1: pre-dispatch review adjudication (parent, 2026-12-05; binding, later wins)

A gpt-6.1-sol review raised 16 findings. The parent checked the decisive ones against the code
and accepted all 16. The resolutions follow.

### A1.1 Project-level jobs (accepts finding 1)

`Job` has no record id, and ordinary submission loads a Shot (`runner.py:364`).

**New fields**
- `AdapterRequest` gains `binding: Literal["shot", "project"] = "shot"`.
- `Job` gains `target_id: str | None = None`.

**For `binding="project"`**
- No Shot or Episode is loaded.
- `Job.shot_id` and `Job.episode_id` are `None`, and `Job.target_id` is the request's `record_id`.
- The run id propagates through `_job_run_id` as today.
- No Shot lifecycle changes or GPU/elapsed usage charge to a shot or episode; actual usage stays
  on the job record.

**New `AdapterKind`s and attempts**
- Kinds: `PROP_REFERENCE`, `PROP_MESH`, `PROP_TURNTABLE`, `SURFACE_MAPS`. All are GPU kinds.
- Retry only errors classified as transient, using the queue's bounded retry-with-backoff policy.
  Never derive retry count from elapsed time, GPU minutes or project size; validation and other
  terminal failures are not retried.

**Version checks**
- Target ids must not exist at submission, and are checked again inside the persistence command.
- A collision at persistence fails the run terminally and keeps no files.

**Schema** follows A1.16. Existing jobs and journals load unchanged.

### A1.2 TRELLIS runtime layout (accepts findings 2 and 3)

**Base directory.** Keep the fresh per-run `--base-directory` under the project (as the image
runner does, A1.9 containment).

**Inside it, before launch:**
- **`custom_nodes/`:** a verified *copy* of exactly the three approved node directories, and
  nothing else. Every file is hashed against `trellis_nodes.lock.json`, a pinned manifest of
  every file in each node directory. The implementer generates it from the reference install and
  commits it beside `profiles.py`. A missing, extra or changed file is `invalid_manifest`, and
  nothing launches. Git `HEAD` is recorded as information only; it does not establish integrity.
- **`models/`:** directory junctions or links to the verified weight directories, at the
  sub-paths the nodes use (`models/Trellis2/...` and the DINOv3 location). No custom weights path
  is resolved through `extra_model_paths`.

**Launch**
- Use the install's `ComfyUI/main.py` and `settings.trellis.python_exe`.
- Drop `--disable-all-custom-nodes`. Only the copied nodes are present to load.
- Record the install's ComfyUI version in `tool_version`.

**Readiness.** The readiness check polls the owned server while its process is alive. Each HTTP
request has its normal bounded request timeout, but startup has no total elapsed-time cutoff.

**If copying the node directories exceeds 200 MiB**, stop and report instead of junctioning them.

**Residual risk.** The `.venv`'s installed packages are not hashed. `doctor` reports the
interpreter and torch versions, and the contract records this as a known gap.

### A1.3 Caches and BRIA (accepts finding 4)

- **Caches stay in the runtime directory.** The node code writes caches beside its source,
  overrides `TRITON_CACHE_DIR` and prunes sibling caches. Because the source is the per-run copy
  (A1.2), all of that happens inside the runtime directory.
- **BRIA is staged, not cleaned up in the install.**
  - Stage a verified copy of the BRIA ONNX into `<runtime>/rembg/`.
  - Set the variable that `generate_trellis_sofa.py:362` (`git show 228533a:spikes/30_at18_found_footage/generate_trellis_sofa.py`) uses
    (`REMBG_HOME`, and `U2NET_HOME` if the installed rembg reads it) so removal uses those bytes.
  - The §4.2 deletion inside the TRELLIS install is **withdrawn**. Nothing outside the managed
    runtime directory is ever deleted.
- **After every run**, the runtime directory is removed, except the retained artifacts, which
  are copied out first.

### A1.4 One GLB validator before every import (accepts finding 5)

Factor `register_asset`'s self-contained GLB checks (`assets.py:277`: external buffer and image
URIs rejected) into a shared validator. It adds structural bounds:
- at most 256 MiB;
- at most 64 buffers and 64 images;
- chunk lengths consistent with the file size;
- plus the §4.2 mesh, texture and face-count checks.

Run it on the TRELLIS output before success, before the turntable imports it, and at
registration. Blender never imports an unvalidated GLB.

### A1.5 Mesh inputs are prop references only (accepts finding 6)

Requirements FR-16-18 keep reference research separate from production inference.

**Accepted:** `reference_asset_id` must name an Asset created by `generate_prop_reference`:
- `provider="comfyui-z-image"`, `generated=True`;
- a `completed` `GenerationRun` whose output hash equals the Asset checksum;
- the file decodes as an RGB or RGBA still of at most 4096 px per side.

**Refused:** registered reference media, uploads and sourced photographs. They need a separate
rights contract.

### A1.6 Persistence: one Asset per operation, written last-but-one (accepts finding 7)

`store.command()` serialises but does not roll back, and it cannot be nested. Every operation
now registers **at most one** Asset (A1.7). The order is:
1. Write and hash the files.
2. Save the Asset.
3. Save the `GenerationRun` as `completed` last.

Recovery mirrors audio A3.2 #2 and the TTS take recovery: the terminal path checks whether the
Asset exists. If it doesn't, the receipt is marked `failed` and the staged files are discarded.

`register_asset` gains a lower-level record primitive that runs inside the caller's command and
accepts `model_frame`. The public operation keeps its behaviour.

**Tests must cover:**
- a failure between the Asset and receipt saves;
- a failure before the Asset save;
- reopening the store afterwards.

### A1.7 MatFuse registers one material Asset (resolves findings 7 and 15)

§4.5's four texture Assets are **withdrawn**. `generate_surface_maps` registers one Asset:
- `type="material"`;
- its file is `assets/materials/<material_id>/material.json`, holding
  `{schema_version, maps: {diffuse, normal, roughness, specular}: {path, sha256}, size: 256, prompt, seed, run_id}`;
- the four PNGs sit beside it;
- `Asset.checksum` is the manifest's SHA-256, and each map's own hash is checked at use.

**Consequences**
- `SurfaceDetail` becomes `SurfaceDetail(material_asset_id, normal_strength: float = 0.35)`. It
  uses the manifest's normal and roughness maps.
- `material_id` keeps the 64-character safe-id limit, since no suffix is appended.
- Use as a room material (`PBRTextureSet`) is future work.

### A1.8 Carrying frame and maps to Blender and credits (accepts finding 8)

**Ownership** adds:
- `orchestrator/service/{compose,script_authoring,dependencies,credits}.py`;
- `orchestrator/adapters/blender/scene.py`;
- `orchestrator/domain/invalidation.py`.

**Transport**
- `AssetBinding` (`scene.py`) gains `front_yaw_deg: int | None`, plus
  `surface_detail: {normal_path, normal_sha256, roughness_path, roughness_sha256, strength} | None`.
- Composition copies both from the Asset and the placement.
- The worker verifies both map hashes before use, as it does for other bindings.
- Both fields are part of the scene fingerprint and the shared-base identity, so a saved scene
  reloads only when they match.

**Validation, dependencies and credits**
- Location creation **and** revision validate a placement's `surface_detail`: the material Asset
  must exist with `type="material"` and a valid manifest.
- Credits traverse placed model Assets and their `surface_detail` material Assets. Both are
  blockers under §6.
- Reference ancestry is recorded in `ModelFrame` (`source_reference_asset_id`) but not traversed
  by credits. The reference image never appears on screen.

### A1.9 Results come from read operations (accepts finding 9)

Submitting returns the Job (202), as for other queued operations. Two read operations are added:
- `get_prop_reference`: `GET /projects/{project_id}/props/references/{asset_id}`;
- `get_prop_turntable`: `GET /projects/{project_id}/props/turntables/{turntable_run_id}`.

**Image envelope**
- Both return descriptive JSON plus `images: [{label, mime_type, data_base64}]`.
- `Operation` gains `returns_images: bool = False`. `mcp.py` renders the envelope of any
  operation with that flag as image content, and strips the base64 from the text part.
- `sample_references` moves onto this flag, behaviour-preserving, with its tests unchanged.

The submission descriptions say to poll `pipeline_report_jobs` and then call the read operation.

**Test ownership**
- Test author P covers `get_prop_reference` and the MCP image-envelope rendering, including
  `sample_references` staying unchanged, in `tests/api/test_props_api.py`.
- Test author M covers `get_prop_turntable` in `tests/adapters/blender/test_turntable_contract.py`.

### A1.10 Attempts, cancellation and terminal state (accepts finding 10)

- **Retries:** transient errors use the queue's bounded retry-with-backoff policy; terminal
  errors and caller cancellation do not retry.
- **Cancel before dispatch:** no receipt and no files, as in audio A3.4.
- **Cancel during a run:**
  - stop the worker (owned ComfyUI shutdown, Blender or MatFuse kill-tree);
  - record a terminal `GenerationRun` `cancelled` with its log;
  - create no Asset;
  - move staged files into quarantine.
- **Cancel versus publication:** the four kinds join the take finalization boundary. Once
  persistence begins, a cancel is too late and is reported as such.
- **Carried over unchanged from the audio contract:**
  - lease retention when shutdown cannot be confirmed;
  - each invocation reports its own progress and elapsed time, with no runtime cutoff;
  - `ENOSPC` maps to `DISK_EXHAUSTED`;
  - graph link-type validation;
  - loaders name the verified basenames (A3.2 #3).

### A1.11 Immutable turntables bound to their mesh (accepts finding 11)

**Each render is its own run:**
- `turntable_run_id`, in `props/meshes/<mesh_run_id>/turntables/<turntable_run_id>/`;
- holds `turntable.png` and `turntable.json`
  `{mesh_run_id, mesh_sha256, sheet_sha256, yaw_order, camera, engine, resolution}`;
- has a `GenerationRun` with `output_hashes` for both files.

Re-rendering creates a new run and never overwrites.

**`register_prop`**
- Takes `turntable_run_id`, **replacing** `turntable_sha256`.
- Verifies that the current `mesh.glb` hash equals both the mesh run's recorded hash and the
  sidecar's `mesh_sha256`, and that the sheet hash matches.

`ModelFrame` records `turntable_run_id`, `sheet_sha256`, `source_run_id` and
`source_reference_asset_id`.

### A1.12 Facing is applied before fitting (accepts finding 12)

**Convention**
- In turntable cell θ, the object is rotated by **+θ about +Z**: right-handed, counter-clockwise
  seen from above. The camera is on -Y.
- So `front_yaw_deg=θ` means a +θ rotation turns the front toward -Y.

**Import order**
1. Rotate the imported root by +θ.
2. Compute bounds.
3. Centre and scale per `fit_mode` into `AssetPlacement.dimensions`.
4. Apply the placement transform.

The tests use an asymmetric mesh with unequal width and depth at all four yaws.

### A1.13 Prop images use their own request (accepts finding 13)

The image runner's shot binding is **not** generalised.
- Add a separate `PropImageRequest`, with paths `props/references/<asset_id>/<run_id>/`.
- The graph builder is factored so both requests share node construction.
- The shot path derives its sampler seed exactly as today, and its golden graphs are byte-identical.
- The prop path passes the caller's seed directly.

### A1.14 Supervision seams (accepts finding 14)

- **Turntable:** a distinct `TurntableRequest` through the Blender adapter's supervision, with its
  own render settings. The preview path is unchanged.
- **MatFuse:** extract IndexTTS-2's generic supervision (spawn, kill-tree, cancellation, JSON
  request/result) into a shared helper. Make that a separate structural change, with the
  IndexTTS-2 tests unchanged.
  - Request: `{prompt, seed, steps, guidance, size, out_dir, model_dir, clip_dir}`.
  - Result: `{maps: {role: path}, timings, vram_peak_mib}`.
- **Cached adapters** continue tracking each invocation separately; elapsed time is observable
  and does not limit the job.

### A1.15 Seeds

Mesh and MatFuse seeds are StrictInt from 0 to 2³¹−1, validated before any launch. (The ID-length
half of the finding is resolved by A1.7.)

### A1.16 Schema policy (accepts finding 16)

- **Precedent:** `Asset.voice_consent`.
- **New fields** are optional and default to `None`: `Asset.model_frame`,
  `AssetPlacement.surface_detail`, `Job.target_id`, `AdapterRequest.binding`. There is no
  `SCHEMA_VERSION` bump. Records without them load unchanged. Forward-reading by older builds is
  not supported, consistent with the store's policy.
- **Tests** load a legacy Asset, Location and Job without the fields, and round-trip new records.
- **Placement invalidation** keeps going through `invalidation.py:277`. A `surface_detail` change
  is a placement change.

## Amendment 2: implementation adjudication (parent, 2026-12-05; binding, later wins)

Rulings on what the fix round reported, plus one guard the implementation had loosened.

### A2.1 The shared GLB validator stays strictly self-contained

The implementation accepted `data:` URIs for buffers and images and up to 64 buffers. The
pre-existing validator rejected any URI and allowed one buffer. Loosening a guard is not
in scope, so A1.4's bounds become:
- at most **one** buffer, which must be the BIN chunk, with no `uri`;
- images only by `bufferView` with a supported `mimeType`, never by `uri`;
- the 64-image, 256 MiB, chunk-length and §4.2 mesh checks stand.

`pack_gltf` still turns a multi-file `.gltf` (including its data URIs) into this form, so
sourcing is unaffected. The TRELLIS test fixture now embeds its texture in the BIN chunk.

**Correction (2026-12-06, PR #4 review).** The premise above was wrong for generic
registration. The validator that rejected every URI was the sourcing packer's
(`adapters/assets/gltf.py`). `register_asset` on `main` accepted embedded `data:` URIs, so
routing it through this validator tightened generic registration by mistake. The shared
validator now takes `allow_data_uris`:
- off (the default) for generated props: TRELLIS output, `register_prop` and the
  turntable import keep the strict BIN-only form above;
- on for generic model registration, uploads and the Blender import gate: at most 64
  buffers, each the BIN chunk or a base64 `data:` URI, and images by bufferView or
  `data:` URI, with decoded bytes held within the 256 MiB limit and image bytes checked
  against their MIME type. External URIs are refused in both modes.

### A2.2 The sourcing fixture was malformed; its data is corrected, not its assertions

`test_polyhaven_multifile_model_is_registered_standalone_and_bindable` packed a triangle
primitive with `attributes: {}`, which the glTF 2.0 schema forbids (`minProperties: 1`). A1.4
requires the validator at registration, and it rightly rejects it. This is the one exception
to §3's "existing tests unchanged": the fixture now carries a single-triangle `POSITION`
accessor, and every assertion is as before.

### A2.3 Facing-before-fit landmarks include the fit

`test_asymmetric_mesh_facing_precedes_exact_fit_at_all_four_yaws` expected the landmark at
its centred position without the fit scale that the same test asserts on the root. The
expected landmarks now include that scale: `(1, 2, 1)`, `(-1, 2, 1)`, `(-1, -2, 1)` and
`(1, -2, 1)` for 0°, 90°, 180° and 270°. The rotation direction is unchanged, and a
clockwise rotation still fails at 90° and 270°.

### A2.4 Reference jobs reserve like `generate_media`

§5 makes the reference job use the existing image reservations. `generate_media` reserves
the profile's VRAM and no RAM or disk unless the caller supplies them, so the reference job
does the same. The API test asserts this parity. Whether image jobs should reserve RAM is a
separate question for all image jobs, not this feature.

### A2.5 Names left open, now fixed by the implementation

- **Reference payload:** the reference job's payload is a `PropReferenceRequest` wrapping
  `image_request: PropImageRequest`.
- **Shared validator:** it is `orchestrator.adapters.assets.gltf.inspect_glb(raw | Path, *,
  max_bytes, require_mesh_texture, target_face_num)`.
- **Template wording:** the product-photo template's casing is the service's.

### A2.6 Review of the implementation (gpt-6.1-sol high, 2026-12-05)

Seven findings accepted, one deferred.

1. **TRELLIS models are exposed file by file (findings 1 and 5).** Linking the whole
   `models/Trellis2` directory both exposes unverified files the loader may prefer and fails
   on the reference install, whose subdirectories are junctions into `D:\Work\trellis2-gguf`.
   The runtime's `models/Trellis2` becomes a real directory holding one link per **pinned**
   file, each pointing at that file's resolved target. Each target must be a regular file
   whose size and SHA-256 match its pin. Containment is by pin, not by directory. Every
   file the pinned loaders open is pinned: the weights, their sibling config JSONs,
   `pipeline.json` and the DINOv3 files. Nothing unpinned is visible.
2. **MatFuse captures the stop count when the job starts** (finding 2), as IndexTTS-2 does,
   so a stop delivered during preparation is honoured.
3. **Surface-map recovery is bound to its run** (finding 4). It recovers only when the
   material manifest's `run_id`, prompt and seed match the request and every map lives
   under that run's directory.
4. **Credits match each placement, not each Asset** (finding 6). Multiple placements of
   one model with different surface details are valid. Each scene object's binding must
   match one placement of that Asset, and each matched material is credited.
5. **The GLB validator checks geometry storage** (finding 7). A triangle primitive needs
   a `POSITION` attribute. Every accessor counted for faces must fit in its bufferView,
   given component type, element type, stride and offset.
6. **MatFuse disk exhaustion is classified** (finding 8). The worker exits with a
   dedicated status on `ENOSPC`, and the runner maps it to `DISK_EXHAUSTED`.

Finding 3 is resolved by the general job ownership, restart reconciliation, and
pre-completion persistence rules in
[`orchestrator/jobs/JOURNAL_CONTRACT.md`](../jobs/JOURNAL_CONTRACT.md).

### A2.7 Only runtime node files are locked and staged (live run, 2026-12-06)

The first live `doctor` stopped at A1.2's limit: the custom-node copy was 491 MB. About 280 MB
was the nodes' `.git` packs and about 230 MB was prebuilt install wheels for other platforms
and Torch builds. ComfyUI loads neither; `install.py` runs only from ComfyUI-Manager.

The lock and the staged copy now exclude `.git/` and `__pycache__/` at any depth, a top-level
`wheels/` and `example_workflows/`, and `*.pyc` (`profiles.is_trellis_node_runtime_file`).
Every other file is still locked by size and SHA-256, and an unlocked runtime file still
refuses. The copy is 5.3 MiB. The 200 MiB limit stands.

The first live mesh job refused the lock itself: two `example_workflows/` files have spaces in
their names, which the lock's path pattern rightly rejects. Those files are UI templates that
ComfyUI serves to its browser front end and never executes, so they left the lock with the
other non-runtime files; the path pattern is unchanged.

### A2.8 Live measurements and the faults they found (parent, 2026-12-06)

Measured on the reference machine (RTX 5070 Ti laptop, 12 GB), each job run alone through
the CLI:

| Job | Wall time | Notes |
|---|---|---|
| `generate_prop_reference` | 169 s and 229 s | ComfyUI started cold each time |
| `generate_prop_mesh`, `standard` | 440 s | Generation 366 s; about 25k faces |
| `generate_prop_mesh`, `hero` | 461 s | Generation 339 s; 99,901 faces, 13 MB GLB |
| `render_prop_turntable` | 16 to 17 s | |
| `generate_surface_maps` | 88 s | |

Server start, from runtime creation to listening, took 31 s (`standard`) and 75 s (`hero`).
Submission to accepted prompt took 55 s and 105 s. These historical measurements remain useful
for planning, but startup allowances are no longer configured or enforced. Peak VRAM and RAM
for TRELLIS were not captured: the job's `resource_metrics` were empty.

The live runs found three faults, each fixed with a regression test:

1. `/object_info` was read before the reference image was copied into the runtime's input
   folder, so the image-choice list did not contain it and validation refused the job. The
   copy now happens first.
2. Removing the runtime after a successful mesh raised `PermissionError`: Windows held the
   Triton `.pyd` briefly after the worker exited, and the failure discarded a completed mesh.
   Removal now retries for up to 30 s on `PermissionError`, then fails as before.
3. A prop reference job inside the service runner acquired the GPU slot twice and refused.
   ComfyUI image jobs now run inside the runner's lease (`ComfyAdapter.generate_managed`).

One `standard` mesh run was killed with its CLI process by the host's low-memory guard,
with about 15 GB of RAM free at the start. It left a `running` journal entry and a 1 GB
runtime behind. Restart reconciliation (`JOURNAL_CONTRACT.md`, Amendment 3) now handles
that case for jobs submitted by this build.
