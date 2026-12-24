# MatFuse surface-map adapter

MatFuse creates four text-conditioned, 256 × 256 RGB maps for one material. The adapter
launches one supervised worker with `settings.matfuse.python_exe`; it does not use ComfyUI.
The worker is offline, uses its own environment, and never downloads or installs model
files.

## Request and fixed sampling

Call `generate_surface_maps` with a new `material_id`, a nonblank prompt, an explicit seed
from 0 through 2³¹−1, and `expected_version = 0`. The request is text only: image, sketch
and palette conditioning use MatFuse's built-in placeholders. Sampling is fixed at 50 DDIM
steps, guidance 4.0, 256 × 256 and fp16. A job continues until the worker completes or the
AI cancels it; progress, phase, elapsed time and actual GPU use remain visible for the AI.
Transient errors use the queue's bounded retry-with-backoff policy; terminal failures do not
retry.

The adapter verifies every pinned MatFuse and CLIP file by byte size and SHA-256 before
launch. Pins are recorded in [`../comfyui/profiles.py`](../comfyui/profiles.py) from
MatFuse revision `5b8131f9559c5f35b52a5d4e49df380fa7cf3fd5` and CLIP ViT-B/16 revision
`42c4db70fce292a90130d00f1870933906461299`. The worker sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`; missing or changed files fail the job rather than being fetched.
Stdout and stderr are captured in the per-run log.

## Results and Blender use

The worker returns `diffuse`, `normal`, `roughness` and `specular` PNGs, each 256 × 256 RGB.
The adapter decodes and verifies every map. It registers **one** `type="material"` Asset,
not four texture Assets. The Asset points to
`assets/materials/<material_id>/material.json`; the manifest records each map's project-
relative path and SHA-256, the prompt, seed, size and run ID. The map files sit beside the
manifest. At use, each referenced map is checked against its recorded hash.

In a model placement, set `surface_detail` to the material ID and optional normal strength:

```json
{
  "surface_detail": {
    "material_asset_id": "cabinet-worn-paint",
    "normal_strength": 0.35
  }
}
```

The Blender worker applies the OpenGL normal map and roughness map on the GLB's own UVs.
It leaves the GLB's base colour and metallic maps untouched. Diffuse and specular are
retained in the material Asset but are not wired into this model-placement overlay. Using
the Asset as a room material is future work.

Decay prompts have a known quality limit: phrases for rust, flaking paint, stained ceramic
or wool have sometimes produced planks, bricks, stone or bark. The operation reports its
prompt; inspect the maps before assigning the material.

## Settings

MatFuse is disabled unless the operator configures absolute paths and explicit positive
VRAM, RAM and disk reservations. The listed numbers are measured starting reservations,
not guaranteed minima.

```toml
[matfuse]
enabled = false # Replace paths and reservations before enabling.
python_exe = "D:/path/to/comfyui-trellis/.venv/Scripts/python.exe"
model_dir = "D:/path/to/MatFuse"
clip_dir = "D:/path/to/clip-ViT-B-16"
required_vram_gb = 3
required_ram_gb = 4
required_disk_gb = 0.1
```

`doctor` reports configured path presence and interpreter/Torch versions without hashing
weights. The job performs full pin verification before it starts the worker.

## Rights

The MatFuse and CLIP licences are unverified. The generated material is recorded with
`license = "unverified-generated-output"` and is a publication blocker until the creator
records the rights decision. Its `reuse_scope = "project"`.
