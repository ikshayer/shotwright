"""One offline MatFuse text-only inference, launched under the configured Python."""

from __future__ import annotations

import errno
import gc
import importlib.util
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

_REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPOSITORY))

from orchestrator.platform.containment import ProjectRoot  # noqa: E402

EXIT_DISK_EXHAUSTED = errno.ENOSPC


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load pinned MatFuse module {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_component(component_type, directory: Path, dtype):
    model, info = component_type.from_pretrained(
        directory, local_files_only=True, use_safetensors=True,
        torch_dtype=dtype, output_loading_info=True,
    )
    if any(info.values()):
        raise RuntimeError(f"incomplete pinned MatFuse component load for {directory.name}")
    return model.eval()


def _build_pipeline(model_dir: Path, clip_dir: Path, device, dtype):
    import torch
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPModel, CLIPTokenizer

    encoders = _load_module("condition_encoders", model_dir / "condition_encoders.py")
    vae_module = _load_module("vae_matfuse", model_dir / "vae_matfuse.py")
    pipeline_module = _load_module("pipeline_matfuse", model_dir / "pipeline_matfuse.py")
    vae = _load_component(vae_module.MatFuseVQModel, model_dir / "vae", dtype)
    unet = _load_component(UNet2DConditionModel, model_dir / "unet", dtype)
    conditioner = _load_component(encoders.MultiConditionEncoder, model_dir / "condition_encoder", dtype)
    scheduler = DDIMScheduler.from_pretrained(model_dir / "scheduler", local_files_only=True)
    clip = CLIPModel.from_pretrained(
        clip_dir, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32,
    ).eval()
    tokenizer = CLIPTokenizer.from_pretrained(clip_dir, local_files_only=True)
    image_preprocessor = encoders.CLIPImageEncoder()
    if (clip.config.projection_dim != 512 or clip.config.vision_config.patch_size != 16
            or clip.config.text_config.max_position_embeddings != 77):
        raise RuntimeError("pinned CLIP snapshot is not the expected ViT-B/16 conditioning model")

    class ImageProjection(torch.nn.Module):
        def forward(self, pixels):
            prepared = image_preprocessor.preprocess(pixels.to("cpu", dtype=torch.float32))
            output = clip.get_image_features(pixel_values=prepared, return_dict=True)
            features = _projected(output, pixels.shape[0])
            norm = torch.linalg.vector_norm(features, dim=-1, keepdim=True)
            if not torch.all(norm > 0):
                raise RuntimeError("pinned CLIP image projection has a zero norm")
            return (features / norm).unsqueeze(1).to(pixels.device)

    class TextProjection(torch.nn.Module):
        def forward(self, text):
            texts = [text] if isinstance(text, str) else text
            encoded = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
            output = clip.get_text_features(**encoded, return_dict=True)
            return _projected(output, len(texts))

    def _projected(output, batch_size: int):
        features = output if isinstance(output, torch.Tensor) else output.pooler_output
        if features.shape != (batch_size, 512) or not torch.isfinite(features).all():
            raise RuntimeError("pinned CLIP projection returned invalid conditioning features")
        return features.float()

    conditioner.clip_image_encoder = ImageProjection().eval()
    conditioner.clip_text_encoder = TextProjection().eval()
    pipeline = pipeline_module.MatFusePipeline(
        vae=vae, unet=unet, scheduler=scheduler, condition_encoder=conditioner,
    ).to(device)
    return pipeline


def _safe_request(path: Path) -> dict[str, Any]:
    root = ProjectRoot(Path.cwd())
    try:
        relative = path.resolve(strict=True).relative_to(root.path.resolve()).as_posix()
    except (OSError, ValueError) as exc:
        raise ValueError("MatFuse request file must be inside the project root") from exc
    request = json.loads(root.read_text(relative, encoding="utf-8"))
    required = {"prompt", "seed", "steps", "guidance", "size", "out_dir", "model_dir", "clip_dir"}
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError("MatFuse request must contain the declared fields only")
    if (not isinstance(request["prompt"], str) or not request["prompt"].strip()
            or type(request["seed"]) is not int or not 0 <= request["seed"] <= 2**31 - 1
            or request["steps"] != 50 or request["guidance"] != 4.0 or request["size"] != 256):
        raise ValueError("MatFuse request values do not match the supported fixed sampling contract")
    return request


def run(request_path: Path) -> None:
    import torch

    root = ProjectRoot(Path.cwd())
    request = _safe_request(request_path)
    out_dir = request["out_dir"]
    root.make_dir(out_dir)
    model_dir = Path(request["model_dir"]).resolve(strict=True)
    clip_dir = Path(request["clip_dir"]).resolve(strict=True)
    if not model_dir.is_dir() or not clip_dir.is_dir():
        raise ValueError("configured pinned MatFuse model directories are missing")
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_NO_INDEX": "1",
    })
    cache_dir = root.make_dir(f"{out_dir}/cache")
    temp_dir = root.make_dir(f"{out_dir}/temp")
    os.environ.update({
        "HF_HOME": str(cache_dir / "hf"), "TORCH_HOME": str(cache_dir / "torch"),
        "CUDA_CACHE_PATH": str(cache_dir / "cuda"), "XDG_CACHE_HOME": str(cache_dir),
        "TEMP": str(temp_dir), "TMP": str(temp_dir), "TMPDIR": str(temp_dir),
    })
    device = torch.device("cuda:0")
    dtype = torch.float16
    started = time.monotonic()
    # The allocator statistics need an initialised CUDA context; torch starts it lazily.
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.monotonic()
    pipeline = _build_pipeline(model_dir, clip_dir, device, dtype)
    load_seconds = time.monotonic() - load_started
    generation_started = time.monotonic()
    output = pipeline(
        text=request["prompt"], height=256, width=256, num_images_per_prompt=1,
        guidance_scale=4.0, num_inference_steps=50,
        generator=torch.Generator(device=device).manual_seed(request["seed"]),
        output_type="pil",
    )
    generation_seconds = time.monotonic() - generation_started
    maps: dict[str, str] = {}
    for role in ("diffuse", "normal", "roughness", "specular"):
        images = output.get(role)
        if not isinstance(images, list) or len(images) != 1:
            raise RuntimeError(f"MatFuse returned invalid {role} image count")
        image = images[0]
        if image.size != (256, 256) or image.mode != "RGB":
            raise RuntimeError(f"MatFuse returned invalid {role} image dimensions or mode")
        stream = BytesIO()
        image.save(stream, format="PNG")
        data = stream.getvalue()
        relative = f"{out_dir}/{role}.png"
        root.write_bytes(relative, data)
        maps[role] = relative
    result = {
        "maps": maps,
        "timings": {
            "load_seconds": load_seconds,
            "generation_seconds": generation_seconds,
            "wall_seconds": time.monotonic() - started,
        },
        "vram_peak_mib": float(torch.cuda.max_memory_reserved(device) / (1024**2)),
    }
    root.write_text(f"{out_dir}/result.json", json.dumps(result, sort_keys=True, indent=2) + "\n")
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit("usage: worker.py REQUEST.json")
    try:
        run(Path(args[0]))
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        print(f"MatFuse worker ran out of disk space (ENOSPC): {exc}", file=sys.stderr)
        return EXIT_DISK_EXHAUSTED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
