"""Pinned local model profiles for ComfyUI still-image generation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict

from orchestrator.platform.settings import ProfileName

from .workflow import ImageRequest, ModelPin

DEFAULT_PROFILE: ProfileName = "z_image_realgen"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PinSpec(_Frozen):
    role: Literal["diffusion", "text_encoder", "vae", "lora", "checkpoint"]
    category: Literal["diffusion_models", "text_encoders", "vae", "loras", "checkpoints"]
    file_name: str
    sha256: str
    source: str
    license_id: str
    bytes: int | None = None
    access: Literal["anonymous", "huggingface_token"] = "anonymous"


class ModelProfile(_Frozen):
    name: ProfileName
    family: Literal["z_image"]
    pins: tuple[PinSpec, ...]
    steps: int
    lora_strength: float | None
    required_vram_gb: float
    required_ram_gb: float
    summary: str


@dataclass(frozen=True, slots=True)
class ArtifactPin:
    """Pinned file identity for non-image ComfyUI and subprocess adapters."""

    path: str
    sha256: str
    bytes: int
    source: str
    license_id: str = "MIT"
    access: Literal["anonymous", "huggingface_token"] = "anonymous"


@dataclass(frozen=True, slots=True)
class LicenseTerms:
    """User-facing licence details and stable non-interactive acceptance id."""

    acceptance_id: str
    display_name: str
    summary: str


LICENSE_TERMS: Mapping[str, LicenseTerms] = MappingProxyType({
    "Apache-2.0": LicenseTerms("apache-2.0", "Apache-2.0", "Apache License 2.0."),
    "Stability AI Community License": LicenseTerms(
        "stability-ai-community-license",
        "Stability AI Community License",
        "Registration is required; commercial use is free below USD 1M annual revenue, and the user owns outputs.",
    ),
    "MIT": LicenseTerms("mit", "MIT License", "MIT License."),
    "Meta DINOv3 License (custom)": LicenseTerms(
        "dinov3-meta-custom",
        "Meta DINOv3 License (custom)",
        "Custom Meta DINOv3 licence applies despite the MIT-tagged mirror; the upstream facebook/dinov3-vitl16-pretrain-lvd1689m repository is gated.",
    ),
    "CC BY-NC 4.0": LicenseTerms(
        "bria-cc-by-nc-4.0",
        "CC BY-NC 4.0",
        "Non-commercial use only; commercial use requires an agreement with BRIA.",
    ),
    "licence not stated by the source": LicenseTerms(
        "licence-not-stated",
        "Licence not stated by the source",
        "The source does not state a licence for these files.",
    ),
})


TRELLIS_GGUF_SOURCE = "https://huggingface.co/Aero-Ex/Trellis2-GGUF"
TRELLIS_GGUF_REVISION = "edf81aef93af0823ac8721da3c9cd3c52d539f87"


def _huggingface_pin(
    repository: str,
    revision: str,
    path: str,
    size: int,
    sha256: str,
    *,
    source_path: str | None = None,
    license_id: str = "MIT",
    access: Literal["anonymous", "huggingface_token"] = "anonymous",
) -> ArtifactPin:
    return ArtifactPin(
        path=path,
        sha256=sha256,
        bytes=size,
        source=f"https://huggingface.co/{repository}/resolve/{revision}/{source_path or path}",
        license_id=license_id,
        access=access,
    )


def _trellis_gguf_pin(path: str, size: int, sha256: str) -> ArtifactPin:
    return _huggingface_pin(
        "Aero-Ex/Trellis2-GGUF", TRELLIS_GGUF_REVISION, path, size, sha256
    )


TRELLIS_GGUF_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    "refiner/ss_flow_img_dit_1_3B_64_bf16_Q8_0.gguf": _trellis_gguf_pin(
        "refiner/ss_flow_img_dit_1_3B_64_bf16_Q8_0.gguf", 1_425_960_128,
        "77fe692f2361b82dadcdad202b41118ba5cee18dbd7b4b44900e15bb01f0d88e",
    ),
    "shape/slat_flow_img2shape_dit_1_3B_1024_bf16_Q8_0.gguf": _trellis_gguf_pin(
        "shape/slat_flow_img2shape_dit_1_3B_1024_bf16_Q8_0.gguf", 1_426_255_136,
        "6e93d61b657aa2e33c259ec519f993be9d37297499875b78c137c7b954074fa3",
    ),
    "shape/slat_flow_img2shape_dit_1_3B_512_bf16_Q8_0.gguf": _trellis_gguf_pin(
        "shape/slat_flow_img2shape_dit_1_3B_512_bf16_Q8_0.gguf", 1_426_255_136,
        "b4ff432308ef886927b54ad2a42b61126e804f2dd9f3bfa2dfba5a43dc9569db",
    ),
    "texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_Q8_0.gguf": _trellis_gguf_pin(
        "texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_Q8_0.gguf", 1_426_451_744,
        "9534022bef479385757b060509260f8583a468a0bdb943ac10deb87984f2c582",
    ),
    "texture/slat_flow_imgshape2tex_dit_1_3B_512_bf16_Q8_0.gguf": _trellis_gguf_pin(
        "texture/slat_flow_imgshape2tex_dit_1_3B_512_bf16_Q8_0.gguf", 1_426_451_744,
        "ed803025b96c609db6dbbf65ab3cc676d3fedab3cdc6231e67a3e085e5f421f0",
    ),
})

TRELLIS_SAFETENSOR_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors": _huggingface_pin(
        "Aero-Ex/Trellis2-GGUF", TRELLIS_GGUF_REVISION,
        "decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors", 147_591_972,
        "1c76d4a40519aa2d711cc263a8404105231ac26db31d946bed48b84fee79009a",
    ),
    "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors": _huggingface_pin(
        "Aero-Ex/Trellis2-GGUF", TRELLIS_GGUF_REVISION,
        "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors", 948_490_494,
        "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    ),
    "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors": _huggingface_pin(
        "Aero-Ex/Trellis2-GGUF", TRELLIS_GGUF_REVISION,
        "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors", 948_458_812,
        "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
    ),
    "encoders/shape_enc_next_dc_f16c32_fp16.safetensors": _huggingface_pin(
        "Aero-Ex/Trellis2-GGUF", TRELLIS_GGUF_REVISION,
        "encoders/shape_enc_next_dc_f16c32_fp16.safetensors", 708_797_208,
        "f37c5ff5b983b68e9946060000f09bc131f3e84318a2c8b7430a81e4b4636c41",
    ),
})

TRELLIS_WEIGHT_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    **TRELLIS_GGUF_PINS,
    **TRELLIS_SAFETENSOR_PINS,
})

TRELLIS_DINO_INSTALLED_PATH = "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/model.safetensors"
TRELLIS_DINO_PIN = ArtifactPin(
    path=TRELLIS_DINO_INSTALLED_PATH,
    sha256="dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
    bytes=1_212_559_808,
    source=(
        f"{TRELLIS_GGUF_SOURCE}/resolve/{TRELLIS_GGUF_REVISION}/"
        "Vision/dinov3-vitl16-pretrain-lvd1689m.safetensors"
    ),
    license_id="Meta DINOv3 License (custom)",
)


def _trellis_dino_metadata_pin(path: str, size: int, sha256: str) -> ArtifactPin:
    source_path = path.removeprefix("dinov3/")
    return ArtifactPin(
        path=path,
        sha256=sha256,
        bytes=size,
        source=(
            "https://huggingface.co/Aero-Ex/Dinov3/resolve/main/"
            f"{source_path}"
        ),
        license_id="Meta DINOv3 License (custom)",
    )


# These are the non-weight files opened by the pinned TRELLIS.2 GGUF and DINOv3
# loaders. The JSON sidecars are resolved beside each model weight; pinning only the
# weight files would let unreviewed loader configuration enter the runtime.
TRELLIS_CONFIG_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    "pipeline.json": _trellis_gguf_pin(
        "pipeline.json", 4_186,
        "222c359ab1ed9bc6735a640a34f95d47f8681b9bc4aaa101bfb80274676253c6",
    ),
    "decoders/Stage1/ss_dec_conv3d_16l8_fp16.json": _trellis_gguf_pin(
        "decoders/Stage1/ss_dec_conv3d_16l8_fp16.json", 245,
        "646781293f1cda74720de85d1cef50a957fb4aebd9a4bd014e454e32f2330ac5",
    ),
    "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.json": _trellis_gguf_pin(
        "decoders/Stage2/shape_dec_next_dc_f16c32_fp16.json", 678,
        "5f1b856dffce79466fb18f5f0eefc08f08c673b24b3c05b20359c0b6d318a209",
    ),
    "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.json": _trellis_gguf_pin(
        "decoders/Stage2/tex_dec_next_dc_f16c32_fp16.json", 705,
        "22074e4ab5b28e2b72d33a3fe61bf416134b89e12d0fc5c729f37da75da0c4d1",
    ),
    "encoders/shape_enc_next_dc_f16c32_fp16.json": _trellis_gguf_pin(
        "encoders/shape_enc_next_dc_f16c32_fp16.json", 653,
        "5a960a5c419d70f8d4a7a6b6e52ae689cd948c88bd7ed92346adfbf82cd12007",
    ),
    "refiner/ss_flow_img_dit_1_3B_64_bf16.json": _trellis_gguf_pin(
        "refiner/ss_flow_img_dit_1_3B_64_bf16.json", 467,
        "6cdfb636854f60ffcadd8c49244169cd449f34c5ccdb55b5ff7c04678f9c399e",
    ),
    "shape/slat_flow_img2shape_dit_1_3B_512_bf16.json": _trellis_gguf_pin(
        "shape/slat_flow_img2shape_dit_1_3B_512_bf16.json", 458,
        "ddbd7a1d34ce9a8e7af2f6ef9ae686d9ab49f69e62dacb98d8409b511cdbd5e2",
    ),
    "shape/slat_flow_img2shape_dit_1_3B_1024_bf16.json": _trellis_gguf_pin(
        "shape/slat_flow_img2shape_dit_1_3B_1024_bf16.json", 458,
        "7ebd6d367393f52fee9e92c2b3d727a9026a338549c6a6fa84c7ea122140ffdd",
    ),
    "texture/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json": _trellis_gguf_pin(
        "texture/slat_flow_imgshape2tex_dit_1_3B_512_bf16.json", 458,
        "3093796257a62f838d2e5578ac4580ca3b7d88d10b87d348065d3fdfcc4c2077",
    ),
    "texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json": _trellis_gguf_pin(
        "texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.json", 458,
        "31f4fdad9974930e5e9324ac9dfb6ef7de6b30cea51854ba515ef827a8d353b2",
    ),
    "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/config.json": _trellis_dino_metadata_pin(
        "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/config.json", 745,
        "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
    ),
    "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/preprocessor_config.json": _trellis_dino_metadata_pin(
        "dinov3/facebook/dinov3-vitl16-pretrain-lvd1689m/preprocessor_config.json", 585,
        "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7",
    ),
})

TRELLIS_BRIA_PIN = ArtifactPin(
    path="bria-rmbg.onnx",
    sha256="5b486f08200f513f460da46dd701db5fbb47d79b4be4b708a19444bcd4e79958",
    bytes=1_024_331_469,
    source="https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx",
    license_id="CC BY-NC 4.0",
)

TRELLIS_CUSTOM_NODE_NAMES = (
    "ComfyUI-Trellis2",
    "ComfyUI-Trellis2-GGUF",
    "ComfyUI-GGUF",
)
TRELLIS_CUSTOM_NODE_GIT_HEADS: Mapping[str, str] = MappingProxyType({
    "ComfyUI-Trellis2": "b0e84c0f29857a444e8bcb5b9be2ea218e96efd0",
    "ComfyUI-Trellis2-GGUF": "b3b9e951874c5fb5c936566c93b908299be08b2c",
    "ComfyUI-GGUF": "6ea2651e7df66d7585f6ffee804b20e92fb38b8a",
})
TRELLIS_CUSTOM_NODE_LOCK_PATH = Path(__file__).with_name("trellis_nodes.lock.json")
# Never loaded by ComfyUI's API execution: version-control data, bytecode caches, the
# install-time wheel bundles and the UI's example workflows. They are neither locked nor
# staged (Amendment 2, A2.7).
_TRELLIS_NODE_NON_RUNTIME_PARTS = frozenset({".git", "__pycache__"})
_TRELLIS_NODE_NON_RUNTIME_TOP = frozenset({"wheels", "example_workflows"})


def is_trellis_node_runtime_file(relative: str) -> bool:
    """Whether a custom-node file, relative to its node directory, is locked and staged."""
    parts = relative.split("/")
    return (
        parts[0] not in _TRELLIS_NODE_NON_RUNTIME_TOP
        and not _TRELLIS_NODE_NON_RUNTIME_PARTS.intersection(parts)
        and not relative.endswith(".pyc")
    )

MATFUSE_REPOSITORY = "gvecchio/MatFuse"
MATFUSE_REVISION = "5b8131f9559c5f35b52a5d4e49df380fa7cf3fd5"


def _matfuse_pin(path: str, size: int, sha256: str) -> ArtifactPin:
    return _huggingface_pin(
        MATFUSE_REPOSITORY, MATFUSE_REVISION, path, size, sha256, license_id="MIT"
    )


MATFUSE_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    "condition_encoder/diffusion_pytorch_model.safetensors": _matfuse_pin(
        "condition_encoder/diffusion_pytorch_model.safetensors", 2_230_464,
        "1bf932008656551c46a064549570965c19c48539c9e6d5a54c2a40a6414518cb",
    ),
    "unet/diffusion_pytorch_model.safetensors": _matfuse_pin(
        "unet/diffusion_pytorch_model.safetensors", 1_580_197_816,
        "de0fd0026e9621a105c46aea51a671dae90b5e1233ddf0c4e26a54eb0097e3d1",
    ),
    "vae/diffusion_pytorch_model.safetensors": _matfuse_pin(
        "vae/diffusion_pytorch_model.safetensors", 528_848_272,
        "ad0962b5d9ad812c2ee8fe146e28ee73bba4382be388cc6703e3b4bb6ce6d06b",
    ),
    "condition_encoder/config.json": _matfuse_pin(
        "condition_encoder/config.json", 349,
        "8601de1b1a73be50bc2226ee3de436c258acfde1c8467f18686865caf7c05781",
    ),
    "condition_encoders.py": _matfuse_pin(
        "condition_encoders.py", 14_865,
        "8486eedd468ac57b2b634327360111646265ae4b77dbf48af4c7bb3f54cc66e5",
    ),
    "model_index.json": _matfuse_pin(
        "model_index.json", 388,
        "be9e191905729c53dbee9675fc653a8e0dc1d34c1d7bc0c2f516f7688c8906df",
    ),
    "pipeline_matfuse.py": _matfuse_pin(
        "pipeline_matfuse.py", 21_569,
        "854150ce859ac60d59826aac00daf73af8a286afd5fa20aa3ee4b106a96d2105",
    ),
    "scheduler/scheduler_config.json": _matfuse_pin(
        "scheduler/scheduler_config.json", 521,
        "07e9594f10516fbedd2ef8dfb08fed6fe0bb7e9d063878e435305745efe4cf30",
    ),
    "unet/config.json": _matfuse_pin(
        "unet/config.json", 1_809,
        "64ebcc286f7d92e678a001f8ecc16d4542ba53574d2341c4e96c21cfe10532cf",
    ),
    "vae/config.json": _matfuse_pin(
        "vae/config.json", 366,
        "a6cac9113d3116b90d68457727290a9b0a135350e6e1ab8d13e2f2b62fa8fbc6",
    ),
    "vae_matfuse.py": _matfuse_pin(
        "vae_matfuse.py", 19_373,
        "2aff66b05ace3824c749b0ea3c9ed1c5bac6541077d29202c2a0e23c150cd7c1",
    ),
})

MATFUSE_CLIP_REPOSITORY = "sentence-transformers/clip-ViT-B-16"
MATFUSE_CLIP_REVISION = "42c4db70fce292a90130d00f1870933906461299"


def _matfuse_clip_pin(path: str, size: int, sha256: str) -> ArtifactPin:
    return _huggingface_pin(
        MATFUSE_CLIP_REPOSITORY, MATFUSE_CLIP_REVISION, path, size, sha256,
        source_path=f"0_CLIPModel/{path}",
        license_id="licence not stated by the source",
    )


MATFUSE_CLIP_PINS: Mapping[str, ArtifactPin] = MappingProxyType({
    "config.json": _matfuse_clip_pin(
        "config.json", 4_307,
        "a468260d644a3e661dc382c18ffe6d6fdbafdc19933657bb61f299de77a3c9e5",
    ),
    "merges.txt": _matfuse_clip_pin(
        "merges.txt", 524_657,
        "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    ),
    "model.safetensors": _matfuse_clip_pin(
        "model.safetensors", 598_532_764,
        "846bf12e84b91c2a65b44833a915241443b39356f1000ac1345c61d7bf8a209e",
    ),
    "preprocessor_config.json": _matfuse_clip_pin(
        "preprocessor_config.json", 354,
        "20882a3f366cf91fe2e567ccd9520659ef701dfe2228aff23289c10cf4274676",
    ),
    "special_tokens_map.json": _matfuse_clip_pin(
        "special_tokens_map.json", 389,
        "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
    ),
    "tokenizer.json": _matfuse_clip_pin(
        "tokenizer.json", 2_224_003,
        "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    ),
    "tokenizer_config.json": _matfuse_clip_pin(
        "tokenizer_config.json", 732,
        "3d427e1d52fa8b424ac20e620b202e3c3dd7007df33f313e07c66ca22bbdc0f5",
    ),
    "vocab.json": _matfuse_clip_pin(
        "vocab.json", 862_328,
        "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    ),
})


STABLE_AUDIO_PINS = (
    PinSpec(
        role="checkpoint",
        category="checkpoints",
        file_name="stable_audio_3_medium.safetensors",
        sha256="48d9c65e290e7bcd5194e0633bfc2424a59ee9683f5c2d58762d997b7d8ce0b5",
        bytes=9_222_116_660,
        source=(
            "https://huggingface.co/Comfy-Org/stable-audio/blob/"
            "75aad8836271cb5a5123fb58304fae5d3bb4b0f9/checkpoints/stable_audio_3_medium.safetensors"
        ),
        license_id="Stability AI Community License",
        access="huggingface_token",
    ),
    PinSpec(
        role="text_encoder",
        category="text_encoders",
        file_name="t5gemma_b_b_ul2.safetensors",
        sha256="1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e",
        bytes=1_187_264_003,
        source=(
            "https://huggingface.co/Comfy-Org/stable-audio/blob/"
            "75aad8836271cb5a5123fb58304fae5d3bb4b0f9/text_encoders/t5gemma_b_b_ul2.safetensors"
        ),
        license_id="Stability AI Community License",
        access="huggingface_token",
    ),
)


_Z_IMAGE_PINS = (
    PinSpec(
        role="diffusion", category="diffusion_models",
        file_name="z_image_int8_convrot.safetensors",
        sha256="eb2b470694fbd9778f15efd309000ea0091312c018c10a352c120b1da9bf4279",
        bytes=6_201_001_296,
        source="https://huggingface.co/Comfy-Org/Z-Image/blob/eaf9ea44e47ed9778f02d8c92efdc398b6cccea3/split_files/diffusion_models/z_image_int8_convrot.safetensors",
        license_id="Apache-2.0",
    ),
    PinSpec(
        role="text_encoder", category="text_encoders", file_name="qwen_3_4b.safetensors",
        sha256="6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
        bytes=8_044_982_048,
        source="https://huggingface.co/Comfy-Org/Z-Image/blob/eaf9ea44e47ed9778f02d8c92efdc398b6cccea3/split_files/text_encoders/qwen_3_4b.safetensors",
        license_id="Apache-2.0",
    ),
    PinSpec(
        role="vae", category="vae", file_name="ae.safetensors",
        sha256="afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38",
        bytes=335_304_388,
        source="https://huggingface.co/Comfy-Org/Z-Image/blob/eaf9ea44e47ed9778f02d8c92efdc398b6cccea3/split_files/vae/ae.safetensors",
        license_id="Apache-2.0",
    ),
)

PROFILES: Mapping[ProfileName, ModelProfile] = MappingProxyType({
    "z_image": ModelProfile(
        name="z_image",
        family="z_image",
        steps=25,
        lora_strength=None,
        required_vram_gb=7.5,
        required_ram_gb=3.0,
        summary="Z-Image Base, 25 steps.",
        pins=_Z_IMAGE_PINS,
    ),
    "z_image_realgen": ModelProfile(
        name="z_image_realgen",
        family="z_image",
        steps=25,
        lora_strength=0.6,
        required_vram_gb=7.5,
        required_ram_gb=3.0,
        summary="Z-Image Base + RealGen V2 at 0.6, 25 steps.",
        pins=_Z_IMAGE_PINS + (
            PinSpec(
                role="lora", category="loras", file_name="realgen_v2.safetensors",
                sha256="c50a3437f85592512f92a2f956d699c6fc524e2b05cc77a05dc47a3057133973",
                bytes=317_598_656,
                source="https://huggingface.co/nynxz/RealGen-V2/blob/ebf1c59d130a438153a675fb4a7125b2b06e7dcf/realgen_v2.safetensors",
                license_id="Apache-2.0",
            ),
        ),
    ),
})


def compose_image_request(
    *,
    profile: ProfileName,
    weights_dir: Path,
    shot_id: str,
    shot_version: int,
    degrade_seed: int,
    run_id: str,
    prompt: str,
    width: int | None = None,
    height: int | None = None,
) -> ImageRequest:
    """Compose a request from pinned profile metadata without reading any files."""
    try:
        selected = PROFILES[profile]
    except (KeyError, TypeError) as exc:
        valid = ", ".join(PROFILES)
        raise ValueError(f"unknown profile {profile!r}; valid profiles: {valid}") from exc

    pins = tuple(
        ModelPin(
            role=pin.role,
            path=weights_dir / pin.category / pin.file_name,
            sha256=pin.sha256,
            source=pin.source,
            license_id=pin.license_id,
        )
        for pin in selected.pins
    )
    values: dict[str, object] = {
        "shot_id": shot_id,
        "shot_version": shot_version,
        "degrade_seed": degrade_seed,
        "run_id": run_id,
        "prompt": prompt,
        "models": pins,
        "family": selected.family,
        "steps": selected.steps,
        "lora_strength": selected.lora_strength,
    }
    if width is not None:
        values["width"] = width
    if height is not None:
        values["height"] = height
    return ImageRequest.model_validate(values)
