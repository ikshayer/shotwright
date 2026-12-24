"""Register project-local assets and verify geometry assets before import."""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from orchestrator.adapters.assets.gltf import GltfError, MAX_GLB_BYTES, inspect_glb
from orchestrator.domain.entities import Asset, ModelFrame, ModelGeometry, TextureMetadata, VoiceConsent
from orchestrator.platform.containment import (
    MediaKind,
    ProjectRoot,
    UploadLimits,
    UploadRejected,
    sanitize_filename,
    validate_upload,
)
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict


class AssetRegistrationInvalid(ValueError):
    """A local asset registration request lacks valid format or provenance."""


_ASSET_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ASSET_TYPES_BY_MEDIA_KIND: dict[MediaKind, frozenset[str]] = {
    "model": frozenset({"model"}),
    "image": frozenset({"texture", "hdri", "reference", "image"}),
    "video": frozenset({"reference", "video"}),
    "audio": frozenset({"voice", "audio"}),
}
_STORAGE_DIRECTORY_BY_TYPE: dict[str, str] = {
    "texture": "assets/textures",
    "hdri": "assets/hdris",
}
_STORAGE_DIRECTORY_BY_MEDIA_KIND: dict[MediaKind, str] = {"audio": "assets/audio"}
_DEFAULT_STORAGE_DIRECTORY = "assets/models"


def register_asset(
    store: ProjectStore,
    source: Path | BinaryIO,
    *,
    filename: str,
    asset_id: str | None = None,
    asset_type: str | None = None,
    generated: bool = False,
    source_url: str | None = None,
    provider: str | None = None,
    license: str | None = None,
    model_or_voice_license: str | None = None,
    attribution: str | None = None,
    attribution_surface_required: bool = False,
    reuse_scope: str = "project",
    expected_version: int = 0,
    voice_consent: VoiceConsent | None = None,
    voice_consent_basis: str | None = None,
    model_geometry: ModelGeometry | None = None,
) -> Asset:
    """Copy one permitted upload into the project and append its provenance record.

    ``source`` is either a local path (CLI) or a seekable, already-spooled upload
    stream (HTTP). The asset bytes and JSON record are both written through the
    project's single containment helper.
    """
    if type(expected_version) is not int or expected_version != 0:
        raise AssetRegistrationInvalid("a new asset requires expected_version=0")
    if asset_type is not None and not asset_type.strip():
        raise AssetRegistrationInvalid("asset type must not be empty")
    if not reuse_scope.strip():
        raise AssetRegistrationInvalid("reuse_scope must not be empty")

    media_kind = validate_asset_source(
        source,
        filename=filename,
        license=license,
        source_url=source_url,
        generated=generated,
        voice_consent=voice_consent,
    )
    # An omitted type is derived from the bytes rather than guessed: every media
    # kind's own name is a member of its permitted set, so derivation never
    # produces a type the check below would reject.
    declared_type = asset_type.strip() if asset_type is not None else media_kind
    if declared_type not in _ASSET_TYPES_BY_MEDIA_KIND[media_kind]:
        raise AssetRegistrationInvalid(
            f"declared asset type {declared_type!r} is incompatible with detected media kind "
            f"{media_kind!r}"
        )
    clean_basis = _validate_voice_consent(
        declared_type, voice_consent, voice_consent_basis
    )
    clean_license = license.strip() if isinstance(license, str) else ""
    clean_source_url = source_url.strip() if isinstance(source_url, str) else ""
    selected_id = asset_id or uuid.uuid4().hex
    if not _ASSET_ID.fullmatch(selected_id):
        raise AssetRegistrationInvalid("asset_id must match [A-Za-z0-9_-]{1,64}")
    clean_filename = sanitize_filename(filename)
    storage = _STORAGE_DIRECTORY_BY_TYPE.get(
        declared_type,
        _STORAGE_DIRECTORY_BY_MEDIA_KIND.get(media_kind, _DEFAULT_STORAGE_DIRECTORY),
    )
    relative_path = f"{storage}/{selected_id}/{clean_filename}"
    root = store._root

    with _open_source(source) as stream, store.command():
        _require_new_asset(store, selected_id, expected_version)
        if root.resolve(relative_path).exists():
            raise AssetRegistrationInvalid(
                f"asset destination already exists without a registry record: {relative_path}"
            )
        stream.seek(0)
        root.write_stream(relative_path, stream)
        return register_asset_record(
            store,
            file_path=relative_path,
            asset_id=selected_id,
            asset_type=declared_type,
            generated=generated,
            source_url=clean_source_url or None,
            provider=provider,
            license=clean_license,
            model_or_voice_license=model_or_voice_license,
            attribution=attribution,
            attribution_surface_required=attribution_surface_required,
            reuse_scope=reuse_scope,
            expected_version=expected_version,
            voice_consent=voice_consent,
            voice_consent_basis=clean_basis,
            model_geometry=model_geometry,
        )


def register_asset_record(
    store: ProjectStore,
    *,
    file_path: str,
    asset_id: str,
    asset_type: str,
    generated: bool,
    license: str,
    provider: str | None = None,
    source_url: str | None = None,
    model_or_voice_license: str | None = None,
    attribution: str | None = None,
    attribution_surface_required: bool = False,
    reuse_scope: str = "project",
    expected_version: int = 0,
    expected_checksum: str | None = None,
    model_frame: ModelFrame | None = None,
    model_geometry: ModelGeometry | None = None,
    texture_metadata: TextureMetadata | None = None,
    voice_consent: VoiceConsent | None = None,
    voice_consent_basis: str | None = None,
) -> Asset:
    """Record an already staged, contained asset inside the caller's command.

    The caller writes ``file_path`` through ``ProjectRoot`` before calling this
    primitive. It rechecks the path, checksum and id while the existing
    ``store.command()`` is active, then saves only the Asset record. It never opens
    another command, which lets a service persist the Asset and its receipt in a
    deliberate order.
    """
    if type(expected_version) is not int or expected_version != 0:
        raise AssetRegistrationInvalid("a new asset requires expected_version=0")
    if not _ASSET_ID.fullmatch(asset_id):
        raise AssetRegistrationInvalid("asset_id must match [A-Za-z0-9_-]{1,64}")
    if not isinstance(asset_type, str) or not asset_type.strip():
        raise AssetRegistrationInvalid("asset type must not be empty")
    if type(generated) is not bool:
        raise AssetRegistrationInvalid("generated must be a boolean")
    clean_type = asset_type.strip()
    clean_license = license.strip() if isinstance(license, str) else ""
    clean_source_url = source_url.strip() if isinstance(source_url, str) else ""
    clean_provider = provider.strip() if isinstance(provider, str) else ""
    clean_model_license = (
        model_or_voice_license.strip()
        if isinstance(model_or_voice_license, str)
        else ""
    )
    clean_attribution = attribution.strip() if isinstance(attribution, str) else ""
    clean_scope = reuse_scope.strip() if isinstance(reuse_scope, str) else ""
    if not clean_license:
        raise AssetRegistrationInvalid("license is required to record the asset's reuse right")
    if not clean_scope:
        raise AssetRegistrationInvalid("reuse_scope must not be empty")
    if not generated and not clean_source_url and voice_consent != "creator_own_voice":
        raise AssetRegistrationInvalid(
            "source_url is required for externally sourced assets; set generated=true "
            "for a locally generated asset"
        )
    clean_basis = _validate_voice_consent(clean_type, voice_consent, voice_consent_basis)
    if model_frame is not None and clean_type != "model":
        raise AssetRegistrationInvalid("model_frame applies only to a model asset")
    if model_geometry is not None and clean_type != "model":
        raise AssetRegistrationInvalid("model_geometry applies only to a model asset")
    if texture_metadata is not None and clean_type != "texture":
        raise AssetRegistrationInvalid("texture_metadata applies only to a texture asset")
    active_roots = getattr(ProjectStore._commands_local, "roots", set())
    if store._root.path.resolve() not in active_roots:
        raise AssetRegistrationInvalid("register_asset_record must run inside store.command()")
    if not isinstance(file_path, str) or not file_path:
        raise AssetRegistrationInvalid("file_path must be a nonempty project-relative path")
    path = store._root.resolve(file_path)
    lexical_path = store._root.path / file_path
    if lexical_path.is_symlink() or path.is_symlink() or not path.is_file():
        raise AssetRegistrationInvalid("staged asset must be a regular non-symlink file")
    if clean_type == "model" and path.suffix.lower() == ".glb":
        try:
            # A prop (with a model frame) keeps the strict BIN-only form TRELLIS writes;
            # generic models may embed data: URIs, as registration always allowed.
            prop = model_frame is not None
            inspect_glb(path, require_mesh_texture=prop, allow_data_uris=not prop)
        except GltfError as exc:
            raise AssetRegistrationInvalid(f"staged model GLB is invalid: {exc}") from exc
    checksum = _sha256(store._root, file_path)
    if expected_checksum is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_checksum):
            raise AssetRegistrationInvalid("expected_checksum must be a lowercase SHA-256 digest")
        if checksum != expected_checksum:
            raise AssetRegistrationInvalid("staged asset does not match expected_checksum")
    _require_new_asset(store, asset_id, expected_version)
    record = Asset(
        asset_id=asset_id,
        type=clean_type,
        generated=generated,
        source_url=clean_source_url or None,
        provider=clean_provider or None,
        license=clean_license,
        model_or_voice_license=clean_model_license or None,
        file_path=file_path,
        checksum=checksum,
        attribution=clean_attribution or None,
        attribution_surface_required=attribution_surface_required,
        reuse_scope=clean_scope,
        voice_consent=voice_consent,
        voice_consent_basis=clean_basis,
        model_frame=model_frame,
        model_geometry=model_geometry,
        texture_metadata=texture_metadata,
    )
    store.save(record, expected_version=expected_version)
    return record


def _require_new_asset(store: ProjectStore, asset_id: str, expected_version: int) -> None:
    try:
        current, token = store.load_with_version(Asset, asset_id)
    except RecordNotFound:
        return
    raise VersionConflict(f"assets/registry/{asset_id}", expected_version, token, current)


def _validate_voice_consent(
    declared_type: str, voice_consent: VoiceConsent | None, basis: str | None
) -> str | None:
    """FR-16: a voice needs recorded consent, kept apart from its licence.

    Returns the stripped basis. Checked before any byte is written so a refusal leaves
    the project untouched.
    """
    clean_basis = basis.strip() if isinstance(basis, str) and basis.strip() else None
    if declared_type == "voice" and voice_consent is None:
        raise AssetRegistrationInvalid(
            "a voice asset requires voice_consent ('synthetic', 'creator_own_voice', "
            "'licensed_for_cloning' or 'licensed_recording'); a licence alone does not record "
            "consent (FR-16)"
        )
    if voice_consent is None:
        if clean_basis is not None:
            raise AssetRegistrationInvalid("voice_consent_basis requires voice_consent")
        return None
    if declared_type not in {"voice", "audio"}:
        raise AssetRegistrationInvalid("voice_consent applies only to voice or audio assets")
    if voice_consent != "synthetic" and clean_basis is None:
        raise AssetRegistrationInvalid(
            f"voice_consent {voice_consent!r} requires voice_consent_basis: who consented and "
            "how, or the licence that permits cloning"
        )
    return clean_basis


def validate_asset_source(
    source: Path | BinaryIO,
    *,
    filename: str,
    license: str | None,
    source_url: str | None,
    generated: bool,
    voice_consent: VoiceConsent | None = None,
) -> MediaKind:
    """Validate format and provenance before looking up or writing project records.

    A creator's own voice recording has no source URL; its ``voice_consent_basis``
    carries the provenance instead, so the URL is not required for it.
    """
    clean_filename = sanitize_filename(filename)
    with _open_source(source) as stream:
        media_kind = _validate_format(stream, filename=clean_filename, size=_stream_size(stream))
    clean_license = license.strip() if isinstance(license, str) else ""
    clean_source_url = source_url.strip() if isinstance(source_url, str) else ""
    if not clean_license:
        raise AssetRegistrationInvalid("license is required to record the asset's reuse right")
    if not generated and not clean_source_url and voice_consent != "creator_own_voice":
        raise AssetRegistrationInvalid(
            "source_url is required for externally sourced assets; set generated=true "
            "for a locally generated asset"
        )
    return media_kind


def _validate_format(
    stream: BinaryIO, *, filename: str, size: int
) -> MediaKind:
    if size <= 0:
        raise UploadRejected(f"Asset {filename!r} is empty")

    stream.seek(0)
    head = stream.read(64)
    stream.seek(0)
    limits = UploadLimits(
        max_image_bytes=size,
        max_video_bytes=size,
        max_model_bytes=size,
        max_audio_bytes=size,
    )
    upload = validate_upload(filename, head, size, limits)
    if upload.kind != "model":
        return upload.kind
    if size > MAX_GLB_BYTES:
        raise UploadRejected(
            f"Asset {filename!r} exceeds the {MAX_GLB_BYTES}-byte GLB structural limit"
        )
    try:
        raw = stream.read(size + 1)
        if len(raw) != size:
            raise GltfError("GLB stream length changed during validation")
        inspect_glb(raw, max_bytes=MAX_GLB_BYTES, require_mesh_texture=False,
                    allow_data_uris=True)
    except (GltfError, OSError, ValueError) as exc:
        raise UploadRejected(f"Asset {filename!r} is not a valid glTF 2.0 file: {exc}") from exc
    finally:
        stream.seek(0)
    return upload.kind


@contextmanager
def _open_source(source: Path | BinaryIO) -> Iterator[BinaryIO]:
    if isinstance(source, Path):
        with source.open("rb") as stream:
            yield stream
        return
    if not callable(getattr(source, "seek", None)) or not callable(getattr(source, "read", None)):
        raise AssetRegistrationInvalid("asset source must be a readable, seekable binary file")
    try:
        source.seek(0)
    except (OSError, ValueError) as exc:
        raise AssetRegistrationInvalid("asset source must be seekable") from exc
    yield source


def _stream_size(stream: BinaryIO) -> int:
    try:
        original = stream.tell()
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(original)
    except (OSError, ValueError) as exc:
        raise AssetRegistrationInvalid("asset source size could not be measured") from exc
    return size


def _sha256(root: ProjectRoot, relative_path: str) -> str:
    digest = hashlib.sha256()
    path = root.resolve(relative_path)
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
