"""Rights and attribution snapshot for the assets actually bound to built shots."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from orchestrator.domain.entities import (
    Asset,
    Episode,
    EpisodeOutput,
    GenerationRun,
    Location,
    Shot,
    ShotOutput,
    ShotOutputKind,
    Timeline,
)
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.store.json_store import ProjectStore, RecordNotFound

_LICENSE_URLS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
}
_PUBLISHABLE_SCOPES = frozenset({"project", "commercial", "commercial_use", "public"})
_PUBLICATION_BLOCKING_LICENSE_IDS = frozenset({"unverified-generated-output"})
_STABLE_AUDIO_LICENSE = "Stability-AI-Community-License-output"
_STABLE_AUDIO_PROVIDER = "stable-audio-3-medium"
_STABLE_AUDIO_MODEL_LICENSE = (
    "Stability AI Community License (Stable Audio 3 Medium, revision 75aad88)"
)
_STABLE_AUDIO_CREDIT = "Generated with Stable Audio 3 Medium, Stability AI Community License"
_TTS_PENDING_LICENSE = "Generated speech; rights classification pending creator decision"
_EXTERNAL_MASTER_CLEARANCE_PREFIX = "cleared: "
_GENERATED_AUDIO_LICENSES = frozenset({
    _STABLE_AUDIO_LICENSE,
    "procedural",
    "synthetic",
    _TTS_PENDING_LICENSE,
})


@dataclass(frozen=True)
class AssetRights:
    record: dict[str, Any]
    publication_blocker: str | None
    cut_blocker: str | None


def canonical_license(value: str) -> str:
    normalized = re.sub(r"\s+", "", value).upper().replace("CREATIVECOMMONS", "CC-")
    if normalized in {"CC-BY-4.0", "CCBY4.0", "CC-BY4.0", "CC-BY-4.0-INTERNATIONAL"}:
        return "CC-BY-4.0"
    if normalized in {"CC-BY-3.0", "CCBY3.0", "CC-BY3.0", "CC-BY-3.0-UNPORTED"}:
        return "CC-BY-3.0"
    if normalized in {"CC0-1.0", "CC0", "CC-ZERO", "PUBLICDOMAIN"}:
        return "CC0-1.0"
    if normalized == "STABILITY-AI-COMMUNITY-LICENSE-OUTPUT":
        return _STABLE_AUDIO_LICENSE
    if normalized == "PROCEDURAL":
        return "procedural"
    if normalized == "SYNTHETIC":
        return "synthetic"
    if normalized == "UNVERIFIED-GENERATED-OUTPUT":
        return "unverified-generated-output"
    stripped = value.strip()
    if stripped.casefold() == _TTS_PENDING_LICENSE.casefold():
        return _TTS_PENDING_LICENSE
    return stripped


def is_verified_stable_audio_asset(
    store: ProjectStore, asset: Asset, *, checkpoint: Callable[[], None] | None = None,
) -> bool:
    """Verify the service-owned Stable Audio receipt and the registered WAV bytes."""
    if (
        asset.type != "audio"
        or asset.generated is not True
        or asset.provider != _STABLE_AUDIO_PROVIDER
        or canonical_license(asset.license) != _STABLE_AUDIO_LICENSE
        or asset.model_or_voice_license != _STABLE_AUDIO_MODEL_LICENSE
        or asset.reuse_scope != "project"
        or not asset.file_path
        or not asset.checksum
    ):
        return False

    normalized = asset.file_path.replace("\\", "/")
    parts = normalized.split("/")
    if (
        normalized != asset.file_path
        or len(parts) != 7
        or parts[0:2] != ["generated", "stable_audio"]
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", parts[2])
        or not re.fullmatch(r"v[0-9]{4,}", parts[3])
        or int(parts[3][1:]) < 1
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", parts[4])
        or parts[5:] != ["attempt-0001", "audio.wav"]
    ):
        return False
    run_id = parts[4]
    if asset.asset_id != f"stable-audio-{run_id}":
        return False
    try:
        run = store.load(GenerationRun, run_id)
    except RecordNotFound:
        return False
    if (
        run.run_id != run_id
        or run.tool != "comfyui-stable-audio"
        or run.status != "completed"
        or asset.file_path not in run.output_paths
        or run.output_hashes.get(asset.file_path) != asset.checksum
    ):
        return False
    try:
        if checkpoint is None:
            digest = hashlib.sha256(store._root.read_bytes(asset.file_path)).hexdigest()
        else:
            hasher = hashlib.sha256()
            with store._root.resolve(asset.file_path).open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    checkpoint()
                    hasher.update(block)
            digest = hasher.hexdigest()
    except (OSError, ValueError) as exc:
        raise _invalid(
            f"Stable Audio Asset {asset.asset_id!r} output cannot be verified: {exc}",
            cause=exc,
        ) from exc
    return digest == asset.checksum


def classify_asset_rights(
    asset: Asset, *, verified_stable_audio: bool = False,
) -> AssetRights:
    """Derive credit metadata plus publication and cut-assembly blockers for a verified Asset."""
    license_key = canonical_license(asset.license)
    license_url = _LICENSE_URLS.get(license_key)
    publication_required = license_key in {"CC-BY-4.0", "CC-BY-3.0"}
    attribution = (asset.attribution or "").strip()
    source_url = (asset.source_url or "").strip()
    model_license = (asset.model_or_voice_license or "").strip()
    scope_allowed = asset.reuse_scope in _PUBLISHABLE_SCOPES
    blocker: str | None = None
    cut_blocker: str | None = None

    # CC-BY completeness is an independent requirement: an unverified model licence
    # must not short-circuit the attribution/source check.
    if publication_required and (not attribution or not source_url or not license_url):
        raise _invalid(
            f"{license_key} Asset {asset.asset_id!r} is missing complete attribution, source URL, "
            "or canonical license URL"
        )

    stable_audio = (
        verified_stable_audio
        and asset.type == "audio"
        and asset.generated
        and license_key == _STABLE_AUDIO_LICENSE
    )
    generated_audio = asset.generated and asset.type in {"audio", "voice"}
    other_generated_audio = _GENERATED_AUDIO_LICENSES - {_STABLE_AUDIO_LICENSE}

    if license_key in _PUBLICATION_BLOCKING_LICENSE_IDS:
        blocker = (
            f"Asset {asset.asset_id!r} uses publication-blocking license id "
            f"{license_key!r}; verify its generated-model licences before publication"
        )
        cut_blocker = blocker
    elif "unverified" in model_license.casefold():
        blocker = (
            f"Asset {asset.asset_id!r} has unverified model or voice licences: "
            f"{model_license}"
        )
        cut_blocker = blocker
    elif stable_audio:
        attribution = attribution or _STABLE_AUDIO_CREDIT
        blocker = (
            f"Asset {asset.asset_id!r} uses generated output license {asset.license!r} "
            "(Stability AI Community License: clearing generated audio for publication "
            "is a creator decision)"
        )
    elif generated_audio and license_key in other_generated_audio:
        if license_key == "procedural":
            attribution = attribution or "Generated procedural audio"
        elif license_key == "synthetic":
            attribution = attribution or "Generated synthetic audio"
        else:
            attribution = attribution or _TTS_PENDING_LICENSE
        blocker = (
            f"Asset {asset.asset_id!r} uses generated output license {asset.license!r}; "
            "clearing generated audio for publication is a creator decision"
        )
    elif license_key not in _LICENSE_URLS:
        blocker = f"Unrecognized or restricted license {asset.license!r} for Asset {asset.asset_id!r}"
        cut_blocker = blocker

    if not scope_allowed:
        scope_blocker = (
            f"Asset {asset.asset_id!r} reuse_scope {asset.reuse_scope!r} is not cleared for publication"
        )
        if blocker is None:
            blocker = scope_blocker
        if cut_blocker is None:
            cut_blocker = scope_blocker

    record = {
        "asset_id": asset.asset_id,
        "attribution": attribution,
        "source_url": source_url or None,
        "license": asset.license,
        "license_url": license_url,
        "model_or_voice_license": model_license or None,
        "provider": asset.provider,
        # This is the finished-video obligation derived from the license.
        # Poly Haven's separate API attribution flag remains provenance metadata
        # and never turns a CC0 asset into a publication-required credit.
        "publication_required": publication_required,
        "reuse_scope": asset.reuse_scope,
    }
    return AssetRights(record=record, publication_blocker=blocker, cut_blocker=cut_blocker)


def format_asset_credit_lines(row: dict[str, Any]) -> list[str]:
    """Render one credit record into plain-text credit lines."""
    lines = [f"Asset: {row['asset_id']}"]
    if row["attribution"]:
        lines.append(row["attribution"])
    if row["source_url"]:
        lines.append(f"Source: {row['source_url']}")
    lines.append(f"License: {row['license']}")
    if row["model_or_voice_license"]:
        lines.append(f"Model/voice license: {row['model_or_voice_license']}")
    if row["license_url"]:
        lines.append(f"License URL: {row['license_url']}")
    lines.append(f"Publication credit required: {'yes' if row['publication_required'] else 'no'}")
    lines.append(f"Reuse scope: {row['reuse_scope']}")
    lines.append("")
    return lines


def collect_episode_credits(store: ProjectStore, *, episode_id: str) -> dict[str, Any]:
    """Collect credits for built Shots and the current Timeline's registered audio tracks."""
    episode = store.load(Episode, episode_id)
    shots = [store.load(Shot, shot_id, episode_id=episode_id) for shot_id in episode.shot_ids]
    result = collect_credits_for_shots(store, shots)
    try:
        timeline = store.load(Timeline, episode_id)
    except RecordNotFound:
        timeline = None
    if timeline is not None and timeline.audio_tracks:
        # Keep audio-track binding rules in one place with cut assembly.
        from orchestrator.service.timeline import _audio_asset_bindings, _include_audio_credits

        result = _include_audio_credits(
            store, result, _audio_asset_bindings(store, timeline.audio_tracks),
        )
    result["episode_id"] = episode_id
    return result


def cut_publication_blockers(store: ProjectStore, cut: EpisodeOutput) -> list[str]:
    """Read the publication blockers bound to one immutable cut receipt."""
    if cut.credit_manifest_path is None:
        if cut.credit_manifest_sha256 is not None:
            raise _invalid("cut receipt has a credit-manifest hash without a manifest path")
        manifest = None
        blockers: list[str] = []
    else:
        if cut.credit_manifest_sha256 is None:
            raise _invalid("cut receipt has a credit-manifest path without its SHA-256")
        try:
            manifest_bytes = store._root.read_bytes(cut.credit_manifest_path)
            if hashlib.sha256(manifest_bytes).hexdigest() != cut.credit_manifest_sha256:
                raise ValueError("credit manifest bytes do not match the cut receipt checksum")
            manifest = json.loads(manifest_bytes.decode("utf-8"))
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
            raise _invalid(
                f"cut {cut.output_id!r} publication blockers cannot be verified: {exc}", cause=exc,
            ) from exc
        if not isinstance(manifest, dict):
            raise _invalid(f"cut {cut.output_id!r} credit manifest is not a JSON object")
        stored_blockers = manifest.get("publication_blockers")
        if not isinstance(stored_blockers, list) or any(not isinstance(item, str) for item in stored_blockers):
            raise _invalid(f"cut {cut.output_id!r} credit manifest has invalid publication blockers")
        blockers = list(stored_blockers)

    for blocker in _pinned_external_master_blockers(store, cut, manifest):
        if blocker not in blockers:
            blockers.append(blocker)
    return blockers


def _pinned_external_master_blockers(
    store: ProjectStore,
    cut: EpisodeOutput,
    credit_manifest: dict[str, Any] | None,
) -> list[str]:
    """Recheck external-master clearance against this cut's pinned Shot inputs."""
    from orchestrator.service.timeline import _read_cut_input_manifest

    reassemble = (
        f"Cut {cut.output_id!r} external-master rights cannot be derived from its pinned inputs; "
        "reassemble it with assemble_cut to record verifiable rights coverage"
    )
    try:
        input_manifest, _relative, _digest = _read_cut_input_manifest(store, cut)
    except (JobError, OSError, ValueError, TypeError) as exc:
        return [f"{reassemble} ({exc})"]

    rows = input_manifest.get("shot_outputs")
    if not isinstance(rows, list):
        return [reassemble]
    blockers: list[str] = []
    coverage = credit_manifest.get("external_masters") if credit_manifest is not None else None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "shot_id", "output_id", "record_version", "relative_path",
            "content_sha256", "postprofile_spec_sha256",
        }:
            return [reassemble]
        shot_id = row.get("shot_id")
        record_version = row.get("record_version")
        if (
            not isinstance(shot_id, str)
            or type(record_version) is not int
            or record_version < 1
        ):
            return [reassemble]
        try:
            shot = store.load(Shot, shot_id, episode_id=cut.episode_id, version=record_version)
            delivered_candidates = store.list_shot_outputs(
                shot_id,
                episode_id=cut.episode_id,
                record_version=record_version,
                kind=ShotOutputKind.DEGRADED,
            )
        except (RecordNotFound, JobError, OSError, ValueError) as exc:
            return [f"{reassemble} ({exc})"]
        delivered_matches = [
            output for output in delivered_candidates
            if output.output_id == row.get("output_id")
            and output.relative_path == row.get("relative_path")
            and output.content_sha256 == row.get("content_sha256")
            and output.postprofile_spec_sha256 == row.get("postprofile_spec_sha256")
        ]
        if len(delivered_matches) != 1:
            return [reassemble]
        try:
            external_masters = _external_masters_for_selected_output(
                store, shot, delivered_matches[0], include_all=False,
            )
        except (JobError, OSError, ValueError, TypeError) as exc:
            return [f"{reassemble} ({exc})"]
        for master in external_masters:
            provenance = master.external_master
            if provenance is None:
                continue
            matched_coverage = (
                isinstance(coverage, list)
                and any(
                    isinstance(item, dict)
                    and item.get("shot_id") == shot_id
                    and item.get("shot_version") == record_version
                    and item.get("output_id") == master.output_id
                    and item.get("master_path") == master.relative_path
                    and item.get("master_sha256") == master.content_sha256
                    and item.get("rights_basis") == provenance.rights_basis
                    for item in coverage
                )
            )
            if not matched_coverage:
                blockers.append(
                    f"External master {master.output_id!r} for Shot {shot_id!r} is missing from "
                    f"cut {cut.output_id!r}'s credit manifest; reassemble it to record rights coverage"
                )
            rights_basis = provenance.rights_basis
            cleared = (
                rights_basis.startswith(_EXTERNAL_MASTER_CLEARANCE_PREFIX)
                and bool(rights_basis[len(_EXTERNAL_MASTER_CLEARANCE_PREFIX):].strip())
            )
            if not cleared:
                blockers.append(
                    f"External master {master.output_id!r} for Shot {shot_id!r} has no explicit "
                    "cleared rights basis; verify rights and record 'cleared: <basis>' "
                    f"(recorded basis: {rights_basis!r})"
                )
    return list(dict.fromkeys(blockers))


def collect_credits_for_shots(store: ProjectStore, shots: Sequence[Shot]) -> dict[str, Any]:
    """Traverse exact persisted scene plans and current Shot references, not project inventory."""
    credits, _cut_blockers = _collect_credits_for_shots(
        store, shots, include_all_external_masters=True,
    )
    return credits


def collect_cut_credits_and_blockers(
    store: ProjectStore,
    shots: Sequence[Shot],
    *,
    delivered_outputs: Mapping[str, ShotOutput] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Collect selected-shot credits bound to the exact degraded receipts used by a cut."""
    if delivered_outputs is None:
        # Callers that perform preflight validation may already have composed the cut
        # but not retained its output map. Timeline selection uses the latest
        # same-version DEGRADED receipt, so resolve that same receipt here.
        delivered_outputs = {}
        for shot in shots:
            rows = store.list_shot_outputs(
                shot.shot_id,
                episode_id=shot.episode_id,
                record_version=shot.version,
                kind=ShotOutputKind.DEGRADED,
            )
            if rows:
                delivered_outputs[shot.shot_id] = rows[-1]
    return _collect_credits_for_shots(
        store, shots, delivered_outputs=delivered_outputs,
    )


def _collect_credits_for_shots(
    store: ProjectStore,
    shots: Sequence[Shot],
    *,
    delivered_outputs: Mapping[str, ShotOutput] | None = None,
    include_all_external_masters: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    records: dict[str, dict[str, Any]] = {}
    shot_rows: list[dict[str, Any]] = []
    publication_blockers: list[str] = []
    cut_blockers: list[str] = []
    external_master_credits: list[dict[str, Any]] = []
    for shot in shots:
        scene_outputs = store.list_shot_outputs(
            shot.shot_id, episode_id=shot.episode_id, record_version=shot.version,
            kind=ShotOutputKind.SCENE,
        )
        delivered = delivered_outputs.get(shot.shot_id) if delivered_outputs is not None else None
        external_outputs = _external_masters_for_selected_output(
            store, shot, delivered, include_all=include_all_external_masters,
        )
        selected_external_master = delivered is not None and bool(external_outputs)
        output = None if selected_external_master else (scene_outputs[-1] if scene_outputs else None)
        if output is None and not external_outputs:
            raise _invalid(f"Shot {shot.shot_id!r} version {shot.version} has no built scene output")
        try:
            if output is None:
                # An imported MASTER can be degraded and delivered without a pipeline
                # SCENE output. Its retained rights basis is the provenance available
                # for the externally authored picture. A pipeline SCENE for this Shot
                # is not a rights source for the selected external master.
                artifact = {
                    "plan": {
                        "schema_version": 1,
                        "shot_id": shot.shot_id,
                        "shot_version": shot.version,
                        "scene": {"objects": [], "materials": [], "environment": None},
                    },
                }
            else:
                scene_bytes = store._root.read_bytes(output.relative_path)
                if hashlib.sha256(scene_bytes).hexdigest() != output.content_sha256:
                    raise ValueError("scene output bytes do not match their immutable ShotOutput checksum")
                artifact = json.loads(scene_bytes.decode("utf-8"))
            plan = artifact.get("plan") if isinstance(artifact, dict) else None
            if (output is not None and (output.kind is not ShotOutputKind.SCENE
                    or output.shot_id != shot.shot_id
                    or output.episode_id != shot.episode_id
                    or output.record_version != shot.version)):
                raise ValueError("SCENE receipt identity does not match the selected Shot content version")
            if (not isinstance(plan, dict) or plan.get("schema_version") != 1
                    or plan.get("shot_id") != shot.shot_id
                    or plan.get("shot_version") != shot.version):
                raise ValueError("plan identity does not match the selected Shot content version")
            scene = plan.get("scene")
            if not isinstance(scene, dict):
                raise TypeError("scene plan has no persisted SceneSpec")
            object_rows = scene.get("objects")
            material_rows = scene.get("materials")
            if not isinstance(object_rows, list) or not isinstance(material_rows, list):
                raise TypeError("persisted SceneSpec requires object and material lists")
            used: dict[str, tuple[str | None, str | None, str | None]] = {}
            placements_by_asset: dict[str, list[Any]] | None = None

            def bind(target: dict[str, tuple[str | None, str | None, str | None]],
                     asset_id: Any, checksum: Any, file_path: Any, kind: str) -> None:
                if not isinstance(asset_id, str) or not asset_id:
                    raise ValueError(f"persisted {kind} binding has an invalid asset id")
                if not isinstance(checksum, str) or not checksum or not isinstance(file_path, str) or not file_path:
                    raise ValueError(f"persisted {kind} binding {asset_id!r} lacks checksum or file path")
                value = (checksum, file_path, kind)
                prior = target.get(asset_id)
                if prior is not None and prior != value:
                    raise ValueError(f"inconsistent persisted bindings for Asset {asset_id!r}")
                target[asset_id] = value

            shot_rows.append({
                "shot_id": shot.shot_id,
                "shot_version": shot.version,
                "scene_output_id": output.output_id if output is not None else None,
                "scene_output_path": output.relative_path if output is not None else None,
                "scene_output_sha256": output.content_sha256 if output is not None else None,
            })
            shot_external_masters: list[dict[str, Any]] = []
            for master in external_outputs:
                provenance = master.external_master
                if provenance is None:
                    continue
                rights_basis = provenance.rights_basis
                clearance_basis = rights_basis[len(_EXTERNAL_MASTER_CLEARANCE_PREFIX):].strip()
                cleared = (
                    rights_basis.startswith(_EXTERNAL_MASTER_CLEARANCE_PREFIX)
                    and bool(clearance_basis)
                )
                record = {
                    "shot_id": shot.shot_id,
                    "shot_version": shot.version,
                    "output_id": master.output_id,
                    "master_path": master.relative_path,
                    "master_sha256": master.content_sha256,
                    "source_scene_path": provenance.source_scene_path,
                    "source_scene_sha256": provenance.source_scene_sha256,
                    "rights_basis": rights_basis,
                    "rights_status": "cleared" if cleared else "not_cleared",
                }
                shot_external_masters.append(record)
                external_master_credits.append(record)
                if not cleared:
                    blocker = (
                        f"External master {master.output_id!r} for Shot {shot.shot_id!r} "
                        "has no explicit cleared rights basis; record it as 'cleared: <basis>' "
                        f"after verifying rights (recorded basis: {rights_basis!r})"
                    )
                    if blocker not in publication_blockers:
                        publication_blockers.append(blocker)
            shot_rows[-1]["external_masters"] = shot_external_masters
            for obj in object_rows:
                if not isinstance(obj, dict):
                    raise TypeError("scene object row is invalid")
                if "asset_id" in obj and obj["asset_id"] is not None:
                    asset_id = obj["asset_id"]
                    if not isinstance(asset_id, str) or not asset_id:
                        raise ValueError("scene object has an invalid asset identity")
                    bind(used, asset_id, obj.get("asset_checksum"), obj.get("asset_file_path"), "model")
                    surface_detail = obj.get("surface_detail")
                    if surface_detail is not None:
                        if not isinstance(surface_detail, dict):
                            raise ValueError(f"scene object {asset_id!r} has an invalid surface-detail binding")
                        recorded_material_id = surface_detail.get("material_asset_id")
                        if recorded_material_id is not None:
                            # The scene names the material it used: credit that one, so a
                            # later Location revision cannot break a retained scene.
                            material_asset_id, material_asset = _scene_surface_material(
                                store, asset_id, recorded_material_id, surface_detail,
                            )
                            bind(
                                used,
                                material_asset_id,
                                material_asset.checksum,
                                material_asset.file_path,
                                "material",
                            )
                            continue
                        # Scenes built before the binding recorded its material: match the
                        # maps against the Location's current placements.
                        if not shot.location_id:
                            raise ValueError("surface-detail binding has no Shot Location identity")
                        if placements_by_asset is None:
                            try:
                                location = store.load(Location, shot.location_id)
                            except RecordNotFound as exc:
                                raise ValueError(
                                    f"surface-detail binding refers to missing Location {shot.location_id!r}"
                                ) from exc
                            placements_by_asset = {}
                            for placement in location.placements:
                                placements_by_asset.setdefault(placement.asset_id, []).append(placement)
                        from orchestrator.service.props import load_verified_material_manifest

                        matched_material: tuple[str, Asset] | None = None
                        for placement in placements_by_asset.get(asset_id, []):
                            detail_record = getattr(placement, "surface_detail", None)
                            material_asset_id = getattr(detail_record, "material_asset_id", None)
                            if not isinstance(material_asset_id, str) or not material_asset_id:
                                continue
                            try:
                                material_asset = store.load(Asset, material_asset_id)
                            except RecordNotFound as exc:
                                raise ValueError(
                                    f"surface-detail material Asset {material_asset_id!r} is missing"
                                ) from exc
                            manifest = load_verified_material_manifest(store, material_asset_id)
                            normal = manifest.maps["normal"]
                            roughness = manifest.maps["roughness"]
                            expected_surface_detail = {
                                "normal_path": normal.path,
                                "normal_sha256": normal.sha256,
                                "roughness_path": roughness.path,
                                "roughness_sha256": roughness.sha256,
                                "strength": detail_record.normal_strength,
                            }
                            recorded_maps = {key: value for key, value in surface_detail.items()
                                             if key != "material_asset_id"}
                            if recorded_maps == expected_surface_detail:
                                matched_material = (material_asset_id, material_asset)
                                break
                        if matched_material is None:
                            raise ValueError(
                                f"scene surface-detail maps for Asset {asset_id!r} do not match "
                                "any placement in its Location"
                            )
                        material_asset_id, material_asset = matched_material
                        bind(
                            used,
                            material_asset_id,
                            material_asset.checksum,
                            material_asset.file_path,
                            "material",
                        )
            for material in material_rows:
                if not isinstance(material, dict):
                    raise TypeError("scene material row is invalid")
                textures = material.get("textures")
                if textures is not None:
                    if not isinstance(textures, dict):
                        raise TypeError("scene material textures are invalid")
                    maps, bindings = textures.get("maps"), textures.get("bindings")
                    if not isinstance(maps, dict) or not isinstance(bindings, dict) or set(maps) != set(bindings):
                        raise ValueError("scene material has incomplete persisted asset bindings")
                    for role, asset_id in maps.items():
                        binding = bindings[role]
                        if not isinstance(asset_id, str) or not asset_id:
                            raise ValueError(f"scene material role {role!r} has an invalid asset identity")
                        if not isinstance(binding, dict) or binding.get("asset_id") != asset_id:
                            raise ValueError(f"scene material role {role!r} asset identity mismatch")
                        bind(used, asset_id, binding.get("asset_checksum"), binding.get("asset_file_path"), "texture")
            environment = scene.get("environment")
            if environment is not None:
                binding = environment.get("binding") if isinstance(environment, dict) else None
                if not isinstance(binding, dict) or binding.get("asset_id") != environment.get("asset_id"):
                    raise ValueError("scene environment binding is missing or mismatched")
                bind(used, binding.get("asset_id"), binding.get("asset_checksum"), binding.get("asset_file_path"), "hdri")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise _invalid(f"Shot {shot.shot_id!r} scene provenance is invalid: {exc}", cause=exc) from exc

        # Shot references are bound to pipeline output. An imported external master has
        # its own retained source-scene and rights-basis provenance.
        if not selected_external_master:
            for asset_id in shot.asset_ids:
                used.setdefault(asset_id, (None, None, None))
        # audio_refs are project-relative paths; include only a registered exact path
        # match so arbitrary path text never becomes an asset identity.
        if not selected_external_master and shot.audio_refs:
            registry_dir = store._root.resolve("assets/registry")
            registry_files = sorted(registry_dir.glob("*.json")) if registry_dir.is_dir() else []
            for audio_ref in shot.audio_refs:
                matched: Asset | None = None
                try:
                    matched = store.load(Asset, audio_ref)
                except RecordNotFound:
                    pass
                if matched is None:
                    # Asset is an unversioned record and cannot use ProjectStore.ids.
                    # Read candidate metadata through ProjectRoot, then load only the
                    # exact path match so malformed unused registry rows do not block a cut.
                    for registry_file in registry_files:
                        asset_id = registry_file.stem
                        try:
                            raw = json.loads(
                                store._root.read_text(f"assets/registry/{registry_file.name}", encoding="utf-8")
                            )
                        except (OSError, ValueError, json.JSONDecodeError):
                            continue
                        if isinstance(raw, dict) and raw.get("file_path") == audio_ref:
                            matched = store.load(Asset, asset_id)
                            break
                if matched is None:
                    raise _invalid(
                        f"Shot {shot.shot_id!r} audio reference {audio_ref!r} has no registered Asset identity"
                    )
                used.setdefault(matched.asset_id, (matched.checksum, matched.file_path, "audio"))

        row_ids: list[str] = []
        for asset_id, (bound_hash, bound_path, expected_type) in used.items():
            asset = _load_verified_asset(store, asset_id, bound_hash, bound_path, expected_type)
            rights = classify_asset_rights(
                asset, verified_stable_audio=is_verified_stable_audio_asset(store, asset),
            )
            record = rights.record
            blocker = rights.publication_blocker
            cut_blocker = rights.cut_blocker
            prior = records.get(asset_id)
            if prior is not None and prior != record:
                raise _invalid(f"Asset {asset_id!r} has inconsistent provenance across selected shots")
            records[asset_id] = record
            if blocker is not None and blocker not in publication_blockers:
                publication_blockers.append(blocker)
            if cut_blocker is not None and cut_blocker not in cut_blockers:
                cut_blockers.append(cut_blocker)
            row_ids.append(asset_id)
        shot_rows[-1]["asset_ids"] = sorted(set(row_ids))

    assets = [records[key] for key in sorted(records)]
    blockers = publication_blockers
    lines: list[str] = []
    for row in assets:
        lines.extend(format_asset_credit_lines(row))
    for master_credit in external_master_credits:
        lines.extend([
            f"External master: {master_credit['output_id']}",
            f"Master path: {master_credit['master_path']}",
            f"Master SHA-256: {master_credit['master_sha256']}",
            f"Source scene: {master_credit['source_scene_path']}",
            f"Source scene SHA-256: {master_credit['source_scene_sha256']}",
            f"Rights status: {master_credit['rights_status']}",
            f"Rights basis: {master_credit['rights_basis']}",
            "",
        ])
    return {
        "schema_version": 1, "entries": assets, "shot_versions": shot_rows,
        "external_masters": external_master_credits,
        "publication_blockers": blockers,
        "plain_text": "\n".join(lines).rstrip() + ("\n" if lines else ""),
    }, cut_blockers


def _external_masters_for_selected_output(
    store: ProjectStore,
    shot: Shot,
    delivered: ShotOutput | None,
    *,
    include_all: bool,
) -> list[ShotOutput]:
    """Bind an external MASTER to the exact DEGRADED receipt selected for a cut.

    PostProfile's adjacent metadata records its source master. The selected degraded
    output path, checksum, Shot identity, and spec hash must all agree before that path
    is resolved to a same-version MASTER receipt. Episode-credit inspection can request
    all external masters registered for this exact Shot version when it has no cut.
    """
    masters = store.list_shot_outputs(
        shot.shot_id,
        episode_id=shot.episode_id,
        record_version=shot.version,
        kind=ShotOutputKind.MASTER,
    )
    external_masters = [master for master in masters if master.external_master is not None]
    if delivered is None and include_all:
        return external_masters
    if delivered is None:
        return []
    # Ordinary pipeline-only cuts may have a DEGRADED receipt without any MASTER
    # ledger entry (for example, a direct encode fixture). There is no external rights
    # record to bind in that case, so do not require PostProfile metadata just to prove
    # the absence of external masters. When external receipts do exist, keep resolving
    # the metadata path against the exact same-version MASTER ledger below.
    if not external_masters:
        return []
    if (
        delivered.kind is not ShotOutputKind.DEGRADED
        or delivered.shot_id != shot.shot_id
        or delivered.episode_id != shot.episode_id
        or delivered.record_version != shot.version
    ):
        raise _invalid(
            f"Selected DEGRADED receipt does not match Shot {shot.shot_id!r}@{shot.version}"
        )

    metadata_relative = str(PurePosixPath(delivered.relative_path).parent / "metadata.json")
    try:
        metadata = json.loads(store._root.read_text(metadata_relative, encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise _invalid(
            f"Selected DEGRADED receipt {delivered.output_id!r} has no readable PostProfile metadata: {exc}",
            cause=exc,
        ) from exc
    if not isinstance(metadata, dict):
        raise _invalid(
            f"Selected DEGRADED receipt {delivered.output_id!r} has invalid PostProfile metadata"
        )
    expected_metadata = {
        "status": "completed",
        "shot_id": shot.shot_id,
        "shot_version": shot.version,
        "output_path": delivered.relative_path,
        "output_sha256": delivered.content_sha256,
        "postprofile_spec_sha256": delivered.postprofile_spec_sha256,
    }
    mismatches = [
        key for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    ]
    master_path = metadata.get("master_path")
    if mismatches or not isinstance(master_path, str) or not master_path.strip():
        detail = ", ".join(mismatches) if mismatches else "master_path"
        raise _invalid(
            f"Selected DEGRADED receipt {delivered.output_id!r} has inconsistent PostProfile metadata: {detail}"
        )

    matches = [master for master in masters if master.relative_path == master_path]
    if len(matches) != 1:
        raise _invalid(
            f"Selected DEGRADED receipt {delivered.output_id!r} names {master_path!r}, "
            f"which does not resolve to exactly one same-version MASTER receipt"
        )
    selected_master = matches[0]
    return [selected_master] if selected_master.external_master is not None else []


def _scene_surface_material(
    store: ProjectStore, asset_id: str, material_asset_id: Any, surface_detail: dict[str, Any],
) -> tuple[str, Asset]:
    """Resolve the material a scene recorded and prove its maps are the ones it used."""
    from orchestrator.service.props import load_verified_material_manifest

    if not isinstance(material_asset_id, str) or not material_asset_id:
        raise ValueError(f"scene object {asset_id!r} names an invalid surface-detail material")
    try:
        material_asset = store.load(Asset, material_asset_id)
    except RecordNotFound as exc:
        raise ValueError(f"surface-detail material Asset {material_asset_id!r} is missing") from exc
    manifest = load_verified_material_manifest(store, material_asset_id)
    for role in ("normal", "roughness"):
        recorded = (surface_detail.get(f"{role}_path"), surface_detail.get(f"{role}_sha256"))
        if recorded != (manifest.maps[role].path, manifest.maps[role].sha256):
            raise ValueError(
                f"scene surface-detail {role} map for Asset {asset_id!r} does not match "
                f"material Asset {material_asset_id!r}"
            )
    return material_asset_id, material_asset


def _load_verified_asset(store: ProjectStore, asset_id: str, bound_hash: Any, bound_path: Any, expected_type: str | None) -> Asset:
    try:
        asset = store.load(Asset, asset_id)
    except RecordNotFound as exc:
        raise _invalid(f"scene references missing registered Asset {asset_id!r}", cause=exc) from exc
    if expected_type is not None:
        allowed_types = {
            "model": {"model", "geometry", "mesh"},
            "texture": {"texture"}, "hdri": {"hdri"}, "audio": {"audio", "voice"},
            "material": {"material"},
        }.get(expected_type, {expected_type})
        if asset.type not in allowed_types:
            raise _invalid(f"persisted {expected_type} binding {asset_id!r} resolves to wrong registry type {asset.type!r}")
    if not asset.file_path or not asset.checksum:
        raise _invalid(f"Asset {asset_id!r} has incomplete registered file provenance")
    if expected_type is not None and (not bound_hash or not bound_path):
        raise _invalid(f"persisted scene binding for Asset {asset_id!r} lacks checksum or path")
    if bound_hash is not None and bound_hash != asset.checksum:
        raise _invalid(f"persisted scene binding checksum for Asset {asset_id!r} is stale or tampered")
    if bound_path is not None and bound_path != asset.file_path:
        raise _invalid(f"persisted scene binding path for Asset {asset_id!r} is stale or tampered")
    try:
        data = store._root.read_bytes(asset.file_path)
    except (OSError, ValueError) as exc:
        raise _invalid(f"Asset {asset_id!r} bytes cannot be read through ProjectRoot: {exc}", cause=exc) from exc
    if hashlib.sha256(data).hexdigest() != asset.checksum:
        raise _invalid(f"Asset {asset_id!r} checksum does not match its registered identity")
    if not asset.license or not asset.reuse_scope:
        raise _invalid(f"Asset {asset_id!r} is missing rights metadata")
    return asset


def _canonical_license(value: str) -> str:
    return canonical_license(value)


def _invalid(message: str, *, cause: BaseException | None = None) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message, cause=cause)
