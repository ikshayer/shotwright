"""Select and validate the portable files in one project-local JSON snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from orchestrator.adapters.blender.shared_base import BlendReceipt, _read_receipt
from orchestrator.domain.base import Entity, VersionedEntity
from orchestrator.domain.entities import (
    Asset,
    AudioPostProfile,
    CameraProfile,
    Episode,
    EpisodeOutput,
    GenerationRun,
    H3Candidate,
    Location,
    PostProfile,
    Project,
    Review,
    Script,
    Shot,
    ShotOutput,
    ShotOutputKind,
    StyleBible,
    Timeline,
)
from orchestrator.platform.containment import ContainmentError
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.dependencies import (
    DEFAULT_OVERLAY_FONT_PROJECT_LICENSE,
    DEFAULT_OVERLAY_FONT_LICENSE_PATH,
    DEFAULT_OVERLAY_FONT_SHA256,
    validated_cascades,
)
from orchestrator.store.json_store import ProjectStore

E = TypeVar("E", bound=Entity)
V = TypeVar("V", bound=VersionedEntity)

_VERSIONED = re.compile(r"v\d{4,}(?:\.lifecycle\.\d{8,})?\.json")
_LEDGER = re.compile(r"o\d{8,}-[A-Za-z0-9_-]+\.json")
_NATIVE_RENDER = re.compile(
    r"(?P<attempt>renders/[A-Za-z0-9_-]+/v\d{4,}/[A-Za-z0-9_-]+/attempt-\d{4,})/"
    r"(?:master\.(?:mkv|mp4)|scene\.blend|frames/frame_\d+\.png)"
)
_NATIVE_POST = re.compile(
    r"(post/[A-Za-z0-9_-]+/v\d{4,}/[A-Za-z0-9_-]+)/degraded\.mp4"
)
_SHARED_BLEND = re.compile(
    r"scenes/shared/([a-f0-9]{64})\.blend"
)
_SHARED_RECEIPT = re.compile(r"scenes/shared/([a-f0-9]{64})\.json")
_SHA256 = re.compile(r"[a-f0-9]{64}")
_DATABASE = re.compile(r".*\.(?:sqlite[23]?|db)(?:[-.].*)?")
_ADMIN_DIRS = frozenset({
    ".projectroot-atomic-write", "_journal", "_work", "cache", "caches", "exports",
    "index", "jobs", "quarantine", "runtime", "state", "temp", "tmp",
})


def _location_report_paths(run: GenerationRun) -> tuple[object, object]:
    """Select the immutable build report and optional transient cleanup report."""
    settings = run.settings
    report_path = settings.get("report_path")
    legacy_build_path = settings.get("original_report_path")
    cleanup_report_path = settings.get("cleanup_report_path")
    if "original_report_path" in settings:
        if isinstance(legacy_build_path, str):
            if cleanup_report_path is None and report_path != legacy_build_path:
                # Rounds 10–11 used report_path for the current cleanup report.
                cleanup_report_path = report_path
            report_path = legacy_build_path
        else:
            report_path = None
    elif "report_path" not in settings:
        report_path = f"generations/{run.run_id}/report.json"
    return report_path, cleanup_report_path


@dataclass(frozen=True)
class SnapshotFile:
    relative_path: str
    expected_sha256: str | None = None
    embedded_content: bytes | None = None


def plan_snapshot(
    store: ProjectStore, *, extra_files: Iterable[SnapshotFile] = (),
    checkpoint: Callable[[], None] | None = None,
) -> tuple[SnapshotFile, ...]:
    """Read the native project closure and additional bound files under one fence."""
    snapshot = _Snapshot(store, checkpoint=checkpoint)
    try:
        snapshot.cascades()
        snapshot.collect()
        for item in extra_files:
            if item.embedded_content is None:
                snapshot.add(item.relative_path, item.expected_sha256)
            else:
                snapshot.add_content(item.relative_path, item.embedded_content)
    except (ContainmentError, OSError, ValueError) as exc:
        raise _invalid(f"cannot read portable project snapshot: {exc}", cause=exc) from exc
    return tuple(snapshot.files[path] for path in sorted(snapshot.files))


def _invalid(message: str, *, cause: BaseException | None = None) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message, cause=cause)


class _Snapshot:
    def __init__(self, store: ProjectStore, *, checkpoint: Callable[[], None] | None = None) -> None:
        self.checkpoint = checkpoint
        self.store = store
        self.root = store._root
        self.files: dict[str, SnapshotFile] = {}
        self.casefolded: dict[str, str] = {}
        self.private: set[str] = set()
        self.framing: dict[str, set[tuple[str, str, int]]] = {}
        self.assets: dict[str, Asset] = {}

    def cascades(self) -> None:
        pending = self.store.cascades(pending_only=True)
        if pending:
            ids = ", ".join(plan["cascade_id"] for plan in pending)
            raise _invalid(
                f"cannot export with pending dependency cascades: {ids}; resume invalidations first"
            )
        for plan in validated_cascades(self.store):
            path = f"_journal/cascades/{plan['cascade_id']}"
            self.capture_json(f"{path}.json")
            self.capture_json(f"{path}.done.json")

    def collect(self) -> None:
        self.capture_json("project.json")
        project = self.store.load(Project)
        assets = self.records(Asset, "assets/registry")
        self.assets = {asset.asset_id: asset for asset in assets}
        for directory in self.directories("locations"):
            self.history(Location, directory, directory.rsplit("/", 1)[-1])
        self.private.update(
            asset.file_path.replace("\\", "/").casefold()
            for asset in assets if asset.type.casefold() == "reference" and asset.file_path
        )
        shots = []
        episode_ids = []
        stems: list[str] = []
        for directory in self.directories("episodes"):
            episode_path = f"{directory}/episode.json"
            if not self.resolve(episode_path)[1].is_file():
                continue
            episode_id = directory.rsplit("/", 1)[-1]
            self.capture_json(episode_path)
            episode = self.store.load(Episode, episode_id)
            episode_ids.append(episode_id)
            if episode.episode_id != episode_id or episode.project_id != project.project_id:
                raise _invalid(f"Episode {episode_id!r} does not match its project and folder")
            timeline_path = f"{directory}/edits/timeline.json"
            head_token = 0
            if self.resolve(timeline_path)[1].exists():
                timeline, head_token = self.store.load_with_version(Timeline, episode_id)
                if timeline.episode_id != episode_id:
                    raise _invalid(f"Timeline {timeline_path!r} does not match its Episode")
                self.capture_json(timeline_path)
                stems.extend(timeline.audio_tracks)
            for snapshot_path in self.json_paths(f"{directory}/edits/timelines"):
                name = snapshot_path.rsplit("/", 1)[-1]
                if not re.fullmatch(r"\d{6}\.json", name):
                    raise _invalid(f"unexpected file {snapshot_path!r} in Timeline history")
                token = int(name[:6])
                if not head_token:
                    raise _invalid(f"Timeline history {snapshot_path!r} exists without a Timeline head")
                if token > head_token:
                    # An orphan from a save whose head write failed: never a committed
                    # cut, so it is not part of the project's history.
                    continue
                historical = self.store.load_timeline_at(episode_id, token)
                self.capture_json(snapshot_path)
                # A historical cut's audio belongs to the package even when the current
                # Timeline no longer references it.
                stems.extend(historical.audio_tracks)
            for script in self.directories(f"{directory}/scripts"):
                self.history(Script, script, script.rsplit("/", 1)[-1], episode_id=episode_id)
            for path in self.directories(f"{directory}/shots"):
                shot_id = path.rsplit("/", 1)[-1]
                shots.extend(self.history(Shot, path, shot_id, episode_id=episode_id))

        # The current framing workflow stores generated preview paths in the same
        # field as private framing panels. Only a native preview bound to the exact
        # shot and version can establish that its source is generated here.
        shot_ids = sorted({(shot.episode_id, shot.shot_id) for shot in shots})
        self.protect_framing(shot_ids)
        invalid = sorted(path for path in self.files if path.casefold() in self.private)
        if invalid:
            raise _invalid(f"required project manifests are also private references: {invalid}")
        for asset in assets:
            if asset.type.casefold() != "reference" and asset.file_path is not None:
                self.add(asset.file_path, asset.checksum)
        for shot in shots:
            stems.extend(shot.audio_refs)
        for directory in self.directories("camera_profiles"):
            self.history(CameraProfile, directory, directory.rsplit("/", 1)[-1])
        self.history(StyleBible, "references/style_bible", project.project_id)
        self.records(Review, "reviews")
        for profile in self.records(PostProfile, "post_profiles"):
            if profile.overlay is not None and profile.overlay.font_relative is not None:
                font_relative = profile.overlay.font_relative
                font_sha256 = hashlib.sha256(self.root.read_bytes(font_relative)).hexdigest()
                self.add(font_relative, font_sha256)
                if font_sha256 == DEFAULT_OVERLAY_FONT_SHA256:
                    license_bytes = DEFAULT_OVERLAY_FONT_LICENSE_PATH.read_bytes()
                    license_path = self.root.resolve(DEFAULT_OVERLAY_FONT_PROJECT_LICENSE)
                    if license_path.is_file():
                        existing_license = self.root.read_bytes(DEFAULT_OVERLAY_FONT_PROJECT_LICENSE)
                        if existing_license != license_bytes:
                            raise _invalid(
                                f"project font licence {DEFAULT_OVERLAY_FONT_PROJECT_LICENSE!r} "
                                "conflicts with the bundled DejaVu Sans Mono licence"
                            )
                        self.add(
                            DEFAULT_OVERLAY_FONT_PROJECT_LICENSE,
                            hashlib.sha256(license_bytes).hexdigest(),
                        )
                    else:
                        self.add_content(DEFAULT_OVERLAY_FONT_PROJECT_LICENSE, license_bytes)
        self.records(AudioPostProfile, "audio_post_profiles")
        for stem in stems:
            self.audio(stem)
        for episode_id, shot_id in shot_ids:
            self.ledger(self.store._shot_output_directory(episode_id, shot_id))
            for output in self.store.list_shot_outputs(shot_id, episode_id=episode_id):
                self.shot_output(output)
        for episode_id in episode_ids:
            self.ledger(self.store._episode_output_directory(episode_id))
            for cut in self.store.list_episode_outputs(episode_id):
                self.cut_output(cut)
        for run in self.records(GenerationRun, "generations"):
            self.generation(run)
        for h3 in self.records(H3Candidate, "generated/h3/candidates"):
            self.add(h3.source_path, h3.source_sha256)
            self.add(h3.av_path, h3.av_sha256)
            self.add(h3.wav_path, h3.wav_sha256)
            self.add(h3.report_path, h3.report_sha256)

    def resolve(self, relative: str) -> tuple[str, Path]:
        if self.checkpoint is not None:
            self.checkpoint()
        normalized = relative.replace("\\", "/")
        parts = normalized.split("/")
        resolved = self.root.resolve(normalized)
        if any(part in {"", "."} for part in parts) or resolved != self.root.path.joinpath(*parts):
            raise _invalid(f"source package path {relative!r} is an alias")
        return normalized, resolved

    def directories(self, relative: str) -> tuple[str, ...]:
        _, directory = self.resolve(relative)
        if not directory.exists():
            return ()
        if not directory.is_dir():
            raise _invalid(f"expected source package record directory: {relative}")
        return tuple(
            self.resolve(f"{relative}/{item.name}")[0]
            for item in sorted(directory.iterdir()) if item.is_dir()
        )

    def json_paths(self, relative: str, pattern: re.Pattern[str] | None = None) -> tuple[str, ...]:
        _, directory = self.resolve(relative)
        if not directory.exists():
            return ()
        if not directory.is_dir():
            raise _invalid(f"expected source package manifest directory: {relative}")
        return tuple(
            f"{relative}/{item.name}" for item in sorted(directory.iterdir())
            if item.suffix == ".json" and (pattern is None or pattern.fullmatch(item.name))
        )

    def records(self, cls: type[E], directory: str) -> list[E]:
        result = []
        for relative in self.json_paths(directory):
            self.capture_json(relative)
            record_id = Path(relative).stem
            record = self.store.load(cls, record_id)
            id_field = self.store._checked_layout(cls, record_id, None).id_field
            if id_field is None or getattr(record, id_field) != record_id:
                raise _invalid(f"project manifest identity does not match {relative!r}")
            result.append(record)
        return result

    def history(
        self, cls: type[V], directory: str, record_id: str, *, episode_id: str | None = None,
    ) -> list[V]:
        paths = self.json_paths(directory, _VERSIONED)
        versions = self.store.versions(cls, record_id, episode_id=episode_id)
        for relative in paths:
            raw = self.capture_json(relative)
            if cls is Shot:
                assert episode_id is not None
                framing = raw.get("framing_panel_ref")
                if isinstance(framing, str) and framing:
                    key = framing.replace("\\", "/").casefold()
                    version = int(Path(relative).stem.split(".")[0][1:])
                    self.framing.setdefault(key, set()).add((episode_id, record_id, version))
        orphaned = [path for path in paths if int(Path(path).stem.split(".")[0][1:]) not in versions]
        if orphaned:
            raise _invalid(f"lifecycle snapshots lack their base content file: {orphaned}")
        return [
            self.store.load(cls, record_id, episode_id=episode_id, version=version)
            for version in versions
        ]

    def protect_framing(self, shot_ids: list[tuple[str, str]]) -> None:
        if not self.framing:
            return
        for episode_id, shot_id in shot_ids:
            directory = self.store._shot_output_directory(episode_id, shot_id)
            for relative in self.json_paths(directory, _LEDGER):
                row = self.capture_json(relative)
                path, version = row.get("relative_path"), row.get("record_version")
                if (row.get("kind") != ShotOutputKind.PREVIEW or not isinstance(path, str)
                        or type(version) is not int or row.get("episode_id") != episode_id
                        or row.get("shot_id") != shot_id):
                    continue
                normalized = path.replace("\\", "/")
                key = normalized.casefold()
                if (_NATIVE_RENDER.fullmatch(normalized) and normalized.endswith(".png")
                        and normalized.startswith(f"renders/{shot_id}/v{version:04d}/")
                        and self.framing.get(key) == {(episode_id, shot_id, version)}):
                    del self.framing[key]
        self.private.update(self.framing)

    def ledger(self, directory: str) -> None:
        for relative in self.json_paths(directory, _LEDGER):
            row = self.capture_json(relative)
            # Refuse excluded paths before store ledger validation reads their bytes.
            for field in ("relative_path", "credit_manifest_path"):
                artifact = row.get(field)
                if isinstance(artifact, str):
                    self.add(artifact)

    def capture_json(self, relative: str, *, cache_receipt: bool = False) -> dict:
        normalized = self.add(relative, cache_receipt=cache_receipt)
        assert normalized is not None
        data = self.root.read_bytes(normalized)
        self.add(normalized, hashlib.sha256(data).hexdigest(), cache_receipt=cache_receipt)
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise _invalid(f"expected a JSON object in {relative!r}")
        return payload

    def reason_excluded(self, relative: str) -> str | None:
        folded = relative.casefold()
        parts = folded.split("/")
        name = parts[-1]
        if folded in self.private:
            return "private reference"
        if "references" in parts and not (
            len(parts) == 3 and parts[:2] == ["references", "style_bible"]
            and _VERSIONED.fullmatch(name)
        ):
            return "private reference"
        if any(part in {"authorized_samples", "reference_frames", "retrieved_frames"} for part in parts):
            return "private reference"
        if parts[:2] in (["generated", "qwen"], ["generated", "reference"]):
            return "private reference"
        if (len(parts) == 3 and parts[:2] == ["_journal", "cascades"]
                and re.fullmatch(r"[a-f0-9]{32}(?:\.done)?\.json", name)):
            return None
        if (parts[0] in _ADMIN_DIRS or _DATABASE.fullmatch(name)
                or any(part.startswith(".") for part in parts)
                or any(part in {"credentials", "secrets", "__pycache__"} for part in parts)
                or name.startswith(("settings.", "secrets.", "credentials."))
                or Path(name).suffix in {".pem", ".pfx", ".key"}):
            return "administrative data"
        return None

    def add(
        self, relative: str, digest: str | None = None, *, optional: bool = False,
        skip_private: bool = False, cache_receipt: bool = False,
        verified_shared_base: bool = False,
    ) -> str | None:
        normalized, path = self.resolve(relative)
        reason = self.reason_excluded(normalized)
        if reason is not None and (optional or (reason == "private reference" and skip_private)):
            return None
        if reason is not None:
            raise _invalid(f"required source package file {relative!r} is excluded as {reason}")
        if not path.is_file():
            if optional and not path.exists():
                return None
            raise _invalid(f"required source package file is missing or not a file: {relative}")
        file_stat = path.stat()
        if not stat.S_ISREG(file_stat.st_mode):
            raise _invalid(f"source package path {relative!r} is not a regular file")
        if path.is_symlink() or getattr(file_stat, "st_reparse_tag", 0):
            raise _invalid(f"source package path {relative!r} is a reparse point")
        if file_stat.st_nlink > 1 and not (cache_receipt or verified_shared_base):
            raise _invalid(f"source package file {relative!r} is a hard-link alias")
        if verified_shared_base:
            match = _SHARED_BLEND.fullmatch(normalized)
            if match is None or file_stat.st_nlink > 2:
                raise _invalid(f"source package file {relative!r} is not a verified shared-base cache file")
        if digest is not None and (not isinstance(digest, str) or not _SHA256.fullmatch(digest)):
            raise _invalid(f"invalid SHA-256 for source package file {relative!r}")
        key = normalized.casefold()
        prior_name = self.casefolded.setdefault(key, normalized)
        if prior_name != normalized:
            raise _invalid(f"source package paths {prior_name!r} and {normalized!r} collide")
        prior = self.files.get(normalized)
        existing_hash = prior.expected_sha256 if prior is not None else None
        if digest is not None and existing_hash is not None and digest != existing_hash:
            raise _invalid(f"conflicting SHA-256 receipts for source package file {relative!r}")
        self.files[normalized] = SnapshotFile(normalized, digest or existing_hash)
        return normalized

    def add_content(self, relative: str, content: bytes) -> str:
        """Add package-only bytes without writing them into the source project."""
        normalized, _path = self.resolve(relative)
        reason = self.reason_excluded(normalized)
        if reason is not None:
            raise _invalid(f"required package file {relative!r} is excluded as {reason}")
        digest = hashlib.sha256(content).hexdigest()
        key = normalized.casefold()
        prior_name = self.casefolded.setdefault(key, normalized)
        if prior_name != normalized:
            raise _invalid(f"source package paths {prior_name!r} and {normalized!r} collide")
        self.files[normalized] = SnapshotFile(normalized, digest, content)
        return normalized

    def audio(self, stem: str) -> None:
        asset = self.assets.get(stem)
        if asset is None:
            self.add(stem)
            return
        if asset.file_path is None:
            raise _invalid(f"audio Asset {stem!r} has no local file")
        self.add(asset.file_path, asset.checksum)

    def shot_output(self, output: ShotOutput) -> None:
        relative = self.add(output.relative_path, output.content_sha256)
        assert relative is not None
        if output.external_master is not None:
            source = output.external_master
            self.add(source.source_scene_path, source.source_scene_sha256)
        if output.kind is ShotOutputKind.SCENE:
            self.scene_bindings(relative)
        if output.kind is ShotOutputKind.DEGRADED:
            post = _NATIVE_POST.fullmatch(relative)
            if post is not None:
                self.add(f"{post[1]}/ffmpeg.log", optional=True)
                metadata = self.add(f"{post[1]}/metadata.json", optional=True)
                if metadata is not None:
                    self.capture_json(metadata)
        if output.kind not in {ShotOutputKind.MASTER, ShotOutputKind.PREVIEW}:
            return
        match = _NATIVE_RENDER.fullmatch(relative)
        if match is None:
            return
        attempt = match["attempt"]
        blend = f"{attempt}/scene.blend"
        self.add(blend)
        with self.resolve(blend)[1].open("rb") as stream:
            if stream.read(7) != b"BLENDER":
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"invalid native Blender source: {blend}")
        worker = f"{attempt}/worker.py"
        self.add(worker)
        for filename in ("blender.log", "ffmpeg-assembly.log"):
            self.add(f"{attempt}/{filename}", optional=True)
        meta = self.add(f"{attempt}/metadata.json", optional=True)
        if meta is not None:
            metadata = self.capture_json(meta)
            self.add(worker, metadata.get("script_sha256"))
            shared = metadata.get("shared_base")
            if shared is not None:
                self.shared_base(shared)

    def scene_bindings(self, relative: str) -> None:
        artifact = self.capture_json(relative)
        if artifact.get("schema_version") == 2:
            blend_path = artifact.get("blend_path")
            blend_hash = artifact.get("blend_sha256")
            metadata_path = artifact.get("build_metadata_path")
            metadata_hash = artifact.get("build_metadata_sha256")
            if not all(isinstance(value, str) for value in (blend_path, blend_hash, metadata_path)):
                raise _invalid(f"scene manifest {relative!r} is missing its retained build dependencies")
            if not isinstance(metadata_hash, str):
                metadata_hash = hashlib.sha256(self.root.read_bytes(metadata_path)).hexdigest()
            self.add(blend_path, blend_hash)
            self.add(metadata_path, metadata_hash)
            self.shared_base(artifact.get("static_base"))
            structure = artifact.get("location_structure")
            if not isinstance(structure, dict):
                raise _invalid(f"scene manifest {relative!r} has no Location structure receipt")
            self.location_structure_files(structure, relative)
        if "plan" not in artifact:
            return  # Older JSON scene records may have no bound asset payloads.
        plan = artifact["plan"]
        scene = plan.get("scene") if isinstance(plan, dict) else None
        if not isinstance(scene, dict):
            raise _invalid(f"scene manifest {relative!r} has no scene plan")
        objects, materials = scene.get("objects", []), scene.get("materials", [])
        if not isinstance(objects, list) or not isinstance(materials, list):
            raise _invalid(f"scene manifest {relative!r} has invalid object or material lists")
        for obj in objects:
            if not isinstance(obj, dict):
                raise _invalid(f"scene manifest {relative!r} has an invalid object")
            if obj.get("asset_id") is not None:
                self.scene_binding(obj, relative)
        for material in materials:
            if not isinstance(material, dict):
                raise _invalid(f"scene manifest {relative!r} has an invalid material")
            textures = material.get("textures")
            if textures is None:
                continue
            bindings = textures.get("bindings") if isinstance(textures, dict) else None
            maps = textures.get("maps") if isinstance(textures, dict) else None
            if not isinstance(bindings, dict) or not isinstance(maps, dict) or bindings.keys() != maps.keys():
                raise _invalid(f"scene manifest {relative!r} has invalid material texture bindings")
            for role, binding in bindings.items():
                self.scene_binding(binding, relative, asset_id=maps[role])
        environment = scene.get("environment")
        if environment is not None:
            if not isinstance(environment, dict) or not isinstance(environment.get("asset_id"), str):
                raise _invalid(f"scene manifest {relative!r} has an invalid environment")
            self.scene_binding(environment.get("binding"), relative, asset_id=environment["asset_id"])

    def location_structure_files(self, structure: dict, scene_path: str) -> None:
        run_id = structure.get("build_run_id")
        location_id = structure.get("location_id")
        location_version = structure.get("location_version")
        blend_path = structure.get("blend_path")
        blend_hash = structure.get("sha256")
        if (
            not isinstance(run_id, str) or not isinstance(location_id, str)
            or type(location_version) is not int or not isinstance(blend_path, str)
            or not isinstance(blend_hash, str) or not _SHA256.fullmatch(blend_hash)
        ):
            raise _invalid(f"scene manifest {scene_path!r} has an invalid Location structure identity")
        try:
            run = self.store.load(GenerationRun, run_id)
        except Exception as exc:
            raise _invalid(f"scene manifest {scene_path!r} references missing Location build {run_id!r}", cause=exc) from exc
        try:
            location = self.store.load(Location, location_id, version=location_version)
        except Exception as exc:
            raise _invalid(
                f"scene manifest {scene_path!r} references missing Location {location_id!r} version {location_version}",
                cause=exc,
            ) from exc
        from orchestrator.service.compose import location_build_matches_historical_location

        if (
            run.target_kind != "location" or run.target_id != location_id
            or run.status != "completed"
            or not location_build_matches_historical_location(run, location)
        ):
            raise _invalid(
                f"scene manifest {scene_path!r} references a mismatched or unsuccessful Location build"
            )
        if run.output_hashes.get(blend_path) != blend_hash or blend_path not in run.output_paths:
            raise _invalid(f"Location build {run_id!r} does not receipt the bound structure blend")
        report_path, _cleanup_report_path = _location_report_paths(run)
        if not isinstance(report_path, str) or report_path not in run.output_paths:
            raise _invalid(f"Location build {run_id!r} does not receipt its declared build report")
        report_hash = run.output_hashes.get(report_path)
        if not isinstance(report_hash, str) or not _SHA256.fullmatch(report_hash):
            raise _invalid(f"Location build {run_id!r} has no build report hash")
        self.add(blend_path, blend_hash)
        self.add(report_path, report_hash)

    def scene_binding(self, binding: object, relative: str, *, asset_id: str | None = None) -> None:
        if not isinstance(binding, dict):
            raise _invalid(f"scene manifest {relative!r} has an invalid asset binding")
        bound_id = binding.get("asset_id")
        path = binding.get("asset_file_path")
        digest = binding.get("asset_checksum")
        if (not isinstance(bound_id, str) or not isinstance(path, str) or not isinstance(digest, str)
                or (asset_id is not None and bound_id != asset_id)):
            raise _invalid(f"scene manifest {relative!r} has an incomplete or inconsistent asset binding")
        asset = self.assets.get(bound_id)
        if asset is not None and asset.type.casefold() == "reference":
            raise _invalid(f"scene manifest {relative!r} uses private reference Asset {bound_id!r}")
        self.add(path, digest)

    def shared_base(self, evidence: object) -> None:
        if not isinstance(evidence, dict):
            raise _invalid("Blender shared base evidence is not an object")
        relative = evidence.get("receipt_path")
        path = evidence.get("blend_path")
        digest = evidence.get("sha256")
        if not isinstance(relative, str) or not isinstance(path, str) or not isinstance(digest, str):
            raise _invalid("Blender shared base evidence is missing a path or SHA-256")
        match = _SHARED_RECEIPT.fullmatch(relative)
        if match is None or evidence.get("key") != match[1] or not _SHARED_BLEND.fullmatch(path):
            raise _invalid(f"invalid Blender shared base receipt {relative!r}")
        receipt = self.cache_receipt(relative, match[1])
        if receipt.blend_path != path or receipt.sha256 != digest:
            raise _invalid(f"Blender shared base evidence disagrees with receipt {relative!r}")

    def cache_receipt(
        self, relative: str, key: str, *, digest: str | None = None,
    ) -> BlendReceipt:
        self.resolve(relative)
        receipt = _read_receipt(self.root, relative, key)
        if receipt is None:
            raise _invalid(f"missing Blender shared base receipt {relative!r}")
        self.capture_json(relative, cache_receipt=True)
        self.add(relative, digest, cache_receipt=True)
        self._add_verified_shared_base(receipt, key)
        return receipt

    def _add_verified_shared_base(self, receipt: BlendReceipt, key: str) -> None:
        """Add only the receipt-bound cache file, allowing its known in-project hard link."""
        expected_path = f"scenes/shared/{key}.blend"
        match = _SHARED_BLEND.fullmatch(receipt.blend_path)
        if match is None or match[1] != key or receipt.blend_path != expected_path:
            raise _invalid(f"shared-base receipt for {key!r} names a noncanonical cache path")

        relative, cache_path = self.resolve(receipt.blend_path)
        try:
            receipt_again = _read_receipt(
                self.root, f"scenes/shared/{key}.json", key,
            )
        except Exception as exc:
            raise _invalid(f"could not verify shared-base receipt for {key!r}: {exc}", cause=exc) from exc
        if receipt_again is None or receipt_again != receipt:
            raise _invalid(f"shared-base receipt for {key!r} changed during package collection")

        file_stat = cache_path.stat()
        if (
            not stat.S_ISREG(file_stat.st_mode)
            or cache_path.is_symlink()
            or getattr(file_stat, "st_reparse_tag", 0)
            or file_stat.st_nlink > 2
        ):
            raise _invalid(f"shared-base cache file {relative!r} has an unsafe file identity")

        if file_stat.st_nlink == 2:
            aliases = self._shared_base_source_aliases(cache_path)
            if len(aliases) != 1:
                raise _invalid(
                    f"shared-base cache file {relative!r} is not linked to exactly one retained scene source"
                )
        elif file_stat.st_nlink != 1:
            raise _invalid(f"shared-base cache file {relative!r} has an unsupported link count")

        # _read_receipt verifies the complete file hash and Blender signature before
        # this narrow exception to add()'s normal hard-link rejection.
        self.add(relative, receipt.sha256, verified_shared_base=True)

    def _shared_base_source_aliases(self, cache_path: Path) -> tuple[str, ...]:
        """Find retained scene-run static bases that are the cache's one allowed alias."""
        aliases: list[str] = []
        for scene_dir in self.directories("scenes"):
            if scene_dir.casefold() == "scenes/shared":
                continue
            for version_dir in self.directories(scene_dir):
                if re.fullmatch(r"v\d{4,}", version_dir.rsplit("/", 1)[-1]) is None:
                    continue
                for run_dir in self.directories(version_dir):
                    candidate_relative = f"{run_dir}/static-base.blend"
                    _, candidate = self.resolve(candidate_relative)
                    if not candidate.is_file():
                        continue
                    candidate_stat = candidate.stat()
                    if (
                        not stat.S_ISREG(candidate_stat.st_mode)
                        or candidate.is_symlink()
                        or getattr(candidate_stat, "st_reparse_tag", 0)
                    ):
                        raise _invalid(f"shared-base source path {candidate_relative!r} is not a regular file")
                    try:
                        same_file = os.path.samefile(cache_path, candidate)
                    except OSError as exc:
                        raise _invalid(
                            f"could not verify shared-base source identity {candidate_relative!r}: {exc}",
                            cause=exc,
                        ) from exc
                    if same_file:
                        aliases.append(candidate_relative)
        return tuple(aliases)

    def cut_output(self, cut: EpisodeOutput) -> None:
        self.add(cut.relative_path, cut.content_sha256)
        if cut.credit_manifest_path is None:
            return
        self.add(cut.credit_manifest_path, cut.credit_manifest_sha256)
        credits = self.capture_json(cut.credit_manifest_path)
        plain_text = credits.get("plain_text_path")
        if plain_text is not None:
            if not isinstance(plain_text, str):
                raise _invalid("credit manifest plain_text_path is not a project-relative string")
            self.add(plain_text)
        cards = credits.get("generated_cards", [])
        if not isinstance(cards, list):
            raise _invalid("credit manifest generated_cards is not a list")
        for card in cards:
            if not isinstance(card, dict) or not isinstance(card.get("text_path"), str):
                raise _invalid("credit manifest card lacks a project-relative text_path")
            self.add(card["text_path"], card.get("text_sha256"))

    def generation(self, run: GenerationRun) -> None:
        for path in run.input_paths:
            self.run_file(path, skip_private=True)
        cleanup_report_path = None
        cleanup_prefix = ""
        build_report_path = None
        if run.target_kind == "location":
            build_report_path, cleanup_report_path = _location_report_paths(run)
            cleanup_prefix = f"generations/{run.run_id}/cleanup-reports/".casefold()
        for path in run.output_paths:
            normalized = path.replace("\\", "/")
            if run.target_kind == "location" and path != build_report_path and (
                normalized.casefold().startswith(cleanup_prefix)
                or path == cleanup_report_path
            ):
                # Cleanup reports are transient diagnostics. The immutable build
                # report remains explicitly selected and verified by the Location
                # structure receipt above.
                continue
            self.run_file(path, run.output_hashes.get(path))
        if run.log_path is not None:
            self.run_file(run.log_path, skip_private=True, optional=True)

    def run_file(
        self, path: str, digest: str | None = None, *,
        skip_private: bool = False, optional: bool = False,
    ) -> None:
        relative, _ = self.resolve(path)
        cache = _SHARED_RECEIPT.fullmatch(relative)
        if cache is not None:
            self.cache_receipt(relative, cache[1], digest=digest)
        else:
            self.add(relative, digest, skip_private=skip_private, optional=optional)

