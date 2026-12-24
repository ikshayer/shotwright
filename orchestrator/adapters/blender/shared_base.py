"""Immutable, hash-verified static bases for script-built Locations."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind

from .scene import LocationStructureBinding, RenderRequest

_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def static_scene(plan: dict[str, Any]) -> dict[str, Any]:
    """Project a shot plan onto the Location's immutable structure and placements."""
    scene = json.loads(json.dumps(plan["scene"], sort_keys=True, allow_nan=False))
    scene.pop("camera_keyframes", None)
    scene.pop("camera_location", None)
    scene.pop("camera_target", None)
    for group, animated_fields in (
        ("objects", {"keyframes", "visibility_keyframes"}),
        ("lights", {"energy_keyframes"}),
        ("materials", set()),
    ):
        rows = []
        for item in scene.get(group, []):
            if group == "objects" and str(item.get("name", "")).startswith("FR20AnomalyFigure"):
                continue
            if group == "materials" and item.get("name") == "FR20AnomalySilhouette":
                continue
            rows.append({key: value for key, value in item.items() if key not in animated_fields})
        scene[group] = rows
    overrides = plan.get("location_material_overrides", {})
    return {"scene": scene, "location_material_overrides": overrides}


@dataclass(frozen=True)
class BlendReceipt:
    blend_path: str
    sha256: str


@dataclass(frozen=True)
class SharedBase:
    """One static set per Location build and Blender worker identity."""

    key: str
    receipt_path: str
    cached_blend_path: str
    staged_blend: str
    structure: LocationStructureBinding
    cached: BlendReceipt | None

    @classmethod
    def prepare(
        cls,
        root: ProjectRoot,
        request: RenderRequest,
        plan: dict[str, Any],
        *,
        worker_sha256: str,
        blender_sha256: str,
        staged_blend: str,
    ) -> SharedBase:
        structure = request.location_structure
        if structure is None:
            raise JobError(JobErrorKind.INVALID_MANIFEST, "Location structure build is required before build_scene")
        _verify_structure(root, structure)
        static = static_scene(plan)
        identity = {
            "schema_version": 2,
            "location_id": structure.location_id,
            "location_version": structure.location_version,
            "structure_build_run_id": structure.build_run_id,
            "structure_path": structure.blend_path,
            "structure_sha256": structure.sha256,
            "static_scene": static,
            "worker_sha256": worker_sha256,
            "blender_sha256": blender_sha256,
        }
        key = hashlib.sha256(_json(identity).encode("utf-8")).hexdigest()
        receipt_path = f"scenes/shared/{key}.json"
        cached_blend_path = f"scenes/shared/{key}.blend"
        return cls(
            key=key,
            receipt_path=receipt_path,
            cached_blend_path=cached_blend_path,
            staged_blend=staged_blend,
            structure=structure,
            cached=_read_receipt(root, receipt_path, key),
        )

    def worker_payload(self, root: ProjectRoot, plan: dict[str, Any]) -> dict[str, Any]:
        static = static_scene(plan)
        try:
            structure_path = _canonical_path(root, self.structure.blend_path)
        except (OSError, ValueError) as exc:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"invalid structure blend path: {exc}", cause=exc) from exc
        structure_input = {"path": str(structure_path), "sha256": self.structure.sha256}
        if self.cached is not None:
            cached_path = _canonical_path(root, self.cached.blend_path)
            return {
                "key": self.key,
                "action": "reused",
                "input": {"path": str(cached_path), "sha256": self.cached.sha256},
                "structure": structure_input,
                "scene": static,
                "output": None,
            }
        return {
            "key": self.key,
            "action": "built",
            "input": None,
            "structure": structure_input,
            "scene": static,
            "output": str(_canonical_path(root, self.staged_blend)),
        }

    def verify(self, root: ProjectRoot, evidence: object) -> BlendReceipt:
        expected_action = "reused" if self.cached is not None else "built"
        if not isinstance(evidence, dict) or evidence.get("key") != self.key or evidence.get("action") != expected_action:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "worker shared-base evidence does not match the build plan")
        if self.cached is not None:
            digest = _blend_sha256(root, self.cached.blend_path)
            if digest != self.cached.sha256:
                raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "cached Location base changed during build_scene")
            return self.cached
        digest = _blend_sha256(root, self.staged_blend)
        expected = evidence.get("sha256")
        if expected != digest:
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "worker static-base hash does not match its file")
        return BlendReceipt(self.staged_blend, digest)

    def publish(self, root: ProjectRoot, used: BlendReceipt) -> dict[str, str]:
        if self.cached is not None:
            return {
                "key": self.key,
                "action": "reused",
                "blend_path": self.cached.blend_path,
                "sha256": self.cached.sha256,
                "receipt_path": self.receipt_path,
            }
        target = self.cached_blend_path
        try:
            _canonical_path(root, target)
            candidate_path = _canonical_path(root, used.blend_path)
            digest = _blend_sha256(root, used.blend_path)
            if digest != used.sha256:
                raise ValueError("static base changed before immutable publication")
            try:
                root.write_with(target, lambda path: os.link(candidate_path, path))
            except FileExistsError:
                winner_digest = _blend_sha256(root, target)
                if winner_digest != used.sha256:
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "concurrent static-base cache winner has a different hash")
            receipt_payload = {
                "schema_version": 2,
                "key": self.key,
                "blend_path": target,
                "sha256": used.sha256,
            }
            candidate = root.write_text(
                self.staged_blend.removesuffix(".blend") + ".receipt-candidate.json",
                _json(receipt_payload) + "\n",
            )
            _canonical_path(root, self.receipt_path)
            try:
                root.write_with(self.receipt_path, lambda path: os.link(candidate, path))
            except FileExistsError:
                winner = _read_receipt(root, self.receipt_path, self.key)
                if winner is None or winner.sha256 != used.sha256:
                    raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "concurrent static-base receipt has a different hash")
        except JobError:
            raise
        except (OSError, ValueError) as exc:
            kind = JobError.from_exception(exc).kind
            raise JobError(kind, f"could not publish immutable Location base: {exc}", cause=exc) from exc
        return {
            "key": self.key,
            "action": "built",
            "blend_path": target,
            "sha256": used.sha256,
            "receipt_path": self.receipt_path,
        }


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_path(root: ProjectRoot, relative: str) -> Path:
    path = root.resolve(relative)
    if path != root.path.joinpath(*relative.split("/")):
        raise ValueError(f"path {relative!r} may not resolve through an alias")
    return path


def _verify_structure(root: ProjectRoot, binding: LocationStructureBinding) -> None:
    if (
        not _SAFE_ID.fullmatch(binding.location_id)
        or not _SAFE_ID.fullmatch(binding.build_run_id)
        or binding.blend_path != f"generations/{binding.build_run_id}/structure.blend"
        or not _SHA256.fullmatch(binding.sha256)
    ):
        raise JobError(JobErrorKind.INVALID_MANIFEST, "Location structure binding has an invalid identity or path")
    if _blend_sha256(root, binding.blend_path) != binding.sha256:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Location structure build hash does not match its bound receipt")


def _blend_sha256(root: ProjectRoot, relative: str) -> str:
    try:
        if not (
            re.fullmatch(r"generations/[A-Za-z0-9_-]{1,64}/structure\.blend", relative)
            or re.fullmatch(r"scenes/shared/[a-f0-9]{64}\.blend", relative)
            or re.fullmatch(r"scenes/[A-Za-z0-9_-]{1,64}/v[0-9]{4,}/[A-Za-z0-9_-]{1,64}/(?:static-base|scene)\.blend", relative)
        ):
            raise ValueError("not an authorized Location or scene blend path")
        path = _canonical_path(root, relative)
        with path.open("rb") as stream:
            header = stream.read(12)
            if len(header) < 12 or not header.startswith(b"BLENDER"):
                raise ValueError("missing Blender file signature")
            digest = hashlib.sha256(header)
            while block := stream.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest()
    except (OSError, ValueError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"invalid Blender file {relative!r}: {exc}", cause=exc) from exc


def _read_receipt(root: ProjectRoot, relative: str, key: str) -> BlendReceipt | None:
    try:
        _canonical_path(root, relative)
        try:
            payload = json.loads(root.read_text(relative, encoding="utf-8"))
        except FileNotFoundError:
            return None
        if (
            not isinstance(payload, dict)
            or set(payload) != {"schema_version", "key", "blend_path", "sha256"}
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 2
            or payload["key"] != key
            or payload["blend_path"] != f"scenes/shared/{key}.blend"
            or not isinstance(payload["sha256"], str) or not _SHA256.fullmatch(payload["sha256"])
        ):
            raise ValueError("receipt structure or identity mismatch")
        receipt = BlendReceipt(payload["blend_path"], payload["sha256"])
        if _blend_sha256(root, receipt.blend_path) != receipt.sha256:
            raise ValueError("shared Location base checksum mismatch")
        return receipt
    except (OSError, ValueError) as exc:
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, f"invalid shared Location base receipt {relative!r}: {exc}", cause=exc) from exc
