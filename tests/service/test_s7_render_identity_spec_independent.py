"""S7 spec-independent tests: shading_overrides must survive build and stay renderable.

Written from the round brief only. A placement's shading_overrides travel inside the
weathering binding; they used to be dropped by a RenderRequest dump/validate round trip, so
the saved plan lacked them, the worker never applied them, and render_still refused the scene.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from orchestrator.domain.entities import AssetPlacement, Location, Shot, ShotOutput, ShotOutputKind
from orchestrator.platform.errors import JobError
from orchestrator.service.compose import compose_render_request
from orchestrator.store.json_store import ProjectStore
from tests import location_support
from tests.location_support import (
    FakeSceneWorkerPopen,
    assemble_scene_with_fake_worker,
    make_location,
    seed_structure_build,
)
from tests.service.test_surface_maps import _model_asset, _project

_ROOM = "s7-room"


def _placement(overrides: dict[str, float] | None, weathering: dict[str, Any] | None) -> AssetPlacement:
    data: dict[str, Any] = {
        "asset_id": "prop-enamel-pot", "position": (1.0, 2.0, 0.0), "dimensions": (0.4, 0.3, 0.25),
    }
    if overrides is not None:
        data["shading_overrides"] = overrides
    if weathering is not None:
        data["weathering"] = weathering
    return AssetPlacement.model_validate(data)


def _bind(store: ProjectStore, placements: list[Any]) -> None:
    store.create(make_location(_ROOM, placements=placements))
    seed_structure_build(store, store.load(Location, _ROOM))
    shot = store.load(Shot, "shot-1", episode_id="ep1")
    store.revise(
        shot.model_copy(update={**shot.next_version(), "location_id": _ROOM}),
        expected_version=shot.version,
    )


def _compose(store: ProjectStore, *, built: bool) -> Any:
    return compose_render_request(
        store, shot_id="shot-1", episode_id="ep1", run_id="s7-run", mode="master",
        require_built_scene=built,
    )


class _RecordingPopen(FakeSceneWorkerPopen):
    """Collects every plan sent to the worker, across instances."""

    seen: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: object) -> Any:
        result = super().__call__(argv, **kwargs)
        _RecordingPopen.seen.append(self.plans[-1])
        return result


def _build(
    root: Any, store: ProjectStore, monkeypatch: pytest.MonkeyPatch, tamper: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Real build path with a fake worker; returns (saved receipt, plan sent to the worker)."""
    _RecordingPopen.seen = []
    monkeypatch.setattr(location_support, "FakeSceneWorkerPopen", _RecordingPopen)
    assembled = assemble_scene_with_fake_worker(root, _compose(store, built=False))
    scene_rel = assembled.scene_path
    if tamper is not None:
        edited = json.loads(root.read_text(scene_rel))
        tamper(edited)
        root.write_text(scene_rel, json.dumps(edited, sort_keys=True, indent=2))
    output = ShotOutput(
        output_id=f"s7-scene-{hashlib.sha256(scene_rel.encode()).hexdigest()[:8]}",
        episode_id="ep1", shot_id="shot-1", record_version=2, kind=ShotOutputKind.SCENE,
        relative_path=scene_rel, content_sha256=hashlib.sha256(root.read_bytes(scene_rel)).hexdigest(),
    )
    store.append_shot_output(output, expected_version=0)
    assert _RecordingPopen.seen, "the worker was never launched"
    return json.loads(root.read_text(scene_rel)), _RecordingPopen.seen[-1]


def _override_values(plan: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for item in plan["scene"]["objects"]:
        weathering = item.get("weathering") or {}
        if "shading_overrides" in weathering:
            found.append({k: v for k, v in weathering["shading_overrides"].items() if v is not None})
    return found


_WEATHERING = {"dust": 0.5, "grime": 0.2, "seed": 3}


@pytest.mark.parametrize("overrides", [{"metallic": 0.0}, {"roughness": 0.7}, {"metallic": 0.1, "roughness": 0.4}])
@pytest.mark.parametrize("weathering", [None, _WEATHERING], ids=["no-weathering", "weathering"])
def test_overrides_reach_receipt_and_worker_and_render_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, float],
    weathering: dict[str, Any] | None,
) -> None:
    root, store = _project(tmp_path / "proj")
    _model_asset(root, store)
    _bind(store, [_placement(overrides, weathering)])
    receipt, worker_plan = _build(root, store, monkeypatch)
    assert _override_values(receipt["plan"]) == [overrides], "saved receipt plan lost shading_overrides"
    assert _override_values(worker_plan) == [overrides], "worker plan lost shading_overrides"
    if weathering is not None:
        carried = [i["weathering"] for i in receipt["plan"]["scene"]["objects"] if i.get("weathering")]
        assert carried and carried[0]["dust"] == 0.5
    reopened = ProjectStore(type(root)(root.path))
    request = _compose(reopened, built=True)
    bindings = [b for b in request.asset_bindings.values() if b.weathering is not None]
    assert bindings and bindings[0].weathering.shading_overrides is not None


def test_request_dump_validate_round_trip_keeps_overrides(tmp_path: Path) -> None:
    root, store = _project(tmp_path / "rt")
    _model_asset(root, store)
    _bind(store, [_placement({"metallic": 0.0, "roughness": 0.3}, _WEATHERING)])
    request = _compose(store, built=False)
    clone = type(request).model_validate(request.model_dump())
    again = type(request).model_validate_json(request.model_dump_json())
    for candidate in (clone, again):
        weathering = [b.weathering for b in candidate.asset_bindings.values() if b.weathering][0]
        assert weathering.shading_overrides is not None
        assert weathering.shading_overrides.metallic == 0.0
        assert weathering.shading_overrides.roughness == 0.3
        assert weathering.dust == 0.5
    assert clone.asset_bindings == request.asset_bindings


def _tamper_override(root: Any, store: ProjectStore, monkeypatch: pytest.MonkeyPatch, edit: Any) -> None:
    """Build with the receipt rewritten as if the override had differed at build time."""
    def tamper(receipt: dict[str, Any]) -> None:
        for item in receipt["plan"]["scene"]["objects"]:
            if "shading_overrides" in (item.get("weathering") or {}):
                edit(item["weathering"])

    _build(root, store, monkeypatch, tamper)


def test_changed_override_after_build_is_refused_with_actionable_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, store = _project(tmp_path / "chg")
    _model_asset(root, store)
    _bind(store, [_placement({"metallic": 0.0}, None)])
    _tamper_override(root, store, monkeypatch, lambda w: w["shading_overrides"].__setitem__("metallic", 0.9))
    with pytest.raises(JobError) as caught:
        _compose(store, built=True)
    message = str(caught.value)
    assert "rebuild" in message.lower()
    assert "prop-enamel-pot" in message, "refusal must name the asset or placement key"
    assert "weathering" in message, "refusal must name the differing field"
    assert "0.9" in message, "refusal must show the saved value"
    assert "0.0" in message, "refusal must show the current value"


def test_override_missing_from_receipt_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, store = _project(tmp_path / "rm")
    _model_asset(root, store)
    _bind(store, [_placement({"metallic": 0.0}, None)])
    _tamper_override(root, store, monkeypatch, lambda w: w.pop("shading_overrides"))
    with pytest.raises(JobError) as caught:
        _compose(store, built=True)
    assert "rebuild" in str(caught.value).lower()


def test_plain_placement_keeps_two_item_identity_and_builds_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from orchestrator.service.compose import _asset_binding_identity_values

    root, store = _project(tmp_path / "plain")
    _model_asset(root, store)
    _bind(store, [_placement(None, None)])
    receipt, worker_plan = _build(root, store, monkeypatch)
    assert not _override_values(receipt["plan"]) and not _override_values(worker_plan)
    request = _compose(store, built=True)
    for binding in request.asset_bindings.values():
        assert binding.weathering is None and binding.surface_detail is None
    assert _asset_binding_identity_values("sum", "path/x.glb") == ("sum", "path/x.glb")


def test_pinned_static_plan_hash_still_holds() -> None:
    from orchestrator.adapters.blender.scene import build_scene_plan
    from tests.adapters.blender.test_motion_plan_contract import (
        _canonical_plan_bytes,
        _legacy_static_request,
    )
    from tests.location_support import STATIC_PLAN_SHA256

    observed = hashlib.sha256(_canonical_plan_bytes(build_scene_plan(_legacy_static_request()))).hexdigest()
    assert observed == STATIC_PLAN_SHA256
