from __future__ import annotations

import json
from pathlib import Path

import pytest

from orchestrator.domain.entities import Location
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore


def test_removed_location_schema_error_is_actionable_and_isolated(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    root = ProjectRoot(project_dir)
    store = ProjectStore(root)
    good = Location(
        location_id="current-place",
        build_script="# origin: ground-level threshold\nimport bpy\n",
    )
    old = Location(
        location_id="old-place",
        build_script="# origin: floor datum\nimport bpy\n",
    )
    store.create(good)
    store.create(old)

    old_record_path = None
    for path in root.path.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("location_id") == "old-place":
            old_record_path = path
            break
    assert old_record_path is not None, (
        "test fixture could not locate its persisted old Location record; "
        f"observed files {[p.relative_to(root.path).as_posix() for p in root.path.rglob('*.json')]!r}"
    )
    relative = old_record_path.relative_to(root.path).as_posix()
    old_payload = json.loads(root.read_text(relative, encoding="utf-8"))
    old_payload["base_shell"] = "american_living_room"
    old_payload["scene_look"] = "bright"
    root.write_text(relative, json.dumps(old_payload, sort_keys=True) + "\n")

    ids = store.ids(Location)
    assert {"current-place", "old-place"} <= set(ids), (
        "listing Location IDs was blocked by one legacy record; "
        f"observed IDs {ids!r}"
    )
    assert store.load(Location, "current-place").location_id == "current-place", (
        "loading a valid Location was blocked by a different legacy record"
    )
    with pytest.raises(Exception) as caught:
        store.load(Location, "old-place")

    assert type(caught.value).__name__ == "LocationSchemaError", (
        "legacy Location did not raise its specific schema error; "
        f"observed {type(caught.value).__name__}: {caught.value!s}"
    )
    message = str(caught.value).casefold()
    assert "american_living_room" in message and "build_script" in message, (
        "legacy Location error omitted the removed room identity or replacement action; "
        f"observed {caught.value!s}"
    )

