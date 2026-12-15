from __future__ import annotations

from orchestrator.adapters.blender import scene
from orchestrator.service import compose


def test_no_builtin_scene_factory_or_shot_fallback_remains() -> None:
    removed_factories = ("american_living_room", "synthetic_interior")
    exposed = [name for name in removed_factories if hasattr(scene, name)]

    assert not exposed, (
        "Blender scene module still exposes built-in scene factories; "
        f"observed {exposed!r}"
    )
    assert not hasattr(compose, "_legacy_scene_for_shot"), (
        "scene composition still has a no-Location fallback; "
        "every Shot scene must come from a built Location"
    )

