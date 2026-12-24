"""S3 item 7: new camera profiles default to a normal 35 mm lens; legacy v1 keeps 12 mm.

Written from the S3 brief only. ``field_of_view_mm`` is a focal length in millimetres (the
render uses a 36 mm sensor), not a field-of-view angle.
"""

from __future__ import annotations

from pathlib import Path

from orchestrator.api import mcp
from orchestrator.domain.entities import CameraProfile


def _profile(**fields: object) -> CameraProfile:
    return CameraProfile(camera_id="cam", profile_name="Cam", camera_mode="non_cctv", **fields)


def test_a_new_profile_defaults_to_a_35_mm_lens() -> None:
    assert _profile().field_of_view_mm == 35.0


def test_a_new_profile_is_render_semantics_v2() -> None:
    assert _profile().render_semantics_version == 2


def test_the_schema_default_is_35_mm() -> None:
    assert CameraProfile.model_fields["field_of_view_mm"].default == 35.0


def test_an_explicit_lens_on_a_new_profile_is_kept() -> None:
    assert _profile(field_of_view_mm=12.0).field_of_view_mm == 12.0
    assert _profile(field_of_view_mm=85.0).field_of_view_mm == 85.0


def test_a_legacy_v1_profile_without_a_lens_keeps_the_12_mm_default() -> None:
    assert _profile(render_semantics_version=1).field_of_view_mm == 12.0


def test_a_legacy_v1_record_loaded_from_json_without_a_lens_stays_12_mm() -> None:
    legacy = CameraProfile.model_validate({
        "camera_id": "old", "profile_name": "Old", "camera_mode": "cctv",
        "render_semantics_version": 1,
    })

    assert legacy.field_of_view_mm == 12.0


def test_a_legacy_v1_profile_with_an_explicit_lens_keeps_it() -> None:
    assert _profile(render_semantics_version=1, field_of_view_mm=20.0).field_of_view_mm == 20.0


def test_the_field_description_states_unit_and_default() -> None:
    description = (CameraProfile.model_fields["field_of_view_mm"].description or "").casefold()

    assert "35" in description
    assert "millimet" in description or "focal length" in description
    assert "mm" in description


def test_the_camera_profile_reference_states_unit_and_default() -> None:
    resources_dir = Path(mcp.__file__).resolve().parent / "mcp_resources"
    entry = next(r for r in mcp.REFERENCE_RESOURCES if r.slug == "camera-profile-fields")
    text = (resources_dir / entry.file).read_text(encoding="utf-8")
    line = next(row for row in text.splitlines() if "field_of_view_mm" in row).casefold()

    assert "35" in line
    assert "focal length" in line or "millimet" in line
    assert "12" not in line.split("legacy")[0], "the new default must not be documented as 12 mm"
