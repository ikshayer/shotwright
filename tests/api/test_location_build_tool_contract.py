from __future__ import annotations

import re
from pathlib import Path

from orchestrator.api.mcp import REFERENCE_RESOURCES
from orchestrator.api.routes import ASYNC_ADAPTER_OPERATIONS, OPERATIONS


def _operation(name: str):
    return next((item for item in OPERATIONS if item.name == name), None)


def test_location_build_is_a_gated_async_operation_with_version_bound_input() -> None:
    operation = _operation("build_location")

    assert operation is not None, (
        "OPERATIONS omitted build_location; "
        f"observed {[item.name for item in OPERATIONS if 'location' in item.name]!r}"
    )
    assert operation.method == "POST" and operation.path == (
        "/projects/{project_id}/locations/{location_id}/build"
    ), (
        "build_location route did not use the contracted path; "
        f"observed {operation.method} {operation.path}"
    )
    assert operation.name in ASYNC_ADAPTER_OPERATIONS, (
        "build_location was not marked as a queued 202 operation"
    )
    assert operation.requires_stages == ("blender", "location_sandbox"), (
        "build_location did not require Blender sandbox readiness; "
        f"observed {operation.requires_stages!r}"
    )
    assert operation.request_model is not None, "build_location has no typed request body"
    fields = set(operation.request_model.model_fields)
    assert {"expected_version", "preview_views"} <= fields, (
        "build_location request omitted the location version fence or preview views; "
        f"observed request fields {sorted(fields)!r}"
    )


def test_build_report_getter_returns_hash_verified_preview_images() -> None:
    operation = _operation("get_location_build_report")

    assert operation is not None, "OPERATIONS omitted get_location_build_report"
    assert operation.method == "GET"
    assert operation.path == (
        "/projects/{project_id}/locations/{location_id}/builds/{run_id}"
    ), (
        "build report getter path did not bind Location and run identity; "
        f"observed {operation.path!r}"
    )
    assert operation.returns_images is True, (
        "build report getter did not expose preview images through MCP"
    )
    assert operation.request_model is not None
    query_fields = operation.request_model.model_fields
    assert "include_logs" in query_fields and query_fields["include_logs"].default is False, (
        "build report did not make full logs an explicit opt-in"
    )
    assert "summary" in operation.summary.casefold() and "log" in operation.summary.casefold(), (
        "build report tool text did not explain its compact summary and optional logs"
    )


def test_live_location_and_script_descriptions_point_to_current_scene_workflow() -> None:
    names = {
        "create_location", "revise_location", "draft_script", "revise_script",
        "derive_script_scene_plan", "build_location", "build_scene",
    }
    operations = {name: _operation(name) for name in names}
    missing = sorted(name for name, operation in operations.items() if operation is None)
    assert not missing, f"live location workflow operations were missing: {missing!r}"

    for name, operation in operations.items():
        summary = operation.summary.casefold()
        assert "shotwright://references/location-scripts" in summary, (
            f"{name} did not point to the Location script reference; "
            f"observed summary {operation.summary!r}"
        )
        for removed in ("american_living_room", "living room", "base_shell", "scene_look"):
            assert removed not in summary, (
                f"{name} description retained removed scene terminology {removed!r}; "
                f"observed {operation.summary!r}"
            )
    assert "build_location" in operations["build_scene"].summary, (
        "build_scene did not tell the caller to build its Location first; "
        f"observed {operations['build_scene'].summary!r}"
    )


def test_location_script_reference_is_registered_and_documents_script_rules() -> None:
    by_slug = {entry.slug: entry for entry in REFERENCE_RESOURCES}

    assert "location-scripts" in by_slug, (
        "MCP resource registry omitted location-scripts; "
        f"observed slugs {sorted(by_slug)!r}"
    )
    resource = by_slug["location-scripts"]
    assert resource.file == "location_scripts.md"
    assert resource.title and resource.description
    path = Path(__file__).resolve().parents[2] / "orchestrator" / "api" / "mcp_resources" / resource.file
    assert path.is_file(), f"registered Location script resource was missing: {path}"
    text = path.read_text(encoding="utf-8").casefold()
    for required in ("metres", "asset_path", "camera", "organic", "reuse"):
        assert required in text, (
            f"Location script resource omitted rule {required!r}; "
            f"observed resource length {len(text)} characters"
        )
    for removed in ("american_living_room", "base_shell", "scene_look", "living room"):
        assert removed not in text, (
            f"Location script resource retained removed term {removed!r}"
        )


def test_location_and_scene_references_explain_preview_rendering_and_light_values() -> None:
    folder = Path(__file__).resolve().parents[2] / "orchestrator" / "api" / "mcp_resources"
    location = (folder / "location_scripts.md").read_text(encoding="utf-8").casefold()
    scene = (folder / "scene_realism.md").read_text(encoding="utf-8").casefold()

    for guide_name, guide in (("location_scripts", location), ("scene_realism", scene)):
        for cue in ("blender_eevee", "640", "samples", "view transform"):
            assert cue in guide, f"{guide_name} guide omitted preview setting {cue!r}"
    lighting_cues = (
        "visible_shadow", "transmission", "sun", "sky", "hdri", "window",
        "practical", "interior", "world", "night", "moonlight", "exposure",
    )
    for guide_name, guide in (("location_scripts", location), ("scene_realism", scene)):
        for cue in lighting_cues:
            assert cue in guide, f"{guide_name} guide omitted practical lighting guidance {cue!r}"
        assert "false" in guide, f"{guide_name} guide should show visible_shadow=False for glass"
        assert any(character.isdigit() for character in guide), (
            f"{guide_name} lighting advice must include concrete numeric starting points"
        )
        assert re.search(r"\b\d+(?:\.\d+)?\s*(?:w|watts)\b", guide), (
            f"{guide_name} must give numeric light strength in watts"
        )
        assert re.search(r"\b[+-]?\d+(?:\.\d+)?\s*ev\b", guide), (
            f"{guide_name} must give numeric exposure in EV"
        )


def test_location_build_and_report_say_previews_are_structure_only() -> None:
    build = _operation("build_location").summary.casefold()
    report = _operation("get_location_build_report").summary.casefold()
    for description in (build, report):
        assert "structure" in description
        assert "only" in description
        assert "prop" in description or "dressed" in description
        assert "build_scene" in description




def test_location_build_request_accepts_six_views_and_rejects_seven() -> None:
    operation = _operation("build_location")
    assert operation is not None and operation.request_model is not None, (
        "build_location request schema was unavailable"
    )
    view = {"position": [1.0, -5.0, 2.0], "target": [0.0, 0.0, 1.0], "lens_mm": 35.0}
    accepted = operation.request_model.model_validate({
        "expected_version": 1,
        "preview_views": [view] * 6,
    })
    assert len(accepted.preview_views) == 6, (
        "build request did not retain all six permitted preview views; "
        f"observed {accepted.preview_views!r}"
    )
    try:
        operation.request_model.model_validate({
            "expected_version": 1,
            "preview_views": [view] * 7,
        })
    except Exception as exc:  # contract boundary: validation is the failure, not a specific Pydantic version.
        assert "preview" in str(exc).casefold() or "six" in str(exc).casefold() or "6" in str(exc), (
            "seven preview views were rejected without naming the limit; "
            f"observed {exc!s}"
        )
    else:
        raise AssertionError("build_location accepted seven preview views; the limit is six")


