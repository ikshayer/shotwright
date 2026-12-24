"""S2b items 2, 2b, 2c and 3: guide text, front-side honesty and the AgX default.

Written from the S2b brief only. Guides are read from the MCP resource files; the acquire
and measure summaries are exercised through the existing fake Poly Haven model download.
Blender is never started.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orchestrator.api import mcp
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import AssetPlacement
from orchestrator.adapters.blender import location_inspector

from .conftest import TOKEN, TOKEN_HEADER
from .test_asset_sourcing import FakePolyHavenModelHTTP, _op, _seed_project

import importlib


def _reference(slug: str) -> str:
    resources_dir = Path(mcp.__file__).resolve().parent / "mcp_resources"
    entry = next(r for r in mcp.REFERENCE_RESOURCES if r.slug == slug)
    return (resources_dir / entry.file).read_text(encoding="utf-8")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n\s*\n|\n- ", text) if s.strip()]


# --- item 1: scene-realism documents weathering ----------------------------------------------


@pytest.mark.parametrize(
    "word", ["weathering", "dust", "grime", "wear", "rust", "stains", "tint", "saturation", "seed"],
)
def test_scene_realism_documents_each_weathering_knob(word: str) -> None:
    assert word in _reference("scene-realism")


def test_scene_realism_says_downloaded_assets_look_new_by_default() -> None:
    text = _reference("scene-realism").casefold()

    assert re.search(r"download\w*.{0,80}\bnew\b", text, re.DOTALL)


@pytest.mark.parametrize("mood", ["abandoned", "lived-in", "new"])
def test_scene_realism_gives_typical_values_for_each_condition(mood: str) -> None:
    assert mood in _reference("scene-realism").casefold()


def test_the_asset_placement_field_text_carries_the_same_guidance() -> None:
    text = (AssetPlacement.model_fields["weathering"].description or "").casefold()

    assert "dust" in text and "grime" in text and "seed" in text


def test_scene_fields_reference_describes_weathering() -> None:
    assert "weathering" in _reference("script-fields")


# --- item 2b: no fake dust with transparent planes --------------------------------------------


def test_scene_realism_forbids_faking_dust_with_transparent_planes() -> None:
    text = _reference("scene-realism")

    statements = [
        s for s in _sentences(text)
        if re.search(r"\b(alpha|transparent|translucent|film)\b", s, re.IGNORECASE)
        and re.search(r"\bplanes?\b", s, re.IGNORECASE)
    ]
    assert statements, "scene-realism does not address dust faked with transparent planes"
    assert any(
        re.search(r"\b(do not|don't|never|avoid|instead of|rather than|not)\b", s, re.IGNORECASE)
        for s in statements
    ), f"the plane advice is not a prohibition: {statements!r}"


def test_scene_realism_points_dust_and_grime_at_weathering_not_planes() -> None:
    text = _reference("scene-realism")

    assert re.search(
        r"(dust|grime)[^.]{0,200}`?weathering`?|`?weathering`?[^.]{0,200}(dust|grime)",
        text, re.IGNORECASE,
    )


def test_decal_meshes_are_reserved_for_papers_rugs_or_spills() -> None:
    text = _reference("scene-realism").casefold()

    assert "decal" in text
    assert all(word in text for word in ("paper", "rug", "spill"))


# --- item 2: glass recipe for both engines -----------------------------------------------------


def _glass_text() -> str:
    return "\n".join(_reference(slug) for slug in ("location-scripts", "scene-realism"))


def test_glass_recipe_names_transmission_and_a_sane_ior_in_both_engines() -> None:
    text = _glass_text()
    lowered = text.casefold()

    assert "transmission" in lowered
    assert re.search(r"\bior\b[^.\n]{0,40}1\.4[5-9]|1\.4[5-9][^.\n]{0,40}\bior\b", text, re.IGNORECASE)
    assert "cycles" in lowered and "eevee" in lowered


def test_glass_recipe_does_not_recommend_alpha_blend_tricks() -> None:
    text = _reference("location-scripts")
    window = text[text.casefold().index("glass"):]

    for sentence in _sentences(window):
        if re.search(r"alpha[- ]?blend|blend_method|show_backface", sentence, re.IGNORECASE):
            assert re.search(
                r"\b(do not|don't|never|avoid|not|instead)\b", sentence, re.IGNORECASE,
            ), f"the glass recipe recommends an alpha trick: {sentence!r}"


def test_glass_recipe_covers_thin_dirt_without_an_alpha_layer() -> None:
    text = _reference("location-scripts").casefold()

    assert "dirt" in text and ("mix" in text or "diffuse" in text)


def test_guide_explains_cycles_light_portals_over_window_openings() -> None:
    text = _glass_text().casefold()

    assert "portal" in text and "window" in text


def test_exterior_backdrop_recipe_does_not_depend_on_eevee_only_settings() -> None:
    text = _reference("location-scripts").casefold()

    assert re.search(r"(hdri|environment texture|image)", text)
    assert "backdrop" in text or "exterior" in text


# --- item 2c: the front of an acquired model is never invented ----------------------------------


def test_acquire_and_measure_descriptions_say_front_is_not_established_by_bounds() -> None:
    for name in ("acquire_asset", "measure_asset"):
        description = next(op for op in OPERATIONS if op.name == name).summary.casefold()
        assert "front" in description, f"{name} does not discuss the semantic front"
        assert re.search(r"\b(unknown|null|cannot establish|not .{0,40}front|no reliable)\b",
                         description), f"{name} does not say the front can be unknown"


def _acquire_model(app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch) -> dict:
    _seed_project(app.state.settings.project_root)
    http_module = importlib.import_module("orchestrator.adapters.assets.http")
    service = importlib.import_module("orchestrator.service.sourcing")
    monkeypatch.setattr(http_module, "AssetHTTP", FakePolyHavenModelHTTP)
    monkeypatch.setattr(service, "AssetHTTP", FakePolyHavenModelHTTP)
    route = _op(app, "acquire_asset")
    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "model-with-bounds",
              "asset_id": "measured-model", "asset_type": "model", "resolution": "1k",
              "expected_version": 0},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_acquired_model_summary_states_the_front_is_unknown_when_nothing_supplies_it(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _acquire_model(app, client, monkeypatch)

    assert body["model_geometry"]["front_axis"] is None
    note = body["measurement_note"].casefold()
    assert "front" in note and "unknown" in note


def test_acquired_model_summary_does_not_claim_a_facing_it_cannot_know(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    note = _acquire_model(app, client, monkeypatch)["measurement_note"]

    assert not re.search(
        r"(model|asset|it)\s+(faces|fronts)\s+[+-][xyz]|front\s+(is|faces)\s+[+-][xyz]",
        note, re.IGNORECASE,
    ), f"the summary asserts a front it has no metadata for: {note!r}"


def test_measure_asset_summary_states_the_front_is_unknown_without_metadata(
    app: FastAPI, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _acquire_model(app, client, monkeypatch)
    route = _op(app, "measure_asset")

    response = client.get(
        route.path.replace("{project_id}", "p1").replace("{asset_id}", "measured-model"),
        headers={TOKEN_HEADER: TOKEN},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_geometry"]["front_axis"] is None
    note = str(body.get("measurement_note", "")).casefold()
    assert "front" in note and "unknown" in note, (
        f"measure_asset gave no front-unknown note; observed {body.get('measurement_note')!r}"
    )


# --- item 3: AgX is not forced to Standard -------------------------------------------------------


def _assigned_view_transforms(source: str) -> list[object]:
    values: list[object] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "view_transform":
                    values.append(ast.literal_eval(node.value)
                                  if isinstance(node.value, ast.Constant) else ast.dump(node.value))
    return values


def test_location_inspector_does_not_force_the_standard_view_transform() -> None:
    source = Path(location_inspector.__file__).read_text(encoding="utf-8")

    assert "Standard" not in _assigned_view_transforms(source), (
        "the inspector still overrides the saved scene's view transform with Standard"
    )


def test_a_scene_build_does_not_force_standard_on_the_authored_view() -> None:
    from orchestrator.adapters.blender import worker

    tree = ast.parse(Path(worker.__file__).read_text(encoding="utf-8"))
    function = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_configure_scene_view"
    )
    source = ast.get_source_segment(Path(worker.__file__).read_text(encoding="utf-8"), function)

    build_branch = source[source.index('"build_scene"'):]
    first_else = build_branch.index("else:")
    assert "Standard" not in build_branch[:first_else], (
        "build_scene path overwrites the authored view transform"
    )


def test_a_plan_without_an_explicit_transform_carries_none_so_the_default_is_kept() -> None:
    from orchestrator.adapters.blender.scene import build_scene_plan
    from tests.location_support import render_request

    plan = build_scene_plan(render_request(mode="still"))

    assert plan["render_settings"]["view_transform"] is None


@pytest.mark.parametrize("transform", ["AgX", "Filmic", "Standard"])
def test_an_explicit_transform_choice_reaches_the_plan(transform: str) -> None:
    from orchestrator.adapters.blender.scene import build_scene_plan
    from tests.location_support import render_request

    plan = build_scene_plan(render_request(mode="still", view_transform=transform))

    assert plan["render_settings"]["view_transform"] == transform
