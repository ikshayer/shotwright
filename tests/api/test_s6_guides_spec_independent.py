"""S6 guide and field text: the new weathering behaviour and the material override.

Written from the S6 brief only: the scene-realism and script-fields references and the
placement field descriptions must describe weathering relative to the surface's own colour
(grime/stains/wear darken or desaturate, dust is a faint grey film, rust keeps its hue) and
document ``shading_overrides`` as the fix for TRELLIS props marked as metal.
"""

from __future__ import annotations

import re
from pathlib import Path

from orchestrator.api import mcp
from orchestrator.domain.entities import AssetPlacement, ShadingOverrides


def _reference(slug: str) -> str:
    resources_dir = Path(mcp.__file__).resolve().parent / "mcp_resources"
    entry = next(r for r in mcp.REFERENCE_RESOURCES if r.slug == slug)
    return (resources_dir / entry.file).read_text(encoding="utf-8")


def test_scene_realism_says_weathering_works_from_the_surfaces_own_colour() -> None:
    text = _reference("scene-realism").casefold()

    assert re.search(r"own colou?r", text)
    assert re.search(r"dust.{0,200}(grey|gray|film)", text, re.DOTALL)
    assert re.search(r"grime.{0,200}(darken|multipl)", text, re.DOTALL)
    assert re.search(r"wear.{0,200}desaturat", text, re.DOTALL)


def test_scene_realism_no_longer_claims_dust_lightens_toward_a_fixed_colour() -> None:
    text = _reference("scene-realism").casefold()

    assert "brown-yellow cast" not in text
    assert "lightens and desaturates their colour" not in text


def test_scene_realism_documents_shading_overrides_and_the_trellis_metal_problem() -> None:
    text = _reference("scene-realism")

    assert "shading_overrides" in text
    assert re.search(r"trellis", text, re.IGNORECASE)
    assert re.search(r"metal", text, re.IGNORECASE)
    assert "roughness" in text


def test_scene_realism_describes_the_new_turntable_view() -> None:
    text = _reference("scene-realism").casefold()

    assert re.search(r"(down|above|elevat).{0,40}(25|20|30)", text) or "looking down" in text


def test_script_fields_documents_the_shading_overrides_field() -> None:
    text = _reference("script-fields")

    assert "shading_overrides" in text
    assert "metallic" in text and "roughness" in text
    assert re.search(r"0\s*\.\.\s*1", text)


def test_script_fields_weathering_text_describes_the_own_colour_behaviour() -> None:
    text = _reference("script-fields").casefold()

    assert re.search(r"own colou?r", text)
    assert "grey" in text or "gray" in text


def test_placement_field_descriptions_carry_the_same_guidance() -> None:
    weathering = (AssetPlacement.model_fields["weathering"].description or "").casefold()
    override = (AssetPlacement.model_fields["shading_overrides"].description or "").casefold()

    assert re.search(r"own colou?r", weathering)
    assert "metallic" in override and "roughness" in override
    assert "trellis" in override
    assert "0..1" in override or "0 to 1" in override


def test_shading_overrides_model_is_exported_with_both_fields() -> None:
    assert set(ShadingOverrides.model_fields) == {"metallic", "roughness"}
