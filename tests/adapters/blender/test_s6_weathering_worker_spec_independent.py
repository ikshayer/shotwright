"""S6 items 2 and 3 at the Blender worker seam, driven with the S2b fake node graph.

Written from the S6 brief only: weathering colour layers work from the surface's own colour
(grime, stains and wear never brighten; dust lifts only a little; rust keeps its own hue),
amount 0 changes nothing, and ``shading_overrides`` replaces the metallic and roughness
inputs (texture links removed) without needing any weathering amount. Blender is never started.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.adapters.blender import test_s2b_weathering_worker_spec_independent as fake
from tests.adapters.blender.test_s2b_weathering_worker_spec_independent import (
    Material,
    Obj,
    _apply,
    _principled,
    _signature,
)


@pytest.fixture(autouse=True)
def _links_know_their_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real bpy links expose ``id_data`` (their tree); the S2b fake does not."""
    original = fake.Links.new

    def new(self: Any, source: Any, target: Any) -> Any:
        link = original(self, source, target)
        link.id_data = type("Tree", (), {"links": self})()
        return link

    monkeypatch.setattr(fake.Links, "new", new)


# --- evaluating the base-colour graph at full layer strength --------------------------------


def _lerp(a: tuple[float, ...], b: tuple[float, ...], t: float) -> tuple[float, ...]:
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _evaluate(socket: Any) -> tuple[float, float, float]:
    """Colour at ``socket`` with every mask/factor driven to its maximum (1.0)."""
    if socket.links:
        node = socket.links[0].from_socket.node
        if node.bl_idname == "ShaderNodeMixRGB":
            c1 = _evaluate(node.inputs["Color1"])
            c2 = _evaluate(node.inputs["Color2"])
            fac = 1.0 if node.inputs["Fac"].links else float(node.inputs["Fac"].default_value)
            blend = node.blend_type
            if blend == "MIX":
                return _lerp(c1, c2, fac)
            if blend == "MULTIPLY":
                return _lerp(c1, tuple(a * b for a, b in zip(c1, c2)), fac)
            if blend == "ADD":
                return _lerp(c1, tuple(a + b for a, b in zip(c1, c2)), fac)
            if blend == "SATURATION":
                # Blender: keep hue and value of c1, take saturation toward c2's.
                value = max(c1)
                sat1 = 0.0 if value == 0 else (value - min(c1)) / value
                sat2 = 0.0 if max(c2) == 0 else (max(c2) - min(c2)) / max(c2)
                sat = sat1 + (sat2 - sat1) * fac
                if value == 0 or sat1 == 0:
                    return c1
                grey = (value,) * 3
                return _lerp(grey, c1, sat / sat1)
            raise AssertionError(f"unmodelled blend {blend}")
        if node.bl_idname == "ShaderNodeRGBToBW":
            r, g, b = _evaluate(node.inputs["Color"])
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            return (luma, luma, luma)
        if node.bl_idname == "ShaderNodeHueSaturation":
            raise AssertionError("unexpected saturation node in this probe")
        raise AssertionError(f"unmodelled colour node {node.bl_idname}")
    value = tuple(socket.default_value)
    return value[:3]  # type: ignore[return-value]


def _weathered_colour(base: tuple[float, float, float], weathering: dict[str, Any],
                      **material_args: Any) -> tuple[float, float, float]:
    material = Material("m", color=(*base, 1.0), **material_args)
    _apply([Obj("o", [material])], weathering)
    (shader,) = _principled(material)
    return _evaluate(shader.inputs["Base Color"])


_BASES = [
    (0.071, 0.014, 0.003),  # dark TRELLIS wood
    (0.2, 0.2, 0.2),
    (0.8, 0.6, 0.4),
]


@pytest.mark.parametrize("layer", ["grime", "stains"])
@pytest.mark.parametrize("base", _BASES)
def test_grime_and_stains_never_brighten_the_surfaces_own_colour(
    layer: str, base: tuple[float, float, float],
) -> None:
    result = _weathered_colour(base, {layer: 1.0, "seed": 1})

    assert all(r <= b + 1e-9 for r, b in zip(result, base)), (layer, base, result)
    assert result != pytest.approx(base), f"{layer} had no visible effect at full strength"


@pytest.mark.parametrize("base", _BASES[::2])
def test_wear_desaturates_the_surfaces_own_colour_without_brightening_it(
    base: tuple[float, float, float],
) -> None:
    result = _weathered_colour(base, {"wear": 1.0, "seed": 1})

    assert max(result) <= max(base) + 1e-9, (base, result)
    assert max(result) - min(result) < max(base) - min(base), "wear did not desaturate"


@pytest.mark.parametrize("layer", ["grime", "stains"])
def test_grime_and_stains_darken_by_multiplying_rather_than_mixing_to_a_fixed_colour(
    layer: str,
) -> None:
    material = Material("m", color=(0.3, 0.3, 0.3, 1.0))
    _apply([Obj("o", [material])], {layer: 0.7, "seed": 1})
    (shader,) = _principled(material)
    seen = set()
    stack = [shader.inputs["Base Color"]]
    while stack:
        for link in stack.pop().links:
            node = link.from_socket.node
            if node.bl_idname == "ShaderNodeMixRGB":
                seen.add(node.blend_type)
            stack.extend(node.inputs)

    assert "MULTIPLY" in seen
    assert "MIX" not in seen, "a layer still mixes toward a fixed colour"


def test_dust_lift_is_capped_so_a_dark_base_never_goes_beige_or_white() -> None:
    base = (0.071, 0.014, 0.003)

    result = _weathered_colour(base, {"dust": 1.0, "seed": 1})

    assert all(r >= b - 1e-9 for r, b in zip(result, base)), "dust darkened the surface"
    assert max(result) < 0.25, f"dust made dark wood pale: {result}"
    assert all(r <= max(b, 0.25) for r, b in zip(result, base)), result  # ceiling: the dust grey


def test_dust_on_a_mid_tone_stays_a_modest_lift() -> None:
    base = (0.3, 0.3, 0.3)

    result = _weathered_colour(base, {"dust": 1.0, "seed": 1})

    assert max(result) <= 0.3 * 2.0 + 0.06
    assert max(result) < 0.9


def test_rust_keeps_its_own_orange_brown_hue() -> None:
    r, g, b = _weathered_colour(
        (0.6, 0.6, 0.6), {"rust": 1.0, "seed": 1}, metallic=1.0,
    )

    assert r > g > b
    assert (r - b) / r > 0.7, "rust lost its saturation"
    assert 0.15 < g / r < 0.5


# --- zero amount means no change -------------------------------------------------------------


@pytest.mark.parametrize("weathering", [
    {},
    {"dust": 0, "grime": 0, "wear": 0, "rust": 0, "stains": 0},
    {"dust": 0.0, "grime": 0.0, "wear": 0.0, "rust": 0.0, "stains": 0.0, "seed": 7,
     "saturation": 1.0},
])
def test_every_amount_zero_adds_no_nodes_and_changes_nothing(weathering: dict[str, Any]) -> None:
    material = Material("m", color=(0.4, 0.3, 0.2, 1.0), metallic=0.5, roughness=0.3)
    before = _signature(material)

    _apply([Obj("o", [material])], weathering)

    assert _signature(material) == before
    (shader,) = _principled(material)
    assert not shader.inputs["Base Color"].links
    assert not shader.inputs["Roughness"].links
    assert not shader.inputs["Metallic"].links


# --- parameter API unchanged ----------------------------------------------------------------


def test_all_eight_weathering_parameters_are_still_accepted() -> None:
    material = Material("m")

    _apply([Obj("o", [material])], {
        "dust": 0.3, "grime": 0.4, "wear": 0.2, "rust": 0.1, "stains": 0.2,
        "tint": [0.9, 0.95, 1.0], "saturation": 0.9, "seed": 5,
    })

    assert _principled(material)[0].inputs["Base Color"].links


# --- shading_overrides ----------------------------------------------------------------------


def _textured_pbr(metallic: float = 0.9, roughness: float = 0.2) -> Material:
    material = Material("pbr", metallic=metallic, roughness=roughness)
    (shader,) = _principled(material)
    for name in ("Metallic", "Roughness"):
        image = material.node_tree.nodes.new("ShaderNodeTexImage")
        material.node_tree.links.new(image.outputs["Color"], shader.inputs[name])
    return material


def test_metallic_override_replaces_the_input_and_removes_its_texture_link() -> None:
    material = _textured_pbr()

    _apply([Obj("o", [material])], {"shading_overrides": {"metallic": 0.0}})

    (shader,) = _principled(material)
    assert not shader.inputs["Metallic"].links
    assert shader.inputs["Metallic"].default_value == 0.0
    assert shader.inputs["Roughness"].links, "an unrequested channel was touched"


def test_roughness_override_replaces_the_input_and_removes_its_texture_link() -> None:
    material = _textured_pbr()

    _apply([Obj("o", [material])], {"shading_overrides": {"roughness": 0.65}})

    (shader,) = _principled(material)
    assert not shader.inputs["Roughness"].links
    assert shader.inputs["Roughness"].default_value == pytest.approx(0.65)
    assert shader.inputs["Metallic"].links


def test_both_overrides_apply_to_every_material_slot() -> None:
    first, second = _textured_pbr(), _textured_pbr()

    _apply([Obj("o", [first, second])], {"shading_overrides": {"metallic": 0.1, "roughness": 0.8}})

    for material in (first, second):
        (shader,) = _principled(material)
        assert not shader.inputs["Metallic"].links and not shader.inputs["Roughness"].links
        assert shader.inputs["Metallic"].default_value == pytest.approx(0.1)
        assert shader.inputs["Roughness"].default_value == pytest.approx(0.8)


def test_overrides_work_without_any_weathering_amount_and_add_no_weather_nodes() -> None:
    material = Material("plain", metallic=0.95)
    before = len(material.node_tree.nodes)

    _apply([Obj("o", [material])], {"shading_overrides": {"metallic": 0.0}})

    (shader,) = _principled(material)
    assert shader.inputs["Metallic"].default_value == 0.0
    assert len(material.node_tree.nodes) == before


def test_weathering_after_an_override_still_works_alongside_it() -> None:
    material = _textured_pbr()

    _apply([Obj("o", [material])], {"dust": 0.4, "seed": 2, "shading_overrides": {"metallic": 0.0}})

    (shader,) = _principled(material)
    assert shader.inputs["Base Color"].links
    assert shader.inputs["Metallic"].default_value == 0.0


@pytest.mark.parametrize("bad", [
    {"metallic": 1.5}, {"metallic": -0.1}, {"roughness": 2}, {"roughness": float("nan")},
    {"metallic": "0"}, {"metallic": True}, {"glossiness": 0.5},
])
def test_the_worker_refuses_invalid_overrides(bad: dict[str, Any]) -> None:
    with pytest.raises(Exception) as caught:
        _apply([Obj("o", [Material("m")])], {"shading_overrides": bad}, asset_id="cab-asset")

    assert "cab-asset" in str(caught.value)


def test_override_boundaries_zero_and_one_are_accepted() -> None:
    material = _textured_pbr()

    _apply([Obj("o", [material])], {"shading_overrides": {"metallic": 1.0, "roughness": 0.0}})

    (shader,) = _principled(material)
    assert shader.inputs["Metallic"].default_value == 1.0
    assert shader.inputs["Roughness"].default_value == 0.0
