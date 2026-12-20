"""S2b item 1 at the Blender worker seam, driven with a fake node graph.

Written from the S2b brief only: weathering is applied non-destructively per placement to every
material of the object, handles plain-colour and image-textured materials, is deterministic for
a seed, and must not fail the build for a material it cannot handle. Blender is never started;
a small fake of the shader node API stands in for ``bpy``.
"""

from __future__ import annotations

import importlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from tests.adapters.blender.test_model_frame_and_surface_detail import (
    _Bpy,
    _Euler,
    _Matrix,
    _Vector,
    _tiny_glb,
)

# --- fake shader node API -----------------------------------------------------------------

_SPECS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "ShaderNodeBsdfPrincipled": (
        ("Base Color", "Metallic", "Roughness", "Normal", "Alpha"), ("BSDF",)),
    "ShaderNodeTexCoord": ((), ("Generated", "Normal", "UV", "Object", "Camera")),
    "ShaderNodeVectorMath": (("A", "B", "C"), ("Vector", "Value")),
    "ShaderNodeTexNoise": (
        ("Vector", "W", "Scale", "Detail", "Roughness", "Lacunarity"), ("Fac", "Color")),
    "ShaderNodeValToRGB": (("Fac",), ("Color", "Alpha")),
    "ShaderNodeNewGeometry": ((), ("Position", "Normal", "Tangent", "True Normal")),
    "ShaderNodeSeparateXYZ": (("Vector",), ("X", "Y", "Z")),
    "ShaderNodeMapRange": (
        ("Value", "From Min", "From Max", "To Min", "To Max"), ("Result",)),
    "ShaderNodeMath": (("A", "B", "C"), ("Value",)),
    "ShaderNodeAmbientOcclusion": (("Color", "Distance", "Normal"), ("Color", "AO")),
    "ShaderNodeMixRGB": (("Fac", "Color1", "Color2"), ("Color",)),
    "ShaderNodeHueSaturation": (("Hue", "Saturation", "Value", "Fac", "Color"), ("Color",)),
    "ShaderNodeRGBToBW": (("Color",), ("Val",)),
    "ShaderNodeTexImage": (("Vector",), ("Color", "Alpha")),
    "ShaderNodeOutputMaterial": (("Surface",), ()),
}
_TYPES = {
    "ShaderNodeBsdfPrincipled": "BSDF_PRINCIPLED", "ShaderNodeTexImage": "TEX_IMAGE",
}


class Link:
    def __init__(self, source: "Socket", target: "Socket") -> None:
        self.from_socket, self.to_socket = source, target


class Socket:
    def __init__(self, node: "Node", name: str, is_output: bool, default: Any = None) -> None:
        self.node, self.name, self.is_output = node, name, is_output
        self.default_value = default
        self.links: list[Link] = []


class Sockets(list):
    def __getitem__(self, key: Any) -> Socket:
        if isinstance(key, str):
            found = self.get(key)
            if found is None:
                raise KeyError(key)
            return found
        return super().__getitem__(key)

    def get(self, name: str, default: Any = None) -> Any:
        return next((item for item in self if item.name == name), default)


class Element:
    def __init__(self, position: float) -> None:
        self.position, self.color = position, (0.0, 0.0, 0.0, 1.0)


class Node:
    def __init__(self, bl_idname: str) -> None:
        if bl_idname not in _SPECS:
            raise AssertionError(f"the fake node API has no {bl_idname}")
        self.bl_idname = bl_idname
        self.type = _TYPES.get(bl_idname, bl_idname)
        self.name = self.label = bl_idname
        ins, outs = _SPECS[bl_idname]
        self.inputs = Sockets(Socket(self, n, False, 0.0) for n in ins)
        self.outputs = Sockets(Socket(self, n, True) for n in outs)
        self.operation = "ADD"
        self.use_clamp = False
        self.blend_type = "MIX"
        self.color_ramp = type("Ramp", (), {"elements": [Element(0.0), Element(1.0)]})()
        self.image = None


class Nodes(list):
    def new(self, bl_idname: str) -> Node:
        node = Node(bl_idname)
        self.append(node)
        return node


class Links(list):
    def new(self, source: Socket, target: Socket) -> Link:
        for existing in list(target.links):
            self.remove(existing)
        link = Link(source, target)
        self.append(link)
        source.links.append(link)
        target.links.append(link)
        return link

    def remove(self, link: Link) -> None:
        super().remove(link)
        link.from_socket.links.remove(link)
        link.to_socket.links.remove(link)


class Material:
    def __init__(self, name: str, *, principled: int = 1, color=(0.9, 0.9, 0.9, 1.0),
                 roughness: float = 0.4, metallic: float = 0.0, textured: bool = False) -> None:
        self.name = name
        self.use_nodes = True
        self.node_tree = type("Tree", (), {"nodes": Nodes(), "links": Links()})()
        self._spec = (principled, color, roughness, metallic, textured)
        for index in range(principled):
            node = self.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
            node.name = f"Principled {index}"
            node.inputs["Base Color"].default_value = color
            node.inputs["Roughness"].default_value = roughness
            node.inputs["Metallic"].default_value = metallic
            if textured:
                image = self.node_tree.nodes.new("ShaderNodeTexImage")
                image.name = "Albedo image"
                self.node_tree.links.new(image.outputs["Color"], node.inputs["Base Color"])

    def as_pointer(self) -> int:
        return id(self)

    def copy(self) -> "Material":
        principled, color, roughness, metallic, textured = self._spec
        return Material(self.name, principled=principled, color=color, roughness=roughness,
                        metallic=metallic, textured=textured)


class Mesh:
    def __init__(self, materials: list[Material]) -> None:
        self.materials = list(materials)

    def copy(self) -> "Mesh":
        return Mesh(self.materials)


class Slot:
    def __init__(self, material: Material | None) -> None:
        self.material = material


class Obj:
    def __init__(self, name: str, materials: list[Material]) -> None:
        self.name, self.type = name, "MESH"
        self.data = Mesh(materials)
        self.material_slots = [Slot(m) for m in materials]


def _worker():
    return importlib.import_module("orchestrator.adapters.blender.worker")


def _principled(material: Material) -> list[Node]:
    return [n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]


def _upstream(socket: Socket) -> set[int]:
    """Ids of every node that feeds ``socket``, transitively."""
    seen: set[int] = set()
    stack = [socket]
    while stack:
        for link in stack.pop().links:
            node = link.from_socket.node
            if id(node) not in seen:
                seen.add(id(node))
                stack.extend(node.inputs)
    return seen


def _signature(material: Material) -> list[tuple[Any, ...]]:
    def value(item: Any) -> Any:
        return tuple(item) if hasattr(item, "__iter__") and not isinstance(item, str) else item

    return [
        (n.bl_idname, n.name, n.operation, n.blend_type,
         tuple(value(s.default_value) for s in n.inputs))
        for n in material.node_tree.nodes
    ]


def _apply(objects: list[Obj], weathering: dict[str, Any], asset_id: str = "chair") -> None:
    worker = _worker()
    worker._apply_weathering(object(), objects, weathering, asset_id)


# --- application ---------------------------------------------------------------------------


@pytest.mark.parametrize("knob", ["dust", "grime", "wear", "stains"])
def test_each_amount_changes_the_base_colour_graph_of_a_plain_material(knob: str) -> None:
    material = Material("white")
    before = len(material.node_tree.nodes)

    _apply([Obj("chair", [material])], {knob: 0.8, "seed": 3})

    (shader,) = _principled(material)
    assert len(material.node_tree.nodes) > before
    assert shader.inputs["Base Color"].links, f"{knob} did not reach the albedo"


def test_dust_also_raises_roughness_through_the_graph() -> None:
    material = Material("white")

    _apply([Obj("chair", [material])], {"dust": 0.9, "seed": 1})

    (shader,) = _principled(material)
    assert shader.inputs["Roughness"].links, "dust did not drive roughness"


def test_rust_acts_on_a_metallic_material() -> None:
    material = Material("steel", metallic=1.0, color=(0.6, 0.6, 0.6, 1.0))

    _apply([Obj("tap", [material])], {"rust": 0.8, "seed": 1})

    (shader,) = _principled(material)
    assert shader.inputs["Base Color"].links


def test_tint_and_saturation_alone_are_applied() -> None:
    material = Material("white")

    _apply([Obj("chair", [material])], {"tint": [0.9, 0.85, 0.7], "saturation": 0.6})

    (shader,) = _principled(material)
    assert shader.inputs["Base Color"].links


def test_a_neutral_block_leaves_the_material_alone() -> None:
    material = Material("white")
    before = _signature(material)

    _apply([Obj("chair", [material])], {})

    assert _signature(material) == before
    assert not _principled(material)[0].inputs["Base Color"].links


def test_image_textured_albedo_stays_in_the_chain() -> None:
    material = Material("painted", textured=True)
    image = next(n for n in material.node_tree.nodes if n.type == "TEX_IMAGE")

    _apply([Obj("chair", [material])], {"dust": 0.5, "grime": 0.5, "wear": 0.5, "seed": 2})

    (shader,) = _principled(material)
    assert id(image) in _upstream(shader.inputs["Base Color"]), (
        "weathering disconnected the texture the asset ships with"
    )


def test_plain_colour_is_preserved_as_the_mixing_input() -> None:
    material = Material("red", color=(0.8, 0.1, 0.1, 1.0))

    _apply([Obj("chair", [material])], {"dust": 0.5, "seed": 2})

    (shader,) = _principled(material)
    colour_mixes = [
        n for n in material.node_tree.nodes
        if n.bl_idname in {"ShaderNodeMixRGB", "ShaderNodeHueSaturation"}
        and id(n) in _upstream(shader.inputs["Base Color"])
    ]
    carried = [
        tuple(socket.default_value) for node in colour_mixes for socket in node.inputs
        if isinstance(socket.default_value, (tuple, list)) and len(socket.default_value) == 4
    ]
    assert (0.8, 0.1, 0.1, 1.0) in carried, "the original albedo colour was lost"


def test_every_material_slot_and_every_mesh_is_weathered() -> None:
    first, second, third = Material("a"), Material("b"), Material("c")
    objects = [Obj("seat", [first, second]), Obj("leg", [third])]

    _apply(objects, {"dust": 0.7, "seed": 4})

    for material in (first, second, third):
        assert _principled(material)[0].inputs["Base Color"].links, material.name


def test_a_material_used_by_two_slots_is_weathered_once() -> None:
    shared = Material("shared")
    _apply([Obj("seat", [shared, shared])], {"dust": 0.7, "seed": 4})
    once = len(shared.node_tree.nodes)

    twice_material = Material("shared")
    _apply([Obj("seat", [twice_material])], {"dust": 0.7, "seed": 4})

    assert once == len(twice_material.node_tree.nodes)


def test_the_effect_is_deterministic_for_one_seed() -> None:
    a, b = Material("white"), Material("white")

    _apply([Obj("chair", [a])], {"dust": 0.6, "grime": 0.4, "seed": 77})
    _apply([Obj("chair", [b])], {"dust": 0.6, "grime": 0.4, "seed": 77})

    assert _signature(a) == _signature(b)


def test_two_seeds_do_not_share_one_pattern() -> None:
    a, b = Material("white"), Material("white")

    _apply([Obj("chair", [a])], {"dust": 0.6, "grime": 0.4, "seed": 1})
    _apply([Obj("chair", [b])], {"dust": 0.6, "grime": 0.4, "seed": 2})

    assert _signature(a) != _signature(b)


def test_no_uv_layer_is_needed() -> None:
    material = Material("white")
    obj = Obj("chair", [material])
    assert not hasattr(obj.data, "uv_layers")

    _apply([obj], {"dust": 0.5, "seed": 1})

    assert _principled(material)[0].inputs["Base Color"].links


@pytest.mark.parametrize(
    "bad", [{"dust": 1.5}, {"grime": -1}, {"seed": 1.5}, {"tint": [1, 1]}, {"mould": 1}],
)
def test_the_worker_refuses_a_malformed_block_with_a_clear_error(bad: dict[str, Any]) -> None:
    with pytest.raises(Exception) as caught:
        _apply([Obj("chair", [Material("white")])], bad, asset_id="chair-asset")

    assert "chair-asset" in str(caught.value)


# --- non-destructive: the stored asset and shared materials are untouched -------------------


def test_placement_setup_gives_each_placement_private_materials() -> None:
    worker = _worker()
    shared = Material("shared-by-two")
    before = _signature(shared)
    first, second = Obj("chair-a", [shared]), Obj("chair-b", [shared])

    worker._ensure_placement_materials(object(), [first], "chair")
    worker._ensure_placement_materials(object(), [second], "chair")
    _apply([first], {"dust": 0.9, "seed": 1})
    _apply([second], {"grime": 0.9, "seed": 2})

    assert first.material_slots[0].material is not shared
    assert second.material_slots[0].material is not shared
    assert first.material_slots[0].material is not second.material_slots[0].material
    assert _signature(shared) == before, "the shared source material was modified"
    assert not _principled(shared)[0].inputs["Base Color"].links


def test_placement_setup_copies_mesh_data_too() -> None:
    worker = _worker()
    material = Material("m")
    obj = Obj("chair", [material])
    original_mesh = obj.data

    worker._ensure_placement_materials(object(), [obj], "chair")

    assert obj.data is not original_mesh


# --- a material the worker cannot weather must not fail the build ---------------------------


def _import_with_weathering(tmp_path: Path, materials: list[Material], weathering: dict[str, Any]):
    worker = _worker()
    glb = tmp_path / "prop.glb"
    glb.write_bytes(_tiny_glb((1.0, 1.0, 1.0)))
    bpy = _Bpy()
    # Replace the importer's fake materials with graph-capable ones.
    obj = bpy.imported
    obj.data.materials = list(materials)
    obj.material_slots = [Slot(m) for m in materials]
    spec = {
        "asset_id": "grimy-prop", "asset_path": str(glb), "name": "Kitchen Chair",
        "dimensions": (1.0, 1.0, 1.0), "location": (0.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 0.0), "weathering": weathering,
    }
    return worker, bpy, spec


def test_weathering_on_a_material_without_a_principled_shader_does_not_fail_the_build(
    tmp_path: Path,
) -> None:
    emission_only = Material("emissive-sign", principled=0)
    worker, bpy, spec = _import_with_weathering(tmp_path, [emission_only], {"dust": 0.5})

    try:
        worker._import_gltf_asset(bpy, _Matrix, _Euler, _Vector, bpy.scene, spec)
    except Exception as exc:  # the product must skip this, not raise
        pytest.fail(
            "a weathering request on a material the worker cannot handle failed the build "
            f"instead of skipping with a warning: {type(exc).__name__}: {exc}"
        )


def test_the_skipped_material_is_reported_naming_the_placement_and_the_material(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
    recwarn: pytest.WarningsRecorder,
) -> None:
    emission_only = Material("emissive-sign", principled=0)
    worker, bpy, spec = _import_with_weathering(tmp_path, [emission_only], {"dust": 0.5})

    try:
        _root, _imported = worker._import_gltf_asset(
            bpy, _Matrix, _Euler, _Vector, bpy.scene, spec,
        )
    except Exception as exc:
        pytest.fail(f"the build raised instead of warning: {type(exc).__name__}: {exc}")

    captured = capsys.readouterr()
    channels = " ".join([
        captured.out, captured.err, caplog.text, " ".join(str(w.message) for w in recwarn),
        json.dumps(getattr(_root, "custom", {}), default=str),
    ])
    assert "emissive-sign" in channels, (
        "no warning named the skipped material (looked at stdout/stderr, logging, "
        f"warnings and the placement record); observed: {channels!r}"
    )
    assert "grimy-prop" in channels or "Kitchen Chair" in channels, (
        f"no warning named the placement; observed: {channels!r}"
    )


def test_a_placement_with_a_mix_of_weatherable_and_unweatherable_materials_still_ages_the_rest(
    tmp_path: Path,
) -> None:
    good = Material("good")
    unsupported = Material("emissive-sign", principled=0)
    worker, bpy, spec = _import_with_weathering(tmp_path, [unsupported, good], {"dust": 0.7})

    try:
        _root, imported = worker._import_gltf_asset(
            bpy, _Matrix, _Euler, _Vector, bpy.scene, spec,
        )
    except Exception as exc:
        pytest.fail(f"the build raised instead of skipping: {type(exc).__name__}: {exc}")

    weathered = [
        slot.material for obj in imported for slot in obj.material_slots
        if slot.material.name.startswith("good")
    ]
    assert weathered, "the supported material disappeared"
    assert _principled(weathered[0])[0].inputs["Base Color"].links
