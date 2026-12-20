"""Pure/fake-bpy checks for A1.8/A1.12 model facing and MatFuse overlays.

Assumptions: the existing worker seam remains ``_import_gltf_asset`` and imported
ObjectSpec dictionaries carry ``front_yaw_deg`` and the resolved ``surface_detail`` mapping.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tests.service.test_asset_contract import _tiny_glb


def _tiny_glb_with_uvs(bounds: tuple[float, float, float]) -> bytes:
    """Add a real TEXCOORD_0 accessor for the surface-detail overlay fixture."""
    raw = _tiny_glb(bounds)
    json_length, _json_kind = struct.unpack_from("<I4s", raw, 12)
    document = json.loads(raw[20:20 + json_length])
    binary_header = 20 + json_length
    binary_length, _binary_kind = struct.unpack_from("<I4s", raw, binary_header)
    binary_start = binary_header + 8
    binary = bytearray(raw[binary_start:binary_start + binary_length])
    binary = binary[:document["buffers"][0]["byteLength"]]
    uvs = b"".join(struct.pack("<2f", *uv) for uv in (
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
    ))
    uv_view_index = len(document["bufferViews"])
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": len(binary), "byteLength": len(uvs), "target": 34962,
    })
    binary.extend(uvs)
    uv_accessor_index = len(document["accessors"])
    document["accessors"].append({
        "bufferView": uv_view_index, "componentType": 5126, "count": 8, "type": "VEC2",
    })
    document["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = uv_accessor_index
    document["buffers"][0]["byteLength"] = len(binary)
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    binary_chunk = bytes(binary) + b"\0" * ((-len(binary)) % 4)
    total_length = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)
    return b"".join((
        struct.pack("<4sII", b"glTF", 2, total_length),
        struct.pack("<I4s", len(json_chunk), b"JSON"), json_chunk,
        struct.pack("<I4s", len(binary_chunk), b"BIN\0"), binary_chunk,
    ))


class _Vector:
    def __init__(self, values: Any) -> None:
        self.values = tuple(float(value) for value in values)

    def __iter__(self):
        return iter(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]

    def __add__(self, other: "_Vector") -> "_Vector":
        return _Vector(a + b for a, b in zip(self.values, other.values))

    def __sub__(self, other: "_Vector") -> "_Vector":
        return _Vector(a - b for a, b in zip(self.values, other.values))

    def __neg__(self) -> "_Vector":
        return _Vector(-value for value in self.values)

    def __mul__(self, factor: float) -> "_Vector":
        return _Vector(value * factor for value in self.values)

    __rmul__ = __mul__


class _Matrix:
    def __init__(self, rows: tuple[tuple[float, ...], ...]) -> None:
        self.rows = rows

    @classmethod
    def Identity(cls, size: int) -> "_Matrix":
        return cls(tuple(tuple(1.0 if row == col else 0.0 for col in range(size))
                         for row in range(size)))

    @classmethod
    def Translation(cls, offset: _Vector) -> "_Matrix":
        out = [list(row) for row in cls.Identity(4).rows]
        for axis in range(3):
            out[axis][3] = offset[axis]
        return cls(tuple(tuple(row) for row in out))

    @classmethod
    def Scale(cls, factors: tuple[float, float, float]) -> "_Matrix":
        return cls(((factors[0], 0.0, 0.0, 0.0),
                    (0.0, factors[1], 0.0, 0.0),
                    (0.0, 0.0, factors[2], 0.0),
                    (0.0, 0.0, 0.0, 1.0)))

    @classmethod
    def Rotation(cls, angle: float, size: int, axis: Any) -> "_Matrix":
        axis_value = axis if isinstance(axis, str) else tuple(axis)
        if size != 4 or axis_value not in ("Z", (0, 0, 1), (0.0, 0.0, 1.0)):
            raise AssertionError(f"fake supports only 4x4 +Z rotation, got size={size}, axis={axis!r}")
        c, s = math.cos(angle), math.sin(angle)
        return cls(((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)))

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, _Matrix):
            rows = []
            for row in range(4):
                rows.append(tuple(sum(self.rows[row][k] * other.rows[k][col]
                                      for k in range(4)) for col in range(4)))
            return _Matrix(tuple(rows))
        point = tuple(other) + (1.0,)
        values = tuple(sum(self.rows[row][col] * point[col] for col in range(4))
                       for row in range(3))
        return _Vector(values)

    def copy(self) -> "_Matrix":
        return _Matrix(tuple(tuple(row) for row in self.rows))


class _Euler:
    def __init__(self, values: Any, _order: str = "XYZ") -> None:
        self.values = tuple(float(value) for value in values)

    def __iter__(self):
        return iter(self.values)

    def to_matrix(self) -> _Matrix:
        return _Matrix.Rotation(self.values[2], 4, "Z")

    def to_4x4(self) -> _Matrix:
        return self.to_matrix()


def _corners() -> list[tuple[float, float, float]]:
    return [
        (x, y, z)
        for x in (-2.0, 2.0)
        for y in (-0.5, 0.5)
        for z in (0.0, 2.0)
    ]


class _Socket:
    def __init__(self, default_value: Any = None) -> None:
        self.default_value = default_value


class _Sockets(dict[str, _Socket]):
    def __getitem__(self, key: str) -> _Socket:
        if key not in self:
            self[key] = _Socket()
        return super().__getitem__(key)


class _Node:
    def __init__(self, kind: str, name: str | None = None) -> None:
        self.bl_idname = kind
        self.type = {
            "ShaderNodeBsdfPrincipled": "BSDF_PRINCIPLED",
            "ShaderNodeNormalMap": "NORMAL_MAP",
            "ShaderNodeTexImage": "TEX_IMAGE",
        }.get(kind, kind)
        self.name = name or kind
        self.image = None
        self.inputs = _Sockets()
        self.outputs = _Sockets()
        if kind == "ShaderNodeBsdfPrincipled":
            self.inputs.update({
                "Base Color": _Socket((0.1, 0.2, 0.3, 1.0)),
                "Metallic": _Socket(0.27),
                "Roughness": _Socket(0.6),
                "Normal": _Socket(None),
            })
            self.outputs["BSDF"] = _Socket()
        elif kind == "ShaderNodeNormalMap":
            self.inputs.update({"Strength": _Socket(1.0), "Color": _Socket()})
            self.outputs["Normal"] = _Socket()
        elif kind == "ShaderNodeTexImage":
            self.inputs["Vector"] = _Socket()
            self.outputs["Color"] = _Socket()


class _Nodes(list[_Node]):
    def new(self, type: str | None = None, **kwargs: Any) -> _Node:
        node = _Node(type or kwargs["type"])
        self.append(node)
        return node

    def get(self, name: str) -> _Node | None:
        return next((item for item in self if item.name == name), None)


class _Links(list[tuple[_Socket, _Socket]]):
    def new(self, source: _Socket, destination: _Socket) -> None:
        self.append((source, destination))


class _Material:
    def __init__(self, name: str, principled_count: int = 1) -> None:
        self.name = name
        self.use_nodes = True
        self.node_tree = type("Tree", (), {"nodes": _Nodes(), "links": _Links()})()
        for index in range(principled_count):
            self.node_tree.nodes.append(_Node("ShaderNodeBsdfPrincipled", f"Principled {index}"))

    def as_pointer(self) -> int:
        return id(self)

    def copy(self) -> "_Material":
        copied = _Material(self.name, principled_count=0)
        copied.node_tree.nodes.extend(
            _Node(node.bl_idname, node.name) for node in self.node_tree.nodes
        )
        return copied


class _MaterialSlot:
    def __init__(self, material: _Material) -> None:
        self.material = material


class _MeshData:
    def __init__(self, materials: list[_Material] | None = None) -> None:
        self.materials = list(materials or [])
        self.polygons: list[Any] = []
        self.uv_layers: list[object] = []

    def copy(self) -> "_MeshData":
        copied = _MeshData(self.materials)
        copied.polygons = list(self.polygons)
        copied.uv_layers = list(self.uv_layers)
        return copied


class _Object:
    def __init__(self, name: str, *, mesh: bool = False, materials: list[_Material] | None = None) -> None:
        self.name = name
        self.type = "MESH" if mesh else "EMPTY"
        self.bound_box = _corners() if mesh else []
        self._matrix_world = _Matrix.Identity(4)
        self._parent = None
        self._local_matrix = _Matrix.Identity(4)
        self.data = _MeshData(materials)
        self.material_slots = [_MaterialSlot(material) for material in self.data.materials]
        self.location = (0.0, 0.0, 0.0)
        self.scale = (1.0, 1.0, 1.0)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.custom: dict[str, Any] = {}

    @property
    def parent(self):
        return self._parent

    @parent.setter
    def parent(self, value) -> None:
        self._parent = value
        if value is not None:
            self._local_matrix = self._matrix_world.copy()

    @property
    def matrix_world(self) -> _Matrix:
        if self._parent is not None:
            return _object_transform(self._parent) @ self._local_matrix
        return _object_transform(self)

    @matrix_world.setter
    def matrix_world(self, value: _Matrix) -> None:
        if self._parent is not None:
            self._local_matrix = value.copy()
            return
        self._matrix_world = value.copy()
        self.location = (0.0, 0.0, 0.0)
        self.scale = (1.0, 1.0, 1.0)
        self.rotation_euler = (0.0, 0.0, 0.0)

    def __getitem__(self, key: str) -> Any:
        return self.custom[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.custom[key] = value


class _Image:
    def __init__(self, path: str) -> None:
        self.filepath = path
        self.size = (256, 256)
        self.colorspace_settings = type("ColorSpace", (), {"name": "sRGB"})()
        self.packed_file = None

    def pack(self) -> None:
        self.packed_file = object()


class _Bpy:
    def __init__(self) -> None:
        self.materials = [
            _Material("imported-one", principled_count=2),
            _Material("imported-two", principled_count=1),
        ]
        self.imported = _Object("source-mesh", mesh=True, materials=self.materials)
        self.scene = type("Scene", (), {})()
        self.scene.objects = []
        self.scene.collection = type("Collection", (), {})()
        self.scene.collection.objects = type("Objects", (), {
            "link": lambda _self, obj: self.scene.objects.append(obj),
        })()
        self.data = type("Data", (), {})()
        self.data.objects = type("Objects", (), {"new": lambda _self, name, _data: _Object(name)})()
        self.data.images = type("Images", (), {"load": lambda _self, path, **_kwargs: _Image(path)})()
        self.context = type("Context", (), {"view_layer": type(
            "ViewLayer", (), {"update": lambda _self: None})()})()
        self.ops = type("Ops", (), {})()
        self.ops.import_scene = type("Import", (), {})()
        self.ops.import_scene.gltf = self._import

    def _import(self, *, filepath: str) -> set[str]:
        raw = Path(filepath).read_bytes()
        json_length, _json_kind = struct.unpack_from("<I4s", raw, 12)
        document = json.loads(raw[20:20 + json_length])
        primitive = document["meshes"][0]["primitives"][0]
        if "TEXCOORD_0" in primitive.get("attributes", {}):
            self.imported.data.uv_layers = [object()]
        self.scene.objects.append(self.imported)
        return {"FINISHED"}


def _math_types() -> tuple[type[_Matrix], type[_Euler], type[_Vector]]:
    return _Matrix, _Euler, _Vector


def _object_transform(obj: _Object) -> _Matrix:
    rotation = obj.rotation_euler.to_4x4() if hasattr(obj.rotation_euler, "to_4x4") else _Euler(obj.rotation_euler).to_4x4()
    return (
        _Matrix.Translation(_Vector(obj.location))
        @ rotation
        @ _Matrix.Scale(tuple(float(value) for value in obj.scale))
    )


def _worker():
    return importlib.import_module("orchestrator.adapters.blender.worker")


@pytest.mark.parametrize(
    ("yaw", "expected_bounds", "expected_scale", "expected_landmark"),
    [
        # Landmark (2, 0.5, 2) rotated counter-clockwise about +Z, centred on the
        # rotated bounds, then scaled by the fit factors asserted alongside it.
        (0, (4.0, 1.0, 2.0), (0.5, 4.0, 1.0), (1.0, 2.0, 1.0)),
        (90, (1.0, 4.0, 2.0), (2.0, 1.0, 1.0), (-1.0, 2.0, 1.0)),
        (180, (4.0, 1.0, 2.0), (0.5, 4.0, 1.0), (-1.0, -2.0, 1.0)),
        (270, (1.0, 4.0, 2.0), (2.0, 1.0, 1.0), (1.0, -2.0, 1.0)),
    ],
)
def test_asymmetric_mesh_facing_precedes_exact_fit_at_all_four_yaws(
    tmp_path: Path,
    yaw: int,
    expected_bounds: tuple[float, float, float],
    expected_scale: tuple[float, float, float],
    expected_landmark: tuple[float, float, float],
) -> None:
    worker = _worker()
    mesh_path = tmp_path / "asymmetric.glb"
    mesh_path.write_bytes(_tiny_glb((4.0, 1.0, 2.0)))
    bpy = _Bpy()
    matrix, euler, vector = _math_types()
    spec = {
        "asset_id": "asymmetric-prop",
        "asset_path": str(mesh_path),
        "name": "AsymmetricProp",
        "dimensions": (2.0, 4.0, 2.0),
        "location": (0.0, 0.0, 0.0),
        "rotation": (0.0, 0.0, 0.0),
        "front_yaw_deg": yaw,
    }

    root, imported = worker._import_gltf_asset(bpy, matrix, euler, vector, bpy.scene, spec)

    assert imported == [bpy.imported]
    assert tuple(root["cctv_source_dimensions"]) == pytest.approx(expected_bounds)
    assert tuple(root.scale) == pytest.approx(expected_scale)
    assert tuple(imported[0].matrix_world @ vector((2.0, 0.5, 2.0))) == pytest.approx(
        expected_landmark
    ), "front yaw did not follow the +Z counter-clockwise convention before centering and fit"


def test_absent_model_frame_preserves_existing_fit_and_placement_rotation(tmp_path: Path) -> None:
    worker = _worker()
    mesh_path = tmp_path / "no-frame.glb"
    mesh_path.write_bytes(_tiny_glb((4.0, 1.0, 2.0)))
    bpy = _Bpy()
    matrix, euler, vector = _math_types()
    spec = {
        "asset_id": "no-frame-prop",
        "asset_path": str(mesh_path),
        "name": "NoFrameProp",
        "dimensions": (2.0, 4.0, 2.0),
        "location": (1.0, 2.0, 3.0),
        "rotation": (0.0, 0.0, 0.25),
    }

    root, _imported = worker._import_gltf_asset(bpy, matrix, euler, vector, bpy.scene, spec)

    assert tuple(root["cctv_source_dimensions"]) == pytest.approx((4.0, 1.0, 2.0))
    assert tuple(root.scale) == pytest.approx((0.5, 4.0, 1.0))
    assert tuple(root.rotation_euler) == pytest.approx((0.0, 0.0, 0.25))


def test_surface_detail_wires_opengl_normal_and_roughness_into_every_principled(
    tmp_path: Path,
) -> None:
    worker = _worker()
    mesh_path = tmp_path / "overlay.glb"
    mesh_path.write_bytes(_tiny_glb_with_uvs((2.0, 1.0, 1.0)))
    normal_path, roughness_path = tmp_path / "normal.png", tmp_path / "roughness.png"
    Image.new("RGB", (256, 256), (128, 128, 255)).save(normal_path, format="PNG")
    Image.new("RGB", (256, 256), (180, 180, 180)).save(roughness_path, format="PNG")
    normal_hash = hashlib.sha256(normal_path.read_bytes()).hexdigest()
    roughness_hash = hashlib.sha256(roughness_path.read_bytes()).hexdigest()
    surface_detail = {
        "normal_path": str(normal_path),
        "normal_sha256": normal_hash,
        "roughness_path": str(roughness_path),
        "roughness_sha256": roughness_hash,
        "strength": 0.62,
    }
    bpy = _Bpy()
    worker._create_object(
        bpy, _Matrix, _Euler, _Vector, bpy.scene,
        {
            "kind": "box",
            "asset_id": "overlay-prop",
            "asset_path": str(mesh_path),
            "name": "OverlayProp",
            "dimensions": (2.0, 1.0, 1.0),
            "location": (0.0, 0.0, 0.0),
            "rotation": (0.0, 0.0, 0.0),
            "surface_detail": surface_detail,
        },
        materials={},
        mode="master",
    )

    principals = [node for slot in bpy.imported.material_slots
                  for node in slot.material.node_tree.nodes
                  if node.type == "BSDF_PRINCIPLED"]
    assert len(principals) == 3
    for slot in bpy.imported.material_slots:
        material = slot.material
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        normal_image = next(node for node in nodes
                            if node.type == "TEX_IMAGE" and node.image.filepath == str(normal_path))
        roughness_image = next(node for node in nodes
                               if node.type == "TEX_IMAGE" and node.image.filepath == str(roughness_path))
        assert normal_image.image.colorspace_settings.name == "Non-Color"
        assert roughness_image.image.colorspace_settings.name == "Non-Color"
        normal_maps = [node for node in nodes if node.type == "NORMAL_MAP"]
        assert normal_maps
        assert any(
            node.inputs["Strength"].default_value == pytest.approx(0.62)
            and (normal_image.outputs["Color"], node.inputs["Color"]) in links
            for node in normal_maps
        )
        for principled in (node for node in nodes if node.type == "BSDF_PRINCIPLED"):
            assert any((node.outputs["Normal"], principled.inputs["Normal"]) in links
                       for node in normal_maps)
            assert (roughness_image.outputs["Color"], principled.inputs["Roughness"]) in links
            assert principled.inputs["Base Color"].default_value == (0.1, 0.2, 0.3, 1.0)
            assert principled.inputs["Metallic"].default_value == pytest.approx(0.27)
            assert not any(destination in (principled.inputs["Base Color"], principled.inputs["Metallic"])
                           for _source, destination in links)


def test_surface_detail_map_hash_mismatch_is_refused_before_map_use(tmp_path: Path) -> None:
    worker = _worker()
    mesh_path = tmp_path / "tampered.glb"
    mesh_path.write_bytes(_tiny_glb((2.0, 1.0, 1.0)))
    normal_path, roughness_path = tmp_path / "normal.png", tmp_path / "roughness.png"
    Image.new("RGB", (256, 256), (128, 128, 255)).save(normal_path, format="PNG")
    Image.new("RGB", (256, 256), (180, 180, 180)).save(roughness_path, format="PNG")
    bad = {
        "normal_path": str(normal_path), "normal_sha256": "0" * 64,
        "roughness_path": str(roughness_path),
        "roughness_sha256": hashlib.sha256(roughness_path.read_bytes()).hexdigest(),
        "strength": 0.35,
    }
    bpy = _Bpy()

    with pytest.raises((RuntimeError, ValueError), match="normal|checksum|hash|surface"):
        worker._create_object(
            bpy, _Matrix, _Euler, _Vector,
            bpy.scene,
            {"kind": "box", "asset_id": "tampered", "asset_path": str(mesh_path),
             "name": "Tampered", "dimensions": (2, 1, 1), "location": (0, 0, 0),
             "rotation": (0, 0, 0), "surface_detail": bad},
            materials={}, mode="master",
        )

