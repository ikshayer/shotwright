"""S2a items 3 and 4 at the worker seam: physical checks warn, placement is reported.

Written from the S2a brief only. The Blender worker functions are driven with a small
fake of mathutils/BVH/bpy built from axis-aligned boxes; Blender itself is never started.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.adapters.blender.test_model_frame_and_surface_detail import (
    _Bpy,
    _Euler,
    _Matrix,
    _tiny_glb,
)


def _worker():
    return importlib.import_module("orchestrator.adapters.blender.worker")


# --- tiny math and geometry fakes ---------------------------------------------------------


class Vec:
    def __init__(self, values: Any) -> None:
        self.v = tuple(float(value) for value in values)

    x = property(lambda self: self.v[0])
    y = property(lambda self: self.v[1])
    z = property(lambda self: self.v[2])

    def __iter__(self):
        return iter(self.v)

    def __getitem__(self, index: int) -> float:
        return self.v[index]

    def __len__(self) -> int:
        return 3

    def __add__(self, other: Any) -> Vec:
        return Vec(a + b for a, b in zip(self.v, other))

    def __sub__(self, other: Any) -> Vec:
        return Vec(a - b for a, b in zip(self.v, other))

    def __mul__(self, factor: float) -> Vec:
        return Vec(a * factor for a in self.v)

    __rmul__ = __mul__

    def __neg__(self) -> Vec:
        return Vec(-a for a in self.v)

    def dot(self, other: Any) -> float:
        return sum(a * b for a, b in zip(self.v, other))

    @property
    def length(self) -> float:
        return math.sqrt(self.dot(self))

    def normalized(self) -> Vec:
        length = self.length
        return Vec(a / length for a in self.v)

    def copy(self) -> Vec:
        return Vec(self.v)


class Box:
    """Axis-aligned box standing in for a closed mesh BVH."""

    def __init__(self, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
        self.lo, self.hi = tuple(lo), tuple(hi)

    def _inside(self, p: Any) -> bool:
        return all(self.lo[i] < p[i] < self.hi[i] for i in range(3))

    def ray_cast(self, origin: Any, direction: Any, max_distance: float = 1e9):
        inside = self._inside(origin)
        t_enter, t_exit = -math.inf, math.inf
        enter_axis = exit_axis = None
        enter_sign = exit_sign = 1.0
        for axis in range(3):
            o, d = origin[axis], direction[axis]
            if abs(d) < 1e-12:
                if not (self.lo[axis] <= o <= self.hi[axis]):
                    return None, None, None, None
                continue
            t1, t2 = (self.lo[axis] - o) / d, (self.hi[axis] - o) / d
            near, far = (t1, t2) if t1 <= t2 else (t2, t1)
            near_sign = -1.0 if d > 0 else 1.0  # outward normal of the near face
            far_sign = 1.0 if d > 0 else -1.0
            if near > t_enter:
                t_enter, enter_axis, enter_sign = near, axis, near_sign
            if far < t_exit:
                t_exit, exit_axis, exit_sign = far, axis, far_sign
        if t_enter > t_exit:
            return None, None, None, None
        if inside:
            t, axis, sign = t_exit, exit_axis, exit_sign
        else:
            if t_exit < 0 or t_enter < 0:
                return None, None, None, None
            t, axis, sign = t_enter, enter_axis, enter_sign
        if t is None or t > max_distance or axis is None:
            return None, None, None, None
        normal = [0.0, 0.0, 0.0]
        normal[axis] = sign
        location = Vec(origin[i] + direction[i] * t for i in range(3))
        return location, Vec(normal), 0, t

    def find_nearest(self, point: Any, max_distance: float = 1e9):
        clamped = [min(max(point[i], self.lo[i]), self.hi[i]) for i in range(3)]
        if clamped == [point[i] for i in range(3)]:  # inside: nearest face
            best = min(
                ((point[i] - self.lo[i], i, self.lo[i]) for i in range(3)),
                key=lambda item: item[0],
            )
            best_hi = min(
                ((self.hi[i] - point[i], i, self.hi[i]) for i in range(3)),
                key=lambda item: item[0],
            )
            distance, axis, plane = min(best, best_hi, key=lambda item: item[0])
            location = [point[i] for i in range(3)]
            location[axis] = plane
            return Vec(location), Vec((0, 0, 1)), 0, distance
        location = Vec(clamped)
        return location, Vec((0, 0, 1)), 0, (Vec(point) - location).length

    def overlap(self, other: Box) -> list[tuple[int, int]]:
        if all(self.lo[i] < other.hi[i] and other.lo[i] < self.hi[i] for i in range(3)):
            return [(0, 0)]
        return []


def entry(
    name: str, lo: tuple[float, float, float], hi: tuple[float, float, float], *,
    structure: bool = False, figure: bool = False, owner: str | None = None,
    samples: list[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    box = Box(lo, hi)
    corners = samples if samples is not None else [
        (x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])
    ]
    return {
        "object": SimpleNamespace(name=name),
        "bvh": box,
        "components": [{"bvh": box}],
        "transparent_face_indices": set(),
        "world_min": list(lo),
        "world_max": list(hi),
        "figure": figure,
        "structure": structure,
        "owner_name": owner or name,
        "sample_points": [Vec(corner) for corner in corners],
    }


# --- camera pose checks: warnings, never failures -----------------------------------------


class _Rot:
    def __matmul__(self, vector: Any) -> Vec:
        return Vec(vector)  # identity: camera looks down -Z, right +X, up +Y


def _camera_bpy(position: tuple[float, float, float]):
    camera = SimpleNamespace(
        matrix_world=SimpleNamespace(translation=Vec(position), to_3x3=lambda: _Rot()),
        data=SimpleNamespace(lens=50.0, sensor_width=36.0),
    )
    scene = SimpleNamespace(
        camera=camera,
        render=SimpleNamespace(resolution_x=1920, resolution_y=1080),
        frame_set=lambda _frame: None,
    )
    return SimpleNamespace(context=SimpleNamespace(
        scene=scene, view_layer=SimpleNamespace(update=lambda: None),
    ))


def _pose_check(entries: list[dict[str, Any]], position=(0.0, 0.0, 0.0)) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    returned = _worker()._camera_pose_geometry(
        _camera_bpy(position), Vec, entries, 1, metadata, max_distance=100.0,
    )
    assert returned is not None
    return metadata


def _codes(metadata: dict[str, Any]) -> list[str]:
    return [item["code"] for item in metadata.get("warning_details", [])]


def test_camera_inside_a_solid_is_a_warning_with_measured_numbers_not_a_failure() -> None:
    room = entry("Wardrobe", (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), structure=True)

    metadata = _pose_check([room])

    assert "camera_inside_solid" in _codes(metadata)
    detail = next(i for i in metadata["warning_details"] if i["code"] == "camera_inside_solid")
    assert detail["solids"][0]["object_name"] == "Wardrobe"
    assert detail["solids"][0]["nearest_surface_distance_m"] == pytest.approx(1.0)
    assert any("inside" in message.casefold() for message in metadata["warnings"])


def test_camera_in_open_space_inside_a_room_is_not_flagged() -> None:
    # A hollow room is modelled as four walls; the camera is in the open air between them.
    walls = [
        entry("WallN", (-5, 4, -5), (5, 5, 5), structure=True),
        entry("WallS", (-5, -5, -5), (5, -4, 5), structure=True),
        entry("Floor", (-5, -5, -6), (5, 5, -5), structure=True),
    ]

    metadata = _pose_check(walls)

    assert "camera_inside_solid" not in _codes(metadata)


def test_camera_seeing_no_structure_is_a_warning_not_a_failure() -> None:
    far_prop = entry("Prop", (-0.2, -0.2, -3.0), (0.2, 0.2, -2.0), structure=False)

    metadata = _pose_check([far_prop])

    assert "camera_sees_no_structure" in _codes(metadata)
    assert any("structure" in message.casefold() for message in metadata["warnings"])


def test_a_camera_that_sees_structure_gets_no_no_structure_warning() -> None:
    floor = entry("Floor", (-5, -5, -3.0), (5, 5, -2.0), structure=True)

    metadata = _pose_check([floor])

    assert "camera_sees_no_structure" not in _codes(metadata)


def test_a_volume_only_mesh_never_counts_as_a_solid() -> None:
    """A dust-volume box the camera sits in is excluded from the solid set entirely."""
    worker = _worker()
    surface = SimpleNamespace(is_linked=False)
    volume = SimpleNamespace(is_linked=True)
    output = SimpleNamespace(
        type="OUTPUT_MATERIAL", is_active_output=True,
        inputs={"Surface": surface, "Volume": volume},
    )
    material = SimpleNamespace(
        use_nodes=True, node_tree=SimpleNamespace(nodes=[output]),
    )
    assert worker._material_is_volume_only(material) is True

    dust = SimpleNamespace(
        name="DustVolume", type="MESH", hide_render=False, parent=None, data=SimpleNamespace(),
        modifiers=[], material_slots=[SimpleNamespace(material=material)],
        matrix_world=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    dust.evaluated_get = lambda _depsgraph: dust
    scene = SimpleNamespace(
        objects=[dust], get=lambda _key, default=None: default,
    )
    bpy = SimpleNamespace(context=SimpleNamespace(
        scene=scene, evaluated_depsgraph_get=lambda: object(),
    ))

    assert worker._mesh_bvhs(bpy, object, Vec) == []


@pytest.mark.parametrize(
    ("surface_linked", "volume_linked", "expected"),
    [(False, True, True), (True, False, False), (True, True, False), (False, False, False)],
)
def test_only_a_volume_without_a_surface_is_volume_only(
    surface_linked: bool, volume_linked: bool, expected: bool,
) -> None:
    output = SimpleNamespace(
        type="OUTPUT_MATERIAL", is_active_output=True,
        inputs={
            "Surface": SimpleNamespace(is_linked=surface_linked),
            "Volume": SimpleNamespace(is_linked=volume_linked),
        },
    )
    material = SimpleNamespace(use_nodes=True, node_tree=SimpleNamespace(nodes=[output]))
    assert _worker()._material_is_volume_only(material) is expected


def test_figure_intersecting_geometry_is_a_warning_with_depths_not_a_failure() -> None:
    worker = _worker()
    wall = entry("Wall", (-1, -1, 0), (1, 1, 3), structure=True)
    figure = entry(
        "FR20AnomalyFigureBody", (-0.2, -0.2, 0.0), (0.2, 0.2, 1.8), figure=True,
        samples=[(0.0, 0.0, 0.5), (0.1, 0.0, 1.0)],
    )
    metadata: dict[str, Any] = {}

    worker._check_figure_intersections(
        [wall, figure], 1, metadata, Vec, max_distance=100.0,
    )

    assert "figure_intersection" in _codes(metadata)
    detail = next(i for i in metadata["warning_details"] if i["code"] == "figure_intersection")
    assert detail["figure_mesh"] == "FR20AnomalyFigureBody"
    assert detail["contained_figure_sample_count"] >= 1
    assert metadata["warnings"], "the intersection must be user-visible"


def test_a_figure_standing_clear_of_geometry_has_no_intersection_warning() -> None:
    worker = _worker()
    wall = entry("Wall", (-1, -1, 0), (1, 1, 3), structure=True)
    figure = entry("FR20AnomalyFigureBody", (3, 3, 0), (3.4, 3.4, 1.8), figure=True)
    metadata: dict[str, Any] = {}

    worker._check_figure_intersections(
        [wall, figure], 1, metadata, Vec, max_distance=100.0,
    )

    assert "figure_intersection" not in _codes(metadata)


# --- placement report -----------------------------------------------------------------------


def _report(entries: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "asset_bounds": [
            {"object_name": name, "asset_id": f"asset-{name}", "anchor": "base_center",
             "fit_mode": "exact"}
            for name in names
        ],
    }
    _worker()._placement_report(entries, 1, metadata, Vec, max_distance=100.0)
    return metadata


FLOOR = ((-5.0, -5.0, -0.05), (5.0, 5.0, 0.0))


def _row(metadata: dict[str, Any], name: str) -> dict[str, Any]:
    return next(row for row in metadata["placement_report"] if row["object_name"] == name)


def test_report_gives_world_bounds_and_gap_for_a_seated_prop_with_no_warning() -> None:
    floor = entry("Floor", *FLOOR, structure=True)
    prop = entry("Chair", (0.0, 0.0, 0.002), (0.5, 0.5, 1.0))

    metadata = _report([floor, prop], ["Chair"])

    row = _row(metadata, "Chair")
    assert row["world_bounds_m"]["min"] == pytest.approx([0.0, 0.0, 0.002])
    assert row["world_bounds_m"]["max"] == pytest.approx([0.5, 0.5, 1.0])
    assert row["gap_signed_cm"] == pytest.approx(0.2, abs=1e-6)
    assert row["intersections"] == []
    assert not metadata.get("warnings")


def test_a_floating_prop_reports_its_gap_in_cm_as_a_warning() -> None:
    floor = entry("Floor", *FLOOR, structure=True)
    prop = entry("Lamp", (0.0, 0.0, 0.10), (0.3, 0.3, 0.6))

    metadata = _report([floor, prop], ["Lamp"])

    row = _row(metadata, "Lamp")
    assert row["gap_signed_cm"] == pytest.approx(10.0, abs=1e-6)
    assert any("float" in message.casefold() for message in metadata["warnings"])
    assert "placement_floating" in _codes(metadata)


def test_a_sunk_prop_reports_a_negative_gap_and_an_intersection_as_warnings() -> None:
    floor = entry("Floor", *FLOOR, structure=True)
    prop = entry("Crate", (0.0, 0.0, -0.04), (0.5, 0.5, 0.5))

    metadata = _report([floor, prop], ["Crate"])

    row = _row(metadata, "Crate")
    assert row["gap_signed_cm"] == pytest.approx(-4.0, abs=1e-6)
    assert row["intersections"], "the overlap with the floor must be reported"
    assert row["intersections"][0]["other_owner"] == "Floor"
    codes = _codes(metadata)
    assert "placement_sunk" in codes
    assert "placement_intersection" in codes


def test_two_overlapping_props_report_each_other_as_warnings() -> None:
    floor = entry("Floor", *FLOOR, structure=True)
    table = entry("Table", (0.0, 0.0, 0.0), (1.0, 1.0, 0.8))
    vase = entry("Vase", (0.5, 0.5, 0.7), (0.9, 0.9, 1.1))

    metadata = _report([floor, table, vase], ["Table", "Vase"])

    assert any(item["other_owner"] == "Table" for item in _row(metadata, "Vase")["intersections"])
    assert "placement_intersection" in _codes(metadata)


def test_reporting_never_raises_for_a_prop_with_nothing_below_it() -> None:
    prop = entry("Orphan", (0.0, 0.0, 5.0), (0.5, 0.5, 6.0))

    metadata = _report([prop], ["Orphan"])

    assert _row(metadata, "Orphan")["world_bounds_m"]["min"] == pytest.approx([0.0, 0.0, 5.0])
    assert metadata["warnings"]


# --- anchor semantics in the glTF import -----------------------------------------------------




def _import_with_anchor(tmp_path: Path, anchor: str | None):
    worker = _worker()
    path = tmp_path / "anchor.glb"
    path.write_bytes(_tiny_glb((4.0, 1.0, 2.0)))
    bpy = _Bpy()
    # Native bounds x 0..4, y 0..1, z 1..3: bbox centre (2, .5, 2), base centre (2, .5, 1),
    # model origin (0, 0, 0). All three differ, so each anchor is distinguishable.
    bpy.imported.bound_box = [
        (x, y, z) for x in (0.0, 4.0) for y in (0.0, 1.0) for z in (1.0, 3.0)
    ]
    spec: dict[str, Any] = {
        "asset_id": "anchor-prop", "asset_path": str(path), "name": "AnchorProp",
        "dimensions": (4.0, 1.0, 2.0), "location": (10.0, 20.0, 30.0),
        "rotation": (0.0, 0.0, 0.0),
    }
    if anchor is not None:
        spec["anchor"] = anchor
    root, imported = worker._import_gltf_asset(bpy, _Matrix, _Euler, Vec, bpy.scene, spec)
    mesh = imported[0]
    world = [mesh.matrix_world @ Vec(corner) for corner in mesh.bound_box]
    lo = [min(point[i] for point in world) for i in range(3)]
    hi = [max(point[i] for point in world) for i in range(3)]
    origin = mesh.matrix_world @ Vec((0.0, 0.0, 0.0))
    return lo, hi, tuple(origin)


def test_default_anchor_puts_the_bounding_box_centre_at_position(tmp_path: Path) -> None:
    lo, hi, _origin = _import_with_anchor(tmp_path, None)
    centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
    assert centre == pytest.approx([10.0, 20.0, 30.0])


def test_explicit_bbox_center_matches_the_default(tmp_path: Path) -> None:
    default = _import_with_anchor(tmp_path, None)
    explicit = _import_with_anchor(tmp_path, "bbox_center")
    assert explicit[0] == pytest.approx(default[0])
    assert explicit[1] == pytest.approx(default[1])


def test_base_center_anchor_puts_the_bottom_face_centre_at_position(tmp_path: Path) -> None:
    lo, hi, _origin = _import_with_anchor(tmp_path, "base_center")
    assert lo[2] == pytest.approx(30.0)
    assert (lo[0] + hi[0]) / 2 == pytest.approx(10.0)
    assert (lo[1] + hi[1]) / 2 == pytest.approx(20.0)


def test_origin_anchor_puts_the_model_origin_at_position(tmp_path: Path) -> None:
    _lo, _hi, origin = _import_with_anchor(tmp_path, "origin")
    assert origin == pytest.approx((10.0, 20.0, 30.0))
