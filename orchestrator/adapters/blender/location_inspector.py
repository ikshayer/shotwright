"""Trusted, sandboxed inspection stage for an authored Location .blend."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import traceback

_GEOMETRY_TYPES = {"MESH", "CURVE", "FONT", "SURFACE", "META"}
_INTERIOR_REGIONS_PROPERTY = "shotwright_interior_regions_json"


def _inside(parent: str, child: str) -> bool:
    try:
        return os.path.commonpath((os.path.realpath(parent), os.path.realpath(child))) == os.path.realpath(parent)
    except ValueError:
        return False


def _write_json(path: str, value: object) -> None:
    if not os.path.isabs(path):
        raise RuntimeError("inspection report path must be absolute")
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _bounds(obj, Vector):
    points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    if not points:
        return None
    low = [min(float(point[axis]) for point in points) for axis in range(3)]
    high = [max(float(point[axis]) for point in points) for axis in range(3)]
    if not all(math.isfinite(value) for value in (*low, *high)):
        raise RuntimeError(f"object {obj.name!r} has non-finite world-space bounds")
    return {"min": low, "max": high}


def _read_interior_regions(scene):
    """Read and validate optional axis-aligned interior envelopes from the saved scene."""
    raw = scene.get(_INTERIOR_REGIONS_PROPERTY)
    if raw is None:
        return [], None
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > 64 * 1024:
        raise RuntimeError("Location interior region property must be UTF-8 JSON under 64 KiB")
    try:
        declared = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Location interior region property is not valid JSON") from exc
    if (
        not isinstance(declared, dict)
        or set(declared) != {"schema_version", "regions"}
        or type(declared.get("schema_version")) is not int
        or declared.get("schema_version") != 1
        or not isinstance(declared.get("regions"), list)
    ):
        raise RuntimeError("Location interior region property has an unsupported or malformed schema")

    regions = []
    seen_ids = set()

    def finite_number(value, label):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"Location interior region {label} must be a finite number of metres")
        result = float(value)
        if not math.isfinite(result):
            raise RuntimeError(f"Location interior region {label} must be a finite number of metres")
        return result

    for index, item in enumerate(declared["regions"]):
        if not isinstance(item, dict) or set(item) != {
            "id", "xy_min_m", "xy_max_m", "floor_z_m", "ceiling_z_m",
        }:
            raise RuntimeError(f"Location interior region {index} has an invalid field set")
        region_id = item.get("id")
        if not isinstance(region_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", region_id):
            raise RuntimeError(f"Location interior region {index} has an invalid id")
        if region_id in seen_ids:
            raise RuntimeError(f"Location interior region id {region_id!r} is duplicated")
        seen_ids.add(region_id)

        def point(value, label):
            if not isinstance(value, list) or len(value) != 2:
                raise RuntimeError(f"Location interior region {label} must contain [x, y] in metres")
            return [finite_number(value[axis], f"{label}[{axis}]") for axis in range(2)]

        low = point(item["xy_min_m"], "xy_min_m")
        high = point(item["xy_max_m"], "xy_max_m")
        if any(low[axis] >= high[axis] for axis in range(2)):
            raise RuntimeError(f"Location interior region {region_id!r} has invalid XY bounds")
        floor = finite_number(item["floor_z_m"], "floor_z_m")
        ceiling = finite_number(item["ceiling_z_m"], "ceiling_z_m")
        if floor >= ceiling:
            raise RuntimeError(f"Location interior region {region_id!r} must have floor below ceiling")
        regions.append({
            "id": region_id,
            "xy_min_m": low,
            "xy_max_m": high,
            "floor_z_m": floor,
            "ceiling_z_m": ceiling,
        })
    regions.sort(key=lambda item: item["id"])
    canonical = json.dumps(
        {"schema_version": 1, "regions": regions},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return regions, hashlib.sha256(canonical).hexdigest()


def _merge_bounds(bounds):
    if not bounds:
        raise RuntimeError("structure must contain at least one bounded mesh object")
    low = [min(item["min"][axis] for item in bounds) for axis in range(3)]
    high = [max(item["max"][axis] for item in bounds) for axis in range(3)]
    return {
        "min": low,
        "max": high,
        "center": [(low[axis] + high[axis]) / 2 for axis in range(3)],
        "dimensions": [high[axis] - low[axis] for axis in range(3)],
    }


def _shared_safety_policy():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "location_safety.py")
    spec = importlib.util.spec_from_file_location("_shotwright_location_safety", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("shared Location safety policy is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _collect_safety_rejections(bpy, project_root: str):
    return _shared_safety_policy().collect_safety_rejections(bpy, project_root)


def _object_rows(bpy, Vector):
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    objects = []
    mesh_bounds = []
    for obj in sorted(scene.objects, key=lambda item: item.name):
        world_bounds = _bounds(obj, Vector)
        triangles = 0
        if obj.type == "MESH":
            if world_bounds is not None:
                mesh_bounds.append(world_bounds)
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            try:
                mesh.calc_loop_triangles()
                triangles = len(mesh.loop_triangles)
            finally:
                evaluated.to_mesh_clear()
        data = getattr(obj, "data", None)
        materials = []
        for material in getattr(data, "materials", ()) if data is not None else ():
            if material is not None and material.name not in materials:
                materials.append(material.name)
        objects.append({
            "name": obj.name,
            "type": obj.type,
            "world_bounds": world_bounds,
            "material_names": materials,
            "triangle_count": triangles,
        })
    if not mesh_bounds:
        raise RuntimeError("structure build must create at least one mesh object")
    return objects, mesh_bounds, _merge_bounds(mesh_bounds)


def _focus_bounds(objects, bounds_by_object, Vector):
    rows = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        bounds = bounds_by_object[obj.name]
        dims = [bounds["max"][axis] - bounds["min"][axis] for axis in range(3)]
        rows.append((bounds, dims))
    solid_rows = [
        (bounds, dims) for bounds, dims in rows
        if dims[2] > max(0.05, max(dims[0], dims[1]) * 0.01)
    ]
    # Large, nearly zero-thickness horizontal planes (usually terrain or ground)
    # do not set the preview's center or scale when smaller content is present.
    selected = solid_rows or rows
    return _merge_bounds([row[0] for row in selected])


def _default_views(bounds):
    low, high = bounds["min"], bounds["max"]
    center = bounds["center"]
    dx, dy, dz = bounds["dimensions"]
    eye_height = low[2] + min(1.6, max(0.5, dz * 0.8))
    target_height = low[2] + min(1.3, max(0.25, dz * 0.65))
    radius = max(min(max(dx, 1.0), max(dy, 1.0)) * 0.28, 0.8)
    views = []
    for index, (dx_dir, dy_dir) in enumerate(((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)), start=1):
        position = [center[0], center[1], eye_height]
        target = [center[0] + dx_dir * radius, center[1] + dy_dir * radius, target_height]
        views.append({"name": f"interior_view_{index}", "position": position, "target": target, "lens_mm": 28.0})
    plan_height = high[2] + max(dz, 1.0) * 1.5
    plan_width = max(dx, dy * (640.0 / 360.0), 1.0) * 1.15
    views.append({
        "name": "plan",
        "position": [center[0], center[1], plan_height],
        "target": center,
        "lens_mm": 35.0,
        "ortho_scale_m": plan_width,
    })
    return views


def _camera(scene, bpy, Vector, view):
    camera_data = bpy.data.cameras.new("Shotwright location inspection camera")
    camera = bpy.data.objects.new("Shotwright location inspection camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    position = Vector(view["position"])
    target = Vector(view["target"])
    if (target - position).length <= 1e-9:
        raise RuntimeError(f"preview view {view.get('name')!r} has a degenerate view vector")
    camera.location = position
    camera.rotation_euler = (target - position).normalized().to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = float(view["lens_mm"])
    camera.data.clip_start = 0.01
    camera.data.clip_end = 10000.0
    if view.get("name") == "plan":
        camera.data.type = "ORTHO"
        camera.data.ortho_scale = float(view["ortho_scale_m"])
    return camera, camera_data


def _cutaway_objects(bpy, scene, cutoff_z=2.0):
    import bmesh

    depsgraph = bpy.context.evaluated_depsgraph_get()
    originals = list(scene.objects)
    restore = {obj.name: bool(obj.hide_render) for obj in originals}
    duplicates = []
    for obj in originals:
        if obj.type != "LIGHT":
            obj.hide_render = True
        if obj.type not in _GEOMETRY_TYPES:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        source_mesh = evaluated.to_mesh()
        try:
            bm = bmesh.new()
            bm.from_mesh(source_mesh)
            bm.transform(evaluated.matrix_world)
            geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
            bmesh.ops.bisect_plane(
                bm, geom=geom,
                plane_co=(0.0, 0.0, cutoff_z),
                plane_no=(0.0, 0.0, 1.0),
                dist=1e-6,
                clear_outer=True,
                clear_inner=False,
            )
            cut_mesh = bpy.data.meshes.new(f"{obj.name} Shotwright plan cut")
            bm.to_mesh(cut_mesh)
            bm.free()
            for material in getattr(obj.data, "materials", ()):
                cut_mesh.materials.append(material)
            duplicate = bpy.data.objects.new(f"{obj.name} Shotwright plan cut", cut_mesh)
            scene.collection.objects.link(duplicate)
            duplicates.append(duplicate)
        finally:
            evaluated.to_mesh_clear()
    return originals, restore, duplicates


def _remove_cutaway(bpy, originals, restore, duplicates):
    for duplicate in duplicates:
        mesh = duplicate.data
        bpy.data.objects.remove(duplicate, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for obj in originals:
        if obj.name in restore:
            obj.hide_render = restore[obj.name]


def _render_previews(
    bpy, Vector, scene, views, preview_paths, flat_plan_path, output_dir, content_bounds,
    *, cpu_preview=False,
):
    if len(views) != len(preview_paths):
        raise RuntimeError("preview view and output path counts do not match")
    if cpu_preview:
        scene.render.engine = "CYCLES"
        if scene.render.engine != "CYCLES":
            raise RuntimeError("Blender did not retain the required CYCLES CPU inspection engine")
        scene.cycles.device = "CPU"
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
    else:
        scene.render.engine = "BLENDER_EEVEE"
        if scene.render.engine != "BLENDER_EEVEE":
            raise RuntimeError("Blender did not retain the required BLENDER_EEVEE inspection engine")
    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_file_extension = False
    scene.render.use_overwrite = True
    scene.render.use_stamp = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    # Preserve a transform authored by the Location script. Factory startup defaults to
    # AgX, so a new scene gets the photographic default without overriding explicit picks.
    scene.frame_set(1)

    plan_width = max(
        float(content_bounds["dimensions"][0]),
        float(content_bounds["dimensions"][1]) * (640.0 / 360.0),
        1.0,
    ) * 1.15
    rows = []
    for index, (raw_view, path) in enumerate(zip(views, preview_paths)):
        view = dict(raw_view)
        if view.get("name") == "plan":
            view.setdefault("ortho_scale_m", plan_width)
        if not _inside(output_dir, path):
            raise RuntimeError(f"preview output {path!r} is outside the inspection output folder")
        originals = restore = duplicates = None
        if view.get("name") == "plan":
            originals, restore, duplicates = _cutaway_objects(bpy, scene, cutoff_z=2.0)
        camera, camera_data = _camera(scene, bpy, Vector, view)
        try:
            scene.render.filepath = path
            bpy.ops.render.render(write_still=True)
            rows.append({
                "name": view.get("name", f"view_{index + 1:02d}"),
                "path": path,
                "position": list(view["position"]),
                "target": list(view["target"]),
                "lens_mm": float(view["lens_mm"]),
                "width": 640,
                "height": 360,
                "engine": scene.render.engine,
                "device": "CPU" if cpu_preview else "engine_default",
                "cutaway_height_m": 2.0 if view.get("name") == "plan" else None,
            })
        finally:
            scene.camera = None
            bpy.data.objects.remove(camera, do_unlink=True)
            bpy.data.cameras.remove(camera_data, do_unlink=True)
            if originals is not None:
                _remove_cutaway(bpy, originals, restore, duplicates)

    # The mandatory geometry plan uses Workbench so it needs neither authored
    # lights nor material nodes, and each object stays visually distinct.
    flat_view = next((view for view in views if view.get("name") == "plan"), None)
    if flat_view is None:
        flat_view = _default_views(content_bounds)[-1]
    else:
        flat_view = dict(flat_view)
        flat_view.setdefault("ortho_scale_m", plan_width)
    if not _inside(output_dir, flat_plan_path):
        raise RuntimeError("flat-lit plan output is outside the inspection output folder")
    originals, restore, duplicates = _cutaway_objects(bpy, scene, cutoff_z=2.0)
    camera, camera_data = _camera(scene, bpy, Vector, flat_view)
    if not cpu_preview:
        scene.render.engine = "BLENDER_WORKBENCH"
        if scene.render.engine != "BLENDER_WORKBENCH":
            raise RuntimeError("Blender did not retain the required BLENDER_WORKBENCH plan engine")
        shading = scene.display.shading
        shading.type = "SOLID"
        shading.light = "STUDIO"
        shading.color_type = "RANDOM"
        shading.show_object_outline = True
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        shading.show_shadows = True
        shading.background_type = "VIEWPORT"
        shading.background_color = (0.035, 0.035, 0.035)
    try:
        scene.camera = camera
        scene.render.filepath = flat_plan_path
        bpy.ops.render.render(write_still=True)
        rows.append({
            "name": "plan_flatlit",
            "path": flat_plan_path,
            "position": list(flat_view["position"]),
            "target": list(flat_view["target"]),
            "lens_mm": float(flat_view["lens_mm"]),
            "width": 640,
            "height": 360,
            "engine": scene.render.engine,
            "device": "CPU" if cpu_preview else "engine_default",
            "lighting": "cycles_cpu_fallback" if cpu_preview else "workbench_studio",
            "color_mode": "authored_materials" if cpu_preview else "random_per_object",
            "object_outlines": not cpu_preview,
            "cavity": not cpu_preview,
            "cutaway_height_m": 2.0,
        })
    finally:
        scene.camera = None
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(camera_data, do_unlink=True)
        _remove_cutaway(bpy, originals, restore, duplicates)
    return rows


def _inspect(payload_path: str) -> None:
    report_path = None
    report = {
        "schema_version": 1,
        "success": False,
        "failure_phase": "inspection_startup",
        "opened_structure": False,
        "objects": [],
        "lights": [],
        "materials": [],
        "overall_bounds": None,
        "content_bounds": None,
        "interior_regions": [],
        "interior_regions_sha256": None,
        "previews": [],
        "warnings": [],
        "rejections": [],
        "author_folder_reparse_policy": (
            "The build is rejected if the author folder contained any reparse point."
        ),
        "author_folder_reparse_found": None,
        "traceback": None,
    }
    try:
        with open(payload_path, encoding="utf-8") as stream:
            payload = json.load(stream)
        report_path = payload["report_path"]
        reparse_found = payload.get("author_folder_reparse_found")
        if not isinstance(reparse_found, bool):
            raise RuntimeError("host did not provide the author-folder reparse-point check")
        report["author_folder_reparse_found"] = reparse_found
        if reparse_found:
            report["rejections"].append({
                "kind": "author_folder_reparse_point",
                "message": "the author folder contained a reparse point",
            })
        inspection_dir = payload["inspection_dir"]
        blend_path = payload["blend_path"]
        project_root = payload.get("project_root")
        if not isinstance(project_root, str) or not os.path.isabs(project_root):
            raise RuntimeError("inspection payload has no durable project root")
        if not all(os.path.isabs(path) for path in (inspection_dir, blend_path, report_path)):
            raise RuntimeError("inspection paths must be absolute")
        if not _inside(inspection_dir, report_path):
            raise RuntimeError("inspection report path is outside its writable folder")
        import bpy
        from mathutils import Vector

        preferences = bpy.context.preferences.filepaths
        preferences.temporary_directory = payload["temp_dir"]
        preferences.file_preview_type = "NONE"
        preferences.use_auto_save_temporary_files = False
        if hasattr(preferences, "use_auto_save"):
            preferences.use_auto_save = False
        preferences.save_version = 0
        result = bpy.ops.wm.open_mainfile(filepath=blend_path, load_ui=False, use_scripts=False)
        if "FINISHED" not in result:
            raise RuntimeError("Blender did not open the authored structure .blend")
        report["opened_structure"] = True
        report["blender_version"] = bpy.app.version_string
        with open(blend_path, "rb") as stream:
            report["structure_blend_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        report["failure_phase"] = "structure_safety_inspection"
        report["rejections"].extend(_collect_safety_rejections(bpy, project_root))
        if any(obj.type == "CAMERA" for obj in bpy.context.scene.objects) or len(bpy.data.cameras):
            report["rejections"].append({"kind": "camera", "message": "structure scripts may not create cameras"})
        if report["rejections"]:
            report["error"] = "structure rejected: " + "; ".join(
                f"{row['kind']}: {row.get('node') or row.get('name') or row.get('data_block') or row.get('owner') or row.get('scene') or row.get('node_tree') or row.get('paths') or row.get('path') or row.get('message') or row.get('data_path')}"
                for row in report["rejections"]
            )
            _write_json(report_path, report)
            raise SystemExit(2)

        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.scale_length = 1.0
        bpy.context.view_layer.update()
        report["failure_phase"] = "structure_reporting"
        report["objects"], mesh_bounds, report["overall_bounds"] = _object_rows(bpy, Vector)
        by_name = {obj.name: _bounds(obj, Vector) for obj in scene.objects if obj.type == "MESH"}
        report["content_bounds"] = _focus_bounds(list(scene.objects), by_name, Vector)
        (
            report["interior_regions"],
            report["interior_regions_sha256"],
        ) = _read_interior_regions(scene)
        report["lights"] = [
            {
                "name": obj.name,
                "type": obj.data.type,
                "world_position": [float(value) for value in obj.matrix_world.translation],
                "energy": float(getattr(obj.data, "energy", 0.0)),
                "color": [float(value) for value in obj.data.color],
            }
            for obj in sorted(scene.objects, key=lambda item: item.name) if obj.type == "LIGHT"
        ]
        report["materials"] = [
            {"name": material.name, "users": int(material.users)}
            for material in sorted(bpy.data.materials, key=lambda item: item.name)
        ]
        views = payload.get("preview_views") or _default_views(report["content_bounds"])
        cpu_preview = payload.get("cpu_preview") is True
        if cpu_preview:
            report["preview_render_device"] = "CPU"
            report["warnings"].append(
                "Location structure previews rendered on CPU because GPU admission/measurement was unavailable."
            )
        report["failure_phase"] = "inspection_preview_render"
        report["previews"] = _render_previews(
            bpy, Vector, scene, views,
            payload["preview_paths"], payload["flat_plan_path"], inspection_dir,
            report["content_bounds"], cpu_preview=cpu_preview,
        )
        report["success"] = True
        report["failure_phase"] = None
        report["determinism"] = {
            "same_inputs_repeatable_where_supported": True,
            "limitations": [
                "Blender version, driver and GPU path can change blend bytes and pixels.",
                "Build scripts may call APIs or random sources whose output is not deterministic.",
            ],
        }
    except SystemExit:
        raise
    except BaseException as exc:
        report["success"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()[-16384:]
        if report_path:
            try:
                _write_json(report_path, report)
            except BaseException:
                print("LOCATION_INSPECTOR_REPORT_WRITE_FAILED\n" + traceback.format_exc()[-4096:], file=sys.stderr)
        print("LOCATION_INSPECTOR_TRACEBACK\n" + str(report["traceback"]), file=sys.stderr, flush=True)
        raise SystemExit(1)
    _write_json(report_path, report)
    print("LOCATION_INSPECTION_COMPLETED", flush=True)


if __name__ == "__main__":
    argv = sys.argv
    try:
        payload = argv[argv.index("--") + 1]
    except (ValueError, IndexError):
        raise SystemExit("expected -- <Location inspection payload.json>")
    _inspect(payload)
