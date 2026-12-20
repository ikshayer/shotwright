"""Standalone Blender-side worker. Keep imports limited to Blender and stdlib."""

from __future__ import annotations

import array
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sys
import time
import traceback


def asset_fit_factors(source_min, source_max, desired, *, fit_mode="exact") -> tuple[float, float, float]:
    """Return exact per-axis factors or one centered, proportion-preserving contain factor."""
    axes = ("x", "y", "z")
    minimum = tuple(float(value) for value in source_min)
    maximum = tuple(float(value) for value in source_max)
    target = tuple(float(value) for value in desired)
    if len(minimum) != 3 or len(maximum) != 3 or len(target) != 3:
        raise ValueError("source bounds and desired dimensions must each have three axes")

    if fit_mode not in {"exact", "contain"}:
        raise ValueError(f"unsupported fit_mode {fit_mode!r}")
    if fit_mode == "contain":
        extents = tuple(high-low for low, high in zip(minimum, maximum))
        if any(not math.isfinite(e) or e <= 1e-9 for e in extents):
            raise ValueError("source bounds contain a degenerate axis")
        factor = min(dimension/extent for dimension, extent in zip(target, extents))
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("uniform contain factor is invalid")
        return (factor, factor, factor)
    factors = []
    for axis, low, high, dimension in zip(axes, minimum, maximum, target):
        extent = high - low
        if not math.isfinite(extent) or extent <= 1e-9:
            raise ValueError(
                f"source extent on {axis} axis is degenerate ({extent!r}); "
                "declared dimensions cannot be applied"
            )
        factor = dimension / extent
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError(f"scale factor on {axis} axis is invalid ({factor!r})")
        factors.append(factor)
    return tuple(factors)


_PLACEMENT_INTERSECTION_TOLERANCE_M = 0.01
_PLACEMENT_INTERSECTION_SEARCH_LIMIT = 200
_PLACEMENT_INTERSECTION_SEARCH_RESOLUTION_M = 0.001
_PLACEMENT_TIME_BUDGET_S = 20.0
_PLACEMENT_STRUCTURE_WARNING_CAP = 3
_PLACEMENT_MIN_STRADDLE_AREA_M2 = 0.04
_PLANE_CLUSTER_MAX_ANGLE_DEG = 5.0
_PLANE_CLUSTER_OFFSET_M = 0.005
_PLANE_AXIS_LABELS = (("+X", "-X"), ("+Y", "-Y"), ("+Z", "-Z"))


class _PlacementBudgetExhausted(Exception):
    """Raised inside a placement depth search when the per-build time budget runs out."""


def _emit_warning(metadata, code, message, **measured):
    """Record a user-visible warning while keeping measured facts machine-readable."""
    if metadata is None:
        return
    details = metadata.setdefault("warning_details", [])
    warning = {"code": code, "message": message, **measured}
    details.append(warning)
    warnings = metadata.setdefault("warnings", [])
    if message not in warnings:
        warnings.append(message)


def _weathering_skipped(metadata, placement_name, asset_id, material_name, reason):
    placement = placement_name or asset_id or "<unnamed>"
    material = material_name or "<unnamed>"
    message = (
        f"weathering_skipped: placement {placement!r} material {material!r}: {reason}"
    )
    if metadata is None:
        logging.getLogger(__name__).warning(message)
        return
    details = metadata.setdefault("warning_details", [])
    detail = {
        "code": "weathering_skipped",
        "message": message,
        "asset_id": asset_id,
        "placement": placement,
        "material": material,
        "reason": reason,
    }
    if detail not in details:
        details.append(detail)
    warnings = metadata.setdefault("warnings", [])
    if message not in warnings:
        warnings.append(message)


def _shared_base_warning_payload(metadata, previous_warning_messages, previous_detail_count):
    """Select unique warnings emitted while constructing the immutable shared base."""
    warnings = [
        item for item in metadata.get("warnings", ())
        if isinstance(item, str) and item not in previous_warning_messages
    ]
    details = []
    seen_details = set()
    for item in metadata.get("warning_details", ())[previous_detail_count:]:
        if not isinstance(item, dict):
            continue
        fingerprint = json.dumps(item, sort_keys=True, separators=(",", ":"))
        if fingerprint in seen_details:
            continue
        seen_details.add(fingerprint)
        details.append(item)
        message = item.get("message")
        if isinstance(message, str) and message not in warnings:
            warnings.append(message)
    return {"warnings": warnings, "warning_details": details}


def _restore_shared_base_warnings(scene, metadata):
    """Merge warnings embedded in a cached static base into this build's metadata."""
    raw = scene.get("shotwright_shared_warnings")
    if raw is None:
        return
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("shared base contains malformed warning metadata") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"warnings", "warning_details"}
        or not isinstance(payload["warnings"], list)
        or not isinstance(payload["warning_details"], list)
    ):
        raise RuntimeError("shared base contains malformed warning metadata")
    warnings = metadata.setdefault("warnings", [])
    for message in payload["warnings"]:
        if isinstance(message, str) and message not in warnings:
            warnings.append(message)
    details = metadata.setdefault("warning_details", [])
    for detail in payload["warning_details"]:
        if isinstance(detail, dict) and detail not in details:
            details.append(detail)


def _record_figure_framing_checks(metadata, scene_data):
    checks = scene_data.get("figure_framing_checks", [])
    if not isinstance(checks, list):
        return
    target = metadata.setdefault("figure_framing_checks", [])
    for check in checks:
        if not isinstance(check, dict):
            continue
        target.append(check)
        index = check.get("subject_index")
        if check.get("minimum_distance_exceeded"):
            _emit_warning(
                metadata, "figure_minimum_distance",
                f"Figure subject {index} is closer than its requested minimum distance",
                **check,
            )
        if check.get("behind_camera"):
            _emit_warning(
                metadata, "figure_behind_camera",
                f"Figure subject {index} is behind or crosses the camera plane",
                **check,
            )
        if check.get("projected_height_exceeded"):
            _emit_warning(
                metadata, "figure_projected_height",
                f"Figure subject {index} exceeds its requested on-frame height",
                **check,
            )


# Adapted from Blender Codex MCP multi-map material and ARM channel setup (MIT;
# see THIRD_PARTY_NOTICES.md for the complete notice).
def _configure_environment(bpy, scene, spec: dict) -> None:
    """Apply a checksum-verified, packed HDRI to a new scene-owned World."""
    binding = spec.get("binding")
    path = binding.get("asset_path") if isinstance(binding, dict) else None
    expected = binding.get("asset_checksum") if isinstance(binding, dict) else None
    if not isinstance(path, str) or not os.path.isabs(path) or not isinstance(expected, str):
        raise RuntimeError("environment has no authorized absolute path/checksum binding")
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
    except OSError as exc:
        raise RuntimeError(f"environment could not be read: {exc}") from exc
    if digest.hexdigest() != expected:
        raise RuntimeError("environment checksum changed after plan authorization")
    extension = os.path.splitext(path)[1].lower()
    if extension not in {".hdr", ".exr"}:
        raise RuntimeError(f"unsupported environment format {extension!r}")
    world = bpy.data.worlds.new(f"Shotwright HDRI {spec['asset_id']}")
    world.use_nodes = True
    tree = world.node_tree
    tree.nodes.clear()
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = float(spec["rotation_rad"])
    environment = tree.nodes.new("ShaderNodeTexEnvironment")
    background = tree.nodes.new("ShaderNodeBackground")
    output = tree.nodes.new("ShaderNodeOutputWorld")
    try:
        image = bpy.data.images.load(path, check_existing=False)
        image.colorspace_settings.name = "Non-Color"
        image.pack()
        image.filepath = "//" + os.path.basename(path)
    except Exception as exc:
        raise RuntimeError(f"environment image could not be decoded, linearized, and packed: {exc}") from exc
    environment.image = image
    background.inputs["Strength"].default_value = float(spec["strength"])
    tree.links.new(coordinates.outputs["Normal"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs["Vector"], environment.inputs["Vector"])
    tree.links.new(environment.outputs["Color"], background.inputs["Color"])
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])
    scene.world = world


def _configure_pbr_material(bpy, material, spec: dict) -> None:
    """Configure one material from serialized PBR maps and verified runtime paths."""
    name = spec.get("name", "<unnamed>")
    textures = spec.get("textures")

    def fail(role: str, message: str) -> None:
        raise RuntimeError(f"material {name!r}, role {role!r}: {message}")

    if not isinstance(textures, dict):
        fail("textures", "expected an object")
    maps, bindings = textures.get("maps"), textures.get("bindings")
    roles = ("base_color", "normal_gl", "roughness", "metallic", "arm")
    if not isinstance(maps, dict) or not isinstance(bindings, dict):
        fail("textures", "maps and bindings are required")
    if not maps or maps.get("base_color") is None or set(maps) - set(roles):
        fail("textures", "invalid map roles")
    if set(bindings) != set(maps):
        fail("textures", "bindings must match map roles")
    uv = textures.get("uv_scale", (1.0, 1.0))
    strength = textures.get("normal_strength", 1.0)
    ao_strength = textures.get("ao_strength", 0.0)
    if not isinstance(uv, (list, tuple)) or len(uv) != 2 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in uv
    ):
        fail("uv", "scale must be a finite positive pair")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength < 0:
        fail("normal_gl", "strength must be finite and nonnegative")
    if isinstance(ao_strength, bool) or not isinstance(ao_strength, (int, float)) or not math.isfinite(ao_strength) or not 0 <= ao_strength <= 1:
        fail("arm", "AO strength must be in [0, 1]")
    material.use_nodes = True
    if material.node_tree is None:
        fail("surface", "node tree unavailable after enabling nodes")
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()

    def node(kind: str, role: str):
        try:
            return nodes.new(type=kind)
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            fail(role, f"node {kind} unavailable: {exc}")

    def sock(sockets, key: str, role: str):
        result = sockets.get(key)
        if result is None:
            fail(role, f"required socket {key!r} unavailable")
        return result

    def link(output, input_socket, role: str) -> None:
        try:
            links.new(output, input_socket)
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            fail(role, f"cannot connect sockets: {exc}")

    texcoord = node("ShaderNodeTexCoord", "uv")
    mapping = node("ShaderNodeMapping", "uv")
    try:
        mapping.vector_type = "POINT"
        sock(mapping.inputs, "Scale", "uv").default_value = (float(uv[0]), float(uv[1]), 1.0)
    except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
        fail("uv", f"mapping scale unavailable: {exc}")
    link(sock(texcoord.outputs, "UV", "uv"), sock(mapping.inputs, "Vector", "uv"), "uv")

    images = {}
    for role in roles:
        if role not in maps:
            continue
        binding = bindings[role]
        if not isinstance(binding, dict) or binding.get("asset_id") != maps[role]:
            fail(role, "binding ID does not match maps")
        image_path, expected = binding.get("asset_path"), binding.get("asset_checksum")
        if not isinstance(image_path, str) or not os.path.isabs(image_path) or not os.path.isfile(image_path):
            fail(role, "authorized absolute image path missing")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
            fail(role, "registered SHA256 invalid")
        digest = hashlib.sha256()
        try:
            with open(image_path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            fail(role, f"cannot read image: {exc}")
        if digest.hexdigest().lower() != expected.lower():
            fail(role, "image SHA256 differs from registered checksum")
        try:
            image = bpy.data.images.load(image_path, check_existing=False)
        except (RuntimeError, TypeError, ValueError, OSError) as exc:
            fail(role, f"image decode failed: {exc}")
        if len(image.size) < 2 or int(image.size[0]) <= 0 or int(image.size[1]) <= 0:
            fail(role, "decoded image has zero size")
        color_space = "sRGB" if role == "base_color" else "Non-Color"
        try:
            image.colorspace_settings.name = color_space
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            fail(role, f"color space {color_space!r} unavailable: {exc}")
        if image.colorspace_settings.name != color_space:
            fail(role, f"color space read back as {image.colorspace_settings.name!r}")
        try:
            image.pack()
        except (RuntimeError, OSError, ValueError) as exc:
            fail(role, f"image packing failed: {exc}")
        if image.packed_file is None:
            fail(role, "image did not pack")
        tex = node("ShaderNodeTexImage", role)
        tex.image = image
        link(sock(mapping.outputs, "Vector", role), sock(tex.inputs, "Vector", role), role)
        sock(tex.outputs, "Color", role)
        images[role] = tex

    output = node("ShaderNodeOutputMaterial", "surface")
    principled = node("ShaderNodeBsdfPrincipled", "surface")
    link(sock(principled.outputs, "BSDF", "surface"), sock(output.inputs, "Surface", "surface"), "surface")
    if "roughness" not in images and "arm" not in images:
        sock(principled.inputs, "Roughness", "surface").default_value = spec["roughness"]
    if "metallic" not in images and "arm" not in images:
        sock(principled.inputs, "Metallic", "surface").default_value = spec.get("metallic", 0.0)
    emission_strength = spec.get("emission_strength", 0.0)
    if emission_strength:
        emission = principled.inputs.get("Emission Color") or principled.inputs.get("Emission")
        if emission is not None:
            emission.default_value = tuple(spec["color"])
        strength_socket = principled.inputs.get("Emission Strength")
        if strength_socket is not None:
            strength_socket.default_value = emission_strength
    base = sock(images["base_color"].outputs, "Color", "base_color")
    if "arm" in images:
        separate = node("ShaderNodeSeparateColor", "arm")
        try:
            separate.mode = "RGB"
        except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
            fail("arm", f"Separate Color RGB mode unavailable: {exc}")
        if separate.mode != "RGB":
            fail("arm", "Separate Color did not retain RGB mode")
        link(sock(images["arm"].outputs, "Color", "arm"), sock(separate.inputs, "Color", "arm"), "arm")
        if "roughness" not in images:
            link(sock(separate.outputs, "Green", "arm"), sock(principled.inputs, "Roughness", "arm"), "arm")
        if "metallic" not in images:
            link(sock(separate.outputs, "Blue", "arm"), sock(principled.inputs, "Metallic", "arm"), "arm")
        if ao_strength > 0:
            mix = node("ShaderNodeMixRGB", "arm")
            try:
                mix.blend_type = "MULTIPLY"
                mix.inputs[0].default_value = float(ao_strength)
                color_a, color_b, result = sock(mix.inputs, "Color1", "arm"), sock(mix.inputs, "Color2", "arm"), sock(mix.outputs, "Color", "arm")
            except (RuntimeError, TypeError, ValueError, AttributeError, KeyError) as exc:
                fail("arm", f"AO multiply sockets unavailable: {exc}")
            link(base, color_a, "arm")
            link(sock(separate.outputs, "Red", "arm"), color_b, "arm")
            base = result
    link(base, sock(principled.inputs, "Base Color", "base_color"), "base_color")
    if "normal_gl" in images:
        normal = node("ShaderNodeNormalMap", "normal_gl")
        try:
            normal.space = "TANGENT"
            sock(normal.inputs, "Strength", "normal_gl").default_value = float(strength)
            if hasattr(normal, "convention"):
                normal.convention = "OPENGL"
                if normal.convention != "OPENGL":
                    fail("normal_gl", "OpenGL convention was not retained")
            # Blender Normal Map defaults to OpenGL (positive-green) tangent convention.
        except (RuntimeError, TypeError, ValueError, AttributeError, KeyError) as exc:
            fail("normal_gl", f"tangent normal setup unavailable: {exc}")
        link(sock(images["normal_gl"].outputs, "Color", "normal_gl"), sock(normal.inputs, "Color", "normal_gl"), "normal_gl")
        link(sock(normal.outputs, "Normal", "normal_gl"), sock(principled.inputs, "Normal", "normal_gl"), "normal_gl")
    if "roughness" in images:
        link(sock(images["roughness"].outputs, "Color", "roughness"), sock(principled.inputs, "Roughness", "roughness"), "roughness")
    if "metallic" in images:
        link(sock(images["metallic"].outputs, "Color", "metallic"), sock(principled.inputs, "Metallic", "metallic"), "metallic")
    material.use_nodes = True


def _create_materials(bpy, specs):
    materials = {}
    for spec in specs:
        mat = bpy.data.materials.new(spec["name"])
        mat.diffuse_color = tuple(spec["color"])
        mat.use_nodes = True
        if spec.get("textures") is not None:
            _configure_pbr_material(bpy, mat, spec)
            shader = None
        else:
            shader = mat.node_tree.nodes.get("Principled BSDF")
        if shader is not None:
            shader.inputs["Base Color"].default_value = tuple(spec["color"])
            shader.inputs["Roughness"].default_value = spec["roughness"]
            shader.inputs["Metallic"].default_value = spec.get("metallic", 0.0)
            if spec.get("emission_strength", 0.0):
                emission = shader.inputs.get("Emission Color") or shader.inputs.get(
                    "Emission"
                )
                if emission is not None:
                    emission.default_value = tuple(spec["color"])
                strength = shader.inputs.get("Emission Strength")
                if strength is not None:
                    strength.default_value = spec["emission_strength"]
            if spec.get("surface", "plain") != "plain":
                _configure_material_surface(mat, spec)
        materials[spec["name"]] = mat
    return materials


def _create_object(bpy, Matrix, Euler, Vector, scene, spec, materials, mode, metadata=None):
    kind = spec["kind"]
    if kind not in {"box", "cylinder", "sphere", "cone", "torus"}:
        raise ValueError(f"unsupported object kind {kind!r}")
    imported_objects = []
    if spec.get("asset_id") is not None:
        obj, imported_objects = _import_gltf_asset(
            bpy, Matrix, Euler, Vector, scene, spec, metadata=metadata,
        )
    else:
        if kind == "box":
            bpy.ops.mesh.primitive_cube_add(size=1, location=spec["location"])
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=32, radius=0.5, depth=1, location=spec["location"]
            )
        elif kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=32, ring_count=16, radius=0.5, location=spec["location"]
            )
        elif kind == "cone":
            bpy.ops.mesh.primitive_cone_add(
                vertices=32, radius1=0.5, radius2=0.12, depth=1, location=spec["location"]
            )
        else:
            bpy.ops.mesh.primitive_torus_add(
                major_segments=48, minor_segments=12, location=spec["location"]
            )
        obj = bpy.context.object
        obj.dimensions = tuple(spec["dimensions"])
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        obj.rotation_euler = tuple(spec.get("rotation", (0, 0, 0)))
        bevel = float(spec.get("bevel", 0))
        if bevel and kind == "box":
            mod = obj.modifiers.new(name="Soft edges", type="BEVEL")
            mod.width = min(bevel, min(spec["dimensions"]) * 0.48)
            mod.segments = 3
            obj.modifiers.new(name="Weighted normals", type="WEIGHTED_NORMAL")
        if kind == "sphere":
            for poly in obj.data.polygons:
                poly.use_smooth = True
    obj.name = spec["name"]
    if mode == "master" and not imported_objects:
        obj.data.materials.append(materials[spec["material"]])
    return obj, imported_objects


def _record_asset_bounds(metadata, obj, imported_objects, spec, Vector):
    meshes = [item for item in imported_objects if item.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"asset {spec['asset_id']!r} has no placed mesh geometry")
    points = [item.matrix_world @ Vector(corner) for item in meshes for corner in item.bound_box]
    placed_min = tuple(min(point[a] for point in points) for a in range(3))
    placed_max = tuple(max(point[a] for point in points) for a in range(3))
    metadata["asset_bounds"].append({
        "object_name": spec["name"], "asset_id": spec["asset_id"],
        "fit_mode": spec.get("fit_mode", "exact"),
        "anchor": spec.get("anchor", "bbox_center"),
        "fit_scale_factors": [float(value) for value in obj.scale],
        "source_min": list(obj.get("cctv_source_min", ())),
        "source_max": list(obj.get("cctv_source_max", ())),
        "source_dimensions": list(obj.get("cctv_source_dimensions", ())),
        "placed_world_min": list(placed_min), "placed_world_max": list(placed_max),
        "placed_dimensions": [placed_max[a]-placed_min[a] for a in range(3)],
    })


def _animate_object(obj, imported_objects, spec):
    for key in spec["keyframes"]:
        obj.location = tuple(key["location"])
        obj.keyframe_insert(data_path="location", frame=key["frame"])
    visibility_targets = imported_objects or [obj]
    for key in spec.get("visibility_keyframes", []):
        for target in visibility_targets:
            target.hide_render = not bool(key["visible"])
            target.keyframe_insert(data_path="hide_render", frame=key["frame"])
    _linearize_action(obj)
    for target in visibility_targets:
        _constantize_action_path(target, "hide_render")


def _light_energy_scale(camera_settings):
    scale = float(camera_settings["practical_light_intensity"])
    return scale * 0.35 if camera_settings["monochrome_night"] else scale


def _create_light(bpy, Vector, scene, spec, camera_settings, mode, energy_scale, metadata=None):
    light_kind = spec.get("kind", "area").upper()
    light = bpy.data.lights.new(spec["name"], type=light_kind)
    expected_energy = spec["energy"] * energy_scale
    light.energy = expected_energy
    expected_color = (
        (1.0, 1.0, 1.0)
        if mode == "preview"
        else tuple(
            _temperature_color(spec["color"], camera_settings["practical_light_color_k"])
        )
    )
    if camera_settings["monochrome_night"]:
        value = sum(expected_color) / 3
        expected_color = (value, value, value)
        light.energy = expected_energy
    light.color = expected_color
    actual_color = tuple(float(value) for value in light.color)
    if any(
        not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
        for actual, expected in zip(actual_color, expected_color)
    ):
        _emit_warning(
            metadata, "blender_property_clamped",
            f"Blender adjusted light {spec['name']!r} color",
            property=f"light.{spec['name']}.color",
            requested=list(expected_color), actual=list(actual_color),
        )
    if light_kind == "AREA":
        light.shape = "RECTANGLE"
        light.size = spec["size"]
        light.size_y = spec["size"] * 0.23
    else:
        light.shadow_soft_size = spec["size"]
    actual_size = light.size if light_kind == "AREA" else light.shadow_soft_size
    if not math.isclose(light.energy, expected_energy, rel_tol=1e-6, abs_tol=1e-6):
        _emit_warning(
            metadata, "blender_property_clamped",
            f"Blender adjusted light {spec['name']!r} energy",
            property=f"light.{spec['name']}.energy",
            requested=expected_energy, actual=float(light.energy),
        )
    if not math.isclose(actual_size, float(spec["size"]), rel_tol=1e-6, abs_tol=1e-6):
        _emit_warning(
            metadata, "blender_property_clamped",
            f"Blender adjusted light {spec['name']!r} size",
            property=f"light.{spec['name']}.size",
            requested=float(spec["size"]), actual=float(actual_size),
        )
    obj = bpy.data.objects.new(spec["name"], light)
    obj.location = spec["location"]
    if spec.get("target") is not None:
        target = Vector(spec["target"])
        if target == Vector(spec["location"]):
            raise ValueError("light target coincides with location")
        obj.rotation_euler = (
            (target - Vector(spec["location"]))
            .normalized()
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
    scene.collection.objects.link(obj)
    return obj


def _animate_light(light, spec, energy_scale):
    for key in spec.get("energy_keyframes", []):
        light.energy = float(key["energy"]) * energy_scale
        light.keyframe_insert(data_path="energy", frame=key["frame"])
    _linearize_action(light)


def _create_camera(bpy, Vector, scene, scene_data, camera_settings, metadata=None):
    camera_data = bpy.data.cameras.new("Shotwright Camera")
    camera = bpy.data.objects.new("Shotwright Camera", camera_data)
    raw_position = (
        camera_settings["camera_position"]
        if camera_settings.get("camera_position") is not None
        else scene_data.get("camera_location")
    )
    if raw_position is None:
        raise ValueError(
            "shot has no camera placement; set CameraProfile.camera_position before building the scene"
        )
    position = tuple(raw_position)
    camera.location = position
    target = Vector(scene_data["camera_target"])
    if Vector(position) == target:
        raise ValueError("camera position override coincides with target")
    camera.rotation_euler = (
        (target - Vector(position)).normalized().to_track_quat("-Z", "Y").to_euler()
    )
    camera_data.sensor_width = 36.0
    camera_data.sensor_fit = "HORIZONTAL"
    camera_data.lens = camera_settings["field_of_view_mm"]
    if not math.isclose(
        camera_data.lens, float(camera_settings["field_of_view_mm"]), rel_tol=1e-6, abs_tol=1e-6
    ):
        _emit_warning(
            metadata, "blender_property_clamped", "Blender adjusted the camera lens",
            property="camera.lens_mm", requested=float(camera_settings["field_of_view_mm"]),
            actual=float(camera_data.lens),
        )
    scene.collection.objects.link(camera)
    scene.camera = camera
    _apply_camera_dof(
        camera_data, camera_settings, math.dist(position, scene_data["camera_target"]), metadata,
    )


def _apply_camera_dof(camera_data, camera_settings, target_distance_m, metadata=None):
    dof = camera_data.dof
    aperture = camera_settings["depth_of_field"]
    distance = camera_settings.get("focus_distance_m")
    if distance is None:
        distance = target_distance_m
    dof.focus_object = None
    dof.use_dof = aperture is not None
    dof.focus_distance = distance
    if aperture is not None:
        dof.aperture_fstop = aperture
    if aperture is not None and not dof.use_dof:
        _emit_warning(
            metadata, "blender_property_clamped", "Blender could not enable depth of field",
            property="camera.dof.use_dof", requested=True, actual=bool(dof.use_dof),
        )
    for property_name, requested, actual in (
        ("camera.dof.focus_distance_m", distance, dof.focus_distance),
        ("camera.dof.aperture_fstop", aperture, dof.aperture_fstop),
    ):
        if requested is not None and not math.isclose(
            actual, requested, rel_tol=1e-6, abs_tol=1e-6,
        ):
            _emit_warning(
                metadata, "blender_property_clamped",
                f"Blender adjusted {property_name}",
                property=property_name, requested=float(requested), actual=float(actual),
            )


def _animate_camera(Vector, camera, scene_data):
    for key in scene_data.get("camera_keyframes", []):
        camera.location = tuple(key["location"])
        key_target = Vector(key["target"])
        if Vector(key["location"]) == key_target:
            raise ValueError("camera keyframe location coincides with target")
        camera.rotation_euler = (
            (key_target - Vector(key["location"]))
            .normalized()
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
        camera.keyframe_insert(data_path="location", frame=key["frame"])
        camera.keyframe_insert(data_path="rotation_euler", frame=key["frame"])
    _linearize_action(camera)


def _configure_scene_view(bpy, scene, scene_data, camera_settings, mode, metadata):
    monochrome_master = mode == "master" and camera_settings["monochrome_night"]
    _rebuild_compositor(bpy, scene)
    _configure_compositor(
        bpy,
        scene,
        camera_settings["barrel_distortion"],
        camera_settings["exposure_ev"],
        monochrome=monochrome_master,
        metadata=metadata,
    )
    if mode == "still":
        # A photographic still starts from the saved scene's display settings;
        # explicit still request overrides are applied after this call.
        if not isinstance(scene.view_settings.view_transform, str) or not scene.view_settings.view_transform:
            scene.view_settings.view_transform = "AgX"
    elif metadata.get("operation") == "build_scene":
        # Preserve view settings authored by the Location script. Blender's
        # untouched scene default is AgX; any authored look/exposure/gamma wins.
        pass
    else:
        # Blender's view exposure is display-referred; apply through compositor so
        # scene-linear EXR masters carry the rebuild-triggering exposure change.
        scene.view_settings.exposure = 0.0
    if mode == "preview":
        world = bpy.data.worlds.new("Preview Neutral World")
        world.use_nodes = True
        background = world.node_tree.nodes.get("Background")
        if background:
            background.inputs["Color"].default_value = (0.55, 0.55, 0.55, 1.0)
            background.inputs["Strength"].default_value = 0.5
        scene.world = world
    if mode == "master" and scene_data.get("world_strength") is not None and not scene_data.get("environment"):
        background = scene.world.node_tree.nodes.get("Background") if scene.world and scene.world.use_nodes else None
        if background is None:
            raise RuntimeError("scene world has no Background node for configured world_strength")
        background.inputs["Strength"].default_value = float(scene_data["world_strength"])
    if mode == "master" and scene_data.get("environment") is not None:
        _configure_environment(bpy, scene, scene_data["environment"])
        metadata["applied_environment"] = _environment_metadata(scene_data)


def _finish_materials(materials, specs, camera_settings, mode):
    if mode == "master" and camera_settings["monochrome_night"]:
        for mat in materials.values():
            shader = mat.node_tree.nodes.get("Principled BSDF")
            if shader:
                color = shader.inputs["Base Color"].default_value
                luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
                shader.inputs["Base Color"].default_value = (
                    luminance,
                    luminance,
                    luminance,
                    color[3],
                )
    if mode == "master":
        textured = {
            spec["name"]
            for spec in specs
            if spec.get("surface", "plain") != "plain"
        }
        for name, mat in materials.items():
            if name not in textured:
                _add_surface_roughness(mat)


def _environment_metadata(scene_data):
    env = scene_data["environment"]
    return {"asset_id": env["asset_id"], "asset_checksum": env["binding"]["asset_checksum"],
            "strength": env["strength"], "rotation_rad": env["rotation_rad"]}


def _open_verified_blend(bpy, binding, label, project_root, *, compositor_settings=None):
    path = binding["path"]
    if not isinstance(path, str) or not os.path.isabs(path):
        raise RuntimeError(f"{label} blend path is not an authorized absolute path")
    expected = binding.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        raise RuntimeError(f"{label} blend hash is invalid")
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise RuntimeError(f"{label} blend does not match its SHA-256")
    result = bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    if "FINISHED" not in result:
        raise RuntimeError(f"could not open the verified {label} blend")
    _sanitize_opened_blend(
        bpy, project_root, label, compositor_settings=compositor_settings,
    )
    bpy.context.view_layer.update()


def _open_shared_base(bpy, shared, project_root):
    binding = shared["input"]
    _open_verified_blend(
        bpy,
        binding,
        "shared Location base",
        project_root,
        compositor_settings=(
            {"barrel_distortion": 0.0, "exposure_ev": 0.0, "monochrome_night": False},
            "master",
        ),
    )
    if bpy.context.scene.get("shotwright_shared_base") != shared["key"]:
        raise RuntimeError("shared Location base identity does not match the current plan")


def _contained_path(root, child):
    root_path = os.path.normcase(os.path.realpath(root))
    child_path = os.path.normcase(os.path.realpath(child))
    try:
        return os.path.commonpath((root_path, child_path)) == root_path
    except ValueError:
        return False


def _shared_safety_policy():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "location_safety.py")
    spec = importlib.util.spec_from_file_location("_shotwright_location_safety", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("shared Location safety policy is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _all_node_trees(bpy):
    return _shared_safety_policy().all_node_trees(bpy)


def _verify_shared_base_dependencies(bpy, project_root):
    rejected = _shared_safety_policy().collect_safety_rejections(bpy, project_root)
    if rejected:
        first = rejected[0]
        raise RuntimeError(
            f"shared blend safety policy rejected {first.get('kind', 'unknown')}: {first}"
        )


def _rebuild_compositor(bpy, scene):
    compositor = getattr(scene, "compositing_node_group", None)
    if compositor is None:
        return

    def _pointer(block):
        try:
            return int(block.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return None

    scene_pointer = _pointer(scene)
    compositor_pointer = _pointer(compositor)
    shared_elsewhere = False
    for other_scene in bpy.data.scenes:
        if other_scene is scene or (
            scene_pointer is not None and _pointer(other_scene) == scene_pointer
        ):
            continue
        other_compositor = getattr(other_scene, "compositing_node_group", None)
        if other_compositor is compositor or (
            compositor_pointer is not None
            and _pointer(other_compositor) == compositor_pointer
        ):
            shared_elsewhere = True
            break

    # Do not mutate a tree still assigned to another scene. It stays visible
    # to the shared safety policy after this scene is detached from it.
    if not shared_elsewhere:
        compositor.nodes.clear()
    scene.compositing_node_group = None


def _sanitize_opened_blend(bpy, project_root, label, *, compositor_settings=None):
    if compositor_settings is None:
        # Untrusted structure blends are checked first so their own compositor
        # and writer nodes are rejected before any clearing takes place.
        _verify_shared_base_dependencies(bpy, project_root)
    else:
        camera_settings, mode = compositor_settings
        _verify_rebuilt_compositor_dependencies(
            bpy, project_root, bpy.context.scene, camera_settings, mode,
        )
    for text in getattr(bpy.data, "texts", ()):
        if getattr(text, "use_module", False):
            raise RuntimeError(f"{label} contains run-marked text block {text.name!r}")
    if compositor_settings is None:
        _rebuild_compositor(bpy, bpy.context.scene)


def _verify_rebuilt_compositor_dependencies(bpy, project_root, scene, camera_settings, mode):
    """Rebuild Shotwright's graph, then run the strict policy without its scene assignment."""
    _rebuild_compositor(bpy, scene)
    _configure_compositor(
        bpy,
        scene,
        camera_settings["barrel_distortion"],
        camera_settings["exposure_ev"],
        monochrome=(mode == "master" and camera_settings["monochrome_night"]),
    )
    compositor = scene.compositing_node_group
    scene.compositing_node_group = None
    try:
        _verify_shared_base_dependencies(bpy, project_root)
    finally:
        scene.compositing_node_group = compositor


def _apply_location_material_overrides(bpy, overrides):
    for name, textures in overrides.items():
        material = bpy.data.materials.get(name)
        if material is None:
            raise RuntimeError(f"Location material override targets missing structure material {name!r}")
        _configure_pbr_material(
            bpy,
            material,
            {
                "name": name,
                "color": list(material.diffuse_color),
                "roughness": 0.7,
                "metallic": 0.0,
                "textures": textures,
            },
        )


def _build_shared_base(
    bpy, Matrix, Euler, Vector, shared, camera_settings, metadata, project_root, attempt_dir,
):
    static = shared["scene"]
    previous_warning_messages = set(metadata.get("warnings", ()))
    previous_detail_count = len(metadata.get("warning_details", ()))
    if shared["input"] is not None:
        action = "reused"
    else:
        scene = bpy.context.scene
        static_scene_data = static["scene"]
        structure_meshes = sorted(obj.name for obj in scene.objects if obj.type == "MESH")
        if not structure_meshes:
            raise RuntimeError("built Location structure contains no mesh surface")
        existing_object_names = {obj.name for obj in scene.objects}
        existing_material_names = {mat.name for mat in bpy.data.materials}
        object_collisions = existing_object_names & {item["name"] for item in static_scene_data["objects"]}
        material_collisions = existing_material_names & {item["name"] for item in static_scene_data["materials"]}
        if object_collisions:
            raise RuntimeError(f"Location placement name collides with structure object {sorted(object_collisions)[0]!r}")
        if material_collisions:
            raise RuntimeError(f"Location placement material collides with structure material {sorted(material_collisions)[0]!r}")
        materials = _create_materials(bpy, static_scene_data["materials"])
        object_names = {}
        for spec in static_scene_data["objects"]:
            obj, _ = _create_object(
                bpy, Matrix, Euler, Vector, scene, spec, materials, "master", metadata,
            )
            object_names[spec["name"]] = obj.name
        light_names = {}
        neutral_camera = {
            "practical_light_intensity": 1.0,
            "practical_light_color_k": 6500,
            "monochrome_night": False,
        }
        for spec in static_scene_data["lights"]:
            obj = _create_light(
                bpy, Vector, scene, spec, neutral_camera, "master", 1.0, metadata,
            )
            light_names[spec["name"]] = obj.name
        if static_scene_data.get("environment") is not None:
            _configure_environment(bpy, scene, static_scene_data["environment"])
            metadata["applied_environment"] = _environment_metadata(static_scene_data)
        _apply_location_material_overrides(bpy, static["location_material_overrides"])
        _finish_materials(materials, static_scene_data["materials"], neutral_camera, "master")
        _verify_shared_base_dependencies(bpy, project_root)
        scene["shotwright_shared_base"] = shared["key"]
        scene["shotwright_structure_meshes"] = structure_meshes
        scene["shotwright_shared_materials"] = {name: material.name for name, material in materials.items()}
        scene["shotwright_shared_objects"] = object_names
        scene["shotwright_shared_lights"] = light_names
        scene["shotwright_shared_warnings"] = json.dumps(
            _shared_base_warning_payload(
                metadata, previous_warning_messages, previous_detail_count,
            ),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        _rebuild_compositor(bpy, scene)
        scene.render.filepath = _force_output_path(
            os.path.join(attempt_dir, "base-frames", "frame_"), attempt_dir,
        )
        bpy.ops.file.pack_all()
        _verify_rebuilt_compositor_dependencies(
            bpy,
            project_root,
            scene,
            {"barrel_distortion": 0.0, "exposure_ev": 0.0, "monochrome_night": False},
            "master",
        )
        scene.render.use_compositing = True
        result = bpy.ops.wm.save_as_mainfile(filepath=shared["output"], compress=False, copy=True)
        if "FINISHED" not in result:
            raise RuntimeError("could not save the immutable static Location base")
        action = "built"
    scene = bpy.context.scene
    if action == "reused":
        _restore_shared_base_warnings(scene, metadata)
    metadata["shared_base"] = {
        "key": shared["key"],
        "action": action,
        "sha256": _sha256_file(shared["output"] if action == "built" else shared["input"]["path"]),
    }
    return (
        scene["shotwright_shared_materials"],
        scene["shotwright_shared_objects"],
        scene["shotwright_shared_lights"],
    )


def _populate_shot(bpy, Matrix, Euler, Vector, scene, plan, metadata):
    scene_data, camera_settings, mode = plan["scene"], plan["camera"], plan["mode"]
    shared = plan.get("shared_base")
    static_materials, static_objects, static_lights = {}, {}, {}
    if shared is not None:
        static_materials = scene["shotwright_shared_materials"]
        static_objects = scene["shotwright_shared_objects"]
        static_lights = scene["shotwright_shared_lights"]
    materials = {name: bpy.data.materials[actual_name] for name, actual_name in static_materials.items()}
    new_specs = [spec for spec in scene_data["materials"] if spec["name"] not in static_materials]
    new_materials = _create_materials(bpy, new_specs) if mode == "master" else {}
    materials.update(new_materials)
    for spec in scene_data["objects"]:
        if spec["name"] in static_objects:
            obj = scene.objects[static_objects[spec["name"]]]
            imported_objects = list(obj.children) if spec.get("asset_id") is not None else []
        else:
            obj, imported_objects = _create_object(
                bpy, Matrix, Euler, Vector, scene, spec, materials, mode, metadata,
            )
        if spec.get("asset_id") is not None:
            _record_asset_bounds(metadata, obj, imported_objects, spec, Vector)
        _animate_object(obj, imported_objects, spec)
    energy_scale = _light_energy_scale(camera_settings)
    for spec in scene_data["lights"]:
        if spec["name"] in static_lights:
            obj = scene.objects[static_lights[spec["name"]]]
        else:
            obj = _create_light(
                bpy, Vector, scene, spec, camera_settings, mode, energy_scale, metadata,
            )
        _animate_light(obj.data, spec, energy_scale)
    if shared is None or plan.get("operation") == "build_scene":
        _create_camera(bpy, Vector, scene, scene_data, camera_settings, metadata)
        shot_view = dict(scene_data)
        shot_view.pop("environment", None)
        _configure_scene_view(bpy, scene, shot_view, camera_settings, mode, metadata)
    _animate_camera(Vector, scene.camera, scene_data)
    _finish_materials(new_materials, new_specs, camera_settings, mode)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _force_output_path(path, attempt_dir):
    if not isinstance(path, str) or not os.path.isabs(path):
        raise RuntimeError("render output path must be absolute")
    if not _contained_path(attempt_dir, path):
        raise RuntimeError(f"render output path escapes Shotwright's attempt folder: {path!r}")
    return os.path.realpath(path)


def _render_frame_output_path(output, attempt_dir, ordinal):
    """Derive one authorized frame path from the contained frame directory."""
    frames_dir = output.get("frames_dir")
    extension = output.get("frame_extension")
    if (
        not isinstance(frames_dir, str) or not os.path.isabs(frames_dir)
        or not isinstance(extension, str) or extension not in {"png", "exr"}
        or type(ordinal) is not int or ordinal < 1
    ):
        raise RuntimeError("render plan has invalid frame output directory, extension, or ordinal")
    return _force_output_path(
        os.path.join(frames_dir, f"frame_{ordinal:06d}.{extension}"), attempt_dir,
    )


def _matrix_has_negative_world_determinant(mat_world):
    basis = getattr(mat_world, "to_3x3", None)
    if callable(basis):
        determinant = getattr(basis(), "determinant", None)
        if callable(determinant):
            return float(determinant()) < 0.0
    rows = getattr(mat_world, "rows", None)
    if rows is None:
        try:
            rows = [mat_world[index] for index in range(3)]
        except (IndexError, KeyError, TypeError):
            # Blender matrices always expose to_3x3(). This fallback keeps
            # lightweight test doubles without matrix indexing usable.
            return False
    try:
        a, b, c = ([float(rows[row][col]) for col in range(3)] for row in range(3))
    except (IndexError, KeyError, TypeError, ValueError):
        return False
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    return determinant < 0.0


def _mesh_entry_from_cached_spec(BVHTree, obj, mat_world, spec):
    local_vectors = spec["local_vectors"]
    vertices = [mat_world @ coord for coord in local_vectors]
    reverse_winding = _matrix_has_negative_world_determinant(mat_world)

    def world_triangles(triangles):
        if reverse_winding:
            return [tuple(reversed(triangle)) for triangle in triangles]
        return [tuple(triangle) for triangle in triangles]

    triangles = world_triangles(spec["triangles"])
    bvh = BVHTree.FromPolygons(vertices, triangles, all_triangles=True, epsilon=0.0)
    components = []
    for original_indices, local_triangles in spec["component_specs"]:
        component_vertices = [vertices[index] for index in original_indices]
        component_triangles = world_triangles(local_triangles)
        components.append({
            "bvh": BVHTree.FromPolygons(
                component_vertices,
                component_triangles,
                all_triangles=True,
                epsilon=0.0,
            ),
            "vertices": component_vertices,
            "triangles": component_triangles,
        })
    sample_points = [vertices[index] for index in spec["sample_indices"]]
    world_min = [min(float(vertex[axis]) for vertex in vertices) for axis in range(3)]
    world_max = [max(float(vertex[axis]) for vertex in vertices) for axis in range(3)]
    return {
        "object": obj,
        "bvh": bvh,
        "components": components,
        "transparent_face_indices": spec["transparent_faces"],
        "world_min": world_min,
        "world_max": world_max,
        "figure": spec["figure"],
        "structure": spec["structure"],
        "owner_name": spec["owner_name"],
        "sample_points": sample_points,
        "vertices": vertices,
        "triangles": triangles,
    }


def _material_transparency_signature(materials, safety_policy, *, ignore_transparency):
    if ignore_transparency:
        return ()
    return tuple(
        safety_policy.material_is_transparent_or_transmissive(getattr(slot, "material", slot))
        for slot in materials
    )


def _material_is_volume_only(material):
    """Exclude geometry only when every applicable Material Output is volume-only.

    Blender can have multiple active outputs for different render engines.  A
    volume-only EEVEE output must not hide a surface output that Cycles renders
    (or vice versa), so this predicate is deliberately conservative.
    """
    if material is None or not bool(getattr(material, "use_nodes", False)):
        return False
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    outputs = [
        node for node in getattr(tree, "nodes", ())
        if getattr(node, "type", None) == "OUTPUT_MATERIAL"
    ]
    # Without resolving the active target against the scene renderer, an
    # output inactive for one engine can still be the active surface for the
    # other. Treat every output as relevant rather than hiding that geometry.
    relevant = outputs
    if not relevant:
        return False
    for node in relevant:
        inputs = getattr(node, "inputs", ())
        surface = inputs.get("Surface") if hasattr(inputs, "get") else None
        volume = inputs.get("Volume") if hasattr(inputs, "get") else None
        if not (
            surface is not None and volume is not None
            and volume.is_linked and not surface.is_linked
        ):
            return False
    return True


def _material_volume_only_signature(materials):
    return tuple(_material_is_volume_only(getattr(slot, "material", slot)) for slot in materials)


def _mesh_local_signature(mesh, safety_policy, *, ignore_transparency):
    vertex_count = len(mesh.vertices)
    buf = array.array("f", [0.0]) * (vertex_count * 3)
    mesh.vertices.foreach_get("co", buf)
    materials = tuple(getattr(mesh, "materials", ()))
    volume_only_materials = _material_volume_only_signature(materials)
    polygon_signature = tuple(
        (tuple(int(index) for index in polygon.vertices), int(polygon.material_index))
        for polygon in mesh.polygons
        if not (
            0 <= int(polygon.material_index) < len(volume_only_materials)
            and volume_only_materials[int(polygon.material_index)]
        )
    )
    mesh.calc_loop_triangles()
    active_triangles = [
        triangle for triangle in mesh.loop_triangles
        if not (
            0 <= int(triangle.material_index) < len(volume_only_materials)
            and volume_only_materials[int(triangle.material_index)]
        )
    ]
    triangles = tuple(tuple(int(index) for index in triangle.vertices) for triangle in active_triangles)
    triangle_material_indices = tuple(int(triangle.material_index) for triangle in active_triangles)
    material_transparency_signature = _material_transparency_signature(
        materials,
        safety_policy,
        ignore_transparency=ignore_transparency,
    )
    transparent_faces = frozenset(
        triangle_index
        for triangle_index, material_index in enumerate(triangle_material_indices)
        if not ignore_transparency
        and 0 <= material_index < len(material_transparency_signature)
        and material_transparency_signature[material_index]
    )
    return (
        buf.tobytes(),
        polygon_signature,
        triangles,
        triangle_material_indices,
        material_transparency_signature,
        volume_only_materials,
        transparent_faces,
    )


def _mesh_bvhs(bpy, BVHTree, Vector, *, cache=None):
    """Create world-space object and connected-component BVHs, reusing static geometry."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    safety_policy = _shared_safety_policy()
    structure_names = set(scene.get("shotwright_structure_meshes", []))
    result = []
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        if getattr(evaluated, "hide_render", False):
            continue
        mat_world = evaluated.matrix_world
        mat_key = tuple(float(value) for row in mat_world for value in row)
        owner = obj
        while owner.parent is not None:
            owner = owner.parent
        is_figure = _is_figure_object(obj)
        is_structure = obj.name in structure_names
        ignore_transparency = is_structure or is_figure
        material_transparency_signature = _material_transparency_signature(
            getattr(evaluated, "material_slots", ()),
            safety_policy,
            ignore_transparency=ignore_transparency,
        )
        material_volume_only_signature = _material_volume_only_signature(
            getattr(evaluated, "material_slots", ()),
        )
        if material_volume_only_signature and all(material_volume_only_signature):
            continue
        has_deform = (
            bool(getattr(obj, "modifiers", ()))
            or bool(getattr(obj.data, "shape_keys", None))
            or bool(getattr(obj.data, "animation_data", None))
        )
        cache_key = (
            obj.name,
            obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj),
        )
        cached = cache.get(cache_key) if cache is not None else None
        if (
            cached is not None
            and not has_deform
            and not cached["has_deform"]
            and cached["figure"] == is_figure
            and cached["structure"] == is_structure
            and cached["owner_name"] == owner.name
            and cached["material_transparency_signature"] == material_transparency_signature
            and cached["material_volume_only_signature"] == material_volume_only_signature
        ):
            if cached["mat_key"] == mat_key:
                result.append(cached["entry"])
                continue
            entry = _mesh_entry_from_cached_spec(BVHTree, obj, mat_world, cached)
            cached["mat_key"] = mat_key
            cached["entry"] = entry
            result.append(entry)
            continue

        mesh = evaluated.to_mesh()
        try:
            if not mesh.vertices:
                continue
            (
                coord_bytes,
                polygon_signature,
                triangles,
                triangle_material_indices,
                mesh_material_transparency_signature,
                volume_only_materials,
                transparent_faces,
            ) = _mesh_local_signature(
                mesh,
                safety_policy,
                ignore_transparency=ignore_transparency,
            )
            if (
                cached is not None
                and cached["coord_bytes"] == coord_bytes
                and cached["polygon_signature"] == polygon_signature
                and cached["triangle_signature"] == triangles
                and cached["triangle_material_indices"] == triangle_material_indices
                and cached["material_transparency_signature"] == mesh_material_transparency_signature
                and cached["material_volume_only_signature"] == volume_only_materials
                and cached["transparent_faces"] == transparent_faces
                and cached["figure"] == is_figure
                and cached["structure"] == is_structure
                and cached["owner_name"] == owner.name
            ):
                if cached["mat_key"] == mat_key:
                    result.append(cached["entry"])
                    continue
                entry = _mesh_entry_from_cached_spec(BVHTree, obj, mat_world, cached)
                cached["mat_key"] = mat_key
                cached["entry"] = entry
                result.append(entry)
                continue

            local_vectors = [vertex.co.copy() for vertex in mesh.vertices]
            if not local_vectors or not triangles:
                continue

            # Partition the evaluated surface by shared vertices. This deliberately
            # does not require a manifold mesh: each disconnected component gets its
            # own oriented first-hit containment vote.
            parents = list(range(len(local_vectors)))

            def find(index):
                while parents[index] != index:
                    parents[index] = parents[parents[index]]
                    index = parents[index]
                return index

            def union(left, right):
                left_root, right_root = find(left), find(right)
                if left_root != right_root:
                    parents[right_root] = left_root

            for polygon in mesh.polygons:
                material_index = int(polygon.material_index)
                if 0 <= material_index < len(volume_only_materials) and volume_only_materials[material_index]:
                    continue
                polygon_vertices = tuple(polygon.vertices)
                for vertex_index in polygon_vertices[1:]:
                    union(polygon_vertices[0], vertex_index)

            component_triangles = {}
            for triangle in triangles:
                component_triangles.setdefault(find(triangle[0]), []).append(triangle)
            component_specs = []
            for component in component_triangles.values():
                original_indices = sorted({vertex for triangle in component for vertex in triangle})
                remap = {original: local for local, original in enumerate(original_indices)}
                local_triangles = [tuple(remap[index] for index in triangle) for triangle in component]
                component_specs.append((original_indices, local_triangles))

            active_vertex_indices = sorted({index for triangle in triangles for index in triangle})
            stride = max(1, len(active_vertex_indices) // 32)
            sample_indices = active_vertex_indices[::stride][:32]
            spec = {
                "has_deform": has_deform,
                "coord_bytes": coord_bytes,
                "polygon_signature": polygon_signature,
                "triangle_signature": triangles,
                "triangle_material_indices": triangle_material_indices,
                "material_transparency_signature": mesh_material_transparency_signature,
                "material_volume_only_signature": volume_only_materials,
                "mat_key": mat_key,
                "local_vectors": local_vectors,
                "triangles": list(triangles),
                "component_specs": component_specs,
                "transparent_faces": set(transparent_faces),
                "figure": is_figure,
                "structure": is_structure,
                "owner_name": owner.name,
                "sample_indices": sample_indices,
            }
            entry = _mesh_entry_from_cached_spec(BVHTree, obj, mat_world, spec)
            if cache is not None:
                spec["entry"] = entry
                cache[cache_key] = spec
            result.append(entry)
        finally:
            evaluated.to_mesh_clear()
    return result


def _is_figure_object(obj):
    current = obj
    while current is not None:
        if current.name.startswith("FR20AnomalyFigure"):
            return True
        current = current.parent
    return False


def _ray_hits(bvh, origin, direction, max_distance, Vector, *, epsilon=1e-5):
    hits = []
    start = Vector(origin)
    direction = Vector(direction).normalized()
    travelled = 0.0
    while travelled < max_distance:
        location, normal, index, distance = bvh.ray_cast(start, direction, max_distance - travelled)
        if location is None:
            break
        total_distance = travelled + float(distance)
        hits.append((location, normal, index, total_distance))
        step = max(float(distance), 0.0) + epsilon
        travelled += step
        start = location + direction * epsilon
        if step <= epsilon:
            break
    return hits


def _containment_directions(Vector, count=16):
    """Deterministic Fibonacci-sphere ray directions with full-sphere coverage."""
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    directions = []
    for index in range(count):
        z = 1.0 - 2.0 * (index + 0.5) / count
        radius = math.sqrt(max(0.0, 1.0 - z * z))
        angle = golden_angle * index
        directions.append(Vector((radius * math.cos(angle), radius * math.sin(angle), z)))
    return directions


def _inside_material_component(component, point, max_distance, Vector):
    """A component contains material when most first hits are back faces.

    A back face has a normal pointing along the ray, away from its origin.
    Misses and front-face hits count against the vote. Open components that do
    not reach a strict majority are ambiguous and do not count as solid material.
    """
    directions = _containment_directions(Vector)
    back_face_votes = 0
    for direction in directions:
        location, normal, _index, _distance = component["bvh"].ray_cast(
            Vector(point), direction, max_distance,
        )
        if location is not None and normal.dot(direction) > 1e-6:
            back_face_votes += 1
    return back_face_votes > len(directions) // 2


def _inside_material(entry, point, max_distance, Vector):
    """Return true when any connected component contains this point in material."""
    return any(
        _inside_material_component(component, point, max_distance, Vector)
        for component in entry.get("components", ())
    )


def _camera_pose_geometry(bpy, Vector, mesh_entries, frame, metadata, *, max_distance):
    scene = bpy.context.scene
    scene.frame_set(int(frame))
    bpy.context.view_layer.update()
    camera = scene.camera
    if camera is None:
        raise RuntimeError("shot scene has no camera for geometry validation")
    position = camera.matrix_world.translation.copy()
    scale = camera.matrix_world.to_3x3()
    forward = (scale @ Vector((0.0, 0.0, -1.0))).normalized()
    right = (scale @ Vector((1.0, 0.0, 0.0))).normalized()
    up = (scale @ Vector((0.0, 1.0, 0.0))).normalized()

    nearest = None
    camera_inside_solids = []
    camera_intersections = []
    for entry in mesh_entries:
        obj, bvh = entry["object"], entry["bvh"]
        inside = _inside_material(entry, position, max_distance, Vector)
        closest = bvh.find_nearest(position)
        if closest[0] is not None:
            distance = float(closest[3])
            if nearest is None or distance < nearest["distance"]:
                nearest = {
                    "name": obj.name,
                    "distance": distance,
                    "connected_surface_components": len(entry["components"]),
                }
            if inside:
                camera_inside_solids.append({
                    "object_name": obj.name,
                    "owner_name": entry["owner_name"],
                    "nearest_surface_distance_m": distance,
                })
            if distance <= 1e-4:
                camera_intersections.append({
                    "object_name": obj.name,
                    "owner_name": entry["owner_name"],
                    "surface_distance_m": distance,
                })

    lens = max(float(camera.data.lens), 1e-6)
    width, height = scene.render.resolution_x, scene.render.resolution_y
    aspect = float(width) / max(float(height), 1.0)
    half_x = float(camera.data.sensor_width) / (2.0 * lens)
    half_y = half_x / aspect
    visible_names = set()
    visible_structure_names = set()
    visible_placed_names = set()
    visible_figure_names = set()
    ray_hits = []
    ray_count = 0
    for x in (-0.72, 0.0, 0.72):
        for y in (-0.72, 0.0, 0.72):
            direction = (forward + right * (x * half_x) + up * (y * half_y)).normalized()
            ray_count += 1
            nearest_hit = None
            transparent_hits = []
            for entry in mesh_entries:
                hits = _ray_hits(entry["bvh"], position, direction, max_distance, Vector)
                for hit in hits:
                    face_index = int(hit[2])
                    if face_index in entry["transparent_face_indices"]:
                        transparent_hits.append((float(hit[3]), entry["object"].name, entry))
                        continue
                    candidate = (float(hit[3]), entry["object"].name, entry)
                    if nearest_hit is None or candidate[:2] < nearest_hit[:2]:
                        nearest_hit = candidate
                    break
            if nearest_hit is not None:
                transparent_hits = [
                    hit for hit in transparent_hits
                    if hit[0] <= nearest_hit[0] + 1e-6
                ]
            for _distance, name, _entry in transparent_hits:
                visible_names.add(name)
                visible_placed_names.add(name)
            if nearest_hit is not None:
                distance, name, entry = nearest_hit
                visible_names.add(name)
                if entry["figure"]:
                    visible_figure_names.add(name)
                elif entry["structure"]:
                    visible_structure_names.add(name)
                else:
                    visible_placed_names.add(name)
                ray_hits.append({
                    "sample": [x, y],
                    "object_name": name,
                    "distance_m": distance,
                    "structure": bool(entry["structure"]),
                    "figure": bool(entry["figure"]),
                    "owner_name": entry["owner_name"],
                    "transparent": False,
                    "blocks_structure_visibility": True,
                    "transparent_placed_hits": [
                        {"object_name": hit_name, "distance_m": hit_distance,
                         "owner_name": transparent_entry["owner_name"]}
                        for hit_distance, hit_name, transparent_entry in transparent_hits
                    ],
                })
            else:
                ray_hits.append({
                    "sample": [x, y], "object_name": None, "distance_m": None,
                    "transparent_placed_hits": [
                        {"object_name": hit_name, "distance_m": hit_distance,
                         "owner_name": transparent_entry["owner_name"]}
                        for hit_distance, hit_name, transparent_entry in transparent_hits
                    ],
                })
    check = {
        "frame": int(frame),
        "camera_position": [float(value) for value in position],
        "camera_inside_solids": camera_inside_solids,
        "camera_surface_intersections": camera_intersections,
        "camera_collision": bool(camera_inside_solids or camera_intersections),
        "visible_mesh_names": sorted(visible_names),
        "visible_structure_mesh_names": sorted(visible_structure_names),
        "camera_sees_structure": bool(visible_structure_names),
        "visible_placed_mesh_names": sorted(visible_placed_names),
        "visible_figure_mesh_names": sorted(visible_figure_names),
        "nearest_frustum_ray_hits": ray_hits,
        "nearest_camera_surface": nearest,
        "frustum_rays": ray_count,
    }
    metadata.setdefault("geometry_checks", []).append(check)
    if camera_inside_solids:
        _emit_warning(
            metadata, "camera_inside_solid",
            f"Camera is inside solid geometry at frame {frame}",
            frame=int(frame), solids=camera_inside_solids,
        )
    if camera_intersections:
        _emit_warning(
            metadata, "camera_surface_intersection",
            f"Camera intersects solid geometry at frame {frame}",
            frame=int(frame), intersections=camera_intersections,
        )
    if not visible_structure_names:
        _emit_warning(
            metadata, "camera_sees_no_structure",
            f"Camera sees no Location structure surface at frame {frame}",
            frame=int(frame), frustum_ray_count=ray_count,
            ray_hits=ray_hits, visible_mesh_names=sorted(visible_names),
        )
    return position, forward


def _check_figure_intersections(mesh_entries, frame, metadata, Vector, *, max_distance):
    figures = [entry for entry in mesh_entries if entry["figure"]]
    if not figures:
        return
    structures = [entry for entry in mesh_entries if not entry["figure"]]
    intersections = []
    for figure in figures:
        for structure in structures:
            pair_count = len(figure["bvh"].overlap(structure["bvh"]))
            contained_samples = []
            for point in figure["sample_points"]:
                if _inside_material(structure, point, max_distance, Vector):
                    closest = structure["bvh"].find_nearest(point)
                    depth = float(closest[3]) if closest[0] is not None else None
                    contained_samples.append({"depth_m": depth})
            if pair_count or any(
                item["depth_m"] is not None
                and item["depth_m"] > _PLACEMENT_INTERSECTION_TOLERANCE_M
                for item in contained_samples
            ):
                intersections.append({
                    "figure_mesh": figure["object"].name,
                    "other_mesh": structure["object"].name,
                    "other_owner": structure["owner_name"],
                    "surface_intersection_triangle_pairs": pair_count,
                    "contained_figure_sample_count": len(contained_samples),
                    "contained_figure_sample_depths_m": [item["depth_m"] for item in contained_samples],
                    "containment_tolerance_m": _PLACEMENT_INTERSECTION_TOLERANCE_M,
                })
    metadata.setdefault("geometry_checks", []).append({
        "frame": int(frame),
        "figure_intersection": bool(intersections),
        "figure_mesh_names": sorted(entry["object"].name for entry in figures),
        "figure_intersections": intersections,
    })
    for intersection in intersections:
        _emit_warning(
            metadata, "figure_intersection",
            f"Anomaly figure intersects solid geometry at frame {frame}",
            frame=int(frame), **intersection,
        )


def _anomaly_check_frames(plan):
    # Assembly checks every integer pose, including all in-range keys and events.
    # Keep that full coverage without materializing the timeline in memory.
    return range(int(plan.get("frame_start", 1)), int(plan.get("frame_end", 1)) + 1)


def _check_partial_occlusion(bpy, Vector, mesh_entries, plan, camera_position, max_distance, metadata):
    anomaly = plan.get("anomaly")
    if not isinstance(anomaly, dict) or anomaly.get("kind") != "partial_occlusion":
        return
    event_frame = max(1, math.ceil(float(plan.get("event_sec", 0.0)) * float(plan.get("fps", 60)) - 1e-9) + 1)
    if int(bpy.context.scene.frame_current) != event_frame:
        return
    position = anomaly.get("position")
    height = float(anomaly.get("height_m", 0.0))
    if not isinstance(position, (list, tuple)) or len(position) != 3:
        invalid_report = {
            "occluder": str(anomaly.get("occluder", "")),
            "occluder_exists": False,
            "occluder_intersects_camera_to_figure_ray": False,
            "declared_position": position,
            "valid": False,
        }
        metadata.setdefault("partial_occlusion", []).append(invalid_report)
        _emit_warning(
            metadata, "partial_occlusion_invalid",
            "PartialOcclusion has no valid figure target position",
            frame=int(bpy.context.scene.frame_current), **invalid_report,
        )
        return
    target = Vector((float(position[0]), float(position[1]), float(position[2]) + height / 2.0))
    offset = target - Vector(camera_position)
    distance = offset.length
    if distance <= 1e-8:
        metadata.setdefault("partial_occlusion", []).append({
            "occluder": str(anomaly.get("occluder", "")),
            "occluder_exists": False,
            "occluder_intersects_camera_to_figure_ray": False,
            "camera_to_figure_distance_m": float(distance),
            "valid": False,
        })
        _emit_warning(
            metadata, "partial_occlusion_invalid",
            "PartialOcclusion camera coincides with the declared figure target",
            frame=int(bpy.context.scene.frame_current), camera_to_figure_distance_m=float(distance),
        )
        return
    direction = offset.normalized()
    named = str(anomaly.get("occluder", ""))
    nearest_hit = None
    for entry in mesh_entries:
        if entry["figure"]:
            continue
        hits = _ray_hits(entry["bvh"], camera_position, direction, min(distance, max_distance), Vector)
        if hits:
            candidate = (float(hits[0][3]), entry["object"].name, entry)
            if nearest_hit is None or candidate[:2] < nearest_hit[:2]:
                nearest_hit = candidate
    ray_hits = []
    intersects = False
    if nearest_hit is not None:
        hit_distance, hit_name, hit_entry = nearest_hit
        ray_hits.append({"object_name": hit_name, "distance_m": hit_distance})
        intersects = named in {hit_name, hit_entry["owner_name"]}
    occluder_exists = any(named in {entry["object"].name, entry["owner_name"]} for entry in mesh_entries)
    valid = occluder_exists and intersects
    report = {
        "occluder": named,
        "occluder_exists": occluder_exists,
        "occluder_intersects_camera_to_figure_ray": intersects,
        "camera_to_figure_distance_m": float(distance),
        "ray_hits": ray_hits,
        "valid": valid,
    }
    metadata.setdefault("partial_occlusion", []).append(report)
    if not occluder_exists:
        _emit_warning(
            metadata, "partial_occlusion_occluder_missing",
            f"PartialOcclusion names no structure or placed mesh {named!r}",
            frame=int(bpy.context.scene.frame_current), **report,
        )
    elif not intersects:
        _emit_warning(
            metadata, "partial_occlusion_not_blocking_ray",
            f"PartialOcclusion occluder {named!r} does not intersect the camera-to-figure ray",
            frame=int(bpy.context.scene.frame_current), **report,
        )


def _placement_report(
    mesh_entries, frame, metadata, Vector, *, max_distance, BVHTree=None, scene=None,
):
    """Measure final world bounds, support gaps and intersections; it only ever warns."""
    try:
        _measure_placements(
            mesh_entries, frame, metadata, Vector,
            max_distance=max_distance, BVHTree=BVHTree,
        )
        _placement_scale_warnings(frame, metadata)
        if scene is not None:
            _placement_region_warnings(scene, frame, metadata)
    except Exception as exc:  # noqa: BLE001 - the placement report must never fail a build
        _emit_warning(
            metadata, "placement_report_failed",
            f"Placement report failed: {type(exc).__name__}: {exc}",
            frame=int(frame), error_type=type(exc).__name__, error=str(exc),
            traceback=traceback.format_exc(),
        )


def _placement_scale_warnings(frame, metadata):
    """Add measured fit-scale advice after the S2a intersection report is complete."""
    asset_bounds = metadata.get("asset_bounds", [])
    report_rows = metadata.get("placement_report", [])
    if not isinstance(asset_bounds, list) or not isinstance(report_rows, list):
        return
    rows_by_name = {
        row.get("object_name"): row for row in report_rows
        if isinstance(row, dict) and isinstance(row.get("object_name"), str)
    }
    axis_names = ("X", "Y", "Z")
    for item in asset_bounds:
        if not isinstance(item, dict):
            continue
        name = item.get("object_name")
        row = rows_by_name.get(name) if isinstance(name, str) else None
        if row is None:
            continue
        warnings = row.setdefault("warnings", [])
        factors = item.get("fit_scale_factors")
        if isinstance(factors, list) and len(factors) == 3:
            try:
                scale_values = [float(value) for value in factors]
            except (TypeError, ValueError):
                scale_values = []
            if len(scale_values) == 3 and all(math.isfinite(value) and value > 0 for value in scale_values):
                for first in range(3):
                    for second in range(first + 1, 3):
                        ratio = max(scale_values[first], scale_values[second]) / min(
                            scale_values[first], scale_values[second],
                        )
                        if ratio <= 1.25:
                            continue
                        axes = [axis_names[first], axis_names[second]]
                        message = (
                            f"non-uniform fit scale between {axes[0]} and {axes[1]} "
                            f"(ratio {ratio:.3g}:1; factor {scale_values[first]:.3g} vs "
                            f"{scale_values[second]:.3g}); check whether the asset's proportions "
                            "should be preserved"
                        )
                        warnings.append(message)
                        _emit_warning(
                            metadata, "placement_nonuniform_scale", f"Placement {name!r}: {message}",
                            frame=int(frame), object_name=name, axes=axes, ratio=ratio,
                            scale_factors=scale_values,
                        )


def _read_interior_regions(scene):
    raw = scene.get("shotwright_interior_regions_json")
    if raw is None:
        return [], None
    if not isinstance(raw, str) or len(raw.encode("utf-8")) > 64 * 1024:
        raise RuntimeError("Location interior region property must be UTF-8 JSON under 64 KiB")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Location interior region property is not valid JSON") from exc
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema_version", "regions"}
        or type(payload.get("schema_version")) is not int
        or payload.get("schema_version") != 1
        or not isinstance(payload.get("regions"), list)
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

    for index, item in enumerate(payload["regions"]):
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


def _placement_region_warnings(scene, frame, metadata):
    regions, regions_sha256 = _read_interior_regions(scene)
    if not regions:
        return
    asset_bounds = metadata.get("asset_bounds", [])
    report_rows = metadata.get("placement_report", [])
    if not isinstance(asset_bounds, list) or not isinstance(report_rows, list):
        return
    rows_by_name = {
        row.get("object_name"): row for row in report_rows
        if isinstance(row, dict) and isinstance(row.get("object_name"), str)
    }
    region_area = {
        region["id"]: (region["xy_max_m"][0] - region["xy_min_m"][0])
        * (region["xy_max_m"][1] - region["xy_min_m"][1])
        for region in regions
    }
    structure_sha256 = metadata.get("location_structure_sha256")
    tolerance_m = 0.01
    for item in asset_bounds:
        if not isinstance(item, dict):
            continue
        name = item.get("object_name")
        row = rows_by_name.get(name) if isinstance(name, str) else None
        if row is None:
            continue
        bounds = row.get("world_bounds_m")
        if not isinstance(bounds, dict):
            continue
        low, high = bounds.get("min"), bounds.get("max")
        if not isinstance(low, list) or not isinstance(high, list) or len(low) != 3 or len(high) != 3:
            continue
        try:
            placed_min = [float(value) for value in low]
            placed_max = [float(value) for value in high]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (*placed_min, *placed_max)):
            continue
        center_x = (placed_min[0] + placed_max[0]) / 2.0
        center_y = (placed_min[1] + placed_max[1]) / 2.0
        center_regions = [
            region for region in regions
            if region["xy_min_m"][0] - tolerance_m <= center_x <= region["xy_max_m"][0] + tolerance_m
            and region["xy_min_m"][1] - tolerance_m <= center_y <= region["xy_max_m"][1] + tolerance_m
        ]
        asset_height = placed_max[2] - placed_min[2]

        def vertical_rank(candidate):
            floor_z = candidate["floor_z_m"]
            ceiling_z = candidate["ceiling_z_m"]
            overlap = max(
                0.0,
                min(placed_max[2], ceiling_z) - max(placed_min[2], floor_z),
            )
            gap = max(floor_z - placed_max[2], placed_min[2] - ceiling_z, 0.0)
            return (-overlap, gap, region_area[candidate["id"]], candidate["id"])

        if center_regions:
            region = min(center_regions, key=vertical_rank)
        else:
            overlapping = []
            for candidate in regions:
                overlap_x = max(
                    0.0,
                    min(placed_max[0], candidate["xy_max_m"][0])
                    - max(placed_min[0], candidate["xy_min_m"][0]),
                )
                overlap_y = max(
                    0.0,
                    min(placed_max[1], candidate["xy_max_m"][1])
                    - max(placed_min[1], candidate["xy_min_m"][1]),
                )
                overlap_area = overlap_x * overlap_y
                if overlap_area > 0:
                    overlapping.append((overlap_area, candidate))
            region = (
                min(overlapping, key=lambda row: (-row[0], *vertical_rank(row[1])))[1]
                if overlapping else None
            )
        if region is None:
            continue

        region_id = region["id"]
        x_low, y_low = region["xy_min_m"]
        x_high, y_high = region["xy_max_m"]
        floor = region["floor_z_m"]
        ceiling = region["ceiling_z_m"]
        clear_height = ceiling - floor
        warnings = row.setdefault("warnings", [])
        region_check = {
            "region_id": region_id,
            "region_match": "footprint_center" if center_regions else "largest_xy_overlap",
            "interior_regions_sha256": regions_sha256,
            "location_structure_sha256": structure_sha256,
            "room_footprint_m": {"min": [x_low, y_low], "max": [x_high, y_high]},
            "floor_z_m": floor,
            "ceiling_z_m": ceiling,
            "asset_world_bounds_m": {"min": placed_min, "max": placed_max},
            "warnings": [],
        }
        if asset_height > clear_height + tolerance_m:
            message = (
                f"asset height {asset_height:.3g} m exceeds the declared {region_id!r} "
                f"interior clearance {clear_height:.3g} m"
            )
            warnings.append(message)
            region_check["warnings"].append(message)
            _emit_warning(
                metadata, "placement_taller_than_interior_clearance",
                f"Placement {name!r}: {message}", frame=int(frame), object_name=name,
                region_id=region_id, asset_height_m=asset_height,
                interior_clearance_m=clear_height,
                interior_regions_sha256=regions_sha256,
                location_structure_sha256=structure_sha256,
            )
        if placed_min[2] < floor - tolerance_m or placed_max[2] > ceiling + tolerance_m:
            outside_vertical = []
            if placed_min[2] < floor - tolerance_m:
                outside_vertical.append("below_floor")
            if placed_max[2] > ceiling + tolerance_m:
                outside_vertical.append("above_ceiling")
            message = (
                f"placement extends {' and '.join(outside_vertical)} of declared interior "
                f"region {region_id!r}"
            )
            warnings.append(message)
            region_check["warnings"].append(message)
            _emit_warning(
                metadata, "placement_outside_interior_clearance",
                f"Placement {name!r}: {message}", frame=int(frame), object_name=name,
                region_id=region_id, outside_vertical=outside_vertical,
                asset_world_bounds_m={"min": placed_min, "max": placed_max},
                interior_floor_z_m=floor, interior_ceiling_z_m=ceiling,
                interior_regions_sha256=regions_sha256,
                location_structure_sha256=structure_sha256,
            )
        outside_axes = []
        overrun_m = {}
        for axis, axis_name, lower, upper in (
            (0, "X", x_low, x_high), (1, "Y", y_low, y_high),
        ):
            low_overrun = max(0.0, lower - placed_min[axis])
            high_overrun = max(0.0, placed_max[axis] - upper)
            if low_overrun > tolerance_m or high_overrun > tolerance_m:
                outside_axes.append(axis_name)
                overrun_m[axis_name] = {"min_side": low_overrun, "max_side": high_overrun}
        if outside_axes:
            message = (
                f"placement footprint extends outside declared interior region {region_id!r} "
                f"on {' and '.join(outside_axes)}"
            )
            warnings.append(message)
            region_check["warnings"].append(message)
            _emit_warning(
                metadata, "placement_outside_interior_footprint",
                f"Placement {name!r}: {message}", frame=int(frame), object_name=name,
                region_id=region_id, outside_axes=outside_axes, overrun_m=overrun_m,
                asset_world_bounds_m={"min": placed_min, "max": placed_max},
                interior_footprint_m={"min": [x_low, y_low], "max": [x_high, y_high]},
                interior_regions_sha256=regions_sha256,
                location_structure_sha256=structure_sha256,
            )
        row["interior_region_check"] = region_check


def _measure_placements(mesh_entries, frame, metadata, Vector, *, max_distance, BVHTree=None):
    asset_bounds = metadata.get("asset_bounds", [])
    if not isinstance(asset_bounds, list):
        return
    placement_names = {
        item.get("object_name") for item in asset_bounds
        if isinstance(item, dict) and isinstance(item.get("object_name"), str)
    }
    owned = {
        name: [entry for entry in mesh_entries if entry["owner_name"] == name]
        for name in placement_names
    }
    report_rows = []
    search_budget = {
        "limit": _PLACEMENT_INTERSECTION_SEARCH_LIMIT,
        "searched": 0,
        "skipped": 0,
        "time_limited": 0,
        "deadline": time.perf_counter() + _PLACEMENT_TIME_BUDGET_S,
        "pair_records": {},
    }
    # Structure contacts are cheap and decide most warnings, so they are measured
    # for every asset before the optional prop-prop searches spend the budget.
    structure_rows = {
        name: _measure_asset_intersections(
            name, owned[name], placement_names, mesh_entries, Vector,
            max_distance=max_distance, BVHTree=BVHTree, search_budget=search_budget,
            kind="structure",
        )
        for name in owned
    }
    for item in asset_bounds:
        if not isinstance(item, dict) or not isinstance(item.get("object_name"), str):
            continue
        name = item["object_name"]
        entries = owned.get(name, [])
        if entries:
            world_min = [min(entry["world_min"][axis] for entry in entries) for axis in range(3)]
            world_max = [max(entry["world_max"][axis] for entry in entries) for axis in range(3)]
            item["placed_world_min"] = world_min
            item["placed_world_max"] = world_max
            item["placed_dimensions"] = [world_max[axis] - world_min[axis] for axis in range(3)]
        else:
            world_min = [float(value) for value in item.get("placed_world_min", (0.0, 0.0, 0.0))]
            world_max = [float(value) for value in item.get("placed_world_max", (0.0, 0.0, 0.0))]

        bottom_z, top_z = world_min[2], world_max[2]
        sample_xy = (
            ((world_min[0] + world_max[0]) / 2, (world_min[1] + world_max[1]) / 2),
            (world_min[0], world_min[1]),
            (world_min[0], world_max[1]),
            (world_max[0], world_min[1]),
            (world_max[0], world_max[1]),
        )
        supports = []
        ray_origin_z = top_z + max(0.1, (top_z - bottom_z) * 0.1)
        for sample_index, (x, y) in enumerate(sample_xy):
            for entry in mesh_entries:
                other_name = entry["owner_name"]
                if (
                    other_name == name or entry["figure"]
                    or not (entry["structure"] or other_name in placement_names)
                ):
                    continue
                hits = _ray_hits(
                    entry["bvh"], (x, y, ray_origin_z), (0.0, 0.0, -1.0),
                    max_distance, Vector,
                )
                for location, _normal, _face, _distance in hits:
                    support_z = float(location[2])
                    if support_z <= top_z + _PLACEMENT_INTERSECTION_TOLERANCE_M:
                        supports.append({
                            "surface_object": entry["object"].name,
                            "surface_owner": other_name,
                            "sample_index": sample_index,
                            "surface_z_m": support_z,
                            "gap_signed_cm": (bottom_z - support_z) * 100.0,
                        })
                        break
        nearest_support = min(supports, key=lambda value: abs(value["gap_signed_cm"])) if supports else None

        intersections = sorted(
            structure_rows.get(name, []) + _measure_asset_intersections(
                name, entries, placement_names, mesh_entries, Vector,
                max_distance=max_distance, BVHTree=BVHTree, search_budget=search_budget,
                kind="placed_asset",
            ),
            key=lambda value: (value["other_kind"], value["other_owner"]),
        )
        warnings = []
        if nearest_support is None:
            warnings.append("no supporting surface found below the placed asset")
            _emit_warning(
                metadata, "placement_support_missing",
                f"No supporting surface was found below placement {name!r}",
                frame=int(frame), object_name=name, world_min_m=world_min, world_max_m=world_max,
            )
        else:
            gap = float(nearest_support["gap_signed_cm"])
            if gap > _PLACEMENT_INTERSECTION_TOLERANCE_M * 100:
                warnings.append("floating above nearest support")
                _emit_warning(
                    metadata, "placement_floating",
                    f"Placement {name!r} floats above its nearest support",
                    frame=int(frame), object_name=name, gap_signed_cm=gap,
                    support=nearest_support,
                )
            elif gap < -_PLACEMENT_INTERSECTION_TOLERANCE_M * 100:
                warnings.append("sunk into nearest support")
                _emit_warning(
                    metadata, "placement_sunk",
                    f"Placement {name!r} is sunk into its nearest support",
                    frame=int(frame), object_name=name, gap_signed_cm=gap,
                    support=nearest_support,
                )
        structure_surfaces = []
        for intersection in intersections:
            if not intersection["intersects"]:
                continue
            # The aggregate warnings cover pairs skipped by the search limit or
            # the time budget. A completed search with no clear move has its own
            # intersection warning below; only measured depths use the
            # directional message.
            if intersection.get("penetration_depth_m") is None:
                if intersection.get("depth_search_failed"):
                    message = (
                        f"deeply intersecting {intersection['other_owner']}; "
                        "no clear move found"
                    )
                elif intersection.get("depth_not_measured"):
                    message = f"intersects {intersection['other_owner']}; depth not measured"
                else:
                    reason = (
                        "time budget" if intersection.get("depth_search_time_limited")
                        else "search limit"
                    )
                    warnings.append(
                        f"intersecting {intersection['other_owner']}; "
                        f"depth not measured ({reason})"
                    )
                    continue
                warnings.append(message)
                _emit_warning(
                    metadata, "placement_intersection", message,
                    frame=int(frame), object_name=name, **intersection,
                )
                continue
            if intersection.get("surfaces") is not None:
                structure_surfaces.extend(
                    (surface, intersection) for surface in intersection["surfaces"]
                    if surface["intersects"]
                )
                continue
            if intersection["move_direction"] in {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}:
                distance_cm = intersection["move_distance_m"] * 100.0
                message = (
                    f"intersects {intersection['other_owner']!r} "
                    f"(measured minimum translation {intersection['penetration_depth_m']:.6g} m; "
                    f"move {intersection['move_direction']} by >= {distance_cm:.1f} cm)"
                )
            else:
                message = (
                    f"intersects {intersection['other_owner']!r} "
                    f"(measured minimum translation {intersection['penetration_depth_m']:.6g} m; "
                    f"move along {intersection['move_direction']} by >= "
                    f"{intersection['move_distance_m'] * 100.0:.1f} cm)"
                )
            warnings.append(message)
            _emit_warning(
                metadata, "placement_intersection",
                f"Placement {name!r} {message}",
                frame=int(frame), object_name=name, **intersection,
            )
        structure_surfaces.sort(key=lambda pair: -pair[0]["penetration_m"])
        for surface, intersection in structure_surfaces[:_PLACEMENT_STRUCTURE_WARNING_CAP]:
            distance_cm = surface["penetration_m"] * 100.0
            if surface["from_behind"]:
                message = (
                    f"penetrates {intersection['other_owner']!r} "
                    f"({surface['description']}) by {distance_cm:.1f} cm; most of the "
                    f"asset is behind it, move {surface['facing']} by >= "
                    f"{distance_cm:.1f} cm to bring it back"
                )
            else:
                message = (
                    f"penetrates {intersection['other_owner']!r} "
                    f"({surface['description']}) by {distance_cm:.1f} cm; "
                    f"move {surface['facing']} by >= {distance_cm:.1f} cm"
                )
            warnings.append(message)
            _emit_warning(
                metadata, "placement_intersection",
                f"Placement {name!r} {message}",
                frame=int(frame), object_name=name,
                other_owner=intersection["other_owner"],
                other_kind=intersection["other_kind"],
                penetration_depth_m=surface["penetration_m"],
                move_direction=surface["facing"],
                move_direction_vector=surface["normal"],
                move_distance_m=surface["penetration_m"],
                from_behind=surface["from_behind"],
            )
        hidden = len(structure_surfaces) - _PLACEMENT_STRUCTURE_WARNING_CAP
        if hidden > 0:
            message = f"and {hidden} more structure surfaces penetrated (all listed in the report)"
            warnings.append(message)
            _emit_warning(
                metadata, "placement_intersection", f"Placement {name!r}: {message}",
                frame=int(frame), object_name=name, additional_surfaces=hidden,
            )
        report_rows.append({
            "object_name": name,
            "asset_id": item.get("asset_id"),
            "frame": int(frame),
            "anchor": item.get("anchor", "bbox_center"),
            "fit_mode": item.get("fit_mode", "exact"),
            "world_bounds_m": {"min": world_min, "max": world_max},
            "nearest_support": nearest_support,
            "gap_signed_cm": None if nearest_support is None else nearest_support["gap_signed_cm"],
            "intersections": intersections,
            "containment_tolerance_m": _PLACEMENT_INTERSECTION_TOLERANCE_M,
            "warnings": warnings,
        })
    metadata["placement_report"] = report_rows
    if search_budget["time_limited"]:
        _emit_warning(
            metadata, "placement_depth_time_limited",
            f"placement depth not measured for {search_budget['time_limited']} pairs "
            "(time budget)",
            frame=int(frame), unmeasured_pairs=search_budget["time_limited"],
            time_budget_s=_PLACEMENT_TIME_BUDGET_S,
        )
    if search_budget["skipped"]:
        _emit_warning(
            metadata, "placement_intersection_search_limited",
            f"Placement intersection depth searches were skipped for "
            f"{search_budget['skipped']} owner pairs after the per-build limit of "
            f"{search_budget['limit']}",
            frame=int(frame), skipped_owner_pairs=search_budget["skipped"],
            searched_owner_pairs=search_budget["searched"],
            search_limit=search_budget["limit"],
        )


def _entry_has_world_geometry(entry):
    return entry.get("vertices") is not None and entry.get("triangles") is not None


def _entry_aabb_overlap(first, second, *, inclusive=False):
    for axis in range(3):
        if inclusive:
            if first["world_max"][axis] < second["world_min"][axis]:
                return False
            if second["world_max"][axis] < first["world_min"][axis]:
                return False
        elif first["world_max"][axis] <= second["world_min"][axis]:
            return False
        elif second["world_max"][axis] <= first["world_min"][axis]:
            return False
    return True


def _point_inside_entry(entry, point, max_distance, Vector):
    if _entry_has_world_geometry(entry):
        return _inside_material(entry, point, max_distance, Vector)
    return all(
        entry["world_min"][axis] < float(point[axis]) < entry["world_max"][axis]
        for axis in range(3)
    )


def _entry_containment(container, samples, max_distance, Vector):
    count = 0
    max_depth = 0.0
    for point in samples.get("sample_points", ()):
        if not _point_inside_entry(container, point, max_distance, Vector):
            continue
        count += 1
        closest = container["bvh"].find_nearest(point)
        if closest[0] is not None and closest[3] is not None:
            max_depth = max(max_depth, float(closest[3]))
    return count, max_depth


def _translated_entry(entry, direction, distance, BVHTree, Vector):
    offset = tuple(float(component) * float(distance) for component in direction)
    shifted = dict(entry)
    shifted["world_min"] = [float(entry["world_min"][i]) + offset[i] for i in range(3)]
    shifted["world_max"] = [float(entry["world_max"][i]) + offset[i] for i in range(3)]
    shifted["sample_points"] = [
        Vector(tuple(float(point[i]) + offset[i] for i in range(3)))
        for point in entry.get("sample_points", ())
    ]
    if not _entry_has_world_geometry(entry):
        # The isolated worker seam has AABB-only fixtures. Production Blender
        # entries always take the real geometry path below.
        return shifted

    vertices = [
        tuple(float(point[i]) + offset[i] for i in range(3))
        for point in entry["vertices"]
    ]
    triangles = entry["triangles"]
    shifted["vertices"] = vertices
    shifted["bvh"] = BVHTree.FromPolygons(
        vertices, triangles, all_triangles=True, epsilon=0.0,
    )
    shifted_components = []
    for component in entry.get("components", ()):
        translated_component = dict(component)
        component_vertices = component.get("vertices")
        component_triangles = component.get("triangles")
        if component_vertices is not None and component_triangles is not None:
            translated_component["vertices"] = [
                tuple(float(point[i]) + offset[i] for i in range(3))
                for point in component_vertices
            ]
            translated_component["bvh"] = BVHTree.FromPolygons(
                translated_component["vertices"], component_triangles,
                all_triangles=True, epsilon=0.0,
            )
        else:
            translated_component["bvh"] = shifted["bvh"]
        shifted_components.append(translated_component)
    shifted["components"] = shifted_components
    return shifted


def _translated_pair_intersects(
    translated_entries, fixed_entries, direction, distance, direction_sign,
    BVHTree, Vector, max_distance, deadline=None,
):
    if deadline is not None and time.perf_counter() >= deadline:
        raise _PlacementBudgetExhausted
    translated = [
        _translated_entry(
            entry, tuple(direction_sign * float(value) for value in direction),
            distance, BVHTree, Vector,
        )
        for entry in translated_entries
    ]
    return _owner_pair_intersects(translated, fixed_entries, max_distance, Vector)


def _owner_pair_intersects(moving_entries, stationary_entries, max_distance, Vector):
    for moving in moving_entries:
        for stationary in stationary_entries:
            if not _entry_aabb_overlap(moving, stationary, inclusive=True):
                continue
            if _entry_has_world_geometry(moving) and _entry_has_world_geometry(stationary):
                if moving["bvh"].overlap(stationary["bvh"]):
                    return True
            elif _entry_aabb_overlap(moving, stationary):
                return True
            moving_inside, _depth = _entry_containment(
                stationary, moving, max_distance, Vector,
            )
            stationary_inside, _depth = _entry_containment(
                moving, stationary, max_distance, Vector,
            )
            if moving_inside or stationary_inside:
                return True
    return False


def _owner_bounds(entries):
    return (
        [min(float(entry["world_min"][axis]) for entry in entries) for axis in range(3)],
        [max(float(entry["world_max"][axis]) for entry in entries) for axis in range(3)],
    )


def _bounds_diagonal(bounds):
    return math.sqrt(sum((bounds[1][axis] - bounds[0][axis]) ** 2 for axis in range(3)))


def _other_overlap_normal(overlap_records):
    normal_sum = [0.0, 0.0, 0.0]
    area_sum = 0.0
    seen_faces = set()
    for other, pairs in overlap_records:
        triangles = other.get("triangles")
        vertices = other.get("vertices")
        if triangles is None or vertices is None:
            continue
        for _own_index, other_index in pairs:
            face_key = (id(other), other_index)
            if face_key in seen_faces or not 0 <= other_index < len(triangles):
                continue
            seen_faces.add(face_key)
            triangle = triangles[other_index]
            if len(triangle) < 3:
                continue
            a, b, c = (vertices[index] for index in triangle[:3])
            u = [float(b[i]) - float(a[i]) for i in range(3)]
            v = [float(c[i]) - float(a[i]) for i in range(3)]
            area_normal = (
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            )
            area = math.sqrt(sum(value * value for value in area_normal))
            if area <= 1e-12:
                continue
            area_sum += area
            for axis in range(3):
                normal_sum[axis] += area_normal[axis]
    magnitude = math.sqrt(sum(value * value for value in normal_sum))
    if area_sum <= 0.0 or magnitude <= 1e-12:
        return None
    return tuple(value / magnitude for value in normal_sum)


def _placement_directions(overlap_records):
    directions = [
        ("+X", (1.0, 0.0, 0.0)), ("-X", (-1.0, 0.0, 0.0)),
        ("+Y", (0.0, 1.0, 0.0)), ("-Y", (0.0, -1.0, 0.0)),
        ("+Z", (0.0, 0.0, 1.0)), ("-Z", (0.0, 0.0, -1.0)),
    ]
    normal = _other_overlap_normal(overlap_records)
    if normal is not None:
        directions.extend((
            (None, normal),
            (None, tuple(-value for value in normal)),
        ))
    deduplicated = []
    for label, direction in directions:
        if any(
            math.sqrt(sum((direction[i] - previous[1][i]) ** 2 for i in range(3))) <= 1e-6
            for previous in deduplicated
        ):
            continue
        if label is None:
            label = "(" + ", ".join(f"{value:.2f}" for value in direction) + ")"
        deduplicated.append((label, direction))
    return deduplicated


def _clearance_along_direction(
    moving_entries, stationary_entries, direction, distance_limit, BVHTree,
    Vector, max_distance, *, direction_sign=1.0, deadline=None,
):
    limit = float(distance_limit)
    if limit <= 0.0:
        return None
    tolerance = _PLACEMENT_INTERSECTION_TOLERANCE_M
    tested = {tolerance: True}  # Pair-level pre-check already found overlap here.

    def intersects_at(distance):
        distance = float(distance)
        if distance not in tested:
            tested[distance] = _translated_pair_intersects(
                moving_entries, stationary_entries, direction, distance,
                direction_sign, BVHTree, Vector, max_distance, deadline,
            )
        return tested[distance]

    step = max(tolerance, limit / 64.0)
    low = 0.0
    high = None
    while low < limit:
        sample = min(low + step, limit)
        if not intersects_at(sample):
            high = sample
            break
        low = sample
    if high is None:
        return None
    while high - low > _PLACEMENT_INTERSECTION_SEARCH_RESOLUTION_M:
        middle = (low + high) / 2.0
        if intersects_at(middle):
            low = middle
        else:
            high = middle
    return high


def _direction_label(direction):
    for axis in range(3):
        others = (index for index in range(3) if index != axis)
        if abs(abs(direction[axis]) - 1.0) <= 1e-6 and all(abs(direction[o]) <= 1e-6 for o in others):
            return _PLANE_AXIS_LABELS[axis][0 if direction[axis] > 0 else 1]
    return "(" + ", ".join(f"{float(value):.2f}" for value in direction) + ")"


def _dot3(first, second):
    return sum(float(first[i]) * float(second[i]) for i in range(3))


def _entry_surface_points(entry):
    vertices = entry.get("vertices")
    return vertices if vertices is not None else entry.get("sample_points", ())


def _box_face_triangles(world_min, world_max):
    """Outward-wound triangles for the six faces of an AABB-only structure entry."""
    triangles = []
    for axis in range(3):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        for side, plane in ((1, world_max[axis]), (0, world_min[axis])):
            corners = []
            for b_value, c_value in (
                (world_min[b], world_min[c]), (world_max[b], world_min[c]),
                (world_max[b], world_max[c]), (world_min[b], world_max[c]),
            ):
                corner = [0.0, 0.0, 0.0]
                corner[axis], corner[b], corner[c] = float(plane), float(b_value), float(c_value)
                corners.append(tuple(corner))
            if side == 0:
                corners.reverse()
            triangles.append((corners[0], corners[1], corners[2]))
            triangles.append((corners[0], corners[2], corners[3]))
    return triangles


def _raise_if_past(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise _PlacementBudgetExhausted


def _entry_triangle_grid(entry, deadline=None):
    """Spatial hash of an entry's triangle bounds, built once and kept on the entry."""
    grid = entry.get("_triangle_grid")
    if grid is not None:
        return grid
    vertices = entry["vertices"]
    low = [float(value) for value in entry["world_min"]]
    high = [float(value) for value in entry["world_max"]]
    cells = 32
    size = [max((high[axis] - low[axis]) / cells, 1e-6) for axis in range(3)]

    def cell_range(axis, lo_value, hi_value):
        return range(
            min(cells, max(0, int((lo_value - low[axis]) / size[axis]))),
            min(cells, max(0, int((hi_value - low[axis]) / size[axis]))) + 1,
        )

    buckets = {}
    bounds = []
    for index, triangle in enumerate(entry["triangles"]):
        if index % 2048 == 0:
            _raise_if_past(deadline)
        corners = [vertices[i] for i in triangle[:3]]
        lo = tuple(min(float(corner[axis]) for corner in corners) for axis in range(3))
        hi = tuple(max(float(corner[axis]) for corner in corners) for axis in range(3))
        bounds.append((lo, hi))
        for ix in cell_range(0, lo[0], hi[0]):
            for iy in cell_range(1, lo[1], hi[1]):
                for iz in cell_range(2, lo[2], hi[2]):
                    buckets.setdefault((ix, iy, iz), []).append(index)
    grid = (low, size, cells, buckets, bounds)
    entry["_triangle_grid"] = grid
    return grid


def _structure_triangles_near(entry, bounds_min, bounds_max, deadline=None):
    """Structure triangles whose bounds touch the asset's bounds, as world-space tuples."""
    if not _entry_has_world_geometry(entry):
        return _box_face_triangles(entry["world_min"], entry["world_max"])
    low, size, cells, buckets, bounds = _entry_triangle_grid(entry, deadline)
    ranges = [
        range(
            min(cells, max(0, int((bounds_min[axis] - low[axis]) / size[axis]))),
            min(cells, max(0, int((bounds_max[axis] - low[axis]) / size[axis]))) + 1,
        )
        for axis in range(3)
    ]
    candidates = set()
    for ix in ranges[0]:
        for iy in ranges[1]:
            for iz in ranges[2]:
                candidates.update(buckets.get((ix, iy, iz), ()))
    vertices = entry["vertices"]
    triangles = entry["triangles"]
    nearby = []
    for index in sorted(candidates):
        lo, hi = bounds[index]
        if any(hi[axis] < bounds_min[axis] or lo[axis] > bounds_max[axis] for axis in range(3)):
            continue
        nearby.append(tuple(
            tuple(float(vertices[corner][axis]) for axis in range(3))
            for corner in triangles[index][:3]
        ))
    return nearby


def _triangle_normal(triangle):
    a, b, c = triangle
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    normal = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )
    length = math.sqrt(sum(value * value for value in normal))
    if length <= 1e-12:
        return None
    return tuple(value / length for value in normal)


def _cluster_planes(triangles, deadline=None):
    """Group triangles lying in one plane: normals within 5 degrees, offsets within 5 mm."""
    minimum_cosine = math.cos(math.radians(_PLANE_CLUSTER_MAX_ANGLE_DEG))
    clusters = []
    for count, triangle in enumerate(triangles):
        if count % 256 == 0:
            _raise_if_past(deadline)
        normal = _triangle_normal(triangle)
        if normal is None:
            continue
        centroid = tuple(sum(corner[i] for corner in triangle) / 3.0 for i in range(3))
        for cluster in clusters:
            if (
                _dot3(cluster["normal"], normal) >= minimum_cosine
                and abs(_dot3(cluster["normal"], centroid) - cluster["offset"])
                <= _PLANE_CLUSTER_OFFSET_M
            ):
                cluster["triangles"].append(triangle)
                break
        else:
            clusters.append({
                "normal": normal,
                "offset": _dot3(normal, centroid),
                "origin": centroid,
                "triangles": [triangle],
            })
    for cluster in clusters:
        corners = [corner for triangle in cluster["triangles"] for corner in triangle]
        cluster["bounds"] = (
            tuple(min(corner[axis] for corner in corners) for axis in range(3)),
            tuple(max(corner[axis] for corner in corners) for axis in range(3)),
        )
        cluster["area"] = sum(_triangle_area(triangle) for triangle in cluster["triangles"])
    return clusters


def _triangle_area(triangle):
    a, b, c = triangle
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    return 0.5 * math.sqrt(
        (u[1] * v[2] - u[2] * v[1]) ** 2
        + (u[2] * v[0] - u[0] * v[2]) ** 2
        + (u[0] * v[1] - u[1] * v[0]) ** 2
    )


def _plane_basis(normal):
    helper = (1.0, 0.0, 0.0) if abs(normal[0]) < 0.9 else (0.0, 1.0, 0.0)
    u = (
        normal[1] * helper[2] - normal[2] * helper[1],
        normal[2] * helper[0] - normal[0] * helper[2],
        normal[0] * helper[1] - normal[1] * helper[0],
    )
    length = math.sqrt(sum(value * value for value in u))
    u = tuple(value / length for value in u)
    v = (
        normal[1] * u[2] - normal[2] * u[1],
        normal[2] * u[0] - normal[0] * u[2],
        normal[0] * u[1] - normal[1] * u[0],
    )
    return u, v


def _cluster_point_test(cluster):
    """Return a function telling whether a world point projects inside the cluster."""
    u, v = _plane_basis(cluster["normal"])
    projected = []
    for triangle in cluster["triangles"]:
        a, b, c = ((_dot3(u, corner), _dot3(v, corner)) for corner in triangle)
        edge_u = (b[0] - a[0], b[1] - a[1])
        edge_v = (c[0] - a[0], c[1] - a[1])
        determinant = edge_u[0] * edge_v[1] - edge_u[1] * edge_v[0]
        if abs(determinant) <= 1e-14:
            continue
        projected.append((a, edge_u, edge_v, determinant))
    if not projected:
        def nowhere(_point):
            return False

        nowhere.strict = nowhere
        return nowhere
    xs = [corner[0] for a, eu, ev, _d in projected for corner in (a, (a[0] + eu[0], a[1] + eu[1]), (a[0] + ev[0], a[1] + ev[1]))]
    ys = [corner[1] for a, eu, ev, _d in projected for corner in (a, (a[0] + eu[0], a[1] + eu[1]), (a[0] + ev[0], a[1] + ev[1]))]
    min_x, min_y = min(xs), min(ys)
    cells = max(1, min(32, int(math.sqrt(len(projected))) + 1))
    cell_x = max((max(xs) - min_x) / cells, 1e-9)
    cell_y = max((max(ys) - min_y) / cells, 1e-9)
    buckets = {}
    for index, (a, eu, ev, _determinant) in enumerate(projected):
        tri_x = (a[0], a[0] + eu[0], a[0] + ev[0])
        tri_y = (a[1], a[1] + eu[1], a[1] + ev[1])
        for i in range(int((min(tri_x) - min_x) / cell_x), int((max(tri_x) - min_x) / cell_x) + 1):
            for j in range(int((min(tri_y) - min_y) / cell_y), int((max(tri_y) - min_y) / cell_y) + 1):
                buckets.setdefault((i, j), []).append(index)
    epsilon = 1e-6

    def contains(x, y):
        for index in buckets.get((int((x - min_x) / cell_x), int((y - min_y) / cell_y)), ()):
            a, eu, ev, determinant = projected[index]
            dx, dy = x - a[0], y - a[1]
            s = (dx * ev[1] - dy * ev[0]) / determinant
            t = (eu[0] * dy - eu[1] * dx) / determinant
            if s >= -epsilon and t >= -epsilon and s + t <= 1.0 + epsilon:
                return True
        return False

    def inside(point):
        return contains(_dot3(u, point), _dot3(v, point))

    def strictly_inside(point):
        """Inside with a 1 mm margin: points on the cluster's outer edge are excluded."""
        x, y = _dot3(u, point), _dot3(v, point)
        margin = 1e-3
        return all(
            contains(x + dx, y + dy)
            for dx, dy in ((0.0, 0.0), (margin, 0.0), (-margin, 0.0), (0.0, margin), (0.0, -margin))
        )

    inside.strict = strictly_inside
    return inside


def _describe_surface(normal):
    minimum_cosine = math.cos(math.radians(_PLANE_CLUSTER_MAX_ANGLE_DEG))
    for axis in range(3):
        if abs(normal[axis]) >= minimum_cosine:
            return _PLANE_AXIS_LABELS[axis][0 if normal[axis] > 0 else 1]
    return "(" + ", ".join(f"{value:.2f}" for value in normal) + ")"


class _PointGrid:
    """Spatial hash of an asset's vertices, queried by cluster bounds."""

    def __init__(self, points):
        self.points = points
        self.low = [min(point[axis] for point in points) for axis in range(3)]
        high = [max(point[axis] for point in points) for axis in range(3)]
        self.reach = math.sqrt(sum((high[i] - self.low[i]) ** 2 for i in range(3)))
        self.cell = max(self.reach / 12.0, 1e-3)
        self.buckets = {}
        for index, point in enumerate(points):
            self.buckets.setdefault(self._key(point), []).append(index)

    def _key(self, point):
        return tuple(int((point[axis] - self.low[axis]) / self.cell) for axis in range(3))

    def over_cluster(self, cluster):
        """(index, depth) of the points whose projection onto the plane lands in its bounds."""
        normal, offset = cluster["normal"], cluster["offset"]
        lo, hi = cluster["bounds"]
        spans = []
        for axis in range(3):
            pad = self.reach * abs(normal[axis]) + 1e-6
            spans.append(range(
                max(0, int((lo[axis] - pad - self.low[axis]) / self.cell)),
                max(-1, int((hi[axis] + pad - self.low[axis]) / self.cell)) + 1,
            ))
        found = []
        for ix in spans[0]:
            for iy in spans[1]:
                for iz in spans[2]:
                    for index in self.buckets.get((ix, iy, iz), ()):
                        x, y, z = self.points[index]
                        depth = offset - (normal[0] * x + normal[1] * y + normal[2] * z)
                        if (
                            lo[0] - 1e-6 <= x + depth * normal[0] <= hi[0] + 1e-6
                            and lo[1] - 1e-6 <= y + depth * normal[1] <= hi[1] + 1e-6
                            and lo[2] - 1e-6 <= z + depth * normal[2] <= hi[2] + 1e-6
                        ):
                            found.append((index, depth))
        return found


def _measure_structure_intersection(
    owner_name, own_entries, structure_entries, max_distance, Vector, deadline=None,
):
    """Measure how far an asset penetrates each surface plane of one structure owner."""
    own_min, own_max = _owner_bounds(own_entries)
    triangles = []
    surface_pair_count = 0
    contained_sample_count = 0
    max_containment_depth = 0.0
    for own in own_entries:
        for other in structure_entries:
            _raise_if_past(deadline)
            if not _entry_aabb_overlap(own, other, inclusive=True):
                continue
            pairs = own["bvh"].overlap(other["bvh"])
            surface_pair_count += len(pairs)
            own_contained, own_depth = _entry_containment(other, own, max_distance, Vector)
            other_contained, other_depth = _entry_containment(own, other, max_distance, Vector)
            contained_sample_count += own_contained + other_contained
            max_containment_depth = max(max_containment_depth, own_depth, other_depth)
            if pairs or own_contained:
                triangles.extend(_structure_triangles_near(other, own_min, own_max, deadline))
    if not surface_pair_count and not contained_sample_count:
        return None

    centre = [(own_min[i] + own_max[i]) / 2.0 for i in range(3)]
    points = [
        (float(point[0]), float(point[1]), float(point[2]))
        for entry in own_entries for point in _entry_surface_points(entry)
    ]
    tolerance = _PLACEMENT_INTERSECTION_TOLERANCE_M
    if not points:
        return None
    clusters = _cluster_planes(triangles, deadline)
    grid = _PointGrid(points)
    # Each vertex belongs to the room-facing plane it is least deep behind, so a
    # vertex on a sill, shelf edge or reflex corner is judged by the face it rests on.
    least_deep = {}
    straddling = []
    room_facing = []
    explained = False
    away_clusters = []
    for cluster_index, cluster in enumerate(clusters):
        _raise_if_past(deadline)
        away = _dot3(
            [centre[i] - cluster["origin"][i] for i in range(3)], cluster["normal"],
        ) < -tolerance
        if away:
            if cluster["area"] >= _PLACEMENT_MIN_STRADDLE_AREA_M2:
                away_clusters.append(cluster_index)  # not a small facet
            continue
        room_facing.append(cluster_index)
        candidates = grid.over_cluster(cluster)
        if not candidates:
            continue
        inside = _cluster_point_test(cluster)
        for index, depth in candidates:
            if depth >= -1e-6 and inside(points[index]):
                explained = True
                current = least_deep.get(index)
                if current is None or depth < current[0]:
                    least_deep[index] = (max(depth, 0.0), cluster_index)
    # The asset's volume is mostly on the far side of an away-facing plane. It
    # still matters when part of the asset sticks out in front of it, but only
    # vertices strictly inside the plane's extent count, and a vertex a
    # room-facing face already holds at the same or a smaller depth is just
    # resting on that face (a board on a counter edge, a fridge against its end).
    for cluster_index in away_clusters:
        _raise_if_past(deadline)
        cluster = clusters[cluster_index]
        candidates = grid.over_cluster(cluster)
        if not candidates:
            continue
        strictly_inside = _cluster_point_test(cluster).strict
        deepest, has_front = 0.0, False
        for index, depth in candidates:
            if not strictly_inside(points[index]):
                continue
            if depth < -1e-6:
                has_front = True
                continue
            held = least_deep.get(index)
            if depth > 1e-6 and (held is None or held[0] > depth):
                explained = True
                deepest = max(deepest, depth)
        if deepest > 1e-6 and has_front:
            straddling.append((cluster_index, deepest))

    depth_by_cluster = {}
    for depth, cluster_index in least_deep.values():
        depth_by_cluster[cluster_index] = max(depth_by_cluster.get(cluster_index, 0.0), depth)

    def surface(cluster_index, penetration, *, from_behind):
        normal = [float(value) for value in clusters[cluster_index]["normal"]]
        facing = _describe_surface(normal)
        return {
            "kind": "surface",
            "facing": facing,
            "description": f"surface facing {facing}",
            "normal": normal,
            "penetration_m": penetration,
            "from_behind": from_behind,
            "intersects": penetration > tolerance,
        }

    surfaces = [
        surface(cluster_index, penetration, from_behind=False)
        for cluster_index, penetration in depth_by_cluster.items() if penetration > 1e-6
    ]
    for cluster_index, penetration in straddling:
        normal = clusters[cluster_index]["normal"]
        if any(
            kept["intersects"] and _dot3(kept["normal"], normal) <= -0.9 for kept in surfaces
        ):
            continue  # the opposite face of a slab the asset already crosses
        surfaces.append(surface(cluster_index, penetration, from_behind=True))

    record = {
        "other_owner": owner_name,
        "other_kind": "structure",
        "surface_intersection_triangle_pairs": surface_pair_count,
        "contained_sample_count": contained_sample_count,
        "max_measured_containment_depth_m": max_containment_depth,
        "containment_tolerance_m": tolerance,
        "surface_intersection_tolerance_m": tolerance,
    }
    unmeasured = {
        "penetration_depth_m": None,
        "move_direction": None,
        "move_distance_m": None,
        "intersects": True,
    }
    if not surfaces:
        if not room_facing:
            record.update(unmeasured, depth_search_failed=True, deeply_intersecting=True)
            return record
        if surface_pair_count and not explained:
            # The surfaces cross but no plane accounts for it, as when a beam
            # passes through a low-poly prop without touching a vertex.
            record.update(unmeasured, depth_not_measured=True)
            return record
        return None
    surfaces.sort(key=lambda value: -value["penetration_m"])
    deepest = surfaces[0]
    record.update({
        "penetration_depth_m": deepest["penetration_m"],
        "move_direction": deepest["facing"],
        "move_direction_vector": deepest["normal"],
        "move_distance_m": deepest["penetration_m"],
        "intersects": deepest["intersects"],
        "surfaces": surfaces,
    })
    return record


def _mirrored_pair_record(record, other_owner):
    """The same placed-asset pair seen from the other asset: the move is reversed."""
    mirrored = dict(record)
    mirrored["other_owner"] = other_owner
    vector = record.get("move_direction_vector")
    if vector is not None:
        flipped = [-float(value) + 0.0 for value in vector]
        mirrored["move_direction_vector"] = flipped
        mirrored["move_direction"] = _direction_label(flipped)
    return mirrored


def _measure_prop_pair(
    own_entries, other_owner, stationary_entries, Vector, *,
    max_distance, BVHTree, search_budget,
):
    """Translation search for one placed-asset pair; None when the pair does not touch."""
    overlap_records = []
    surface_pair_count = 0
    contained_sample_count = 0
    max_containment_depth = 0.0
    for own in own_entries:
        for other in stationary_entries:
            if not _entry_aabb_overlap(own, other, inclusive=True):
                continue
            pairs = own["bvh"].overlap(other["bvh"])
            surface_pair_count += len(pairs)
            if pairs:
                overlap_records.append((other, pairs))
            own_contained, own_depth = _entry_containment(other, own, max_distance, Vector)
            other_contained, other_depth = _entry_containment(own, other, max_distance, Vector)
            contained_sample_count += own_contained + other_contained
            max_containment_depth = max(max_containment_depth, own_depth, other_depth)
    if not surface_pair_count and not contained_sample_count:
        return None

    tolerance = _PLACEMENT_INTERSECTION_TOLERANCE_M
    record = {
        "other_owner": other_owner,
        "other_kind": "placed_asset",
        "surface_intersection_triangle_pairs": surface_pair_count,
        "contained_sample_count": contained_sample_count,
        "max_measured_containment_depth_m": max_containment_depth,
        "containment_tolerance_m": tolerance,
        "surface_intersection_tolerance_m": tolerance,
    }
    unmeasured = {
        "penetration_depth_m": None,
        "move_direction": None,
        "move_distance_m": None,
        "intersects": True,
        "depth_search_skipped": True,
    }
    if search_budget["searched"] >= search_budget["limit"]:
        search_budget["skipped"] += 1
        record.update(unmeasured)
        return record
    if time.perf_counter() >= search_budget["deadline"]:
        search_budget["time_limited"] += 1
        record.update(unmeasured, depth_search_time_limited=True)
        return record

    search_budget["searched"] += 1
    try:
        candidate = _search_prop_pair_clearance(
            own_entries, stationary_entries, overlap_records, Vector,
            max_distance=max_distance, BVHTree=BVHTree, deadline=search_budget["deadline"],
        )
    except _PlacementBudgetExhausted:
        search_budget["time_limited"] += 1
        record.update(unmeasured, depth_search_time_limited=True)
        return record
    if candidate is None:
        # The initial overlap is known, but no candidate direction cleared
        # it by D; keep the fact visible without fabricating a depth.
        record.update({
            "penetration_depth_m": None,
            "move_direction": None,
            "move_distance_m": None,
            "intersects": True,
            "depth_search_failed": True,
            "deeply_intersecting": True,
        })
        return record
    depth, direction_label, direction = candidate
    record.update({
        "penetration_depth_m": depth,
        "move_direction": direction_label,
        "move_direction_vector": [float(value) for value in direction],
        "move_distance_m": depth,
        "intersects": depth > tolerance
        and not math.isclose(depth, tolerance, rel_tol=0.0, abs_tol=1e-9),
    })
    return record


def _search_prop_pair_clearance(
    own_entries, stationary_entries, overlap_records, Vector, *,
    max_distance, BVHTree, deadline,
):
    """Smallest translation of the first asset that clears the second, or None."""
    if BVHTree is None:
        BVHTree = next((
            type(entry["bvh"])
            for entry in (*own_entries, *stationary_entries)
            if callable(getattr(type(entry["bvh"]), "FromPolygons", None))
        ), None)
    distance_limit = (
        _bounds_diagonal(_owner_bounds(own_entries))
        + _bounds_diagonal(_owner_bounds(stationary_entries))
    )
    directions = _placement_directions(overlap_records)
    own_triangle_count = sum(len(entry.get("triangles") or ()) for entry in own_entries)
    other_triangle_count = sum(len(entry.get("triangles") or ()) for entry in stationary_entries)
    if own_triangle_count <= other_triangle_count:
        translated_entries, fixed_entries, direction_sign = own_entries, stationary_entries, 1.0
    else:
        translated_entries, fixed_entries, direction_sign = stationary_entries, own_entries, -1.0

    for label, direction in directions:
        if not _translated_pair_intersects(
            translated_entries, fixed_entries, direction,
            _PLACEMENT_INTERSECTION_TOLERANCE_M, direction_sign,
            BVHTree, Vector, max_distance, deadline,
        ):
            return _PLACEMENT_INTERSECTION_TOLERANCE_M, label, direction
    if distance_limit <= 0.0:
        return None
    best = None
    for label, direction in directions:
        # Later directions only matter if they clear within the best distance so far.
        limit = distance_limit if best is None else best[0]
        distance = _clearance_along_direction(
            translated_entries, fixed_entries, direction, limit,
            BVHTree, Vector, max_distance, direction_sign=direction_sign, deadline=deadline,
        )
        if distance is not None and (best is None or distance < best[0]):
            best = (distance, label, direction)
    return best


def _measure_structure_row(
    owner_name, own_entries, structure_entries, max_distance, Vector, search_budget,
):
    """Structure measurement under the shared per-build time budget."""
    unmeasured = {
        "other_owner": owner_name,
        "other_kind": "structure",
        "penetration_depth_m": None,
        "move_direction": None,
        "move_distance_m": None,
        "intersects": True,
        "depth_search_time_limited": True,
    }
    try:
        _raise_if_past(search_budget["deadline"])
        return _measure_structure_intersection(
            owner_name, own_entries, structure_entries, max_distance, Vector,
            search_budget["deadline"],
        )
    except _PlacementBudgetExhausted:
        if not any(
            _entry_aabb_overlap(own, other, inclusive=True)
            for own in own_entries for other in structure_entries
        ):
            return None
        search_budget["time_limited"] += 1
        return unmeasured


def _measure_asset_intersections(
    placement_name, own_entries, placement_names, mesh_entries, Vector, *,
    max_distance, BVHTree=None, search_budget, kind=None,
):
    """Intersection rows for one asset; ``kind`` limits them to structure or placed assets."""
    if not own_entries:
        return []
    other_groups = {}
    for other in mesh_entries:
        other_owner = other["owner_name"]
        if other_owner == placement_name or other["figure"]:
            continue
        if not other["structure"] and other_owner not in placement_names:
            continue
        key = (other_owner, "placed_asset" if other_owner in placement_names else "structure")
        if kind is None or key[1] == kind:
            other_groups.setdefault(key, []).append(other)

    rows = []
    for (other_owner, group_kind), stationary_entries in other_groups.items():
        if group_kind == "structure":
            record = _measure_structure_row(
                other_owner, own_entries, stationary_entries, max_distance, Vector,
                search_budget,
            )
        else:
            pair_key = frozenset((placement_name, other_owner))
            pair_records = search_budget["pair_records"]
            if pair_key in pair_records:
                stored = pair_records[pair_key]
                record = None if stored is None else _mirrored_pair_record(stored, other_owner)
            else:
                record = _measure_prop_pair(
                    own_entries, other_owner, stationary_entries, Vector,
                    max_distance=max_distance, BVHTree=BVHTree, search_budget=search_budget,
                )
                pair_records[pair_key] = record
        if record is not None:
            rows.append(record)
    return sorted(rows, key=lambda value: (value["other_kind"], value["other_owner"]))


def _validate_scene_geometry(bpy, Vector, BVHTree, plan, metadata):
    scene = bpy.context.scene
    radius = 100.0
    for obj in scene.objects:
        if obj.type == "MESH":
            radius = max(radius, float(obj.dimensions.length) * 3.0)
    frames = _anomaly_check_frames(plan)
    bvh_cache = {}
    for frame in frames:
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        mesh_entries = _mesh_bvhs(bpy, BVHTree, Vector, cache=bvh_cache)
        camera_position, _ = _camera_pose_geometry(
            bpy, Vector, mesh_entries, frame, metadata, max_distance=radius,
        )
        _check_figure_intersections(mesh_entries, frame, metadata, Vector, max_distance=radius)
        _check_partial_occlusion(
            bpy, Vector, mesh_entries, plan, camera_position, radius, metadata,
        )
        if frame == int(plan.get("frame_start", 1)):
            _placement_report(
                mesh_entries, frame, metadata, Vector,
                max_distance=radius, BVHTree=BVHTree,
                scene=scene,
            )


def _named_light_object(bpy, name):
    direct = bpy.data.objects.get(name)
    if direct is not None and direct.type == "LIGHT":
        return direct
    matches = [obj for obj in bpy.data.objects if obj.type == "LIGHT" and obj.data.name == name]
    if len(matches) == 1:
        return matches[0]
    return None


def _apply_worker_anomaly(bpy, plan):
    anomaly = plan.get("anomaly")
    if not isinstance(anomaly, dict):
        return
    kind = anomaly.get("kind")
    event_sec = float(plan.get("event_sec", 0.0))
    frame_end = int(plan.get("frame_end", 1))
    fps = float(plan.get("fps", 60))
    start_frame = min(frame_end, max(1, math.ceil(event_sec * fps - 1e-9) + 1))
    duration = float(anomaly.get("timing", {}).get("duration_sec", 1.0))
    end_frame = min(frame_end, max(1, math.ceil((event_sec + duration) * fps - 1e-9) + 1))

    if kind == "light_flicker":
        light_obj = _named_light_object(bpy, anomaly["light_name"])
        if light_obj is None:
            raise RuntimeError(f"light_flicker references missing structure or placed light {anomaly['light_name']!r}")
        base_energy = float(light_obj.data.energy)
        if base_energy <= 0:
            raise RuntimeError(f"light_flicker target {anomaly['light_name']!r} has zero energy")
        span = end_frame - start_frame
        if span < 2:
            raise RuntimeError("light_flicker timing must span at least two rendered frames")
        intervals = min(span, max(2, round(span / fps * float(anomaly["frequency_hz"]) * 2)))
        if intervals % 2:
            intervals = intervals - 1 if intervals > 2 else 2
        for index in range(intervals + 1):
            frame = start_frame + round(span * index / intervals)
            energy = base_energy * (1 - float(anomaly["flicker_fraction"])) if index % 2 else base_energy
            light_obj.data.energy = energy
            light_obj.data.keyframe_insert(data_path="energy", frame=frame)
        _linearize_action(light_obj.data)
    elif kind == "door_or_object_movement":
        target_name = anomaly["target_object"]
        target = bpy.data.objects.get(target_name)
        if target is None:
            raise RuntimeError(f"door_or_object_movement references missing structure or placed object {target_name!r}")
        path = anomaly["path"]
        available = end_frame - start_frame + 1
        if available < len(path):
            raise RuntimeError(f"door_or_object_movement timing provides {available} frames for {len(path)} path points")
        for index, point in enumerate(path):
            frame = start_frame + round((end_frame - start_frame) * index / (len(path) - 1))
            if target.parent is None:
                target.location = tuple(point)
            else:
                matrix = target.matrix_world.copy()
                matrix.translation = tuple(point)
                target.matrix_world = matrix
            target.keyframe_insert(data_path="location", frame=frame)
        _linearize_action(target)
    elif kind == "object_appearing_disappearing":
        target_name = anomaly["target_object"]
        target = bpy.data.objects.get(target_name)
        if target is None:
            raise RuntimeError(f"object_appearing_disappearing references missing structure or placed object {target_name!r}")
        if start_frame > 1:
            target.hide_render = True
            target.keyframe_insert(data_path="hide_render", frame=1)
        target.hide_render = False
        target.keyframe_insert(data_path="hide_render", frame=start_frame)
        if end_frame > start_frame:
            target.hide_render = True
            target.keyframe_insert(data_path="hide_render", frame=end_frame)
        _constantize_action_path(target, "hide_render")


def _configure_filepaths_for_project(bpy):
    filepaths = bpy.context.preferences.filepaths
    filepaths.use_auto_save_temporary_files = False
    if filepaths.use_auto_save_temporary_files:
        raise RuntimeError("Blender temporary autosaves could not be disabled")
    if hasattr(filepaths, "use_auto_save"):
        filepaths.use_auto_save = False
        if filepaths.use_auto_save:
            raise RuntimeError("Blender autosave could not be disabled")
    filepaths.save_version = 0
    filepaths.file_preview_type = "NONE"
    if filepaths.file_preview_type != "NONE":
        raise RuntimeError("Blender scene preview generation could not be disabled")
    if hasattr(filepaths, "use_file_compression"):
        filepaths.use_file_compression = False
        if filepaths.use_file_compression:
            raise RuntimeError("Blender .blend compression could not be disabled")


def _run_build_scene(plan, bpy, Euler, Matrix, Vector):
    output = plan["outputs"]
    started = time.monotonic()
    metadata = {
        "schema_version": 1,
        "operation": "build_scene",
        "shot_id": plan["shot_id"],
        "shot_version": plan["shot_version"],
        "run_id": plan["run_id"],
        "tool_version": bpy.app.version_string,
        "build_hash": getattr(bpy.app, "build_hash", b"").decode("utf-8", "replace")
        if isinstance(getattr(bpy.app, "build_hash", b""), bytes)
        else str(getattr(bpy.app, "build_hash", "")),
        "geometry_checks": [],
        "asset_bounds": [],
        "placement_report": [],
        "figure_framing_checks": [],
        "partial_occlusion": [],
        "animation_retime": None,
        "warnings": [],
        "warning_details": [],
        "status": "running",
        "traceback": None,
        "child_pid": os.getpid(),
    }
    _write_json(output["metadata"], metadata)
    try:
        project_root = plan.get("runtime", {}).get("project_root")
        attempt_dir = plan.get("runtime", {}).get("attempt_dir")
        if (
            not isinstance(project_root, str) or not os.path.isabs(project_root)
            or not isinstance(attempt_dir, str) or not os.path.isabs(attempt_dir)
            or not _contained_path(project_root, attempt_dir)
        ):
            raise RuntimeError("build_scene runtime paths are not contained absolute paths")
        location_structure = plan["location_structure"]
        metadata["location_structure_sha256"] = location_structure["sha256"]
        shared = plan["shared_base"]
        if shared.get("input") is not None:
            _open_shared_base(bpy, shared, project_root)
        else:
            _open_verified_blend(bpy, shared["structure"], "Location structure", project_root)
        _configure_filepaths_for_project(bpy)
        _build_shared_base(
            bpy, Matrix, Euler, Vector, shared, plan["camera"], metadata,
            project_root, attempt_dir,
        )

        # The immutable base has no shot camera or anomaly. These are added only to
        # the shot copy, after reopening the base or finishing its cache miss build.
        # Preserve the shared Location animation's source timing before adding any
        # shot-authored keys, which are already expressed at the plan rate. This
        # mutates only the opened shot copy; the shared base receipt stays untouched.
        scene = bpy.context.scene
        metadata["animation_retime"] = _retime_scene_animation(
            bpy, scene, target_fps=float(plan["fps"]), metadata=metadata,
        )
        _populate_shot(bpy, Matrix, Euler, Vector, bpy.context.scene, plan, metadata)
        _apply_worker_anomaly(bpy, plan)
        _record_figure_framing_checks(metadata, plan.get("scene", {}))
        scene = bpy.context.scene
        scene.frame_start = int(plan["frame_start"])
        scene.frame_end = int(plan["frame_end"])
        scene.render.fps = int(plan["fps_integer"])
        scene.render.fps_base = float(plan["fps_base"])
        scene.render.resolution_x = int(plan["width"])
        scene.render.resolution_y = int(plan["height"])
        scene.render.resolution_percentage = 100
        scene.render.filepath = _force_output_path(
            os.path.join(attempt_dir, "frames", "frame_000001.exr"), attempt_dir,
        )
        scene.frame_set(int(plan["frame_start"]))
        bpy.context.view_layer.update()
        from mathutils.bvhtree import BVHTree

        _validate_scene_geometry(bpy, Vector, BVHTree, plan, metadata)
        scene["shotwright_location_structure"] = {
            "location_id": location_structure["location_id"],
            "location_version": location_structure["location_version"],
            "build_run_id": location_structure["build_run_id"],
            "sha256": location_structure["sha256"],
        }
        scene["shotwright_shared_base"] = shared["key"]
        _verify_rebuilt_compositor_dependencies(
            bpy, project_root, scene, plan["camera"], plan["mode"],
        )
        bpy.ops.file.pack_all()
        _verify_rebuilt_compositor_dependencies(
            bpy, project_root, scene, plan["camera"], plan["mode"],
        )
        scene.render.filepath = _force_output_path(
            os.path.join(attempt_dir, "frames", "frame_000001.exr"), attempt_dir,
        )
        result = bpy.ops.wm.save_as_mainfile(filepath=output["blend"], compress=False)
        if "FINISHED" not in result or not os.path.isfile(output["blend"]):
            raise RuntimeError("could not save the built shot scene .blend")
        metadata["scene_blend_sha256"] = _sha256_file(output["blend"])
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(exc).__name__}: {exc}"
        metadata["traceback"] = traceback.format_exc()[-16384:]
        print("BUILD_SCENE_TRACEBACK " + str(metadata["traceback"]), file=sys.stderr, flush=True)
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        _write_json(output["metadata"], metadata)
        print("BUILD_SCENE_METADATA " + json.dumps(metadata, sort_keys=True), flush=True)


def _run(plan_path: str) -> None:
    with open(plan_path, encoding="utf-8") as stream:
        plan = json.load(stream)
    # The runner passes this path before Blender starts, and we reapply it before
    # job-specific imports so later Python and OS temp consumers stay inside the
    # supervisor-created, authorized attempt directory.
    temp_dir = plan.get("runtime", {}).get("temp_dir")
    if not isinstance(temp_dir, str) or not os.path.isabs(temp_dir) or not os.path.isdir(temp_dir):
        raise RuntimeError(
            "plan runtime.temp_dir must be an existing authorized absolute directory"
        )
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = temp_dir
    import bpy
    from mathutils import Euler, Matrix, Vector

    if plan.get("operation") == "prop_turntable":
        _run_turntable(plan, bpy, Euler, Matrix, Vector)
        return
    if plan.get("operation") == "build_scene":
        _run_build_scene(plan, bpy, Euler, Matrix, Vector)
        return

    project_root = plan.get("runtime", {}).get("project_root")
    attempt_dir = plan.get("runtime", {}).get("attempt_dir")
    if (
        not isinstance(project_root, str) or not os.path.isabs(project_root)
        or not isinstance(attempt_dir, str) or not os.path.isabs(attempt_dir)
        or not _contained_path(project_root, attempt_dir)
    ):
        raise RuntimeError("render runtime paths are not contained absolute paths")

    started = time.monotonic()
    output = plan["outputs"]
    camera_settings = plan["camera"]
    metadata = {
        "asset_bounds": [],
        "geometry_checks": [],
        "placement_report": [],
        "figure_framing_checks": [],
        "partial_occlusion": [],
        "warnings": [],
        "warning_details": [],
        "build_report": plan.get("build_report", {}),
        "animation_retime": None,
        "schema_version": 1,
        "shot_id": plan["shot_id"],
        "shot_version": plan["shot_version"],
        "run_id": plan["run_id"],
        "tool_version": bpy.app.version_string,
        "build_hash": getattr(bpy.app, "build_hash", b"").decode("utf-8", "replace")
        if isinstance(getattr(bpy.app, "build_hash", b""), bytes)
        else str(getattr(bpy.app, "build_hash", "")),
        "actual_device": "initializing",
        "applied_settings": {
            **camera_settings,
            "engine": plan["engine"],
            "width": plan["width"],
            "height": plan["height"],
            "pixel_aspect": plan["pixel_aspect"],
            "display_aspect_ratio": plan["display_aspect_ratio"],
            "fps": plan["fps"],
            "fps_integer": plan["fps_integer"],
            "fps_base": plan["fps_base"],
            "render_semantics_version": plan["render_semantics_version"],
            "output_frame": plan["render_frame_start"],
            "samples": plan["samples"],
        },
        "geometry_fingerprint": None,
        "child_pid": os.getpid(),
        "elapsed_seconds": None,
        "status": "running",
    }
    build_report = metadata["build_report"]
    if isinstance(build_report, dict):
        for field in ("geometry_checks", "placement_report", "figure_framing_checks", "partial_occlusion"):
            value = build_report.get(field)
            if isinstance(value, list):
                metadata[field] = value
        build_warnings = build_report.get("warnings")
        if isinstance(build_warnings, list):
            metadata["warnings"].extend(item for item in build_warnings if isinstance(item, str))
        warning_details = build_report.get("warning_details")
        if isinstance(warning_details, list):
            metadata["warning_details"].extend(item for item in warning_details if isinstance(item, dict))
    if not metadata["figure_framing_checks"]:
        _record_figure_framing_checks(metadata, plan.get("scene", {}))
    # Emit identity before any geometry work so failures still leave attributable metadata.
    _write_json(output["metadata"], metadata)
    try:
        shared = plan.get("shared_base")
        scene_blend = plan.get("scene_blend")
        if isinstance(scene_blend, dict):
            _open_verified_blend(
                bpy,
                scene_blend,
                "saved shot scene",
                project_root,
                compositor_settings=(camera_settings, plan["mode"]),
            )
        elif shared is not None and shared["input"] is not None:
            _open_shared_base(bpy, shared, project_root)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        if isinstance(scene_blend, dict):
            metadata["animation_retime"] = _retime_scene_animation(
                bpy, scene, target_fps=float(plan["fps"]), metadata=metadata,
            )
        else:
            metadata["animation_retime"] = {
                "performed": False,
                "reason": "scene animation will be authored at the requested frame rate",
                "target_fps": float(plan["fps"]),
            }
        filepaths = bpy.context.preferences.filepaths
        filepaths.use_auto_save_temporary_files = False
        if filepaths.use_auto_save_temporary_files:
            raise RuntimeError("Blender temporary autosaves could not be disabled")
        if hasattr(filepaths, "use_auto_save"):
            filepaths.use_auto_save = False
            if filepaths.use_auto_save:
                raise RuntimeError("Blender autosave could not be disabled")
        filepaths.save_version = 0
        # Blender 5.2 can write a scene preview to the per-user thumbnail cache
        # during save. Disable preview generation so the child has no user-profile
        # write path; the retained .blend remains fully editable without a preview.
        filepaths.file_preview_type = "NONE"
        if filepaths.file_preview_type != "NONE":
            raise RuntimeError("Blender scene preview generation could not be disabled")
        filepaths.use_file_compression = False
        if filepaths.use_file_compression:
            raise RuntimeError("Blender .blend compression could not be disabled")
        if plan["engine"] == "workbench" and plan["mode"] != "preview":
            raise RuntimeError("Workbench is available only for quick framing previews")
        engine_ids = {
            "eevee": ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"),
            "cycles": ("CYCLES",),
            "workbench": ("BLENDER_WORKBENCH",),
        }
        selected = None
        engine_rejections = []
        for candidate in engine_ids[plan["engine"]]:
            try:
                scene.render.engine = candidate
                if scene.render.engine == candidate:
                    selected = candidate
                    break
                engine_rejections.append(
                    f"{candidate}: assignment read back as {scene.render.engine!r}"
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                engine_rejections.append(f"{candidate}: {type(exc).__name__}: {exc}")
        if selected is None:
            raise RuntimeError(
                f"unsupported render engine {plan['engine']!r}; tried {engine_rejections}"
            )
        if plan["engine"] == "cycles":
            metadata["actual_device"] = _select_cycles_device(bpy, scene, plan["gpu_device"])
        else:
            import gpu

            # Background mode does not initialize Blender's drawing GPU context
            # automatically. Initialize it explicitly so renderer_get verifies
            # the real device instead of failing before device validation.
            gpu.init()
            renderer = gpu.platform.renderer_get()
            metadata["actual_device"] = renderer
            if (
                "nvidia" not in renderer.lower()
                and "geforce" not in renderer.lower()
                and "rtx" not in renderer.lower()
            ):
                raise RuntimeError("Eevee renderer is not the requested NVIDIA GPU: " + renderer)
            requested = (
                plan["gpu_device"].lower().replace("nvidia", "").replace("geforce", "").strip()
            )
            actual = renderer.lower().replace("nvidia", "").replace("geforce", "").strip()
            if requested not in actual and actual not in requested:
                raise RuntimeError(
                    f"Eevee renderer mismatch: requested {plan['gpu_device']!r}, actual {renderer!r}"
                )
        metadata["applied_settings"]["engine"] = selected

        if not isinstance(scene_blend, dict):
            _populate_shot(bpy, Matrix, Euler, Vector, scene, plan, metadata)
        else:
            camera_position = camera_settings.get("camera_position")
            if camera_position is None:
                camera_position = plan["scene"].get("camera_location")
            _apply_camera_dof(
                scene.camera.data, camera_settings,
                math.dist(camera_position, plan["scene"]["camera_target"]), metadata,
            )
            _configure_scene_view(
                bpy, scene, plan["scene"], camera_settings, plan["mode"], metadata,
            )
        monochrome_master = plan["mode"] == "master" and camera_settings["monochrome_night"]
        scene.render.engine = selected
        scene.render.resolution_x, scene.render.resolution_y = plan["width"], plan["height"]
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = plan["pixel_aspect"]
        scene.render.fps = plan["fps_integer"]
        scene.render.fps_base = plan["fps_base"]
        scene.frame_start, scene.frame_end = plan["frame_start"], plan["frame_end"]
        render_settings = plan.get("render_settings", {})
        if plan["engine"] == "eevee":
            scene.eevee.taa_render_samples = plan["samples"]
            if scene.eevee.taa_render_samples != plan["samples"]:
                _emit_warning(
                    metadata, "blender_property_clamped", "Blender adjusted EEVEE render samples",
                    property="eevee.taa_render_samples", requested=int(plan["samples"]),
                    actual=int(scene.eevee.taa_render_samples),
                )
            metadata["applied_settings"]["samples"] = int(scene.eevee.taa_render_samples)
            if plan["mode"] == "still":
                scene.eevee.use_raytracing = bool(render_settings["eevee_raytracing"])
                options = scene.eevee.ray_tracing_options
                if options is None:
                    raise RuntimeError("EEVEE ray-tracing options are unavailable in this Blender build")
                options.use_denoise = bool(render_settings["eevee_denoise"])
                scene.eevee.use_taa_reprojection = bool(render_settings["eevee_denoise"])
                if scene.eevee.use_raytracing != bool(render_settings["eevee_raytracing"]):
                    _emit_warning(
                        metadata, "blender_property_clamped", "Blender adjusted EEVEE ray tracing",
                        property="eevee.use_raytracing",
                        requested=bool(render_settings["eevee_raytracing"]),
                        actual=bool(scene.eevee.use_raytracing),
                    )
                if options.use_denoise != bool(render_settings["eevee_denoise"]):
                    _emit_warning(
                        metadata, "blender_property_clamped", "Blender adjusted EEVEE denoising",
                        property="eevee.ray_tracing_options.use_denoise",
                        requested=bool(render_settings["eevee_denoise"]),
                        actual=bool(options.use_denoise),
                    )
                if scene.eevee.use_taa_reprojection != bool(render_settings["eevee_denoise"]):
                    _emit_warning(
                        metadata, "blender_property_clamped", "Blender adjusted EEVEE temporal denoising",
                        property="eevee.use_taa_reprojection",
                        requested=bool(render_settings["eevee_denoise"]),
                        actual=bool(scene.eevee.use_taa_reprojection),
                    )
        elif plan["engine"] == "cycles":
            cycles_seed = int(plan["seed"])
            if not 0 <= cycles_seed <= 2147483647:
                raise RuntimeError("Cycles seed is outside Blender's signed 32-bit accepted range")
            scene.cycles.samples = plan["samples"]
            scene.cycles.seed = cycles_seed
            if scene.cycles.samples != plan["samples"]:
                _emit_warning(
                    metadata, "blender_property_clamped", "Blender adjusted Cycles samples",
                    property="cycles.samples", requested=int(plan["samples"]),
                    actual=int(scene.cycles.samples),
                )
            if scene.cycles.seed != cycles_seed:
                _emit_warning(
                    metadata, "blender_property_clamped", "Blender adjusted the deterministic Cycles seed",
                    property="cycles.seed", requested=cycles_seed, actual=int(scene.cycles.seed),
                )
            metadata["applied_settings"]["samples"] = int(scene.cycles.samples)
            metadata["applied_settings"]["seed"] = int(scene.cycles.seed)
            if plan["mode"] == "still":
                scene.cycles.use_adaptive_sampling = bool(render_settings["adaptive_sampling"])
                scene.cycles.adaptive_threshold = float(render_settings["adaptive_threshold"])
                scene.cycles.max_bounces = int(render_settings["max_bounces"])
                scene.cycles.use_denoising = bool(render_settings["denoise"])
                denoiser = _select_cycles_denoiser(scene, str(render_settings["denoiser"]))
                scene.cycles.denoising_use_gpu = True
                metadata["applied_settings"].update({
                    "adaptive_sampling": scene.cycles.use_adaptive_sampling,
                    "adaptive_threshold": scene.cycles.adaptive_threshold,
                    "max_bounces": scene.cycles.max_bounces,
                    "denoise": scene.cycles.use_denoising,
                    "denoiser": denoiser,
                    "denoising_use_gpu": scene.cycles.denoising_use_gpu,
                })
                cycles_still_properties = (
                    ("cycles.use_adaptive_sampling", bool(render_settings["adaptive_sampling"]),
                     bool(scene.cycles.use_adaptive_sampling)),
                    ("cycles.adaptive_threshold", float(render_settings["adaptive_threshold"]),
                     float(scene.cycles.adaptive_threshold)),
                    ("cycles.max_bounces", int(render_settings["max_bounces"]),
                     int(scene.cycles.max_bounces)),
                    ("cycles.use_denoising", bool(render_settings["denoise"]),
                     bool(scene.cycles.use_denoising)),
                )
                for property_name, requested_value, actual_value in cycles_still_properties:
                    if actual_value != requested_value:
                        _emit_warning(
                            metadata, "blender_property_clamped",
                            f"Blender adjusted {property_name}", property=property_name,
                            requested=requested_value, actual=actual_value,
                        )
        if plan["engine"] == "eevee" and plan["mode"] == "still":
            metadata["applied_settings"].update({
                "eevee_raytracing": scene.eevee.use_raytracing,
                "eevee_denoise": scene.eevee.ray_tracing_options.use_denoise,
                "eevee_samples": scene.eevee.taa_render_samples,
            })
        dimension_actual = (int(scene.render.resolution_x), int(scene.render.resolution_y))
        dimension_requested = (int(plan["width"]), int(plan["height"]))
        if dimension_actual != dimension_requested:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted render dimensions",
                property="render.resolution_x_y", requested=list(dimension_requested),
                actual=list(dimension_actual),
            )
        if scene.render.resolution_percentage != 100:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted render resolution percentage",
                property="render.resolution_percentage", requested=100,
                actual=int(scene.render.resolution_percentage),
            )
        if scene.render.fps != plan["fps_integer"]:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted the integer frame rate",
                property="render.fps", requested=int(plan["fps_integer"]),
                actual=int(scene.render.fps),
            )
        pixel_aspect_actual = [float(scene.render.pixel_aspect_x), float(scene.render.pixel_aspect_y)]
        if pixel_aspect_actual != [float(value) for value in plan["pixel_aspect"]]:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted pixel aspect",
                property="render.pixel_aspect_x_y",
                requested=[float(value) for value in plan["pixel_aspect"]],
                actual=pixel_aspect_actual,
            )
        if not math.isclose(scene.render.fps_base, plan["fps_base"], rel_tol=1e-9, abs_tol=1e-9):
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted the frame-rate base",
                property="render.fps_base", requested=float(plan["fps_base"]),
                actual=float(scene.render.fps_base),
            )
        metadata["applied_settings"].update({
            "width": int(scene.render.resolution_x),
            "height": int(scene.render.resolution_y),
            "pixel_aspect": pixel_aspect_actual,
            "fps_integer": int(scene.render.fps),
            "fps_base": float(scene.render.fps_base),
            "fps": float(scene.render.fps) / float(scene.render.fps_base),
        })
        metadata["applied_settings"].update(
            {
                "seed": int(plan["seed"]),
                "color_mode": "RGB",
                "file_format": "PNG" if plan["mode"] in {"preview", "still"} else "OPEN_EXR",
                "color_depth": "8" if plan["mode"] == "preview" else "16",
                "exr_codec": "ZIP" if plan["mode"] == "master" else None,
                "depth_of_field": (
                    float(scene.camera.data.dof.aperture_fstop)
                    if scene.camera.data.dof.use_dof else None
                ),
                "focus_distance_m": float(scene.camera.data.dof.focus_distance),
                "barrel_distortion": camera_settings["barrel_distortion"],
                "exposure_ev": camera_settings["exposure_ev"],
                "monochrome_night": camera_settings["monochrome_night"],
                "monochrome_conversion": "compositor_rgb_to_bw" if monochrome_master else None,
            }
        )
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.file_format = "PNG" if plan["mode"] in {"preview", "still"} else "OPEN_EXR"
        if plan["engine"] == "workbench":
            scene.render.image_settings.color_depth = "8"
            shading = scene.display.shading
            shading.light = "STUDIO"
            shading.color_type = "SINGLE"
            shading.single_color = (0.55, 0.55, 0.55)
            shading.show_shadows = True
            shading.show_object_outline = True
            scene.display.render_aa = "FXAA"
            if (
                shading.light != "STUDIO"
                or shading.color_type != "SINGLE"
                or any(
                    not math.isclose(float(actual), 0.55, rel_tol=1e-6, abs_tol=1e-6)
                    for actual in shading.single_color
                )
                or not shading.show_shadows
                or not shading.show_object_outline
                or scene.display.render_aa != "FXAA"
            ):
                raise RuntimeError("Workbench preview shading preset could not be applied")
            metadata["applied_settings"].update(
                {
                    "preview_preset": "workbench_flat_grey_framing",
                    "preview_shading": "STUDIO",
                    "preview_color_mode": "SINGLE",
                    "preview_single_color": [0.55, 0.55, 0.55],
                    "preview_shadows": True,
                    "preview_object_outlines": True,
                    "preview_antialiasing": "FXAA",
                    "preview_samples_semantics": "one Workbench draw pass; not ray samples",
                    "preview_look_limitations": [
                        "physical lighting",
                        "exposure appearance",
                        "DOF blur",
                    ],
                }
            )
        elif plan["mode"] == "preview":
            scene.render.image_settings.color_depth = "8"
        elif plan["mode"] == "still":
            scene.render.image_settings.color_depth = "16"
            _apply_still_color_management(scene, render_settings, metadata)
        else:
            scene.render.image_settings.color_depth = "16"
            scene.render.image_settings.exr_codec = "ZIP"
        render_frame_start = plan.get("render_frame_start")
        frame_count = plan.get("frame_count")
        frame_end = plan.get("frame_end")
        expected_extension = "png" if plan["mode"] in {"preview", "still"} else "exr"
        if (
            type(render_frame_start) is not int or render_frame_start < 1
            or type(frame_count) is not int or frame_count < 1
            or type(frame_end) is not int or frame_end < 1
            or frame_count > frame_end - render_frame_start + 1
            or output.get("frame_extension") != expected_extension
        ):
            raise RuntimeError("render plan has invalid frame start, count, or output extension")
        scene.render.use_file_extension = True
        first_frame_path = _render_frame_output_path(output, attempt_dir, 1)
        scene.render.filepath = first_frame_path
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        scene.render.use_stamp = False
        scene.render.use_compositing = True
        scene.render.use_sequencer = False
        scene.render.use_file_extension = True
        # Use explicit paths rather than Blender's implicit frame naming.
        bpy.context.preferences.filepaths.save_version = 0
        scene.camera.data.lens = camera_settings["field_of_view_mm"]
        scene.frame_set(render_frame_start)
        metadata["geometry_fingerprint"] = _fingerprint(scene)
        scene.render.filepath = first_frame_path
        bpy.ops.wm.save_as_mainfile(filepath=output["blend"], compress=False)
        for offset in range(frame_count):
            scene.frame_set(render_frame_start + offset)
            scene.render.filepath = _render_frame_output_path(output, attempt_dir, offset + 1)
            bpy.ops.render.render(write_still=True)
            print("SHOTWRIGHT_PROGRESS %.8f" % ((offset + 1) / frame_count), flush=True)
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = repr(exc)
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        _write_json(output["metadata"], metadata)
        print("SHOTWRIGHT_METADATA " + json.dumps(metadata, sort_keys=True), flush=True)


def _write_json(path: str, value: object) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)


def _run_turntable(plan, bpy, Euler, Matrix, Vector) -> None:
    """Render the four fixed-camera views for one prop run."""
    outputs = plan.get("outputs")
    runtime = plan.get("runtime")
    if not isinstance(outputs, dict) or not isinstance(runtime, dict):
        raise RuntimeError("turntable plan is missing outputs or runtime")
    mesh_path = plan.get("mesh_path")
    mesh_sha256 = plan.get("mesh_sha256")
    if (
        not isinstance(mesh_path, str) or not os.path.isabs(mesh_path)
        or not isinstance(mesh_sha256, str) or len(mesh_sha256) != 64
    ):
        raise RuntimeError("turntable plan has an invalid mesh identity")
    for key in ("views", "metadata"):
        if key not in outputs:
            raise RuntimeError(f"turntable plan is missing outputs.{key}")
    views = outputs["views"]
    if not isinstance(views, list) or len(views) != 4:
        raise RuntimeError("turntable plan must enumerate four view paths")
    if not all(isinstance(path, str) and os.path.isabs(path) for path in views):
        raise RuntimeError("turntable view paths must be absolute")
    metadata_path = outputs["metadata"]
    if not isinstance(metadata_path, str) or not os.path.isabs(metadata_path):
        raise RuntimeError("turntable metadata path must be absolute")
    engine = plan.get("engine")
    if engine != "eevee":
        raise RuntimeError(f"unsupported turntable engine {engine!r}")
    gpu_device = plan.get("gpu_device")
    if not isinstance(gpu_device, str) or not gpu_device.strip():
        raise RuntimeError("turntable GPU device is missing")
    yaw_order = plan.get("yaw_order")
    if yaw_order != [0, 90, 180, 270]:
        raise RuntimeError("turntable yaw order must be [0, 90, 180, 270]")
    camera_settings = plan.get("camera")
    if (
        not isinstance(camera_settings, dict)
        or camera_settings.get("projection") != "orthographic"
        or camera_settings.get("position_axis") != "-Y"
        or camera_settings.get("look_direction") != "+Y"
    ):
        raise RuntimeError("turntable requires its fixed -Y orthographic camera convention")
    camera_offset = camera_settings.get("position_offset_m")
    ortho_scale = camera_settings.get("ortho_scale_m")
    if (
        not isinstance(camera_offset, list) or len(camera_offset) != 3
        or any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in camera_offset)
        or isinstance(ortho_scale, bool) or not isinstance(ortho_scale, (int, float))
        or not math.isfinite(ortho_scale) or ortho_scale <= 0
    ):
        raise RuntimeError("turntable camera offset or orthographic scale is invalid")

    metadata = {
        "schema_version": 1,
        "status": "running",
        "engine": None,
        "actual_device": "initializing",
        "tool_version": bpy.app.version_string,
        "build_hash": getattr(bpy.app, "build_hash", b"").decode("utf-8", "replace")
        if isinstance(getattr(bpy.app, "build_hash", b""), bytes)
        else str(getattr(bpy.app, "build_hash", "")),
        "elapsed_seconds": None,
        "mesh_run_id": plan.get("mesh_run_id"),
        "turntable_run_id": plan.get("turntable_run_id"),
        "warnings": [],
        "warning_details": [],
    }
    started = time.monotonic()
    _write_json(metadata_path, metadata)
    try:
        with open(mesh_path, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != mesh_sha256:
                raise RuntimeError("mesh.glb SHA-256 changed after turntable admission")
            stream.seek(0)
            header = stream.read(12)
        if len(header) < 12 or header[:4] != b"glTF" or int.from_bytes(header[4:8], "little") != 2:
            raise RuntimeError("turntable input is not a GLB 2.0 file")
        if not hasattr(bpy.ops.import_scene, "gltf"):
            raise RuntimeError("Blender's bundled glTF importer is unavailable")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        filepaths = bpy.context.preferences.filepaths
        filepaths.use_auto_save_temporary_files = False
        if hasattr(filepaths, "use_auto_save"):
            filepaths.use_auto_save = False
        filepaths.save_version = 0
        filepaths.file_preview_type = "NONE"
        if hasattr(filepaths, "use_file_compression"):
            filepaths.use_file_compression = False

        scene.render.engine = "BLENDER_EEVEE"
        if scene.render.engine != "BLENDER_EEVEE":
            raise RuntimeError("Blender did not retain the configured EEVEE engine")
        import gpu

        gpu.init()
        renderer = gpu.platform.renderer_get()
        metadata["actual_device"] = renderer
        if (
            "nvidia" not in renderer.lower()
            and "geforce" not in renderer.lower()
            and "rtx" not in renderer.lower()
        ):
            raise RuntimeError("Eevee renderer is not the requested NVIDIA GPU: " + renderer)
        requested = gpu_device.lower().replace("nvidia", "").replace("geforce", "").strip()
        actual = renderer.lower().replace("nvidia", "").replace("geforce", "").strip()
        if requested not in actual and actual not in requested:
            raise RuntimeError(
                f"Eevee renderer mismatch: requested {gpu_device!r}, actual {renderer!r}"
            )
        metadata["engine"] = scene.render.engine

        before_import = set(scene.objects)
        result = bpy.ops.import_scene.gltf(filepath=mesh_path)
        if "FINISHED" not in result:
            raise RuntimeError("glTF importer did not finish for the turntable mesh")
        imported = [obj for obj in scene.objects if obj not in before_import]
        meshes = [obj for obj in imported if obj.type == "MESH"]
        if not meshes:
            raise RuntimeError("turntable mesh.glb imported no mesh geometry")
        corners = [
            obj.matrix_world @ Vector(corner)
            for obj in meshes
            for corner in obj.bound_box
        ]
        if not corners:
            raise RuntimeError("turntable mesh has no finite bounds")
        minimum = Vector(tuple(min(point[axis] for point in corners) for axis in range(3)))
        maximum = Vector(tuple(max(point[axis] for point in corners) for axis in range(3)))
        extents = tuple(float(maximum[axis] - minimum[axis]) for axis in range(3))
        longest = max(extents)
        if not math.isfinite(longest) or longest <= 1e-9:
            raise RuntimeError("turntable mesh has degenerate bounds")

        root = bpy.data.objects.new("Prop turntable root", None)
        scene.collection.objects.link(root)
        root.matrix_world = Matrix.Identity(4)
        original_worlds = {obj: obj.matrix_world.copy() for obj in imported}
        for obj in imported:
            obj.parent = root
            obj.matrix_world = original_worlds[obj]
        center_x = (minimum.x + maximum.x) * 0.5
        center_y = (minimum.y + maximum.y) * 0.5
        scale = 1.0 / longest
        normalization = (
            Matrix.Translation((-center_x * scale, -center_y * scale, -minimum.z * scale))
            @ Matrix.Scale(scale, 4)
        )
        for obj in imported:
            obj.matrix_world = normalization @ original_worlds[obj]
        # The turntable judges shape, facing and baked colour, not gloss: without the
        # dielectric specular the area lights glint off varnished tops and wash them grey.
        # Metals keep their base-colour reflection and transmissive glass keeps its specular.
        for obj in meshes:
            for slot in obj.material_slots:
                tree = slot.material.node_tree if slot.material else None
                for node in (tree.nodes if tree else ()):
                    if node.bl_idname == "ShaderNodeBsdfPrincipled":
                        level = node.inputs.get("Specular IOR Level")
                        transmission = node.inputs.get("Transmission Weight")
                        if transmission is not None and (
                            transmission.is_linked or transmission.default_value > 0
                        ):
                            continue  # glass would vanish at IOR 1
                        if level is not None and not level.is_linked:
                            level.default_value = 0.0
        root["prop_mesh_run_id"] = str(plan["mesh_run_id"])
        root["prop_mesh_sha256"] = mesh_sha256
        bpy.context.view_layer.update()

        world = bpy.data.worlds.new("Prop turntable neutral world")
        world.use_nodes = True
        background = world.node_tree.nodes.get("Background")
        if background is None:
            raise RuntimeError("turntable neutral world has no Background node")
        background.inputs["Color"].default_value = (0.62, 0.62, 0.62, 1.0)
        background.inputs["Strength"].default_value = 0.8
        scene.world = world

        target = Vector((0.0, 0.0, extents[2] * scale * 0.5))
        camera_data = bpy.data.cameras.new("Prop turntable camera")
        camera = bpy.data.objects.new("Prop turntable camera", camera_data)
        scene.collection.objects.link(camera)
        camera.location = tuple(
            target[axis] + float(camera_offset[axis]) for axis in range(3)
        )
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera_data.type = "ORTHO"
        camera_data.ortho_scale = float(ortho_scale)
        scene.camera = camera

        def area_light(name, location, energy, size):
            light_data = bpy.data.lights.new(name=name, type="AREA")
            light_data.energy = energy
            light_data.shape = "DISK"
            light_data.size = size
            light = bpy.data.objects.new(name, light_data)
            scene.collection.objects.link(light)
            light.location = location
            light.rotation_euler = (
                (target - light.location).to_track_quat("-Z", "Y").to_euler()
            )

        # Energies are about 0.38x the original rig: with the camera looking down, the old
        # values clipped every up-facing surface to white.
        area_light("Prop key", (-2.0, -2.5, 2.5), 114.0, 3.0)
        area_light("Prop fill", (2.0, -1.0, 1.8), 84.0, 3.0)
        area_light("Prop rim", (0.0, 2.0, 2.2), 68.0, 2.5)

        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.render.resolution_x = 512
        scene.render.resolution_y = 512
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = 1.0
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.film_transparent = False
        scene.render.use_file_extension = False
        scene.render.use_overwrite = False
        scene.render.use_stamp = False
        if (scene.render.resolution_x, scene.render.resolution_y) != (512, 512):
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted turntable dimensions",
                property="render.resolution_x_y", requested=[512, 512],
                actual=[int(scene.render.resolution_x), int(scene.render.resolution_y)],
            )
        if scene.render.resolution_percentage != 100:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted turntable resolution percentage",
                property="render.resolution_percentage", requested=100,
                actual=int(scene.render.resolution_percentage),
            )
        if scene.render.image_settings.file_format != "PNG":
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted turntable output format",
                property="render.image_settings.file_format", requested="PNG",
                actual=scene.render.image_settings.file_format,
            )
        scene.eevee.taa_render_samples = 32
        if scene.eevee.taa_render_samples != 32:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted turntable EEVEE samples",
                property="eevee.taa_render_samples", requested=32,
                actual=int(scene.eevee.taa_render_samples),
            )

        for yaw, view_path in zip(yaw_order, views, strict=True):
            if os.path.exists(view_path):
                raise RuntimeError(f"turntable output already exists: {view_path}")
            root.rotation_euler = Euler((0.0, 0.0, math.radians(yaw)), "XYZ")
            bpy.context.view_layer.update()
            scene.render.filepath = view_path
            bpy.ops.render.render(write_still=True)
            if not os.path.isfile(view_path):
                raise RuntimeError(f"Blender did not write yaw {yaw} turntable view")
        metadata["status"] = "completed"
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = repr(exc)
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        _write_json(metadata_path, metadata)


def _temperature_color(base: tuple[float, float, float], kelvin: int) -> tuple[float, float, float]:
    # Planckian approximation scaled against the measured fixture color, normalized to [0,1].
    temp = max(1000, min(40000, kelvin)) / 100.0
    if temp <= 66:
        red = 255.0
        green = 99.4708025861 * math.log(temp) - 161.1195681661
        blue = 0.0 if temp <= 19 else 138.5177312231 * math.log(temp - 10) - 305.0447927307
    else:
        red = 329.698727446 * (temp - 60) ** -0.1332047592
        green = 288.1221695283 * (temp - 60) ** -0.0755148492
        blue = 255.0
    kelvin_color = tuple(max(0.0, min(1.0, c / 255)) for c in (red, green, blue))
    return tuple(max(0.0, min(1.0, b * k)) for b, k in zip(base, kelvin_color))


def _linearize_action(obj: object) -> None:
    for curve in _action_fcurves(obj):
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"


def _constantize_action_path(obj: object, data_path: str) -> None:
    for curve in _action_fcurves(obj):
        if getattr(curve, "data_path", None) == data_path:
            for point in curve.keyframe_points:
                point.interpolation = "CONSTANT"


def _action_fcurves(obj: object) -> list[object]:
    action = getattr(getattr(obj, "animation_data", None), "action", None)
    if action is None:
        return []
    return _action_fcurves_for_action(action)


def _action_fcurves_for_action(action: object) -> list[object]:
    curves = list(getattr(action, "fcurves", ()))
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for slot in getattr(action, "slots", ()):
                try:
                    bag = strip.channelbag(slot)
                except (TypeError, RuntimeError):
                    continue
                if bag:
                    curves.extend(getattr(bag, "fcurves", ()))
    return curves


def _retime_scene_animation(bpy, scene, *, target_fps: float, metadata: dict) -> dict:
    """Scale saved action/NLA frame coordinates so motion remains at the same seconds."""
    source_fps = float(scene.render.fps) / float(scene.render.fps_base)
    if not math.isfinite(source_fps) or source_fps <= 0 or not math.isfinite(target_fps) or target_fps <= 0:
        raise RuntimeError("saved scene or requested render frame rate is invalid")
    ratio = target_fps / source_fps
    result = {
        "performed": not math.isclose(ratio, 1.0, rel_tol=1e-12, abs_tol=1e-12),
        "source_fps": source_fps,
        "target_fps": target_fps,
        "frame_scale": ratio,
        "retimed_actions": 0,
        "retimed_fcurves": 0,
        "retimed_keyframe_points": 0,
        "sampled_fcurves_detected": 0,
        "sampled_curve_points_detected": 0,
        "retimed_nla_strips": 0,
        "retimed_timeline_markers": 0,
        "fcurves_with_time_modifiers": 0,
        "driver_fcurves_detected": 0,
        "driver_fcurves_with_modifiers": 0,
        "unsupported_strip_properties": [],
        "animation_owner_counts": {},
        "node_trees_scanned": 0,
        "node_groups_scanned": 0,
        "node_groups_with_simulation_nodes": 0,
        "unhandled_animation_holders": [],
    }
    if not result["performed"]:
        return result

    def frame_time(value: float) -> float:
        return 1.0 + (float(value) - 1.0) * ratio

    def pointer(value: object) -> int:
        return int(value.as_pointer()) if hasattr(value, "as_pointer") else id(value)

    owners = {}
    node_trees = {}
    node_group_ids = set()

    def add_owner(owner, category):
        if owner is None:
            return
        owners.setdefault(pointer(owner), (owner, category))

    def add_node_tree(tree):
        if tree is None:
            return
        tree_id = pointer(tree)
        if tree_id in node_trees:
            return
        node_trees[tree_id] = tree
        add_owner(tree, "node_tree")
        for node in getattr(tree, "nodes", ()):
            child_tree = getattr(node, "node_tree", None)
            if child_tree is not None:
                add_node_tree(child_tree)

    add_owner(scene, "scene")
    for obj in scene.objects:
        add_owner(obj, "object")
        data = getattr(obj, "data", None)
        if data is not None:
            add_owner(data, "object_data")
            add_node_tree(getattr(data, "node_tree", None))
            shape_keys = getattr(data, "shape_keys", None)
            if shape_keys is not None:
                add_owner(shape_keys, "shape_keys")
        for slot in getattr(obj, "material_slots", ()):
            material = getattr(slot, "material", None)
            if material is not None:
                add_owner(material, "material")
                add_node_tree(getattr(material, "node_tree", None))
        for modifier in getattr(obj, "modifiers", ()):
            add_node_tree(getattr(modifier, "node_group", None))
    world = getattr(scene, "world", None)
    if world is not None:
        add_owner(world, "world")
        add_node_tree(getattr(world, "node_tree", None))
    for attribute in ("compositing_node_group", "node_tree"):
        add_node_tree(getattr(scene, attribute, None))
    for tree in getattr(bpy.data, "node_groups", ()):
        node_group_ids.add(pointer(tree))
        add_node_tree(tree)

    # Retiming is limited to the active scene and the materials/world/node groups
    # reachable from it. Count animation-bearing datablocks elsewhere in bpy.data
    # so unsupported holders are reported instead of silently appearing retimed.
    unhandled = {}
    data_rna = getattr(getattr(bpy, "data", None), "bl_rna", None)
    for prop in getattr(data_rna, "properties", ()):
        if getattr(prop, "type", None) != "COLLECTION":
            continue
        collection_name = getattr(prop, "identifier", "")
        try:
            collection = getattr(bpy.data, collection_name)
            for datablock in collection:
                animation = getattr(datablock, "animation_data", None)
                if animation is None:
                    continue
                datablock_id = pointer(datablock)
                if datablock_id not in owners:
                    drivers = list(getattr(animation, "drivers", ()))
                    tracks = list(getattr(animation, "nla_tracks", ()))
                    action = getattr(animation, "action", None)
                    if action is None and not drivers and not tracks:
                        continue
                    unhandled.setdefault(datablock_id, {
                        "type": getattr(getattr(datablock, "bl_rna", None), "identifier", type(datablock).__name__),
                        "name": str(getattr(datablock, "name", collection_name)),
                        "has_action": action is not None,
                        "driver_fcurves": len(drivers),
                        "nla_tracks": len(tracks),
                    })
        except (AttributeError, TypeError, RuntimeError):
            continue

    actions = {}
    strips = {}
    driver_curve_ids = set()
    driver_curve_modifier_ids = set()
    for owner, category in owners.values():
        animation = getattr(owner, "animation_data", None)
        if animation is None:
            continue
        counts = result["animation_owner_counts"]
        counts[category] = counts.get(category, 0) + 1
        for curve in getattr(animation, "drivers", ()):
            driver_curve_ids.add(pointer(curve))
            if getattr(curve, "modifiers", ()):
                driver_curve_modifier_ids.add(pointer(curve))
        action = getattr(animation, "action", None)
        if action is not None:
            actions[pointer(action)] = action

        def visit_strips(collection):
            for strip in collection:
                strips[pointer(strip)] = strip
                strip_action = getattr(strip, "action", None)
                if strip_action is not None:
                    actions[pointer(strip_action)] = strip_action
                visit_strips(getattr(strip, "strips", ()))

        for track in getattr(animation, "nla_tracks", ()):
            visit_strips(getattr(track, "strips", ()))

    seen_curves = set()
    for action in actions.values():
        result["retimed_actions"] += 1
        for curve in _action_fcurves_for_action(action):
            curve_id = pointer(curve)
            if curve_id in seen_curves:
                continue
            seen_curves.add(curve_id)
            sampled_points = getattr(curve, "sampled_points", ())
            try:
                sampled_count = len(sampled_points)
            except (TypeError, RuntimeError):
                sampled_count = 0
            if sampled_count:
                result["sampled_fcurves_detected"] += 1
                result["sampled_curve_points_detected"] += sampled_count
            points = list(getattr(curve, "keyframe_points", ()))
            for point in points:
                coordinate = point.co.copy()
                left, right = point.handle_left.copy(), point.handle_right.copy()
                point.co = (frame_time(coordinate.x), coordinate.y)
                point.handle_left = (frame_time(left.x), left.y)
                point.handle_right = (frame_time(right.x), right.y)
            if points:
                result["retimed_fcurves"] += 1
                result["retimed_keyframe_points"] += len(points)
            if getattr(curve, "modifiers", ()):
                result["fcurves_with_time_modifiers"] += 1
            curve.update()

    for strip in strips.values():
        changed = False
        frame_values = {
            name: getattr(strip, name, None)
            for name in ("frame_start", "frame_end", "action_frame_start", "action_frame_end")
        }
        blend_values = {name: getattr(strip, name, None) for name in ("blend_in", "blend_out")}
        for name, value in frame_values.items():
            if value is None:
                continue
            try:
                setattr(strip, name, frame_time(float(value)))
                changed = True
            except (AttributeError, TypeError, ValueError, RuntimeError):
                result["unsupported_strip_properties"].append(name)
        for name, value in blend_values.items():
            if value is None:
                continue
            try:
                setattr(strip, name, float(value) * ratio)
                changed = True
            except (AttributeError, TypeError, ValueError, RuntimeError):
                result["unsupported_strip_properties"].append(name)
        if changed:
            result["retimed_nla_strips"] += 1

    for marker in getattr(scene, "timeline_markers", ()):
        marker.frame = round(frame_time(marker.frame))
        result["retimed_timeline_markers"] += 1
    result["driver_fcurves_detected"] = len(driver_curve_ids)
    result["driver_fcurves_with_modifiers"] = len(driver_curve_modifier_ids)
    result["node_trees_scanned"] = len(node_trees)
    result["node_groups_scanned"] = len(node_group_ids)
    result["node_groups_with_simulation_nodes"] = sum(
        any(
            getattr(node, "type", None) == "SIMULATION_INPUT"
            or getattr(node, "bl_idname", None) == "GeometryNodeSimulationInput"
            for node in getattr(tree, "nodes", ())
        )
        for tree in node_trees.values()
    )
    result["unhandled_animation_holders"] = sorted(
        unhandled.values(), key=lambda item: (item["type"], item["name"]),
    )

    if result["sampled_fcurves_detected"]:
        _emit_warning(
            metadata, "animation_retime_sampled_curve_limit",
            "Sampled F-curves were detected but not retimed; their event timing may change",
            source_fps=source_fps, target_fps=target_fps,
            sampled_fcurves_detected=result["sampled_fcurves_detected"],
            sampled_curve_points_detected=result["sampled_curve_points_detected"],
        )
    if result["fcurves_with_time_modifiers"]:
        _emit_warning(
            metadata, "animation_retime_modifier_limit",
            "Saved animation curves with time modifiers may not preserve exact event times",
            source_fps=source_fps, target_fps=target_fps,
            fcurves_with_time_modifiers=result["fcurves_with_time_modifiers"],
        )
    if result["unsupported_strip_properties"]:
        _emit_warning(
            metadata, "animation_retime_nla_limit",
            "Some NLA strip time bounds could not be retimed",
            source_fps=source_fps, target_fps=target_fps,
            unsupported_properties=result["unsupported_strip_properties"],
        )
    if result["driver_fcurves_detected"]:
        _emit_warning(
            metadata, "animation_retime_driver_limit",
            "Animation drivers and their expressions were not retimed and may depend on the new frame rate",
            source_fps=source_fps, target_fps=target_fps,
            driver_fcurves_detected=result["driver_fcurves_detected"],
            driver_fcurves_with_modifiers=result["driver_fcurves_with_modifiers"],
        )
    if result["unhandled_animation_holders"]:
        _emit_warning(
            metadata, "animation_retime_unhandled_data",
            "Animation holders outside the active scene were not retimed",
            source_fps=source_fps, target_fps=target_fps,
            unhandled_holder_count=len(result["unhandled_animation_holders"]),
            unhandled_holders=result["unhandled_animation_holders"],
        )
    if result["node_groups_with_simulation_nodes"]:
        _emit_warning(
            metadata, "animation_retime_simulation_limit",
            "Simulation node caches are not retimed when the render frame rate changes",
            source_fps=source_fps, target_fps=target_fps,
            node_groups_with_simulation_nodes=result["node_groups_with_simulation_nodes"],
        )
    return result


def _configure_material_surface(material: object, spec: dict[str, object]) -> None:
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    if shader is None:
        raise RuntimeError("material has no Principled BSDF node")
    coord = tree.nodes.new("ShaderNodeTexCoord")
    mapping = tree.nodes.new("ShaderNodeVectorMath")
    mapping.operation = "MULTIPLY"
    mapping.inputs[1].default_value = tuple(spec.get("texture_scale", (1, 1, 1)))
    tree.links.new(coord.outputs["Object"], mapping.inputs[0])
    surface = str(spec.get("surface", "plain"))
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.noise_dimensions = "3D"
    noise.inputs["Scale"].default_value = {"wood": 1.6, "wood_panel": 1.1, "fabric": 1.5, "rug": 1.8, "plaster": 1.0}.get(surface, 3.0)
    noise.inputs["Detail"].default_value = {"wood": 2.0, "wood_panel": 4.0, "fabric": 2.0, "rug": 3.0, "plaster": 2.0}.get(surface, 3.0)
    noise.inputs["Roughness"].default_value = 0.65
    tree.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    base = tuple(spec["color"])
    var = float(spec.get("variation", 0))
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = tuple(max(0, c * (1 - var)) for c in base[:3]) + (base[3],)
    ramp.color_ramp.elements[1].color = tuple(min(1, c * (1 + var)) for c in base[:3]) + (base[3],)
    tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    if surface == "wood_panel":
        # World-space coordinates keep board width in meters after object transforms.
        geometry = tree.nodes.new("ShaderNodeNewGeometry")
        pos = tree.nodes.new("ShaderNodeSeparateXYZ")
        normal = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(geometry.outputs["Position"], pos.inputs[0])
        tree.links.new(geometry.outputs["Normal"], normal.inputs[0])
        abs_nx = tree.nodes.new("ShaderNodeMath")
        abs_nx.operation = "ABSOLUTE"
        tree.links.new(normal.outputs["X"], abs_nx.inputs[0])
        choose_x = tree.nodes.new("ShaderNodeMath")
        choose_x.operation = "LESS_THAN"
        choose_x.inputs[1].default_value = 0.5
        tree.links.new(abs_nx.outputs[0], choose_x.inputs[0])
        x_part = tree.nodes.new("ShaderNodeMath")
        x_part.operation = "MULTIPLY"
        tree.links.new(pos.outputs["X"], x_part.inputs[0])
        tree.links.new(choose_x.outputs[0], x_part.inputs[1])
        y_factor = tree.nodes.new("ShaderNodeMath")
        y_factor.operation = "SUBTRACT"
        y_factor.inputs[0].default_value = 1.0
        tree.links.new(choose_x.outputs[0], y_factor.inputs[1])
        y_part = tree.nodes.new("ShaderNodeMath")
        y_part.operation = "MULTIPLY"
        tree.links.new(pos.outputs["Y"], y_part.inputs[0])
        tree.links.new(y_factor.outputs[0], y_part.inputs[1])
        axis_pos = tree.nodes.new("ShaderNodeMath")
        axis_pos.operation = "ADD"
        tree.links.new(x_part.outputs[0], axis_pos.inputs[0])
        tree.links.new(y_part.outputs[0], axis_pos.inputs[1])
        phase = tree.nodes.new("ShaderNodeMath")
        phase.operation = "PINGPONG"
        phase.inputs[1].default_value = float(spec.get("panel_width", 0.18)) / 2
        tree.links.new(axis_pos.outputs[0], phase.inputs[0])
        seam = tree.nodes.new("ShaderNodeMath")
        seam.operation = "LESS_THAN"
        seam.inputs[1].default_value = float(spec.get("seam_width", 0.003)) / 2
        tree.links.new(phase.outputs[0], seam.inputs[0])
        mix = tree.nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MIX"
        mix.inputs[2].default_value = tuple(max(0.0, c * 0.34) for c in base[:3]) + (base[3],)
        tree.links.new(seam.outputs[0], mix.inputs[0])
        tree.links.new(ramp.outputs["Color"], mix.inputs[1])
        tree.links.new(mix.outputs[0], shader.inputs["Base Color"])
    else:
        tree.links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    rough = tree.nodes.new("ShaderNodeMapRange")
    roughness_delta = {"wood": 0.08, "wood_panel": 0.06, "fabric": 0.04, "rug": 0.025, "plaster": 0.015}.get(surface, 0.06)
    rough.inputs["To Min"].default_value = max(0, float(spec["roughness"]) - roughness_delta)
    rough.inputs["To Max"].default_value = min(1, float(spec["roughness"]) + roughness_delta)
    tree.links.new(noise.outputs["Fac"], rough.inputs["Value"])
    tree.links.new(rough.outputs["Result"], shader.inputs["Roughness"])
    strength = float(spec.get("bump_strength", 0))
    if strength:
        bump = tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = strength
        bump.inputs["Distance"].default_value = 0.025
        tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])


def _add_surface_roughness(material: object) -> None:
    tree = material.node_tree
    shader = tree.nodes.get("Principled BSDF")
    if shader is None:
        raise RuntimeError("material has no Principled BSDF node")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])


def _configure_compositor(
    bpy: object, scene: object, distortion: float, exposure: float, *,
    monochrome: bool = False, metadata: dict | None = None,
) -> None:
    # Blender 5 uses a compositor node group whose output connects to a Group Output.
    tree = bpy.data.node_groups.new("Shotwright Lens Compositor", "CompositorNodeTree")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    render = tree.nodes.new("CompositorNodeRLayers")
    current = render.outputs["Image"]
    if distortion:
        lens = tree.nodes.new("CompositorNodeLensdist")
        distortion_socket = next(
            (item for item in lens.inputs if item.name in {"Distortion", "Distortion Radial"}), None
        )
        if distortion_socket is None:
            raise RuntimeError("Blender compositor has no supported radial distortion input")
        distortion_socket.default_value = distortion
        if not math.isclose(
            float(distortion_socket.default_value), float(distortion), rel_tol=1e-6, abs_tol=1e-6
        ):
            _emit_warning(
                metadata, "blender_property_clamped",
                "Blender adjusted compositor barrel distortion",
                property="compositor.barrel_distortion",
                requested=float(distortion), actual=float(distortion_socket.default_value),
            )
        tree.links.new(current, lens.inputs["Image"])
        current = lens.outputs["Image"]
    if exposure:
        exposure_node = tree.nodes.new("CompositorNodeExposure")
        exposure_node.inputs["Exposure"].default_value = exposure
        if not math.isclose(
            float(exposure_node.inputs["Exposure"].default_value),
            float(exposure),
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted compositor exposure",
                property="compositor.exposure_ev", requested=float(exposure),
                actual=float(exposure_node.inputs["Exposure"].default_value),
            )
        tree.links.new(current, exposure_node.inputs["Image"])
        current = exposure_node.outputs["Image"]
    if monochrome:
        monochrome_node = tree.nodes.new("CompositorNodeRGBToBW")
        tree.links.new(current, monochrome_node.inputs["Image"])
        current = monochrome_node.outputs["Val"]
    output = tree.nodes.new("NodeGroupOutput")
    output.is_active_output = True
    tree.links.new(current, output.inputs[0])
    if not hasattr(scene, "compositing_node_group"):
        raise RuntimeError("this Blender version exposes no compositor node group property")
    scene.compositing_node_group = tree
    if scene.compositing_node_group is not tree:
        raise RuntimeError("Blender did not retain the compositor node group")


def _select_cycles_device(bpy: object, scene: object, requested: str) -> str:
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    rejections = []
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            matches = [
                device for device in prefs.devices
                if device.type == backend and device.name == requested
            ]
            for device in prefs.devices:
                device.use = device in matches
            if len(matches) == 1:
                if scene.cycles.device != "GPU":
                    raise RuntimeError("Cycles did not retain GPU rendering")
                return f"{backend}: {matches[0].name}"
            rejections.append(f"{backend}: found {len(matches)} exact device matches")
        except (TypeError, ValueError, RuntimeError) as exc:
            rejections.append(f"{backend}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        f"requested GPU device {requested!r} unavailable through OptiX or CUDA: {rejections}; "
        "no CPU/iGPU fallback allowed"
    )


def _select_cycles_denoiser(scene: object, requested: str) -> str:
    choices = ("OPENIMAGEDENOISE", "OPTIX")
    if requested == "OPTIX":
        choices = ("OPTIX", "OPENIMAGEDENOISE")
    elif requested not in {"OPENIMAGEDENOISE", "AUTO"}:
        raise ValueError(f"unsupported Cycles denoiser preference {requested!r}")
    rejected = []
    for candidate in choices:
        try:
            scene.cycles.denoiser = candidate
            if scene.cycles.denoiser == candidate:
                return candidate
            rejected.append(f"{candidate}: read back {scene.cycles.denoiser!r}")
        except (TypeError, ValueError, RuntimeError) as exc:
            rejected.append(f"{candidate}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"no requested Cycles denoiser is available: {rejected}")


def _apply_still_color_management(scene: object, settings: dict, metadata: dict) -> None:
    view = scene.view_settings
    requested = settings.get("view_transform")
    if requested is None and (not isinstance(view.view_transform, str) or not view.view_transform):
        requested = "AgX"
        view.view_transform = requested
    if requested is not None:
        view.view_transform = requested
        if view.view_transform != requested:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted the view transform",
                property="view_transform", requested=requested, actual=view.view_transform,
            )
    requested = settings.get("look")
    if requested is not None:
        view.look = requested
        if view.look != requested:
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted the color look",
                property="look", requested=requested, actual=view.look,
            )
    requested = settings.get("exposure")
    if requested is not None:
        view.exposure = float(requested)
        if view.exposure != float(requested):
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted view exposure",
                property="exposure", requested=float(requested), actual=float(view.exposure),
            )
    requested = settings.get("gamma")
    if requested is not None:
        view.gamma = float(requested)
        if view.gamma != float(requested):
            _emit_warning(
                metadata, "blender_property_clamped", "Blender adjusted view gamma",
                property="gamma", requested=float(requested), actual=float(view.gamma),
            )
    metadata["applied_settings"].update({
        "view_transform": view.view_transform,
        "look": view.look,
        "exposure": view.exposure,
        "gamma": view.gamma,
    })


def _fingerprint(scene: object) -> str:
    rows = []
    for obj in sorted(scene.objects, key=lambda item: item.name):
        rows.append(
            (
                obj.name,
                obj.type,
                tuple(round(v, 7) for v in obj.location),
                tuple(round(v, 7) for v in obj.dimensions),
                tuple(round(v, 7) for v in obj.rotation_euler),
            )
        )
        get_custom_property = getattr(obj, "get", None)
        binding_identity = (
            get_custom_property("cctv_prop_binding")
            if callable(get_custom_property)
            else None
        )
        if isinstance(binding_identity, str):
            rows[-1] += (("prop_binding", binding_identity),)
        if obj.type == "MESH":
            rows[-1] += (
                len(obj.data.vertices),
                len(obj.data.edges),
                len(obj.data.polygons),
                hashlib.sha256(
                    b"".join(
                        bytes(str(tuple(round(c, 7) for c in vertex.co)), "ascii")
                        for vertex in obj.data.vertices
                    )
                ).hexdigest(),
                hashlib.sha256(
                    b"".join(
                        bytes(str(tuple(poly.vertices)), "ascii") for poly in obj.data.polygons
                    )
                ).hexdigest(),
            )
        elif obj.type == "CAMERA":
            rows[-1] += (
                round(obj.data.lens, 7),
                round(obj.data.clip_start, 7),
                round(obj.data.clip_end, 7),
                bool(obj.data.dof.use_dof),
                round(obj.data.dof.focus_distance, 7),
                round(obj.data.dof.aperture_fstop, 7),
            )
        modifiers = tuple(getattr(obj, "modifiers", ()))
        if modifiers:
            modifier_rows = []
            for modifier in modifiers:
                settings = {"type": modifier.type, "show_render": bool(modifier.show_render)}
                if modifier.type == "BEVEL":
                    settings.update({
                        "width": round(float(modifier.width), 7),
                        "segments": int(modifier.segments),
                        "profile": round(float(modifier.profile), 7),
                        "limit_method": modifier.limit_method,
                        "offset_type": modifier.offset_type,
                        "use_clamp_overlap": bool(modifier.use_clamp_overlap),
                    })
                elif modifier.type == "WEIGHTED_NORMAL":
                    settings.update({
                        "keep_sharp": bool(modifier.keep_sharp),
                        "weight": int(modifier.weight),
                        "thresh": round(float(modifier.thresh), 7),
                        "use_face_influence": bool(modifier.use_face_influence),
                    })
                modifier_rows.append(tuple(sorted(settings.items())))
            rows[-1] += (tuple(modifier_rows),)
        action = getattr(getattr(obj, "animation_data", None), "action", None)
        if action is not None:
            curves = list(getattr(action, "fcurves", ()))
            for layer in getattr(action, "layers", ()):
                for strip in getattr(layer, "strips", ()):
                    for slot in getattr(action, "slots", ()):
                        try:
                            bag = strip.channelbag(slot)
                        except (TypeError, RuntimeError):
                            continue
                        if bag:
                            curves.extend(getattr(bag, "fcurves", ()))
            keyframes = sorted(
                (
                    curve.data_path,
                    curve.array_index,
                    tuple(
                        (round(point.co.x, 7), round(point.co.y, 7), point.interpolation)
                        for point in curve.keyframe_points
                    ),
                )
                for curve in curves
            )
            rows[-1] += (tuple(keyframes),)
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def _import_gltf_asset(bpy, Matrix, Euler, Vector, scene, spec, metadata=None):
    """Import a glTF hierarchy and fit its world-space bounds to ObjectSpec.dimensions."""
    path = spec.get("asset_path")
    if not isinstance(path, str) or not os.path.isabs(path):
        raise RuntimeError(f"Asset {spec.get('asset_id')!r} has no absolute worker path")
    extension = os.path.splitext(path)[1].lower()
    try:
        with open(path, "rb") as stream:
            header = stream.read(12)
    except OSError as exc:
        raise RuntimeError(f"Asset {spec.get('asset_id')!r} could not be read: {exc}") from exc
    if extension == ".blend" or header.startswith(b"BLENDER"):
        raise RuntimeError(
            f"Asset {spec.get('asset_id')!r} is a Blender .blend file, which can execute "
            "Python on load; only .glb files can be imported as geometry"
        )
    if extension != ".glb":
        raise RuntimeError(
            f"Asset {spec.get('asset_id')!r} has unsupported geometry format {extension!r}; "
            "only .glb files can be imported as geometry"
        )
    if not hasattr(bpy.ops.import_scene, "gltf"):
        raise RuntimeError("Blender's bundled glTF importer is unavailable under this startup mode")

    existing = set(scene.objects)
    result = bpy.ops.import_scene.gltf(filepath=path)
    if "FINISHED" not in result:
        raise RuntimeError(f"glTF importer did not finish for Asset {spec.get('asset_id')!r}")
    imported = [obj for obj in scene.objects if obj not in existing]
    meshes = [obj for obj in imported if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"Asset {spec.get('asset_id')!r} imported no mesh geometry")

    front_yaw = spec.get("front_yaw_deg")
    if front_yaw is not None:
        if type(front_yaw) is not int or front_yaw not in {0, 90, 180, 270}:
            raise RuntimeError(
                f"Asset {spec.get('asset_id')!r} has unsupported front_yaw_deg {front_yaw!r}"
            )
    surface_detail = spec.get("surface_detail")
    weathering = spec.get("weathering")
    weathering_skipped_objects = set()
    weathering_skipped_materials = set()
    if surface_detail is not None or weathering is not None:
        weathering_skipped_objects, weathering_skipped_materials = _ensure_placement_materials(
            bpy,
            imported,
            spec.get("asset_id"),
            metadata=metadata,
            placement_name=spec.get("name"),
            weathering_tolerant=weathering is not None,
        )
    if surface_detail is not None:
        _apply_surface_detail(bpy, imported, surface_detail, spec.get("asset_id"))

    root = None
    oriented_worlds = None
    if front_yaw is not None:
        # Rotate the imported root before measuring bounds; the absent-frame path
        # below intentionally retains the historic import and fit sequence.
        root = bpy.data.objects.new(spec["name"], None)
        scene.collection.objects.link(root)
        root.matrix_world = Matrix.Identity(4)
        original_worlds = {obj: obj.matrix_world.copy() for obj in imported}
        for obj in imported:
            obj.parent = root
            obj.matrix_world = original_worlds[obj]
        root.rotation_euler = Euler((0.0, 0.0, math.radians(front_yaw)), "XYZ")
        bpy.context.view_layer.update()
        oriented_worlds = {obj: obj.matrix_world.copy() for obj in imported}

    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    minimum = Vector(tuple(min(point[axis] for point in corners) for axis in range(3)))
    maximum = Vector(tuple(max(point[axis] for point in corners) for axis in range(3)))
    try:
        factors = asset_fit_factors(minimum, maximum, spec["dimensions"], fit_mode=spec.get("fit_mode", "exact"))
    except ValueError as exc:
        raise RuntimeError(
            f"Asset {spec.get('asset_id')!r} cannot be fitted to declared dimensions: {exc}"
        ) from exc
    anchor = spec.get("anchor", "bbox_center")
    if anchor == "bbox_center":
        anchor_point = (minimum + maximum) * 0.5
    elif anchor == "base_center":
        anchor_point = Vector((
            (minimum.x + maximum.x) * 0.5,
            (minimum.y + maximum.y) * 0.5,
            minimum.z,
        ))
    elif anchor == "origin":
        anchor_point = Vector((0.0, 0.0, 0.0))
    else:
        raise RuntimeError(f"Asset {spec.get('asset_id')!r} has unsupported anchor {anchor!r}")

    if root is None:
        root = bpy.data.objects.new(spec["name"], None)
        scene.collection.objects.link(root)
        root.matrix_world = Matrix.Identity(4)
        original_worlds = {obj: obj.matrix_world.copy() for obj in imported}
    else:
        assert oriented_worlds is not None
        root.matrix_world = Matrix.Identity(4)
    center_transform = Matrix.Translation(-anchor_point)
    for obj in imported:
        obj.parent = root
        source_world = oriented_worlds[obj] if oriented_worlds is not None else original_worlds[obj]
        obj.matrix_world = center_transform @ source_world
    root["cctv_source_min"] = list(minimum)
    root["cctv_source_max"] = list(maximum)
    root["cctv_source_dimensions"] = [maximum[i]-minimum[i] for i in range(3)]
    root["cctv_anchor"] = anchor
    prop_binding = {}
    if front_yaw is not None:
        root["cctv_prop_front_yaw_deg"] = front_yaw
        prop_binding["front_yaw_deg"] = front_yaw
    if surface_detail is not None:
        prop_binding["surface_detail"] = {
            "normal_path": surface_detail["normal_path"],
            "normal_sha256": surface_detail["normal_sha256"],
            "roughness_path": surface_detail["roughness_path"],
            "roughness_sha256": surface_detail["roughness_sha256"],
            "strength": float(surface_detail["strength"]),
        }
    if weathering is not None:
        prop_binding["weathering"] = weathering
    if prop_binding:
        root["cctv_prop_binding"] = json.dumps(
            prop_binding, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    root.location = tuple(spec["location"])
    root.scale = factors
    root.rotation_euler = Euler(tuple(spec.get("rotation", (0, 0, 0))), "XYZ")
    bpy.context.view_layer.update()
    if weathering is not None:
        final_corners = [
            obj.matrix_world @ Vector(corner)
            for obj in meshes
            for corner in obj.bound_box
        ]
        world_z_bounds = (
            min(float(point[2]) for point in final_corners),
            max(float(point[2]) for point in final_corners),
        )
        _apply_weathering(
            bpy,
            imported,
            weathering,
            spec.get("asset_id"),
            metadata=metadata,
            placement_name=spec.get("name"),
            world_z_bounds=world_z_bounds,
            skipped_objects=weathering_skipped_objects,
            skipped_materials=weathering_skipped_materials,
        )
    return root, imported


def _ensure_placement_materials(
    bpy,
    imported,
    asset_id,
    *,
    metadata=None,
    placement_name=None,
    weathering_tolerant=False,
):
    """Give one imported placement private mesh/material datablocks to edit."""
    copied_materials = {}
    skipped_objects = set()
    skipped_materials = set()
    for obj in imported:
        if obj.type != "MESH":
            continue
        try:
            obj.data = obj.data.copy()
        except Exception as exc:
            if weathering_tolerant:
                skipped_objects.add(obj)
                material_names = [
                    getattr(slot.material, "name", "<empty slot>")
                    for slot in getattr(obj, "material_slots", ())
                ] or ["<no slot>"]
                for material_name in material_names:
                    _weathering_skipped(
                        metadata, placement_name, asset_id, material_name,
                        f"mesh data could not be copied for placement-local editing: {exc}",
                    )
                continue
            raise RuntimeError(
                f"Asset {asset_id!r} mesh data could not be copied for placement-local materials: {exc}"
            ) from exc
        if not obj.material_slots:
            if weathering_tolerant:
                continue
            default_material = bpy.data.materials.new(
                name=f"Shotwright placement material · {asset_id or obj.name}"
            )
            default_material.diffuse_color = (0.8, 0.8, 0.8, 1.0)
            default_material.use_nodes = True
            obj.data.materials.append(default_material)
        for slot in obj.material_slots:
            material = slot.material
            if material is None:
                if weathering_tolerant:
                    continue
                material = bpy.data.materials.new(
                    name=f"Shotwright placement material · {asset_id or obj.name}"
                )
                material.diffuse_color = (0.8, 0.8, 0.8, 1.0)
                material.use_nodes = True
                slot.material = material
                continue
            pointer = material.as_pointer()
            if pointer in skipped_materials:
                continue
            placement_material = copied_materials.get(pointer)
            if placement_material is None:
                try:
                    placement_material = material.copy()
                except Exception as exc:
                    if weathering_tolerant:
                        skipped_materials.add(pointer)
                        _weathering_skipped(
                            metadata, placement_name, asset_id, material.name,
                            f"material copy failed for placement-local editing: {exc}",
                        )
                        continue
                    raise RuntimeError(
                        f"Asset {asset_id!r} material {material.name!r} could not be copied "
                        f"for placement-local edits: {exc}"
                    ) from exc
                placement_material.name = f"{material.name} · placement"
                copied_materials[pointer] = placement_material
            slot.material = placement_material
    return skipped_objects, skipped_materials


def _weathering_input_source(links, socket):
    """Detach and return an input socket's former source and scalar/color value."""
    default_value = socket.default_value
    old_links = list(socket.links)
    source = old_links[0].from_socket if old_links else None
    for link in old_links:
        links.remove(link)
    return source, default_value


def _weathering_connect(links, source, target, default_value=None):
    if source is not None:
        links.new(source, target)
    elif default_value is not None:
        target.default_value = default_value


def _weathering_math(nodes, links, name, operation, *values, clamp=False):
    node = nodes.new("ShaderNodeMath")
    node.name = name
    node.label = name
    node.operation = operation
    node.use_clamp = clamp
    for index, value in enumerate(values):
        _weathering_connect(links, value if getattr(value, "is_output", False) else None,
                            node.inputs[index], None if getattr(value, "is_output", False) else value)
    return node.outputs[0]


def _weathering_mix_color(nodes, links, name, blend_type, previous, previous_value,
                          color, factor):
    node = nodes.new("ShaderNodeMixRGB")
    node.name = name
    node.label = name
    node.blend_type = blend_type
    node.inputs["Color2"].default_value = color
    _weathering_connect(links, previous, node.inputs["Color1"], previous_value)
    _weathering_connect(
        links,
        factor if getattr(factor, "is_output", False) else None,
        node.inputs["Fac"],
        None if getattr(factor, "is_output", False) else factor,
    )
    return node.outputs["Color"]


def _weathering_luminance_grey(nodes, links, name, color, color_default, scale):
    """A grey of the colour's luminance times `scale` (at most 1, so it never brightens)."""
    luminance = nodes.new("ShaderNodeRGBToBW")
    luminance.name = f"{name} luminance"
    luminance.label = luminance.name
    _weathering_connect(links, color, luminance.inputs["Color"], color_default)
    node = nodes.new("ShaderNodeMixRGB")
    node.name = name
    node.label = name
    node.blend_type = "MULTIPLY"
    node.inputs["Fac"].default_value = 1.0
    links.new(luminance.outputs["Val"], node.inputs["Color1"])
    node.inputs["Color2"].default_value = (scale, scale, scale, 1.0)
    return node.outputs["Color"]


def _weathering_noise(nodes, links, vector, name, scale, detail=2.0, roughness=0.7):
    node = nodes.new("ShaderNodeTexNoise")
    node.name = name
    node.label = name
    _weathering_connect(links, vector, node.inputs["Vector"])
    node.inputs["Scale"].default_value = scale
    if node.inputs.get("Detail") is not None:
        node.inputs["Detail"].default_value = detail
    if node.inputs.get("Roughness") is not None:
        node.inputs["Roughness"].default_value = roughness
    return node.outputs["Fac"]


def _weathering_ramp(nodes, links, name, source, black_at, white_at):
    node = nodes.new("ShaderNodeValToRGB")
    node.name = name
    node.label = name
    ramp = node.color_ramp
    ramp.elements[0].position = black_at
    ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.elements[1].position = white_at
    ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    _weathering_connect(links, source, node.inputs["Fac"])
    return node.outputs["Color"]


def _weathering_map_range(nodes, links, name, source, from_min, from_max, to_min, to_max):
    node = nodes.new("ShaderNodeMapRange")
    node.name = name
    node.label = name
    node.clamp = True
    node.inputs["From Min"].default_value = from_min
    node.inputs["From Max"].default_value = from_max
    node.inputs["To Min"].default_value = to_min
    node.inputs["To Max"].default_value = to_max
    _weathering_connect(links, source, node.inputs["Value"])
    return node.outputs["Result"]


def _validate_weathering(binding, asset_id):
    fields = {
        "dust", "grime", "wear", "rust", "stains", "tint", "saturation", "seed",
        "shading_overrides",
    }
    if not isinstance(binding, dict) or set(binding) - fields:
        raise RuntimeError(f"Asset {asset_id!r} has malformed weathering settings")
    overrides = binding.get("shading_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - {"metallic", "roughness"}:
            raise RuntimeError(f"Asset {asset_id!r} has malformed shading_overrides")
        for name, value in overrides.items():
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1
            ):
                raise RuntimeError(
                    f"Asset {asset_id!r} material override {name} must be finite and in [0, 1]"
                )
        overrides = {name: float(value) for name, value in overrides.items() if value is not None}
    for name in ("dust", "grime", "wear", "rust", "stains"):
        value = binding.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise RuntimeError(f"Asset {asset_id!r} weathering {name} must be finite and in [0, 1]")
    saturation = binding.get("saturation", 1.0)
    if (
        isinstance(saturation, bool) or not isinstance(saturation, (int, float))
        or not math.isfinite(saturation) or not 0 <= saturation <= 2
    ):
        raise RuntimeError(f"Asset {asset_id!r} weathering saturation must be finite and in [0, 2]")
    tint = binding.get("tint")
    if tint is not None and (
        not isinstance(tint, (list, tuple)) or len(tint) != 3
        or any(
            isinstance(channel, bool) or not isinstance(channel, (int, float))
            or not math.isfinite(channel) or not 0 <= channel <= 2
            for channel in tint
        )
    ):
        raise RuntimeError(f"Asset {asset_id!r} weathering tint must contain three finite [0, 2] values")
    seed = binding.get("seed", 0)
    if type(seed) is not int:
        raise RuntimeError(f"Asset {asset_id!r} weathering seed must be an integer")
    return {
        "dust": float(binding.get("dust", 0.0)),
        "grime": float(binding.get("grime", 0.0)),
        "wear": float(binding.get("wear", 0.0)),
        "rust": float(binding.get("rust", 0.0)),
        "stains": float(binding.get("stains", 0.0)),
        "tint": tuple(float(channel) for channel in tint) if tint is not None else None,
        "saturation": float(saturation),
        "seed": seed,
        "shading_overrides": overrides or None,
    }


def _apply_shading_overrides(shaders, overrides):
    """Force constant metallic/roughness on Principled BSDFs, replacing texture links."""
    for shader in shaders:
        for name, value in overrides.items():
            socket = shader.inputs.get(name.capitalize())
            if socket is None:
                continue
            for link in tuple(socket.links):
                link.id_data.links.remove(link)
            socket.default_value = value


def _weathering_contains_principled(tree, ancestors=None):
    """Check group trees without changing their shared node-group datablocks."""
    if tree is None:
        return False
    ancestors = set() if ancestors is None else set(ancestors)
    tree_id = id(tree)
    if tree_id in ancestors:
        return False
    ancestors.add(tree_id)
    for node in tuple(tree.nodes):
        if getattr(node, "type", None) == "BSDF_PRINCIPLED":
            return True
        child = getattr(node, "node_tree", None)
        if child is not None and _weathering_contains_principled(child, ancestors):
            return True
    return False


def _weathering_principled_targets(tree):
    """Return Principled nodes by tree, privatizing reachable node groups first."""
    targets = []
    target_rows = {}

    def visit(current, ancestors):
        current_id = id(current)
        if current_id in ancestors:
            return
        path = set(ancestors)
        path.add(current_id)
        for node in tuple(current.nodes):
            if getattr(node, "type", None) == "BSDF_PRINCIPLED":
                key = id(current)
                if key not in target_rows:
                    row = [current, []]
                    target_rows[key] = row
                    targets.append(row)
                target_rows[key][1].append(node)
                continue
            child = getattr(node, "node_tree", None)
            if child is None or not _weathering_contains_principled(child, path):
                continue
            private_child = child.copy()
            node.node_tree = private_child
            visit(private_child, path)

    visit(tree, set())
    return targets


def _weathering_apply_graph_tree(
    tree, principled_nodes, settings, seed_offset, world_z_bounds, asset_id, material_name,
):
    nodes, links = tree.nodes, tree.links
    initial_nodes = tuple(nodes)
    old_links = [
        (link.from_socket, link.to_socket) for link in tuple(links)
    ]
    saved_defaults = []
    for shader in principled_nodes:
        for socket_name in ("Base Color", "Roughness", "Metallic"):
            socket = shader.inputs.get(socket_name)
            if socket is None:
                continue
            value = socket.default_value
            try:
                value = tuple(value)
            except TypeError:
                pass
            saved_defaults.append((socket, value))
    try:
        coordinates = nodes.new("ShaderNodeTexCoord")
        coordinates.name = f"Shotwright weathering coordinates {settings['seed']}"
        coordinates.label = coordinates.name
        coordinate_source = coordinates.outputs.get("Generated") or coordinates.outputs.get("Object")
        if coordinate_source is None:
            raise RuntimeError(f"Asset {asset_id!r} material {material_name!r} has no weathering coordinates")
        offset = nodes.new("ShaderNodeVectorMath")
        offset.name = f"Shotwright weathering seed offset {settings['seed']}"
        offset.label = offset.name
        offset.operation = "ADD"
        links.new(coordinate_source, offset.inputs[0])
        offset.inputs[1].default_value = seed_offset
        vector = offset.outputs[0]

        broad_noise = _weathering_noise(nodes, links, vector, "Shotwright broad weather", 2.2, 2.0)
        medium_noise = _weathering_noise(nodes, links, vector, "Shotwright mottled weather", 7.0, 2.0)
        fine_noise = _weathering_noise(nodes, links, vector, "Shotwright chipped weather", 24.0, 2.0)
        broad_mask = _weathering_ramp(
            nodes, links, "Shotwright stain mask", broad_noise, 0.37, 0.68,
        )
        medium_mask = _weathering_ramp(
            nodes, links, "Shotwright grime mask", medium_noise, 0.35, 0.72,
        )
        fine_mask = _weathering_ramp(
            nodes, links, "Shotwright wear mask", fine_noise, 0.42, 0.68,
        )

        geometry = nodes.new("ShaderNodeNewGeometry")
        normal_xyz = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geometry.outputs["Normal"], normal_xyz.inputs["Vector"])
        upward = _weathering_map_range(
            nodes, links, "Shotwright upward-facing mask", normal_xyz.outputs["Z"],
            0.2, 0.9, 0.0, 1.0,
        )
        dust_mask = _weathering_math(
            nodes, links, "Shotwright dust coverage", "MULTIPLY", upward,
            _weathering_math(
                nodes, links, "Shotwright dust variation", "ADD", 0.55,
                _weathering_math(
                    nodes, links, "Shotwright dust flecks", "MULTIPLY", fine_mask, 0.45,
                ),
            ),
        )

        grime_ao = nodes.new("ShaderNodeAmbientOcclusion")
        grime_ao.name = "Shotwright concave grime AO"
        grime_ao.label = grime_ao.name
        grime_ao.inputs["Distance"].default_value = 0.28
        cavity = _weathering_math(
            nodes, links, "Shotwright concave cavities", "SUBTRACT", 1.0,
            grime_ao.outputs["AO"],
        )
        world_position_xyz = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geometry.outputs["Position"], world_position_xyz.inputs["Vector"])
        minimum_z, maximum_z = world_z_bounds
        if maximum_z - minimum_z <= 1e-8:
            maximum_z = minimum_z + 1e-8
        lower = _weathering_map_range(
            nodes, links, "Shotwright lower-area grime mask", world_position_xyz.outputs["Z"],
            minimum_z, maximum_z, 1.0, 0.0,
        )
        grime_spread = _weathering_math(
            nodes, links, "Shotwright mottled grime", "MULTIPLY", medium_mask, 0.4,
        )
        grime_spread = _weathering_math(
            nodes, links, "Shotwright grime coverage variation", "ADD", 0.6, grime_spread,
        )
        grime_mask = _weathering_math(
            nodes, links, "Shotwright grime coverage", "MAXIMUM", cavity, lower,
        )
        grime_mask = _weathering_math(
            nodes, links, "Shotwright grime mottling", "MULTIPLY", grime_mask, grime_spread,
        )

        edge_ao = nodes.new("ShaderNodeAmbientOcclusion")
        edge_ao.name = "Shotwright convex edge AO"
        edge_ao.label = edge_ao.name
        edge_ao.inputs["Distance"].default_value = 0.14
        if hasattr(edge_ao, "inside"):
            edge_ao.inside = True
        edge_mask = _weathering_math(
            nodes, links, "Shotwright exposed edge wear", "SUBTRACT", 1.0,
            edge_ao.outputs["AO"],
        )
        edge_mask = _weathering_math(
            nodes, links, "Shotwright chipped edge variation", "MULTIPLY", edge_mask,
            _weathering_math(
                nodes, links, "Shotwright edge chip variation", "ADD", 0.45,
                _weathering_math(
                    nodes, links, "Shotwright edge chip noise", "MULTIPLY", fine_mask, 0.55,
                ),
            ),
        )

        stain_factor = _weathering_math(
            nodes, links, "Shotwright stain amount", "MULTIPLY", broad_mask,
            settings["stains"] * 1.2, clamp=True,
        )
        dust_factor = _weathering_math(
            nodes, links, "Shotwright dust amount", "MULTIPLY", dust_mask,
            settings["dust"] * 1.15, clamp=True,
        )
        grime_factor = _weathering_math(
            nodes, links, "Shotwright grime amount", "MULTIPLY", grime_mask,
            settings["grime"], clamp=True,
        )
        wear_factor = _weathering_math(
            nodes, links, "Shotwright wear amount", "MULTIPLY", edge_mask,
            settings["wear"] * 1.7, clamp=True,
        )

        for shader_index, shader in enumerate(principled_nodes):
            color_socket = shader.inputs.get("Base Color")
            roughness_socket = shader.inputs.get("Roughness")
            metallic_socket = shader.inputs.get("Metallic")
            if color_socket is None or roughness_socket is None or metallic_socket is None:
                raise RuntimeError(
                    f"Asset {asset_id!r} material {material_name!r} has an incomplete Principled BSDF"
                )
            color_source, color_default = _weathering_input_source(links, color_socket)
            current_color = color_source
            current_default = color_default
            suffix = f" {shader_index + 1}" if len(principled_nodes) > 1 else ""

            if settings["saturation"] < 1.0:
                # Mix toward the colour's own luminance: HSV desaturation keeps the brightest
                # channel and so brightens dark saturated colours.
                grey = _weathering_luminance_grey(
                    nodes, links, f"Shotwright saturation grey{suffix}",
                    current_color, current_default, 1.0,
                )
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright saturation{suffix}", "MIX",
                    current_color, current_default, (0.0, 0.0, 0.0, 1.0),
                    1.0 - settings["saturation"],
                )
                links.new(grey, current_color.node.inputs["Color2"])
                current_default = None
            elif settings["saturation"] > 1.0:
                hue = nodes.new("ShaderNodeHueSaturation")
                hue.name = f"Shotwright saturation{suffix}"
                hue.label = hue.name
                _weathering_connect(links, current_color, hue.inputs["Color"], current_default)
                hue.inputs["Saturation"].default_value = settings["saturation"]
                hue.inputs["Value"].default_value = 1.0
                current_color, current_default = hue.outputs["Color"], None
            if settings["tint"] is not None:
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright tint{suffix}", "MULTIPLY",
                    current_color, current_default,
                    (*settings["tint"], 1.0), 1.0,
                )
                current_default = None
            # Every colour layer works from the surface's own colour, so dark wood stays dark and
            # saturated: dust drifts the colour toward a mid dust grey (a small lift on dark
            # surfaces, a slight dulling of pale ones, never above that grey or the base),
            # grime and stains multiply it down, and wear desaturates it toward its own
            # luminance with a slight darkening. None of them can brighten a surface.
            if settings["dust"] > 0:
                dust_amount = _weathering_math(
                    nodes, links, f"Shotwright dust drift{suffix}", "MULTIPLY",
                    dust_factor, 0.5, clamp=True,
                )
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright dust albedo{suffix}", "MIX",
                    current_color, current_default, (0.22, 0.22, 0.21, 1.0), dust_amount,
                )
                current_default = None
            if settings["grime"] > 0:
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright grime tint{suffix}", "MULTIPLY",
                    current_color, current_default,
                    (0.55, 0.50, 0.44, 1.0), grime_factor,
                )
                current_default = None
            if settings["wear"] > 0:
                worn_grey = _weathering_luminance_grey(
                    nodes, links, f"Shotwright worn grey{suffix}",
                    current_color, current_default, 0.9,
                )
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright worn desaturation{suffix}", "MIX",
                    current_color, current_default, (0.0, 0.0, 0.0, 1.0), wear_factor,
                )
                links.new(worn_grey, current_color.node.inputs["Color2"])
                current_default = None
            if settings["stains"] > 0:
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright water stains{suffix}", "MULTIPLY",
                    current_color, current_default,
                    (0.60, 0.52, 0.42, 1.0), stain_factor,
                )
                current_default = None
            if settings["rust"] > 0:
                metal_source, metal_default = _weathering_input_source(links, metallic_socket)
                rust_pattern = _weathering_math(
                    nodes, links, f"Shotwright rust variation{suffix}", "MULTIPLY",
                    medium_mask, settings["rust"] * 0.85,
                )
                rust_factor = _weathering_math(
                    nodes, links, f"Shotwright metallic rust mask{suffix}", "MULTIPLY",
                    rust_pattern, metal_source if metal_source is not None else metal_default,
                )
                current_color = _weathering_mix_color(
                    nodes, links, f"Shotwright rust tint{suffix}", "MIX",
                    current_color, current_default,
                    (0.47, 0.15, 0.035, 1.0), rust_factor,
                )
                current_default = None
                non_rust = _weathering_math(
                    nodes, links, f"Shotwright non-rust metal{suffix}", "SUBTRACT", 1.0, rust_factor,
                )
                remaining_metal = _weathering_math(
                    nodes, links, f"Shotwright metal below rust{suffix}", "MULTIPLY",
                    metal_source if metal_source is not None else metal_default, non_rust,
                )
                links.new(remaining_metal, metallic_socket)
            links.new(current_color, color_socket)

            rough_source, rough_default = _weathering_input_source(links, roughness_socket)
            rough_delta = 0.0
            if settings["dust"] > 0:
                rough_delta = _weathering_math(
                    nodes, links, f"Shotwright dust roughness{suffix}", "ADD", rough_delta,
                    _weathering_math(nodes, links, f"Shotwright dust roughness mask{suffix}",
                                     "MULTIPLY", dust_mask, settings["dust"] * 0.48),
                )
            if settings["grime"] > 0:
                rough_delta = _weathering_math(
                    nodes, links, f"Shotwright grime roughness{suffix}", "ADD", rough_delta,
                    _weathering_math(nodes, links, f"Shotwright grime roughness mask{suffix}",
                                     "MULTIPLY", grime_mask, settings["grime"] * 0.18),
                )
            if settings["wear"] > 0:
                rough_delta = _weathering_math(
                    nodes, links, f"Shotwright wear roughness{suffix}", "ADD", rough_delta,
                    _weathering_math(nodes, links, f"Shotwright wear roughness mask{suffix}",
                                     "MULTIPLY", edge_mask, settings["wear"] * 0.34),
                )
            if settings["stains"] > 0:
                rough_delta = _weathering_math(
                    nodes, links, f"Shotwright stain roughness{suffix}", "ADD", rough_delta,
                    _weathering_math(nodes, links, f"Shotwright stain roughness mask{suffix}",
                                     "MULTIPLY", broad_mask, settings["stains"] * 0.12),
                )
            if settings["rust"] > 0:
                rough_delta = _weathering_math(
                    nodes, links, f"Shotwright rust roughness{suffix}", "ADD", rough_delta,
                    _weathering_math(nodes, links, f"Shotwright rust roughness mask{suffix}",
                                     "MULTIPLY", rust_factor, 0.42),
                )
            roughened = _weathering_math(
                nodes, links, f"Shotwright weathered roughness{suffix}", "ADD",
                rough_source if rough_source is not None else rough_default,
                rough_delta, clamp=True,
            )
            links.new(roughened, roughness_socket)
    except Exception:
        for node in tuple(nodes):
            if node not in initial_nodes:
                nodes.remove(node)
        for source, target in old_links:
            if not any(
                link.from_socket == source and link.to_socket == target
                for link in tuple(links)
            ):
                links.new(source, target)
        for socket, value in saved_defaults:
            socket.default_value = value
        raise


def _apply_weathering(
    bpy,
    imported,
    binding,
    asset_id,
    *,
    metadata=None,
    placement_name=None,
    world_z_bounds=(0.0, 1.0),
    skipped_objects=(),
    skipped_materials=(),
):
    """Layer deterministic aging where supported and warn for unsupported slots."""
    settings = _validate_weathering(binding, asset_id)
    has_layers = (
        any(settings[name] > 0 for name in ("dust", "grime", "wear", "rust", "stains"))
        or settings["tint"] is not None or settings["saturation"] != 1.0
    )
    if not has_layers and settings["shading_overrides"] is None:
        return

    digest = hashlib.sha256(f"shotwright-weathering:{settings['seed']}".encode("ascii")).digest()
    seed_offset = tuple(
        int.from_bytes(digest[index:index + 4], "big") / 0xFFFFFFFF
        for index in (0, 4, 8)
    )
    skipped_object_ids = {id(obj) for obj in skipped_objects}
    skipped_materials = set(skipped_materials)
    processed_materials = set()
    for obj in imported:
        if obj.type != "MESH" or id(obj) in skipped_object_ids:
            continue
        slots = tuple(getattr(obj, "material_slots", ()))
        if not slots:
            _weathering_skipped(
                metadata, placement_name or getattr(obj, "name", None), asset_id,
                "<no slot>", "placement has no usable material slots",
            )
            continue
        for slot in slots:
            material = getattr(slot, "material", None)
            if material is None:
                _weathering_skipped(
                    metadata, placement_name or getattr(obj, "name", None), asset_id,
                    "<empty slot>", "material slot is empty",
                )
                continue
            try:
                material_pointer = material.as_pointer()
            except Exception as exc:
                _weathering_skipped(
                    metadata, placement_name or getattr(obj, "name", None), asset_id,
                    getattr(material, "name", "<unnamed>"),
                    f"material identity is unavailable: {exc}",
                )
                continue
            if material_pointer in skipped_materials or material_pointer in processed_materials:
                continue
            processed_materials.add(material_pointer)
            overrides_applied = False
            try:
                if not getattr(material, "use_nodes", False):
                    raise RuntimeError("no Principled BSDF reachable")
                tree = getattr(material, "node_tree", None)
                if tree is None:
                    raise RuntimeError("no Principled BSDF reachable")
                targets = _weathering_principled_targets(tree)
                compatible = [
                    (owner_tree, [
                        shader for shader in shaders
                        if shader.inputs.get("Base Color") is not None
                        and shader.inputs.get("Roughness") is not None
                        and shader.inputs.get("Metallic") is not None
                    ])
                    for owner_tree, shaders in targets
                ]
                compatible = [(owner_tree, shaders) for owner_tree, shaders in compatible if shaders]
                if not compatible:
                    raise RuntimeError("no Principled BSDF reachable")
                for owner_tree, shaders in compatible:
                    if settings["shading_overrides"] is not None:
                        _apply_shading_overrides(shaders, settings["shading_overrides"])
                        overrides_applied = True
                    if has_layers:
                        _weathering_apply_graph_tree(
                            owner_tree, shaders, settings, seed_offset, world_z_bounds,
                            asset_id, getattr(material, "name", "<unnamed>"),
                        )
            except Exception as exc:
                reason = str(exc).strip() or type(exc).__name__
                if overrides_applied:
                    reason += " (shading_overrides were still applied to this material)"
                _weathering_skipped(
                    metadata, placement_name or getattr(obj, "name", None), asset_id,
                    getattr(material, "name", "<unnamed>"), reason,
                )


def _apply_surface_detail(bpy, imported, binding, asset_id):
    """Overlay verified MatFuse maps on each imported material's native UVs."""
    if not isinstance(binding, dict):
        raise RuntimeError(f"Asset {asset_id!r} has malformed surface-detail binding")
    normal_path = binding.get("normal_path")
    roughness_path = binding.get("roughness_path")
    normal_sha = binding.get("normal_sha256")
    roughness_sha = binding.get("roughness_sha256")
    strength = binding.get("strength")
    if (
        not isinstance(normal_path, str) or not os.path.isabs(normal_path)
        or not isinstance(roughness_path, str) or not os.path.isabs(roughness_path)
        or not isinstance(normal_sha, str) or len(normal_sha) != 64
        or not isinstance(roughness_sha, str) or len(roughness_sha) != 64
        or isinstance(strength, bool) or not isinstance(strength, (int, float))
        or not math.isfinite(strength) or not 0 <= strength <= 1
    ):
        raise RuntimeError(f"Asset {asset_id!r} has invalid surface-detail paths, hashes or strength")

    def verify(path, expected, role):
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        except OSError as exc:
            raise RuntimeError(f"Asset {asset_id!r} {role} map could not be read: {exc}") from exc
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Asset {asset_id!r} {role} map SHA-256 changed before use")
        try:
            image = bpy.data.images.load(path, check_existing=False)
            if len(image.size) < 2 or int(image.size[0]) <= 0 or int(image.size[1]) <= 0:
                raise RuntimeError("decoded map has zero dimensions")
            image.colorspace_settings.name = "Non-Color"
            if image.colorspace_settings.name != "Non-Color":
                raise RuntimeError("map did not retain Non-Color interpretation")
            image.pack()
            if image.packed_file is None:
                raise RuntimeError("map did not pack into the Blender file")
            return image
        except Exception as exc:
            raise RuntimeError(f"Asset {asset_id!r} {role} map could not be decoded: {exc}") from exc

    normal_image = verify(normal_path, normal_sha, "normal")
    roughness_image = verify(roughness_path, roughness_sha, "roughness")
    copied_materials = {}
    touched = False
    for obj in imported:
        if obj.type != "MESH":
            continue
        if not getattr(obj.data, "uv_layers", None):
            raise RuntimeError(f"Asset {asset_id!r} surface-detail overlay requires GLB UVs")
        for slot in obj.material_slots:
            material = slot.material
            if material is None:
                continue
            key = material.as_pointer()
            overlay_material = copied_materials.get(key)
            if overlay_material is None:
                overlay_material = material.copy()
                overlay_material.name = f"{material.name} · surface detail"
                slot.material = overlay_material
                copied_materials[key] = overlay_material
                overlay_material.use_nodes = True
                tree = overlay_material.node_tree
                if tree is None:
                    raise RuntimeError(f"Asset {asset_id!r} material has no node tree")
                nodes, links = tree.nodes, tree.links
                principled = [node for node in nodes if node.type == "BSDF_PRINCIPLED"]
                if not principled:
                    raise RuntimeError(
                        f"Asset {asset_id!r} material has no Principled BSDF to receive detail maps"
                    )
                coordinates = nodes.new("ShaderNodeTexCoord")
                normal_texture = nodes.new("ShaderNodeTexImage")
                normal_texture.image = normal_image
                roughness_texture = nodes.new("ShaderNodeTexImage")
                roughness_texture.image = roughness_image
                normal_map = nodes.new("ShaderNodeNormalMap")
                normal_map.space = "TANGENT"
                normal_map.inputs["Strength"].default_value = float(strength)
                if hasattr(normal_map, "convention"):
                    normal_map.convention = "OPENGL"
                    if normal_map.convention != "OPENGL":
                        raise RuntimeError("surface-detail normal map did not retain OpenGL convention")
                links.new(coordinates.outputs["UV"], normal_texture.inputs["Vector"])
                links.new(coordinates.outputs["UV"], roughness_texture.inputs["Vector"])
                links.new(normal_texture.outputs["Color"], normal_map.inputs["Color"])
                for shader in principled:
                    if shader.inputs.get("Normal") is None or shader.inputs.get("Roughness") is None:
                        raise RuntimeError("Principled BSDF lacks Normal or Roughness sockets")
                    links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
                    links.new(roughness_texture.outputs["Color"], shader.inputs["Roughness"])
            else:
                slot.material = overlay_material
            touched = True
    if not touched:
        raise RuntimeError(f"Asset {asset_id!r} has no material slots for its surface-detail maps")


if __name__ == "__main__":
    try:
        separator = sys.argv.index("--")
        _run(sys.argv[separator + 1])
    except Exception as error:
        print("SHOTWRIGHT_FATAL " + repr(error), file=sys.stderr, flush=True)
        raise
