"""Standalone Blender-side worker. Keep imports limited to Blender and stdlib."""

from __future__ import annotations

import array
import hashlib
import importlib.util
import json
import math
import os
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


def _create_object(bpy, Matrix, Euler, Vector, scene, spec, materials, mode):
    kind = spec["kind"]
    if kind not in {"box", "cylinder", "sphere", "cone", "torus"}:
        raise ValueError(f"unsupported object kind {kind!r}")
    imported_objects = []
    if spec.get("asset_id") is not None:
        obj, imported_objects = _import_gltf_asset(
            bpy, Matrix, Euler, Vector, scene, spec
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


def _create_light(bpy, Vector, scene, spec, camera_settings, mode, energy_scale):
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
    if any(
        not math.isclose(float(actual), expected, rel_tol=1e-6, abs_tol=1e-6)
        for actual, expected in zip(light.color, expected_color)
    ):
        raise RuntimeError(f"light {spec['name']!r} color failed readback")
    if light_kind == "AREA":
        light.shape = "RECTANGLE"
        light.size = spec["size"]
        light.size_y = spec["size"] * 0.23
    else:
        light.shadow_soft_size = spec["size"]
    actual_size = light.size if light_kind == "AREA" else light.shadow_soft_size
    if not math.isclose(
        light.energy, expected_energy, rel_tol=1e-6, abs_tol=1e-6
    ) or not math.isclose(actual_size, float(spec["size"]), rel_tol=1e-6, abs_tol=1e-6):
        raise RuntimeError(f"light {spec['name']!r} energy or size was clamped")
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


def _create_camera(bpy, Vector, scene, scene_data, camera_settings):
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
        raise RuntimeError("camera lens was clamped by Blender")
    scene.collection.objects.link(camera)
    scene.camera = camera
    if camera_settings["depth_of_field"] is not None:
        camera_data.dof.use_dof = True
        camera_data.dof.focus_distance = camera_settings["depth_of_field"]
        camera_data.dof.aperture_fstop = 5.6
        if not camera_data.dof.use_dof or not math.isclose(
            camera_data.dof.focus_distance,
            float(camera_settings["depth_of_field"]),
            rel_tol=1e-6,
            abs_tol=1e-6,
        ):
            raise RuntimeError("camera depth-of-field focus distance was clamped")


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
    )
    scene.view_settings.view_transform = "Standard"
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
            obj, _ = _create_object(bpy, Matrix, Euler, Vector, scene, spec, materials, "master")
            object_names[spec["name"]] = obj.name
        light_names = {}
        neutral_camera = {
            "practical_light_intensity": 1.0,
            "practical_light_color_k": 6500,
            "monochrome_night": False,
        }
        for spec in static_scene_data["lights"]:
            obj = _create_light(bpy, Vector, scene, spec, neutral_camera, "master", 1.0)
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
            obj, imported_objects = _create_object(bpy, Matrix, Euler, Vector, scene, spec, materials, mode)
        if spec.get("asset_id") is not None:
            _record_asset_bounds(metadata, obj, imported_objects, spec, Vector)
        _animate_object(obj, imported_objects, spec)
    energy_scale = _light_energy_scale(camera_settings)
    for spec in scene_data["lights"]:
        if spec["name"] in static_lights:
            obj = scene.objects[static_lights[spec["name"]]]
        else:
            obj = _create_light(bpy, Vector, scene, spec, camera_settings, mode, energy_scale)
        _animate_light(obj.data, spec, energy_scale)
    if shared is None or plan.get("operation") == "build_scene":
        _create_camera(bpy, Vector, scene, scene_data, camera_settings)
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


def _mesh_entry_from_cached_spec(BVHTree, obj, mat_world, spec):
    local_vectors = spec["local_vectors"]
    vertices = [mat_world @ coord for coord in local_vectors]
    triangles = spec["triangles"]
    bvh = BVHTree.FromPolygons(vertices, triangles, all_triangles=True, epsilon=0.0)
    components = [
        {
            "bvh": BVHTree.FromPolygons(
                [vertices[index] for index in original_indices],
                local_triangles,
                all_triangles=True,
                epsilon=0.0,
            ),
        }
        for original_indices, local_triangles in spec["component_specs"]
    ]
    sample_points = [vertices[index] for index in spec["sample_indices"]]
    return {
        "object": obj,
        "bvh": bvh,
        "components": components,
        "transparent_face_indices": spec["transparent_faces"],
        "figure": spec["figure"],
        "structure": spec["structure"],
        "owner_name": spec["owner_name"],
        "sample_points": sample_points,
    }


def _material_transparency_signature(materials, safety_policy, *, ignore_transparency):
    if ignore_transparency:
        return ()
    return tuple(
        safety_policy.material_is_transparent_or_transmissive(getattr(slot, "material", slot))
        for slot in materials
    )


def _mesh_local_signature(mesh, safety_policy, *, ignore_transparency):
    vertex_count = len(mesh.vertices)
    buf = array.array("f", [0.0]) * (vertex_count * 3)
    mesh.vertices.foreach_get("co", buf)
    polygon_signature = tuple(
        (tuple(int(index) for index in polygon.vertices), int(polygon.material_index))
        for polygon in mesh.polygons
    )
    mesh.calc_loop_triangles()
    triangles = tuple(tuple(int(index) for index in triangle.vertices) for triangle in mesh.loop_triangles)
    triangle_material_indices = tuple(int(triangle.material_index) for triangle in mesh.loop_triangles)
    materials = tuple(getattr(mesh, "materials", ()))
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

            sample_indices = (
                list(range(0, len(local_vectors), max(1, len(local_vectors) // 32)))[:32]
                if is_figure else []
            )
            spec = {
                "has_deform": has_deform,
                "coord_bytes": coord_bytes,
                "polygon_signature": polygon_signature,
                "triangle_signature": triangles,
                "triangle_material_indices": triangle_material_indices,
                "material_transparency_signature": mesh_material_transparency_signature,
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
    for entry in mesh_entries:
        obj, bvh = entry["object"], entry["bvh"]
        if _inside_material(entry, position, max_distance, Vector):
            raise RuntimeError(
                f"camera is inside solid material in {obj.name!r} at frame {frame}; "
                "cameras must not be embedded in structure or placed geometry"
            )
        closest = bvh.find_nearest(position)
        if closest[0] is not None:
            distance = float(closest[3])
            if nearest is None or distance < nearest["distance"]:
                nearest = {
                    "name": obj.name,
                    "distance": distance,
                    "connected_surface_components": len(entry["components"]),
                }
            if distance <= 1e-4:
                raise RuntimeError(
                    f"camera intersects structure or a placed mesh at frame {frame} near {obj.name!r} "
                    f"({distance:.6f} m from its evaluated surface)"
                )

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
    if not visible_structure_names:
        raise RuntimeError(f"camera sees no Location structure surface at frame {frame}")
    metadata.setdefault("geometry_checks", []).append({
        "frame": int(frame),
        "camera_position": [float(value) for value in position],
        "camera_collision": False,
        "visible_mesh_names": sorted(visible_names),
        "visible_structure_mesh_names": sorted(visible_structure_names),
        "visible_placed_mesh_names": sorted(visible_placed_names),
        "visible_figure_mesh_names": sorted(visible_figure_names),
        "nearest_frustum_ray_hits": ray_hits,
        "nearest_camera_surface": nearest,
        "frustum_rays": ray_count,
    })
    return position, forward


def _check_figure_intersections(mesh_entries, frame, metadata, Vector, *, max_distance):
    figures = [entry for entry in mesh_entries if entry["figure"]]
    if not figures:
        return
    structures = [entry for entry in mesh_entries if not entry["figure"]]
    for figure in figures:
        for structure in structures:
            if figure["bvh"].overlap(structure["bvh"]):
                raise RuntimeError(
                    f"anomaly figure mesh {figure['object'].name!r} intersects structure or placed mesh "
                    f"{structure['object'].name!r} at frame {frame}"
                )
            for point in figure["sample_points"]:
                if _inside_material(structure, point, max_distance, Vector):
                    raise RuntimeError(
                        f"anomaly figure mesh {figure['object'].name!r} is contained inside placed solid "
                        f"{structure['object'].name!r} at frame {frame}"
                    )
    metadata.setdefault("geometry_checks", []).append({
        "frame": int(frame),
        "figure_intersection": False,
        "figure_mesh_names": sorted(entry["object"].name for entry in figures),
    })


def _anomaly_check_frames(plan):
    scene_data = plan["scene"]
    frame_end = int(plan.get("frame_end", 1))
    # Camera transforms are interpolated between authored keyframes. Validate each
    # rendered integer-frame pose so a clear endpoint cannot hide a path through a wall.
    frames = set(range(int(plan.get("frame_start", 1)), frame_end + 1))
    for key in scene_data.get("camera_keyframes", []):
        frames.add(int(key["frame"]))
    for obj in scene_data.get("objects", []):
        for key in (*obj.get("keyframes", []), *obj.get("visibility_keyframes", [])):
            frames.add(int(key["frame"]))
    for light in scene_data.get("lights", []):
        for key in light.get("energy_keyframes", []):
            frames.add(int(key["frame"]))
    if plan.get("event_sec") is not None:
        frames.add(max(1, round(float(plan["event_sec"]) * float(plan.get("fps", 60))) + 1))
    return sorted(frame for frame in frames if frame <= frame_end)


def _check_partial_occlusion(bpy, Vector, mesh_entries, plan, camera_position, max_distance, metadata):
    anomaly = plan.get("anomaly")
    if not isinstance(anomaly, dict) or anomaly.get("kind") != "partial_occlusion":
        return
    event_frame = max(1, round(float(plan.get("event_sec", 0.0)) * float(plan.get("fps", 60))) + 1)
    if int(bpy.context.scene.frame_current) != event_frame:
        return
    position = anomaly.get("position")
    height = float(anomaly.get("height_m", 0.0))
    if not isinstance(position, (list, tuple)) or len(position) != 3:
        raise RuntimeError("PartialOcclusion report has no valid figure target position")
    target = Vector((float(position[0]), float(position[1]), float(position[2]) + height / 2.0))
    offset = target - Vector(camera_position)
    distance = offset.length
    if distance <= 1e-8:
        raise RuntimeError("PartialOcclusion camera coincides with the declared figure target")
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
    metadata.setdefault("partial_occlusion", []).append({
        "occluder": named,
        "occluder_exists": occluder_exists,
        "occluder_intersects_camera_to_figure_ray": intersects,
        "ray_hits": ray_hits,
    })
    if not occluder_exists:
        raise RuntimeError(f"PartialOcclusion names no structure or placed mesh {named!r}")
    if not intersects:
        raise RuntimeError(f"PartialOcclusion occluder {named!r} does not intersect the camera-to-figure ray")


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
    start_frame = min(frame_end, max(1, math.ceil(event_sec * 60 - 1e-9) + 1))
    duration = float(anomaly.get("timing", {}).get("duration_sec", 1.0))
    end_frame = min(frame_end, max(1, math.ceil((event_sec + duration) * 60 - 1e-9) + 1))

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
        intervals = min(span, max(2, round(span / 60.0 * float(anomaly["frequency_hz"]) * 2)))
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
        _populate_shot(bpy, Matrix, Euler, Vector, bpy.context.scene, plan, metadata)
        _apply_worker_anomaly(bpy, plan)
        scene = bpy.context.scene
        scene.frame_start = int(plan["frame_start"])
        scene.frame_end = int(plan["frame_end"])
        scene.render.fps = int(plan["fps"])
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
        location_structure = plan["location_structure"]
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
            "fps": plan["fps"],
            "samples": plan["samples"],
        },
        "geometry_fingerprint": None,
        "child_pid": os.getpid(),
        "elapsed_seconds": None,
        "status": "running",
    }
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
        if (plan["mode"] == "preview") != (plan["engine"] == "workbench"):
            raise RuntimeError(
                "preview must use the explicit Workbench preset; masters use Eevee or Cycles"
            )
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
            _select_cycles_device(bpy, scene, plan["gpu_device"])
            metadata["actual_device"] = plan["gpu_device"]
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
            _configure_scene_view(
                bpy, scene, plan["scene"], camera_settings, plan["mode"], metadata,
            )
        monochrome_master = plan["mode"] == "master" and camera_settings["monochrome_night"]
        scene.render.engine = selected
        scene.render.resolution_x, scene.render.resolution_y = plan["width"], plan["height"]
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
        scene.render.fps = plan["fps"]
        scene.frame_start, scene.frame_end = plan["frame_start"], plan["frame_end"]
        if plan["engine"] == "eevee":
            scene.eevee.taa_render_samples = plan["samples"]
            if scene.eevee.taa_render_samples != plan["samples"]:
                raise RuntimeError("Eevee render samples were clamped")
        elif plan["engine"] == "cycles":
            cycles_seed = int(plan["seed"])
            if not 0 <= cycles_seed <= 2147483647:
                raise RuntimeError("Cycles seed is outside Blender's signed 32-bit accepted range")
            scene.cycles.samples = plan["samples"]
            scene.cycles.seed = cycles_seed
            if scene.cycles.samples != plan["samples"] or scene.cycles.seed != cycles_seed:
                raise RuntimeError("Cycles samples or deterministic seed were clamped")
        if (
            (scene.render.resolution_x, scene.render.resolution_y)
            != (plan["width"], plan["height"])
            or scene.render.resolution_percentage != 100
            or scene.render.fps != plan["fps"]
        ):
            raise RuntimeError("render dimensions or frame rate were clamped")
        metadata["applied_settings"].update(
            {
                "seed": int(plan["seed"]),
                "color_mode": "RGB",
                "file_format": "PNG" if plan["mode"] == "preview" else "OPEN_EXR",
                "color_depth": "8" if plan["mode"] == "preview" else "16",
                "exr_codec": "ZIP" if plan["mode"] == "master" else None,
                "depth_of_field": camera_settings["depth_of_field"],
                "barrel_distortion": camera_settings["barrel_distortion"],
                "exposure_ev": camera_settings["exposure_ev"],
                "monochrome_night": camera_settings["monochrome_night"],
                "monochrome_conversion": "compositor_rgb_to_bw" if monochrome_master else None,
            }
        )
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.file_format = "PNG" if plan["mode"] == "preview" else "OPEN_EXR"
        if plan["mode"] == "preview":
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
        else:
            scene.render.image_settings.color_depth = "16"
            scene.render.image_settings.exr_codec = "ZIP"
        scene.render.use_file_extension = True
        scene.render.filepath = _force_output_path(
            output["frames"][0], attempt_dir,
        )
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        scene.render.use_stamp = False
        scene.render.use_compositing = True
        scene.render.use_sequencer = False
        scene.render.use_file_extension = True
        # Use explicit paths rather than Blender's implicit frame naming.
        bpy.context.preferences.filepaths.save_version = 0
        scene.camera.data.lens = camera_settings["field_of_view_mm"]
        scene.frame_set(plan["frame_start"])
        metadata["geometry_fingerprint"] = _fingerprint(scene)
        scene.render.filepath = _force_output_path(output["frames"][0], attempt_dir)
        bpy.ops.wm.save_as_mainfile(filepath=output["blend"], compress=False)
        for index, frame in enumerate(range(plan["frame_start"], plan["frame_end"] + 1), 1):
            if index > len(output["frames"]):
                raise RuntimeError("plan did not enumerate enough frame paths")
            scene.frame_set(frame)
            scene.render.filepath = _force_output_path(output["frames"][index - 1], attempt_dir)
            bpy.ops.render.render(write_still=True)
            print("SHOTWRIGHT_PROGRESS %.8f" % (index / len(output["frames"])), flush=True)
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

        area_light("Prop key", (-2.0, -2.5, 2.5), 300.0, 3.0)
        area_light("Prop fill", (2.0, -1.0, 1.8), 220.0, 3.0)
        area_light("Prop rim", (0.0, 2.0, 2.2), 180.0, 2.5)

        scene.view_settings.view_transform = "Standard"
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
        if (
            (scene.render.resolution_x, scene.render.resolution_y) != (512, 512)
            or scene.render.resolution_percentage != 100
            or scene.render.image_settings.file_format != "PNG"
        ):
            raise RuntimeError("turntable render settings were clamped")
        scene.eevee.taa_render_samples = 32
        if scene.eevee.taa_render_samples != 32:
            raise RuntimeError("turntable EEVEE render samples were clamped")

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
    bpy: object, scene: object, distortion: float, exposure: float, *, monochrome: bool = False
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
            raise RuntimeError("Blender compositor clamped the requested barrel distortion")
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
            raise RuntimeError("compositor exposure was clamped")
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


def _select_cycles_device(bpy: object, scene: object, requested: str) -> None:
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    matches = []
    for device in prefs.devices:
        selected = device.type == "OPTIX" and device.name == requested
        device.use = selected
        if selected:
            matches.append(device)
    if len(matches) != 1:
        raise RuntimeError(
            f"requested OptiX device {requested!r} unavailable; no CPU/iGPU fallback allowed"
        )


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


def _import_gltf_asset(bpy, Matrix, Euler, Vector, scene, spec):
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
    center = (minimum + maximum) * 0.5

    if root is None:
        root = bpy.data.objects.new(spec["name"], None)
        scene.collection.objects.link(root)
        root.matrix_world = Matrix.Identity(4)
        original_worlds = {obj: obj.matrix_world.copy() for obj in imported}
    else:
        assert oriented_worlds is not None
        root.matrix_world = Matrix.Identity(4)
    center_transform = Matrix.Translation(-center)
    for obj in imported:
        obj.parent = root
        source_world = oriented_worlds[obj] if oriented_worlds is not None else original_worlds[obj]
        obj.matrix_world = center_transform @ source_world
    root["cctv_source_min"] = list(minimum)
    root["cctv_source_max"] = list(maximum)
    root["cctv_source_dimensions"] = [maximum[i]-minimum[i] for i in range(3)]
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
    if prop_binding:
        root["cctv_prop_binding"] = json.dumps(
            prop_binding, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    root.location = tuple(spec["location"])
    root.scale = factors
    root.rotation_euler = Euler(tuple(spec.get("rotation", (0, 0, 0))), "XYZ")
    bpy.context.view_layer.update()
    return root, imported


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
