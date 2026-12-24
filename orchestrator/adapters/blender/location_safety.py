"""Shared safety checks for Location structures and downstream Blender workers.

This file is copied next to each standalone Blender script that consumes a saved
Location. Keep it dependency-free so the inspector and worker apply one policy.
"""

from __future__ import annotations

import os
from typing import Any


_WRITER_TYPES = {
    "CompositorNodeOutputFile",
    "CompositorNodeOutputMovie",
    "GeometryNodeBake",
}
_FILE_REFERENCE_CATEGORIES = (
    ("image", "images", ("FILE", "TILED", "SEQUENCE", "MOVIE")),
    ("sound", "sounds", None),
    ("movie_clip", "movieclips", None),
    ("volume", "volumes", None),
    ("cache", "cache_files", None),
    ("font", "fonts", None),
)


def _pointer(value: Any) -> int | None:
    try:
        return int(value.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        return None


def all_node_trees(bpy: Any) -> list[Any]:
    """Return node trees embedded in IDs and assigned to scenes, once each."""
    trees: list[Any] = []
    trees.extend(getattr(bpy.data, "node_groups", ()))
    for collection_name in ("materials", "worlds", "lights"):
        for block in getattr(bpy.data, collection_name, ()):
            tree = getattr(block, "node_tree", None)
            if tree is not None:
                trees.append(tree)
    for scene in getattr(bpy.data, "scenes", ()):
        tree = getattr(scene, "compositing_node_group", None)
        if tree is not None:
            trees.append(tree)

    # Include node groups nested under group nodes even if a Blender version does
    # not expose them through bpy.data.node_groups for some embedded ID type.
    queued = {_pointer(tree) for tree in trees}
    queued.discard(None)
    index = 0
    while index < len(trees):
        tree = trees[index]
        index += 1
        for node in getattr(tree, "nodes", ()):
            child = getattr(node, "node_tree", None)
            key = _pointer(child) if child is not None else None
            if child is not None and key is not None and key not in queued:
                queued.add(key)
                trees.append(child)

    unique: list[Any] = []
    seen: set[int] = set()
    for tree in trees:
        key = _pointer(tree)
        if key is None:
            continue
        if key not in seen:
            seen.add(key)
            unique.append(tree)
    return unique


def _all_id_blocks(bpy: Any) -> list[Any]:
    blocks: list[Any] = []
    seen: set[int] = set()
    for prop in bpy.data.bl_rna.properties:
        if getattr(prop, "identifier", None) == "rna_type":
            continue
        collection = getattr(bpy.data, prop.identifier, None)
        try:
            values = tuple(collection)
        except (TypeError, AttributeError, RuntimeError, ReferenceError):
            continue
        for block in values:
            key = _pointer(block)
            if key is None or key in seen:
                continue
            seen.add(key)
            blocks.append(block)
    # Material, world, and light node trees are embedded IDs and need explicit
    # driver coverage even if absent from a bpy.data collection in this version.
    for tree in all_node_trees(bpy):
        key = _pointer(tree)
        if key is not None and key not in seen:
            seen.add(key)
            blocks.append(tree)
    return blocks


def _inside(root: str, candidate: str) -> bool:
    try:
        root_path = os.path.normcase(os.path.realpath(root))
        candidate_path = os.path.normcase(os.path.realpath(candidate))
        return os.path.commonpath((root_path, candidate_path)) == root_path
    except (OSError, ValueError, TypeError):
        return False


def _inside_temporary_location_staging(root: str, candidate: str) -> bool:
    staging_root = os.path.join(root, "tmp", "location-build-staging")
    return _inside(staging_root, candidate)


def _is_unc_path(raw_path: str, *, expanded: bool = False) -> bool:
    """Recognize Windows UNC/device paths without treating raw Blender ``//`` as UNC.

    Blender uses a leading ``//`` for paths relative to the current blend file.
    Preserve that exact raw spelling for ``bpy.path.abspath``. Every other pair of
    leading slash or backslash characters is a UNC/device prefix, including the
    mixed forms Windows accepts. After abspath has expanded Blender-relative syntax,
    either slash spelling at the root is UNC.
    """
    normalized = raw_path.replace("/", "\\")
    lowered = normalized.casefold()
    if normalized.startswith(("\\\\?\\", "\\\\.\\")):
        return True
    if (
        not expanded
        and raw_path.startswith("//")
        and (len(raw_path) == 2 or raw_path[2] not in "/\\")
    ):
        return False
    if normalized.startswith("\\\\"):
        return True
    # NT object-manager/device names can use a single leading slash. Treat them as
    # external even when their spelling does not contain the usual two separators.
    return lowered.startswith(("\\??\\", "\\device\\", "\\global??\\"))


def _resolved_file_rejection(
    bpy: Any,
    allowed_root: str,
    *,
    kind: str,
    owner: str,
    raw_path: str,
    library: Any = None,
    require_directory: bool = False,
) -> dict[str, Any] | None:
    raw = str(raw_path or "")
    if not raw:
        return None
    # Blender exposes one real pseudo-path for its built-in font. Do not let an
    # arbitrary datablock use the same spelling to bypass containment.
    if (
        raw.casefold() == "<builtin>"
        and kind == "external_path"
        and owner.casefold().startswith("font:")
    ):
        return None
    if _is_unc_path(raw):
        path, exists, contained, transient = raw, False, False, False
    else:
        try:
            path = bpy.path.abspath(raw, library=library)
            # Test the expanded spelling before any filesystem query. UNC existence
            # checks themselves can contact a remote SMB server.
            if _is_unc_path(str(path), expanded=True):
                exists, contained, transient = False, False, False
            else:
                exists = os.path.isdir(path) if require_directory else os.path.isfile(path)
                contained = _inside(allowed_root, path)
                transient = _inside_temporary_location_staging(allowed_root, path)
        except (OSError, RuntimeError, TypeError, ValueError):
            path, exists, contained, transient = raw, False, False, False
    try:
        unc = _is_unc_path(str(path), expanded=True)
    except (TypeError, ValueError):
        unc = False
    if unc:
        contained = False
    if not contained or not exists or transient:
        return {
            "kind": kind,
            "owner": owner,
            "path": raw,
            "resolved_path": path,
            "inside_allowed_root": contained,
            "inside_transient_location_staging": transient,
            "exists": exists,
            "unc": unc,
        }
    return None


def _resolved_directory_rejection(
    bpy: Any,
    allowed_root: str,
    *,
    kind: str,
    owner: str,
    raw_path: str,
) -> dict[str, Any] | None:
    raw = str(raw_path or "")
    if not raw:
        return None
    if _is_unc_path(raw):
        path, contained, transient = raw, False, False
    else:
        try:
            path = bpy.path.abspath(raw)
            if _is_unc_path(str(path), expanded=True):
                # realpath/containment can access a remote share; reject before probing it.
                contained, transient = False, False
            else:
                contained = _inside(allowed_root, path)
                transient = _inside_temporary_location_staging(allowed_root, path)
        except (OSError, RuntimeError, TypeError, ValueError):
            path, contained, transient = raw, False, False
    unc = _is_unc_path(str(path), expanded=True)
    if unc:
        contained = False
    if not contained or transient:
        return {
            "kind": kind,
            "owner": owner,
            "path": raw,
            "resolved_path": path,
            "inside_allowed_root": contained,
            "inside_transient_location_staging": transient,
            "unc": unc,
        }
    return None


def _packed(block: Any) -> bool:
    return (
        getattr(block, "packed_file", None) is not None
        or bool(getattr(block, "packed_files", ()))
    )


def _collect_external_file_rejections(bpy: Any, allowed_root: str) -> list[dict[str, Any]]:
    rejected: list[dict[str, Any]] = []
    for kind, collection_name, accepted_sources in _FILE_REFERENCE_CATEGORIES:
        for block in getattr(bpy.data, collection_name, ()):
            if _packed(block):
                continue
            if accepted_sources is not None and getattr(block, "source", None) not in accepted_sources:
                continue
            row = _resolved_file_rejection(
                bpy,
                allowed_root,
                kind="external_path",
                owner=f"{kind}:{getattr(block, 'name', '<unnamed>')}",
                raw_path=str(getattr(block, "filepath", "") or ""),
                library=getattr(block, "library", None),
            )
            if row is not None:
                rejected.append(row)
    for cache_file in getattr(bpy.data, "cache_files", ()):
        for layer in getattr(cache_file, "layers", ()):
            row = _resolved_file_rejection(
                bpy,
                allowed_root,
                kind="cache_layer_path",
                owner=(
                    f"cache:{getattr(cache_file, 'name', '<unnamed>')}/"
                    f"{getattr(layer, 'name', '<unnamed>')}"
                ),
                raw_path=str(getattr(layer, "filepath", "") or ""),
                library=getattr(cache_file, "library", None),
            )
            if row is not None:
                rejected.append(row)
    return rejected


def _sequencer_file_rejections(bpy: Any, allowed_root: str) -> list[dict[str, Any]]:
    rejected: list[dict[str, Any]] = []
    media_types = {"MOVIE", "IMAGE", "SOUND", "MOVIECLIP"}
    for scene in getattr(bpy.data, "scenes", ()):
        editor = getattr(scene, "sequence_editor", None)
        strips = getattr(editor, "strips_all", ()) if editor is not None else ()
        for strip in strips:
            strip_type = str(getattr(strip, "type", "") or "")
            if strip_type not in media_types:
                continue
            candidates: list[str] = []
            raw = str(getattr(strip, "filepath", "") or "")
            if raw:
                candidates.append(raw)
            directory = str(getattr(strip, "directory", "") or "")
            for element in getattr(strip, "elements", ()):
                filename = str(getattr(element, "filename", "") or "")
                if filename:
                    candidates.append(os.path.join(directory, filename))
            sound = getattr(strip, "sound", None)
            sound_path = str(getattr(sound, "filepath", "") or "") if sound is not None else ""
            if sound_path:
                candidates.append(sound_path)
            if not candidates:
                rejected.append({
                    "kind": "sequencer_media",
                    "owner": f"{scene.name}/{getattr(strip, 'name', '<unnamed>')}",
                    "path": "",
                    "reason": "media strip has no file path",
                })
                continue
            for candidate in candidates:
                row = _resolved_file_rejection(
                    bpy,
                    allowed_root,
                    kind="sequencer_media",
                    owner=f"{scene.name}/{getattr(strip, 'name', '<unnamed>')}",
                    raw_path=candidate,
                )
                if row is not None:
                    rejected.append(row)
    return rejected


def _modifier_cache_rejections(bpy: Any, allowed_root: str) -> list[dict[str, Any]]:
    rejected: list[dict[str, Any]] = []
    for obj in getattr(bpy.data, "objects", ()):
        for modifier in getattr(obj, "modifiers", ()):
            modifier_type = str(getattr(modifier, "type", "") or "")
            if modifier_type == "MESH_CACHE":
                raw = str(getattr(modifier, "filepath", "") or "")
                row = _resolved_file_rejection(
                    bpy,
                    allowed_root,
                    kind="mesh_cache_path",
                    owner=f"{obj.name}/{modifier.name}",
                    raw_path=raw,
                )
                if row is not None:
                    rejected.append(row)

            if modifier_type == "NODES":
                bake_directories = [
                    ("bake_directory", str(getattr(modifier, "bake_directory", "") or "")),
                ]
                bake_directories.extend(
                    (
                        f"bakes[{index}].directory",
                        str(getattr(bake, "directory", "") or ""),
                    )
                    for index, bake in enumerate(getattr(modifier, "bakes", ()))
                )
                for field, raw in bake_directories:
                    if not raw:
                        continue
                    row = _resolved_directory_rejection(
                        bpy,
                        allowed_root,
                        kind="geometry_nodes_bake_directory",
                        owner=f"{obj.name}/{modifier.name}/{field}",
                        raw_path=raw,
                    )
                    if row is not None:
                        rejected.append(row)

            if modifier_type == "OCEAN":
                seen_paths: set[str] = set()
                for field in ("filepath", "cache_path", "cache_directory"):
                    raw = str(getattr(modifier, field, "") or "")
                    if not raw or raw in seen_paths:
                        continue
                    seen_paths.add(raw)
                    row = _resolved_directory_rejection(
                        bpy,
                        allowed_root,
                        kind="ocean_cache_path",
                        owner=f"{obj.name}/{modifier.name}/{field}",
                        raw_path=raw,
                    )
                    if row is not None:
                        rejected.append(row)

            domain = getattr(modifier, "domain_settings", None)
            if domain is None:
                continue
            cache_type = str(getattr(domain, "cache_type", "") or "")
            cache_directory = str(getattr(domain, "cache_directory", "") or "")
            if cache_directory and cache_type in {"MODULAR", "FINAL"}:
                rejected.append({
                    "kind": "disk_physics_cache",
                    "owner": f"{obj.name}/{modifier.name}",
                    "cache_type": cache_type,
                    "path": cache_directory,
                })
                continue
            if cache_directory:
                row = _resolved_directory_rejection(
                    bpy,
                    allowed_root,
                    kind=("replay_cache_directory" if cache_type == "REPLAY" else "external_cache_directory"),
                    owner=f"{obj.name}/{modifier.name}",
                    raw_path=cache_directory,
                )
                if row is not None:
                    rejected.append(row)
    return rejected


def collect_safety_rejections(bpy: Any, allowed_root: str) -> list[dict[str, Any]]:
    """Return all structural dependencies rejected by both Location stages."""
    rejected: list[dict[str, Any]] = []
    libraries = sorted(str(library.filepath) for library in getattr(bpy.data, "libraries", ()))
    if libraries:
        rejected.append({"kind": "linked_libraries", "paths": libraries})

    rejected.extend(_collect_external_file_rejections(bpy, allowed_root))
    rejected.extend(_sequencer_file_rejections(bpy, allowed_root))
    rejected.extend(_modifier_cache_rejections(bpy, allowed_root))

    for scene in getattr(bpy.data, "scenes", ()):
        if getattr(scene, "compositing_node_group", None) is not None:
            rejected.append({
                "kind": "compositor_tree",
                "scene": scene.name,
                "node_tree": scene.compositing_node_group.name,
            })

    trees = all_node_trees(bpy)
    for tree in trees:
        for node in getattr(tree, "nodes", ()):
            node_type = str(getattr(node, "bl_idname", type(node).__name__))
            if node_type == "ShaderNodeTexIES" and str(
                getattr(node, "mode", "") or ""
            ).upper() == "EXTERNAL":
                row = _resolved_file_rejection(
                    bpy,
                    allowed_root,
                    kind="ies_file_path",
                    owner=f"{tree.name}/{node.name}",
                    raw_path=str(getattr(node, "filepath", "") or ""),
                )
                if row is not None:
                    rejected.append(row)
            if (
                node_type in _WRITER_TYPES
                or "OutputFile" in node_type
                or "OutputMovie" in node_type
            ):
                rejected.append({
                    "kind": "file_writing_node",
                    "node_tree": tree.name,
                    "node": node.name,
                    "node_type": node_type,
                })
            if node_type.startswith("GeometryNodeImport"):
                rejected.append({
                    "kind": "geometry_node_file_import",
                    "node_tree": tree.name,
                    "node": node.name,
                    "node_type": node_type,
                })
            if node_type == "ShaderNodeScript":
                mode = str(getattr(node, "mode", "EXTERNAL") or "EXTERNAL")
                rejected.append({
                    "kind": "shader_script_node",
                    "node_tree": tree.name,
                    "node": node.name,
                    "node_type": node_type,
                    "mode": mode,
                })

    seen_drivers: set[tuple[int, str, int]] = set()
    for block in _all_id_blocks(bpy):
        animation = getattr(block, "animation_data", None)
        for driver in getattr(animation, "drivers", ()) if animation is not None else ():
            key = (
                _pointer(block) or 0,
                str(getattr(driver, "data_path", "")),
                int(getattr(driver, "array_index", 0)),
            )
            if key in seen_drivers:
                continue
            seen_drivers.add(key)
            rejected.append({
                "kind": "driver",
                "data_block": getattr(block, "name", type(block).__name__),
                "data_path": key[1],
                "array_index": key[2],
            })

    cache_pointers: set[int] = set()
    cache_candidates: list[tuple[str, Any]] = []
    for scene in getattr(bpy.data, "scenes", ()):
        rigidbody = getattr(scene, "rigidbody_world", None)
        if rigidbody is not None:
            cache_candidates.append((scene.name, getattr(rigidbody, "point_cache", None)))
    for obj in getattr(bpy.data, "objects", ()):
        for modifier in getattr(obj, "modifiers", ()):
            cache_candidates.append((f"{obj.name}/{modifier.name}", getattr(modifier, "point_cache", None)))
        for index, particles in enumerate(getattr(obj, "particle_systems", ())):
            cache_candidates.append((f"{obj.name}/particle_system_{index}", getattr(particles, "point_cache", None)))
    for owner, cache in cache_candidates:
        if cache is None:
            continue
        pointer = _pointer(cache)
        if pointer is None or pointer in cache_pointers:
            continue
        cache_pointers.add(pointer)

        cache_name = str(getattr(cache, "name", "") or "")
        use_disk_cache = bool(getattr(cache, "use_disk_cache", False))
        use_external = bool(getattr(cache, "use_external", False))
        if use_disk_cache:
            rejected.append({
                "kind": "disk_physics_cache",
                "owner": owner,
                "name": cache_name or "point_cache",
            })

        path_candidates = [
            ("filepath", str(getattr(cache, "filepath", "") or "")),
        ]
        # PointCache.name is normally a label. Treat it as a path only when it
        # contains path syntax, so a cache label cannot hide an external path.
        if cache_name and (
            os.path.isabs(cache_name)
            or "/" in cache_name
            or "\\" in cache_name
        ):
            path_candidates.append(("name", cache_name))

        has_external_path = False
        for field, raw_path in path_candidates:
            if not raw_path:
                continue
            has_external_path = True
            row = _resolved_directory_rejection(
                bpy,
                allowed_root,
                kind=("external_point_cache_path" if use_external else "point_cache_path"),
                owner=f"{owner}/{field}",
                raw_path=raw_path,
            )
            if row is not None:
                rejected.append(row)

        if use_external and not has_external_path:
            rejected.append({
                "kind": "external_point_cache_path",
                "owner": owner,
                "path": "",
                "reason": "external point cache has no verifiable path",
            })

    for text in getattr(bpy.data, "texts", ()):
        if getattr(text, "use_module", False):
            rejected.append({"kind": "text_block_marked_to_run", "name": text.name})
    return rejected


def material_is_transparent_or_transmissive(material: Any) -> bool:
    """Conservatively identify a material that lets some rendered light through."""
    if material is None:
        return False
    try:
        color = getattr(material, "diffuse_color", None)
        if color is not None and len(color) > 3 and float(color[3]) < 0.999:
            return True
    except (TypeError, ValueError, ReferenceError):
        pass
    if str(getattr(material, "surface_render_method", "") or "").upper() == "BLENDED":
        return True
    if str(getattr(material, "blend_method", "") or "").upper() in {"BLEND", "HASHED"}:
        return True
    if bool(getattr(material, "use_transparency", False)):
        return True
    tree = getattr(material, "node_tree", None)
    if tree is None:
        return False
    trees = [tree]
    seen_trees: set[int] = set()
    index = 0
    while index < len(trees):
        current_tree = trees[index]
        index += 1
        pointer = _pointer(current_tree)
        identity = pointer if pointer is not None else id(current_tree)
        if identity in seen_trees:
            continue
        seen_trees.add(identity)
        for node in getattr(current_tree, "nodes", ()):
            child = getattr(node, "node_tree", None)
            if child is not None:
                child_pointer = _pointer(child)
                child_identity = child_pointer if child_pointer is not None else id(child)
                if child_identity not in seen_trees:
                    trees.append(child)

            kind = str(getattr(node, "bl_idname", ""))
            if kind in {
                "ShaderNodeBsdfTransparent",
                "ShaderNodeBsdfGlass",
                "ShaderNodeBsdfRefraction",
                "ShaderNodeBsdfTranslucent",
            }:
                return True
            if kind == "ShaderNodeBsdfPrincipled":
                for socket_name, threshold in (
                    ("Alpha", 0.999),
                    ("Transmission Weight", 1e-6),
                    ("Transmission", 1e-6),
                ):
                    socket = getattr(getattr(node, "inputs", None), "get", lambda _name: None)(socket_name)
                    if socket is None:
                        continue
                    if bool(getattr(socket, "is_linked", False)):
                        return True
                    try:
                        value = getattr(socket, "default_value", None)
                        if value is None:
                            continue
                        numeric_value = float(value)
                        if socket_name == "Alpha" and numeric_value < threshold:
                            return True
                        if socket_name != "Alpha" and numeric_value > threshold:
                            return True
                    except (TypeError, ValueError, ReferenceError):
                        continue
    return False

