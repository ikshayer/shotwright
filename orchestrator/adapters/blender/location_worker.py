"""Untrusted Location author stage; trusted inspection runs in another process."""

from __future__ import annotations

import json
import os
import random
import sys
import traceback


def _inside(parent: str, child: str) -> bool:
    try:
        return os.path.commonpath((os.path.abspath(parent), os.path.abspath(child))) == os.path.abspath(parent)
    except ValueError:
        return False


def _run(payload_path: str) -> None:
    try:
        with open(payload_path, encoding="utf-8") as stream:
            payload = json.load(stream)
        import bpy

        author_dir = payload["author_dir"]
        script_path = payload["script_path"]
        output_blend = payload["blend_path"]
        temp_dir = payload["temp_dir"]
        if not all(os.path.isabs(value) for value in (author_dir, script_path, output_blend, temp_dir)):
            raise RuntimeError("Location author paths must be absolute")
        if not _inside(author_dir, output_blend) or not _inside(author_dir, temp_dir):
            raise RuntimeError("Location author output and temp paths must stay in its writable folder")
        if not os.path.isdir(temp_dir):
            raise RuntimeError("Location author temp directory is unavailable")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        preferences = bpy.context.preferences.filepaths
        preferences.temporary_directory = temp_dir
        preferences.file_preview_type = "NONE"
        preferences.use_auto_save_temporary_files = False
        if hasattr(preferences, "use_auto_save"):
            preferences.use_auto_save = False
        preferences.save_version = 0
        if preferences.file_preview_type != "NONE" or preferences.use_auto_save_temporary_files:
            raise RuntimeError("Blender thumbnail or autosave output could not be disabled")

        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.scale_length = 1.0
        scene.unit_settings.length_unit = "METERS"
        seed = int(payload["seed"])
        if not 0 <= seed <= 0xFFFFFFFF:
            raise RuntimeError("version-bound build seed is outside uint32 range")
        random.seed(seed)
        if hasattr(scene, "cycles"):
            scene.cycles.seed = seed & 0x7FFFFFFF

        input_dir = payload["input_dir"]
        if not os.path.isabs(input_dir) or not _inside(input_dir, script_path):
            raise RuntimeError("Location build script is outside its read-only input folder")
        if input_dir not in sys.path:
            sys.path.insert(0, input_dir)
        with open(script_path, encoding="utf-8") as source:
            code = source.read()
        namespace = {"__name__": "__main__", "__file__": script_path}
        exec(compile(code, script_path, "exec"), namespace, namespace)

        scene = bpy.context.scene
        if any(obj.type == "CAMERA" for obj in scene.objects) or len(bpy.data.cameras):
            raise RuntimeError("structure build script created a camera; cameras belong to build_scene")
        scene.unit_settings.system = "METRIC"
        scene.unit_settings.scale_length = 1.0
        scene.unit_settings.length_unit = "METERS"
        bpy.context.view_layer.update()
        bpy.ops.file.pack_all()

        # A saved custom render path is ignored downstream, but keeping it local
        # also prevents accidental writes if the author script left a render queued.
        scene.render.filepath = os.path.join(author_dir, "unused-render")
        preferences.file_preview_type = "NONE"
        if preferences.file_preview_type != "NONE":
            raise RuntimeError("Blender thumbnail generation could not be disabled")
        result = bpy.ops.wm.save_as_mainfile(filepath=output_blend, compress=False)
        if "FINISHED" not in result or not os.path.isfile(output_blend):
            raise RuntimeError("Blender did not save the authored structure .blend")
        print("LOCATION_AUTHOR_COMPLETED", flush=True)
    except BaseException:
        print("LOCATION_AUTHOR_TRACEBACK\n" + traceback.format_exc()[-16384:], file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    argv = sys.argv
    try:
        payload = argv[argv.index("--") + 1]
    except (ValueError, IndexError):
        raise SystemExit("expected -- <Location author payload.json>")
    _run(payload)
