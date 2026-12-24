"""Audit batch 1 (B1, B2, B4, B5), written from the fix brief rather than the code.

No Blender, AppContainer or GPU process is started: Blender's ``bpy`` is a small fake
and the AppContainer process handle is a recording fake.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from orchestrator.adapters.blender import appcontainer
from orchestrator.adapters.blender.location_safety import collect_safety_rejections
from orchestrator.platform.errors import JobError


# ---------------------------------------------------------------------------- fake bpy


def _fake_bpy(**collections: Any) -> SimpleNamespace:
    def abspath(raw: str, library: Any = None) -> str:
        return os.path.abspath(raw)

    return SimpleNamespace(
        data=SimpleNamespace(bl_rna=SimpleNamespace(properties=[]), **collections),
        path=SimpleNamespace(abspath=abspath),
    )


def _block(name: str, **fields: Any) -> SimpleNamespace:
    fields.setdefault("packed_file", None)
    return SimpleNamespace(name=name, **fields)


def _mentions(rows: list[dict[str, Any]], needle: str) -> bool:
    return any(needle in str(row.get("path", "")) or needle in str(row.get("owner", ""))
               for row in rows)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "ok.png").write_bytes(b"png")
    (allowed / "ok.ies").write_bytes(b"ies")
    (allowed / "bakes").mkdir()
    (tmp_path / "outside.txt").write_bytes(b"secret")
    (tmp_path / "outside_dir").mkdir()
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(allowed=str(allowed), tmp=tmp_path)


# --------------------------------------------------------------------------------- B1


def test_b1_builtin_font_pseudo_path_is_allowed(world: SimpleNamespace) -> None:
    bpy = _fake_bpy(fonts=[_block("Bfont Regular", filepath="<builtin>")])
    assert collect_safety_rejections(bpy, world.allowed) == []


@pytest.mark.parametrize("raw", ["<x>/../outside.txt", "<builtin>/../outside.txt"])
def test_b1_angle_bracket_prefix_does_not_skip_containment(
    world: SimpleNamespace, raw: str,
) -> None:
    bpy = _fake_bpy(
        fonts=[_block("f", filepath=raw)],
        images=[_block("i", filepath=raw, source="FILE")],
    )
    rows = collect_safety_rejections(bpy, world.allowed)
    assert any(row.get("owner", "").startswith("font:") for row in rows)
    assert any(row.get("owner", "").startswith("image:") for row in rows)


def test_b1_contained_existing_image_is_still_accepted(world: SimpleNamespace) -> None:
    bpy = _fake_bpy(images=[_block("i", filepath=os.path.join(world.allowed, "ok.png"),
                                   source="FILE")])
    assert collect_safety_rejections(bpy, world.allowed) == []


# --------------------------------------------------------------------------------- B2


def _ies_material(filepath: str, mode: str = "EXTERNAL") -> SimpleNamespace:
    node = SimpleNamespace(bl_idname="ShaderNodeTexIES", name="IES", mode=mode,
                           filepath=filepath)
    tree = SimpleNamespace(name="tree", nodes=[node], as_pointer=lambda: 101)
    return SimpleNamespace(name="mat", node_tree=tree, packed_file=None)


def test_b2_external_ies_outside_root_is_rejected(world: SimpleNamespace) -> None:
    outside = str(world.tmp / "outside.txt")
    rows = collect_safety_rejections(_fake_bpy(materials=[_ies_material(outside)]), world.allowed)
    assert _mentions(rows, "outside.txt")


def test_b2_external_ies_inside_root_is_accepted(world: SimpleNamespace) -> None:
    inside = os.path.join(world.allowed, "ok.ies")
    assert collect_safety_rejections(_fake_bpy(materials=[_ies_material(inside)]),
                                     world.allowed) == []


def test_b2_cache_file_layer_outside_root_is_rejected(world: SimpleNamespace) -> None:
    layer = SimpleNamespace(name="layer0", filepath=str(world.tmp / "outside.txt"))
    cache = _block("cache", filepath="", layers=[layer])
    rows = collect_safety_rejections(_fake_bpy(cache_files=[cache]), world.allowed)
    assert _mentions(rows, "outside.txt")


def _object_with(modifier: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(name="obj", modifiers=[modifier])


def test_b2_geometry_nodes_bake_directories_outside_root_are_rejected(
    world: SimpleNamespace,
) -> None:
    outside = str(world.tmp / "outside_dir")
    top = SimpleNamespace(type="NODES", name="gn", bake_directory=outside, bakes=[])
    per_bake = SimpleNamespace(type="NODES", name="gn2", bake_directory="",
                               bakes=[SimpleNamespace(directory=outside)])
    for modifier in (top, per_bake):
        rows = collect_safety_rejections(
            _fake_bpy(objects=[_object_with(modifier)]), world.allowed)
        assert _mentions(rows, "outside_dir"), modifier.name


def test_b2_geometry_nodes_bake_directory_inside_root_is_accepted(
    world: SimpleNamespace,
) -> None:
    inside = os.path.join(world.allowed, "bakes")
    modifier = SimpleNamespace(type="NODES", name="gn", bake_directory=inside, bakes=[])
    assert collect_safety_rejections(
        _fake_bpy(objects=[_object_with(modifier)]), world.allowed) == []


def test_b2_ocean_cache_path_outside_root_is_rejected(world: SimpleNamespace) -> None:
    modifier = SimpleNamespace(type="OCEAN", name="ocean",
                               filepath=str(world.tmp / "outside_dir"))
    rows = collect_safety_rejections(_fake_bpy(objects=[_object_with(modifier)]), world.allowed)
    assert _mentions(rows, "outside_dir")


def test_b2_unc_paths_are_rejected_outright(world: SimpleNamespace) -> None:
    unc_file = "\\\\evil-host\\share\\x.png"
    unc_dir = "\\\\evil-host\\share\\bakes"
    modifier = SimpleNamespace(type="NODES", name="gn", bake_directory=unc_dir, bakes=[])
    bpy = _fake_bpy(
        images=[_block("i", filepath=unc_file, source="FILE")],
        materials=[_ies_material(unc_file)],
        objects=[_object_with(modifier)],
    )
    rows = collect_safety_rejections(bpy, world.allowed)
    assert _mentions([r for r in rows if r.get("owner", "").startswith("image:")], "evil-host")
    assert any("tree/IES" in r.get("owner", "") for r in rows)
    assert any("gn" in r.get("owner", "") for r in rows)


# --------------------------------------------------------------------------------- B4


@pytest.fixture
def profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    local = tmp_path / "LocalAppData"
    profile_dir = local / "Packages" / "shotwright.test.profile"
    profile_dir.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    return profile_dir


def _is_junction_or_link(path: Path) -> bool:
    return path.is_symlink() or bool(
        getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def test_b4_cache_path_that_is_a_file_is_repaired(profile: Path) -> None:
    nvidia = profile / "AC" / "NVIDIA"
    nvidia.parent.mkdir(parents=True)
    nvidia.write_bytes(b"author script wrote a file here")
    cache = appcontainer.prepare_profile_caches(profile.name)
    assert cache.is_dir()
    assert (nvidia / "OptixCache").is_dir() and (nvidia / "ComputeCache").is_dir()


def test_b4_leaf_cache_that_is_a_file_is_repaired(profile: Path) -> None:
    nvidia = profile / "AC" / "NVIDIA"
    nvidia.mkdir(parents=True)
    (nvidia / "ComputeCache").write_bytes(b"x")
    cache = appcontainer.prepare_profile_caches(profile.name)
    assert cache.is_dir()
    assert (nvidia / "OptixCache").is_dir()


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows specific")
def test_b4_junction_cache_is_replaced_without_touching_its_target(
    profile: Path, tmp_path: Path,
) -> None:
    target = tmp_path / "junction-target"
    target.mkdir()
    sentinel = target / "keep.txt"
    sentinel.write_bytes(b"must survive")
    nvidia = profile / "AC" / "NVIDIA"
    nvidia.mkdir(parents=True)
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(nvidia / "ComputeCache"),
                           str(target)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("cannot create a junction here")
    cache = appcontainer.prepare_profile_caches(profile.name)
    assert cache.is_dir() and not _is_junction_or_link(cache)
    assert sentinel.read_bytes() == b"must survive"


def test_b4_oversized_author_leftovers_do_not_persist_into_the_next_build(
    profile: Path,
) -> None:
    compute = profile / "AC" / "NVIDIA" / "ComputeCache"
    compute.mkdir(parents=True)
    junk = compute / "filler.bin"
    junk.write_bytes(b"\0" * (1024 * 1024))
    appcontainer.prepare_profile_caches(profile.name)
    assert not junk.exists()


def test_b4_missing_profile_fails_with_job_error_not_a_stray_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "Packages").mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with pytest.raises(JobError):
        appcontainer.prepare_profile_caches("no-such-profile")


# --------------------------------------------------------------------------------- B5


class _FakeKernel32:
    """Process handle that errors on handle 0 exactly as the real API would.

    The adapter assigns ``argtypes`` onto these callables, so they are plain functions.
    """

    def __init__(self) -> None:
        self.exit_code: int | None = None
        self.closed_handles: list[int] = []
        self.terminated = False

        def get_exit_code(handle: int, ref: Any) -> bool:
            if not handle:
                return False
            ref._obj.value = 259 if self.exit_code is None else self.exit_code
            return True

        def close_handle(handle: int) -> bool:
            self.closed_handles.append(handle)
            return True

        def terminate_process(handle: int, code: int) -> bool:
            if not handle:
                return False
            self.terminated = True
            self.exit_code = code
            return True

        def wait_for_single_object(handle: int, ms: int) -> int:
            return 0 if self.exit_code is not None else 0x102

        self.GetExitCodeProcess = get_exit_code
        self.CloseHandle = close_handle
        self.TerminateProcess = terminate_process
        self.WaitForSingleObject = wait_for_single_object


class _FakeJob:
    def __init__(self, kernel: _FakeKernel32) -> None:
        self.kernel = kernel
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def terminate(self, code: int) -> None:
        self.kernel.exit_code = code
        self.kernel.terminated = True


def _process() -> tuple[appcontainer.AppContainerProcess, _FakeKernel32]:
    kernel = _FakeKernel32()
    process = appcontainer.AppContainerProcess(
        process_handle=4242, job=_FakeJob(kernel), _kernel32=kernel)  # type: ignore[arg-type]
    return process, kernel


def test_b5_poll_after_close_of_a_running_process_does_not_raise() -> None:
    process, kernel = _process()
    process.close()
    assert process.poll() is None  # still running; must not raise "invalid handle"
    kernel.exit_code = 7
    assert process.poll() == 7


def test_b5_process_can_still_be_killed_after_close() -> None:
    process, kernel = _process()
    process.close()
    process.kill()
    assert kernel.terminated
    assert process.poll() is not None


def test_b5_handle_is_released_once_the_closed_process_has_exited() -> None:
    process, kernel = _process()
    process.close()
    kernel.exit_code = 0
    assert process.poll() == 0
    assert kernel.closed_handles == [4242]
    assert process.poll() == 0  # idempotent, no second CloseHandle
    assert kernel.closed_handles == [4242]


def test_b5_close_of_an_exited_process_releases_the_handle() -> None:
    process, kernel = _process()
    kernel.exit_code = 0
    process.close()
    assert kernel.closed_handles == [4242]
