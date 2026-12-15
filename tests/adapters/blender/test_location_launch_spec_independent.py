"""Independent spec tests: no Blender argv carries --tempdir, and compose.py is importable-clean."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

import pytest

from orchestrator.adapters.blender import runner as blender_runner

_ORCHESTRATOR = Path(__file__).resolve().parents[3] / "orchestrator"


def test_no_source_file_builds_a_tempdir_argument() -> None:
    offenders = [
        path.relative_to(_ORCHESTRATOR).as_posix()
        for path in _ORCHESTRATOR.rglob("*.py")
        if "--tempdir" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], (
        "Blender's temp directory is set through its preferences API in the worker, never "
        f"by --tempdir; found it in {offenders}"
    )


@pytest.mark.parametrize("vulkan_device", [None, "0"])
def test_build_command_never_contains_tempdir(tmp_path: Path, vulkan_device: str | None) -> None:
    argv = blender_runner.build_command(
        tmp_path / "blender.exe", tmp_path / "script.py", tmp_path / "plan.json",
        vulkan_device=vulkan_device,
    )
    assert not [item for item in argv if "tempdir" in item.lower()]
    assert "--factory-startup" in argv and "--disable-autoexec" in argv


def test_compose_module_has_no_undefined_global_names() -> None:
    """Every global a function in compose.py reads must be imported, defined or a builtin.

    A missing ``import math`` made every compose_render_request raise NameError at runtime.
    """
    source = (_ORCHESTRATOR / "service" / "compose.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    defined: set[str] = set(dir(builtins))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if not isinstance(node, ast.ClassDef):
                args = node.args
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
                    if arg is not None:
                        defined.add(arg.arg)
        elif isinstance(node, ast.Lambda):
            defined.update(arg.arg for arg in node.args.args)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
    undefined = sorted({
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id not in defined
    })
    assert undefined == [], f"compose.py reads names it never defines or imports: {undefined}"
