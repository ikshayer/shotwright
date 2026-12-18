"""Ownership markers and contained cleanup for adapter-local runtime directories."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import psutil

from orchestrator.jobs.lease import (
    current_process_identity,
    process_creation_time,
    process_identity_status,
)
from orchestrator.jobs.process_lifetime import process_in_kill_on_close_job
from orchestrator.platform.containment import ContainmentError, ProjectRoot

RUNTIME_OWNER_FILE = ".shotwright-runtime-owner.json"
_PROCESS_RUNTIME_PREFIXES = ("trellis-", "comfyui-")


def record_runtime_owner(
    root: ProjectRoot,
    runtime_relative: str,
    *,
    worker_state: str | None = None,
    worker_pid: int | None = None,
) -> None:
    """Record the orchestrator and optional adapter child through ProjectRoot."""
    runtime = root.resolve(runtime_relative)
    if not runtime.is_dir() or _is_link_or_reparse(runtime):
        raise ContainmentError(runtime_relative, "runtime directory must be a contained real directory")
    marker_relative = f"{runtime_relative}/{RUNTIME_OWNER_FILE}"
    marker_lexical = root.path / marker_relative
    if marker_lexical.is_symlink():
        raise ContainmentError(marker_relative, "runtime ownership marker must not be a symlink")

    owner_pid, owner_create_time = current_process_identity()
    previous: dict[str, Any] | None = None
    if marker_lexical.exists():
        try:
            loaded = json.loads(root.read_text(marker_relative, encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ContainmentError(marker_relative, f"runtime ownership marker is unreadable: {exc}") from exc
        if (not isinstance(loaded, dict)
                or loaded.get("owner_pid") != owner_pid
                or loaded.get("owner_create_time") != owner_create_time):
            raise ContainmentError(marker_relative, "runtime directory is owned by a different process")
        previous = loaded
    if worker_state is None:
        worker_state = str(previous.get("worker_state", "unknown")) if previous else "not_started"
        if previous is not None and worker_pid is None:
            worker_pid = previous.get("worker_pid")
    if worker_state in {"not_started", "stopped", "starting"}:
        worker_pid = None
    try:
        worker_create_time = process_creation_time(worker_pid) if worker_pid is not None else None
    except (psutil.Error, OSError, ValueError):
        # A fake/test child or a child that exited between Popen and inspection has
        # unknown identity. Keep its runtime ambiguous during cleanup; never guess.
        worker_create_time = None
    record: dict[str, Any] = {
        "schema_version": 1,
        "owner_pid": owner_pid,
        "owner_create_time": owner_create_time,
        "owner_kill_on_close": process_in_kill_on_close_job(),
        "worker_state": worker_state,
        "worker_pid": worker_pid,
        "worker_create_time": worker_create_time or (
            previous.get("worker_create_time") if previous and worker_state == "running" else None
        ),
    }
    root.write_text(marker_relative, json.dumps(record, sort_keys=True) + "\n")


def cleanup_orphan_runtimes(root: ProjectRoot) -> dict[str, list[dict[str, str]]]:
    """Delete marked runtime trees only after every recorded process is proven dead."""
    removed: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    runtime_root = root.path / "runtime"
    if _is_link_or_reparse(runtime_root):
        return {
            "removed": removed,
            "skipped": [{"path": "runtime", "reason": "runtime root is a symlink or junction"}],
        }
    if not runtime_root.exists():
        return {"removed": removed, "skipped": skipped}
    try:
        contained_runtime_root = root.resolve("runtime")
    except ContainmentError as exc:
        return {"removed": removed, "skipped": [{"path": "runtime", "reason": str(exc)}]}
    if _is_link_or_reparse(contained_runtime_root):
        return {
            "removed": removed,
            "skipped": [{"path": "runtime", "reason": "runtime root is a symlink or junction"}],
        }

    for candidate in sorted(contained_runtime_root.iterdir(), key=lambda path: path.name.casefold()):
        if not candidate.name.startswith(_PROCESS_RUNTIME_PREFIXES):
            continue
        relative = f"runtime/{candidate.name}"
        if _is_link_or_reparse(candidate):
            skipped.append({"path": relative, "reason": "runtime directory is a symlink or junction"})
            continue
        try:
            status, reason = _runtime_owner_status(root, relative)
            if status != "dead":
                skipped.append({"path": relative, "reason": reason})
                continue
            remove_contained_tree(root, relative)
            removed.append({"path": relative, "reason": "all recorded owners are dead"})
        except (OSError, ContainmentError, ValueError) as exc:
            skipped.append({"path": relative, "reason": f"cleanup failed safely: {type(exc).__name__}: {exc}"})
    return {"removed": removed, "skipped": skipped}


def remove_contained_tree(root: ProjectRoot, relative: str) -> None:
    """Remove a project-local tree without following links or Windows reparse points."""
    target = root.resolve(relative)
    lexical = root.path / relative
    if _is_link_or_reparse(lexical):
        raise ContainmentError(relative, "refusing to recursively remove a symlink or junction")
    if not target.exists():
        return
    root_path = root.path.resolve(strict=True)
    if not _is_within(root_path, target.resolve(strict=True)):
        raise ContainmentError(relative, "runtime directory resolved outside the project")
    _remove_tree(root, target, root_path)
    os.rmdir(target)


def _runtime_owner_status(root: ProjectRoot, relative: str) -> tuple[str, str]:
    marker_relative = f"{relative}/{RUNTIME_OWNER_FILE}"
    marker_path = root.path / marker_relative
    if not marker_path.is_file() or _is_link_or_reparse(marker_path):
        return "ambiguous", "runtime has no safe ownership marker"
    try:
        marker = json.loads(root.read_text(marker_relative, encoding="utf-8"))
    except (OSError, ValueError, ContainmentError) as exc:
        return "ambiguous", f"runtime ownership marker could not be read: {type(exc).__name__}: {exc}"
    if not isinstance(marker, dict) or marker.get("schema_version") != 1:
        return "ambiguous", "runtime ownership marker has an unsupported shape"

    owner = process_identity_status(marker.get("owner_pid"), marker.get("owner_create_time"))
    if owner == "alive":
        return "live", "owning orchestrator process is alive"
    if owner == "ambiguous":
        return "ambiguous", "owning orchestrator identity is unknown"

    worker_state = marker.get("worker_state")
    # This fact is written before the worker's Popen. All current worker launches use
    # ordinary process creation flags, so a descendant in this job cannot break away.
    # Closing the dead owner's last Job Object handle therefore proves even a
    # pre-Popen "starting" marker has no live worker behind it.
    # A recorded worker that is still verifiably alive outranks that inference.
    if (worker_state == "running"
            and process_identity_status(marker.get("worker_pid"), marker.get("worker_create_time")) == "alive"):
        return "live", "adapter worker process is alive"
    if marker.get("owner_kill_on_close") is True and worker_state in {"starting", "running"}:
        return "dead", "dead orchestrator's kill-on-close Job Object terminated its worker"
    if worker_state in {"not_started", "stopped"}:
        return "dead", "orchestrator and adapter worker are stopped"
    if worker_state == "running":
        worker = process_identity_status(marker.get("worker_pid"), marker.get("worker_create_time"))
        if worker == "dead":
            return "dead", "orchestrator and adapter worker are dead"
        if worker == "alive":
            return "live", "adapter worker process is alive"
        return "ambiguous", "adapter worker identity is unknown"
    return "ambiguous", "adapter worker state is unknown"


def _remove_tree(root: ProjectRoot, directory: Path, project_root: Path) -> None:
    """Delete entries via their contained parent; reparse points are leaves."""
    with os.scandir(directory) as iterator:
        entries = list(iterator)
    # Remove the ownership marker last so a partial removal failure keeps the
    # runtime directory identifiable for subsequent orphan cleanup passes.
    entries.sort(key=lambda item: (item.name == RUNTIME_OWNER_FILE, item.name))
    for entry in entries:
        child = Path(entry.path)
        relative = child.relative_to(root.path).as_posix()
        if _is_link_or_reparse(child):
            # Resolve and validate the parent, but never resolve the link target.
            root.resolve(child.parent.relative_to(root.path).as_posix())
            if entry.is_dir(follow_symlinks=False):
                os.rmdir(child)
            else:
                os.unlink(child)
            continue
        if entry.is_dir(follow_symlinks=False):
            contained = root.resolve(relative)
            if not _is_within(project_root, contained.resolve(strict=True)):
                raise ContainmentError(relative, "runtime child resolved outside the project")
            _remove_tree(root, contained, project_root)
            os.rmdir(contained)
        else:
            contained = root.resolve(relative)
            if not _is_within(project_root, contained.resolve(strict=True)):
                raise ContainmentError(relative, "runtime file resolved outside the project")
            contained.unlink()


def _is_link_or_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(info, "st_file_attributes", 0) & reparse)


def _is_within(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False
