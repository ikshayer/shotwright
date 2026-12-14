"""Shared discovery for operator-managed model runtime directories."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

RuntimeStage = Literal["minimax_h3", "qwen_review", "indextts2"]

# Historical locations stay on the creator machine because its Windows environments
# contain absolute paths. Keep every legacy spike path in this single table.
LEGACY_RUNTIME_PATHS: dict[RuntimeStage, str] = {
    "minimax_h3": "spikes/22_minimax_h3_workflows/_work",
    "qwen_review": "spikes/23_joint_av_analyzer/_work",
    "indextts2": "spikes/05_voice/_work/index-tts",
}

def default_repository_root() -> Path:
    """Return the repository root containing the installed orchestrator package."""
    return Path(__file__).resolve().parents[2]


_DEFAULT_REPO_ROOT = default_repository_root()


def default_runtimes_root() -> Path:
    """Return the per-user root for runtimes installed or pointed to by an operator."""
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
        return (base / "Shotwright" / "runtimes").expanduser().resolve(strict=False)

    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg_data_home).expanduser() if xdg_data_home else Path.home() / ".local" / "share"
    return (base / "shotwright" / "runtimes").resolve(strict=False)


def resolve_runtime_directory(
    stage: RuntimeStage,
    configured: Path | str | None = None,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Resolve one stage runtime using explicit, user-default, then legacy precedence.

    An explicit setting is authoritative, including when its directory is missing, so
    status can report the exact operator-selected path instead of silently switching.
    With no setting, the user runtime path wins when it already exists; otherwise an
    existing historical directory is used for backwards compatibility. If neither
    exists, return the user runtime path as the missing-path target.
    """
    if stage not in LEGACY_RUNTIME_PATHS:
        raise ValueError(f"unknown runtime stage: {stage!r}")
    if configured is not None:
        return Path(configured).expanduser().resolve(strict=False)

    default_path = (default_runtimes_root() / stage).resolve(strict=False)
    if default_path.is_dir():
        return default_path

    repository = (repo_root or _DEFAULT_REPO_ROOT).expanduser().resolve(strict=False)
    legacy_path = (repository / LEGACY_RUNTIME_PATHS[stage]).resolve(strict=False)
    if legacy_path.is_dir():
        return legacy_path
    return default_path
