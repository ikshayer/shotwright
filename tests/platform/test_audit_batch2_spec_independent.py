"""Audit batch 2 setup findings T1, T2, T3, from the brief only."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from orchestrator.platform import doctor
from orchestrator.platform import setup as setup_mod
from orchestrator.platform.settings import Settings, check_paths_exist
from tests.platform.test_setup import _isolate_env, _isolated_settings
from tests.platform.test_setup_installs_independent import (  # noqa: F401
    SECRET,
    World,
    accept_all,
    env,
    pick_item,
    world,
)


# --- T1: ambient model roots are rejected, not half-honoured ---------------------------


def test_t1_model_roots_rejected_with_a_clear_message(tmp_path: Path) -> None:
    with pytest.raises(ValidationError) as info:
        Settings(project_root=tmp_path, models={"model_roots": [tmp_path]})
    assert "model_roots" in str(info.value)


def test_t1_extra_model_paths_file_rejected(tmp_path: Path) -> None:
    yaml = tmp_path / "extra_model_paths.yaml"
    yaml.write_text("a: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError) as info:
        Settings(project_root=tmp_path, models={"extra_model_paths_file": yaml})
    assert "extra_model_paths_file" in str(info.value)


def test_t1_defaults_stay_valid_and_report_no_path_issues(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path)
    assert settings.models.model_roots == []
    assert settings.models.extra_model_paths_file is None
    assert not [i for i in check_paths_exist(settings) if i.field.startswith("models")]


# --- T2: never overwrite a user's existing file at an explicit path ---------------------


def test_t2_existing_non_matching_file_at_explicit_path_is_left_alone(env, world) -> None:  # noqa: F811
    ckpt, enc = pick_item(env, "stable_audio", 0), pick_item(env, "stable_audio", 1)
    ckpt_path = world.base / "elsewhere" / "a" / ckpt.name
    enc_path = world.base / "elsewhere" / "b" / enc.name
    ckpt_path.parent.mkdir(parents=True)
    users_file = b"the user's own, different file"
    ckpt_path.write_bytes(users_file)
    world.write_settings(stable_audio={"checkpoint_path": ckpt_path, "text_encoder_path": enc_path})
    world.serve("stable_audio")
    env.monkeypatch.setenv("HF_TOKEN", SECRET)

    result = world.cli(["stable_audio"], accept=accept_all("stable_audio"))

    assert ckpt_path.read_bytes() == users_file, "the user's file was overwritten"
    assert ckpt.data != users_file
    assert result.exit_code != 0 or ckpt.name in result.output


# --- T3: setup_status readiness -------------------------------------------------------


def _freesound_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client_id: str) -> dict:
    _isolate_env(monkeypatch, tmp_path)
    token_file = tmp_path / "home" / "fs" / "freesound_token.json"
    token_file.parent.mkdir(parents=True)
    token_file.write_text(
        '{"schema_version": 1, "access_token": "a", "refresh_token": "r", '
        '"expires_at": 2000000000.0, "scope": "read"}',
        encoding="utf-8",
    )
    monkeypatch.setenv("FS_ID", client_id)
    monkeypatch.setenv("FS_SECRET", "secret")
    settings = _isolated_settings(
        tmp_path,
        credentials={"freesound_client_id": "FS_ID", "freesound_client_secret": "FS_SECRET"},
        freesound={"enabled": True, "api_terms_basis": "non_commercial", "token_file": token_file},
    )
    status = setup_mod.get_setup_status(settings, repo_root=tmp_path)
    return next(row for row in status["stages"] if row["stage"] == "freesound")


def test_t3_populated_freesound_env_vars_are_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _freesound_status(tmp_path, monkeypatch, "cid")["status"] == "ready"


def test_t3_empty_freesound_env_var_counts_as_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = _freesound_status(tmp_path, monkeypatch, "   ")
    assert row["status"] != "ready"


def test_t3_truncated_image_weight_is_blocked(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path, image_models={"weights_dir": tmp_path / "weights"})
    pins = doctor.PROFILES[settings.image_models.default_profile].pins
    sized = [pin for pin in pins if pin.bytes]
    assert sized, "fixture assumption: the default profile pins byte sizes"
    for pin in pins:
        path = settings.image_models.weights_dir / pin.category / pin.file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"truncated")
    check = doctor.check_pinned_image_weights(settings)
    assert check["status"] == "blocked"
    assert all(not row["size_matches"] for key, row in check["pins"].items()
               if any(f"{p.category}/{p.file_name}" == key for p in sized))


def test_t3_wrong_blender_version_is_not_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_env(monkeypatch, tmp_path)
    fake = tmp_path / "blender.exe"
    fake.write_bytes(b"")
    settings = _isolated_settings(tmp_path, binaries={"blender_exe": fake})
    status = setup_mod.get_setup_status(settings, repo_root=tmp_path)
    row = next(r for r in status["stages"] if r["stage"] == "blender")
    assert row["status"] != "ready"
