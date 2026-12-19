"""Round 1a items A4 (settings compatibility) and B9 (doctor and setup_status agree).

Written from the round 1a brief only. Nothing here launches Blender: the Vulkan probe and the
engine probe are replaced by fakes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from orchestrator.platform import doctor
from orchestrator.platform.settings import (
    Settings,
    SettingsError,
    load_settings,
    parse_settings,
)
from orchestrator.platform.setup import (
    SetupContext,
    dump_settings_toml,
    get_setup_status,
    write_settings_atomically,
)

_LEGACY_SETTINGS = """\
[budget]
gpu_minutes_per_shot = 20.0
retries_per_shot = 3
gpu_minutes_per_episode = 240.0
disk_ceiling_gb = 40.0
per_shot_wall_clock_seconds = 900.0
cut_assembly_wall_clock_seconds = 900.0

[resources]
vram_floor_mb = 1024
throughput_floor_per_second = 0.001
startup_allowance_seconds = 150.0

[location_sandbox]
wall_clock_seconds = 900.0
"""

_REMOVED_KEYS = (
    "throughput_floor_per_second",
    "startup_allowance_seconds",
    "wall_clock_seconds",
    "disk_ceiling_gb",
    "gpu_minutes_per_shot",
    "gpu_minutes_per_episode",
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.toml"
    path.write_text(text, encoding="utf-8")
    return path


# --- A4: legacy keys load -------------------------------------------------------------


def test_a_settings_file_with_every_removed_key_still_loads(tmp_path: Path) -> None:
    settings = load_settings(_write(tmp_path, _LEGACY_SETTINGS), verify_paths=False)
    assert isinstance(settings, Settings)
    assert settings.resources.vram_floor_mb == 1024, "the surviving key in the same table still applies"


@pytest.mark.parametrize(
    "text",
    [
        "[budget]\ngpu_minutes_per_shot = 20.0\n",
        "[budget]\ndisk_ceiling_gb = 40.0\n",
        "[budget]\n",
        "[resources]\nthroughput_floor_per_second = 0.001\n",
        "[resources]\nstartup_allowance_seconds = 150.0\n",
        "[location_sandbox]\nwall_clock_seconds = 900.0\n",
    ],
)
def test_each_removed_key_loads_on_its_own(tmp_path: Path, text: str) -> None:
    load_settings(_write(tmp_path, text), verify_paths=False)


def test_parse_settings_accepts_removed_keys_without_touching_the_filesystem() -> None:
    parse_settings({
        "budget": {"gpu_minutes_per_shot": 5.0, "disk_ceiling_gb": 40.0},
        "resources": {"throughput_floor_per_second": 0.5, "startup_allowance_seconds": 1.0},
        "location_sandbox": {"wall_clock_seconds": 1.0},
    })


def test_removed_keys_leave_no_enforcement_behind(tmp_path: Path) -> None:
    settings = load_settings(_write(tmp_path, _LEGACY_SETTINGS), verify_paths=False)
    dumped = settings.model_dump_json()
    for key in _REMOVED_KEYS:
        assert key not in dumped, key


def test_loading_removed_keys_leaves_a_one_line_deprecation_note(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        load_settings(_write(tmp_path, _LEGACY_SETTINGS), verify_paths=False)
    notes = [record for record in caplog.records if "deprecat" in record.getMessage().lower()]
    assert notes, "a deprecation note must be logged when removed keys are ignored"
    note = notes[0].getMessage()
    assert "\n" not in note.strip(), "the note is a single line"
    assert "throughput_floor_per_second" in note or "budget" in note


def test_a_clean_settings_file_logs_no_deprecation_note(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        load_settings(_write(tmp_path, "hosted_video_tier = 2\n"), verify_paths=False)
    assert not [r for r in caplog.records if "deprecat" in r.getMessage().lower()]


# --- A4: unknown keys are still rejected ----------------------------------------------


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ('api_key = "sk-pasted-by-mistake"\n', "api_key"),
        ("[resources]\nmade_up_threshold = 3\n", "resources.made_up_threshold"),
        ("[location_sandbox]\nmade_up_threshold = 3\n", "location_sandbox.made_up_threshold"),
        ("[nonexistent_section]\nx = 1\n", "nonexistent_section"),
    ],
)
def test_an_unknown_non_legacy_key_is_still_rejected(tmp_path: Path, text: str, key: str) -> None:
    with pytest.raises(SettingsError) as caught:
        load_settings(_write(tmp_path, text), verify_paths=False)
    assert key in {issue.key for issue in caught.value.issues}


def test_an_unknown_key_next_to_legacy_keys_is_still_rejected(tmp_path: Path) -> None:
    text = _LEGACY_SETTINGS + "\n[upload]\nnot_a_real_limit = 1\n"
    with pytest.raises(SettingsError) as caught:
        load_settings(_write(tmp_path, text), verify_paths=False)
    keys = {issue.key for issue in caught.value.issues}
    assert "upload.not_a_real_limit" in keys
    assert not any(key.endswith(removed) for key in keys for removed in _REMOVED_KEYS), (
        "legacy keys must not be reported as errors"
    )


# --- A4: the setup wizard no longer writes them ---------------------------------------


def test_the_wizard_defaults_do_not_write_removed_keys() -> None:
    text = dump_settings_toml(Settings())
    for key in _REMOVED_KEYS:
        assert key not in text, key
    assert "[budget]" not in text


def test_written_settings_round_trip_and_stay_free_of_removed_keys(tmp_path: Path) -> None:
    target = tmp_path / "config" / "settings.toml"
    write_settings_atomically(Settings(project_root=tmp_path / "projects"), target)
    written = target.read_text(encoding="utf-8")
    for key in _REMOVED_KEYS:
        assert key not in written, key
    load_settings(target, verify_paths=False)


def test_rewriting_a_legacy_file_through_the_wizard_drops_the_removed_keys(tmp_path: Path) -> None:
    legacy = load_settings(_write(tmp_path, _LEGACY_SETTINGS), verify_paths=False)
    target = tmp_path / "rewritten.toml"
    write_settings_atomically(legacy, target)
    text = target.read_text(encoding="utf-8")
    for key in _REMOVED_KEYS:
        assert key not in text, key


# --- B9: doctor and setup_status agree about the render device ------------------------

_AMD = {"device_id": "1002/150e/1", "name": "AMD Radeon(TM) 890M Graphics", "tier": "integrated"}
_NVIDIA = {"device_id": "10de/2c05/1", "name": "NVIDIA GeForce RTX 5070 Ti", "tier": "discrete"}


def _probe(adapters: list[dict[str, Any]]) -> dict[str, Any]:
    chosen = next(item for item in adapters if item["tier"] == "discrete")
    return {
        "status": "ok",
        "adapters": adapters,
        "selected_device_id": chosen["device_id"],
        "selected_name": chosen["name"],
        "selected_tier": chosen["tier"],
        "message": "Detected adapters.",
    }


@pytest.fixture
def multi_gpu_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"")
    settings = Settings(project_root=tmp_path / "projects")
    settings.binaries.blender_exe = blender
    assert settings.binaries.blender_vulkan_device is None
    monkeypatch.setattr(doctor, "resolve_executable", lambda _configured: blender)
    monkeypatch.setattr(doctor, "probe_blender_vulkan_adapters", lambda _exe: _probe([_AMD, _NVIDIA]))
    monkeypatch.setattr(
        doctor, "check_blender_binary",
        lambda configured, run_probe=True: doctor._check(
            "binary_blender", "ok", "Blender 5.2.0", path=str(configured)),
    )
    return settings


def _blender_stage(settings: Settings, tmp_path: Path) -> dict[str, Any]:
    status = get_setup_status(settings, repo_root=tmp_path)
    return next(row for row in status["stages"] if row["stage"] == "blender")


def test_unset_device_that_resolves_to_the_discrete_gpu_is_a_warning_everywhere(
    multi_gpu_host: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor, "_check_blender_engine",
        lambda *_a, **_k: doctor._check(
            "blender_render_engine", "ok", "ok", renderer="NVIDIA GeForce RTX 5070 Ti"),
    )
    check = doctor.check_blender_render_device(multi_gpu_host, run_probe=True)
    assert check["status"] == "warning", check
    assert "shotwright setup --stage blender" in check["message"]

    stage = _blender_stage(multi_gpu_host, tmp_path)
    assert stage["status"] != "misconfigured"
    assert "shotwright setup --stage blender" in (stage["next_step"] + stage["reason"])
    rendered = stage.get("render_device")
    if rendered is not None:
        assert rendered["status"] == check["status"]


def test_setup_status_never_calls_the_same_unset_device_ready_with_skipped_while_doctor_blocks(
    multi_gpu_host: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The engine probe cannot confirm what Blender will use, so doctor blocks. setup_status
    # must then not report a clean "ready / skipped (not probed)" for the same host.
    monkeypatch.setattr(
        doctor, "_check_blender_engine",
        lambda *_a, **_k: doctor._check("blender_render_engine", "blocked", "probe failed"),
    )
    doctor_state = doctor.check_blender_render_device(multi_gpu_host, run_probe=True)
    stage = _blender_stage(multi_gpu_host, tmp_path)
    blob = f"{stage['reason']} {stage['next_step']}".lower()
    assert "skipped (not probed)" not in blob
    if doctor_state["status"] == "blocked":
        assert stage["status"] in {"misconfigured", "unverified"}, stage
    assert "shotwright setup --stage blender" in doctor_state["message"]
    assert "shotwright setup --stage blender" in (stage["reason"] + stage["next_step"])


def test_doctor_and_setup_status_give_the_same_remedy_for_an_unset_device(
    multi_gpu_host: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor, "_check_blender_engine",
        lambda *_a, **_k: doctor._check("blender_render_engine", "blocked", "probe failed"),
    )
    remedy = "shotwright setup --stage blender"
    assert remedy in doctor.check_blender_render_device(multi_gpu_host, run_probe=True)["message"]
    assert remedy in doctor.check_blender_render_device(multi_gpu_host, run_probe=False)["message"]
    stage = _blender_stage(multi_gpu_host, tmp_path)
    assert remedy in stage["reason"] + stage["next_step"]


def test_a_pinned_discrete_device_is_ok_in_both(
    multi_gpu_host: Settings, tmp_path: Path,
) -> None:
    multi_gpu_host.binaries.blender_vulkan_device = _NVIDIA["device_id"]
    assert doctor.check_blender_render_device(multi_gpu_host, run_probe=True)["status"] == "ok"
    stage = _blender_stage(multi_gpu_host, tmp_path)
    assert stage["status"] in {"ready", "unverified"}
    assert stage["status"] != "misconfigured"


def test_setup_context_probe_flag_is_honoured_by_the_blender_stage(
    multi_gpu_host: Settings, tmp_path: Path,
) -> None:
    from orchestrator.platform.setup import STAGE_BY_ID

    ctx = SetupContext(settings=multi_gpu_host, repo_root=tmp_path, run_probes=True)
    row = STAGE_BY_ID["blender"].status_fn(multi_gpu_host, ctx).as_dict()
    assert "skipped (not probed)" not in row["reason"].lower()
