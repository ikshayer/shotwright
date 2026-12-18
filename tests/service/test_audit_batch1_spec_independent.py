"""Audit batch 1 service-level findings (A2 cancel bound, G1, S4), written from the brief."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time

import pytest

from orchestrator.adapters.agy.runner import AgyRunner
from orchestrator.domain.entities import Episode, Project, Shot, ShotOutputKind
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.platform.worker_env import scrub_worker_environment
from orchestrator.store.json_store import ProjectStore

from .test_adapter_integration import _render_payloads, _shot  # noqa: F401  (autouse fixture)

# --------------------------------------------------------------------------------- A2


def test_a2_cancel_with_a_wait_bound_returns_current_state_instead_of_waiting(env) -> None:
    _shot(env.store)
    job = env.runner.submit("p1", env.request())
    drain = threading.Thread(target=env.runner.drain, daemon=True)
    drain.start()
    assert env.adapter.entered.wait(2)  # adapter is blocked mid-run
    try:
        started = time.monotonic()
        result = env.runner.cancel("p1", job.job_id, wait_timeout=0.3)
        elapsed = time.monotonic() - started
        assert elapsed < 5.0, "cancel waited far beyond its bound"
        assert result.job_id == job.job_id
        assert result.state not in {"succeeded", "completed"}
    finally:
        env.adapter.release.set()
        drain.join(5)
    assert not drain.is_alive()


# --------------------------------------------------------------------------------- G1


def test_g1_configured_credential_names_are_scrubbed_even_without_secret_words() -> None:
    environment = {
        "MY_ODD_PROVIDER_VAR": "s3cr3t",
        "SHOTWRIGHT_TOKEN": "tok",
        "SKETCHFAB_API_TOKEN": "x",
        "PYTHONPATH": "/inject",
        "PATH": "/usr/bin",
        "TEMP": "/tmp",
    }
    clean = scrub_worker_environment(environment, sensitive_names=["MY_ODD_PROVIDER_VAR"])
    assert "MY_ODD_PROVIDER_VAR" not in clean
    assert "SHOTWRIGHT_TOKEN" not in clean
    assert "SKETCHFAB_API_TOKEN" not in clean
    assert "PYTHONPATH" not in clean
    assert clean["PATH"] == "/usr/bin" and clean["TEMP"] == "/tmp"


def test_g1_sensitive_name_matching_ignores_case() -> None:
    clean = scrub_worker_environment({"Mixed_Case_Name": "v"}, sensitive_names=["MIXED_CASE_NAME"])
    assert clean == {}


def test_g1_a_worker_stage_may_explicitly_keep_a_download_token() -> None:
    clean = scrub_worker_environment(
        {"HF_TOKEN": "hf", "SHOTWRIGHT_TOKEN": "tok"}, allow_sensitive=["HF_TOKEN"])
    assert clean == {"HF_TOKEN": "hf"}


def test_g1_agy_worker_launch_does_not_inherit_credentials(
    tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHOTWRIGHT_TOKEN", "leak-me-not")
    monkeypatch.setenv("CUSTOM_PROVIDER_SECRET_NAME", "leak-me-not")
    monkeypatch.setenv("SHOTWRIGHT_HARMLESS", "kept")
    settings = Settings(project_root=tmp_path)
    settings.credentials["custom"] = "CUSTOM_PROVIDER_SECRET_NAME"
    runner = AgyRunner(ProjectRoot(tmp_path), settings)
    outcome = runner.backend.run(
        [sys.executable, "-c", "import os, json; print(json.dumps(sorted(os.environ)))"],
        cwd=tmp_path, stdin_text="x", timeout_sec=60,
    )
    assert outcome.exit_code == 0, outcome.stderr
    names = json.loads(outcome.stdout.strip().splitlines()[-1])
    assert "SHOTWRIGHT_TOKEN" not in names
    assert "CUSTOM_PROVIDER_SECRET_NAME" not in names
    assert "SHOTWRIGHT_HARMLESS" in names


# --------------------------------------------------------------------------------- S4


@pytest.fixture
def external_master_project(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("real ffmpeg and ffprobe required")
    root = ProjectRoot(tmp_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="S4", output_profile="dvr-2005"), expected_version=0)
    store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30,
                       shot_ids=["s1"]), expected_version=0)
    store.create(Shot(shot_id="s1", episode_id="ep1", camera_profile="cam1", duration_sec=1))
    video = subprocess.run(
        [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x48:r=24", "-t", "1",
         "-c:v", "mpeg4", "-f", "matroska", "pipe:1"], capture_output=True, check=True).stdout
    root.write_bytes("incoming/master.mkv", video)
    root.write_bytes("incoming/source.blend", b"BLENDER-v305fixture")
    return root, store, ffmpeg


def _register(project, rights_basis: str):
    from orchestrator.service.master_import import MasterImportBody, register_external_master

    root, store, ffmpeg = project
    body = MasterImportBody(
        expected_version=0, shot_version=1, video_path="incoming/master.mkv",
        video_sha256=hashlib.sha256(root.read_bytes("incoming/master.mkv")).hexdigest(),
        source_scene_path="incoming/source.blend",
        source_scene_sha256=hashlib.sha256(root.read_bytes("incoming/source.blend")).hexdigest(),
        blender_version="5.2.0", rights_basis=rights_basis)
    receipt, _ = register_external_master(
        store, episode_id="ep1", shot_id="s1", body=body, ffmpeg_exe=ffmpeg)
    assert receipt.kind == ShotOutputKind.MASTER
    return receipt


def _blockers_mentioning_master(credits: dict) -> list[str]:
    return [b for b in credits["publication_blockers"] if "master" in b.lower()]


def test_s4_uncleared_external_master_is_a_publication_blocker_and_basis_is_listed(
    external_master_project,
) -> None:
    from orchestrator.service.credits import collect_episode_credits

    receipt = _register(external_master_project, "Creator owns the scene and footage")
    credits = collect_episode_credits(external_master_project[1], episode_id="ep1")
    assert _blockers_mentioning_master(credits), credits["publication_blockers"]
    rendered = json.dumps(credits)
    assert "Creator owns the scene and footage" in rendered
    assert receipt.output_id in rendered


def test_s4_cleared_basis_does_not_block_and_is_still_recorded(external_master_project) -> None:
    from orchestrator.service.credits import collect_episode_credits

    _register(external_master_project, "cleared: signed release from the scene author, 2026-12-01")
    credits = collect_episode_credits(external_master_project[1], episode_id="ep1")
    assert _blockers_mentioning_master(credits) == []
    assert "signed release from the scene author" in json.dumps(credits)


@pytest.mark.parametrize("basis", ["cleared:", "cleared: ", "Cleared: yes", "not cleared: x",
                                    "I think it is cleared"])
def test_s4_only_an_explicit_cleared_prefix_with_evidence_clears_the_master(
    external_master_project, basis: str,
) -> None:
    from orchestrator.service.credits import collect_episode_credits

    _register(external_master_project, basis)
    credits = collect_episode_credits(external_master_project[1], episode_id="ep1")
    assert _blockers_mentioning_master(credits), basis
