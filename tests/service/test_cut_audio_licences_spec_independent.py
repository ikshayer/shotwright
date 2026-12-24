"""Cut-assembly audio licences, written from the round-B guidance spec (item 6).

Spec: generated Stable Audio takes (licence ``Stability-AI-Community-License-output``) and
Freesound CC-BY-3.0 sounds must be usable in a cut; CC-BY-3.0 requires attribution like
CC-BY-4.0; unknown or non-commercial licences stay rejected; the publication rule the
audio-sources contract states for Stable Audio (a creator decision) still applies;
procedural stems get the same answer from cut assembly and from credits.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from orchestrator.adapters.timeline.runner import TimelineAssemblyResult
from orchestrator.domain.entities import (
    Asset,
    GenerationRun,
    PostProfile,
    PostProfileEncode,
    PostProfileOverlay,
    Shot,
)
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError
from orchestrator.service.credits import collect_credits_for_shots
from orchestrator.service.timeline import assemble_episode, compose_timeline
from tests.adapters.comfyui.test_stable_audio_contract import (
    audio_harness,  # noqa: F401  (fixture)
)
from tests.service.test_episode_audio_contract import _wav
from tests.service.test_timeline_assembly_contract import _EPISODE_ID, _fixture

FONT = Path(__file__).resolve().parents[1] / "fixtures" / "fonts" / "DejaVuSansMono.ttf"
STABLE = "Stability-AI-Community-License-output"
BY3_URL = "https://creativecommons.org/licenses/by/3.0/"
BY4_URL = "https://creativecommons.org/licenses/by/4.0/"


class _AudioAwareFakeEncoder:
    """Records the stems handed to the encoder and writes a placeholder cut.

    The licence gate runs before encoding, so the command builder is not needed here.
    """

    def __init__(self, root: ProjectRoot) -> None:
        self.root = root
        self.audio_sources: tuple[str, ...] = ()

    def run(self, **kwargs: Any) -> TimelineAssemblyResult:
        self.audio_sources = tuple(kwargs.get("audio_sources", ()))
        output = b"fake cut"
        self.root.write_bytes(kwargs["output_relative"], output)
        return TimelineAssemblyResult(
            relative_path=kwargs["output_relative"], log_path=kwargs["log_relative"],
            content_sha256=hashlib.sha256(output).hexdigest(),
            ffmpeg_identity="fixture-build", argv=("ffmpeg",),
        )


@pytest.fixture
def tmp_path() -> Path:
    relative = f"_work/cut-audio-licence-tests/{uuid.uuid4().hex}"
    return ProjectRoot(Path.cwd()).make_dir(relative)


def _delivery() -> PostProfile:
    # CC-BY credit cards need a project-local delivery font.
    return PostProfile(
        name="delivery-with-font", semver="1.0.0",
        overlay=PostProfileOverlay(
            camera_id="CAM 01", clock_epoch=1131984000, fontsize=16,
            font_relative="assets/fonts/overlay.ttf",
        ),
        encode=PostProfileEncode(preset="fast", crf=24, pix_fmt="yuv420p", threads=1),
    )


def _project(tmp_path: Path) -> dict[str, Any]:
    if not FONT.is_file():
        pytest.skip(f"fixture font absent: {FONT}")
    fixture = _fixture(tmp_path, delivery_profile=_delivery())
    fixture["root"].write_bytes("assets/fonts/overlay.ttf", FONT.read_bytes())
    fixture["encoder"] = _AudioAwareFakeEncoder(fixture["root"])
    return fixture


def _register(fixture: dict[str, Any], asset_id: str, **changes: Any) -> Asset:
    relative = f"assets/audio/{asset_id}.wav"
    data = _wav()
    fixture["root"].write_bytes(relative, data)
    values: dict[str, Any] = {
        "asset_id": asset_id, "type": "audio", "generated": False,
        "license": "CC0-1.0", "reuse_scope": "project", "file_path": relative,
        "checksum": hashlib.sha256(data).hexdigest(),
    }
    asset = Asset(**(values | changes))
    fixture["store"].save(asset, expected_version=0)
    return asset


def _assemble(fixture: dict[str, Any], asset: Asset) -> Any:
    store = fixture["store"]
    timeline = compose_timeline(
        store, episode_id=_EPISODE_ID, audio_tracks=[asset.file_path],
    )
    return assemble_episode(
        store, fixture["encoder"], episode_id=_EPISODE_ID, timeline=timeline,
        output_id="licence-cut",
    )


def _credit_manifest(fixture: dict[str, Any], receipt: Any) -> dict[str, Any]:
    assert receipt.credit_manifest_path, "cut with licensed audio wrote no credit manifest"
    return json.loads(fixture["root"].resolve(receipt.credit_manifest_path).read_text("utf-8"))


def _stable_audio(asset_id: str = "stable-take", **changes: Any) -> dict[str, Any]:
    """Fields a look-alike registration would claim (not backed by a real generation)."""
    return {
        "generated": True, "license": STABLE, "provider": "stable-audio-3-medium",
        "model_or_voice_license":
            "Stability AI Community License (Stable Audio 3 Medium, revision 75aad88)",
    } | changes


def _genuine_take(audio_harness: Any, fixture: dict[str, Any]) -> Asset:
    """Produce a Stable Audio take through the real service path (fake ComfyUI backend).

    The service registers the Asset and its completed GenerationRun in the harness project;
    both records and the WAV are then carried unchanged into the cut project.
    """
    h = audio_harness(flac_seconds=2.0)
    payload, job = h.submit()
    assert job.state == "completed", (job.state, job.error_kind, job.error_message)
    asset = h.env.store.load(Asset, payload["asset_id"])
    run = h.env.store.load(GenerationRun, payload["run_id"])
    wav = h.env.root.resolve(asset.file_path).read_bytes()
    fixture["root"].write_bytes(asset.file_path, wav)
    fixture["store"].save(run, expected_version=0)
    fixture["store"].save(asset, expected_version=0)
    return asset


def test_stable_audio_take_assembles_and_is_credited(tmp_path: Path, audio_harness) -> None:
    fixture = _project(ProjectRoot(tmp_path).make_dir("cut"))
    asset = _genuine_take(audio_harness, fixture)
    receipt = _assemble(fixture, asset)
    manifest = _credit_manifest(fixture, receipt)
    entries = {row["asset_id"]: row for row in manifest["entries"]}
    assert asset.asset_id in entries, f"Stable Audio take missing from credits: {manifest}"
    text = manifest["plain_text"].lower()
    assert "stable audio" in text, f"no Stable Audio credit line: {manifest['plain_text']!r}"
    assert "stability" in text


def test_stable_audio_keeps_its_creator_decision_publication_rule(
    tmp_path: Path, audio_harness,
) -> None:
    # AUDIO_SOURCES_CONTRACT: generated audio stays a publication blocker until the creator
    # records a rights decision. Assembly is allowed; the blocker must remain visible.
    fixture = _project(ProjectRoot(tmp_path).make_dir("cut"))
    asset = _genuine_take(audio_harness, fixture)
    manifest = _credit_manifest(fixture, _assemble(fixture, asset))
    assert any(asset.asset_id in blocker for blocker in manifest["publication_blockers"]), (
        f"the contract's publication rule disappeared: {manifest['publication_blockers']}"
    )


def test_look_alike_stable_audio_asset_is_refused_for_a_cut(tmp_path: Path) -> None:
    # Declaring generated=True and the Stable Audio licence is not provenance: no Shotwright
    # generation receipt backs this registration.
    fixture = _project(tmp_path)
    asset = _register(fixture, "look-alike", **_stable_audio())
    with pytest.raises(JobError):
        _assemble(fixture, asset)


def test_genuine_take_whose_wav_was_altered_after_registration_is_refused(
    tmp_path: Path, audio_harness,
) -> None:
    fixture = _project(ProjectRoot(tmp_path).make_dir("cut"))
    asset = _genuine_take(audio_harness, fixture)
    original = fixture["root"].resolve(asset.file_path).read_bytes()
    altered = bytearray(original)
    altered[-1] ^= 0xFF
    fixture["root"].write_bytes(asset.file_path, bytes(altered))
    with pytest.raises(JobError):
        _assemble(fixture, asset)


def test_publication_blockers_reach_the_credits_listing_and_the_api_results(
    tmp_path: Path, audio_harness,
) -> None:
    from fastapi.testclient import TestClient

    from orchestrator.api.app import create_app
    from orchestrator.platform.settings import Settings
    from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER

    parent = ProjectRoot(tmp_path).make_dir("projects")
    project_dir = ProjectRoot(parent).make_dir("project-1")
    fixture = _project(project_dir)
    asset = _genuine_take(audio_harness, fixture)
    receipt = _assemble(fixture, asset)  # persists the Timeline carrying the audio track

    class _Job:
        job_id, state = "job-1", "queued"

    class _Runner:
        def submit(self, project_id: str, request: Any) -> _Job:
            return _Job()

    settings = Settings(project_root=parent)
    app = create_app(settings=settings, token=TOKEN, job_runner=_Runner())
    headers = {TOKEN_HEADER: TOKEN}
    with TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False) as client:
        listed = client.get(
            f"/projects/project-1/episodes/{_EPISODE_ID}/credits", headers=headers)
        assert listed.status_code == 200, listed.text
        assert any(asset.asset_id in b for b in listed.json()["publication_blockers"]), listed.text

        submitted = client.post(
            f"/projects/project-1/episodes/{_EPISODE_ID}/cut/assemble",
            json={"audio_tracks": [asset.file_path]}, headers=headers)
        assert submitted.status_code in {200, 202}, submitted.text
        assert any(asset.asset_id in b for b in submitted.json()["publication_blockers"]), (
            f"assemble_cut result hides the blocker: {submitted.text}"
        )

    # Export reads the blockers back from the immutable cut receipt it publishes.
    from orchestrator.service.credits import cut_publication_blockers

    assert any(
        asset.asset_id in b for b in cut_publication_blockers(fixture["store"], receipt)
    ), "the blockers bound to the cut receipt (what export reports) lost the Stable Audio take"


def test_generated_model_asset_with_unverified_licence_is_still_a_cut_blocker(
    tmp_path: Path,
) -> None:
    # TRELLIS meshes and MatFuse materials keep their previous cut behaviour: the new
    # Stable Audio allowance does not extend to other generated asset types.
    from orchestrator.service.credits import collect_cut_credits_and_blockers

    fixture = _project(tmp_path)
    store = fixture["store"]
    data = b"glTF fixture bytes"
    fixture["root"].write_bytes("assets/models/mesh-1/mesh.glb", data)
    store.save(Asset(
        asset_id="mesh-1", type="model", generated=True, provider="comfyui-trellis2",
        license="unverified-generated-output", reuse_scope="project",
        file_path="assets/models/mesh-1/mesh.glb",
        checksum=hashlib.sha256(data).hexdigest(),
    ), expected_version=0)
    shot = store.load(Shot, "shot-dvr", episode_id=_EPISODE_ID)
    shot = shot.model_copy(update={"asset_ids": ["mesh-1"]})
    _credits, cut_blockers = collect_cut_credits_and_blockers(store, [shot])
    assert any("mesh-1" in blocker for blocker in cut_blockers), cut_blockers


@pytest.mark.parametrize("spelling", ["CC-BY-3.0", "CCBY3.0", "CC BY 3.0"])
def test_cc_by_3_freesound_sound_assembles_with_attribution_like_cc_by_4(
    tmp_path: Path, spelling: str,
) -> None:
    fixture = _project(tmp_path)
    attribution = (
        '"Rain" by rainman (https://freesound.org/people/rainman/sounds/1/), '
        "licensed under CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)"
    )
    asset = _register(
        fixture, "by3", license=spelling, provider="freesound", attribution=attribution,
        source_url="https://freesound.org/people/rainman/sounds/1/",
    )
    manifest = _credit_manifest(fixture, _assemble(fixture, asset))
    entry = next(row for row in manifest["entries"] if row["asset_id"] == "by3")
    assert entry["publication_required"] is True
    assert entry["attribution"] == attribution
    assert entry["license_url"] == BY3_URL, "CC-BY-3.0 must not be given the 4.0 URL"
    assert attribution in manifest["plain_text"]
    assert manifest["publication_blockers"] == []
    assert manifest["generated_cards"], "CC-BY-3.0 needs a credit card like CC-BY-4.0"


def test_cc_by_3_without_attribution_is_refused_like_cc_by_4(tmp_path: Path) -> None:
    for number, license_name in enumerate(("CC-BY-4.0", "CC-BY-3.0")):
        fixture = _project(ProjectRoot(tmp_path).make_dir(f"p{number}"))
        asset = _register(
            fixture, "no-attr", license=license_name, provider="freesound", attribution="",
            source_url="https://freesound.org/people/x/sounds/2/",
        )
        with pytest.raises(JobError):
            _assemble(fixture, asset)


@pytest.mark.parametrize("license_name", [
    "CC-BY-NC-3.0", "CC-BY-NC-4.0", "CC-BY-SA-4.0", "sampling+", "unknown", "All rights reserved",
])
def test_unknown_or_noncommercial_audio_licence_is_still_rejected(
    tmp_path: Path, license_name: str,
) -> None:
    fixture = _project(tmp_path)
    asset = _register(fixture, "bad", license=license_name, provider="freesound",
                      attribution="x", source_url="https://freesound.org/s/3/")
    with pytest.raises(JobError) as caught:
        _assemble(fixture, asset)
    assert "licen" in str(caught.value).lower()


def test_non_generated_stable_audio_licence_string_is_not_a_free_pass(tmp_path: Path) -> None:
    # Only genuinely generated output carries that licence; a downloaded file claiming it
    # must not slip past the licence gate.
    fixture = _project(tmp_path)
    asset = _register(fixture, "fake-stable", license=STABLE, generated=False,
                      provider="freesound")
    with pytest.raises(JobError):
        _assemble(fixture, asset)


@pytest.mark.parametrize("license_name", ["procedural", "synthetic"])
def test_procedural_stem_gets_the_same_answer_from_cut_assembly_and_credits(
    tmp_path: Path, license_name: str,
) -> None:
    fixture = _project(tmp_path)
    store = fixture["store"]
    asset = _register(fixture, "proc", generated=True, license=license_name,
                      provider="shotwright")

    # Cut assembly decision.
    cut_accepts = True
    try:
        _assemble(fixture, asset)
    except JobError:
        cut_accepts = False

    # Credits decision for the same asset referenced as a shot audio ref.
    shot = store.load(Shot, "shot-dvr", episode_id=_EPISODE_ID)
    shot = shot.model_copy(update={"audio_refs": [asset.file_path]})
    credits_accept = True
    try:
        credits = collect_credits_for_shots(store, [shot])
    except JobError:
        credits_accept = False
        credits = {"publication_blockers": []}
    credits_flag_as_unrecognised = any(
        "unrecognized" in blocker.lower() or "unrecognised" in blocker.lower()
        for blocker in credits["publication_blockers"]
    )
    assert cut_accepts == (credits_accept and not credits_flag_as_unrecognised), (
        f"cut assembly accepts={cut_accepts} but credits accept={credits_accept}, "
        f"unrecognised={credits_flag_as_unrecognised}: {credits['publication_blockers']}"
    )
    assert cut_accepts, "a procedural stem is still a usable (if discouraged) cut stem"
