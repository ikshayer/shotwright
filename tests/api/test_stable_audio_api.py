"""HTTP, CLI and MCP contract for Stable Audio (routes of Amendment A1.1).

The validation tests use a capturing runner so they prove a refusal happens *before* a job is
created; the flow tests go through the real JobRunner, persistence and a fake ComfyUI process
(shared harness from tests/adapters/comfyui/test_stable_audio_contract.py).
"""

from __future__ import annotations

import builtins
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orchestrator.api.app import create_app
from orchestrator.domain.entities import Asset, Episode, Project, Shot
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.service.runner import AdapterKind
from orchestrator.store.json_store import ProjectStore
from tests.adapters.comfyui.test_stable_audio_contract import (
    ASSET_LICENSE,
    CKPT_NAME,
    FAKE_CKPT,
    FAKE_TE,
    MODEL_LICENSE,
    PATH,
    PROVIDER,
    TE_NAME,
    _HashSpy,
    audio_harness,  # noqa: F401  (fixture)
)
from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER, operations
from tests.api.test_mcp_adapter import _all_ready_setup_status
from tests.api.test_parity import _cli, _manifest, _runner_and_command

INSPECT_PATH = "/models/stable-audio"
RESERVATIONS = {"required_vram_gb": 6.5, "required_ram_gb": 6.0, "required_disk_gb": 12.0}
SECONDS_BYTES = 44100 * 2 * 3  # the A1.8 pre-check's bytes per second


class CaptureRunner:
    """A submission seam that proves validation precedes job creation."""

    def __init__(self) -> None:
        self.submissions: list[tuple[str, Any]] = []

    def submit(self, project_id: str, request: Any) -> SimpleNamespace:
        self.submissions.append((project_id, request))
        return SimpleNamespace(job_id="audio-job", run_id="job-run", state="queued")


def _settings(tmp_path: Path, **stable: Any) -> Settings:
    upload = stable.pop("upload", None)
    values: dict[str, Any] = {
        "project_root": tmp_path / "projects",
        "stable_audio": {
            "enabled": True, **RESERVATIONS,
            "checkpoint_path": tmp_path / "weights" / "checkpoints" / CKPT_NAME,
            "text_encoder_path": tmp_path / "weights" / "text_encoders" / TE_NAME,
            **stable,
        },
    }
    if upload is not None:
        values["upload"] = upload
    return Settings.model_validate(values)


@pytest.fixture
def capture_api(tmp_path: Path):
    def build(**stable: Any):
        settings = _settings(tmp_path, **stable)
        parent = tmp_path / "projects"
        (parent / "p1").mkdir(parents=True, exist_ok=True)
        runner = CaptureRunner()
        app = create_app(
            settings=settings, token=TOKEN, job_runner=runner,
            setup_status_provider=_all_ready_setup_status,
        )
        root = ProjectRoot(parent / "p1")
        store = ProjectStore(root)
        store.save(Project(project_id="p1", title="Stable Audio contract", output_profile="dvr-2005"), expected_version=0)
        store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
                   expected_version=0)
        store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=10, camera_profile="dvr-2005"))
        client = TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False)
        client.__enter__()
        return client, app, settings, root, runner

    opened: list[TestClient] = []

    def factory(**stable: Any):
        made = build(**stable)
        opened.append(made[0])
        return made

    yield factory
    for client in opened:
        client.__exit__(None, None, None)


def _body(**changes: Any) -> dict[str, Any]:
    return {"expected_version": 1, "prompt": "A dull heavy impact in a corridor", "seconds": 2.0,
            "seed": 421, **changes}


def _post(client: TestClient, body: dict[str, Any], path: str = PATH):
    return client.post(path, json=body, headers={TOKEN_HEADER: TOKEN})


def _snapshot(root: ProjectRoot) -> dict[str, bytes]:
    return {p.relative_to(root.path).as_posix(): p.read_bytes() for p in root.path.rglob("*") if p.is_file()}


# ---------------------------------------------------------------------------------------
# Registry, manifest, MCP
# ---------------------------------------------------------------------------------------


def test_operations_have_the_a1_1_methods_paths_and_mutation_flags(capture_api) -> None:
    _client, app, *_ = capture_api()
    found = {op.name: op for op in operations(app)}
    assert (found["generate_stable_audio"].method, found["generate_stable_audio"].path) == (
        "POST", "/projects/{project_id}/episodes/{episode_id}/shots/{shot_id}/audio/stable-audio")
    assert (found["inspect_stable_audio"].method, found["inspect_stable_audio"].path) == ("GET", INSPECT_PATH)
    assert found["generate_stable_audio"].mutating is True
    assert found["inspect_stable_audio"].mutating is False


def test_generate_stable_audio_is_an_mcp_tool_without_a_caller_asset_id(capture_api) -> None:
    client, app, *_ = capture_api()
    from orchestrator.api import mcp

    assert {"generate_stable_audio", "inspect_stable_audio"} <= {
        str(item.get("name", "")).lower().replace("-", "_") for item in _manifest(app)}
    response = client.get("/tool-manifest", headers={TOKEN_HEADER: TOKEN})
    assert response.status_code == 200, response.text
    tools = {tool["name"]: tool for tool in mcp.tools_from_manifest(response.json())}
    assert "pipeline_inspect_stable_audio" in tools
    schema = tools["pipeline_generate_stable_audio"]["inputSchema"]
    # The MCP bridge carries every JSON body under one "payload" argument (mcp.py _route).
    assert "payload" in schema["required"]
    ref = schema["properties"]["payload"]["$ref"]
    body = schema["$defs"][ref.rsplit("/", 1)[-1]]
    properties = body["properties"]
    assert {"prompt", "seconds", "seed", "expected_version"} <= set(properties)
    assert "asset_id" not in properties, "A1.1: the Asset id is stable-audio-<run_id>, never the caller's"
    assert {"prompt", "seconds", "seed", "expected_version"} <= set(body["required"])


def test_generate_stable_audio_is_registered_as_an_async_adapter_operation() -> None:
    from orchestrator.api.routes import ASYNC_ADAPTER_OPERATIONS

    assert "generate_stable_audio" in ASYNC_ADAPTER_OPERATIONS
    assert "inspect_stable_audio" not in ASYNC_ADAPTER_OPERATIONS


def test_generate_audio_is_a_gpu_sidecar_take_kind_like_indextts2() -> None:
    from orchestrator.service import runner

    kind = AdapterKind.GENERATE_AUDIO
    assert kind.value == "generate_audio"
    assert kind in runner._GPU_KINDS and kind in runner._SIDECAR_KINDS and kind in runner._TAKE_KINDS
    assert AdapterKind.TTS_INDEXTTS2 in runner._GPU_KINDS


# ---------------------------------------------------------------------------------------
# Submission shape
# ---------------------------------------------------------------------------------------


def test_post_returns_202_and_submits_one_composed_adapter_request(capture_api) -> None:
    client, _app, settings, _root, runner = capture_api()
    response = _post(client, _body(negative_prompt="music"))
    assert response.status_code == 202, response.text
    payload = response.json()
    assert set(payload) == {"job_id", "state", "run_id", "asset_id"}
    assert payload["job_id"] == "audio-job" and payload["state"] == "queued"
    assert payload["asset_id"] == f"stable-audio-{payload['run_id']}"

    ((project_id, adapter_request),) = runner.submissions
    assert project_id == "p1"
    assert adapter_request.kind is AdapterKind.GENERATE_AUDIO
    assert adapter_request.record_id == "s1" and adapter_request.record_version == 1
    assert adapter_request.episode_id == "ep1"
    composed = adapter_request.payload["request"]
    assert adapter_request.payload["expected_version"] == 1
    assert composed.run_id == payload["run_id"]
    assert (composed.shot_id, composed.episode_id, composed.shot_version) == ("s1", "ep1", 1)
    assert (composed.prompt, composed.negative_prompt, composed.seed) == (
        "A dull heavy impact in a corridor", "music", 421)
    policy = settings.stable_audio
    assert (adapter_request.required_vram_gb, adapter_request.required_ram_gb,
            adapter_request.required_disk_gb) == (policy.required_vram_gb, policy.required_ram_gb,
                                                  policy.required_disk_gb) == (6.5, 6.0, 12.0)


# ---------------------------------------------------------------------------------------
# Validation: 4xx, no job, no files
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("changes", [
    {"prompt": ""}, {"prompt": "   "}, {"prompt": "x" * 1001}, {"negative_prompt": "x" * 1001},
    {"seconds": 0}, {"seconds": -2.0}, {"seed": -1}, {"seed": 2**31}, {"seed": True}, {"seed": 1.5},
    {"seed": "7"}, {"steps": 0}, {"steps": 51}, {"cfg": -1.0}, {"cfg": 11.0}, {"sampler": "euler"},
    {"expected_version": "1"}, {"expected_version": 1.0}, {"expected_version": True},
    {"asset_id": "mine"}, {"unrecognized": 1},
])
def test_invalid_body_is_422_without_job_or_files(capture_api, changes: dict[str, Any]) -> None:
    client, _app, _settings, root, runner = capture_api()
    before = _snapshot(root)
    response = _post(client, _body(**changes))
    assert response.status_code == 422, (changes, response.text)
    assert runner.submissions == [] and _snapshot(root) == before


@pytest.mark.parametrize("missing", ["prompt", "seconds", "seed", "expected_version"])
def test_required_fields_have_no_silent_defaults(capture_api, missing: str) -> None:
    """A1.2: the seed is explicit; nothing is defaulted for the four required fields."""
    client, _app, _settings, _root, runner = capture_api()
    body = _body()
    del body[missing]
    assert _post(client, body).status_code == 422
    assert runner.submissions == []


@pytest.mark.parametrize("seed", [0, 2**31 - 1])
def test_seed_bounds_are_inclusive(capture_api, seed: int) -> None:
    client, *_rest = capture_api()
    assert _post(client, _body(seed=seed)).status_code == 202


def test_seconds_above_max_seconds_is_refused_before_a_job(capture_api) -> None:
    client, _app, _settings, root, runner = capture_api(max_seconds=10.0)
    before = _snapshot(root)
    response = _post(client, _body(seconds=10.5))
    assert response.status_code == 422, response.text
    assert "10" in response.text, "the refusal should name the limit"
    assert runner.submissions == [] and _snapshot(root) == before
    assert _post(client, _body(seconds=10.0)).status_code == 202


def test_pre_check_refuses_a_clip_that_cannot_fit_max_audio_bytes(capture_api) -> None:
    """A1.8: seconds x 44100 x 2 x 3 + 1 KiB must be <= upload.max_audio_bytes, inclusively."""
    exact = SECONDS_BYTES + 1024
    client, _app, _settings, root, runner = capture_api(upload={"max_audio_bytes": exact - 1})
    before = _snapshot(root)
    response = _post(client, _body(seconds=1.0))
    assert response.status_code == 422, response.text
    assert runner.submissions == [] and _snapshot(root) == before


def test_pre_check_accepts_exactly_the_limit(capture_api) -> None:
    client, _app, _settings, _root, runner = capture_api(upload={"max_audio_bytes": SECONDS_BYTES + 1024})
    assert _post(client, _body(seconds=1.0)).status_code == 202
    assert len(runner.submissions) == 1


def test_stale_shot_token_is_409_without_job_or_files(capture_api) -> None:
    client, _app, _settings, root, runner = capture_api()
    before = _snapshot(root)
    response = _post(client, _body(expected_version=99))
    assert response.status_code == 409, response.text
    assert runner.submissions == [] and _snapshot(root) == before


def test_unknown_shot_is_404_and_unknown_project_is_not_a_job(capture_api) -> None:
    client, _app, _settings, _root, runner = capture_api()
    missing_shot = _post(client, _body(), PATH.replace("/s1/", "/nope/"))
    assert missing_shot.status_code == 404, missing_shot.text
    missing_project = _post(client, _body(), PATH.replace("/p1/", "/ghost/"))
    assert missing_project.status_code in {404, 422}, missing_project.text
    assert runner.submissions == []


def test_disabled_stable_audio_refuses_and_names_its_section(capture_api) -> None:
    """ASSUMPTION: by analogy with TTS, a disabled engine is a 503/422 naming [stable_audio]."""
    client, _app, settings, root, runner = capture_api()
    settings.stable_audio.enabled = False
    before = _snapshot(root)
    response = _post(client, _body())
    assert response.status_code in {422, 503}, response.text
    assert "stable_audio" in response.text.lower().replace("-", "_").replace(" ", "_"), response.text
    assert runner.submissions == [] and _snapshot(root) == before


# ---------------------------------------------------------------------------------------
# The real 202 job flow
# ---------------------------------------------------------------------------------------


def test_job_flow_registers_the_asset_and_survives_reopening(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    response = h.post()
    assert response.status_code == 202, response.text
    payload = response.json()
    assert set(payload) == {"job_id", "state", "run_id", "asset_id"}
    assert payload["asset_id"] == f"stable-audio-{payload['run_id']}"
    job = h.env.runner.wait("p1", payload["job_id"])
    assert job.state == "completed", (job.error_kind, job.error_message)
    assert job.run_id == payload["run_id"]

    reopened = ProjectStore(ProjectRoot(h.project_path))
    asset = reopened.load(Asset, payload["asset_id"])
    assert (asset.type, asset.generated, asset.provider) == ("audio", True, PROVIDER)
    assert asset.license == ASSET_LICENSE and asset.model_or_voice_license == MODEL_LICENSE
    assert asset.reuse_scope == "project"
    data = reopened._root.resolve(asset.file_path).read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    assert hashlib.sha256(data).hexdigest() == asset.checksum


# ---------------------------------------------------------------------------------------
# inspect_stable_audio: presence and size only, never a hash
# ---------------------------------------------------------------------------------------


def _bools_under(node: Any, pattern: str) -> list[bool]:
    found: list[bool] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, bool) and re.search(pattern, str(key), re.IGNORECASE):
                found.append(value)
            found.extend(_bools_under(value, pattern))
    elif isinstance(node, list):
        for value in node:
            found.extend(_bools_under(value, pattern))
    return found


def _walk(node: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                found.append(v)
            found.extend(_walk(v, key))
    elif isinstance(node, list):
        for v in node:
            found.extend(_walk(v, key))
    return found


def test_inspect_reports_readiness_from_stat_alone(audio_harness, monkeypatch) -> None:
    """ASSUMPTION: the report names its booleans with 'present', 'size', 'match' or 'ready'."""
    h = audio_harness(max_seconds=17.0)
    weight_names = {CKPT_NAME, TE_NAME}
    touched: list[str] = []
    original_open = Path.open
    original_builtin_open = builtins.open

    def recording_open(self: Path, *args: Any, **kwargs: Any):
        if self.name in weight_names:
            touched.append(f"Path.open({self.name})")
        return original_open(self, *args, **kwargs)

    def recording_builtin_open(file: Any, *args: Any, **kwargs: Any):
        if Path(str(file)).name in weight_names:
            touched.append(f"open({file})")
        return original_builtin_open(file, *args, **kwargs)

    def no_process(*_args: Any, **_kwargs: Any):
        pytest.fail("inspect_stable_audio started a subprocess")

    monkeypatch.setattr(Path, "open", recording_open)
    monkeypatch.setattr(builtins, "open", recording_builtin_open)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    spies = [_HashSpy(monkeypatch, FAKE_CKPT), _HashSpy(monkeypatch, FAKE_TE)]
    response = h.client.get(INSPECT_PATH)
    assert response.status_code == 200, response.text

    payload = response.json()
    assert touched == [], f"the weights were opened: {touched}"
    assert not any(spy.fed for spy in spies), "inspect_stable_audio hashed a weight file"
    assert True in _walk(payload, "enabled")
    assert 17.0 in _walk(payload, "max_seconds"), "configured limits are part of the report"
    ready = _bools_under(payload, r"present|size|match|ready")
    assert ready and all(ready), payload


@pytest.mark.parametrize("fault", [{"missing": "checkpoint"}, {"missing": "text_encoder"}, {"size_delta": 1}])
def test_inspect_flags_a_missing_or_wrong_sized_weight(audio_harness, fault: dict[str, Any]) -> None:
    h = audio_harness(**fault)
    response = h.client.get(INSPECT_PATH)
    assert response.status_code == 200, response.text
    flags = _bools_under(response.json(), r"present|size|match|ready")
    assert flags and not all(flags), response.json()


def test_inspect_when_disabled_still_answers_and_says_so(capture_api) -> None:
    client, _app, settings, _root, _runner = capture_api()
    settings.stable_audio.enabled = False
    response = client.get(INSPECT_PATH)
    assert response.status_code == 200, response.text
    assert False in _walk(response.json(), "enabled")


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def test_cli_rejects_no_wait_for_a_locally_owned_job() -> None:
    runner, cli = _runner_and_command(_cli())
    result = runner.invoke(cli, [
        "generate-stable-audio", "--project-id", "missing", "--episode-id", "missing",
        "--shot-id", "missing", "--no-wait", "--data", json.dumps(_body()),
    ])
    assert result.exit_code != 0
    assert "wait" in result.output.lower()
    assert "stable audio" in result.output.lower(), "the locally-owned job label is 'Stable Audio'"
    assert "not found" not in result.output.lower()


def test_cli_is_registered_as_async_and_locally_owned() -> None:
    from orchestrator.api import cli as cli_module

    assert cli_module._LOCALLY_OWNED_JOBS["generate_stable_audio"] == "Stable Audio"


def test_cli_wait_result_includes_run_and_asset_ids(audio_harness, monkeypatch) -> None:
    from orchestrator.api import cli as cli_module

    h = audio_harness(flac_seconds=2.0)
    original_context = cli_module.OperationContext

    def context(*args: Any, **kwargs: Any):
        kwargs["job_runner"] = h.env.runner
        return original_context(*args, **kwargs)

    monkeypatch.setattr(cli_module, "OperationContext", context)
    runner, cli = _runner_and_command(_cli())
    result = runner.invoke(cli, [
        "generate-stable-audio", "--project-id", "p1", "--episode-id", "ep1", "--shot-id", "s1",
        "--data", json.dumps(_body()), "--json",
    ], obj={"settings": h.settings})
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    rows = list(_mappings(payload))
    run_ids = [row["run_id"] for row in rows if isinstance(row.get("run_id"), str)]
    asset_ids = [row["asset_id"] for row in rows if isinstance(row.get("asset_id"), str)]
    assert run_ids and asset_ids, payload
    assert asset_ids[0] == f"stable-audio-{run_ids[0]}"
    assert h.env.store.load(Asset, asset_ids[0]).license == ASSET_LICENSE


def _mappings(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _mappings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _mappings(child)
