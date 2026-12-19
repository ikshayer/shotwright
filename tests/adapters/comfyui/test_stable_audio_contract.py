"""Stable Audio 3 Medium on ComfyUI: graph, request, pins, fake process and receipt contract.

Written from orchestrator/adapters/AUDIO_SOURCES_CONTRACT.md only (Amendment 1 wins), never
from the implementation. Nothing here touches a network, a GPU, a real ComfyUI process or
real weights:

* weights are tiny files in ``tmp_path`` whose size and SHA-256 are swapped into whichever
  profile constant carries the contract's pin digests;
* the owned process is ``FakePopen`` and the HTTP transport is a fake that writes a real
  FLAC (made with FFmpeg at run time) where ``SaveAudio`` would, so FLAC -> WAV runs for real.

The harness is deliberately shared: the service, API and CLI tests import it so they
exercise the very same adapter rather than a second fake of it.

Where the contract is silent, the assumption a test encodes is named in its docstring or in
a ``# ASSUMPTION`` comment; the author's report lists them all.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import hashlib
import importlib
import json
import math
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from orchestrator.platform.errors import JobError, JobErrorKind
from tests.adapters.comfyui.test_runner_contract import (
    FakePopen,
    FakeTransport,
    _cap_retry_sleep,  # noqa: F401  (autouse fixture, re-exported so the sleep cap applies here)
)

DATA = Path(__file__).parent / "data" / "stable_audio_object_info_0_44_0.json"

CKPT_NAME = "stable_audio_3_medium.safetensors"
TE_NAME = "t5gemma_b_b_ul2.safetensors"
#: Contract section 1 pins. These exact digests are how the harness finds the profile constants.
CKPT_SHA = "48d9c65e290e7bcd5194e0633bfc2424a59ee9683f5c2d58762d997b7d8ce0b5"
CKPT_BYTES = 9_222_116_660
TE_SHA = "1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e"
TE_BYTES = 1_187_264_003
FAKE_CKPT = b"fake stable audio 3 medium checkpoint bytes"
FAKE_TE = b"fake t5gemma text encoder bytes"

#: Contract section 5, verbatim.
ASSET_LICENSE = "Stability-AI-Community-License-output"
MODEL_LICENSE = "Stability AI Community License (Stable Audio 3 Medium, revision 75aad88)"
PROVIDER = "stable-audio-3-medium"
TOOL = "comfyui-stable-audio"

PATH = "/projects/p1/episodes/ep1/shots/s1/audio/stable-audio"
RECEIPT_FILES = ("workflow.json", "object-info.json", "metadata.json")


# ---------------------------------------------------------------------------------------
# object_info and request helpers
# ---------------------------------------------------------------------------------------


def object_info() -> dict[str, Any]:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _audio_workflow():
    return importlib.import_module("orchestrator.adapters.comfyui.audio_workflow")


_VALID_DEFAULTS: dict[str, Any] = {
    "run_id": "run1", "shot_id": "s1", "episode_id": "ep1", "shot_version": 1,
    "prompt": "A dull heavy impact in a concrete corridor", "seconds": 2.0, "seed": 421,
}
#: ASSUMPTION: Amendment A1.1 removed the caller's asset_id and the ==0 expected_version from
#: the composed request. If the implementation kept either, these defaults let the rest of
#: the tests still reach what they are about; the contract tests below report the difference.
_LEGACY_FIELDS: dict[str, Any] = {"asset_id": "stable-audio-run1", "expected_version": 0}


@functools.cache
def _base_values() -> tuple[tuple[str, Any], ...]:
    model = _audio_workflow().StableAudioRequest
    values = dict(_VALID_DEFAULTS)
    for _ in range(3):
        try:
            model(**values)
            return tuple(values.items())
        except ValidationError as exc:
            missing = {err["loc"][0] for err in exc.errors() if err["type"] == "missing"}
            if not missing or not missing <= set(_LEGACY_FIELDS):
                raise
            values.update({name: _LEGACY_FIELDS[name] for name in missing})
    raise AssertionError("could not build a valid StableAudioRequest from the contract fields")


def request_values(**changes: Any) -> dict[str, Any]:
    return {**dict(_base_values()), **changes}


def make_request(**changes: Any):
    return _audio_workflow().StableAudioRequest(**request_values(**changes))


def nodes(graph: dict[str, Any], class_type: str) -> list[tuple[str, dict[str, Any]]]:
    return [(key, node) for key, node in graph.items() if node["class_type"] == class_type]


def only(graph: dict[str, Any], class_type: str) -> tuple[str, dict[str, Any]]:
    found = nodes(graph, class_type)
    assert len(found) == 1, f"expected exactly one {class_type}, got {len(found)}"
    return found[0]


def build(request: Any = None, info: dict[str, Any] | None = None, *, prefix: str = "attempt/audio") -> dict:
    return _audio_workflow().build_audio_workflow(
        request or make_request(), object_info() if info is None else info, output_prefix=prefix)


# ---------------------------------------------------------------------------------------
# A real FLAC and a tiny RIFF reader (the reader is independent of the implementation)
# ---------------------------------------------------------------------------------------


@functools.cache
def flac_bytes(seconds: float) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("FFmpeg is not on PATH; the FLAC -> WAV conversion cannot run for real")
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "tone.flac"
        subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i",
             f"sine=frequency=440:sample_rate=44100:duration={seconds}",
             "-ac", "2", "-c:a", "flac", str(out)],
            check=True, timeout=60)
        return out.read_bytes()


def wav_info(path: Path) -> dict[str, int]:
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE", "not RIFF/WAVE"
    assert int.from_bytes(data[4:8], "little") == len(data) - 8, "RIFF size does not match file length"
    info: dict[str, int] = {}
    offset = 12
    while offset + 8 <= len(data):
        chunk, size = data[offset:offset + 4], int.from_bytes(data[offset + 4:offset + 8], "little")
        body = data[offset + 8:offset + 8 + size]
        if chunk == b"fmt ":
            info.update(tag=int.from_bytes(body[0:2], "little"), channels=int.from_bytes(body[2:4], "little"),
                        rate=int.from_bytes(body[4:8], "little"), bits=int.from_bytes(body[14:16], "little"))
        elif chunk == b"data":
            info["data_bytes"] = size
        offset += 8 + size + (size & 1)
    info["frames"] = info["data_bytes"] // (info["channels"] * info["bits"] // 8)
    return info


# ---------------------------------------------------------------------------------------
# Pin patching: swap the contract's digests for the fake files' own
# ---------------------------------------------------------------------------------------


def _swap(obj: Any, table: dict[str, tuple[str, int]]) -> Any:
    """Rebuild ``obj`` with every pin carrying a contract digest replaced; same object if none."""
    if isinstance(obj, BaseModel):
        sha = getattr(obj, "sha256", None)
        if isinstance(sha, str) and sha in table:
            new_sha, size = table[sha]
            update: dict[str, Any] = {"sha256": new_sha}
            if "bytes" in type(obj).model_fields:
                update["bytes"] = size
            return obj.model_copy(update=update)
        changed = {name: new for name in type(obj).model_fields
                   if (new := _swap(getattr(obj, name), table)) is not getattr(obj, name)}
        return obj.model_copy(update=changed) if changed else obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changed = {f.name: new for f in dataclasses.fields(obj)
                   if (new := _swap(getattr(obj, f.name), table)) is not getattr(obj, f.name)}
        return dataclasses.replace(obj, **changed) if changed else obj
    if isinstance(obj, (tuple, list)):
        items = [_swap(item, table) for item in obj]
        if all(new is old for new, old in zip(items, obj, strict=True)):
            return obj
        return type(obj)(items) if isinstance(obj, list) or type(obj) is tuple else tuple(items)
    if isinstance(obj, (dict, MappingProxyType)):
        items = {key: _swap(value, table) for key, value in obj.items()}
        if all(items[key] is obj[key] for key in items):
            return obj
        return MappingProxyType(items) if isinstance(obj, MappingProxyType) else items
    return obj


def patch_pins(monkeypatch: pytest.MonkeyPatch, table: dict[str, tuple[str, int]]) -> int:
    """Replace the pins wherever a module-level constant holds them; returns how many were patched.

    ASSUMPTION: the audio pins are module-level constants (as the image pins are in
    profiles.py). The contract does not name the constant, so it is found by its digest.
    """
    for name in ("orchestrator.adapters.comfyui.profiles", "orchestrator.adapters.comfyui.audio_runner",
                 "orchestrator.adapters.comfyui.audio_workflow"):
        importlib.import_module(name)
    patched = 0
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("orchestrator.") or module is None:
            continue
        for attr, value in list(vars(module).items()):
            if attr.startswith("__") or isinstance(value, type) or callable(value) or isinstance(value, type(sys)):
                continue
            new = _swap(value, table)
            if new is not value:
                monkeypatch.setattr(module, attr, new)
                patched += 1
    assert patched, "no module-level constant carries the contract's Stable Audio pin digests"
    return patched


# ---------------------------------------------------------------------------------------
# The fake ComfyUI transport
# ---------------------------------------------------------------------------------------


class AudioTransport(FakeTransport):
    """FakeTransport with audio nodes in /object_info and a SaveAudio that writes a real FLAC."""

    def __init__(self, root: Any, popen: FakePopen, *, mode: str, info: dict[str, Any],
                 flac_seconds: float | None) -> None:
        super().__init__(root, popen, mode=mode)
        self.info, self.flac_seconds = info, flac_seconds
        self.graph: dict[str, Any] | None = None
        self.saver_id = ""
        self.output_name = ""
        self.output_subfolder = ""

    def request(self, method: str, path: str, payload: dict[str, object] | None = None,
                *, timeout: float = 5.0) -> dict[str, object]:
        if method == "GET" and path == "/object_info":
            self.calls.append((method, path, payload, timeout))
            return copy.deepcopy(self.info)
        if method == "POST" and path == "/prompt":
            return self._prompt(payload, timeout)
        if method == "GET" and path.startswith("/history/"):
            self.calls.append((method, path, payload, timeout))
            return self._history(path.rsplit("/", 1)[-1])
        return super().request(method, path, payload, timeout=timeout)

    def _write(self, subfolder: str, filename: str, data: bytes) -> None:
        target = self.popen.output_dir / subfolder / filename
        self.root.write_bytes(target.relative_to(self.root.path).as_posix(), data)

    def _prompt(self, payload: dict[str, object] | None, timeout: float) -> dict[str, object]:
        assert payload is not None
        self.calls.append(("POST", "/prompt", payload, timeout))
        graph = payload["prompt"]
        self.graph = graph  # type: ignore[assignment]
        self.saver_id, saver = next((key, node) for key, node in graph.items()  # type: ignore[union-attr]
                                    if node["class_type"] in ("SaveAudio", "SaveAudioAdvanced"))
        prefix = Path(str(saver["inputs"]["filename_prefix"]))
        self.output_name = prefix.name
        self.output_subfolder = "" if prefix.parent == Path(".") else prefix.parent.as_posix()
        seconds = next(node["inputs"]["seconds"] for node in graph.values()  # type: ignore[union-attr]
                       if node["class_type"] == "EmptyLatentAudio")
        self.prompt_count += 1
        self.active_prompt_id = f"prompt-{self.prompt_count}"
        self.submitted.set()
        good = flac_bytes(self.flac_seconds if self.flac_seconds is not None else float(seconds))
        stem = self.output_name
        if self.mode == "invalid_flac":
            self._write(self.output_subfolder, f"{stem}_00001.flac", b"this is not a flac stream")
        elif self.mode == "zero_flac":
            self._write(self.output_subfolder, f"{stem}_00001.flac", b"")
        elif self.mode == "bad_name":
            self._write(self.output_subfolder, f"{stem}_001.flac", good)
        elif self.mode == "bad_extension":
            self._write(self.output_subfolder, f"{stem}_00001.wav", good)
        elif self.mode != "hold":
            self._write(self.output_subfolder, f"{stem}_00001.flac", good)
            if self.mode == "two_outputs":
                self._write(self.output_subfolder, f"{stem}_00002.flac", good)
        return {"prompt_id": self.active_prompt_id}

    def _history(self, prompt_id: str) -> dict[str, object]:
        if self.mode == "hold" or not self.history_available:
            return {}
        name, sub = self.output_name, self.output_subfolder
        row = {"filename": f"{name}_00001.flac", "subfolder": sub, "type": "output"}
        if self.mode == "foreign_path":
            row = {"filename": "..\\..\\outside.flac", "subfolder": "", "type": "output"}
        elif self.mode == "absolute_path":
            row = {"filename": "C:\\outside.flac", "subfolder": "", "type": "output"}
        elif self.mode == "ads_path":
            row = {"filename": f"{name}_00001.flac:stream", "subfolder": sub, "type": "output"}
        elif self.mode == "bad_subfolder":
            row = {**row, "subfolder": "../../outside"}
        elif self.mode == "other_subfolder":
            row = {**row, "subfolder": "another-attempt/audio"}
        elif self.mode == "wrong_type":
            row = {**row, "type": "temp"}
        elif self.mode == "bad_name":
            row = {**row, "filename": f"{name}_001.flac"}
        elif self.mode == "bad_extension":
            row = {**row, "filename": f"{name}_00001.wav"}
        if self.mode == "cuda_error":
            error = {"exception_message": "CUDA error: out of memory"}
            return {prompt_id: {"status": {"status_str": "error", "completed": False,
                                           "messages": [["execution_error", error]]}, "outputs": {}}}
        rows = [row]
        if self.mode == "two_outputs":
            rows.append({**row, "filename": f"{name}_00002.flac"})
        elif self.mode == "no_outputs":
            rows = []
        status = {"status_str": "success", "completed": True}
        outputs: dict[str, Any] = {} if self.mode == "missing_output_node" else {self.saver_id: {"audio": rows}}
        return {prompt_id: {"status": status, "outputs": outputs}}


# ---------------------------------------------------------------------------------------
# The harness: real JobRunner + real adapter + fake process/transport
# ---------------------------------------------------------------------------------------


@dataclasses.dataclass
class Harness:
    env: Any
    backend: Any
    popen: FakePopen
    transport: AudioTransport
    captured: dict[str, Any]
    client: Any
    settings: Any
    parent: Path
    project_path: Path
    weights: dict[str, Path]
    lease_states: list[bool]

    def post(self, **overrides: Any):
        from tests.api.conftest import TOKEN, TOKEN_HEADER
        body = {"expected_version": 1, "prompt": "A dull heavy impact in a concrete corridor",
                "seconds": 2.0, "seed": 421, **overrides}
        return self.client.post(PATH, json=body, headers={TOKEN_HEADER: TOKEN})

    def submit(self, **overrides: Any) -> tuple[dict[str, Any], Any]:
        response = self.post(**overrides)
        assert response.status_code == 202, response.text
        payload = response.json()
        return payload, self.env.runner.wait("p1", payload["job_id"])

    def prompts(self) -> list[Any]:
        return [call for call in self.transport.calls if call[1] == "/prompt"]

    def launched(self) -> bool:
        return bool(self.popen.calls)

    def run_files(self, result: Any) -> Path:
        # A3.2: like the image runner, retained files live in the attempt directory.
        return self.env.root.resolve(f"{result.run_dir}/attempt-0001")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def audio_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """Factory fixture: ``audio_harness(mode=..., ...)`` returns a wired ``Harness``."""
    stack = contextlib.ExitStack()
    request.addfinalizer(stack.close)
    built: list[Harness] = []

    def factory(*, mode: str = "success", flac_seconds: float | None = None,
                max_audio_bytes: int | None = None, max_seconds: float | None = None,
                execution_timeout: float | None = None, info_edit: Any = None,
                missing: str | None = None, size_delta: int = 0, wrong_hash: str | None = None,
                model_roots: list[Path] | None = None, symlink: str | None = None) -> Harness:
        assert not built, "one harness per test"
        from fastapi.testclient import TestClient

        from orchestrator.adapters.comfyui.audio_runner import StableAudioAdapter
        from orchestrator.api.app import create_app
        from orchestrator.domain.entities import Episode, Project, Shot
        from orchestrator.jobs.lease import GpuLease
        from orchestrator.jobs.queue import JobQueue, ProjectQuarantine
        from orchestrator.platform.containment import UploadLimits
        from tests.api.conftest import LOOPBACK_BASE, TOKEN
        from tests.service.conftest import Environment

        weights = {"checkpoint": tmp_path / "weights" / "checkpoints" / CKPT_NAME,
                   "text_encoder": tmp_path / "weights" / "text_encoders" / TE_NAME}
        contents = {"checkpoint": FAKE_CKPT, "text_encoder": FAKE_TE}
        pin_digest = {"checkpoint": CKPT_SHA, "text_encoder": TE_SHA}
        table: dict[str, tuple[str, int]] = {}
        for role, path in weights.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents[role])
            digest = ("e" * 64 if wrong_hash == role else hashlib.sha256(contents[role]).hexdigest())
            delta = size_delta if role == "checkpoint" else 0
            table[pin_digest[role]] = (digest, len(contents[role]) + delta)
        patch_pins(monkeypatch, table)
        if missing:
            weights[missing].unlink()
        if symlink:
            target = weights[symlink].with_name("real-" + weights[symlink].name)
            weights[symlink].rename(target)
            try:
                weights[symlink].symlink_to(target)
            except OSError as exc:  # no symlink privilege on this host
                pytest.skip(f"cannot create a symlink here: {exc}")

        install = tmp_path / "fake-comfy"
        (install / "python_embeded").mkdir(parents=True)
        (install / "ComfyUI").mkdir()
        (install / "python_embeded" / "python.exe").write_bytes(b"python shim")
        (install / "ComfyUI" / "main.py").write_bytes(b"entry point")

        parent = tmp_path / "projects"
        project_path = parent / "p1"
        project_path.mkdir(parents=True)
        env = Environment(project_path)
        s = env.settings
        s.binaries.comfyui_root = install
        s.binaries.comfyui_port = _free_port()
        if model_roots is not None:
            s.models.model_roots = model_roots
        sa = s.stable_audio
        sa.enabled = True
        sa.required_vram_gb, sa.required_ram_gb, sa.required_disk_gb = 6.5, 6.0, 12.0
        sa.checkpoint_path, sa.text_encoder_path = weights["checkpoint"], weights["text_encoder"]
        if max_seconds is not None:
            sa.max_seconds = max_seconds
        if max_audio_bytes is not None:
            s.upload = UploadLimits(max_audio_bytes=max_audio_bytes)
        env.store.save(Project(project_id="p1", title="Stable Audio contract", output_profile="dvr-2005"), expected_version=0)
        env.store.save(Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
                       expected_version=0)
        env.store.create(Shot(shot_id="s1", episode_id="ep1", duration_sec=10, camera_profile="dvr-2005"))

        info = object_info()
        if info_edit is not None:
            info_edit(info)
        popen = FakePopen()
        transport = AudioTransport(env.root, popen, mode=mode, info=info, flac_seconds=flac_seconds)
        backend = StableAudioAdapter(env.root, s, popen=popen, transport=transport)
        stack.callback(backend.close)
        # The runner's queue must share the adapter's own worker (the owned ComfyUI process).
        lease = GpuLease(env.root, s, nvml=env.nvml, worker=backend.worker,
                         pid_alive=lambda _pid: True, clock=time.monotonic, ttl_seconds=30.0)
        env.lease = lease
        env._queue = JobQueue(env.root, s, lease, env.store, nvml=env.nvml, host=env.host,
                              quarantine=ProjectQuarantine(env.root), clock=time.monotonic)
        env.adapter.lease_is_owned = lambda: lease._owned

        captured: dict[str, Any] = {"results": [], "errors": []}
        lease_states: list[bool] = []
        cancel_check: list[Any] = [None]
        env.adapter.set_cancel_check = lambda check: cancel_check.__setitem__(0, check)

        def invoke(adapter_request: Any, job: Any, *, queue: Any) -> Any:
            lease_states.append(bool(getattr(getattr(queue, "lease", None), "_owned", False)))
            captured["request"] = adapter_request
            try:
                result = backend.invoke(adapter_request, job, queue=queue, cancel=cancel_check[0])
            except BaseException as exc:
                captured["errors"].append(exc)
                raise
            captured["results"].append(result)
            return result

        env.adapter.invoke = invoke
        stack.callback(env.runner.close)
        api_settings = s.model_copy(deep=True, update={"project_root": parent})
        app = create_app(settings=api_settings, token=TOKEN, job_runner=env.runner)
        client = stack.enter_context(
            TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False))
        harness = Harness(env, backend, popen, transport, captured, client, api_settings, parent,
                          project_path, weights, lease_states)
        built.append(harness)
        return harness

    return factory


def assert_failed_before_launch(h: Harness, job: Any, kind: JobErrorKind) -> None:
    assert job.state == "failed", job.state
    assert job.error_kind == kind.value, (job.error_kind, job.error_message)
    assert not h.launched(), "ComfyUI was launched although the pins were bad"
    assert not h.prompts(), "a prompt was submitted although the pins were bad"


# ---------------------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------------------


def test_graph_has_exactly_the_contract_nodes_and_inputs() -> None:
    graph = build(make_request(seed=421, prompt="A dull impact", negative_prompt="music, voices"))
    assert sorted(node["class_type"] for node in graph.values()) == sorted([
        "CheckpointLoaderSimple", "CLIPLoader", "CLIPTextEncode", "CLIPTextEncode",
        "EmptyLatentAudio", "KSampler", "VAEDecodeAudio", "SaveAudio"])

    ckpt_id, ckpt = only(graph, "CheckpointLoaderSimple")
    assert ckpt["inputs"] == {"ckpt_name": CKPT_NAME}
    clip_id, clip = only(graph, "CLIPLoader")
    assert clip["inputs"]["clip_name"] == TE_NAME and clip["inputs"]["type"] == "stable_audio"
    latent_id, latent = only(graph, "EmptyLatentAudio")
    assert latent["inputs"] == {"seconds": 2.0, "batch_size": 1}
    sampler_id, sampler = only(graph, "KSampler")
    decode_id, decode = only(graph, "VAEDecodeAudio")
    _saver_id, saver = only(graph, "SaveAudio")

    texts = {key: node["inputs"]["text"] for key, node in nodes(graph, "CLIPTextEncode")}
    assert sorted(texts.values()) == sorted(["A dull impact", "music, voices"])
    positive = next(key for key, text in texts.items() if text == "A dull impact")
    negative = next(key for key, text in texts.items() if text == "music, voices")
    for key in texts:
        assert graph[key]["inputs"]["clip"] == [clip_id, 0]

    inputs = sampler["inputs"]
    assert inputs["model"] == [ckpt_id, 0]
    assert inputs["positive"] == [positive, 0] and inputs["negative"] == [negative, 0]
    assert inputs["latent_image"] == [latent_id, 0]
    assert (inputs["steps"], inputs["cfg"]) == (8, 1.0)
    assert (inputs["sampler_name"], inputs["scheduler"]) == ("lcm", "simple")
    assert inputs["seed"] == 421
    assert inputs.get("denoise", 1.0) == 1.0
    assert decode["inputs"] == {"samples": [sampler_id, 0], "vae": [ckpt_id, 2]}
    assert saver["inputs"]["audio"] == [decode_id, 0]
    assert saver["inputs"]["filename_prefix"] == "attempt/audio"


def test_empty_negative_prompt_is_an_empty_text_encode() -> None:
    graph = build(make_request(prompt="Only this"))
    assert sorted(node["inputs"]["text"] for _k, node in nodes(graph, "CLIPTextEncode")) == ["", "Only this"]


@pytest.mark.parametrize("seed", [0, 1, 421, 2**31 - 1])
def test_seed_is_passed_unmodified(seed: int) -> None:
    graph = build(make_request(seed=seed))
    assert only(graph, "KSampler")[1]["inputs"]["seed"] == seed
    assert type(only(graph, "KSampler")[1]["inputs"]["seed"]) is int


def test_steps_cfg_and_seconds_are_passed_through() -> None:
    graph = build(make_request(steps=12, cfg=2.5, seconds=7.5))
    sampler = only(graph, "KSampler")[1]["inputs"]
    assert (sampler["steps"], sampler["cfg"]) == (12, 2.5)
    assert only(graph, "EmptyLatentAudio")[1]["inputs"]["seconds"] == 7.5


def test_builder_is_pure_and_deterministic() -> None:
    info = object_info()
    snapshot = copy.deepcopy(info)
    request = make_request()
    first = build(request, info)
    assert info == snapshot, "build_audio_workflow mutated /object_info"
    assert build(request, info) == first
    assert json.dumps(first, sort_keys=True)  # JSON-serialisable


@pytest.mark.parametrize("node", ["CheckpointLoaderSimple", "CLIPLoader", "CLIPTextEncode",
                                  "EmptyLatentAudio", "KSampler", "VAEDecodeAudio", "SaveAudio"])
def test_missing_node_class_is_refused(node: str) -> None:
    info = object_info()
    del info[node]
    with pytest.raises(JobError) as caught:
        build(info=info)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


@pytest.mark.parametrize("node,name", [
    ("CheckpointLoaderSimple", "ckpt_name"), ("CLIPLoader", "clip_name"), ("CLIPLoader", "type"),
    ("EmptyLatentAudio", "seconds"), ("EmptyLatentAudio", "batch_size"), ("KSampler", "sampler_name"),
    ("KSampler", "scheduler"), ("KSampler", "seed"), ("VAEDecodeAudio", "vae"), ("SaveAudio", "filename_prefix"),
])
def test_removed_required_input_is_refused(node: str, name: str) -> None:
    info = object_info()
    del info[node]["input"]["required"][name]
    with pytest.raises(JobError) as caught:
        build(info=info)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


@pytest.mark.parametrize("node", ["CheckpointLoaderSimple", "KSampler", "EmptyLatentAudio", "SaveAudio"])
def test_unknown_extra_required_input_is_refused(node: str) -> None:
    info = object_info()
    info[node]["input"]["required"]["brand_new_input"] = ["STRING"]
    with pytest.raises(JobError) as caught:
        build(info=info)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


@pytest.mark.parametrize("node,name,value", [
    ("KSampler", "sampler_name", "lcm"), ("KSampler", "scheduler", "simple"),
    ("CLIPLoader", "type", "stable_audio"),
])
def test_changed_combo_is_refused_not_patched(node: str, name: str, value: str) -> None:
    info = object_info()
    info[node]["input"]["required"][name][0].remove(value)
    with pytest.raises(JobError) as caught:
        build(info=info)
    assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


@pytest.mark.parametrize("node,name", [("CheckpointLoaderSimple", "ckpt_name"), ("CLIPLoader", "clip_name")])
def test_absent_pinned_model_choice_is_refused(node: str, name: str) -> None:
    """ASSUMPTION: like the image builder, either MISSING_MODEL_ARTIFACT or INVALID_MANIFEST."""
    info = object_info()
    info[node]["input"]["required"][name][0].clear()
    with pytest.raises(JobError) as caught:
        build(info=info)
    assert caught.value.kind in {JobErrorKind.MISSING_MODEL_ARTIFACT, JobErrorKind.INVALID_MANIFEST}


def test_seconds_above_the_live_object_info_maximum_is_refused_pre_submission() -> None:
    """A1.5: the ceiling is read from /object_info; the builder must not emit an over-limit graph."""
    info = object_info()
    info["EmptyLatentAudio"]["input"]["required"]["seconds"][1]["max"] = 10.0
    with pytest.raises((JobError, ValueError)) as caught:
        build(make_request(seconds=11.0), info)
    if isinstance(caught.value, JobError):
        assert caught.value.kind is JobErrorKind.INVALID_MANIFEST
    assert "10" in str(caught.value), "the refusal must name the limit"
    assert only(build(make_request(seconds=10.0), info), "EmptyLatentAudio")[1]["inputs"]["seconds"] == 10.0


@pytest.mark.parametrize("prefix", ["../escape", "C:/absolute", "/rooted", "a\\..\\b", "", "a/%width%",
                                    "CON/audio", "a:stream/audio", "a./audio"])
def test_output_prefix_must_be_a_safe_relative_subpath(prefix: str) -> None:
    with pytest.raises((JobError, ValueError)) as caught:
        build(prefix=prefix)
    if isinstance(caught.value, JobError):
        assert caught.value.kind is JobErrorKind.INVALID_MANIFEST


# ---------------------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------------------


def test_valid_request_is_frozen_and_forbids_extra_fields() -> None:
    request = make_request()
    assert (request.sampler, request.steps, request.cfg, request.negative_prompt) == ("lcm", 8, 1.0, "")
    with pytest.raises((ValidationError, TypeError)):
        request.prompt = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        make_request(unknown_field=1)


@pytest.mark.parametrize("changes", [
    {"prompt": ""}, {"prompt": "   \n\t "}, {"prompt": "x" * 1001}, {"negative_prompt": "x" * 1001},
    {"seconds": 0}, {"seconds": -1.0}, {"seconds": math.nan}, {"seconds": math.inf},
    {"seed": -1}, {"seed": 2**31}, {"seed": True}, {"seed": 1.5}, {"seed": "421"}, {"seed": None},
    {"steps": 0}, {"steps": 51}, {"cfg": -0.1}, {"cfg": 10.1}, {"cfg": math.nan},
    {"sampler": "euler"}, {"sampler": ""},
])
def test_request_rejects_invalid_values(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_request(**changes)


@pytest.mark.parametrize("changes", [
    {"prompt": "x"}, {"prompt": "x" * 1000}, {"negative_prompt": "x" * 1000}, {"seed": 0},
    {"seed": 2**31 - 1}, {"steps": 1}, {"steps": 50}, {"cfg": 0.0}, {"cfg": 10.0}, {"seconds": 0.5},
])
def test_request_accepts_the_inclusive_bounds(changes: dict[str, Any]) -> None:
    make_request(**changes)


def _body_model():
    for name in ("orchestrator.service.stable_audio", "orchestrator.adapters.comfyui.audio_workflow"):
        module = importlib.import_module(name)
        if hasattr(module, "StableAudioBody"):
            return module.StableAudioBody
    raise AssertionError("StableAudioBody is in neither service.stable_audio nor audio_workflow")


def _body(**changes: Any) -> dict[str, Any]:
    return {"expected_version": 1, "prompt": "A dull impact", "seconds": 2.0, "seed": 7, **changes}


@pytest.mark.parametrize("version", [True, 1.0, "1", None])
def test_body_expected_version_is_strict_int(version: object) -> None:
    with pytest.raises(ValidationError):
        _body_model()(**_body(expected_version=version))


def test_body_takes_the_shot_mutation_token_not_a_literal_zero() -> None:
    """A1.1: expected_version is the Shot's token (it is 1 for a fresh Shot), unlike the 0 of section 2."""
    assert _body_model()(**_body(expected_version=3)).expected_version == 3


def test_body_has_no_caller_asset_id_and_forbids_extras() -> None:
    model = _body_model()
    assert "asset_id" not in model.model_fields
    with pytest.raises(ValidationError):
        model(**_body(asset_id="mine"))
    with pytest.raises(ValidationError):
        model(**_body(surprise=1))


@pytest.mark.parametrize("changes", [{"prompt": " "}, {"seed": 2**31}, {"seed": -1}, {"seed": 1.5},
                                     {"seconds": 0}, {"sampler": "euler"}, {"steps": 51}])
def test_body_rejects_what_the_request_rejects(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _body_model()(**_body(**changes))


# ---------------------------------------------------------------------------------------
# Pins, in order, before launch
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["checkpoint", "text_encoder"])
def test_missing_pinned_file_is_missing_model_artifact(audio_harness, role: str) -> None:
    h = audio_harness(missing=role)
    _payload, job = h.submit()
    assert_failed_before_launch(h, job, JobErrorKind.MISSING_MODEL_ARTIFACT)


class _HashSpy:
    """Records whether a given byte string was ever fed to a SHA-256 object."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, watched: bytes) -> None:
        self.watched, self.fed = watched, False
        real = hashlib.sha256
        spy = self

        class Wrapped:
            def __init__(self, data: bytes = b"", **kwargs: Any) -> None:
                self._inner = real(**kwargs) if not data else real(data, **kwargs)
                if data:
                    spy._see(data)

            def update(self, data: Any) -> None:
                spy._see(data)
                self._inner.update(data)

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

        def reject(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("hashlib.file_digest/new is not covered by the spy; use hashlib.sha256")

        monkeypatch.setattr(hashlib, "sha256", Wrapped)
        monkeypatch.setattr(hashlib, "file_digest", reject, raising=False)
        for name, module in list(sys.modules.items()):
            if name.startswith("orchestrator.") and getattr(module, "sha256", None) is real:
                monkeypatch.setattr(module, "sha256", Wrapped)

    def _see(self, data: Any) -> None:
        if bytes(data) == self.watched:
            self.fed = True


def test_size_mismatch_is_corrupt_artifact_and_never_hashed(audio_harness, monkeypatch) -> None:
    h = audio_harness(size_delta=1)
    spy = _HashSpy(monkeypatch, FAKE_CKPT)
    opened: list[str] = []
    original_open = Path.open

    def recording_open(self: Path, *args: Any, **kwargs: Any):
        if self.name == CKPT_NAME:
            opened.append(self.name)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    _payload, job = h.submit()
    assert_failed_before_launch(h, job, JobErrorKind.CORRUPT_ARTIFACT)
    assert not spy.fed, "the checkpoint was hashed although its size already mismatched"
    assert not opened, "the checkpoint was opened although its size already mismatched"


def test_hash_spy_would_see_a_hash_of_the_checkpoint(audio_harness, monkeypatch) -> None:
    """Guards the spy above: with correct pins the checkpoint IS hashed, and the spy notices."""
    h = audio_harness(flac_seconds=1.0)
    spy = _HashSpy(monkeypatch, FAKE_CKPT)
    _payload, job = h.submit(seconds=1.0)
    assert job.state == "completed", (job.error_kind, job.error_message)
    assert spy.fed, "the harness cannot observe pin hashing, so the no-hash test proves nothing"


@pytest.mark.parametrize("role", ["checkpoint", "text_encoder"])
def test_hash_mismatch_is_corrupt_artifact(audio_harness, role: str) -> None:
    h = audio_harness(wrong_hash=role)
    _payload, job = h.submit()
    assert_failed_before_launch(h, job, JobErrorKind.CORRUPT_ARTIFACT)


def test_symlinked_pin_follows_the_image_runner_policy(audio_harness) -> None:
    """A1.4 item 2: the image runner refuses a symlinked pin with INVALID_MANIFEST."""
    h = audio_harness(symlink="checkpoint")
    _payload, job = h.submit()
    assert_failed_before_launch(h, job, JobErrorKind.INVALID_MANIFEST)


def test_ambient_model_roots_are_still_forbidden(audio_harness, tmp_path: Path) -> None:
    """A1.4: explicit pinned paths replace model_roots; an ambient root must not be honoured."""
    h = audio_harness(model_roots=[tmp_path / "ambient-models"])
    _payload, job = h.submit()
    assert_failed_before_launch(h, job, JobErrorKind.INVALID_MANIFEST)


# ---------------------------------------------------------------------------------------
# Happy path through the fake process and transport
# ---------------------------------------------------------------------------------------


def _model_config(popen: FakePopen) -> dict[str, Any]:
    argv = popen.calls[0][0]
    return json.loads(Path(argv[argv.index("--extra-model-paths-config") + 1]).read_text(encoding="utf-8"))


def _values(node: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                found.append(v)
            found.extend(_values(v, key))
    return found


def test_happy_path_converts_exactly_one_flac_to_24_bit_44k_stereo_wav(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    payload, job = h.submit()
    assert job.state == "completed", (job.error_kind, job.error_message)
    assert h.captured["errors"] == []
    (adapter_result,) = h.captured["results"]
    result = adapter_result.value

    assert len(h.popen.calls) == 1, "exactly one owned ComfyUI launch"
    argv, kwargs, child = h.popen.calls[0]
    assert "--disable-all-custom-nodes" in argv
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1" and kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert len(h.prompts()) == 1
    assert h.lease_states == [True], "generation must run under the GPU lease"
    assert child.poll() is not None, "the owned process must be shut down"

    config = _model_config(h.popen)
    assert [Path(p) for p in _values(config, "checkpoints")] == [h.weights["checkpoint"].resolve().parent]
    assert [Path(p) for p in _values(config, "text_encoders")] == [h.weights["text_encoder"].resolve().parent]

    wav = h.env.root.resolve(adapter_result.artifact_path)
    assert not Path(adapter_result.artifact_path).is_absolute()
    assert wav.is_file() and result.wav_path == adapter_result.artifact_path
    info = wav_info(wav)
    assert info["tag"] in {1, 0xFFFE}  # FFmpeg writes 24-bit PCM as WAVE_FORMAT_EXTENSIBLE
    assert (info["bits"], info["rate"], info["channels"]) == (24, 44100, 2)
    assert abs(info["frames"] / 44100 - 2.0) < 0.1
    assert result.wav_sha256 == hashlib.sha256(wav.read_bytes()).hexdigest()
    assert (result.samplerate, result.channels) == (44100, 2)
    assert result.duration_sec == pytest.approx(info["frames"] / 44100, abs=0.01)
    run_dir = h.run_files(result)
    for name in RECEIPT_FILES:
        assert (run_dir / name).is_file(), f"{name} was not retained"
    assert payload["asset_id"] == f"stable-audio-{payload['run_id']}"


def test_graph_submitted_to_comfyui_is_the_retained_and_recorded_graph(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    _payload, job = h.submit(seed=99, prompt="metal scrape", negative_prompt="voices")
    assert job.state == "completed"
    run = h.captured["results"][0].value.generation_run
    submitted = h.prompts()[0][2]["prompt"]
    retained = json.loads((h.run_files(h.captured["results"][0].value) / "workflow.json").read_text("utf-8"))
    assert submitted == retained
    assert run.invocation == json.dumps(retained, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert only(submitted, "KSampler")[1]["inputs"]["seed"] == 99 == run.seed
    retained_info = json.loads((h.run_files(h.captured["results"][0].value) / "object-info.json").read_text("utf-8"))
    assert "EmptyLatentAudio" in retained_info


def test_generation_run_receipt_fields_exactly_per_a1_3(audio_harness) -> None:
    h = audio_harness(flac_seconds=2.0)
    payload, job = h.submit(prompt="metal scrape", negative_prompt="voices", steps=8, cfg=1.0, seed=99)
    assert job.state == "completed"
    result = h.captured["results"][0].value
    run = result.generation_run
    assert (run.run_id, run.tool, run.status, run.seed) == (payload["run_id"], TOOL, "completed", 99)
    # ASSUMPTION: tool_version is "ComfyUI version plus the pin digests" as one string; the
    # digests may be abbreviated, so only a 12-hex-digit prefix of each is required.
    assert "0.44.0" in run.tool_version
    for digest in (hashlib.sha256(FAKE_CKPT).hexdigest(), hashlib.sha256(FAKE_TE).hexdigest()):
        assert digest[:12] in run.tool_version, run.tool_version

    settings = run.settings
    assert settings["prompt_sha256"] == hashlib.sha256(b"metal scrape").hexdigest()
    assert settings["negative_prompt_sha256"] == hashlib.sha256(b"voices").hexdigest()
    assert (settings["seconds"], settings["steps"], settings["cfg"]) == (2.0, 8, 1.0)
    assert (settings["sampler"], settings["scheduler"]) == ("lcm", "simple")
    assert settings["comfyui_version"] == "0.44.0"
    # ASSUMPTION: GenerationRun.settings only holds scalars, so the nested `pins: {role:
    # {sha256, bytes}}` of A1.3 must be flattened or serialised; only its content is checked.
    flat = json.dumps(settings, sort_keys=True)
    for data in (FAKE_CKPT, FAKE_TE):
        assert hashlib.sha256(data).hexdigest() in flat, "pin sha256 missing from settings"
        assert str(len(data)) in flat, "pin byte size missing from settings"

    wav, run_dir = result.wav_path, result.run_dir
    expected = {wav, *(f"{run_dir}/attempt-0001/{name}" for name in RECEIPT_FILES)}
    assert expected <= set(run.output_paths)
    assert set(run.output_paths) == set(run.output_hashes), "output_paths and output_hashes must cover each other"
    for path, digest in run.output_hashes.items():
        assert digest == hashlib.sha256(h.env.root.resolve(path).read_bytes()).hexdigest(), path
    assert not any(Path(path).is_absolute() for path in run.output_paths)

    metrics = run.resource_metrics
    assert set(metrics) == {"gpu_peak_used_mb", "gpu_baseline_mb", "wall_seconds", "generation_seconds"}
    assert all(isinstance(v, float) and math.isfinite(v) and v >= 0 for v in metrics.values())
    assert metrics["gpu_peak_used_mb"] >= metrics["gpu_baseline_mb"]
    assert metrics["generation_seconds"] <= metrics["wall_seconds"] + 1e-6


# ---------------------------------------------------------------------------------------
# Output descriptor containment (A1.9) and output count
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["wrong_type", "bad_subfolder", "other_subfolder", "foreign_path",
                                  "absolute_path", "ads_path", "bad_name", "bad_extension"])
def test_untrusted_output_descriptor_is_refused_before_conversion(audio_harness, mode: str) -> None:
    h = audio_harness(mode=mode, flac_seconds=2.0)
    _payload, job = h.submit()
    assert job.state == "failed", (mode, job.state)
    assert job.error_kind == JobErrorKind.CORRUPT_ARTIFACT.value, (mode, job.error_kind, job.error_message)
    # The fake ComfyUI writes its own (refused) output; only a converted take counts.
    assert not any(h.project_path.rglob("audio.wav")), "a WAV was produced from an unauthorised descriptor"
    assert not h.captured["results"]
    with pytest.raises(Exception):
        h.env.store.load(_asset_type(), f"stable-audio-{_payload['run_id']}")


@pytest.mark.parametrize("mode", ["no_outputs", "two_outputs", "missing_output_node"])
def test_zero_or_two_outputs_is_corrupt_artifact(audio_harness, mode: str) -> None:
    h = audio_harness(mode=mode, flac_seconds=2.0)
    payload, job = h.submit()
    assert job.state == "failed" and job.error_kind == JobErrorKind.CORRUPT_ARTIFACT.value, (mode, job.error_kind)
    assert not any(h.project_path.rglob("*.wav"))
    with pytest.raises(Exception):
        h.env.store.load(_asset_type(), f"stable-audio-{payload['run_id']}")


@pytest.mark.parametrize("mode", ["invalid_flac", "zero_flac"])
def test_undecodable_flac_is_corrupt_artifact(audio_harness, mode: str) -> None:
    """ASSUMPTION: a failed FFmpeg decode maps to CORRUPT_ARTIFACT (stated for Freesound; same family)."""
    h = audio_harness(mode=mode)
    _payload, job = h.submit()
    assert job.state == "failed" and job.error_kind == JobErrorKind.CORRUPT_ARTIFACT.value
    assert not any(h.project_path.rglob("*.wav"))


def _asset_type():
    from orchestrator.domain.entities import Asset
    return Asset


# ---------------------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------------------


def test_cancellation_stops_the_child_and_publishes_nothing(audio_harness) -> None:
    h = audio_harness(mode="hold")
    response = h.post()
    assert response.status_code == 202, response.text
    payload = response.json()
    assert h.transport.submitted.wait(10), "the prompt was never submitted"
    h.env.runner.cancel("p1", payload["job_id"])
    job = h.env.runner.wait("p1", payload["job_id"])
    assert job.state == "cancelled", (job.state, job.error_message)
    assert job.error_kind == JobErrorKind.CANCELLED.value
    assert h.popen.calls and h.popen.calls[0][2].poll() is not None, "the owned child must be stopped"
    assert not h.env.lease._owned
    assert not any(h.project_path.rglob("*.wav"))
    with pytest.raises(Exception):
        h.env.store.load(_asset_type(), f"stable-audio-{payload['run_id']}")


def test_cancel_during_generation_interrupts_prompt_and_cleans_up(audio_harness) -> None:
    h = audio_harness(mode="hold")
    response = h.post()
    assert response.status_code == 202, response.text
    payload = response.json()
    assert h.transport.submitted.wait(10), "the prompt was never submitted"
    h.env.runner.cancel("p1", payload["job_id"])
    job = h.env.runner.wait("p1", payload["job_id"])

    assert job.state == "cancelled", (job.state, job.error_kind)
    assert job.error_kind == JobErrorKind.CANCELLED.value
    calls = h.transport.calls
    assert any(m == "POST" and p == "/interrupt" for m, p, _d, _t in calls)
    assert any(m == "POST" and p == "/queue" and d == {"delete": ["prompt-1"]} for m, p, d, _t in calls)
    assert h.popen.calls[0][2].poll() is not None
    assert not h.env.lease._owned
    assert not any(h.project_path.rglob("*.wav"))
    assert len(h.captured["errors"]) == 1 and h.captured["errors"][0].kind is JobErrorKind.CANCELLED
    assert h.captured["results"] == []


def test_cancel_before_start_launches_nothing(audio_harness, monkeypatch) -> None:
    """Cancelling while the job is still queued must not launch ComfyUI or submit a prompt."""
    import threading

    h = audio_harness()
    release = threading.Event()
    entered = threading.Event()
    original = h.backend.require_ready

    def gated() -> None:
        entered.set()
        assert release.wait(10)
        original()

    monkeypatch.setattr(h.backend, "require_ready", gated)
    response = h.post()
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    assert entered.wait(10), "the adapter never reached its readiness check"
    try:
        h.env.runner.cancel("p1", job_id)
    finally:
        release.set()
    job = h.env.runner.wait("p1", job_id)
    assert job.state in {"cancelled", "failed"}
    assert job.error_kind == JobErrorKind.CANCELLED.value
    assert not h.prompts(), "a prompt was submitted after cancellation"
