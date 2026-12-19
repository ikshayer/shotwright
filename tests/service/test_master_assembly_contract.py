"""End-to-end contract tests for a full-shot lossless master assembly.

Assumptions forced by the assembly contract: master assembly happens inside the existing
Blender render adapter and uses its injected subprocess boundary; FFV1 in Matroska is the
chosen master codec; its FFmpeg command names an image-sequence input and writes the file
that JobRunner records. Tests fake Blender, FFmpeg, and ffprobe processes and use a
15-second render at 7.25 fps (109 frames) to make a one-frame receipt unmistakable.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, Self

import pytest

from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    CameraProfile,
    Episode,
    GenerationRun,
    Project,
    Shot,
    ShotOutputKind,
)
from orchestrator.domain.state import TransitionContext, check_transition
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    JobRunner,
    _AdapterShim,
)
from tests.adapters.blender.test_supervision_contract import request as render_request
from tests.adapters.blender.test_supervision_contract import FakePopen, setup

_FAKE_FFMPEG_VERSION = b"ffmpeg version fake-assembly-build\n"
_MASTER_BYTES = b"fake FFV1 master representing the complete planned shot"
_MASTER_DURATION_SEC = 15.0
_MASTER_PROFILE_FPS = 7.25
_MASTER_FRAME_COUNT = math.ceil(_MASTER_DURATION_SEC * _MASTER_PROFILE_FPS)
_MASTER_FRAME_RATE = Fraction(str(_MASTER_PROFILE_FPS))


def _advance_shot(store: Any, shot: Shot, target: ShotStatus) -> Shot:
    """Place the render fixture at a legal lifecycle stage via versioned updates."""
    path = {
        ShotStatus.DRAFT: ShotStatus.PLANNED,
        ShotStatus.PLANNED: ShotStatus.BLOCKING,
    }
    while shot.status is not target:
        next_status = path.get(shot.status)
        if next_status is None:
            raise AssertionError(f"cannot fixture-advance Shot from {shot.status} to {target}")
        check_transition(
            shot.status,
            next_status,
            TransitionContext(framing_status=shot.framing_status),
        )
        _head, token = store.load_with_version(
            Shot, shot.shot_id, episode_id=shot.episode_id,
        )
        store.update(shot.model_copy(update={"status": next_status}), expected_version=token)
        shot = store.load(Shot, shot.shot_id, episode_id=shot.episode_id)
    return shot


class _ImmediateProcess:
    pid = 9911

    def __init__(self, *, args: list[str], stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.args = args
        self.returncode = 0
        self._stdout = stdout
        self._stderr = stderr
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def communicate(self, input: bytes | None = None, timeout: float | None = None) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def kill(self) -> None:
        self.returncode = -9

    def terminate(self) -> None:
        self.returncode = -15

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


class _RenderAndAssemblyPopen:
    """Use the established Blender fake and record the FFmpeg command/output."""

    def __init__(self) -> None:
        self.blender = FakePopen()
        self.calls: list[list[str]] = []
        self.encode_argv: list[str] | None = None

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        observed = [str(value) for value in argv]
        self.calls.append(observed)
        if "--background" in observed:
            return self.blender(argv, **kwargs)

        executable = Path(observed[0]).name.lower()
        if "ffprobe" in executable or "-show_frames" in observed:
            probe = {
                "streams": [{
                    "codec_type": "video", "nb_read_frames": str(_MASTER_FRAME_COUNT),
                    "avg_frame_rate": str(_MASTER_FRAME_RATE),
                    "time_base": str(1 / _MASTER_FRAME_RATE), "start_time": "0",
                }],
                "frames": [
                    {"pts_time": f"{index / float(_MASTER_FRAME_RATE):.6f}"}
                    for index in range(_MASTER_FRAME_COUNT)
                ],
                "format": {
                    "duration": f"{_MASTER_FRAME_COUNT / float(_MASTER_FRAME_RATE):.6f}"
                },
            }
            return _ImmediateProcess(args=observed, stdout=json.dumps(probe).encode("utf-8"))
        if "-version" in observed:
            return _ImmediateProcess(args=observed, stdout=_FAKE_FFMPEG_VERSION)
        if "-filters" in observed or "-encoders" in observed or "-h" in observed:
            return _ImmediateProcess(args=observed, stdout=b"fake ffmpeg capability response\n")

        if "-c:v" in observed and observed[-1] != "-":
            self.encode_argv = observed
            output = Path(observed[-1])
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(_MASTER_BYTES)
        return _ImmediateProcess(args=observed)


@pytest.fixture
def rendered_master(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    popen = _RenderAndAssemblyPopen()
    # Also cover assembly code that uses subprocess.run (which delegates to the module's
    # Popen) instead of the adapter's injected callable. No real process can escape.
    monkeypatch.setattr(subprocess, "Popen", popen)
    root, settings, adapter, queue, _job = setup(
        tmp_path, popen=popen, ffmpeg_popen=popen,
    )
    generation_runs: list[GenerationRun] = []
    render_managed = adapter.render_managed

    def capture_generation_run(*args: Any, **kwargs: Any) -> Any:
        result = render_managed(*args, **kwargs)
        generation_runs.append(result.generation_run)
        return result

    monkeypatch.setattr(adapter, "render_managed", capture_generation_run)
    store = queue.store
    store.save(
        Project(
            project_id="p1", title=f"{_MASTER_FRAME_COUNT}-frame master",
            output_profile="dvr-2005",
        ),
        expected_version=0,
    )
    store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    camera = CameraProfile(
        camera_id="cam-assembly", profile_name="fps sentinel",
        fps=_MASTER_PROFILE_FPS, camera_mode="cctv",
    )
    store.create(camera)
    shot = Shot(
        shot_id="shot-1", episode_id="ep1", camera_profile=camera.camera_id,
        duration_sec=_MASTER_DURATION_SEC, degrade_seed=44221,
    )
    store.create(shot)
    shot = _advance_shot(store, shot, ShotStatus.BLOCKING)
    request = render_request(
        shot_id=shot.shot_id,
        shot_version=shot.version,
        run_id="run-assembly",
        degrade_seed=shot.degrade_seed,
        duration_sec=shot.duration_sec,
        camera_profile=camera,
    )
    registry = AdapterRegistry({
        AdapterKind.RENDER: _AdapterShim(AdapterKind.RENDER, adapter, settings),
    })
    runner = JobRunner(
        lambda _project_id: store,
        settings,
        queue_for=lambda _project_id: queue,
        adapters=registry,
    )
    try:
        submitted = runner.submit(
            "p1",
            AdapterRequest(
                kind=AdapterKind.RENDER,
                payload=request,
                record_id=shot.shot_id,
                record_version=shot.version,
                episode_id=shot.episode_id,
            ),
        )
        completed = runner.wait("p1", submitted.job_id)
        if completed.state != "completed":
            pytest.fail(
                f"fake {_MASTER_FRAME_COUNT}-frame render did not complete: {completed.error_kind} "
                f"{completed.error_message}"
            )
        outputs = store.list_shot_outputs(
            shot.shot_id, episode_id=shot.episode_id,
            record_version=shot.version, kind=ShotOutputKind.MASTER,
        )
        if len(outputs) != 1:
            pytest.fail(f"expected one master receipt for the fake render, observed {outputs!r}")
        if len(generation_runs) != 1:
            pytest.fail(
                f"expected one GenerationRun from the fake render, observed {generation_runs!r}"
            )
        plan_path = Path(popen.blender.calls[0][0][-1])
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        yield {
            "root": root,
            "store": store,
            "shot": shot,
            "request": request,
            "plan": plan,
            "receipt": outputs[0],
            "generation_run": generation_runs[0],
            "popen": popen,
        }
    finally:
        runner.close()


def _option_value(argv: list[str], *names: str) -> str | None:
    for index, argument in enumerate(argv[:-1]):
        if argument in names:
            return argv[index + 1]
        for name in names:
            if argument.startswith(name + "="):
                return argument.split("=", 1)[1]
    return None


def _video_filter_text(argv: list[str]) -> str:
    values: list[str] = []
    for index, argument in enumerate(argv[:-1]):
        if argument in {"-vf", "-filter:v", "-filter_complex"}:
            values.append(argv[index + 1])
        elif argument.startswith(("-vf=", "-filter:v=", "-filter_complex=")):
            values.append(argument.split("=", 1)[1])
    return ",".join(values).lower()


def _contained_path(root: Any, path_text: str) -> Path:
    path = Path(path_text)
    relative = path.resolve().relative_to(root.path).as_posix() if path.is_absolute() else path_text
    return root.resolve(relative)


def _master_command(state: dict[str, Any]) -> list[str]:
    command = state["popen"].encode_argv
    assert command is not None, (
        f"no master FFmpeg encode was observed among subprocess calls: {state['popen'].calls!r}"
    )
    return command


def test_master_receipt_hashes_the_file_assembled_from_all_planned_frames(
    rendered_master: dict[str, Any],
) -> None:
    root = rendered_master["root"]
    plan = rendered_master["plan"]
    receipt = rendered_master["receipt"]
    outputs = plan["outputs"]
    frame_end = plan["frame_end"]
    frame_count = plan["frame_count"]
    assert frame_end == _MASTER_FRAME_COUNT, (
        f"fixture plan has frame_end={frame_end!r}, expected {_MASTER_FRAME_COUNT} "
        f"(ceil({_MASTER_DURATION_SEC}s × {_MASTER_PROFILE_FPS}fps))"
    )
    assert plan["render_frame_start"] == 1
    assert plan["render_frame_end"] == frame_end
    assert frame_count == frame_end, (
        f"compact render plan has frame_count={frame_count!r}, expected frame_end={frame_end}"
    )
    assert set(outputs) == {"metadata", "blend", "frames_dir", "frame_extension"}
    assert outputs["frame_extension"] == "exr"
    frame_dir = _contained_path(root, outputs["frames_dir"])
    assert frame_dir.is_relative_to(root.path)
    assert frame_dir.is_dir(), f"fake renderer did not create planned frame directory {frame_dir!r}"

    receipt_artifact = root.resolve(receipt.relative_path)
    for ordinal in range(1, frame_count + 1):
        frame_path = frame_dir / f"frame_{ordinal:06d}.{outputs['frame_extension']}"
        assert frame_path.is_file(), (
            f"fake renderer did not produce planned frame {ordinal}/{frame_count}: {frame_path!r}"
        )
        assert receipt_artifact.resolve() != frame_path.resolve(), (
            f"master receipt still points to a rendered frame {receipt.relative_path!r}"
        )

    assert receipt_artifact.is_file(), (
        f"master receipt path {receipt.relative_path!r} resolves to no file"
    )
    artifact_digest = hashlib.sha256(receipt_artifact.read_bytes()).hexdigest()
    assert receipt.content_sha256 == artifact_digest, (
        f"receipt digest {receipt.content_sha256!r} does not hash its recorded artifact "
        f"({artifact_digest})"
    )

    command = _master_command(rendered_master)
    input_path = _option_value(command, "-i")
    assert input_path is not None and ".exr" in input_path.lower() and re.search(
        r"%0?\d*d|[*?]", input_path,
    ), f"master FFmpeg input {input_path!r} does not name an EXR sequence for all frames"
    encoded_path = Path(command[-1]).resolve()
    assert encoded_path == receipt_artifact.resolve(), (
        f"FFmpeg encoded {str(encoded_path)!r}, but ShotOutput records "
        f"{str(receipt_artifact)!r}"
    )
    frame_limit = _option_value(command, "-frames:v", "-vframes")
    if frame_limit is not None:
        assert int(frame_limit) >= frame_end, (
            f"FFmpeg frame limit is {frame_limit!r}, observed plan.frame_end={frame_end}"
        )
    duration_limit = _option_value(command, "-t", "-to")
    if duration_limit is not None:
        assert float(duration_limit) >= rendered_master["request"].duration_sec, (
            f"FFmpeg duration limit is {duration_limit!r}s, observed shot duration="
            f"{rendered_master['request'].duration_sec}s"
        )


def test_master_encode_uses_a_lossless_ffv1_codec(rendered_master: dict[str, Any]) -> None:
    command = _master_command(rendered_master)
    codec = _option_value(command, "-c:v", "-codec:v")
    assert codec == "ffv1", (
        f"master codec is {codec!r}; contract expects lossless FFV1, argv={command!r}"
    )
    assert Path(command[-1]).suffix.lower() == ".mkv", (
        f"FFV1 master output is {command[-1]!r}, expected a Matroska .mkv file"
    )


def test_master_rate_uses_camera_profile_fps(
    rendered_master: dict[str, Any],
) -> None:
    command = _master_command(rendered_master)
    plan_fps = rendered_master["plan"]["fps"]
    camera_fps = rendered_master["request"].camera_profile.fps
    assert plan_fps == camera_fps == _MASTER_PROFILE_FPS, (
        f"master plan fps {plan_fps!r} did not follow CameraProfile.fps={camera_fps!r}"
    )
    rates = [
        value for index, argument in enumerate(command[:-1])
        if argument in {"-framerate", "-r"}
        and (value := command[index + 1])
    ]
    filter_text = _video_filter_text(command)
    filter_rates = re.findall(r"(?:^|[,=:])fps(?:=|:)(\d+(?:\.\d+)?)", filter_text)
    observed_rates = [Fraction(value) for value in rates if _is_fraction(value)]
    observed_rates.extend(Fraction(value) for value in filter_rates)
    expected_rate = Fraction(str(plan_fps))
    assert expected_rate in observed_rates, (
        f"master argv rates {observed_rates!r} omit plan fps={plan_fps}; argv={command!r}"
    )
    assert Fraction(60, 1) not in observed_rates, (
        f"master argv rates {observed_rates!r} retain a fixed 60 fps rate; argv={command!r}"
    )


def _is_fraction(value: str) -> bool:
    try:
        Fraction(value)
    except (ValueError, ZeroDivisionError):
        return False
    return True


def test_master_argv_applies_an_explicit_linear_transfer_and_integer_bit_depth(
    rendered_master: dict[str, Any],
) -> None:
    command = _master_command(rendered_master)
    video_filter = _video_filter_text(command)
    named_transfer = any(
        target in video_filter
        for target in ("bt709", "smpte170m", "iec61966", "bt2020", "gamma")
    )
    assert "linear" in video_filter and named_transfer, (
        f"master filter does not explicitly transform linear EXR into a named transfer "
        f"function; filter={video_filter!r}, argv={command!r}"
    )

    pixel_format = _option_value(command, "-pix_fmt", "-pixel_format")
    raw_depth = _option_value(command, "-bits_per_raw_sample")
    depth: int | None = int(raw_depth) if raw_depth and raw_depth.isdigit() else None
    if pixel_format is not None:
        match = re.search(r"p(9|10|12|14|16)(?:le|be)?$", pixel_format.lower())
        if match:
            depth = int(match.group(1))
        elif pixel_format.lower().endswith("p") or pixel_format.lower() in {
            "rgb24", "rgba", "bgr24", "bgra",
        }:
            depth = 8
    assert pixel_format is not None or raw_depth is not None, (
        f"master argv leaves output pixel bit depth implicit: {command!r}"
    )
    assert depth is not None and 1 <= depth <= 16, (
        f"master argv pixel format {pixel_format!r} does not declare a supported integer "
        f"bit depth; raw-depth option={raw_depth!r}, argv={command!r}"
    )


def test_master_generation_run_records_conversion_policy_and_both_invocations(
    rendered_master: dict[str, Any],
) -> None:
    generation_run: GenerationRun = rendered_master["generation_run"]
    settings = generation_run.settings
    expected_settings = {
        "source_transfer_function": "linear",
        "transfer_function": "bt709",
        "bit_depth": 16,
        "highlight_policy": "clamp",
        "tone_mapping": "none",
    }
    for name, expected in expected_settings.items():
        assert settings.get(name) == expected, (
            f"GenerationRun.settings[{name!r}] is {settings.get(name)!r}, "
            f"expected explicit encode policy {expected!r}; settings={settings!r}"
        )

    try:
        ffmpeg_invocation = json.loads(generation_run.invocation)
    except (TypeError, json.JSONDecodeError) as exc:
        pytest.fail(
            f"GenerationRun.invocation is not the serialized FFmpeg argv: "
            f"{generation_run.invocation!r} ({exc})"
        )
    assert ffmpeg_invocation == _master_command(rendered_master), (
        f"GenerationRun.invocation does not preserve the observed FFmpeg argv: "
        f"{ffmpeg_invocation!r} != {_master_command(rendered_master)!r}"
    )

    try:
        render_invocation = json.loads(settings["render_invocation"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        pytest.fail(
            f"GenerationRun.settings does not preserve the Blender render argv: "
            f"{settings.get('render_invocation')!r} ({exc})"
        )
    blender_argv = next(
        (call for call in rendered_master["popen"].calls if "--background" in call), None,
    )
    assert blender_argv is not None, (
        f"fake run did not observe Blender argv among {rendered_master['popen'].calls!r}"
    )
    assert render_invocation == blender_argv, (
        f"GenerationRun.settings['render_invocation']={render_invocation!r} does not match "
        f"the Blender argv {blender_argv!r}"
    )

    receipt = rendered_master["receipt"]
    assert not hasattr(receipt, "transfer_function") and not hasattr(receipt, "bit_depth"), (
        f"ShotOutput contains encode settings {receipt!r}; contract stores them on "
        "GenerationRun.settings"
    )
