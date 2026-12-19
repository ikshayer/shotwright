"""S2a item 1: a still is a normal, cancellable GPU job recorded as a shot output.

Written from the S2a brief only; the fake adapter stands in for Blender and the GPU.
"""

from __future__ import annotations

from typing import Any

def _seed_blocking_shot(env: Any) -> None:
    from orchestrator.domain.base import ShotStatus
    from orchestrator.domain.entities import CameraProfile, Episode, Project, Shot
    from orchestrator.domain.state import TransitionContext, check_transition
    from tests.location_support import create_built_location

    store = env.store
    store.save(Project(project_id="p1", title="Still", output_profile="dvr-2005"), expected_version=0)
    store.save(
        Episode(episode_id="ep1", project_id="p1", number=1, duration_target_sec=30),
        expected_version=0,
    )
    store.create(CameraProfile(
        camera_id="dvr-2005", profile_name="Fixture camera", camera_mode="cctv",
    ))
    create_built_location(store)
    shot = Shot(
        shot_id="s1", episode_id="ep1", location_id="loc-test", duration_sec=5,
        camera_profile="dvr-2005",
    )
    store.create(shot)
    for target in (ShotStatus.PLANNED, ShotStatus.BLOCKING):
        shot = store.load(Shot, "s1", episode_id="ep1")
        check_transition(shot.status, target, TransitionContext(framing_status=shot.framing_status))
        _head, token = store.load_with_version(Shot, "s1", episode_id="ep1")
        store.update(shot.model_copy(update={"status": target}), expected_version=token)


def _still_request(env: Any, **overrides: Any):
    from orchestrator.domain.entities import CameraProfile
    from tests.location_support import render_request

    payload = render_request(
        shot_id="s1", shot_version=1, run_id="run-still", duration_sec=5, mode="still",
        camera_profile=CameraProfile(
            camera_id="dvr-2005", profile_name="Fixture camera", camera_mode="cctv",
        ),
        **overrides,
    )
    return env.request(env.AdapterKind.RENDER, payload=payload, required_vram_gb=2.0)


def _still_result(width: int = 1024, height: int = 768, samples: int = 384) -> dict[str, Any]:
    return {
        "engine_id": "CYCLES",
        "engine_build": "fake-build",
        "applied_settings": {
            "engine": "CYCLES", "width": width, "height": height,
            "output_frame": 1, "samples": samples,
        },
    }


def test_still_job_result_carries_output_id_and_image_path(env) -> None:
    from orchestrator.domain.entities import ShotOutputKind

    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result()
    job = env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    persisted = env.persisted_job(job.job_id)
    assert persisted.state == "completed", persisted.error_message
    outputs = env.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.STILL)
    assert len(outputs) == 1
    output = outputs[0]
    assert persisted.result["output_id"] == output.output_id
    assert persisted.result["image_path"] == output.relative_path
    assert env.root.resolve(persisted.result["image_path"]).is_file()


def test_still_is_recorded_as_a_shot_output_with_its_settings(env) -> None:
    from orchestrator.domain.entities import ShotOutputKind

    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result(width=1920, height=804, samples=256)
    env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    output, = env.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.STILL)
    settings = output.render_settings
    assert settings is not None
    assert (settings["width"], settings["height"], settings["samples"]) == (1920, 804, 256)


def test_still_is_a_gpu_job_that_holds_the_lease(env) -> None:
    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result()
    env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    assert env.adapter.lease_states_during_invoke == [True]


def test_still_does_not_change_the_shot_lifecycle(env) -> None:
    from orchestrator.domain.base import ShotStatus
    from orchestrator.domain.entities import Shot

    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result()
    env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    assert env.store.load(Shot, "s1", episode_id="ep1").status is ShotStatus.BLOCKING


def test_still_job_is_cancellable_while_the_adapter_runs(env) -> None:
    import threading

    from orchestrator.platform.errors import JobErrorKind

    _seed_blocking_shot(env)
    env.adapter.result_value = _still_result()
    job = env.runner.submit("p1", _still_request(env))
    drain = threading.Thread(target=env.runner.drain, daemon=True)
    drain.start()
    assert env.adapter.entered.wait(3)
    env.runner.cancel("p1", job.job_id)
    env.adapter.release.set()
    drain.join(5)

    assert not drain.is_alive()
    persisted = env.persisted_job(job.job_id)
    assert persisted.state == "cancelled"
    assert persisted.error_kind == JobErrorKind.CANCELLED.value


# --- list_shot_outputs latest=true ----------------------------------------------------


def test_list_shot_outputs_latest_returns_only_the_newest_match(env) -> None:
    from orchestrator.domain.entities import ShotOutputKind

    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result()
    for _ in range(3):
        env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    everything = env.store.list_shot_outputs("s1", episode_id="ep1", kind=ShotOutputKind.STILL)
    newest = env.store.list_shot_outputs(
        "s1", episode_id="ep1", kind=ShotOutputKind.STILL, latest=True,
    )
    assert len(everything) == 3
    assert len(newest) == 1
    assert newest[0].output_id == everything[-1].output_id


def test_list_shot_outputs_latest_respects_the_kind_filter(env) -> None:
    from orchestrator.domain.entities import ShotOutputKind

    _seed_blocking_shot(env)
    env.adapter.release.set()
    env.adapter.result_value = _still_result()
    env.runner.submit("p1", _still_request(env))
    env.runner.drain()

    assert env.store.list_shot_outputs(
        "s1", episode_id="ep1", kind=ShotOutputKind.MASTER, latest=True,
    ) == ()


