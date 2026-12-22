"""S8 item 3: the prop-reference RAM reservation comes from the profile.

Written from the S8 spec only. Fake workers; no ComfyUI, GPU or weights.
"""

from __future__ import annotations

import threading
from types import MappingProxyType, SimpleNamespace

import pytest

from orchestrator.adapters.comfyui.profiles import PROFILES
from orchestrator.domain.entities import Project
from orchestrator.platform.errors import JobError
from orchestrator.service import props

# Size of the Z-Image files on disk. The spec says reference jobs succeeded with less free.
_WEIGHTS_GB = 14.9


def _body(profile: str) -> props.PropReferenceBody:
    return props.PropReferenceBody(asset_id="prop-a", subject="brass bell", seed=1, profile=profile)


def _with_ram(monkeypatch: pytest.MonkeyPatch, values: dict[str, float]) -> None:
    patched = MappingProxyType({
        name: profile.model_copy(update={"required_ram_gb": values[name]})
        for name, profile in PROFILES.items()
    })
    monkeypatch.setattr(props, "PROFILES", patched)


@pytest.fixture
def project(env):
    env.store.save(Project(project_id="p1", title="S8", output_profile="dvr-2005"),
                   expected_version=0)
    return env


@pytest.mark.parametrize("profile", ["z_image", "z_image_realgen"])
def test_the_reference_reservation_is_read_from_the_chosen_profile(
    project, monkeypatch: pytest.MonkeyPatch, profile: str,
) -> None:
    _with_ram(monkeypatch, {"z_image": 3.25, "z_image_realgen": 4.5})
    request = props.compose_prop_reference_adapter_request(
        project.store, project.settings, body=_body(profile), run_id="run-a",
    )
    assert request.required_ram_gb == {"z_image": 3.25, "z_image_realgen": 4.5}[profile]


def test_an_explicit_reservation_overrides_the_profile(
    project, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_ram(monkeypatch, {"z_image": 3.25, "z_image_realgen": 4.5})
    request = props.compose_prop_reference_adapter_request(
        project.store, project.settings, body=_body("z_image"), run_id="run-a",
        required_ram_gb=1.0,
    )
    assert request.required_ram_gb == 1.0


@pytest.mark.parametrize("profile", ["z_image", "z_image_realgen"])
@pytest.mark.parametrize("free_ram_gb", [14.8, 10.0])
def test_a_reference_job_is_not_held_back_below_the_weight_size(
    project, profile: str, free_ram_gb: float,
) -> None:
    env = project
    assert free_ram_gb < _WEIGHTS_GB
    env.host.ram_gb = free_ram_gb
    env._queue.admission_wait_seconds = None  # as in production: a shortage waits
    invoked = threading.Event()

    class _Worker:
        def generate_managed(self, request, job, *, queue, cancel=None):
            invoked.set()
            return SimpleNamespace(image_paths=["props/x.png"])

        def invoke(self, request, job, *, queue, cancel=None):
            invoked.set()
            return SimpleNamespace(mesh_path="props/x.png", result_path="props/x.png")

        def close(self) -> None:
            pass

    env.registry.adapter = _Worker()
    request = props.compose_prop_reference_adapter_request(
        env.store, env.settings, body=_body(profile), run_id="run-a",
    )
    job = env.runner.submit("p1", request)
    try:
        assert invoked.wait(10), (
            f"held back with {free_ram_gb} GB free: {env.persisted_job(job.job_id).waiting_for}"
        )
        try:
            env.runner.drain()
        except JobError:
            pass  # the fake result cannot be persisted; admission is what is tested
    finally:
        if not invoked.is_set():
            env.runner.cancel("p1", job.job_id)
