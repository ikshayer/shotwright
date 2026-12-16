"""ComfyUI image jobs share the service runner's outer GPU lease."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from orchestrator.adapters.comfyui.workflow import ModelPin, PropImageRequest
from orchestrator.api.app import _RuntimeAdapter
from orchestrator.domain.entities import Episode, Project, Shot
from orchestrator.jobs.gpu_slot import GpuExecutionSlot
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.service.props import PropReferenceRequest
from orchestrator.service.runner import (
    AdapterKind,
    AdapterRegistry,
    AdapterRequest,
    JobRunner,
)
from tests.adapters.comfyui.test_runner_contract import FakeTransport, setup


class _DimensionAwareTransport(FakeTransport):
    """Use the graph's requested dimensions when materializing fake SaveImage output."""

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
        *,
        timeout: float = 5.0,
    ) -> dict[str, object]:
        response = super().request(method, path, payload, timeout=timeout)
        if method == "POST" and path == "/prompt":
            assert payload is not None
            graph = payload["prompt"]
            assert isinstance(graph, dict)
            dimensions = next(
                (
                    (inputs["width"], inputs["height"])
                    for node in graph.values()
                    if isinstance(node, dict)
                    and isinstance((inputs := node.get("inputs")), dict)
                    and isinstance(inputs.get("width"), int)
                    and isinstance(inputs.get("height"), int)
                ),
                None,
            )
            assert dimensions is not None
            assert self.image_relative is not None
            image_data = io.BytesIO()
            Image.new("RGB", dimensions, "#222").save(image_data, format="PNG")
            output_path = self.popen.output_dir / Path(self.image_relative)
            self.root.write_bytes(
                output_path.relative_to(self.root.path).as_posix(),
                image_data.getvalue(),
            )
        return response


class _Runtime:
    def __init__(self, adapter: Any) -> None:
        self.adapter, self.settings = adapter, adapter.settings

    def adapter_for(self, _root: ProjectRoot, _kind: AdapterKind) -> Any:
        return self.adapter

    def close(self) -> None:
        self.adapter.close()


def _prop_image_request(
    models: tuple[ModelPin, ...],
    *,
    run_id: str,
) -> PropImageRequest:
    return PropImageRequest(
        asset_id="prop-reference",
        run_id=run_id,
        prompt="Documentary photograph of an old kettle",
        seed=17,
        models=models,
        family="z_image",
        width=768,
        height=768,
    )


def _service_runner(
    tmp_path: Path,
    kind: AdapterKind,
) -> tuple[JobRunner, Any, Any, Any, Any]:
    project_path = tmp_path / "project"
    project_path.mkdir(parents=True)
    _root, settings, adapter, queue, _shot_job, shot_request, popen, transport = setup(
        project_path,
        transport_type=_DimensionAwareTransport,
    )
    slot_path = tmp_path / "gpu-slot-root"
    slot_path.mkdir()
    queue.lease.execution_slot = GpuExecutionSlot(
        ProjectRoot(slot_path),
    )
    store = queue.store
    store.save(Project(project_id="p1", title="Comfy service lease regression", output_profile="dvr-2005"), expected_version=0)
    if kind is AdapterKind.GENERATE:
        store.save(Episode(
            episode_id="ep1",
            project_id="p1",
            number=1,
            duration_target_sec=30,
        ), expected_version=0)
        shot = Shot(
            shot_id="shot-1",
            episode_id="ep1",
            duration_sec=10,
            degrade_seed=shot_request.degrade_seed, camera_profile="dvr-2005",
        )
        store.create(shot)
        store.revise(
            shot.model_copy(update={
                **shot.next_version(),
                "narrative_beat": "second version for generated still",
            }),
            expected_version=1,
        )
        request = AdapterRequest(
            kind=kind,
            payload=shot_request,
            record_id=shot_request.shot_id,
            record_version=shot_request.shot_version,
            episode_id="ep1",
        )
    else:
        prop_request = PropReferenceRequest(
            image_request=_prop_image_request(shot_request.models, run_id="prop-run-1"),
            subject="an old kettle",
            profile="z_image",
        )
        request = AdapterRequest(
            kind=kind,
            payload={"request": prop_request, "expected_version": 0},
            record_id=prop_request.image_request.asset_id,
            record_version=0,
            binding="project",
        )
    runtime = _Runtime(adapter)
    runner = JobRunner(
        lambda _project_id: store,
        settings,
        queue_for=lambda _project_id: queue,
        adapters=AdapterRegistry({kind: _RuntimeAdapter(runtime, kind)}),
    )
    return runner, request, popen, transport, queue


@pytest.mark.parametrize(
    "kind",
    [AdapterKind.GENERATE, AdapterKind.PROP_REFERENCE],
    ids=["shot-generate", "prop-reference"],
)
def test_service_runner_keeps_comfy_image_jobs_in_the_outer_gpu_lease(
    tmp_path: Path,
    kind: AdapterKind,
) -> None:
    runner, request, popen, transport, queue = _service_runner(tmp_path, kind)
    try:
        submitted = runner.submit("p1", request)
        final = runner.wait("p1", submitted.job_id)

        assert final.state == "completed", (final.error_kind, final.error_message)
        assert popen.calls, "ComfyUI worker was not launched through the service path"
        assert any(path == "/prompt" for _method, path, _payload, _timeout in transport.calls)
        assert queue.lease._owned is False
        assert queue.lease.execution_slot is not None
        assert queue.lease.execution_slot._handle is None
    finally:
        runner.close()


def test_generate_managed_refuses_without_owned_lease_and_launches_nothing(
    tmp_path: Path,
) -> None:
    _root, _settings, adapter, queue, job, request, popen, _transport = setup(tmp_path)

    with pytest.raises((ValueError, JobError)) as caught:
        adapter.generate_managed(request, job, queue=queue)

    if isinstance(caught.value, JobError):
        assert caught.value.kind is JobErrorKind.INTERNAL
    assert queue.lease._owned is False
    assert popen.calls == []
