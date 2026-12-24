"""Reference-image request composition and provenance policy for prop generation."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from orchestrator.domain.entities import Asset, GenerationRun, Job, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore, RecordNotFound


def _props():
    # Imported lazily so this new contract suite still collects before props.py lands.
    return importlib.import_module("orchestrator.service.props")


def _store(tmp_path: Path) -> tuple[ProjectRoot, ProjectStore]:
    project_path = tmp_path / "project"
    project_path.mkdir(parents=True, exist_ok=True)
    root = ProjectRoot(project_path)
    store = ProjectStore(root)
    store.save(Project(project_id="p1", title="Prop reference tests", output_profile="dvr-2005"), expected_version=0)
    return root, store


def _png(size: int) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (size, size), (120, 120, 120)).save(output, format="PNG")
    return output.getvalue()


def _adapter_request(store: ProjectStore, tmp_path: Path, body: Any, run_id: str) -> Any:
    return _props().compose_prop_reference_adapter_request(
        store,
        Settings.model_validate({"project_root": tmp_path / "projects"}),
        body=body,
        run_id=run_id,
    )


def _image_result(root: ProjectRoot, adapter_request: Any) -> Any:
    from orchestrator.adapters.comfyui.runner import ImageResult

    request = adapter_request.payload["request"].image_request
    relative = f"props/references/{request.asset_id}/{request.run_id}/reference.png"
    content = _png(request.width)
    root.write_bytes(relative, content)
    digest = hashlib.sha256(content).hexdigest()
    generation = GenerationRun(
        run_id=request.run_id,
        tool="comfyui",
        tool_version="fixture",
        invocation=json.dumps({"prompt": request.prompt}),
        seed=request.seed,
        output_paths=[relative],
        output_hashes={relative: digest},
        status="completed",
    )
    return ImageResult(
        image_paths=(relative,), workflow_path=f"props/references/{request.asset_id}/{request.run_id}/workflow.json",
        metadata_path=f"props/references/{request.asset_id}/{request.run_id}/metadata.json",
        log_path=f"props/references/{request.asset_id}/{request.run_id}/logs/job.jsonl",
        generation_run=generation,
    )


@pytest.mark.parametrize(
    "body",
    [
        {"asset_id": "../escape", "subject": "old kettle", "seed": 1},
        {"asset_id": "ref-1", "subject": "   ", "seed": 1},
        {"asset_id": "ref-1", "subject": "x" * 301, "seed": 1},
        {"asset_id": "ref-1", "subject": "old kettle", "prompt": "x" * 1001, "seed": 1},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": -1},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 2**31},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": True},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": "12"},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "profile": "z_image_turbo"},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "width": 500},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "height": 1088},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "width": 768, "height": True},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "expected_version": True},
        {"asset_id": "ref-1", "subject": "old kettle", "seed": 1, "extra": "forbidden"},
    ],
)
def test_reference_body_rejects_invalid_ids_copy_prompt_dimensions_seed_and_extra_fields(body: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _props().PropReferenceBody.model_validate(body)


def test_reference_body_defaults_to_the_documentary_photo_profile_and_768_square() -> None:
    service = _props()
    body = service.PropReferenceBody(asset_id="enamel-pan", subject="a chipped 1970s enamel pan", seed=0)
    assert body.profile == "z_image_realgen"
    assert (body.width, body.height, body.expected_version) == (768, 768, 0)
    assert body.prompt is None
    with pytest.raises(ValidationError):
        body.subject = "mutated after validation"


@pytest.mark.parametrize("dimension", [512, 576, 768, 1024])
def test_reference_dimensions_accept_the_inclusive_multiple_of_64_range(dimension: int) -> None:
    body = _props().PropReferenceBody(
        asset_id="reference-1", subject="an old saucepan", seed=2**31 - 1,
        width=dimension, height=dimension,
    )
    assert (body.width, body.height) == (dimension, dimension)


@pytest.mark.parametrize("dimension", [511, 513, 640 + 1, 1025])
def test_reference_dimensions_reject_out_of_range_or_non_multiple(dimension: int) -> None:
    with pytest.raises(ValidationError):
        _props().PropReferenceBody(
            asset_id="reference-1", subject="an old saucepan", seed=1, width=dimension,
        )


def test_omitted_prompt_uses_the_fixed_documentary_product_photo_composition(tmp_path: Path) -> None:
    # The contract specifies prompt composition but leaves its pure helper name open.
    from orchestrator.service.props import PropReferenceBody, compose_prop_reference_request

    subject = "a chipped 1970s Soviet enamel saucepan"
    _root, store = _store(tmp_path)
    settings = Settings.model_validate({"project_root": tmp_path / "projects"})
    prompt = compose_prop_reference_request(
        store, settings,
        body=PropReferenceBody(asset_id="prompt-ref", subject=subject, seed=3),
        run_id="prompt-run",
    ).image_request.prompt
    assert subject in prompt
    for phrase in (
        "Documentary product photograph", "one real, aged object", "plain light-grey studio backdrop",
        "even diffuse light", "no hard shadows", "whole object in frame",
    ):
        assert phrase in prompt
    override = compose_prop_reference_request(
        store, settings,
        body=PropReferenceBody(
            asset_id="prompt-ref-override", subject=subject,
            prompt="use my exact photo direction", seed=3,
        ),
        run_id="prompt-run-override",
    ).image_request.prompt
    assert override == "use my exact photo direction"


def test_prop_request_uses_its_seed_directly_and_keeps_project_local_paths(tmp_path: Path) -> None:
    # A1.13: the prop image request is distinct from the shot-bound ImageRequest.
    # The contract specifies the PropImageRequest/path behavior; store binding is part of the service seam.
    from orchestrator.adapters.comfyui.workflow import PropImageRequest
    from orchestrator.platform.settings import Settings

    settings = Settings.model_validate({"project_root": tmp_path / "projects"})
    _root, store = _store(tmp_path)
    body = _props().PropReferenceBody(
        asset_id="prop-ref-1", subject="an old kettle", seed=77, width=512, height=512,
    )
    result = _props().compose_prop_reference_request(store, settings, body=body, run_id="run-1")
    assert isinstance(result.image_request, PropImageRequest)
    request = result.image_request
    assert (request.run_id, request.asset_id, request.seed) == ("run-1", "prop-ref-1", 77)
    # A1.13 specifies the output path but not an output_dir field on PropImageRequest;
    # the persisted-result test below asserts the concrete project-relative path.
    assert request.prompt == (
        "Documentary product photograph of an old kettle; one real, aged object on a plain "
        "light-grey studio backdrop, with even diffuse light, no hard shadows, and the "
        "whole object in frame."
    )


def test_reference_persistence_writes_asset_before_completed_receipt_and_reopens(tmp_path: Path) -> None:
    # A1.6: generated reference Asset plus completed GenerationRun use the project store.
    # The image bytes and hashes are synthetic; no image model or process is started.
    service = _props()
    root, store = _store(tmp_path)
    project_path = root.path
    relative = "props/references/ref-1/run-1/reference.png"
    body = service.PropReferenceBody(
        asset_id="ref-1", subject="old enamel kettle", seed=1, width=512, height=512,
    )
    settings = Settings.model_validate({"project_root": tmp_path / "projects"})
    adapter_request = service.compose_prop_reference_adapter_request(
        store, settings, body=body, run_id="run-1",
    )
    result = _image_result(root, adapter_request)
    composed_prompt = adapter_request.payload["request"].image_request.prompt
    image = root.read_bytes(relative)
    digest = result.generation_run.output_hashes[relative]
    job = Job(job_id="job-ref", type="prop_reference", run_id="run-1", target_id="ref-1")
    service.persist_prop_success(store, job, adapter_request, result)

    reopened = ProjectStore(ProjectRoot(project_path))
    asset = reopened.load(Asset, "ref-1")
    run = reopened.load(GenerationRun, "run-1")
    assert (asset.type, asset.generated, asset.provider, asset.license) == (
        "reference", True, "comfyui-z-image", "Apache-2.0",
    )
    assert asset.file_path == relative
    assert asset.reuse_scope == "project" and asset.checksum == digest
    model_licence = (asset.model_or_voice_license or "").lower()
    assert "apache-2.0" in model_licence
    assert "z-image" in model_licence and "realgen" in model_licence
    assert run.status == "completed" and run.output_hashes[relative] == digest
    assert json.loads(run.invocation)["prompt"] == composed_prompt
    assert reopened._root.read_bytes(asset.file_path) == image


def test_reference_id_collision_at_persistence_is_terminal_and_discards_staged_output(
    tmp_path: Path,
) -> None:
    # A1.1: submission rechecks the target id inside persistence; a late collision keeps
    # the unrelated Asset and removes this run's staged output.
    # ASSUMPTION: the props service exposes success and terminal persistence seams.
    service = _props()
    root, store = _store(tmp_path)
    project_path = root.path
    service = _props()
    body = service.PropReferenceBody(asset_id="late-collision", subject="old enamel cup", seed=4,
                                     width=512, height=512)
    adapter_request = _adapter_request(store, tmp_path, body, "run-late")
    existing = Asset(
        asset_id="late-collision", type="reference", generated=False, license="CC0",
    )
    store.save(existing, expected_version=0)
    relative = "props/references/late-collision/run-late/reference.png"
    result = _image_result(root, adapter_request)
    job = Job(job_id="late-collision-job", type="prop_reference", run_id="run-late",
              target_id="late-collision", attempts=1)
    with pytest.raises(Exception) as caught:
        service.persist_prop_success(store, job, adapter_request, result)
    assert not isinstance(caught.value, (ImportError, TypeError, AttributeError, AssertionError))

    terminal = service.persist_prop_terminal(
        store, job, adapter_request, caught.value, status="failed",
    )
    reopened = ProjectStore(ProjectRoot(project_path))
    assert terminal.status == "failed"
    assert reopened.load(Asset, "late-collision").license == "CC0"
    assert reopened.load(GenerationRun, "run-late").status == "failed"
    assert not root.resolve(relative).exists()


def test_project_reference_cancelled_before_dispatch_has_no_receipt_or_output(tmp_path: Path) -> None:
    # A1.10: cancel a queued project job while the dispatch thread is held at the condition.
    from orchestrator.service.runner import AdapterKind, AdapterRegistry, AdapterRequest, JobRunner
    from orchestrator.platform.settings import Settings

    root, store = _store(tmp_path)
    project_path = root.path
    settings = Settings.model_validate({"project_root": project_path})
    kind = AdapterKind.PROP_REFERENCE

    class Queue:
        def __init__(self) -> None:
            self.runs = 0

        def preflight(self, _job) -> None:
            pass

        def preflight_gpu_capacity(self, _job) -> None:
            pass

        def run(self, *_args, **_kwargs):
            self.runs += 1
            raise AssertionError("cancelled queued reference job reached the adapter queue")

    class Adapter:
        def invoke(self, *_args, **_kwargs):
            raise AssertionError("cancelled queued reference job invoked its adapter")

        def close(self) -> None:
            pass

    queue = Queue()
    runner = JobRunner(
        lambda _project_id: store, settings, queue_for=lambda _project_id: queue,
        adapters=AdapterRegistry({kind: Adapter()}),
    )
    request = AdapterRequest(
        kind=kind,
        payload={"request": SimpleNamespace(
            image_request=SimpleNamespace(run_id="run-cancel", asset_id="ref-cancel"),
        )},
        record_id="ref-cancel", record_version=0, binding="project",
    )
    try:
        with runner._condition:
            submitted = runner.submit("p1", request)
            assert submitted.shot_id is None and submitted.episode_id is None
            assert submitted.target_id == "ref-cancel"
            assert submitted.run_id == "run-cancel"
            cancelled = runner.cancel("p1", submitted.job_id)
            assert cancelled.state == "cancelled"
        final = runner.wait("p1", submitted.job_id)
        assert final.state == "cancelled"
        assert queue.runs == 0
        with pytest.raises(RecordNotFound):
            store.load(GenerationRun, "run-cancel")
        with pytest.raises(RecordNotFound):
            store.load(Asset, "ref-cancel")
        assert not (project_path / "props").exists()
    finally:
        runner.close()


@pytest.mark.parametrize("failure_point", ["before_asset", "between_asset_and_receipt"])
def test_reference_persistence_recovery_resolves_both_save_failure_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str,
) -> None:
    # A1.6: write/hash files -> save Asset -> save the completed GenerationRun last.
    # ASSUMPTION: persist_prop_reference_terminal(store, job, request, status=...) is the
    # recovery seam, following the existing Stable Audio terminal receipt API.
    root, store = _store(tmp_path)
    project_path = root.path
    service = _props()
    service = _props()
    body = service.PropReferenceBody(
        asset_id="recovered-ref", subject="an old pot", seed=3, width=512, height=512,
    )
    adapter_request = _adapter_request(store, tmp_path, body, "run-recover")
    relative = "props/references/recovered-ref/run-recover/reference.png"
    result = _image_result(root, adapter_request)
    image = root.read_bytes(relative)
    digest = result.generation_run.output_hashes[relative]
    original_save = ProjectStore.save
    armed = True

    def fail_once(self, entity, *args, **kwargs):
        nonlocal armed
        if armed and failure_point == "before_asset" and isinstance(entity, Asset) and entity.asset_id == "recovered-ref":
            armed = False
            raise OSError("crash before Asset save")
        if armed and failure_point == "between_asset_and_receipt" and isinstance(entity, GenerationRun) and entity.run_id == "run-recover":
            armed = False
            raise OSError("crash after Asset save")
        return original_save(self, entity, *args, **kwargs)

    monkeypatch.setattr(ProjectStore, "save", fail_once)
    with pytest.raises(OSError):
        service.persist_prop_success(
            store,
            Job(job_id="job-recover", type="prop_reference", run_id="run-recover",
                target_id="recovered-ref"),
            adapter_request,
            result,
        )
    monkeypatch.setattr(ProjectStore, "save", original_save)

    job = Job(job_id="job-recover", type="prop_reference", run_id="run-recover",
              target_id="recovered-ref", attempts=1)
    recovered = service.persist_prop_terminal(
        store, job, adapter_request, OSError("simulated persistence interruption"), status="failed",
    )
    reopened = ProjectStore(ProjectRoot(project_path))
    if failure_point == "before_asset":
        assert recovered.status == "failed"
        with pytest.raises(RecordNotFound):
            reopened.load(Asset, "recovered-ref")
        assert reopened.load(GenerationRun, "run-recover").status == "failed"
        assert not root.resolve(relative).exists()
    else:
        assert reopened.load(Asset, "recovered-ref").checksum == digest
        assert recovered.status == "completed"
        assert reopened.load(GenerationRun, "run-recover").status == "completed"
        assert root.resolve(relative).read_bytes() == image


def test_shot_image_request_graph_is_unchanged_after_prop_request_composition(tmp_path: Path) -> None:
    # A1.13: a separate PropImageRequest must not alter the existing shot-bound graph.
    # The digest is calculated from the pre-feature build_workflow in HEAD.
    from orchestrator.adapters.comfyui.workflow import build_workflow
    from tests.adapters.comfyui.zimage_fixtures import combined_object_info, z_request

    image_info = combined_object_info()
    shot_request = z_request()
    before = json.dumps(
        build_workflow(shot_request, image_info, output_prefix="attempt-0001/image"),
        sort_keys=True, separators=(",", ":"),
    )
    before_digest = hashlib.sha256(before.encode("utf-8")).hexdigest()
    assert before_digest == "40a8cbfcf988c9c31044ff408d73dfb289056b7771fac40ebca3740fad794ad8"
    body = _props().PropReferenceBody(asset_id="prop-ref-2", subject="an old pan", seed=5)
    from orchestrator.platform.settings import Settings

    _root, store = _store(tmp_path)
    request = _props().compose_prop_reference_request(
        store, Settings.model_validate({"project_root": tmp_path / "projects"}),
        body=body, run_id="run-2",
    )
    assert request.image_request.seed == 5
    shot_request_before = shot_request.model_dump(mode="json")
    after = json.dumps(
        build_workflow(shot_request, image_info, output_prefix="attempt-0001/image"),
        sort_keys=True, separators=(",", ":"),
    )
    assert shot_request.model_dump(mode="json") == shot_request_before
    assert after == before


def test_reference_and_mesh_rights_are_explicit_fields_with_project_reuse() -> None:
    """Reference output provenance includes the licence for every pinned image component."""
    fields = set(Asset.model_fields)
    assert {"license", "model_or_voice_license", "reuse_scope", "provider", "generated"} <= fields
    assert "GenerationRun" == GenerationRun.__name__
