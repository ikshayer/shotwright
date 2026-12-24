"""Independent spec test: the Location builder's real staging path, with only the process launch faked.

Nothing else is stubbed: the host-side preparation (staging folder, script and helper
copies, ``input/author_payload.json``, ``input/inspection_payload.json``), the hand-off of
the author's ``structure.blend`` to inspection, the preview/report acceptance and the final
copy into ``generations/<run_id>/`` all run for real. The narrowest seam is the AppContainer
launch (``launch_appcontainer_process``) plus the profile/ACL/readiness calls that need
Windows; they are replaced here, and the fake process plays the author phase and the
inspection phase from the payload files the builder wrote.

Where this stops: no Blender runs, so the structure.blend is a placeholder and the
inspector report is synthesised by the fake (including ``structure_blend_sha256``, which the
fake computes from the very file the inspection payload points at -- the builder compares it
with its own hash of the copy it staged).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from orchestrator.adapters.blender import location_builder
from orchestrator.adapters.blender.location_builder import LocationBuildAdapter, LocationBuildRequest
from orchestrator.domain.entities import Job
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import parse_settings
from orchestrator.store.json_store import ProjectStore
from tests.location_support import make_location

_BLENDER_DIR = Path(location_builder.__file__).parent
_AUTHOR_BLEND_BYTES = b"BLENDER-v500 placeholder written by the fake author phase"
_RUN_ID = "build-staging-1"


def _payload_keys(script: str) -> tuple[set[str], set[str]]:
    """(required, optional) payload keys a trusted script reads, from its source."""
    source = (_BLENDER_DIR / script).read_text(encoding="utf-8")
    required = set(re.findall(r'payload\["(\w+)"\]', source))
    optional = set(re.findall(r'payload\.get\("(\w+)"', source))
    return required, optional - required


def _inside(path: str | Path, folder: str | Path) -> bool:
    return Path(path).resolve().is_relative_to(Path(folder).resolve())


class _FakeProcess:
    pid = 4242

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    def close(self) -> None:
        pass


class _FakeSandbox:
    """Stands in for ``launch_appcontainer_process`` and plays both Blender phases."""

    def __init__(self) -> None:
        self.launches: list[dict[str, object]] = []
        self.author_payload: dict[str, object] = {}
        self.inspection_payload: dict[str, object] = {}
        self.inspected_blend_bytes: bytes | None = None
        self.accepted_report_blend_hash: str | None = None

    def __call__(self, argv, *, profile_sid, cwd, environment, stdout_path, stderr_path):
        script = Path(argv[argv.index("--python") + 1])
        payload_path = Path(argv[-1])
        assert argv[-2] == "--", "the payload path must follow the Blender -- separator"
        assert script.is_file() and payload_path.is_file(), "script and payload must exist before launch"
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        self.launches.append({"script": script.name, "payload": payload, "cwd": Path(cwd)})
        Path(stdout_path).write_text("", encoding="utf-8")
        Path(stderr_path).write_text("", encoding="utf-8")
        if script.name == "location_worker.py":
            self.author_payload = payload
            blend = Path(payload["blend_path"])
            blend.parent.mkdir(parents=True, exist_ok=True)
            blend.write_bytes(_AUTHOR_BLEND_BYTES)
        elif script.name == "location_inspector.py":
            self.inspection_payload = payload
            self._play_inspection(payload)
        else:
            raise AssertionError(f"unexpected script launched: {script}")
        return _FakeProcess(0)

    def _play_inspection(self, payload: dict[str, object]) -> None:
        from PIL import Image

        blend = Path(payload["blend_path"])
        assert blend.is_file(), "inspection must be handed a structure.blend that exists"
        self.inspected_blend_bytes = blend.read_bytes()
        previews = []
        for path in [*payload["preview_paths"], payload["flat_plan_path"]]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (640, 360), (40, 40, 40)).save(path, format="PNG")
            previews.append({"name": Path(path).stem, "path": path})
        digest = hashlib.sha256(self.inspected_blend_bytes).hexdigest()
        report = {
            "schema_version": 1,
            "success": True,
            "opened_structure": True,
            "author_folder_reparse_found": False,
            "structure_blend_sha256": digest,
            "objects": [], "lights": [], "materials": [],
            "overall_bounds": None, "content_bounds": None,
            "previews": previews,
        }
        Path(payload["report_path"]).write_text(json.dumps(report), encoding="utf-8")


def _build(tmp_path: Path, monkeypatch):
    (tmp_path / "project").mkdir()
    root = ProjectRoot(tmp_path / "project")
    blender = tmp_path / "blender.exe"
    blender.write_bytes(b"x")
    settings = parse_settings({"binaries": {"blender_exe": str(blender)}})
    store = ProjectStore(root)
    store.create(make_location("loc-stage"))
    adapter = LocationBuildAdapter(root, settings, store=store)

    sandbox = _FakeSandbox()
    identity = SimpleNamespace(sid_text="S-1-15-2-1", sid_handle=0, close=lambda: None)
    monkeypatch.setattr(location_builder, "launch_appcontainer_process", sandbox)
    monkeypatch.setattr(location_builder, "ensure_appcontainer_profile", lambda _name: identity)
    monkeypatch.setattr(location_builder, "prepare_profile_caches", lambda _name: tmp_path / "cache")
    monkeypatch.setattr(location_builder, "check_blender_appcontainer_readiness", lambda _exe: None)
    monkeypatch.setattr(location_builder, "grant_run_access", lambda *_a, **_k: None)

    queue = SimpleNamespace(
        root=root, settings=settings,
        lease=SimpleNamespace(worker=adapter.worker, _owned=True),
    )
    request = LocationBuildRequest(location_id="loc-stage", location_version=1, run_id=_RUN_ID)
    job = Job(job_id="job-stage", type="blender_location_build", run_id=_RUN_ID, target_id="loc-stage")
    result = adapter.build_managed(request, job, queue=queue)
    return root, sandbox, result


def test_real_staging_path_writes_payloads_the_worker_and_inspector_can_read(tmp_path, monkeypatch) -> None:
    root, sandbox, result = _build(tmp_path, monkeypatch)

    assert [item["script"] for item in sandbox.launches] == ["location_worker.py", "location_inspector.py"], (
        "the build must run the author phase and then a separate inspection phase"
    )
    author, inspection = sandbox.author_payload, sandbox.inspection_payload

    # Every key the trusted scripts read must be provided by the builder.
    for script, payload in (("location_worker.py", author), ("location_inspector.py", inspection)):
        required, optional = _payload_keys(script)
        assert required, f"could not derive the keys {script} reads"
        missing = required - payload.keys()
        assert not missing, f"the builder's payload for {script} lacks required keys {sorted(missing)}"
        # Optional keys are read with .get(); the builder is still expected to supply them.
        assert not (optional - payload.keys() - {"preview_views"}), (
            f"{script} reads optional keys the builder never sets: {sorted(optional - payload.keys())}"
        )
    assert inspection["author_folder_reparse_found"] is False
    assert inspection["project_root"] == str(root.path), "the inspector requires the durable project root"

    stage = Path(sandbox.launches[0]["cwd"]).parents[1]  # <stage>/work/author
    assert _inside(stage, root.path / "tmp" / "location-build-staging")
    # Paths the scripts act on stay inside the staging folder.
    for key in ("input_dir", "author_dir", "script_path", "temp_dir", "blend_path"):
        assert _inside(author[key], stage), f"author payload {key} escapes staging: {author[key]}"
    inspector_required, _ = _payload_keys("location_inspector.py")
    for key in sorted(inspector_required & inspection.keys() - {"preview_paths"}):
        assert _inside(inspection[key], stage), f"inspection payload {key} escapes staging: {inspection[key]}"
    assert all(_inside(path, inspection["inspection_dir"]) for path in inspection["preview_paths"])
    assert _inside(inspection["report_path"], inspection["inspection_dir"])
    assert len(inspection["preview_paths"]) == 5, "the default build renders five preview views"
    assert isinstance(author["seed"], int)

    # The author writes the structure into the author folder, where the host collects it.
    assert Path(author["blend_path"]).resolve() == (Path(author["author_dir"]) / "structure.blend").resolve()
    assert (Path(author["script_path"]).name, Path(author["script_path"]).parent) == (
        "structure_script.py", Path(author["input_dir"]),
    )

    # The blend the author wrote is the one handed to inspection, and the one published.
    assert sandbox.inspected_blend_bytes == _AUTHOR_BLEND_BYTES
    assert not _inside(inspection["blend_path"], author["author_dir"]), (
        "inspection must read a host copy, not the author-writable folder"
    )

    assert result.success, f"{result.error_kind}: {result.error_message}"
    assert root.read_bytes(f"generations/{_RUN_ID}/structure.blend") == _AUTHOR_BLEND_BYTES
    assert result.report["structure_blend_sha256"] == hashlib.sha256(_AUTHOR_BLEND_BYTES).hexdigest()
