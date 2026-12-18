from __future__ import annotations

from pathlib import Path

from orchestrator.api.app import OperationContext
from orchestrator.api.cli import command_names
from orchestrator.api.routes import OPERATIONS
from orchestrator.domain.entities import Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.settings import Settings
from orchestrator.store.json_store import ProjectStore


def test_reconcile_jobs_is_shared_by_http_cli_and_reports_protected_owners(tmp_path: Path) -> None:
    (tmp_path / "p1").mkdir()
    root = ProjectRoot(tmp_path)
    ProjectStore(ProjectRoot(tmp_path / "p1")).save(
        Project(project_id="p1", title="reconcile API test", output_profile="dvr-2005"), expected_version=0,
    )

    class Runner:
        def __init__(self) -> None:
            self.events: list[str] = []

        def ensure_project_reconciled(self, project_id: str, *, store) -> None:
            assert project_id == "p1"
            assert store._root.path == tmp_path / "p1"
            self.events.append("startup")

        def reconcile_project(self, project_id: str) -> dict[str, object]:
            assert project_id == "p1"
            self.events.append("explicit")
            return {
                "project_id": project_id,
                "failed_jobs": [],
                "protected_jobs": [{"job_id": "live", "reason": "owner process is alive"}],
                "runtime_removed": [],
                "runtime_skipped": [],
                "stale_gpu_lease_released": False,
                "errors": [],
            }

    runner = Runner()
    context = OperationContext(Settings(project_root=tmp_path), root, job_runner=runner)  # type: ignore[arg-type]
    operation = next(item for item in OPERATIONS if item.name == "reconcile_jobs")
    context.invoke("load_project", {"project_id": "p1"})
    assert runner.events == [], "a read must not reconcile"
    context.ensure_project_reconciled("cancel_job", {"project_id": "p1", "job_id": "j"})
    context.ensure_project_reconciled("cancel_job", {"project_id": "p1", "job_id": "j"})
    assert runner.events == [], "cancellation must not wait on whole-project reconciliation"
    context.ensure_project_reconciled("create_episode", {"project_id": "p1"})
    result = context.invoke("reconcile_jobs", {"project_id": "p1"})

    assert operation.method == "POST"
    assert operation.path == "/projects/{project_id}/jobs/reconcile"
    assert operation.request_model is not None
    assert "reconcile_jobs" in command_names()
    assert runner.events == ["startup", "explicit"]
    assert result["protected_jobs"] == [{"job_id": "live", "reason": "owner process is alive"}]


def test_http_reconciliation_needs_a_mutation_and_never_runs_on_the_event_loop(tmp_path: Path) -> None:
    import asyncio

    from fastapi.testclient import TestClient

    from orchestrator.api.app import create_app
    from tests.api.conftest import LOOPBACK_BASE, TOKEN, TOKEN_HEADER

    (tmp_path / "p1").mkdir()
    ProjectStore(ProjectRoot(tmp_path / "p1")).save(
        Project(project_id="p1", title="event loop test", output_profile="dvr-2005"), expected_version=0,
    )

    def on_event_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    class Runner:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        def ensure_project_reconciled(self, project_id: str, *, store) -> None:
            self.calls.append(("startup", on_event_loop()))

        def reconcile_project(self, project_id: str) -> dict[str, object]:
            self.calls.append(("explicit", on_event_loop()))
            return {"project_id": project_id, "failed_jobs": [], "protected_jobs": [],
                    "runtime_removed": [], "runtime_skipped": [],
                    "stale_gpu_lease_released": False, "errors": []}

    runner = Runner()
    app = create_app(Settings(project_root=tmp_path), TOKEN, job_runner=runner)  # type: ignore[arg-type]
    with TestClient(app, base_url=LOOPBACK_BASE, raise_server_exceptions=False) as client:
        headers = {TOKEN_HEADER: TOKEN}
        # Tokenless reads must stay side-effect free.
        assert client.get("/projects/p1").status_code == 200
        client.get("/projects/p1/jobs")
        assert runner.calls == []
        # Cancellation skips whole-project reconciliation. An ordinary mutation starts
        # it off-loop; explicit reconciliation remains available separately.
        episode = {"episode": {
            "episode_id": "ep1", "project_id": "p1", "number": 1, "duration_target_sec": 30,
        }}
        assert client.post("/projects/p1/episodes", json=episode).status_code == 401
        assert runner.calls == [], "an unauthenticated mutation must not reconcile"
        response = client.post("/projects/p1/episodes", headers=headers, json=episode)
        assert response.status_code == 200, response.text
        assert client.post("/projects/p1/jobs/reconcile", headers=headers, json={}).status_code == 200

    assert [name for name, _ in runner.calls] == ["startup", "explicit"]
    assert [name for name, on_loop in runner.calls if on_loop] == []
