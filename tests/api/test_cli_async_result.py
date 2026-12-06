"""The CLI's completed response keeps the identifiers its submission returned."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from orchestrator.api import cli as cli_module
from tests.api.test_parity import _cli, _runner_and_command


class _FinishedRunner:
    def __init__(self) -> None:
        self.shut_down = False

    def wait(self, project_id: str, job_id: str) -> Any:
        return SimpleNamespace(job_id=job_id, state="completed", error_kind=None,
                               shot_id=None, run_id="mesh-run-7")

    def shutdown(self) -> None:
        self.shut_down = True


def test_completed_prop_mesh_cli_response_keeps_the_run_id_for_the_next_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner_stub = _FinishedRunner()
    submissions: list[tuple[str, dict[str, Any]]] = []

    class _Context:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.job_runner = runner_stub

        def invoke(self, operation: str, payload: dict[str, Any]) -> dict[str, Any]:
            submissions.append((operation, payload))
            return {"job_id": "job-7", "state": "queued", "run_id": "mesh-run-7",
                    "target_id": "mesh-run-7"}

    monkeypatch.setattr(cli_module, "OperationContext", _Context)
    runner, cli = _runner_and_command(_cli())

    result = runner.invoke(cli, [
        "generate-prop-mesh", "--project-id", "p1", "--json",
        "--data", json.dumps({"reference_asset_id": "kettle-ref"}),
    ])

    assert result.exit_code == 0, result.output
    assert submissions and submissions[0][0] == "generate_prop_mesh"
    assert runner_stub.shut_down
    assert json.loads(result.output) == {
        "job_id": "job-7", "state": "completed", "run_id": "mesh-run-7", "target_id": "mesh-run-7",
    }
