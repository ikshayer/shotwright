"""Jobs serialize by class, with queued turntable inspections ahead of production work.

Written from the patch spec only. The real JobRunner and JobQueue run against fake workers
that block on events, so start order is deterministic.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from orchestrator.platform.errors import JobError
from tests.service.test_adapter_integration import (  # noqa: F401  (autouse fixture)
    _render_payloads,
    _shot,
)

_PROP_TYPES = {"prop_mesh", "prop_turntable"}


class _MixedWorkers:
    """One fake worker for every kind; each job records its start, then blocks on the gate."""

    def __init__(self, base) -> None:
        self.base = base
        self.gate = threading.Event()
        self.started: list[str] = []
        self.first_entered = threading.Event()

    def _enter(self, job) -> None:
        self.started.append(job.job_id)
        self.first_entered.set()
        if not self.gate.wait(4):
            raise AssertionError("test never released the fake worker")

    def invoke(self, request, job, *, queue, cancel=None):
        self._enter(job)
        if job.type in _PROP_TYPES:
            return SimpleNamespace(mesh_path="props/x.glb", result_path="props/x.json")
        self.base.release.set()
        return self.base.invoke(request, job, queue=queue)

    def render_turntable_managed(self, request, job, *, queue, cancel=None):
        self._enter(job)
        return SimpleNamespace(image_path="props/x.png")

    def close(self) -> None:
        self.base.close()


def _prop_request(env, kind, record_id):
    return env.AdapterRequest(
        kind=kind, payload={}, record_id=record_id, record_version=0,
        episode_id=None, binding="project",
    )


def _drain(env) -> None:
    try:
        env.runner.drain()
    except JobError:
        pass  # prop jobs fed fake results may fail to persist; only start order matters here


@pytest.fixture
def workers(env) -> _MixedWorkers:
    mixed = _MixedWorkers(env.adapter)
    env.registry.adapter = mixed
    return mixed


def test_queued_turntable_starts_before_earlier_queued_mesh(env, workers) -> None:
    _shot(env.store)
    first = env.runner.submit("p1", env.request())  # render
    assert workers.first_entered.wait(5)
    second = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_MESH, "mesh-b"))
    third = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_TURNTABLE, "turn-c"))
    assert [first.state, second.state, third.state].count("queued") >= 2

    workers.gate.set()
    _drain(env)

    assert workers.started == [first.job_id, third.job_id, second.job_id]


def test_a_later_mesh_does_not_overtake_earlier_still_and_turntable(env, workers) -> None:
    _shot(env.store)
    blocker = env.runner.submit("p1", env.request())
    assert workers.first_entered.wait(5)
    turntable = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_TURNTABLE, "turn-1"))
    still = env.runner.submit("p1", env.request(record_id="s1"))
    mesh = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_MESH, "mesh-1"))

    workers.gate.set()
    _drain(env)

    assert workers.started == [
        blocker.job_id, turntable.job_id, still.job_id, mesh.job_id,
    ]


def test_a_cancelled_queued_job_of_another_kind_does_not_block_those_behind_it(
    env, workers,
) -> None:
    _shot(env.store)
    first = env.runner.submit("p1", env.request())
    assert workers.first_entered.wait(5)
    mesh = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_MESH, "mesh-x"))
    turntable = env.runner.submit("p1", _prop_request(env, env.AdapterKind.PROP_TURNTABLE, "turn-x"))
    last = env.runner.submit("p1", env.request())

    env.runner.cancel("p1", mesh.job_id)
    workers.gate.set()
    _drain(env)

    assert env.persisted_job(mesh.job_id).state == "cancelled"
    assert workers.started == [first.job_id, turntable.job_id, last.job_id]
    assert env.persisted_job(last.job_id).state == "completed"
