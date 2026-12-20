"""Spec-independent tests: ComfyUI history polls survive transient failures while the worker lives."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from orchestrator.adapters.comfyui import runtime
from orchestrator.adapters.comfyui.runtime import (
    HISTORY_POLL_BACKOFF,
    HISTORY_POLL_TIMEOUT,
    HISTORY_UNKNOWN_LIVENESS_LIMIT,
    HistoryPollGuard,
)
from orchestrator.adapters.comfyui.trellis_runner import TrellisAdapter
from orchestrator.platform.errors import JobError, JobErrorKind


def _timeout() -> JobError:
    return JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI request failed: timed out")


class FakeTransport:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def request(self, method, path, payload=None, *, timeout=5.0):
        self.calls.append((method, path, timeout))
        if path == "/interrupt":
            return {}
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


class AliveWorker:
    child_pid = 1234
    child_returncode = None


class ExitedWorker:
    child_pid = None
    child_returncode = 7


class UnknownWorker:
    pass


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_constants_sane():
    assert HISTORY_POLL_TIMEOUT > 5
    assert HISTORY_POLL_BACKOFF > 0
    assert HISTORY_UNKNOWN_LIVENESS_LIMIT >= 600 - 1


def test_alive_worker_timeouts_then_success():
    done = {"p": {"status": {"completed": True}}}
    guard = HistoryPollGuard(FakeTransport([_timeout(), _timeout(), done]), AliveWorker())
    assert guard.poll("p") is None
    assert guard.poll("p") is None
    assert guard.poll("p") == done


def test_alive_worker_never_fails_regardless_of_duration():
    clock = Clock()
    guard = HistoryPollGuard(FakeTransport([_timeout()]), AliveWorker(), clock=clock)
    for _ in range(5):
        assert guard.poll("p") is None
        clock.now += 10_000


def test_alive_worker_retry_is_noted():
    notes = []
    guard = HistoryPollGuard(FakeTransport([_timeout()]), AliveWorker(), note=notes.append)
    guard.poll("p")
    assert notes


def test_poll_uses_history_path_and_long_timeout():
    transport = FakeTransport([{}])
    HistoryPollGuard(transport, AliveWorker()).poll("abc")
    assert transport.calls == [("GET", "/history/abc", HISTORY_POLL_TIMEOUT)]


def test_exited_worker_fails_with_exit_code():
    guard = HistoryPollGuard(FakeTransport([_timeout()]), ExitedWorker())
    with pytest.raises(JobError) as info:
        guard.poll("p")
    assert info.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert "exit" in str(info.value).lower()
    assert "7" in str(info.value)


def test_unknown_liveness_tolerated_until_limit_then_fails():
    clock = Clock()
    guard = HistoryPollGuard(FakeTransport([_timeout()]), UnknownWorker(), clock=clock)
    assert guard.poll("p") is None
    clock.now += HISTORY_UNKNOWN_LIVENESS_LIMIT - 5
    assert guard.poll("p") is None
    clock.now += 10
    with pytest.raises(JobError) as info:
        guard.poll("p")
    assert info.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert "liveness" in str(info.value).lower() or "determin" in str(info.value).lower()


def test_failing_since_resets_after_success():
    clock = Clock()
    transport = FakeTransport([_timeout(), {"ok": 1}, _timeout(), _timeout()])
    guard = HistoryPollGuard(transport, UnknownWorker(), clock=clock)
    assert guard.poll("p") is None
    clock.now += HISTORY_UNKNOWN_LIVENESS_LIMIT - 1
    assert guard.poll("p") == {"ok": 1}
    clock.now += 100
    assert guard.poll("p") is None  # new failure window starts here
    clock.now += HISTORY_UNKNOWN_LIVENESS_LIMIT - 1
    assert guard.poll("p") is None


@pytest.mark.parametrize("worker", [AliveWorker(), ExitedWorker(), UnknownWorker()])
@pytest.mark.parametrize("kind,message", [
    (JobErrorKind.WORKER_UNREACHABLE, "ComfyUI HTTP 503"),
    (JobErrorKind.WORKER_UNREACHABLE, "ComfyUI HTTP 500"),
    (JobErrorKind.PROVIDER_HTTP_4XX, "ComfyUI HTTP 404"),
    (JobErrorKind.PROVIDER_RATE_LIMIT, "ComfyUI HTTP 429"),
])
def test_http_errors_propagate_immediately(worker, kind, message):
    guard = HistoryPollGuard(FakeTransport([JobError(kind, message)]), worker)
    with pytest.raises(JobError) as info:
        guard.poll("p")
    assert info.value.kind is kind
    assert message in str(info.value)


def test_malformed_response_error_propagates():
    err = JobError(JobErrorKind.CORRUPT_ARTIFACT, "ComfyUI returned invalid JSON")
    guard = HistoryPollGuard(FakeTransport([err]), AliveWorker())
    with pytest.raises(JobError) as info:
        guard.poll("p")
    assert info.value.kind is JobErrorKind.CORRUPT_ARTIFACT


# ---- TRELLIS runner level ----

def _adapter(transport, worker, cancel=None):
    adapter = object.__new__(TrellisAdapter)
    adapter.transport = transport
    adapter._control = worker
    adapter._cancel = cancel
    adapter._queue = None
    adapter._token = None
    adapter._active_prompt = None
    return adapter


def _job():
    return SimpleNamespace(job_id="j1", run_id="r1", progress=0.0, resource_metrics={}, current_phase="running")


@pytest.fixture
def fast_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    # make backoff deadlines elapse quickly regardless of real time
    ticks = iter(range(0, 10**9))
    real = time.monotonic
    state = {"offset": 0.0}

    def mono():
        state["offset"] += 0.5
        return real() + state["offset"]

    monkeypatch.setattr(time, "monotonic", mono)
    return state


DONE = {"p1": {"status": {"completed": True, "status_str": "success"}, "outputs": {}}}


def test_trellis_wait_history_survives_timeouts_and_completes(fast_sleep):
    transport = FakeTransport([_timeout(), _timeout(), DONE])
    adapter = _adapter(transport, AliveWorker())
    assert adapter._wait_history("p1", _job()) == DONE["p1"]
    assert len([c for c in transport.calls if c[1] == "/history/p1"]) == 3


def test_trellis_wait_history_exited_worker_fails(fast_sleep):
    adapter = _adapter(FakeTransport([_timeout()]), ExitedWorker())
    with pytest.raises(JobError) as info:
        adapter._wait_history("p1", _job())
    assert info.value.kind is JobErrorKind.WORKER_UNREACHABLE
    assert "7" in str(info.value)


def test_trellis_wait_history_http_5xx_fails(fast_sleep):
    err = JobError(JobErrorKind.WORKER_UNREACHABLE, "ComfyUI HTTP 502")
    adapter = _adapter(FakeTransport([err]), AliveWorker())
    with pytest.raises(JobError) as info:
        adapter._wait_history("p1", _job())
    assert "HTTP 502" in str(info.value)


def test_trellis_cancel_during_backoff_raises_cancelled_promptly(fast_sleep):
    transport = FakeTransport([_timeout()])
    state = {"cancel": False}

    def cancel():
        return state["cancel"]

    adapter = _adapter(transport, AliveWorker(), cancel=cancel)
    original = transport.request

    def request(method, path, payload=None, *, timeout=5.0):
        try:
            return original(method, path, payload, timeout=timeout)
        finally:
            if path.startswith("/history"):
                state["cancel"] = True  # cancel arrives right after the failed poll

    transport.request = request
    with pytest.raises(JobError) as info:
        adapter._wait_history("p1", _job())
    assert info.value.kind is JobErrorKind.CANCELLED
    assert len([c for c in transport.calls if c[1].startswith("/history")]) == 1
