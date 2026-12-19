"""Round 1a item B1: one ComfyUI per (root, port), shared by Z-Image and Stable Audio.

Written from the round 1a brief only. The two workers below stand in for the Z-Image runtime
and the Stable Audio runtime: same ComfyUI root and port, different runtime directories and
identities. The child processes are tiny sleeping Python interpreters; no ComfyUI starts.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest

from orchestrator.adapters.comfyui import runtime
from orchestrator.adapters.comfyui.runtime import ComfyUIProfile, OwnedComfyWorker
from orchestrator.platform.errors import JobError, JobErrorKind

PORT = 18188


class FakeHost:
    """Pretends a TCP listener exists exactly while a recorded process is alive."""

    def __init__(self) -> None:
        self.listeners: dict[int, int] = {}  # port -> pid
        self.spawned: list[subprocess.Popen[bytes]] = []
        self.foreign: dict[int, tuple[int | None, str | None]] = {}

    def is_alive(self, pid: int) -> bool:
        try:
            process = psutil.Process(pid)
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def port_open(self, port: int) -> bool:
        if port in self.foreign:
            return True
        pid = self.listeners.get(port)
        return pid is not None and self.is_alive(pid)

    def find_listener(self, port: int) -> tuple[int | None, str | None]:
        if port in self.foreign:
            return self.foreign[port]
        pid = self.listeners.get(port)
        if pid is not None and self.is_alive(pid):
            return pid, "python.exe"
        return None, None

    def cleanup(self) -> None:
        for child in self.spawned:
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover - last resort
                pass


class FakeTransport:
    def __init__(self, runtime_dir: Path, port: int) -> None:
        self.runtime_dir, self.port = runtime_dir, port

    def request(self, method: str, path: str, payload=None, *, timeout: float = 5.0) -> dict:
        assert path == "/system_stats"
        return {"system": {
            "comfyui_version": runtime.COMFYUI_VERSION,
            "argv": ["main.py", "--base-directory", str(self.runtime_dir),
                     "--port", str(self.port), "--cuda-device", "0"],
        }}


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHost]:
    fake = FakeHost()
    monkeypatch.setattr(runtime, "_port_open", fake.port_open)
    monkeypatch.setattr(runtime, "_find_listening_pid", fake.find_listener)
    yield fake
    fake.cleanup()


def _worker(host: FakeHost, tmp_path: Path, name: str, *, port: int = PORT,
            root: Path | None = None) -> OwnedComfyWorker:
    comfy_root = root or (tmp_path / "ComfyUI_windows_portable")
    runtime_dir = tmp_path / "runtime" / name
    runtime_dir.mkdir(parents=True, exist_ok=True)
    profile = ComfyUIProfile(
        root=comfy_root, python_exe=comfy_root / "python_embeded" / "python.exe", port=port,
    )

    def popen(command, **kwargs):
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        host.spawned.append(child)
        host.listeners[port] = child.pid
        return child

    return OwnedComfyWorker(
        lambda: ["main.py", "--base-directory", str(runtime_dir), "--port", str(port),
                 "--cuda-device", "0"],
        FakeTransport(runtime_dir, port),  # type: ignore[arg-type]
        popen=popen, runtime_dir=runtime_dir, server_log=runtime_dir / "server.log",
        profile=profile,
    )


def test_stable_audio_after_a_warm_z_image_child_is_not_an_unowned_process(
    host: FakeHost, tmp_path: Path,
) -> None:
    z_image = _worker(host, tmp_path, "zimage")
    stable_audio = _worker(host, tmp_path, "stable-audio")
    try:
        z_image.ensure_ready("z-image-identity")
        assert z_image.child_pid is not None, "the Z-Image child stays warm after its job"
        # Test 3 and 4: every Stable Audio job after that failed with this error.
        stable_audio.ensure_ready("stable-audio-identity")
        assert stable_audio.child_pid is not None
    finally:
        stable_audio.close()
        z_image.close()


def test_there_is_only_one_comfyui_child_per_root_and_port_after_a_hand_off(
    host: FakeHost, tmp_path: Path,
) -> None:
    z_image = _worker(host, tmp_path, "zimage")
    stable_audio = _worker(host, tmp_path, "stable-audio")
    try:
        z_image.ensure_ready("z")
        first_child = z_image.child_pid
        assert first_child is not None
        stable_audio.ensure_ready("sa")
        assert not host.is_alive(first_child), "the previous owner's child must be stopped"
        assert z_image.child_pid is None
        assert stable_audio.child_pid is not None and host.is_alive(stable_audio.child_pid)
    finally:
        stable_audio.close()
        z_image.close()


def test_alternating_between_the_two_runtimes_keeps_working(host: FakeHost, tmp_path: Path) -> None:
    z_image = _worker(host, tmp_path, "zimage")
    stable_audio = _worker(host, tmp_path, "stable-audio")
    try:
        for _ in range(3):
            z_image.ensure_ready("z")
            assert z_image.child_pid is not None
            stable_audio.ensure_ready("sa")
            assert stable_audio.child_pid is not None
    finally:
        stable_audio.close()
        z_image.close()


def test_closing_the_previous_owner_does_not_stop_the_new_owners_child(
    host: FakeHost, tmp_path: Path,
) -> None:
    z_image = _worker(host, tmp_path, "zimage")
    stable_audio = _worker(host, tmp_path, "stable-audio")
    try:
        z_image.ensure_ready("z")
        stable_audio.ensure_ready("sa")
        sa_child = stable_audio.child_pid
        assert sa_child is not None
        z_image.close()
        assert host.is_alive(sa_child)
        assert stable_audio.child_pid == sa_child
    finally:
        stable_audio.close()


def test_a_runtime_reuses_its_own_warm_child_for_the_same_identity(
    host: FakeHost, tmp_path: Path,
) -> None:
    worker = _worker(host, tmp_path, "zimage")
    try:
        worker.ensure_ready("same")
        child = worker.child_pid
        worker.ensure_ready("same")
        assert worker.child_pid == child
        assert len(host.spawned) == 1
    finally:
        worker.close()


def test_workers_on_a_different_port_do_not_disturb_each_other(
    host: FakeHost, tmp_path: Path,
) -> None:
    main = _worker(host, tmp_path, "main", port=PORT)
    other = _worker(host, tmp_path, "trellis", port=PORT + 1)
    try:
        main.ensure_ready("m")
        other.ensure_ready("t")
        assert main.child_pid is not None and other.child_pid is not None
        assert host.is_alive(main.child_pid) and host.is_alive(other.child_pid)
    finally:
        other.close()
        main.close()


def test_a_genuinely_foreign_process_is_refused_with_the_port_and_pid(
    host: FakeHost, tmp_path: Path,
) -> None:
    host.foreign[PORT] = (31337, "someone-else.exe")
    worker = _worker(host, tmp_path, "zimage")
    try:
        with pytest.raises(JobError) as caught:
            worker.ensure_ready("z")
        error = caught.value
        assert error.kind is JobErrorKind.WORKER_UNREACHABLE
        assert str(PORT) in error.message
        assert "31337" in error.message
        assert "unowned" in error.message.lower() or "foreign" in error.message.lower()
        assert not host.spawned, "no ComfyUI may be started on an occupied port"
    finally:
        worker.close()


def test_a_foreign_process_with_an_unknown_pid_is_still_refused_naming_the_port(
    host: FakeHost, tmp_path: Path,
) -> None:
    host.foreign[PORT] = (None, None)
    worker = _worker(host, tmp_path, "stable-audio")
    try:
        with pytest.raises(JobError) as caught:
            worker.ensure_ready("sa")
        assert str(PORT) in caught.value.message
        assert not host.spawned
    finally:
        worker.close()


def test_a_foreign_process_is_not_killed_by_the_hand_off_logic(
    host: FakeHost, tmp_path: Path,
) -> None:
    foreign = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(300)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    host.spawned.append(foreign)
    host.listeners[PORT] = foreign.pid  # a listener this process tree does not own
    z_image = _worker(host, tmp_path, "zimage")
    stable_audio = _worker(host, tmp_path, "stable-audio")
    try:
        with pytest.raises(JobError):
            z_image.ensure_ready("z")
        with pytest.raises(JobError):
            stable_audio.ensure_ready("sa")
        assert foreign.poll() is None, "a process Shotwright did not start must never be stopped"
    finally:
        stable_audio.close()
        z_image.close()


def test_the_error_says_how_to_free_the_port(host: FakeHost, tmp_path: Path) -> None:
    host.foreign[PORT] = (31337, "someone-else.exe")
    worker = _worker(host, tmp_path, "zimage")
    try:
        with pytest.raises(JobError) as caught:
            worker.ensure_ready("z")
        text = caught.value.message.lower()
        assert any(word in text for word in ("stop", "kill", "free", "close", "configure"))
    finally:
        worker.close()
