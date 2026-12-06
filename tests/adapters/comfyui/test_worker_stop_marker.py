"""The owned ComfyUI worker reports a stop once, so a later close cannot fail on it."""

from __future__ import annotations

from pathlib import Path

from orchestrator.adapters.comfyui.runtime import OwnedComfyWorker


class _ExitedChild:
    pid = 4242

    def poll(self) -> int:
        return 0

    def terminate(self) -> None:  # pragma: no cover - an exited child is never signalled
        raise AssertionError("an exited child must not be terminated")


def test_stop_is_reported_once_and_a_later_close_survives_a_removed_runtime(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime" / "trellis-1"
    runtime.mkdir(parents=True)
    states: list[tuple[str, int | None]] = []

    def record_state(state: str, pid: int | None) -> None:
        # Mirrors record_runtime_owner: a marker update needs its runtime directory.
        if not runtime.is_dir():
            raise FileNotFoundError(f"runtime {runtime} no longer exists")
        states.append((state, pid))

    worker = OwnedComfyWorker(
        lambda: ["python", "main.py"], transport=None,  # type: ignore[arg-type]
        popen=lambda *_a, **_k: None,  # type: ignore[arg-type, return-value]
        runtime_dir=runtime, server_log=runtime / "server.log",
        cwd=tmp_path / "ComfyUI", port=8199, runtime_process_state=record_state,
    )
    worker._child = _ExitedChild()  # type: ignore[assignment]

    assert worker.terminate() is True
    assert states == [("stopped", None)]
    assert worker.child_pid is None

    runtime.rmdir()  # a successful TRELLIS run removes its runtime after the stop
    worker.close()   # must not report the same stop again into the removed runtime
    assert states == [("stopped", None)]
