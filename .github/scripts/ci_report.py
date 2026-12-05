"""Turn a pytest log into GitHub annotations, which the public API can read without logs access.

GitHub caps annotations per step, so each kind is folded into a single multi-line annotation.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "").replace("\n", "%0A")


def _annotate(level: str, title: str, lines: list[str]) -> None:
    if lines:
        print(f"::{level} title={title}::{_escape(chr(10).join(lines))}")


def main(log_path: str) -> None:
    path = Path(log_path)
    if not path.is_file():
        _annotate("error", "pytest log missing", [f"{log_path} was not written"])
        return
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    # An annotation message is cut at 4096 characters: one count per file first, then each
    # file's failing tests with a short reason, a few files per annotation.
    failures = [line for line in lines if re.match(r"^(FAILED|ERROR) ", line)]
    by_file: dict[str, list[str]] = {}
    for line in failures:
        test_id, _, reason = line.split(" ", 1)[1].partition(" - ")
        by_file.setdefault(test_id.split("::", 1)[0], []).append(
            f"{test_id.split('::', 1)[-1][:110]} | {reason[:90]}")
    _annotate("error", f"{len(failures)} failing tests",
              [f"{len(tests)} {path}" for path, tests in by_file.items()])
    for path, tests in list(by_file.items())[:7]:
        _annotate("error", path, tests[:25])

    # pytest-timeout's thread method prints this banner, dumps every thread's stack and exits.
    banner = re.compile(r"^\++ Timeout \++$")
    timeout_at = next((i for i, line in enumerate(lines) if banner.match(line.strip())), None)
    if timeout_at is not None:
        before = [line for line in lines[:timeout_at] if line.startswith("tests/") and "::" in line]
        stack = [line[:200] for line in lines[timeout_at + 1:timeout_at + 80]]
        _annotate("error", "test timed out", [line[:240] for line in before[-2:]] + ["--- stacks ---"] + stack)

    durations: list[str] = []
    in_durations = False
    for line in lines:
        if "slowest" in line and "durations" in line:
            in_durations = True
            continue
        if in_durations:
            if not line.strip() or line.startswith("="):
                if durations:
                    break
                continue
            durations.append(line[:200])
    _annotate("notice", "slowest tests", durations[:30])

    summary = [line for line in lines if re.search(r"\b(passed|failed)\b.* in [0-9.]+s", line)]
    _annotate("notice", "pytest summary", summary[-1:] or lines[-3:])


if __name__ == "__main__":
    main(sys.argv[1])
