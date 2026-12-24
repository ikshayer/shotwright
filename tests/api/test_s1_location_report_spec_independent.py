"""S1 item 5: compact location build report and a robust underexposure warning.

Written from the S1 brief only. Reports are read from seeded, hash-bound build records;
no Blender or sandbox runs.
"""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from PIL import Image

from orchestrator.platform.settings import Settings
from orchestrator.service.runner import get_location_build_report

from .test_mcp_agent_feedback_round1_spec_independent import (
    _new_store,
    _seed_build_with_preview,
)


def _png(pixels: dict[tuple[int, int], tuple[int, int, int]], base: int = 0, size: int = 10) -> bytes:
    image = Image.new("RGB", (size, size), (base, base, base))
    for xy, colour in pixels.items():
        image.putpixel(xy, colour)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _bright_window_in_black(fraction_rows: int = 3) -> bytes:
    """Mostly black view with a bright window block: mean luma rises, median stays black."""
    pixels = {(x, y): (255, 255, 255) for y in range(fraction_rows) for x in range(10)}
    return _png(pixels)


def _warnings(report: dict[str, Any]) -> str:
    return " | ".join(str(item) for item in (report.get("warnings") or [])).casefold()


def test_black_view_with_a_bright_window_is_still_warned_as_underexposed(settings: Settings) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(store, 0, image_bytes=_bright_window_in_black())

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    assert _warnings(report), "a mostly black view must warn even if one window is white"
    assert report["images"], "the preview image must still be returned"


def test_with_no_lights_the_warning_points_at_missing_light(settings: Settings) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(store, 0, image_bytes=_bright_window_in_black(), lights=[])

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    warnings = _warnings(report)
    assert "light" in warnings or "world" in warnings


def test_when_lights_exist_the_warning_names_each_light_and_its_strength(
    settings: Settings,
) -> None:
    store = _new_store(settings)
    lights = [
        {"name": "Ceiling lamp", "type": "POINT", "energy": 60.0},
        {"name": "Window sun", "type": "SUN", "energy": 3.5},
    ]
    run_id = _seed_build_with_preview(
        store, 0, image_bytes=_bright_window_in_black(), lights=lights,
    )

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    warnings = _warnings(report)
    assert "underexposed" in warnings
    assert "ceiling lamp" in warnings and "window sun" in warnings
    assert "60" in warnings and "3.5" in warnings
    assert "probably no light" not in warnings


def test_a_normally_exposed_view_has_no_warning_even_with_dark_corners(settings: Settings) -> None:
    store = _new_store(settings)
    # A mid-grey room with a small black alcove and a bright lamp: well exposed overall.
    pixels = {(x, y): (0, 0, 0) for y in range(2) for x in range(2)}
    pixels.update({(9, 9): (255, 255, 255)})
    run_id = _seed_build_with_preview(store, 0, image_bytes=_png(pixels, base=120))

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    assert _warnings(report) == ""


def test_default_report_is_compact_and_puts_the_summary_before_the_images(
    settings: Settings,
) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(
        store, 128, log_text="BLENDER LOG LINE\n" * 400,
    )

    report = get_location_build_report(store, location_id="loc1", run_id=run_id)

    keys = list(report)
    assert "success" in keys and "previews" in keys and "images" in keys
    assert keys.index("success") < keys.index("images")
    assert keys.index("previews") < keys.index("images")
    without_images = {key: value for key, value in report.items() if key != "images"}
    assert len(json.dumps(without_images)) < 4000
    dumped = json.dumps(report)
    assert "BLENDER LOG LINE" not in dumped
    assert "LOG_DUPLICATED_STDOUT_TOKEN" not in dumped
    assert "LOG_DUPLICATED_STDERR_TOKEN" not in dumped


def test_logs_appear_only_with_include_logs_and_only_once(settings: Settings) -> None:
    store = _new_store(settings)
    run_id = _seed_build_with_preview(store, 128, log_text="UNIQUE_LOG_MARKER\nsecond line\n")

    default = get_location_build_report(store, location_id="loc1", run_id=run_id)
    full = get_location_build_report(store, location_id="loc1", run_id=run_id, include_logs=True)

    assert "UNIQUE_LOG_MARKER" not in json.dumps(default)
    dumped = json.dumps(full)
    assert dumped.count("UNIQUE_LOG_MARKER") == 1
    assert dumped.count("LOG_DUPLICATED_STDOUT_TOKEN") == 0
    assert dumped.count("LOG_DUPLICATED_STDERR_TOKEN") == 0


def test_include_logs_is_an_opt_in_query_field() -> None:
    from orchestrator.api import OPERATIONS

    operation = next(op for op in OPERATIONS if op.name == "get_location_build_report")
    field = operation.request_model.model_fields["include_logs"]
    assert field.default is False


@pytest.mark.parametrize("name", ["build_location", "get_location_build_report"])
def test_tool_text_says_previews_do_not_show_placed_props(name: str) -> None:
    from orchestrator.api import OPERATIONS

    text = next(op for op in OPERATIONS if op.name == name).summary.casefold()
    assert "prop" in text
    assert "build_scene" in text
