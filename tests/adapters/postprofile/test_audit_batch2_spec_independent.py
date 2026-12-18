"""Audit batch 2 finding M3: very long overlay x/y expressions must not blow the stack."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchestrator.adapters.postprofile.overlay_fit import OverlayFitError, _position
from orchestrator.adapters.postprofile.profile import OverlaySpec


def _spec(**fields: object) -> OverlaySpec:
    return OverlaySpec(camera_id="CAM", clock_epoch=0, fontsize=12, **fields)  # type: ignore[arg-type]


def test_m3_validator_rejects_a_very_long_position_expression() -> None:
    with pytest.raises(ValidationError):
        _spec(x="(" * 5000 + "1" + ")" * 5000)
    with pytest.raises(ValidationError):
        _spec(y="1+" * 5000 + "1")


def test_m3_ordinary_position_expressions_remain_valid() -> None:
    assert _spec(x="w-text_w-8", y="h-24").x == "w-text_w-8"


def test_m3_fit_evaluation_never_surfaces_recursion_error() -> None:
    deep = "(" * 5000 + "1" + ")" * 5000
    with pytest.raises(OverlayFitError):
        _position(deep, w=640, h=480, text_w=10, text_h=10)
