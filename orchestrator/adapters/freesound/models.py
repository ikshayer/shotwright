"""Frozen public request and result types for Freesound."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from orchestrator.adapters.assets.models import ProviderConfigurationError


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class FreesoundConfigurationError(ProviderConfigurationError):
    """Safe Freesound setup error; the existing provider error mapping handles it."""

    def __init__(self, message: str) -> None:
        super().__init__("freesound", message)


class FreesoundSearchRequest(_Frozen):
    q: str = Field(min_length=1, max_length=200)
    licence: Literal["any", "cc0", "cc-by"] = "any"
    min_duration_sec: float = Field(0.0, ge=0)
    max_duration_sec: float = Field(60.0, gt=0, le=600)
    page: StrictInt = Field(1, ge=1, le=10)
    limit: StrictInt = Field(15, ge=1, le=50)
    sort: Literal["score", "duration_asc", "duration_desc", "downloads_desc", "rating_desc"] = "score"

    @field_validator("q")
    @classmethod
    def _nonblank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("q must not be blank")
        return value.strip()

    @field_validator("min_duration_sec", "max_duration_sec", mode="before")
    @classmethod
    def _duration_is_finite_number(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("duration bounds must be finite numbers")
        return value

    @model_validator(mode="after")
    def _ordered_duration_bounds(self) -> FreesoundSearchRequest:
        if self.max_duration_sec <= self.min_duration_sec:
            raise ValueError("max_duration_sec must be greater than min_duration_sec")
        return self


class FreesoundSound(_Frozen):
    sound_id: StrictInt = Field(ge=1)
    name: str
    username: str
    licence: Literal["CC0-1.0", "CC-BY-4.0", "CC-BY-3.0"]
    licence_url: str
    source_url: str
    duration_sec: float = Field(gt=0)
    samplerate: float = Field(gt=0)
    channels: StrictInt = Field(ge=1)
    bitdepth: StrictInt | None = None
    original_format: str
    filesize: StrictInt = Field(ge=0)
    preview_url: str
    attribution: str


class FreesoundSearchResult(_Frozen):
    results: list[FreesoundSound]
    page: StrictInt = Field(ge=1)
    has_more: bool
    total: StrictInt = Field(ge=0)
    credit: Literal["Sounds from Freesound"] = "Sounds from Freesound"
    credit_url: Literal["https://freesound.org"] = "https://freesound.org"
    api_terms_basis: Literal["non_commercial", "commercial_licence"]


class FreesoundAcquireRequest(_Frozen):
    sound_id: StrictInt = Field(ge=1)
    asset_id: str | None = None
    expected_version: StrictInt

    @model_validator(mode="before")
    @classmethod
    def _default_asset_id(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if data.get("asset_id") is None and type(data.get("sound_id")) is int and data["sound_id"] >= 1:
            data["asset_id"] = f"freesound-{data['sound_id']}"
        return data

    @field_validator("asset_id")
    @classmethod
    def _safe_asset_id(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value):
            raise ValueError("asset_id must match [a-z0-9][a-z0-9_-]{0,63}")
        return value

    @field_validator("expected_version")
    @classmethod
    def _new_asset_version_only(cls, value: int) -> int:
        if value != 0:
            raise ValueError("a new Freesound Asset requires expected_version=0")
        return value
