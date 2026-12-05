"""Freesound query construction and strict response classification."""

from __future__ import annotations

import logging
import math
from urllib.parse import quote, urlsplit

from pydantic import ValidationError

from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.settings import Settings

from .models import FreesoundSearchRequest, FreesoundSearchResult, FreesoundSound

logger = logging.getLogger(__name__)

_LICENCE_URLS = {
    "http://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "https://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
    "http://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "https://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "http://creativecommons.org/licenses/by/3.0/": ("CC-BY-3.0", "https://creativecommons.org/licenses/by/3.0/"),
    "https://creativecommons.org/licenses/by/3.0/": ("CC-BY-3.0", "https://creativecommons.org/licenses/by/3.0/"),
}

_LICENCE_LABELS = {
    "CC0-1.0": "CC0 1.0",
    "CC-BY-4.0": "CC BY 4.0",
    "CC-BY-3.0": "CC BY 3.0",
}

_SEARCH_FIELDS = ",".join((
    "id", "name", "username", "license", "url", "type", "samplerate", "channels",
    "bitdepth", "duration", "filesize", "previews",
))


def classify_licence(value: object) -> tuple[str, str] | None:
    """Return the exact accepted licence identity; never infer it from a substring."""
    return _LICENCE_URLS.get(value) if isinstance(value, str) else None


def search_freesound(http, settings: Settings, request: FreesoundSearchRequest) -> FreesoundSearchResult:
    request = FreesoundSearchRequest.model_validate(request.model_dump(mode="python"))
    filter_value = _search_filter(request)
    payload = http.get_json("/search/text/", {
        "query": request.q,
        "filter": filter_value,
        "fields": _SEARCH_FIELDS,
        "page": request.page,
        "page_size": request.limit,
        "sort": request.sort,
    })
    rows = payload.get("results")
    total = payload.get("count")
    next_page = payload.get("next")
    if (not isinstance(rows, list) or type(total) is not int or total < 0
            or (next_page is not None and not isinstance(next_page, str))):
        raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound search response schema is invalid")
    accepted: list[FreesoundSound] = []
    dropped = 0
    for row in rows:
        if not isinstance(row, dict):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound search contains an invalid result")
        licence = classify_licence(row.get("license"))
        if not _matches_filter(licence[0] if licence else None, request.licence):
            dropped += 1
            continue
        try:
            accepted.append(_sound(row, licence))
        except (KeyError, TypeError, ValueError, ValidationError):
            raise JobError(JobErrorKind.CORRUPT_ARTIFACT, "Freesound search result metadata is invalid") from None
    if dropped:
        logger.info("Freesound search dropped %d result(s) with disallowed licences", dropped)
    basis = settings.freesound.api_terms_basis
    if basis is None:
        raise ValueError("Freesound api_terms_basis is required when enabled")
    return FreesoundSearchResult(
        results=accepted,
        page=request.page,
        has_more=bool(next_page),
        total=total,
        api_terms_basis=basis,
    )


def _search_filter(request: FreesoundSearchRequest) -> str:
    duration = f'duration:[{_number(request.min_duration_sec)} TO {_number(request.max_duration_sec)}]'
    if request.licence == "cc0":
        licences = 'license:"Creative Commons 0"'
    elif request.licence == "cc-by":
        licences = 'license:"Attribution"'
    else:
        licences = '(license:"Creative Commons 0" OR license:"Attribution")'
    return f"{licences} AND {duration}"


def _number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("duration filter must be finite")
    return format(value, ".15g")


def _matches_filter(licence: str | None, requested: str) -> bool:
    if licence is None:
        return False
    if requested == "cc0":
        return licence == "CC0-1.0"
    if requested == "cc-by":
        return licence in {"CC-BY-4.0", "CC-BY-3.0"}
    return licence in {"CC0-1.0", "CC-BY-4.0", "CC-BY-3.0"}


def _sound(row: dict, licence: tuple[str, str]) -> FreesoundSound:
    sound_id = row.get("id")
    name = _clean_text(row.get("name"), "name", maximum=500)
    username = _clean_text(row.get("username"), "username", maximum=200)
    if type(sound_id) is not int or sound_id < 1:
        raise ValueError("invalid sound id")
    duration = _finite_positive(row.get("duration"), "duration")
    samplerate = _finite_positive(row.get("samplerate"), "samplerate")
    channels = row.get("channels")
    bitdepth = row.get("bitdepth")
    filesize = row.get("filesize")
    previews = row.get("previews")
    original_format = row.get("type")
    if (type(channels) is not int or channels < 1
            or (bitdepth is not None and type(bitdepth) is not int)
            or type(filesize) is not int or filesize < 0
            or not isinstance(original_format, str) or not original_format.strip()
            or not isinstance(previews, dict)):
        raise ValueError("invalid sound metadata")
    preview = previews.get("preview-hq-mp3")
    if not isinstance(preview, str) or len(preview) > 2048:
        raise ValueError("missing HQ preview")
    try:
        parsed = urlsplit(preview)
        if (parsed.scheme != "https" or parsed.hostname != "cdn.freesound.org"
                or parsed.port not in (None, 443) or parsed.username or parsed.password
                or parsed.fragment or parsed.query):
            raise ValueError("unsafe preview URL")
    except ValueError:
        raise ValueError("unsafe preview URL") from None
    licence_id, licence_url = licence
    source_url = f"https://freesound.org/people/{quote(username, safe='')}/sounds/{sound_id}/"
    label = _LICENCE_LABELS[licence_id]
    attribution = f'"{name}" by {username} ({source_url}), licensed under {label} ({licence_url})'
    return FreesoundSound(
        sound_id=sound_id,
        name=name,
        username=username,
        licence=licence_id,
        licence_url=licence_url,
        source_url=source_url,
        duration_sec=duration,
        samplerate=samplerate,
        channels=channels,
        bitdepth=bitdepth,
        original_format=original_format.strip().lower().lstrip("."),
        filesize=filesize,
        preview_url=preview,
        attribution=attribution,
    )


def _clean_text(value: object, name: str, *, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"invalid {name}")
    value = value.strip()
    if not value or len(value) > maximum or any(ord(char) < 32 for char in value):
        raise ValueError(f"invalid {name}")
    return value


def _finite_positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {name}")
    return float(value)
