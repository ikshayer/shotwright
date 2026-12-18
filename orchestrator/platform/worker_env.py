"""Environment filtering shared by subprocess workers."""
from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping

_SECRET_NAME = re.compile(
    r"(?:^|_)(?:TOKEN|API_KEY|APIKEY|SECRET|PASSWORD|CREDENTIALS?|ACCESS_KEY|KEY)(?:_|$)"
)
_ALWAYS_REMOVE = frozenset({
    "PYTHONHOME",
    "PYTHONPATH",
    "AWS_ACCESS_KEY_ID",
    "GOOGLE_APPLICATION_CREDENTIALS",
})
_REMOVE_UNLESS_ALLOWED = frozenset({
    # These documented Freesound names do not consistently match the generic
    # credential-name pattern. Workers remove them unless a caller explicitly
    # allows the configured provider credential.
    "FREESOUND_CLIENT_ID",
    "FREESOUND_API",
})


def scrub_worker_environment(
    environment: Mapping[str, str] | None = None,
    *,
    sensitive_names: Collection[str] = (),
    allow_sensitive: Collection[str] = (),
) -> dict[str, str]:
    """Copy an environment while removing credentials and Python path injection.

    ``sensitive_names`` lets Settings-backed callers remove credentials stored under
    custom environment variable names. Those names are removed unless explicitly
    allowed for a worker stage that needs them.
    ``allow_sensitive`` is an explicit escape hatch for a worker stage that must fetch
    a gated artifact. It also permits a trusted child to receive a Settings-configured
    Freesound credential. It cannot restore the hard-removal names ``PYTHONHOME``,
    ``PYTHONPATH``, ``AWS_ACCESS_KEY_ID`` or ``GOOGLE_APPLICATION_CREDENTIALS``.
    Local inference workers should keep their pinned inputs offline and leave this empty.
    """
    source = os.environ if environment is None else environment
    sensitive = {name.upper() for name in sensitive_names}
    allowed = {name.upper() for name in allow_sensitive}
    result: dict[str, str] = {}
    for name, value in source.items():
        upper = name.upper()
        if upper in _ALWAYS_REMOVE:
            continue
        if upper in _REMOVE_UNLESS_ALLOWED and upper not in allowed:
            continue
        if upper not in allowed and (
            upper in sensitive or _SECRET_NAME.search(upper) is not None
        ):
            continue
        result[name] = value
    return result
