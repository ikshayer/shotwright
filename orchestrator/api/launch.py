"""``shotwright-serve``: start the orchestrator API with the token from the environment.

The token is read from ``SHOTWRIGHT_TOKEN`` through the same module the MCP adapter
uses. It is never generated or printed: a printed token lands in terminal scrollback and
logs.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from orchestrator.platform.containment import ContainmentError, ProjectRoot
from orchestrator.platform.loopback_token import TOKEN_ENV, TokenError, read_token, redact
from orchestrator.platform.settings import (
    INSTANCE_ID_ENV,
    SettingsError,
    check_paths_exist,
    resolve_settings,
)

from .app import serve

_TOKEN_HINT = (
    f"run `shotwright setup` to create and store {TOKEN_ENV} without displaying it, "
    "or set it manually in PowerShell without echoing: "
    '$token = python -c "import secrets; print(secrets.token_hex(32))"; '
    'if (-not $token) { throw "Failed to generate token" }; '
    f'[Environment]::SetEnvironmentVariable("{TOKEN_ENV}", $token, "User"); '
    "Remove-Variable token"
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shotwright-serve",
        description=f"Serve the orchestrator API; the token comes from ${TOKEN_ENV}.",
    )
    parser.add_argument("--settings", type=Path, help="settings.toml")
    parser.add_argument("--project-root", type=Path, help="Existing project root; overrides settings.")
    parser.add_argument(
        "--exit-on-stdin-eof",
        action="store_true",
        help="Gracefully shut down when stdin reaches EOF.",
    )
    parser.add_argument(
        "--idle-shutdown",
        action="store_true",
        help="Shut down automatically after server.idle_shutdown_seconds without jobs or requests (used by MCP auto-start).",
    )
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        token = read_token(arguments)
    except TokenError as error:
        print(f"{error}\n{_TOKEN_HINT}", file=sys.stderr)
        return 2
    args = parser.parse_args(arguments)
    try:
        # Paths are checked after the override, not inside load_settings: otherwise a
        # file whose own project_root does not exist fails even when --project-root
        # replaces it.
        resolved = resolve_settings(args.settings, verify_paths=False)
        settings = resolved.settings
        if args.project_root is not None:
            settings = settings.model_copy(update={"project_root": args.project_root})
        if resolved.path is not None:
            issues = check_paths_exist(settings)
            if issues:
                raise SettingsError(str(resolved.path), issues)
        # Through the one containment helper, so a missing root is reported here, before
        # uvicorn starts, rather than surfacing from deep inside create_app.
        ProjectRoot(settings.project_root)
    except (SettingsError, ContainmentError) as error:
        print(redact(str(error), token), file=sys.stderr)
        return 2
    # Outside the try: a failure while serving is a real failure and must propagate.
    instance_id = os.environ.get(INSTANCE_ID_ENV) or None
    serve_kwargs: dict[str, object] = {}
    if instance_id is not None:
        serve_kwargs["instance_id"] = instance_id
    if args.exit_on_stdin_eof:
        serve_kwargs["exit_on_stdin_eof"] = True
    if args.idle_shutdown:
        serve_kwargs["idle_shutdown"] = True
    serve_kwargs["settings_path"] = resolved.path
    serve(settings, token, **serve_kwargs)  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    sys.exit(main())
