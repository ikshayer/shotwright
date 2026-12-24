"""Click CLI generated from the shared HTTP operation registry."""

from __future__ import annotations

import base64
import json
import os
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click

from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.loopback_token import TOKEN_ENV, TokenError, read_token, redact
from orchestrator.platform.settings import Settings, SettingsError, check_paths_exist, resolve_settings
from orchestrator.platform.setup import SETUP_EXIT_FAILED, run_setup
from orchestrator.adapters.freesound.oauth import begin_login, complete_login
from orchestrator.store.json_store import ProjectStore

from .app import OperationContext
from .errors import describe, error_body
from .routes import (
    ASYNC_ADAPTER_OPERATIONS,
    MAGIC_HEADER_BYTES,
    OPERATIONS,
    UploadedFile,
    path_parameters,
)

#: Request model per operation, from the one registry, so the CLI validates exactly what
#: the HTTP route validates.
_OPERATION_MODELS = {
    operation.name: operation.request_model
    for operation in OPERATIONS
    if operation.request_model is not None
}
_OPERATION_EXCLUDE_UNSET = frozenset(
    operation.name for operation in OPERATIONS if operation.exclude_unset
)

CLI_ONLY_COMMANDS = {"freesound-login", "setup", "start", "stop"}
_DIAGNOSTIC_OPERATIONS = frozenset({"health", "doctor", "setup_status"})


def command_names() -> tuple[str, ...]:
    """Return CLI command names from the same registry as the HTTP routes."""
    return (*tuple(operation.name for operation in OPERATIONS), *sorted(CLI_ONLY_COMMANDS))


def _describe_file(path: Path) -> UploadedFile:
    """Describe a local file for upload validation without reading all of it."""
    with path.open("rb") as handle:
        head = handle.read(MAGIC_HEADER_BYTES)
    return UploadedFile(
        filename=path.name,
        head=head,
        size_bytes=path.stat().st_size,
        source_path=path,
    )


def _error_payload(exc: Exception) -> dict[str, Any]:
    """Describe a failure exactly as the HTTP surface would.

    The mapping is not restated here. An unmapped exception is still reported, with a
    nonzero exit status, rather than being swallowed or dressed up as a known failure.
    """
    mapped = describe(exc)
    if mapped is not None:
        return mapped[1]
    return error_body(type(exc).__name__, str(exc))


#: User-facing labels for locally owned asynchronous jobs, especially on interruption.
_LOCALLY_OWNED_JOBS = {
    "assemble_cut": "Cut assembly",
    "export": "Export",
    "generate_h3_candidate": "H3",
    "generate_indextts2_speech": "IndexTTS-2",
    "generate_stable_audio": "Stable Audio",
    "apply_audio_post_profile": "Audio post",
    "apply_performance_edit": "Performance edit",
    "review_audio": "Audio review",
}


def _command_callback(operation_name: str):
    def run(data: str, json_output: bool, **values: Any) -> None:
        context = click.get_current_context()
        configured: Settings = (context.obj or {}).get("settings") or Settings()
        operation_context = None
        submitted = None
        payload = {}
        try:
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise TypeError("--data must decode to a JSON object")
            # --file is read here so an upload operation is reachable from the CLI with
            # the same bytes the HTTP surface would receive, and so it is validated by
            # the same operation rather than by a second code path.
            files: tuple[Path, ...] = values.pop("file", ()) or ()
            # Validated against the operation's own model, as the HTTP surface does
            # before a handler sees the body. Without this a missing field surfaced as a
            # bare KeyError from the dispatcher instead of a typed validation failure,
            # so the two surfaces reported the same bad request differently.
            model = _OPERATION_MODELS.get(operation_name)
            if model is not None:
                payload = model.model_validate(payload).model_dump(
                    mode="python",
                    exclude_unset=operation_name in _OPERATION_EXCLUDE_UNSET,
                )
            wait_for_job = values.pop("wait", True)
            if operation_name in ASYNC_ADAPTER_OPERATIONS and not wait_for_job:
                raise ValueError(
                    f"{_LOCALLY_OWNED_JOBS.get(operation_name, operation_name)} CLI jobs cannot use "
                    "--no-wait because the CLI process owns their runner; use the HTTP API for "
                    "asynchronous submission"
                )
            payload.update({key: value for key, value in values.items() if value is not None})
            if files:
                payload["uploads"] = [_describe_file(path) for path in files]
            if operation_name in _DIAGNOSTIC_OPERATIONS:
                root = None
            else:
                root = (
                    ProjectRoot(
                        configured.project_root,
                        use_windows_share_delete_reads=configured.use_windows_share_delete_reads,
                    )
                    if configured.project_root.is_dir()
                    else None
                )
            operation_context = OperationContext(configured, root, actor="creator")
            result = operation_context.invoke(operation_name, payload)
            if operation_name in {"inspect_output", "contact_sheet"}:
                if not isinstance(result, bytes):
                    raise RuntimeError(f"{operation_name} service returned non-binary image data")
                result = {
                    "media_type": "image/png",
                    "data_base64": base64.b64encode(result).decode("ascii"),
                }
            if operation_name in ASYNC_ADAPTER_OPERATIONS and wait_for_job:
                submitted = result
                job = operation_context.job_runner.wait(payload["project_id"], result["job_id"])
                operation_context.job_runner.shutdown()
                if job.state != "completed":
                    kind = JobErrorKind(job.error_kind or JobErrorKind.INTERNAL.value)
                    raise JobError(kind, f"job {job.job_id} ended in state {job.state}",
                                   job_id=job.job_id, shot_id=job.shot_id, run_id=job.run_id)
                # Keep every identifier the submission returned (run_id, asset_id, ...); the
                # next step in a chain needs them, and HTTP callers already receive them.
                result = {**submitted, "job_id": job.job_id, "state": job.state}
                if operation_name == "export":
                    if job.result is None:
                        raise RuntimeError(f"completed export job {job.job_id} has no package result")
                    result.update(job.result)
                if operation_name == "generate_h3_candidate":
                    if root is None:
                        raise RuntimeError("project root is required to read the H3 candidate receipt")
                    store = ProjectStore(ProjectRoot(root.resolve(payload["project_id"])))
                    candidates = store.list_h3_candidates(payload["shot_id"], episode_id=payload["episode_id"])
                    candidate = next((item for item in candidates if item.job_id == job.job_id), None)
                    if candidate is None:
                        raise RuntimeError("completed H3 job has no immutable candidate receipt")
                    result.update({"run_id": candidate.run_id, "av_path": candidate.av_path,
                                   "wav_path": candidate.wav_path, "report_path": candidate.report_path})
                if operation_name == "assemble_cut":
                    if operation_context is None:
                        raise RuntimeError("cut assembly operation context is unavailable")
                    # The job names its cut after its own run id, so this is exactly this
                    # job's cut even if another assembly appended one meanwhile.
                    cuts = operation_context._store(payload["project_id"]).list_episode_outputs(
                        payload["episode_id"]
                    )
                    mine = [cut for cut in cuts if cut.output_id == job.run_id]
                    if len(mine) != 1:
                        raise RuntimeError(
                            f"completed cut assembly job {job.job_id} has no EpisodeOutput named {job.run_id!r}"
                        )
                    result["output_id"] = mine[0].output_id
                if operation_name == "review_audio":
                    result["audio_review_id"] = job.run_id
            if operation_name == "approve_cut":
                if operation_context is None:
                    raise RuntimeError("cut approval operation context is unavailable")
                from orchestrator.service.credits import cut_publication_blockers

                store = operation_context._store(payload["project_id"])
                cut = next(
                    (row for row in store.list_episode_outputs(payload["episode_id"])
                     if row.output_id == payload["cut_output_id"]),
                    None,
                )
                if cut is None:
                    raise RuntimeError("approved cut has no EpisodeOutput receipt")
                if hasattr(result, "model_dump"):
                    result = result.model_dump(mode="json")
                if not isinstance(result, dict):
                    raise RuntimeError("approve_cut returned a non-object result")
                result = {
                    **result,
                    "publication_blockers": cut_publication_blockers(store, cut),
                }
        except KeyboardInterrupt:
            cleanup_error = None
            if (operation_name in ASYNC_ADAPTER_OPERATIONS and submitted and operation_context is not None
                    and operation_context.job_runner is not None):
                try:
                    operation_context.job_runner.shutdown()
                except Exception as exc:  # noqa: BLE001 - report a cleanup failure alongside the interrupt, never instead of it.
                    cleanup_error = f"{type(exc).__name__}: {exc}"
            click.echo(json.dumps(error_body(
                "cancelled", ("H3 candidate generation interrupted" if operation_name == "generate_h3_candidate"
                 else f"{_LOCALLY_OWNED_JOBS.get(operation_name, 'job')} interrupted"),
                cleanup_error=cleanup_error,
            )), err=True)
            raise click.exceptions.Exit(130)
        except Exception as exc:  # CLI failures are reported to stderr with a nonzero status.
            click.echo(json.dumps(_error_payload(exc), ensure_ascii=False), err=True)
            raise click.exceptions.Exit(1) from exc
        click.echo(json.dumps(result, ensure_ascii=False, default=_json_default,
                              indent=None if json_output else 2))
        if operation_name == "doctor" and result["status"] == "blocked":
            raise click.exceptions.Exit(1)

    return run


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _build_command(operation: Any, name: str) -> click.Command:
    params: list[click.Parameter] = [
        click.Option(["--data"], default="{}", show_default=True,
                     help="JSON object passed to the operation."),
        click.Option(["--json", "json_output"], is_flag=True,
                     help="Print compact machine-readable JSON."),
    ]
    for path_name in path_parameters(operation.path):
        params.append(click.Option([f"--{path_name.replace('_', '-')}"]),)
    if operation.name in ASYNC_ADAPTER_OPERATIONS:
        params.append(click.Option(
            ["--wait/--no-wait"], default=True, show_default=True,
            help="Wait for this job to finish (default); --no-wait is refused for local jobs.",
        ))
    if operation.upload:
        params.append(click.Option(
            ["--file"], multiple=True,
            type=click.Path(exists=True, dir_okay=False, path_type=Path),
            help="File to upload; repeat for several. Validated by extension, magic "
                 "bytes and the configured size caps.",
        ))
    return click.Command(
        name=name,
        callback=_command_callback(operation.name),
        params=params,
        help=operation.summary,
    )


def _freesound_login() -> None:
    """Complete the one-time Freesound authorization-code flow in this process."""
    context = click.get_current_context()
    configured: Settings = (context.obj or {}).get("settings") or Settings()
    try:
        start = begin_login(configured)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(start.authorize_url)
    try:
        webbrowser.open(start.authorize_url)
    except OSError:
        pass
    code = click.prompt("Freesound authorization code", hide_input=True, err=True)
    try:
        complete_login(configured, start, code)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"logged in; token saved to {configured.freesound.token_file}")


def _setup_command(
    non_interactive: bool,
    answers: Path | None,
    project_root: Path | None,
    settings_path: Path | None,
    stage: tuple[str, ...],
    skip: tuple[str, ...],
    accept_found: bool,
    accept_reference_reservations: tuple[str, ...],
    accept_licence: tuple[str, ...],
    accept_agy_upload_consent: bool,
    json_output: bool,
) -> None:
    """Configure Shotwright's loopback token, project root, and local pipeline stages."""
    context = click.get_current_context()
    obj = context.obj if isinstance(context.obj, dict) else {}
    effective_project_root = project_root or obj.get("cli_project_root")
    effective_settings = settings_path or obj.get("cli_settings_file")
    try:
        exit_code, summary = run_setup(
            settings_path=effective_settings,
            project_root=effective_project_root,
            non_interactive=non_interactive,
            answers_path=answers,
            stage_flags=stage,
            skip_flags=skip,
            accept_found=accept_found,
            accept_reference_reservations=accept_reference_reservations,
            accept_licences=accept_licence,
            accept_agy_upload_consent=accept_agy_upload_consent,
            json_output=json_output,
        )
    except Exception as exc:  # noqa: BLE001 - report setup errors cleanly to stderr.
        safe_message = redact(str(exc), os.environ.get(TOKEN_ENV, ""))
        if json_output:
            click.echo(json.dumps(error_body("setup_failed", safe_message), ensure_ascii=False), err=True)
        else:
            click.echo(f"Setup failed: {safe_message}", err=True)
        raise click.exceptions.Exit(SETUP_EXIT_FAILED) from exc
    if json_output:
        click.echo(json.dumps(summary, ensure_ascii=False, indent=None))
    if exit_code != 0:
        raise click.exceptions.Exit(exit_code)


@click.pass_context
def _configure_cli(context: click.Context, project_root: Path | None, settings_file: Path | None) -> None:
    existing = context.obj if isinstance(context.obj, dict) else {}
    existing["cli_project_root"] = project_root
    existing["cli_settings_file"] = settings_file
    if existing.get("settings") is None:
        if context.invoked_subcommand == "setup":
            context.obj = existing
            return
        resolved = resolve_settings(settings_file, verify_paths=False)
        existing["resolved_settings_path"] = resolved.path
        configured = resolved.settings
        if project_root is not None:
            configured = configured.model_copy(update={"project_root": project_root})
        verify_paths = context.invoked_subcommand not in {
            "doctor", "freesound-login", "setup", "setup-status", "setup_status", "start", "stop",
        }
        if resolved.path is not None and verify_paths:
            issues = check_paths_exist(configured)
            if issues:
                raise SettingsError(str(resolved.path), issues)
        existing["settings"] = configured
    else:
        existing.setdefault("resolved_settings_path", None)
    context.obj = existing


def _start_command(json_output: bool) -> None:
    """Start a persistent server through the MCP adapter's gated launcher."""
    from . import mcp

    context = click.get_current_context()
    obj = context.obj if isinstance(context.obj, dict) else {}
    configured: Settings = obj.get("settings") or Settings()
    settings_path = obj.get("resolved_settings_path")
    resolved_settings_path = (
        settings_path.expanduser().resolve(strict=False)
        if isinstance(settings_path, Path)
        else None
    )
    project_root = configured.project_root.expanduser().resolve(strict=False)
    base_url = mcp._base_url(configured)
    try:
        token = read_token([])
    except TokenError as exc:
        raise click.ClickException(str(exc)) from exc

    owned_server: Any = None
    try:
        owned_server = mcp._ensure_server_running(
            base_url,
            token,
            settings_path=resolved_settings_path,
            project_root=project_root,
            launch_project_root=project_root,
            sensitive_names=tuple(configured.credentials.values()),
            log_dir=(resolved_settings_path.parent if resolved_settings_path is not None else None),
            idle_shutdown=False,
        )
        state = mcp._probe_server_state(
            base_url,
            token,
            expected_settings_path=resolved_settings_path,
            expected_project_root=project_root,
        )
        if state != "ready":
            raise mcp._AutoStartError(
                f"the server at {base_url} was not healthy after startup"
            )
    except mcp._AutoStartError as exc:
        if owned_server is not None:
            mcp._stop_owned_server(owned_server)
        message = mcp._redact_diagnostic(
            str(exc), token, tuple(configured.credentials.values()),
        )
        if json_output:
            click.echo(
                json.dumps(error_body("server_start_failed", message), ensure_ascii=False),
                err=True,
            )
            raise click.exceptions.Exit(2) from exc
        raise click.ClickException(message) from exc
    except Exception as exc:
        if owned_server is not None:
            mcp._stop_owned_server(owned_server)
        message = mcp._redact_diagnostic(
            f"Could not start Shotwright: {type(exc).__name__}: {exc}",
            token,
            tuple(configured.credentials.values()),
        )
        if json_output:
            click.echo(
                json.dumps(error_body("server_start_failed", message), ensure_ascii=False),
                err=True,
            )
            raise click.exceptions.Exit(2) from exc
        raise click.ClickException(message) from exc

    already_running = owned_server is None
    stop_command = mcp._lifecycle_command(resolved_settings_path, project_root, "stop")
    start_command = mcp._lifecycle_command(resolved_settings_path, project_root, "start")
    settings_warning = (
        mcp._settings_changed_warning(
            base_url, resolved_settings_path, project_root, start_root=project_root,
        )
        if state.settings_changed else None
    )
    idle_shutdown_warning = (
        "This server is in idle-shutdown mode, as used by MCP auto-start; it may stop when idle "
        "or when the AI session ends."
        if state.idle_shutdown_enabled
        else None
    )
    result = {
        "state": "already_running" if already_running else "started",
        "url": base_url,
        "settings_file": state.server_info.get("settings_file"),
        "project_root": state.server_info.get("project_root"),
        "start_command": start_command,
        "stop_command": stop_command,
        "jobs_outlive_ai_session": state.jobs_outlive_ai_session,
        "lifetime_warning": state.lifetime_warning,
        "settings_changed": state.settings_changed,
        "settings_warning": settings_warning,
        "idle_shutdown_enabled": state.idle_shutdown_enabled,
        "idle_shutdown_warning": idle_shutdown_warning,
    }
    if json_output:
        click.echo(json.dumps(result, ensure_ascii=False, indent=2))
        return

    state_text = "already running" if already_running else "started"
    click.echo(f"Shotwright server {state_text} at {base_url}.")
    click.echo(
        "Settings file: "
        + (str(result["settings_file"]) if result["settings_file"] else "built-in defaults (no settings file)")
    )
    click.echo(f"Project root: {result['project_root']}")
    click.echo(f"Stop it with: {result['stop_command']}")
    if state.jobs_outlive_ai_session is True:
        click.echo("Measured lifetime: jobs_outlive_ai_session=true.")
    elif state.jobs_outlive_ai_session is False:
        click.echo("Measured lifetime: jobs_outlive_ai_session=false.")
    else:
        click.echo("Measured lifetime: jobs_outlive_ai_session is unavailable.")
    if state.lifetime_warning:
        click.echo(f"Lifetime warning: {state.lifetime_warning}")
    if settings_warning:
        click.echo(settings_warning)
    if idle_shutdown_warning:
        click.echo(
            f"{idle_shutdown_warning} To replace it, run these two commands in your own terminal "
            f"before starting the AI app:\n{stop_command}\n{start_command}"
        )


#: How long ``stop`` waits for the server it stopped to give up its port. The last check may
#: run past this: cutting it short would misread a port that has just closed as still open.
_STOP_CLOSE_LIMIT_SECONDS = 10.0


def _wait_until_closed(opener: Any, base_url: str, instance_id: Any) -> bool:
    """Wait until the stopped server no longer answers, or another one has replaced it.

    The server accepts the shutdown request a moment before it closes its port, and until
    then it would still carry out a change.
    """
    deadline = time.monotonic() + _STOP_CLOSE_LIMIT_SECONDS
    while True:
        try:
            # Windows needs about two seconds to report a closed local port as refused.
            with opener.open(f"{base_url}/health", timeout=5.0) as resp:
                health = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            if not isinstance(getattr(exc, "reason", exc), TimeoutError):
                return True
            health = {"instance_id": instance_id}  # Accepted but busy: not closed yet.
        if not isinstance(health, dict) or health.get("instance_id") != instance_id:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _stop_command(json_output: bool, port: int | None) -> None:
    """Explicitly shut down a running Shotwright API server cleanly."""
    import urllib.error
    import urllib.request

    class RejectRedirects(urllib.request.HTTPRedirectHandler):
        """Do not forward the loopback token to a redirect target."""

        def redirect_request(
            self,
            req: urllib.request.Request,
            fp: Any,
            code: int,
            msg: str,
            headers: Any,
            newurl: str,
        ) -> None:
            return None

    context = click.get_current_context()
    configured: Settings = (context.obj or {}).get("settings") or Settings()
    try:
        token = read_token([])
    except TokenError as exc:
        raise click.ClickException(str(exc)) from exc
    host = configured.server.host
    port = port or configured.server.port
    bracketed = f"[{host}]" if ":" in host and not host.startswith("[") else host
    base_url = f"http://{bracketed}:{port}"
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), RejectRedirects,
    )
    try:
        # No token until the service has said that it is Shotwright; --port can be mistyped.
        health_req = urllib.request.Request(
            f"{base_url}/health",
            headers={"Accept": "application/json"},
            method="GET",
        )
        with opener.open(health_req, timeout=5.0) as resp:
            health_body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        raise click.ClickException(
            redact(f"No reachable Shotwright server at {base_url}: {exc}", token)
        ) from exc
    if not isinstance(health_body, dict) or health_body.get("service") != "shotwright":
        raise click.ClickException(
            f"Refusing to stop non-Shotwright service at {base_url}"
        )
    server_identity: dict[str, Any] | None = None
    identity_status: str | None = None
    identity_req = urllib.request.Request(
        f"{base_url}/server-info",
        headers={"Accept": "application/json", "X-Loopback-Token": token},
        method="GET",
    )
    try:
        with opener.open(identity_req, timeout=5.0) as resp:
            identity_status = str(resp.status)
            candidate = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        identity_status = str(exc.code)
        try:
            candidate = json.loads(exc.read().decode("utf-8", errors="replace"))
        except (ValueError, OSError):
            candidate = None
    except (OSError, ValueError):
        candidate = None
        identity_status = "unavailable"
    if (
        isinstance(candidate, dict)
        and candidate.get("service") == "shotwright"
        and isinstance(candidate.get("project_root"), str)
        and (candidate.get("settings_file") is None or isinstance(candidate.get("settings_file"), str))
    ):
        server_identity = candidate
    shutdown_req = urllib.request.Request(
        f"{base_url}/shutdown",
        data=b"",
        headers={"X-Loopback-Token": token, "Accept": "application/json"},
        method="POST",
    )
    try:
        with opener.open(shutdown_req, timeout=30.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        detail = redact(exc.read().decode("utf-8", errors="replace"), token)
        raise click.ClickException(
            f"Server at {base_url} rejected shutdown ({exc.code}): {detail}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise click.ClickException(
            redact(f"Failed to stop server at {base_url}: {exc}", token)
        ) from exc
    if not isinstance(payload, dict):
        raise click.ClickException(f"Server at {base_url} returned a non-object shutdown response")
    payload["server_url"] = base_url
    payload["server_settings_file"] = (
        server_identity.get("settings_file") if server_identity is not None else None
    )
    payload["server_project_root"] = (
        server_identity.get("project_root") if server_identity is not None else None
    )
    payload["server_identity_status"] = identity_status
    closed = _wait_until_closed(opener, base_url, health_body.get("instance_id"))
    payload["server_closed"] = closed
    if json_output:
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default))
        return
    unfinished = payload.get("unfinished_jobs") if isinstance(payload, dict) else []
    unconfirmed = payload.get("unconfirmed_job_ids") if isinstance(payload, dict) else []
    shutdown_error = payload.get("shutdown_error") if isinstance(payload, dict) else None
    if closed:
        click.echo(f"Stopped Shotwright server at {base_url}.")
    else:
        click.echo(
            f"The Shotwright server at {base_url} accepted the stop request but is still "
            "closing. Check again shortly before starting another."
        )
    if server_identity is not None:
        settings_display = (
            str(server_identity["settings_file"])
            if server_identity.get("settings_file")
            else "built-in defaults (no settings file)"
        )
        click.echo(f"Server settings file: {settings_display}")
        click.echo(f"Server project root: {server_identity['project_root']}")
    elif identity_status == "404":
        click.echo("Server identity unavailable: this server is from an older version.")
    else:
        click.echo(f"Server identity unavailable (HTTP {identity_status}).")
    if unfinished:
        click.echo(f"Cancelled unfinished jobs ({len(unfinished)}): {unfinished}")
    if unconfirmed:
        click.echo(f"Unconfirmed job cancellations: {unconfirmed}")
    if shutdown_error:
        click.echo(f"Shutdown reported an error: {shutdown_error}", err=True)


app = click.Group(
    name="shotwright",
    help="Shotwright virtual filmmaking backend",
    callback=_configure_cli,
    params=[click.Option(["--project-root"], type=click.Path(path_type=Path),
                         help="Existing project root from Settings."),
            click.Option(["--settings", "settings_file"], type=click.Path(exists=True, dir_okay=False, path_type=Path),
                         help="Load validated TOML settings.")],
)
for _operation in OPERATIONS:
    app.add_command(_build_command(_operation, _operation.name))
    hyphenated = _operation.name.replace("_", "-")
    if hyphenated != _operation.name:
        app.add_command(_build_command(_operation, hyphenated), name=hyphenated)
app.add_command(click.Command(
    name="freesound-login",
    callback=_freesound_login,
    help="Authorize this local installation with Freesound and save its OAuth token file.",
))
app.add_command(click.Command(
    name="setup",
    callback=_setup_command,
    params=[
        click.Option(["--non-interactive"], is_flag=True, help="Never prompt; skip unresolved stages."),
        click.Option(["--answers"], type=click.Path(exists=True, dir_okay=False, path_type=Path),
                     help="TOML or JSON file with non-interactive setup answers."),
        click.Option(["--project-root"], type=click.Path(path_type=Path),
                     help="Project root directory to create and configure."),
        click.Option(["--settings", "settings_path"], type=click.Path(dir_okay=False, path_type=Path),
                     help="Target settings.toml path to write."),
        click.Option(["--stage"], multiple=True, help="Configure STAGE=PATH or request STAGE=install (repeatable)."),
        click.Option(["--skip"], multiple=True, help="Skip a stage by name (repeatable)."),
        click.Option(["--accept-found"], is_flag=True, help="Accept auto-detected stages without prompting."),
        click.Option(
            ["--accept-reference-reservations"],
            multiple=True,
            help="Accept suggested reference-machine admission reservations for STAGE (repeatable).",
        ),
        click.Option(
            ["--accept-licence", "accept_licence"],
            multiple=True,
            help="Accept a pinned-weight licence id for a non-interactive install (repeatable).",
        ),
        click.Option(
            ["--accept-agy-upload-consent"],
            is_flag=True,
            help="Consent to sending review WAVs and still frames to Google through agy; results are not reproducible and quota is limited.",
        ),
        click.Option(["--json", "json_output"], is_flag=True, help="Print machine-readable JSON summary."),
    ],
    help="One-step setup for loopback token, project root, and local pipeline stages.",
))
app.add_command(click.Command(
    name="stop",
    callback=_stop_command,
    params=[
        click.Option(["--json", "json_output"], is_flag=True, help="Print machine-readable JSON response."),
        click.Option(
            ["--port"], type=click.IntRange(1, 65535),
            help="Stop the server on this port instead of the configured one.",
        ),
    ],
    help="Shut down a running local Shotwright server cleanly and cancel unfinished jobs.",
))
app.add_command(click.Command(
    name="start",
    callback=_start_command,
    params=[
        click.Option(["--json", "json_output"], is_flag=True, help="Print machine-readable server facts."),
    ],
    help="Start a persistent local Shotwright server in the background.",
))


def build_parser() -> click.Group:
    """Compatibility name for callers that need the CLI application object."""
    return app


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    """Run the Click application and return its process-style exit code.

    Click is invoked directly, with ``standalone_mode=False`` so it neither calls
    ``sys.exit`` nor swallows the exception. It is deliberately NOT run through
    ``click.testing.CliRunner``: that is a test harness, and in Click 8.2+ it captures
    stderr separately from ``result.output``, so routing that output by exit code — as
    this function previously did — discarded every error message and reported a bare
    nonzero status. Writing straight to the real streams keeps stdout machine-readable
    and errors on stderr, which is what the contract asks of the CLI.
    """
    try:
        # With standalone_mode=False Click RETURNS the status of a click.exceptions.Exit
        # rather than raising it, so the status has to be read off the return value; a
        # command callback itself returns None. Reading it is what makes a failed
        # operation exit nonzero, which the contract requires of the CLI.
        outcome = app.main(args=list(argv) if argv is not None else None,
                           obj={"settings": settings}, standalone_mode=False)
    except click.ClickException as exc:
        exc.show()  # Click writes usage and parameter errors to stderr.
        return exc.exit_code
    except SettingsError as exc:
        token = os.environ.get(TOKEN_ENV, "")
        click.echo(
            json.dumps(error_body("settings_invalid", redact(str(exc), token)), ensure_ascii=False),
            err=True,
        )
        return 2
    except click.Abort:
        click.echo("Aborted!", err=True)
        return 1
    return outcome if isinstance(outcome, int) else 0
