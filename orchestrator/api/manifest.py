"""Agent tool manifest generated from the FastAPI route schema."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.openapi.utils import get_openapi
from fastapi.routing import APIRoute


_TOOL_PERMITTING_STAGE_STATUSES = frozenset({"ready", "unverified"})


def build_manifest(
    app: FastAPI, *, setup_status_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive agent tools from the same registered routes that generate OpenAPI.

    The schema is regenerated from ``app.routes`` rather than read through
    ``app.openapi()``, which memoises into ``app.openapi_schema``. Reading that cache
    would hand back a schema predating any route registered since the first call, and
    populating it here would do the same to every later reader. Deriving from the
    route table is the contract's requirement, so the derivation must not be stale.
    """
    schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
    paths = schema.get("paths", {})
    tools: list[dict[str, Any]] = []
    settings = getattr(app.state, "settings", None)
    approval_settings = getattr(settings, "approvals", None)
    agent_may_approve = bool(getattr(approval_settings, "agent_may_approve", False))
    creator_only = {
        operation.name
        for operation in getattr(app.state, "operations", ())
        if getattr(operation, "creator_only", False)
    }
    status_provider = getattr(app.state, "setup_status_provider", None)
    if setup_status_override is not None:
        setup_status = setup_status_override
    elif callable(status_provider):
        setup_status = status_provider(settings)
    else:
        # Apps assembled outside create_app have no server settings source. Fail closed
        # for stage-dependent tools while leaving stage-independent tools available.
        setup_status = {"stages": []}
    stage_rows = {
        row.get("stage"): row
        for row in setup_status.get("stages", [])
        if isinstance(row, dict) and isinstance(row.get("stage"), str)
    } if isinstance(setup_status, dict) else {}
    operation_requirements = {
        operation.name: tuple(getattr(operation, "requires_stages", ()))
        for operation in getattr(app.state, "operations", ())
    }
    operation_any_requirements = {
        operation.name: tuple(getattr(operation, "requires_any_stages", ()))
        for operation in getattr(app.state, "operations", ())
    }
    hidden_tools: dict[str, list[dict[str, str]]] = {}
    returns_images = {
        operation.name
        for operation in getattr(app.state, "operations", ())
        if getattr(operation, "returns_images", False)
    }
    # Walked as routes rather than as schema entries so a tool is named after its route
    # function. An operationId is only reliable for a route that was given one
    # explicitly; FastAPI derives the rest from name, path and method together, which
    # would publish a tool called "brand_new_operation_brand_new_operation_get".
    for route in app.routes:
        if not isinstance(route, APIRoute) or not route.include_in_schema:
            continue
        if route.name in creator_only and not agent_may_approve:
            continue
        blockers: list[dict[str, str]] = []
        tool_warnings: list[dict[str, str]] = []
        for stage_id in operation_requirements.get(route.name, ()):
            row = stage_rows.get(stage_id)
            if row is None:
                blockers.append({
                    "stage": stage_id,
                    "status": "misconfigured",
                    "reason": "setup status did not report this stage",
                })
            elif row.get("status") not in _TOOL_PERMITTING_STAGE_STATUSES:
                blockers.append({
                    "stage": stage_id,
                    "status": str(row.get("status", "misconfigured")),
                    "reason": str(row.get("reason", "no readiness reason was reported")),
                })
            elif row.get("status") == "unverified":
                tool_warnings.append({
                    "stage": stage_id,
                    "status": "unverified",
                    "reason": str(row.get("reason", "binary is present but unverified")),
                    "next_step": str(row.get("next_step", "Run `shotwright doctor` to verify.")),
                })
        alternatives = operation_any_requirements.get(route.name, ())
        if alternatives and not any(
            stage_rows.get(stage_id, {}).get("status") in _TOOL_PERMITTING_STAGE_STATUSES
            for stage_id in alternatives
        ):
            alternative_reasons = []
            for stage_id in alternatives:
                row = stage_rows.get(stage_id)
                if row is None:
                    alternative_reasons.append(f"{stage_id}: setup status did not report this stage")
                else:
                    alternative_reasons.append(
                        f"{stage_id}: {row.get('status', 'misconfigured')} — "
                        f"{row.get('reason', 'no readiness reason was reported')}"
                    )
            blockers.append({
                "stage": "one of " + " or ".join(alternatives),
                "status": "misconfigured",
                "reason": "no alternative stage is ready; " + "; ".join(alternative_reasons),
            })
        elif alternatives and not any(
            stage_rows.get(stage_id, {}).get("status") == "ready"
            for stage_id in alternatives
        ):
            for stage_id in alternatives:
                row = stage_rows.get(stage_id)
                if isinstance(row, dict) and row.get("status") == "unverified":
                    tool_warnings.append({
                        "stage": stage_id,
                        "status": "unverified",
                        "reason": str(row.get("reason", "binary is present but unverified")),
                        "next_step": str(row.get("next_step", "Run `shotwright doctor` to verify.")),
                    })
        if blockers:
            hidden_tools[route.name] = blockers
            continue
        path_item = paths.get(route.path, {})
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            operation = path_item.get(method.lower())
            if operation is None:
                continue
            # Header parameters (the loopback token) are transport, not inputs an agent
            # supplies, so only path and query parameters are published.
            declared = [
                item for item in operation.get("parameters", [])
                if item.get("in") in {"path", "query"}
            ]
            properties: dict[str, Any] = {}
            required: list[str] = []
            for item in declared:
                name = item["name"]
                if name in properties:
                    raise ValueError(
                        f"route {route.name!r}: parameter name {name!r} is declared "
                        "more than once among path and query parameters"
                    )
                properties[name] = item.get("schema", {"type": "string"})
                if item.get("required"):
                    required.append(name)
            request_body = operation.get("requestBody", {})
            content = request_body.get("content", {})
            # Multipart matters as much as JSON: without it an upload operation would be
            # published with no input at all, so an agent could not call it.
            body_kind = (
                "json" if "application/json" in content
                else "multipart" if "multipart/form-data" in content
                else None
            )
            body_schema = (
                content.get("application/json")
                or content.get("multipart/form-data")
                or {}
            ).get("schema")
            if body_schema is not None:
                if "payload" in properties:
                    raise ValueError(
                        f"route {route.name!r}: parameter name 'payload' collides "
                        "with the request body property"
                    )
                properties["payload"] = body_schema
                if request_body.get("required"):
                    required.append("payload")
            tool = {
                "name": route.name,
                "description": operation.get("summary", ""),
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
                "http": {
                    "method": method.upper(),
                    "path": route.path,
                    "path_params": [
                        item["name"] for item in declared if item["in"] == "path"
                    ],
                    "query_params": [
                        item["name"] for item in declared if item["in"] == "query"
                    ],
                    "body": body_kind if body_schema is not None else None,
                },
                "asynchronous": route.status_code == 202,
            }
            requirements = operation_requirements.get(route.name, ())
            if requirements:
                # Internal metadata for the MCP adapter; tools_from_manifest does not
                # expose it in the client's tool schema.
                tool["requires_stages"] = list(requirements)
            any_requirements = operation_any_requirements.get(route.name, ())
            if any_requirements:
                tool["requires_any_stages"] = list(any_requirements)
            if tool_warnings:
                tool["stage_warnings"] = tool_warnings
            if route.name in returns_images:
                tool["returns_images"] = True
            tools.append(tool)
    # A body schema is a "$ref" into the generated components, so the components travel
    # with the manifest. Without them the references dangle and a tool definition cannot
    # be resolved into a callable shape by whoever reads it.
    stage_warnings = [
        {
            "stage": stage_id,
            "status": "unverified",
            "reason": str(row.get("reason", "binary is present but unverified")),
            "next_step": str(row.get("next_step", "Run `shotwright doctor` to verify.")),
        }
        for stage_id, row in stage_rows.items()
        if row.get("status") == "unverified"
    ]
    return {
        "tools": tools,
        "components": schema.get("components", {}),
        # Kept out of MCP tool definitions, but lets direct calls to a hidden tool
        # explain the current blockers instead of misreporting it as unknown.
        "hidden_tools": hidden_tools,
        "warnings": stage_warnings,
    }
